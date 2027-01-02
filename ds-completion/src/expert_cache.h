// Adaptive expert cache (PLAN.md "Adaptive expert cache", phase 3b; README step 32): the GPU
// expert pools follow the experts in use instead of a fixed placement.
//
// Policy (phase 1's simulation, README step 29): count each (layer, expert)'s use over the last
// `window` forwarded tokens (rejected drafts included); every `period` tokens the most-used
// experts not on a GPU replace the least-used ones on a GPU, a swap only if the newcomer was
// used more (ties: least recently used first). Loads start at up to `rate` per second (a token
// bucket); 0 = the static placement.
//
// Table protocol (the runtime calls step() between forwards, when no GPU work reads a pool):
//   1. loads that finished are published: their (layer, expert) -> (die, slot) entry is set;
//   2. a swap first removes the victim from the table (it runs on the CPU from the next forward),
//      the table is uploaded, and only then the loader may overwrite the victim's slot;
//   3. the newcomer is published only after its copy and unpack are done (step 1 of a later
//      boundary).
// So no kernel ever reads a slot being written, and an entry never points at a half-loaded
// expert. With --canon the output does not depend on any of this; without it, it depends on
// when loads finish.
#pragma once

#include "clock.h"
#include "expert_loader.h"
#include "expert_pool.h"
#include "kernels.h"  // MoeList

#include <chrono>
#include <cstdint>
#include <deque>
#include <memory>
#include <vector>

class ExpertCache {
 public:
  struct Options {
    double rate = 0;    // loads per second
    int period = 16;    // tokens between rebalances
    int window = 256;   // tokens of usage counted
    // loads go straight from the registered model mapping (expert_loader.h); registering takes
    // ~40 s, and until then no load starts (pinned loads would cost ~9%, README step 30).
    // wait = block in the constructor until it is done (for measurements)
    bool wait = false;
    int min_count = 2;  // a newcomer's least uses in the window (README step 59)
    // a die whose slots keep the startup placement (never a victim, so never loaded into): the
    // home die, whose loads' copies and unpacks ran next to its draft and its dense work and
    // doubled the draft's time (README step 86); -1 = every die adapts
    int fixed_die = -1;
  };
  // table: the host copy of the runtime's [n_layer][n_expert] table (a table_entry, or kOnCpu),
  // filled by the static placement; d_table its device copy (uploaded by step())
  ExpertCache(const Model& m, const std::vector<ExpertPool*>& pools, std::vector<TableEntry>& table, TableEntry* d_table, int n_expert, Options o);
  ~ExpertCache();

  // the dispatch lists of one layer of the current forward (host copies, M tokens): counts use
  void observe(int L, const MoeList* lists, int M, int n_dies);
  // a step boundary: the current forward's M tokens enter the window; publish finished loads,
  // rebalance when due, start loads within the rate
  // pos: where the forward's first token stands in the context when it was generated; -1: a prompt's
  void step(int M, int pos = -1);

  // A conversation's replies (steps 418, 420): what the last kReplyTokens generated tokens used. They tell more about
  // the next reply than the prompt between does, whose end alone would fill the window.
  // keep_replies: a prompt begins at n_past; what was generated from there on is not in the context any more, and
  // not this conversation's. -> enough is left for a window
  bool keep_replies(int n_past);
  // the window becomes 256 (Options::window) tokens picked evenly of those, and the next step() plans by it
  void window_from_replies();

  // README step 230. A prompt borrows slots for its layers' experts (Runtime::load_begin): the n
  // least used experts on the dies that adapt (not loading) leave the table and their slots have
  // no owner. The caller uploads the table, says what a slot holds while the prompt runs
  // (lent_holds: observe() counts by it) and gives them back with lent_return before the next step().
  struct Lent { int die, slot, key; };
  std::vector<Lent> lend(size_t n);
  void lent_holds(int die, int slot, PairKey key) { slot_owner[die][slot] = key; }  // key: the pair, or -1
  // README step 231: the prompt's loads go through the cache's loader (one stream per die, the
  // direct path), before its swaps. The finished ones into lent slots, since the last call
  void lent_load(int die, int slot, int layer, int expert, int group) { loader->submit({die, slot, layer, expert, true, group}); }
  std::vector<ExpertLoader::Request> lent_done();
  // step 354: the slots are the cache's again, without a wait. The pairs given are loaded into the lent slots (before
  // the swaps) and enter the table as a swap's newcomer does, in publish(); until then the
  // CPU runs them. No load into a lent slot may be in flight
  void lent_return(const std::vector<Lent>& back);
  // the first part of step(): the forward's M tokens enter the window. For a prompt with lent
  // slots, before refill(); the step() after it then takes 0 tokens
  void tokens_in(int M);
  // what to load into the lent slots when the prompt ends, or is stopped: a pair for each, the
  // most used that are on no die and not loading (the lenders among them), most used first
  // (ties: most recent, then the lenders). A lender may be on a die by now: a swap of the prompt's
  // (step_layer) brought it into another slot
  std::vector<int> refill(const std::vector<Lent>& lent) const;
  // README step 231. Between two layers of a prompt with lent slots, layer L done (and out of
  // the lent slots): its counts are final and no layer up to L is read again in the prompt, so
  // the swaps among those layers start now, at up to `rate` per second of the prompt, and
  // finished loads are published. Uploads the table: nothing may be in flight on the dies
  void step_layer(int L);
  // Step 373. Before step_layer(L), while layer L's loaded pairs are still in the table at their
  // lent slots: count_layer() takes the layer's use into the counts (step_layer's first part),
  // and adopt() keeps the pairs worth a place where they are. Per die, the layer's pairs in lent
  // slots (`held`), most used first, against the cache's pairs on that die among the layers up to
  // L, least used first: while the newcomer was used more (and min_count times; not one a swap is loading), its slot becomes
  // the cache's and the victim's slot the lent one. The victim leaves the table; no bytes move.
  // On the same die, so that every die keeps its number of lent slots. The caller keeps its own
  // record of the lent slots by what is returned; step_layer(L) must follow (it uploads the table)
  struct Adopted { int die, slot, key, victim_slot, victim_key; };
  void count_layer();
  std::vector<Adopted> adopt(int L, const std::vector<Lent>& held);
  struct Stats {
    long loads_started = 0, loads_published = 0, rebalances = 0, swaps_planned = 0;
    long returned = 0, returned_published = 0;  // lent_return: loads started; in the table by now
    long layer_swaps = 0, layer_wanted = 0;  // step_layer: swaps started; those the policy wanted (the rate allows fewer)
    std::vector<long> started_by_die;  // loads_started per die (index into pools); 0 on the fixed die
  };
  Stats stats() const { return st; }

 private:
  const int n_expert, n_pairs, n_dies;
  const PairKeys pairs;  // a pair (a layer's expert) and its key, the index of its entry in `table`, `count`, ... (src/kernels.h)
  Options opt;
  std::vector<TableEntry>& table;  // [pair key]
  TableEntry* d_table;
  std::vector<ExpertPool*> pools;
  std::vector<std::vector<PairKey>> slot_owner;  // [die][slot]: the pair there, or -1 while loading
  std::vector<int8_t> loading;               // [pair]: a load into a slot is in flight
  std::vector<int8_t> returning;             // [pair]: that load is lent_return's
  std::vector<int> count;                    // [pair]: uses in the window
  std::vector<int64_t> last_use;             // [pair]: token index of the last use
  std::deque<std::pair<int, std::vector<int>>> hist;  // (tokens, keys) per forward, in the window
  std::vector<int> cur;                      // keys of the current forward
  std::vector<std::vector<int8_t>> is_lent;  // [die][slot], empty outside a prompt with lent slots
  std::vector<ExpertLoader::Request> lent_fin; // finished loads into lent slots, not taken yet
  std::vector<int> counted;                  // step_layer: keys of the current forward that are in count already
  Clock::time_point layer_tick;  // lend() or the last step_layer()
  int hist_tokens = 0;
  static constexpr int kReplyTokens = 1024, kRepliesMin = 64;  // (384 to 1,024 are the same in a replay, step 420)
  struct Generated { int pos, tokens; std::vector<int> keys; };
  std::deque<Generated> replies;  // a forward each, the last kReplyTokens tokens
  int replies_tokens = 0;
  int64_t tokens = 0, next_rebalance = 0;
  struct Swap { int pair, victim; };
  std::deque<Swap> plan;                     // planned by the last rebalance, not yet started
  double bucket = 0;
  Clock::time_point last_tick;
  bool table_dirty = false;
  std::unique_ptr<ExpertLoader> loader;
 public:
  ExpertLoader* loader_ptr() { return loader.get(); }  // --trace (README step 86)
 private:
  Stats st;
  // The policy's two lists among the pairs [0, n), without those a load is in flight for.
  // cand, the newcomers: not on a die and used min_count times or more in the window, most
  // used first (ties: most recent). res, the victims: on a die other than the fixed one, least
  // used first (ties: least recent). Swap i is (cand[i], res[i]) while cand[i] is the more used.
  void rank(int n, std::vector<int>& cand, std::vector<int>& res) const;
  // A swap begins: the victim leaves the table (the CPU runs it from the next forward) and its
  // slot has no owner; the pair is loading. Returns the load of the pair into that slot, for
  // start_loads.
  ExpertLoader::Request begin_swap(int pair, int victim);
  // The table is uploaded if it changed, and then the loads start (rule 2 at the top: a
  // victim's slot is overwritten only after the table without it is on the device).
  void start_loads(const std::vector<ExpertLoader::Request>& start);
  void rebalance();
  void publish();
};
