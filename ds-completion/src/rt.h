// The own decode runtime (PLAN.md section 3, option 2): a token, or a chunk of them (a prompt chunk, a verify step), per step through our HIP
// kernels (kernels.h, fp8_gemv.h, fp4_moe.h). The dense part runs on one die (opt.gpu); the
// routed experts run where they live: on any die that holds them in an expert pool
// (expert_pool.h, --placement) or on the CPU (cpu_moe.h, AVX-512, weights read in place from
// the mmap), each layer's GPU and CPU parts at the same time.
//
// Self-contained: it reads the model's host tensors (model.h), uploads the small weights itself,
// and keeps the sequence state (window rings, compressor groups, compressed KV, index keys) in
// its own device buffers; every token, prompt included, runs here. Every layer can be checked
// teacher-forced against the reference (ds-test --runtime).
// Weights: the fp8 linears from fp8pack's file (exact fp8 x fp8 GEMV); the small f32/bf16
// tensors (norms, hc, router, compressor, indexer projections, head) uploaded from the model.
// Numerics are the reference's: fp32 everywhere, fake quantization where it has it.
#pragma once

#include "engram.h"  // engram_rows
#include "taps.h"    // Taps: run_layer, for tests
#include "clock.h"
#include "dspark.h"
#include "expert_cache.h"
#include "expert_loader.h"
#include "expert_pool.h"
#include "kernels.h"
#include "model.h"
#include "split_head.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <hip/hip_runtime.h>

#include <deque>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

class CpuMoeKernel;  // src/cpu_moe.h: the routed experts on the CPU, exact fp4 x fp8

struct RtOptions {
  int gpu = 0;         // the die for the dense part and the state (ROCm device index)
  int n_threads = 16;  // CPU expert kernel
  int max_ctx = 4096;  // capacity of the compressed caches
  int prefill_chunk = 512;  // prompt tokens per forward (1 .. Runtime::kChunk)
  // the prompt layer by layer (README step 215): every token through layer L before layer L + 1,
  // the same half-chunks in the same order within a layer; what a token carries from layer to
  // layer waits in host memory. Each token's arithmetic is as chunk by chunk
  bool prefill_by_layer = false;
  // with prefill_by_layer (README step 216): a layer's experts that no die holds are loaded
  // before the layer runs, into slots borrowed from the placement's last pairs, and those are
  // loaded back when the prompt ends. With the adaptive cache (step 230): its least used experts
  // lend the slots, and the prompt's most used experts fill them at the end
  bool prefill_load = false;
  // step 347, with prefill_load: a layer above the last source of compressed KV runs the prompt's
  // last tokens only (Runtime::prompt_first_token), and that source only its compressor for the
  // tokens before its own last ones (step 362); what the sequence keeps is the same bits
  // and in the last layer no prompt token before the last runs an expert (step 393, with or
  // without the loads: Runtime::LayerPart)
  bool prefill_skip_upper = true;
  std::string expert_log;  // --log-experts FILE: every load and table change of the routed experts (src/expert_log.h)
  // with prefill_load: a prompt of fewer tokens runs chunk by chunk (README step 232: the loads
  // of a prompt take ~10 s whatever its length, so below ~700 tokens the chunk path is faster)
  int prefill_load_min = 700;
  // routed experts on GPUs (expert_pool.h): a ranked placement file fills these dies' free
  // memory, keeping `reserve_gb` free on each; empty = every routed expert on the CPU
  std::string placement;
  std::vector<int> moe_dies = {0, 1, 2, 3};
  // --reserve-gb: GPU memory (10^9 bytes) left free on each die when the expert pools are sized. The default is for the page
  // tables of the registered expert tensors, up to 0.6 GB with the model in the page cache (step 201), 0.05 on huge pages
  double reserve_gb = 0.75;
  // the DSpark draft head's GGUF (dspark.h); empty = none
  std::string dspark;
  // adaptive expert cache (expert_cache.h): > 0 = load rate in experts per second, rebalancing
  // every cache_period tokens by use over the last cache_window; 0 = the static placement
  double cache_loads = 0;
  int cache_period = 16, cache_window = 256, cache_min = 2;
  bool cache_wait = false;  // wait at startup until the cache can load (expert_cache.h)
  // the output head's rows split over the home die and the other dies of the placement (split_head.h);
  // false: the whole matrix, 1.3 GB, on the home die
  bool split_head = false;
};

class Runtime {
 public:
  // fp8_path is fp8pack's output for the same model
  Runtime(const Model& m, RtOptions opt, const std::string& fp8_path);
  ~Runtime();

  // one step for `token` at position n_past(): returns the logits (empty when
  // want_logits is false: prompt tokens before the last skip the 1.3 GB head)
  std::vector<float> decode(int32_t token, bool want_logits = true);
  // the prompt: all but its last token in chunks of up to kChunk (forward_chunk, no head), then
  // decode() for the last; its logits
  std::vector<float> prefill(const std::vector<int32_t>& tokens);
  // Asked while a prompt runs: true ends prefill(), which then returns no logits (a cancelled
  // request, README step 154). What is left depends on the prompt's path; n_past() says how much:
  //   by chunks: asked before each chunk; the sequence holds the chunks that ran, and the same
  //     prompt sent again can go on from them
  //   layer by layer: asked before each layer; the layers done are ahead of the others, so
  //     nothing can be kept: the sequence is where it was before prefill() (kStopMark)
  std::function<bool()> prefill_stop;

  // teacher-forced single layer (tests): begin_step(token), then run_layer for L = 0.. in
  // order (consumers read what their source layer wrote), then end_step(). Inputs and taps as the
  // reference records them (h_in is the stream before the engram on engram layers).
  void begin_step(int32_t token);
  Taps run_layer(int L, const std::vector<float>& h_in, const std::vector<float>& pre_in);
  void end_step();
  int n_past() const { return n_past_; }
  // the tokens the sequence holds, n_past() of them (README step 158: a request that goes on from them)
  const std::vector<int32_t>& tokens() const { return tokens_; }

  // The runtime runs the model's loaded layers, which are all of them. The one exception is
  // ds-test with --layers: it loads layers 0 .. k only (Model::load's `layers`) and checks them
  // one by one; such a runtime has no head, so its decode() returns no logits.
  bool has_head() const { return n_run == hp.n_layer; }
  bool split_head_on() const { return split_head != nullptr; }

  // DSpark draft (RtOptions::dspark): after a decode step produced `anchor` (the next token),
  // the draft's block_size guesses for the tokens after it. Does not change the sequence state.
  bool has_draft() const { return dspark != nullptr; }
  int draft_block() const { return dspark ? dspark->block_size : 0; }

  // Speculative verification (PLAN.md "batched verification"). verify(chunk) runs the chunk at
  // positions n_past().. in one forward and returns the greedy next token after each.
  // commit(n_keep) then keeps the first n_keep and discards the rest: the sequence is truncated,
  // each compressor's partial group is put back as plain decoding would have left it (from the
  // backup verify() took and the chunk's rows), and the draft is seeded with the kept positions
  // only. The window ring needs nothing: a discarded slot is written again, by the token that
  // takes its position, before any window reads it. Nor do the compressed caches: they are keyed
  // by position and read only up to the current one.
  std::vector<int32_t> verify(const std::vector<int32_t>& chunk);
  // For sampling (README step 150): with keep_verify_logits set, verify() also copies the
  // chunk's logits to the host; verify_logits(i) are those after chunk[i], n_vocab of them,
  // valid until the next verify().
  bool keep_verify_logits = false;
  const float* verify_logits(int i) const { return verify_logits_.data() + (size_t)i * hp.n_vocab; }
  // the greedy choice after chunk[i], the second one and the hash of its logits; valid until the next verify()
  const RowPick& verify_pick(int i) const { return verify_picks_[i]; }
  // most tokens one forward runs at once: a prompt chunk (prefill); a verify chunk is at most
  // DSpark::kMaxChunk. Per-token buffers are sized by it.
  static constexpr int kChunk = 512;
  void commit(int n_keep);
  // One saved point of the sequence (README step 109: a chat's earlier reasoning is dropped from
  // the context). mark() saves the state at n_past(); rewind() returns to it, however far the
  // sequence went since. Saved: each layer's window ring and compressor partial group, the
  // draft's rings. The compressed caches need nothing: they are keyed by position and read only
  // up to the current one, and the positions run again rewrite them. Not saved: the draft's copy
  // of the last position's hidden states, so run a token after rewind() before draft().
  // kMarks such points (README step 160), each with its own copies. The caller keeps this true:
  // between mark(slot) and rewind(slot) the sequence held the same tokens at the positions
  // before the mark (else the compressed caches there are another sequence's).
  static constexpr int kMarks = 3;
  static constexpr int kStopMark = kMarks - 1;  // the runtime's own, not for a caller: where prefill_layers returns to when it is stopped
  void mark(int slot = 0);
  void rewind(int slot = 0);
  DraftResult draft(int32_t anchor, bool keep_logits = false);
  void draft_log_hidden(const std::string& path) {
    if (!dspark) return;
    dspark->hidden_log = fopen(path.c_str(), "wb");
    dspark->debug_log = fopen((path + ".debug").c_str(), "wb");
  }

  // time spent per decode step (host wall clock), split at the CPU-expert waits
  struct Times { double total_ms = 0, cpu_moe_ms = 0, wait_ms = 0; int gpu_experts = 0, cpu_experts = 0; } last;
  long total_gpu_experts = 0, total_cpu_experts = 0;  // over the run (hit rate)
  long prompt_gpu_experts = 0, prompt_cpu_experts = 0;  // of them, in prefill(): the prompts' tokens
  // for --record (docs/record.md): the experts each die of moe_dies held after startup (empty
  // without --placement), and the adaptive cache's totals so far (has_cache: --cache-loads)
  struct ExpertStats { std::vector<int> dies, placed; bool has_cache = false; ExpertCache::Stats cache; };
  ExpertStats expert_stats() const;
  // profile = true: GPU events between groups of launches; per group, the GPU time of the
  // last step (gaps included: a group charged with idle time was waiting on the host)
  bool profile = false;
  // profile, generation only (README step 50): per layer of every forward its CPU experts and
  // what they cost; MissRec per layer of the current forward, folded into miss_hist at its end:
  // [tokens in the forward: 1, 2-3, 4-6, 7+][distinct CPU experts: 0, 1, 2, 3, 4, 5-7, 8+]
  struct MissRec { int M, distinct, pairs; double cpu_ms; int mark; };
  std::vector<MissRec> miss_recs;
  struct MissCell { long n = 0, pairs = 0; double cpu_ms = 0, wait_ms = 0; } miss_hist[4][7];
  void step_stats();
  void fold_misses();

  // --trace FILE (README step 51): a Chrome trace (open in ui.perfetto.dev) of every step: the
  // host thread (steps, per layer the wait for the staged block and the CPU's experts), die 0's
  // main stream (the profile groups per layer), die 0's expert stream and the other dies (their
  // experts per layer, their part of the head), the gather stream (the other dies' rows into die 0).
  // scripts/trace_cover.py compares it with the kernels that ran, as rocprofv3 saw them. GPU times
  // come from events, placed on the host clock by a reference event per device recorded when the
  // step starts (the devices are idle then).
  // A prompt chunk (README step 212): its two halves are named in every span ("attn.core L5 A",
  // "layer 5 A front" / "back", "experts L5 B", "CPU experts L5 A"), and the host's row has the
  // chunk and, per layer and half, the calls that issue its front and its back.
  // A prompt's units also have their dependencies (trace_deps, rt_trace.cpp): an
  // arrow from the block that made something to the block that waited for it, and on that block
  // which of its inputs was ready last.
  void set_trace(const std::string& path);
  void trace_host(const char* name, Clock::time_point a, Clock::time_point b, int tid, const std::string& args = "");
  // routing log (scripts/route_stats.py reads it): opens `path` and appends one record per token
  // forwarded (prompt tokens and rejected drafts included): its position, id, whether it is a
  // prompt token, the forward it ran in, and per layer the router's expert ids and weights.
  // Format in rt.cpp (Runtime::log_routing).
  void log_routing(const std::string& path);
  std::map<std::string, double> last_groups;

 private:
  friend class DSpark;
  std::unique_ptr<DSpark> dspark;
  struct Codes { uint8_t* q; float* s; };  // activations for the GEMVs: codes and scales
  struct Fp8W { uint8_t* q = nullptr; uint8_t* s = nullptr; int N = 0, K = 0, stride = 0; };  // stride: fp8_row_stride (0 = K)
  struct LayerW {
    Fp8W q_a, q_b, kv, out_a, out_b, idx_q_b, gate_sh, up_sh, down_sh, engram_kv;
    const float *attn_norm, *q_a_norm, *kv_norm, *sinks, *ffn_norm, *gate_inp, *gate_bias;
    const float *hc_attn_fn, *hc_attn_base, *hc_attn_scale, *hc_ffn_fn, *hc_ffn_base, *hc_ffn_scale;
    const float *cmp_kv = nullptr, *cmp_gate = nullptr, *cmp_norm = nullptr, *idx_k = nullptr, *idx_k_norm = nullptr;
    const uint16_t* idx_proj = nullptr;  // bf16
    const float* engram_gate = nullptr;
    const float* freqs;  // [rope_dim / 2] this layer's rotary frequencies
  };

  const Model& m;
  const Hparams& hp;
  RtOptions opt;
  std::vector<void*> owned;  // device copies of the small weights
  const uint16_t* out_w = nullptr;  // head, bf16; null with split_head
  std::unique_ptr<SplitHead> split_head;
  // logits [M][n_vocab] on the home die of the normed x [M][n_embd], for what follows on s: verify's, decode's and the draft's
  void head_logits(const float* x, int M, float* y);
  const float* out_norm = nullptr;
  // the sequence state, per loaded layer (device)
  struct LayerState {
    float* win = nullptr;                          // window KV ring [window][head_dim]
    float *cmp_kv = nullptr, *cmp_score = nullptr; // compressor partial group [ratio][head_dim] (ratio > 1)
    float *comp = nullptr, *idx_k = nullptr;       // compressed KV, index keys [max_ctx / ratio][...] (KV sources)
    float *win_mark[kMarks] = {}, *cmp_mark[kMarks] = {}; // mark()'s copies: the ring; the partial group [kv | score]
  };
  std::vector<LayerState> S;
  int n_past_ = 0;
  int n_run = 0;  // the loaded layers: 0 .. n_run - 1
  void prefill_chunk(const std::vector<int32_t>& chunk);  // prompt tokens, no head
  // the prompt's tokens per chunk: --prefill-chunk, held to what the buffers take
  int chunk_tokens() const { return std::clamp(opt.prefill_chunk, 1, kChunk); }
  // RtOptions::prefill_by_layer: prompt tokens (all but the prompt's last), no head; false: stopped
  // by prefill_stop between two layers, and the sequence is where it was before the call
  bool prefill_layers(const std::vector<int32_t>& toks);
  // what a prompt token carries from one layer to the next, in pinned host memory, [token][...]:
  // the residual stream and the next block's pre-mix; an index source's selection for the layers
  // that use it (kind: 0 none, 1 every compressed position, 2 the rows); the candidate blocks
  struct LayerCarry {
    int cap = 0;  // tokens the buffers hold
    float *h = nullptr, *pre = nullptr;
    std::map<int, int*> topk;                    // [index source]
    std::map<int, std::vector<uint8_t>> topk_kind;
    uint8_t* cand = nullptr;
    std::vector<uint8_t> cand_on;
    // README step 224: the residual stream's copies from and to host memory on a stream of their
    // own (st), beside the compute (s). Per buffer slot a device stage each way: a unit's stream
    // lands in `in` while the unit before it computes and is taken from there by a device copy; its
    // result is put in `out` by a device copy and leaves from there.
    // Units alternate between the two slots, so unit k + 2 uses unit k's stages again. An event per
    // slot and hand-over keeps the two apart, each recorded by one stream and waited for by the other:
    //   ev_in     st: unit k's input is in `in`         before unit_take(k) reads it
    //   ev_taken  s:  unit k has read `in`              before unit_fetch(k + 2) writes it
    //   ev_out    s:  unit k's result is in `out`       before its copy to the host
    //   ev_left   st: the result has left `out`         before unit_back(k + 2) writes it
    // A layer ends with both streams empty (prompt_layer), so nothing is handed over between layers
    hipStream_t st = nullptr;
    float *in[2] = {nullptr, nullptr}, *out[2] = {nullptr, nullptr};
    float *pre_in[2] = {nullptr, nullptr}, *pre_out[2] = {nullptr, nullptr};  // the pre-mix, the same way
    int* topk_in[2] = {nullptr, nullptr};                                      // an index source's selection, in
    int stage_cap = 0;  // tokens a stage holds
    hipEvent_t ev_in[2] = {}, ev_taken[2] = {}, ev_out[2] = {}, ev_left[2] = {};
  } carry;
  void carry_stages(int unit_tokens);
  void carry_reserve(int T);
  void carry_begin(const std::vector<int32_t>& toks);  // layer 0's input into the carry
  // a prompt's units on the layer path. slot 0 / 1, alternating from unit to unit: the unit's
  // tokens' rows start at 0 / kChunk / 2 of the per-token buffers (the halves of a chunk), and it
  // uses that one of LayerCarry's two stages
  struct PromptUnit {
    int t0, n, slot;
    int base() const { return slot == 1 ? kChunk / 2 : 0; }  // its first row in the per-token buffers
  };
  std::vector<PromptUnit> prompt_units(int T, int* last_chunk_unit) const;
  // a prompt on the layer path, as the functions of a unit see it (rt_prefill.cpp)
  struct PromptPass {
    const std::vector<int32_t>& toks;
    std::vector<PromptUnit> units;
    bool load;       // each layer's experts are loaded first (--prefill-load)
    bool replies = false;  // the cache goes by the conversation's replies, and the prompt is not counted (step 420)
    int last_chunk;  // the tokens of the prompt's last chunk (the draft's rings are seeded from them)
    int L;           // the layer in work
    std::vector<int32_t> hs;  // an engram layer: the history up to the last token whose rows are read
    int rows_next = 0;        // an engram layer: the first unit whose rows are not read yet (unit_rows)
    int full_tokens = 0;      // the tokens this layer ran in full (front and back), set by prompt_layer
    int compress_tokens = 0;  // the tokens it ran through the compressor only (a kv source, step 362)
  };
  int prompt_first_token(const PromptPass& p, int L) const;  // the first token layer L must run, a kv source in full (steps 347, 362)
  int prompt_margin(const PromptPass& p) const;  // the tokens at the prompt's end the draft or the cache reads (step 352)
  int prompt_first_unit(const PromptPass& p, int L) const;  // the unit of that token
  // Step 393. How much of a layer some tokens run. The last token of a prompt runs alone (decode),
  // so nobody reads what the last layer gives for the tokens before it: later tokens read their
  // window KV there, the draft the layer's input, and the cache which experts the router picks
  enum class LayerPart {
    all,
    router,  // up to the router and its lists on the host, for ExpertCache::observe: no expert runs
    window   // the window KV (and the draft's hidden, the layer's input)
  };
  LayerPart prompt_part(int L, bool counted) const;  // of layer L for prompt tokens before the last; counted: the cache counts them
  bool shared_away(const PromptPass& p, int L) const;       // layer L's shared expert runs on the other dies (step 372)
  bool unit_counted(const PromptPass& p, const PromptUnit& u) const;  // the cache counts the unit's experts
  void unit_at(const PromptUnit& u);
  void unit_fetch(const PromptPass& p, int k);
  void unit_take(const PromptUnit& u);
  void unit_compress(const PromptPass& p, int k);  // in place of a front and a back: only the compressor (step 362)
  void unit_rows(PromptPass& p, int k);  // an engram layer's rows of the units up to k (step 369)
  static int rows_part(int k) { return k / 2 % 2; }  // which chunk of erows unit k's rows are in
  void unit_front(PromptPass& p, int k);
  void unit_back(const PromptPass& p, int k);
  void prompt_layer(PromptPass& p);  // every unit through layer p.L
  // RtOptions::prefill_load. The borrowed slots (on the dies other than the home die, the
  // placement's lowest-ranked pairs there, the dies in turn), which of them are free, and what
  // each layer has in them. All of it changes only between two layers, after a synchronize
  struct PromptLoads {
    bool tried = false;
    struct Slot { int die, slot; PairKey key; };  // key: the pair the slot holds between prompts
    std::vector<Slot> slots;
    std::map<TableEntry, int> index;      // a slot as table_entry(die, slot) -> its index in slots
    std::vector<std::deque<int>> free;    // [index in dies]
    std::vector<int> tag;                 // [slot index]: the layer a load in flight is for (n_layer: its own pair, back)
    std::vector<int> waiting;             // [layer, or n_layer]: loads not finished
    struct Held { PairKey key; int slot; TableEntry was; };  // slot: an index in slots; was: the pair's table entry outside the prompt's layer (kOnCpu, or its slot: on the home die, or one a swap has just filled)
    std::vector<std::vector<Held>> held;  // [layer]: loaded or loading for it
    std::unique_ptr<ExpertLoader> loader;
    int refilled = 0;                     // with a cache: slots that got another expert than they lent
    long loads = 0, short_of = 0;         // this prompt: loads started; pairs left to the CPU for want of a free slot
    long adopted = 0;                     // this prompt: loaded pairs the cache kept in place (step 373)
    double wait_ms = 0, back_ms = 0;      // the host waiting for a layer's loads; for the borrowed pairs at the end
    bool home_idle = false;               // the layer whose loads are in the table has no pair on the home die (step 359)
  } prompt_loads;
  // Step 372. With --prefill-load a layer's shared expert runs on the other dies, each taking a part
  // of a unit's tokens behind its routed experts of the unit, and the output comes home with their rows:
  // die 0's own work is what a long prompt waits for, and the other dies are busy half of the time. (All of a
  // unit on one die gained less than half as much: that die was then the last one more often.) A
  // layer's weights come from host memory with its loads (shared_load), while the layer before
  // runs from the die's other place for them. Only where die 0 is what a layer waits for
  // (shared_away): in a layer of few units the loads are, and the weights only make them longer.
  // Generation runs the shared expert on the home die.
  struct SharedAway {
    struct Bufs {  // what a unit's tokens go through
      Codes a{}, b{};  // the input and the activations as codes
      float *gate = nullptr, *up = nullptr, *act = nullptr, *y = nullptr;
    };
    struct OnDie : Bufs {
      int die = -1;                               // index in dies
      uint8_t* w[2] = {nullptr, nullptr};         // a layer's weights: the even layers', the odd ones'
    };
    static constexpr int kMinUnits = 16;  // a unit is ~18 ms of die 0, a layer's loads ~300 ms from the page cache, ~200 direct
    std::vector<OnDie> on;     // empty: not possible here
    uint8_t* h_w = nullptr;    // every layer's weights, pinned
    size_t layer_bytes = 0;    // of one layer in it
    float* h_y = nullptr;      // [kChunk][n_embd] pinned: the outputs on their way home
    bool now = false;          // the layer in work runs it away from the home die
    // die i's part of a unit's M tokens (index in dies): whole tiles of the kernel's 16 inputs
    struct Part { const OnDie* at = nullptr; int t0 = 0, n = 0; };
    Part part(int i, int M) const {
      const int n_on = (int)on.size(), tiles = (M + 15) / 16;
      for (int k = 0; now && k < n_on; k++)
        if (on[k].die == i) {
          const int a = std::min(M, tiles * k / n_on * 16), b = std::min(M, tiles * (k + 1) / n_on * 16);
          return b > a ? Part{&on[k], a, b - a} : Part{};
        }
      return {};
    }
  } sh;
  struct SharedW { Fp8W gate, up, down; };
  SharedW shared_at(int L, uint8_t* base) const;  // layer L's three matrices as they lie in a block at base
  void setup_shared_away();
  void shared_load(int L);      // layer L's weights to the other dies; between two layers
  void shared_expert(const SharedW& w, int L, const float* x, const SharedAway::Bufs& b, int M, hipStream_t st);
  bool load_begin();            // false: not possible here (no placement, no slots)
  using SlotsByDie = std::vector<std::vector<PromptLoads::Slot>>;  // [index in dies]
  // without a cache: the slots of the placement's last pairs (its least used), `want` at most,
  // not the home die's when there are other dies
  SlotsByDie placement_last_slots(size_t want);
  // start the load of (layer, expert) into borrowed slot i, through the cache's loader when
  // there is a cache; load_wait(tag) returns when every load started under that tag is done
  void load_start(int i, int tag, int layer, int expert);
  void load_submit(int L);      // start the loads of layer L's missing experts
  double load_cost(int die) const;  // a load's time on that die, 1 for a die with a bus link to itself (step 361)
  void load_wait(int tag);
  void loads_into_table(int L) { load_table(L, true); }     // layer L's loaded experts are found on their dies from here
  void loads_out_of_table(int L) { load_table(L, false); }  // they are not any more, and their slots are free
  void load_table(int L, bool on);                          // for the two above only
  // step 373, with a cache, before loads_out_of_table(L): the cache keeps those of layer L's loaded
  // pairs it wants where they are (ExpertCache::adopt) and gives a slot of its own for each; the
  // borrowed slots' record follows
  void load_adopt(int L);
  // everything back as load_begin found it (L_on: the layer in the table, or -1). With a
  // cache: the slots get the experts the prompt used most instead (step 230)
  void load_end(int L_on);
  bool has_engram = false;  // an engram layer among the loaded ones (else no rows are fetched)
  int mark_past[kMarks] = {-1, -1, -1};  // mark()'s positions
  std::vector<int32_t> tokens_;  // all tokens so far
  hipStream_t s;
  std::vector<LayerW> W;
  void* fp8_buf = nullptr;  // all fp8 weights + scales
  std::vector<size_t> fp8_off;  // each tensor of the fp8 file in it (rows padded: fp8_row_stride)
  float* freqs_buf = nullptr;
  std::unique_ptr<CpuMoeKernel> cpu_moe;
  // Routed experts on GPUs: per die a pool of expert slots (placement die i = opt.moe_dies[i]).
  // Each layer, a dispatch kernel splits the chosen experts into one list per die and one for
  // the CPU. No die waits for the host: the home die runs its list on a second stream next to
  // the shared expert; every other die gets the staged block (x + lists) through pinned host
  // memory as soon as it is there, reads its count on the device (0: exits early) and sends its
  // result back the same way, ordered by events. The host only runs the CPU's misses. The parts
  // are summed in a fixed order (an idle die contributes exact zeros).
  struct Die {
    int dev = -1;
    ExpertPool pool;
    void* scratch = nullptr;
    // another die only:
    hipStream_t st = nullptr;
    hipEvent_t done = nullptr;
    char* d_in = nullptr;        // the staged block on dev
    float *d_y = nullptr, *h_y = nullptr;
    hipEvent_t done_more = nullptr;  // a short forward's rows past the early copy are in h_y (step 97)
    hipEvent_t taken = nullptr;      // a chunk's rows have left h_y for the home die (step 350)
    // a prompt's units (README step 219): a unit's rows are copied back by moe_finish, when
    // the counts are known, and the next unit's moe_launch comes before that. The rule on the die's
    // one stream: a unit's copy back stands before the next unit's experts. Behind them, the home
    // die waited one run of a die's experts for rows that were ready (4% slower). So a
    // launch that finds a copy back owed is held, and runs when that copy back is issued. Two units
    // are in work at a time (front(u0) front(u1) back(u0) front(u2) ...), so one launch is held at
    // most; a second is an error.
    int copies_owed = 0;                 // units launched whose copy back is not issued yet
    std::function<void()> held_launch;   // the launch waiting for the copy back before it
    void launch_after_copy_back(std::function<void()> launch) {  // moe_launch
      if (!copies_owed) {
        launch();
      } else {
        if (held_launch) throw std::runtime_error("a die's second held launch: more than two units in work");
        held_launch = std::move(launch);
      }
      copies_owed++;
    }
    void copy_back_issued() {  // dies_copy_back, after it put the copy on the stream
      copies_owed--;
      if (held_launch) std::exchange(held_launch, nullptr)();  // emptied first: the launch may be followed by the next hold
    }
  };
  std::vector<Die> dies;
  // the home die does the dense work (opt.gpu); the other dies only run experts
  const PairKeys pairs;  // a pair (a layer's expert) and its key: the index of its entry in h_table, and the cache's key (src/kernels.h)
  bool is_home(const Die& d) const { return d.dev == opt.gpu; }
  // The device that HIP calls on this thread go to. Work on another die is use(d) ... use_home():
  // the runtime's own streams, events and buffers are the home die's. (A die's index once stood
  // for its device in such a call: wrong unless --gpu 0.)
  void use_home() const;
  void use(const Die& d) const;
  bool has_other_dies() const {
    for (const Die& d : dies)
      if (!is_home(d)) return true;
    return false;
  }
  std::vector<TableEntry> h_table;       // [pair key]: host copy of d_table (the cache edits it)
  std::unique_ptr<ExpertCache> cache;
  Placement placement;
  // h_table to the device: one layer's entries, or all of them (-1). Only between forwards:
  // a kernel reads d_table
  void upload_table(int L = -1);
  TableEntry* d_table = nullptr;  // [n_layer][n_expert]: a table entry (src/kernels.h)
  hipEvent_t ev_staged;         // the block (x, router outputs, lists) is in host memory
  hipStream_t s_local = nullptr;  // home die: its own expert list, next to the shared expert
  hipEvent_t ev_dispatched = nullptr, ev_local = nullptr;
  // a short forward: the other dies' results copied into the home die as each finishes (moe_launch)
  hipStream_t s_gather = nullptr;
  hipEvent_t ev_gathered = nullptr;
  // Step 350, a chunk's forward: the dies' rows into the home die on the gather
  // stream too, beside the next unit's front, not in the main stream between two units' work
  // (31 MB a unit of 256 tokens). ev_combined: the main stream has read the rows of the unit
  // before (the buffer is one); ev_rows_home: this unit's rows are all there. Die::taken: its
  // host buffer has been read (the die's next copy to the host waits for it)
  hipEvent_t ev_combined = nullptr, ev_rows_home = nullptr;
  // A short forward (step 307): the copies of the dies' rows into the home die are
  // issued when the lists are on the host, by the counts (dies_copy_back), and by a thread of
  // their own: issued by the main thread, their HIP calls stood between the lists and the CPU's
  // experts and cost more than the order gained (-2.5%). The main thread hands the thread a job
  // and goes on to the CPU's experts; before it queues its wait for ev_gathered (dies_gather) it
  // waits until the thread has recorded that event.
  struct GatherJob {  // the copies in the order to issue them: each after its die's event
    int n = 0;
    void* dst[kMoeMaxDies];
    const void* src[kMoeMaxDies];
    size_t bytes[kMoeMaxDies];
    hipEvent_t done[kMoeMaxDies];
    int layer = -1, die[kMoeMaxDies];  // for the trace
  };
  std::thread gather_thr;               // started with the first job
  std::mutex gather_mu;                 // guards gather_job, gather_has, gather_stop
  std::condition_variable gather_cv;
  GatherJob gather_job;
  bool gather_has = false, gather_stop = false;
  std::atomic<bool> gather_issued{true};  // the job's copies and ev_gathered are on the gather stream
  std::exception_ptr gather_error;        // a HIP call of the thread failed (read after gather_issued)
  void gather_loop();
  bool early_gather = false;  // this layer is a short forward: the dies' copies to the host were issued by moe_launch
  static constexpr int kEarlyGatherMaxM = 8;
  // README step 97: a short forward's early copies take this many rows per token and die (of up to
  // n_expert_used). 3 because a die holds ~1.5 of a token's experts on average: at 3 only 3.5% of the
  // dies' results needed a second copy when it was chosen (docs/steps.md, step 97)
  int early_rows_per_tok = 3;
  // the rows of one die that moe_launch's copy takes for a forward of M tokens (a row per
  // pair, of which a die may hold up to n_expert_used per token). A die with more rows than this
  // gets a second copy (dies_copy_back, dies_gather).
  int early_rows(int M) const { return M * std::min(hp.n_expert_used, early_rows_per_tok); }
  long n_gather_dies = 0, n_gather_more = 0;  // (die, layer) of short forwards; those with a second copy
  // a short forward's lists sit in the last kEarlyGatherMaxM tokens' list slots, next to x: one copy
  size_t short_lists_off() const { return moe_lists_bytes - (size_t)kEarlyGatherMaxM * kMoeListStride * sizeof(MoeList); }
  void setup_experts();
  void mark_state(bool restore, int slot);  // for mark() and rewind() only: they say which
  void alloc_request_buffers();  // the marks' copies, verify's backups, the layer path's stages: at startup

  // Device scratch, a row per token of a chunk: [kChunk][...]. E = n_embd, HC = hc_mult.
  // The residual stream (block_pre, block_post), HC copies of it per token:
  //   h, h2     [HC][E]   the stream, and where a sublayer writes the next one; the two then change
  //                       places (twice a layer), so h is always the current stream
  //   pre       [HC]      how the copies mix into the attention's input: the layer before made it
  //   mixes     [2+HC][HC] raw mixes of a sublayer, which k_hc_split_pre turns into the three below
  //   a_pre     [HC]      from the attention's mixes: how the copies mix into the FFN's input
  //   a_post, a_comb      [HC], [HC][HC]: how the attention's output, and the copies, make the next stream
  //   f_pre, f_post, f_comb  the same from the FFN's mixes; f_pre becomes the next layer's pre
  float *h, *h2, *pre, *a_pre, *a_post, *a_comb, *f_pre, *f_post, *f_comb, *mixes;
  // A sublayer (attention; the experts read d_moe.x in place of x):
  //   x         [E]       the attention's input, normalized
  //   t1, qr    [q_lora]  the low-rank query, before and after its norm; the indexer reads qr too
  //   q, o      [n_head][head_dim]  the queries; the attention's result per head
  //   kvv       [head_dim]  the token's row for the window (key and value are one)
  //   oa        [o_groups][o_lora]  the output projection's low-rank middle
  //   y         [E]       the sublayer's output
  //   ysh       [E]       the shared expert's output, before the routed experts' are added
  // Not a row per token: logits_d [kMaxChunk][n_vocab], a verify chunk's; partial, the f32 and
  // bf16 GEMVs' partial sums
  float *x, *t1, *qr, *q, *kvv, *o, *oa, *y, *ysh, *logits_d, *partial;
  RowPick* next_d = nullptr;  // a verify chunk's greatest logits (README step 88)
  std::vector<RowPick> verify_picks_;  // on the host
  std::vector<float> verify_logits_;  // [chunk][n_vocab], with keep_verify_logits
  // activation codes + scales for the GEMVs, two sets: A holds a layer input (x) that several
  // GEMVs read, B the intermediate ones (qr, o, oa, act, engram rows); up to 32768 values each
  Codes A, B;
  // The compressor, a row per token: cmp_kvn [head_dim] the row it adds to its group, cmp_sc
  // [head_dim] that row's scores. For the one group a token closes: lat [head_dim] the group's
  // latent, ik [idx_dim] its index key
  float *cmp_kvn, *cmp_sc, *lat, *ik;
  // The indexer, one query at a time (a unit's slices: the *_m ones below): iq [idx_heads][idx_dim]
  // the query, iw [idx_heads] the heads' weights, iscore [max_ctx] a score per compressed position
  float *iq, *iw, *iscore;
  // The experts, a row per token: gate, up, act [n_ff_exp] inside the shared expert; router_logits
  // [n_expert]; rw, rids [kMoeIdStride] the chosen experts' weights and ids
  float *gate, *up, *act, *router_logits, *rw;
  float *erows, *ekv;  // the engram: its table's rows of the tokens; [HC + 1][E] its HC keys, then the value
  int *rids, *iota;    // iota: 0, 1, 2, ..., the selection when every compressed position is attended to
  static constexpr int kIdxSlice = 32;  // queries per launch of a unit's indexer (README step 221)
  int* itop_pos = nullptr;  // k_topk_m's scratch, [slice][kTopkChunks][idx_topk], and its scores
  float* itop_val = nullptr;
  float *iscore_m = nullptr, *iq_m = nullptr, *iw_m = nullptr;  // [slice][..]; iscore_m: idx_m_floats in all
  size_t idx_m_floats = 0;
  bool cmp_unit = false;       // attention() -> attn_prep: tokens from cmp_head on are compressed with the unit
  int cmp_head = 0;
  bool cmp_check = false;      // DS_CMP_CHECK
  long cmp_check_units = 0, cmp_check_groups = 0, cmp_check_bad = 0;
  float *lat_m = nullptr, *ik_m = nullptr;  // [kChunk][head_dim], [kChunk][idx_dim]
  bool idx_unit = false;  // attention() -> attn_prep: leave such tokens' indexer to the unit
  int idx_t = 0;          // the token's index in the unit
  int idx_defer = -1, idx_defer_end = 0;  // attention(): the first token of the unit whose indexer runs with the unit's (-1: none)
  int idx_cand_from = -1;  // of those, the first whose query has candidate blocks (step 348; -1: none); all after it have
  double load_shared_cost = 0;  // DS_LOAD_COST=X: load_cost of a die that shares its card's link (tests; 0: the measured ones)
  std::map<int, int*> topk_buf;  // [index source] its selection buffers, [kChunk][idx_topk]
  // [token of the chunk][index source] its selection (topk_buf or iota)
  std::vector<std::map<int, const int*>> topk_cur = std::vector<std::map<int, const int*>>(kChunk);
  // candidate blocks (the reference's two-level top-k, > 16k positions): per token of the chunk,
  // the candidate source's keep mask [max_ctx / block + 1], or null when every block is kept
  std::vector<const uint8_t*> cand_cur = std::vector<const uint8_t*>(kChunk, nullptr);
  uint8_t* cand_keep = nullptr;  // [kChunk][max_ctx / block + 1]
  float* cand_bscore = nullptr;  // [max_ctx / block + 1]
  int* cand_bidx = nullptr;      // [cand_topk_blocks]
  float* cand_bscore_m = nullptr;  // the same for a slice of queries (step 348): [kIdxSlice][max_ctx / block + 1]
  int* cand_bidx_m = nullptr;      // [kIdxSlice][cand_topk_blocks]
  uint8_t* idx_check_keep = nullptr;  // DS_IDX_CHECK: a slice's keep masks made one by one
  // the routed experts' inputs, staged together so one copy moves them (device and pinned host):
  // lists [kChunk][kMoeListStride] (per token: the dies', then the CPU's), then x [kChunk][n_embd];
  // a chunk of M copies the lists and its M rows of x
  struct MoeIn { MoeList* lists; float* x; } d_moe, h_moe;
  size_t moe_lists_bytes = 0;
  size_t moe_block_bytes(int M) const { return moe_lists_bytes + (size_t)M * hp.n_embd * 4; }
  float *h_yr, *h_erows, *att_scratch;
  // the expert output rows, compact per place ([place][kChunk * k][n_embd], place = die
  // index, n_dies = the CPU), and each token's rank -> (place, index) from the dispatch
  float* canon_rows = nullptr;
  float* place_rows(int p) const { return canon_rows + (size_t)p * kChunk * hp.n_expert_used * hp.n_embd; }
  int* canon_where = nullptr;

  FILE* route_log = nullptr;
  int* d_route = nullptr;     // [kChunk][n_layer][16] this forward's expert ids (device), then the weights
  int route_step = 0;         // forwards logged so far
  bool in_prefill = false;
  void write_route_records(const int32_t* toks, int M);

  // verification (verify / commit)
  bool verifying = false;
  bool cache_observe = true;  // false: moe_finish does not count this forward's experts for the cache
  bool chunked = false;  // in forward_chunk: per-token draft hiddens go to dspark->hid_chunk
  int verify_p0 = 0, verify_m = 0;
  int ring_n = 0;  // slots of each layer's window ring: window + kChunk (README step 66)
  // compressor partial groups (ratio > 1): a later rejected position can overwrite the slot of a
  // kept one (same pos % ratio), so each chunk position's row is kept, and the state before the
  // chunk; commit rebuilds every slot from the last kept position writing it
  std::map<int, float*> cmp_rows;     // [L] [kv | score][kMaxChunk][head_dim]: the chunk's two projections
  std::map<int, float*> cmp_backup;   // [L] [kv | score][ratio][head_dim]

  int pos = 0;  // position of the current step
  int32_t token = 0;

  // M rows at once (a chunk of tokens): every row as a single-row call would give, bit for bit
  void quant(const float* xin, int n, Codes c, int M = 1, hipStream_t st = nullptr);
  void gemv8(const Fp8W& w, Codes c, float* yout, int rows_per_group = 0, int M = 1, hipStream_t st = nullptr);  // st: nullptr: the main stream
  // the chunk's M tokens are at positions pos .. pos + M - 1; per-token buffers are [M][...]
  void attention(int L, const float* xin, float* out, int M = 1);
  void compress_token(int L, const float* cmp_kvn, const float* cmp_sc);  // the token at pos, a kv source
  void compress_project(int L, const float* xin, int M);
  void window_only(int L, const float* xin, int M);    // the window KV without the attention (step 393)
  void compress_only(int L, const float* xin, int M);  // a kv source's compressed KV without its attention (step 362)
  void compress_unit(int L, int p0, int t0, int M);                        // tokens t0 .. M - 1 of a unit (README step 222)
  void compress_unit_check(int L, int p0, int t0, int M);
  void idx_unit_check(int L, const float* xin, int p0, int t0, int n, bool cands);            // DS_IDX_CHECK, called by attention()
  void attn_core_check(int L, int p0, int t0, int n, const float* comp, float scale);  // DS_ATTN_CHECK, called by attention()
  void attn_prep(int L, int t, const float* x_t, Codes qr_t, int& K, const int*& topk, const float* cmp_kvn, const float* cmp_sc);
  std::vector<int> att_K;            // per token of the chunk: its compressed keys (README step 67)
  std::vector<const int*> att_topk;  // and their top-k list
  bool attn_check = false;           // DS_ATTN_CHECK: the batched attention against one-token launches
  float* attn_check_buf = nullptr;
  long attn_check_calls = 0, attn_check_tokens = 0, attn_check_bad = 0;
  bool idx_check = false;            // DS_IDX_CHECK: a unit's indexer against one-query launches (README step 221)
  int* idx_check_buf = nullptr;
  long idx_check_tokens = 0, idx_check_bad = 0, idx_check_cands = 0, idx_check_masks = 0;  // (cands: of the queries, with candidate blocks; masks: the source's, compared too)
  // the routed + shared experts of the chunk's M tokens (x [M][E] staged in d_moe.x)
  void moe_launch(int L, int M, bool router_only = false);  // GPU: router .. the dies' experts, shared expert
  void moe_staged();  // host: waits for the router's lists (and x)
  void moe_lists_back();  // a short forward's lists: the pointers moe_launch moved
  void moe_finish(int L, float* out, int M, Taps* taps);  // host: the CPU's experts, then the sum
  int cpu_experts(int L, int M);  // the experts no die holds, on the CPU (rt_moe.cpp)
  // the dies' rows back to the home die, the two parts of it that moe_finish does (rt_moe.cpp)
  std::vector<char> dies_copy_back(int M, const std::vector<int>& n_rows);
  void dies_gather(int M, const std::vector<int>& n_rows, const std::vector<char>& more);
  // what moe_finish reports with --trace and --profile (rt_moe.cpp); neither changes the computation
  void trace_dies_experts(int L, int M);
  void report_cpu_experts(int L, int M, bool any_cpu, size_t mk0, Clock::time_point t_cpu0, Clock::time_point t_cpu1,
                          Clock::time_point t_copied);
  void block(int L, Taps* taps, int M = 1);
  void block_pre(int L, Taps* taps, int M, LayerPart part = LayerPart::all);  // up to the routed experts started
  void block_post(int L, Taps* taps, int M);  // the CPU's experts onwards
  void block_post_part(int L, int M, LayerPart part);  // in its place when block_pre ran a part of the layer

  // A prompt chunk in two halves (CPU/GPU overlap, step 38): while the host
  // computes one half's CPU experts, the GPU runs the other half's attention. set_half() points
  // every per-token buffer at the half's first token (tok_ptrs), gives it its own residual
  // stream pair (h/h2 swap per sublayer) and its own events; tok_base offsets the per-token
  // indexer tables.
  struct TokPtr { void** p; size_t bytes; };  // a per-token buffer and its bytes per token
  std::vector<TokPtr> tok_ptrs;
  int tok_base = 0, cur_half = -1;
  float *half_h[2] = {}, *half_h2[2] = {};
  struct HalfEvents { hipEvent_t staged, dispatched, local; std::vector<hipEvent_t> done; } half_ev[2];
  void shift_tokens(int t0);
  void set_half(int i, int t0);  // i = -1: back to whole-chunk addressing
  void engram(int L, int M = 1);
  void fetch_engram_rows(const std::vector<int32_t>& chunk, int p0);
  // a forward's engram rows, fetched once layer 0 is queued (README step 73): the host would
  // otherwise fetch them while the GPU idles; the first engram layer is 1
  std::vector<int32_t> engram_pending;
  int engram_p0 = 0;
  hipStream_t s_engram = nullptr;  // their copy, so a copy queued behind a background load only
  hipEvent_t ev_engram = nullptr;  // delays the engram layer that reads it
  bool engram_copied = false;      // s still has to wait for ev_engram
  hipEvent_t ev_rows[2] = {};      // the layer path: a unit's rows are in erows, by its slot (unit_rows)
  int engram_part = -1;            // the chunk of erows engram() reads; -1: the layer's own
  void fetch_engram_pending();
  // the greedy next token after each; head = false: no logits (prompt chunks), an empty vector
  std::vector<int32_t> forward_chunk(const std::vector<int32_t>& toks, bool head = true);
  void tap(Taps* taps, const char* name, const float* d, const std::vector<int64_t>& ne);
  void mark(const char* group);
  std::vector<std::pair<const char*, hipEvent_t>> marks;
  std::vector<int> mark_layer;  // the layer of each mark (trace)
  // a prompt chunk's half and part of each mark (trace, README step 212): half * 2 + part (0 = a
  // layer's front, block_pre; 1 = its back, block_post), or -1 outside the two halves
  std::vector<int> mark_part;
  int cur_part = 0;
  std::vector<int> mark_unit;  // the unit of each mark (trace): trace_unit() then
  std::vector<double> mark_host;  // host time each mark was issued, us since trace_epoch (trace; README step 65)
  // host-bound estimate (trace, generation): time in groups whose next group started on the GPU
  // within 30 us of being issued (the GPU had run dry), by that next group's name; the lag histogram
  std::map<std::string, double> hb_by_next;
  double hb_total_us = 0, gen_gpu_us = 0;
  long lag_hist[6] = {};
  int cur_layer = -1;
  std::vector<hipEvent_t> ev_pool;
  // trace state
  std::string trace_path;
  Clock::time_point trace_epoch;
  // a point in time on the trace's scale: microseconds since the trace began
  double trace_us(Clock::time_point t = Clock::now()) const { return std::chrono::duration<double, std::micro>(t - trace_epoch).count(); }
  struct TraceEv { std::string name; int tid; double ts, dur; std::string args; };
  std::vector<TraceEv> trace_evs;
  // host time of the step's first mark on die 0: issued at step_t0_us, but it may run later. In
  // generation each layer's wait for the staged lists bounds it from above (the host wakes just
  // after the GPU passes tr_staged); the smallest bound of the step is used (else the issue time).
  // A prompt's step has a better one, home_base: in chunks the host comes to every staged block
  // late, from the CPU's experts, and die 0's row stood 14-24 ms after the other dies'
  double step_t0_us = 0, step_anchor_us = 0;
  hipEvent_t home_base = nullptr;  // on the main stream at the step's start, waited for
  double home_base_us = -1;        // the host's time then; -1: not a prompt's step
  hipEvent_t tr_staged = nullptr;
  hipEvent_t tr_staged_half[2] = {nullptr, nullptr};  // a prompt chunk's halves: one each, as ev_staged (step 212)
  hipEvent_t tr_stg() const { return cur_half >= 0 ? tr_staged_half[cur_half] : tr_staged; }
  // " A" / " B" in a prompt chunk's half, "" elsewhere: the suffix of its spans' names
  const char* half_tag() const { return cur_half == 0 ? " A" : cur_half == 1 ? " B" : ""; }
  struct DieTrace {
    hipStream_t st = nullptr;
    hipEvent_t base = nullptr;
    double base_us = 0;
    std::vector<hipEvent_t> pool;
    size_t used = 0;
    // experts: a die's experts of a layer (args: how many, and pairs), on its stream.
    // rows_out: their rows copied to the host, on the same stream. rows_in: those rows copied
    // into the home die, on the gather stream. other: has its name in `name` (trace_begin, trace_end)
    enum Kind { experts, rows_out, rows_in, other };
    struct Span {
      int L;
      hipEvent_t a, b;
      std::string args;
      int half = -1;
      Kind kind = experts;
      int die = -1, unit = -1;  // unit: trace_unit()
      double issued_us = 0;     // when the host put it on the stream
      std::string name = {};
    };
    std::vector<Span> spans;
  };
  // a block of the trace as trace_deps sees it: its place in trace_evs
  struct TraceBlock { size_t ev; int unit, die; DieTrace::Kind kind; double issued_us; };
  std::vector<DieTrace> die_trace;  // per die
  DieTrace gather_trace;            // the gather stream (rows_in); placed by the home die's marks
  hipEvent_t trace_ev(DieTrace& t);  // an event from t's pool (current device = its)
  hipEvent_t trace_ev(int die) { return trace_ev(die_trace[die]); }
  // a span of any work on die `die`'s stream (the home die's: its second one), or with die = kGather on
  // the gather stream: a = trace_begin(die), the work, trace_end(die, a, name). Without a trace: nothing.
  // The current device is the stream's. Every one is in the trace at the end of its step or draft
  static constexpr int kGather = -1;
  hipEvent_t trace_begin(int die);
  void trace_end(int die, hipEvent_t a, const std::string& name);
  void trace_spans(hipEvent_t home_ev, double home_us, std::vector<TraceBlock>* blocks = nullptr);
  void trace_split_head();         // the split head's parts as such spans
  bool trace_drafting = false;     // the head runs for the draft: its spans are "draft.head"
  // work on the main stream outside a step's marks (the commit, the draft's window after a prompt):
  // trace_home(name) where each part begins, trace_home("") at the end, and trace_home_done() as
  // soon as the host has waited for the stream
  void trace_home(const char* name);
  void trace_home_done();
  std::vector<std::pair<const char*, hipEvent_t>> home_marks;
  DieTrace home_trace;             // (only its events)
  // a prompt's units in the order of their launches, counted from the step's start: a half's
  // is the one it last launched (moe_launch); -1 outside the halves
  int trace_units = 0, trace_half_unit[2] = {-1, -1};
  int trace_unit() const { return cur_half < 0 ? -1 : trace_half_unit[cur_half]; }
  // an arrow between two of trace_evs; leaves: when it leaves the first (its end, or before)
  struct TraceFlow { const char* name; size_t from, to; double leaves; };
  std::vector<TraceFlow> trace_flows;
  // an input of a block. from: the block of trace_evs that made it, or -1 (no arrow)
  struct TraceInput { std::string name; double ready; long from; const char* arrow; };
  void trace_inputs(size_t to, const std::vector<TraceInput>& in);  // the arrows, and "held by"
  // a prompt's loads (--prefill-load): the loads of layer L, submitted together (submit: that
  // block), and the layer that waited for them (user), which came after another (before)
  struct LoadGroup { int L; long submit = -1, user = -1, before = -1; };
  std::vector<LoadGroup> trace_load_groups;
  int trace_load_group = -1;  // of the loads being submitted
  void trace_loads(const std::vector<ExpertLoader::LoadSpan>& loads);
  void trace_deps(const std::vector<TraceBlock>& blocks, const std::vector<size_t>& mark_ev);
  void trace_step_begin();
  void trace_step_end();
  void trace_write();
  // GPU memory ledger (README step 60): each device's used memory (total - free, the driver's
  // view) after each startup phase; printed at the end of the constructor
  std::vector<int> mem_devs;
  std::vector<std::pair<std::string, std::vector<size_t>>> mem_snaps;
  std::vector<size_t> mem_total;
  void mem_mark(const char* phase);
  void mem_report() const;
};
