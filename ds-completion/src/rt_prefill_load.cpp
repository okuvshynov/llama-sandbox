// The prompt's loads (--prefill-load; README steps 216, 219, 230, 231): before a layer of the
// prompt runs, the experts of that layer that no die holds are loaded into borrowed slots, and
// the slots are given back when the prompt ends. Runtime::prefill_layers (rt_prefill.cpp) drives it:
// load_begin, then per layer load_submit / load_wait / load_table, then load_end. The state is
// Runtime::ll (LayerLoad, rt.h).
#include "rt.h"

#include <chrono>
#include <thread>

// README step 216. The slots a prompt borrows: 2 x n_expert of them (a layer misses at most
// n_expert, and the next layer's loads run while a layer computes), the placement's last pairs
// on the dies other than the home die (its experts slow its dense work, step 213).
Runtime::SlotsByDie Runtime::placement_last_slots(size_t want) {
  const int X = hp.n_expert;
  SlotsByDie per(dies.size());
  const std::vector<std::pair<int, int>> ranked = read_placement(opt.placement);
  const bool others = has_other_dies();
  size_t n = 0;
  for (size_t i = ranked.size(); i-- > 0 && n < want;) {
    const int key = pairs.key(ranked[i].first, ranked[i].second);
    if (ranked[i].first >= hp.n_layer || ranked[i].second >= X || !on_die(h_table[key])) continue;
    const int die = entry_die(h_table[key]);
    if (others && is_home(dies[die])) continue;
    per[die].push_back({die, entry_slot(h_table[key]), key});
    n++;
  }
  return per;
}

bool Runtime::load_begin() {
  const size_t want = 2 * (size_t)hp.n_expert;
  SlotsByDie per(dies.size());
  bool picked = false;
  if (cache) {  // step 230: the cache's least used experts lend their slots, chosen anew for every prompt
    picked = true;
    for (const ExpertCache::Lent& l : cache->lend(want)) per[l.die].push_back({l.die, l.slot, l.key});
  }
  else if (!ll.tried) {  // step 216: the placement's last pairs, chosen once
    ll.tried = true;
    if (!opt.placement.empty() && !dies.empty()) {
      picked = true;
      per = placement_last_slots(want);
    }
  }
  if (picked) {
    size_t n = 0;
    for (const auto& p : per) n += p.size();
    ll.slots.clear();
    ll.index.clear();
    for (size_t k = 0; n > 0; k++)  // the dies in turn: a layer's loads and its pairs spread over them
      for (auto& p : per)
        if (k < p.size()) ll.slots.push_back(p[k]), n--;
    for (size_t i = 0; i < ll.slots.size(); i++) ll.index[table_entry(ll.slots[i].die, ll.slots[i].slot)] = (int)i;
    if (!ll.slots.empty() && !ll.loader && !cache) {  // (with a cache: its loader, step 231)
      std::vector<ExpertPool*> pools;
      pools.reserve(dies.size());
      for (Die& d : dies) pools.push_back(&d.pool);
      ll.loader.reset(new ExpertLoader(m, pools, false));
      if (!trace_path.empty()) ll.loader->trace_on = true;
      use_home();
    }
  }
  if (ll.slots.empty()) return false;
  ll.free.assign(dies.size(), {});
  ll.tag.assign(ll.slots.size(), -1);
  ll.waiting.assign(hp.n_layer + 1, 0);
  ll.held.assign(hp.n_layer, {});
  ll.loads = ll.short_of = 0;
  ll.wait_ms = ll.back_ms = 0;
  for (size_t i = 0; i < ll.slots.size(); i++) {  // the borrowed pairs leave the table (no forward is in flight)
    h_table[ll.slots[i].key] = kOnCpu;
    if (g_expert_log) g_expert_log->ev("out", ll.slots[i].die, ll.slots[i].slot, pairs.layer(ll.slots[i].key), pairs.expert(ll.slots[i].key), "lend");
    ll.free[ll.slots[i].die].push_back((int)i);
  }
  upload_table();
  return true;
}

void Runtime::load_start(int i, int tag, int layer, int expert) {
  ll.tag[i] = tag;
  ll.waiting[tag]++;
  const LayerLoad::Slot& sl = ll.slots[i];
  if (g_expert_log) g_expert_log->ev("load", sl.die, sl.slot, layer, expert, tag == hp.n_layer ? "back" : "prompt");
  if (cache) cache->lent_load(sl.die, sl.slot, layer, expert, trace_load_group);  // one loader for both (step 231)
  else ll.loader->submit({sl.die, sl.slot, layer, expert, false, trace_load_group});
}

// Step 361. The machine's two cards have two dies each (devices 0 and 1, 2 and 3) behind one bus
// link. Die 0 takes no loads when there are other dies, so die 1 has its link to itself, and dies 2
// and 3 share theirs: their loads take longer. The two factors are the best of a sweep: direct
// loads are bound by the link; the others are first copied by the CPU, which hides a part of it.
// Constants, not times measured in the run: where an expert runs does not change from run to run
// (the output would be the same, a measurement would not).
double Runtime::load_cost(int die) const {
  bool shared = false;
  for (const LayerLoad::Slot& sl : ll.slots) shared |= sl.die != die && dies[sl.die].dev / 2 == dies[die].dev / 2;
  if (!shared) return 1.0;
  if (load_shared_cost > 0) return load_shared_cost;
  return cache && cache->loader_ptr()->direct_ready() ? 1.5 : 1.15;
}

void Runtime::load_submit(int L) {
  if (L >= n_run || !m.layers[L].gate_exps) return;
  const int X = hp.n_expert;
  const bool others = has_other_dies();
  const auto t0 = Clock::now();
  if (!trace_path.empty()) {
    trace_load_group = (int)trace_load_groups.size();
    trace_load_groups.push_back({L});
  }
  std::vector<double> cost(dies.size()), busy(dies.size(), 0);  // of a load on each die; of the loads it has been given here
  for (int d = 0; d < (int)dies.size(); d++) cost[d] = load_cost(d);
  for (int e = 0; e < X; e++) {
    const int was = h_table[pairs.key(L, e)];
    // on a die already: stays, unless it is the home die's and the prompt takes those too (step 219)
    if (on_die(was) && !(opt.prefill_load_home && others && is_home(dies[entry_die(was)]))) continue;
    int die = -1;  // the die that would be done with it first, of those with a free slot (step 361)
    for (int d = 0; d < (int)dies.size(); d++)
      if (!ll.free[d].empty() && (die < 0 || busy[d] + cost[d] < busy[die] + cost[die])) die = d;
    if (die < 0) {  // (cannot happen with 2 x n_expert slots; the pair then runs on the CPU)
      ll.short_of++;
      continue;
    }
    busy[die] += cost[die];
    const int i = ll.free[die].front();
    ll.free[die].pop_front();
    ll.held[L].push_back({pairs.key(L, e), i, was});
    load_start(i, L, L, e);
    ll.loads++;
  }
  if (!trace_path.empty()) {
    trace_host(("submit the loads of layer " + std::to_string(L)).c_str(), t0, Clock::now(), 3);
    trace_load_groups[trace_load_group].submit = (long)trace_evs.size() - 1;
    trace_load_group = -1;
  }
}

void Runtime::load_wait(int tag) {
  for (;;) {
    for (const ExpertLoader::Request& r : cache ? cache->lent_done() : ll.loader->take_done()) {
      const int i = ll.index.at(table_entry(r.die, r.slot));
      ll.waiting[ll.tag[i]]--;
      ll.tag[i] = -1;
    }
    if (ll.waiting[tag] <= 0) return;
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
}

void Runtime::load_table(int L, bool on) {
  if (L < 0 || L >= n_run) return;
  // (step 359) the layer that is on with no pair on the home die: moe_launch leaves its launch out
  auto home_has_none = [&] {
    for (int e = 0; e < hp.n_expert; e++) {
      const TableEntry at = h_table[pairs.key(L, e)];
      if (on_die(at) && is_home(dies[entry_die(at)])) return false;
    }
    return true;
  };
  if (ll.held[L].empty()) {
    ll.home_idle = on && home_has_none();
    return;
  }
  for (const LayerLoad::Held& hd : ll.held[L]) {
    h_table[hd.key] = on ? table_entry(ll.slots[hd.slot].die, ll.slots[hd.slot].slot) : hd.was;
    if (g_expert_log) {  // (a home die's pair: its own slot keeps it while it runs from the borrowed one)
      const LayerLoad::Slot& sl = ll.slots[hd.slot];
      const int Lk = pairs.layer(hd.key), ek = pairs.expert(hd.key);
      if (on && on_die(hd.was)) g_expert_log->ev("out", entry_die(hd.was), entry_slot(hd.was), Lk, ek, "moved");
      g_expert_log->ev(on ? "in" : "out", sl.die, sl.slot, Lk, ek, on ? "prompt" : "layer-done");
      if (!on && on_die(hd.was)) g_expert_log->ev("in", entry_die(hd.was), entry_slot(hd.was), Lk, ek, "home");
    }
    if (cache) cache->lent_holds(ll.slots[hd.slot].die, ll.slots[hd.slot].slot, on ? hd.key : -1);  // its uses are counted
    if (!on) ll.free[ll.slots[hd.slot].die].push_back(hd.slot);
  }
  if (!on) ll.held[L].clear();
  ll.home_idle = on && home_has_none();
  upload_table(L);
}

void Runtime::load_end(int L_on, bool adapt) {
  const auto t0 = Clock::now();
  load_table(L_on, false);
  for (int L = 0; L < n_run; L++) {  // loads still in flight (the next layer's): their slots are written in order, the pair after them
    if (ll.waiting[L] > 0) load_wait(L);
    ll.held[L].clear();
  }
  if (cache && adapt) {  // step 230: not the lenders back but what the prompt used most (the cache has its counts)
    std::vector<ExpertCache::Lent> lent;
    lent.reserve(ll.slots.size());
    for (const LayerLoad::Slot& sl : ll.slots) lent.push_back({sl.die, sl.slot, sl.key});
    const std::vector<int> keys = cache->refill(lent);  // (as many as slots: the lenders are candidates)
    ll.refilled = 0;
    for (size_t i = 0; i < ll.slots.size() && i < keys.size(); i++) {
      ll.refilled += keys[i] != ll.slots[i].key;
      ll.slots[i].key = keys[i];
    }
  }
  ll.back_waited = !cache || refill_wait;
  if (!ll.back_waited) {  // step 354: the cache enters them into the table as their loads finish, beside generation
    std::vector<ExpertCache::Lent> back;
    back.reserve(ll.slots.size());
    for (const LayerLoad::Slot& sl : ll.slots) {
      back.push_back({sl.die, sl.slot, sl.key});
      if (g_expert_log) g_expert_log->ev("load", sl.die, sl.slot, pairs.layer(sl.key), pairs.expert(sl.key), "back");
    }
    cache->lent_return(back);
    ll.back_ms = ms_since(t0);
    return;
  }
  for (size_t i = 0; i < ll.slots.size(); i++) load_start((int)i, hp.n_layer, pairs.layer(ll.slots[i].key), pairs.expert(ll.slots[i].key));
  load_wait(hp.n_layer);
  for (const LayerLoad::Slot& sl : ll.slots) {
    h_table[sl.key] = table_entry(sl.die, sl.slot);
    if (g_expert_log) g_expert_log->ev("in", sl.die, sl.slot, pairs.layer(sl.key), pairs.expert(sl.key), "back");
    if (cache) cache->lent_holds(sl.die, sl.slot, sl.key);
  }
  if (cache) cache->lent_end();
  upload_table();
  ll.back_ms = ms_since(t0);
  trace_host("the borrowed slots' experts back (loads)", t0, Clock::now(), 3);
}
