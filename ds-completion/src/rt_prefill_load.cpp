// The prompt's loads (--prefill-load; README steps 216, 219, 230, 231): before a layer of the
// prompt runs, the experts of that layer that no die holds are loaded into borrowed slots, and
// the slots are given back when the prompt ends. Runtime::prefill_layers (rt_prefill.cpp) drives it:
// load_begin, then per layer load_submit / load_wait / loads_into_table / loads_out_of_table,
// then load_end. The state is Runtime::prompt_loads (PromptLoads, rt.h).
#include "rt.h"

#include <algorithm>
#include <chrono>
#include <thread>

#include "rt_internal.h"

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
  else if (!prompt_loads.tried) {  // step 216: the placement's last pairs, chosen once
    prompt_loads.tried = true;
    if (!opt.placement.empty() && !dies.empty()) {
      picked = true;
      per = placement_last_slots(want);
    }
  }
  if (picked) {
    size_t n = 0;
    for (const auto& p : per) n += p.size();
    prompt_loads.slots.clear();
    prompt_loads.index.clear();
    for (size_t k = 0; n > 0; k++)  // the dies in turn: a layer's loads and its pairs spread over them
      for (auto& p : per)
        if (k < p.size()) prompt_loads.slots.push_back(p[k]), n--;
    for (size_t i = 0; i < prompt_loads.slots.size(); i++) prompt_loads.index[table_entry(prompt_loads.slots[i].die, prompt_loads.slots[i].slot)] = (int)i;
    if (!prompt_loads.slots.empty() && !prompt_loads.loader && !cache) {  // (with a cache: its loader, step 231)
      std::vector<ExpertPool*> pools;
      pools.reserve(dies.size());
      for (Die& d : dies) pools.push_back(&d.pool);
      prompt_loads.loader.reset(new ExpertLoader(m, pools, false));
      if (!trace_path.empty()) prompt_loads.loader->trace_on = true;
      use_home();
    }
  }
  if (prompt_loads.slots.empty()) return false;
  prompt_loads.free.assign(dies.size(), {});
  prompt_loads.tag.assign(prompt_loads.slots.size(), -1);
  prompt_loads.waiting.assign(hp.n_layer + 1, 0);
  prompt_loads.held.assign(hp.n_layer, {});
  prompt_loads.loads = prompt_loads.short_of = prompt_loads.adopted = 0;
  prompt_loads.wait_ms = prompt_loads.back_ms = 0;
  for (size_t i = 0; i < prompt_loads.slots.size(); i++) {  // the borrowed pairs leave the table (no forward is in flight)
    h_table[prompt_loads.slots[i].key] = kOnCpu;
    if (g_expert_log) g_expert_log->ev("out", prompt_loads.slots[i].die, prompt_loads.slots[i].slot, pairs.layer(prompt_loads.slots[i].key), pairs.expert(prompt_loads.slots[i].key), "lend");
    prompt_loads.free[prompt_loads.slots[i].die].push_back((int)i);
  }
  upload_table();
  return true;
}

void Runtime::load_start(int i, int tag, int layer, int expert) {
  prompt_loads.tag[i] = tag;
  prompt_loads.waiting[tag]++;
  const PromptLoads::Slot& sl = prompt_loads.slots[i];
  if (g_expert_log) g_expert_log->ev("load", sl.die, sl.slot, layer, expert, tag == hp.n_layer ? "back" : "prompt");
  if (cache) cache->lent_load(sl.die, sl.slot, layer, expert, trace_load_group);  // one loader for both (step 231)
  else prompt_loads.loader->submit({sl.die, sl.slot, layer, expert, false, trace_load_group});
}

// Step 361. The machine's two cards have two dies each (devices 0 and 1, 2 and 3) behind one bus
// link. Die 0 takes no loads when there are other dies, so die 1 has its link to itself, and dies 2
// and 3 share theirs: their loads take longer. The two factors are the best of a sweep: direct
// loads are bound by the link; the others are first copied by the CPU, which hides a part of it.
// Constants, not times measured in the run: where an expert runs does not change from run to run
// (the output would be the same, a measurement would not).
double Runtime::load_cost(int die) const {
  bool shared = false;
  for (const PromptLoads::Slot& sl : prompt_loads.slots) shared |= sl.die != die && dies[sl.die].dev / 2 == dies[die].dev / 2;
  if (!shared) return 1.0;
  if (load_shared_cost > 0) return load_shared_cost;
  return cache && cache->loader_ptr()->direct_ready() ? 1.5 : 1.15;
}

void Runtime::load_submit(int L) {
  if (L >= n_run || !m.layers[L].gate_exps) return;
  if (prompt_part(L, true) != LayerPart::all) return;  // step 393: it runs no expert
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
      if (!prompt_loads.free[d].empty() && (die < 0 || busy[d] + cost[d] < busy[die] + cost[die])) die = d;
    if (die < 0) {  // (cannot happen with 2 x n_expert slots; the pair then runs on the CPU)
      prompt_loads.short_of++;
      continue;
    }
    busy[die] += cost[die];
    const int i = prompt_loads.free[die].front();
    prompt_loads.free[die].pop_front();
    prompt_loads.held[L].push_back({pairs.key(L, e), i, was});
    load_start(i, L, L, e);
    prompt_loads.loads++;
  }
  if (!trace_path.empty()) {
    trace_host(("submit the loads of layer " + std::to_string(L)).c_str(), t0, Clock::now(), 3);
    trace_load_groups[trace_load_group].submit = (long)trace_evs.size() - 1;
    trace_load_group = -1;
  }
}

// ------------------------------------------------------------------ the shared expert on the other dies (step 372)

Runtime::SharedW Runtime::shared_at(int L, uint8_t* base) const {
  SharedW r{W[L].gate_sh, W[L].up_sh, W[L].down_sh};
  for (Fp8W* w : {&r.gate, &r.up, &r.down}) {
    w->q = base;
    base += ((size_t)w->N * w->stride + 255) / 256 * 256;
    w->s = base;
    base += ((size_t)(w->N / 32) * (w->K / 32) + 255) / 256 * 256;
  }
  return r;
}

// before the dies' slots are counted (setup_experts): about 90 MB on each of the other dies, and the weights in host memory
void Runtime::setup_shared_away() {
  std::vector<int> others;
  for (int i = 0; i < (int)dies.size(); i++)
    if (!is_home(dies[i])) others.push_back(i);
  if (!opt.prefill_load || !rows_side || others.empty()) return;
  const int E = hp.n_embd, F = hp.n_ff_exp;
  const SharedW w0 = shared_at(0, nullptr);
  sh.layer_bytes = (size_t)w0.down.s + ((size_t)(w0.down.N / 32) * (w0.down.K / 32) + 255) / 256 * 256;
  CHECK(hipHostMalloc(&sh.h_w, sh.layer_bytes * n_run, 0));
  CHECK(hipHostMalloc(&sh.h_y, (size_t)kChunk * E * 4, 0));
  // Which stream uses which copy engine matters (step 372). A die has two, and an engine runs its copies in the
  // order of issue; a unit's x, or its lists, is issued a front (~18 ms) before it can go, and what is behind it on
  // the engine waits. In HIP (rocclr 6.3: Device::fetchSDMAMask, DmaBlitManager::rocrCopyBuffer) the
  // first streams of a die that copy to or from the host get an engine each until they are destroyed; any other
  // takes, for each copy, one that is free when the copy is issued: also an owner's. So:
  // - this copy is not on die 0's main stream: with it, that stream shared an engine with the rows' copies
  //   home (s_gather), and a unit took 22.5 ms, not 20.3;
  // - each other die's stream copies something now (below), which gives it an engine before the die's loader
  //   takes the other. Taking a free one, its waiting copies were on the loader's at times: loads of 40-130 ms, not 3.5.
  hipStream_t st;
  CHECK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
  for (int L = 0; L < n_run; L++) {
    const SharedW to = shared_at(L, sh.h_w + (size_t)L * sh.layer_bytes);
    const Fp8W* from[] = {&W[L].gate_sh, &W[L].up_sh, &W[L].down_sh};
    const Fp8W* dst[] = {&to.gate, &to.up, &to.down};
    for (int k = 0; k < 3; k++) {
      CHECK(hipMemcpyAsync(dst[k]->q, from[k]->q, (size_t)from[k]->N * from[k]->stride, hipMemcpyDeviceToHost, st));
      CHECK(hipMemcpyAsync(dst[k]->s, from[k]->s, (size_t)(from[k]->N / 32) * (from[k]->K / 32), hipMemcpyDeviceToHost, st));
    }
  }
  CHECK(hipStreamSynchronize(st));
  CHECK(hipStreamDestroy(st));
  const size_t U = kChunk / 2;  // a unit at most (one die may be the only other one)
  for (const int i : others) {
    SharedAway::OnDie o;
    o.die = i;
    use(dies[i]);
    for (uint8_t*& w : o.w) CHECK(hipMalloc(&w, sh.layer_bytes));
    CHECK(hipMalloc(&o.a.q, U * E));
    CHECK(hipMalloc(&o.a.s, U * E / 32 * 4));
    CHECK(hipMalloc(&o.b.q, U * F));
    CHECK(hipMalloc(&o.b.s, U * F / 32 * 4));
    for (float** f : {&o.gate, &o.up, &o.act}) CHECK(hipMalloc(f, U * F * 4));
    CHECK(hipMalloc(&o.y, U * E * 4));
    CHECK(hipMemcpyAsync(dies[i].d_in, sh.h_y, moe_block_bytes(1), hipMemcpyHostToDevice, dies[i].st));  // its engine: above
    CHECK(hipStreamSynchronize(dies[i].st));
    sh.on.push_back(o);
  }
  use_home();
}

// On each die's own stream: it is idle between two layers, and the first experts of the layer
// that starts now come after die 0's first front. (On a stream of its own a die's loads took twice as long.)
void Runtime::shared_load(int L) {
  for (const SharedAway::OnDie& o : sh.on) {
    use(dies[o.die]);
    CHECK(hipMemcpyAsync(o.w[L & 1], sh.h_w + (size_t)L * sh.layer_bytes, sh.layer_bytes, hipMemcpyHostToDevice, dies[o.die].st));
  }
  use_home();
}

void Runtime::load_wait(int tag) {
  for (;;) {
    for (const ExpertLoader::Request& r : cache ? cache->lent_done() : prompt_loads.loader->take_done()) {
      const int i = prompt_loads.index.at(table_entry(r.die, r.slot));
      prompt_loads.waiting[prompt_loads.tag[i]]--;
      prompt_loads.tag[i] = -1;
    }
    if (prompt_loads.waiting[tag] <= 0) return;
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
  if (prompt_loads.held[L].empty()) {
    prompt_loads.home_idle = on && home_has_none();
    return;
  }
  for (PromptLoads::Held& hd : prompt_loads.held[L]) {
    // a swap that was in flight when the prompt began may have brought the pair into a slot of the
    // cache's since load_submit: it goes back there, or that slot would hold a pair no one finds (issue #221)
    if (on) hd.was = h_table[hd.key];
    h_table[hd.key] = on ? table_entry(prompt_loads.slots[hd.slot].die, prompt_loads.slots[hd.slot].slot) : hd.was;
    if (g_expert_log) {  // (a home die's pair: its own slot keeps it while it runs from the borrowed one)
      const PromptLoads::Slot& sl = prompt_loads.slots[hd.slot];
      const int Lk = pairs.layer(hd.key), ek = pairs.expert(hd.key);
      if (on && on_die(hd.was)) g_expert_log->ev("out", entry_die(hd.was), entry_slot(hd.was), Lk, ek, "moved");
      g_expert_log->ev(on ? "in" : "out", sl.die, sl.slot, Lk, ek, on ? "prompt" : "layer-done");
      if (!on && on_die(hd.was)) g_expert_log->ev("in", entry_die(hd.was), entry_slot(hd.was), Lk, ek, "home");
    }
    if (cache) cache->lent_holds(prompt_loads.slots[hd.slot].die, prompt_loads.slots[hd.slot].slot, on ? hd.key : -1);  // its uses are counted
    if (!on) prompt_loads.free[prompt_loads.slots[hd.slot].die].push_back(hd.slot);
  }
  if (!on) prompt_loads.held[L].clear();
  prompt_loads.home_idle = on && home_has_none();
  upload_table(L);
}

// step 373: between layer L and the next. What the cache wants of the layer stays where the prompt
// loaded it, and the cache gives a slot of its own for each, which the next layers' loads get
void Runtime::load_adopt(int L) {
  if (!cache || L < 0 || L >= n_run) return;
  cache->count_layer();
  if (!cache_adopt || prompt_loads.held[L].empty()) return;
  std::vector<ExpertCache::Lent> held;
  for (const PromptLoads::Held& hd : prompt_loads.held[L])
    if (!on_die(hd.was)) held.push_back({prompt_loads.slots[hd.slot].die, prompt_loads.slots[hd.slot].slot, hd.key});  // (the others have a slot to go back to)
  for (const ExpertCache::Adopted& a : cache->adopt(L, held)) {
    // the borrowed slot i is now the victim's, and free: its pair left the table, and the
    // table without it is on the device (step_layer) before the next loads are submitted
    const int i = prompt_loads.index.at(table_entry(a.die, a.slot));
    prompt_loads.index.erase(table_entry(a.die, a.slot));
    prompt_loads.slots[i] = {a.die, a.victim_slot, a.victim_key};
    prompt_loads.index[table_entry(a.die, a.victim_slot)] = i;
    prompt_loads.free[a.die].push_back(i);
    auto& h = prompt_loads.held[L];
    h.erase(std::find_if(h.begin(), h.end(), [&](const PromptLoads::Held& hd) { return hd.key == a.key; }));
    prompt_loads.adopted++;
    if (g_expert_log) {
      g_expert_log->ev("out", a.die, a.victim_slot, pairs.layer(a.victim_key), pairs.expert(a.victim_key), "adopt");
      g_expert_log->ev("in", a.die, a.slot, pairs.layer(a.key), pairs.expert(a.key), "adopt");
    }
  }
}

void Runtime::load_end(int L_on) {
  const auto t0 = Clock::now();
  loads_out_of_table(L_on);
  for (int L = 0; L < n_run; L++) {  // loads still in flight (the next layer's): their slots are written in order, the pair after them
    if (prompt_loads.waiting[L] > 0) load_wait(L);
    prompt_loads.held[L].clear();
  }
  // step 230: not the lenders back but what the prompt used most (the cache has its counts). Also when the
  // prompt was stopped: the cache may have loaded a lender into another slot, and a pair has one place (issue #221)
  if (cache) {
    std::vector<ExpertCache::Lent> lent;
    lent.reserve(prompt_loads.slots.size());
    for (const PromptLoads::Slot& sl : prompt_loads.slots) lent.push_back({sl.die, sl.slot, sl.key});
    const std::vector<int> keys = cache->refill(lent);  // (as many as slots)
    prompt_loads.refilled = 0;
    for (size_t i = 0; i < prompt_loads.slots.size() && i < keys.size(); i++) {
      prompt_loads.refilled += keys[i] != prompt_loads.slots[i].key;
      prompt_loads.slots[i].key = keys[i];
    }
  }
  prompt_loads.back_waited = !cache || refill_wait;
  if (!prompt_loads.back_waited) {  // step 354: the cache enters them into the table as their loads finish, beside generation
    std::vector<ExpertCache::Lent> back;
    back.reserve(prompt_loads.slots.size());
    for (const PromptLoads::Slot& sl : prompt_loads.slots) {
      back.push_back({sl.die, sl.slot, sl.key});
      if (g_expert_log) g_expert_log->ev("load", sl.die, sl.slot, pairs.layer(sl.key), pairs.expert(sl.key), "back");
    }
    cache->lent_return(back);
    prompt_loads.back_ms = ms_since(t0);
    return;
  }
  for (size_t i = 0; i < prompt_loads.slots.size(); i++) load_start((int)i, hp.n_layer, pairs.layer(prompt_loads.slots[i].key), pairs.expert(prompt_loads.slots[i].key));
  load_wait(hp.n_layer);
  for (const PromptLoads::Slot& sl : prompt_loads.slots) {
    h_table[sl.key] = table_entry(sl.die, sl.slot);
    if (g_expert_log) g_expert_log->ev("in", sl.die, sl.slot, pairs.layer(sl.key), pairs.expert(sl.key), "back");
    if (cache) cache->lent_holds(sl.die, sl.slot, sl.key);
  }
  if (cache) cache->lent_end();
  upload_table();
  prompt_loads.back_ms = ms_since(t0);
  trace_host("the borrowed slots' experts back (loads)", t0, Clock::now(), 3);
}
