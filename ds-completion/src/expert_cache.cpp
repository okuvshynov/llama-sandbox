#include "expert_cache.h"

#include <cstdlib>

#include <algorithm>
#include <stdexcept>
#include <string>

#define CHECK(x)                                                                                   \
  do {                                                                                             \
    hipError_t e_ = (x);                                                                           \
    if (e_ != hipSuccess) throw std::runtime_error(std::string(#x) + ": " + hipGetErrorString(e_)); \
  } while (0)

ExpertCache::ExpertCache(const Model& m, const std::vector<ExpertPool*>& pools_, std::vector<TableEntry>& table_, TableEntry* d_table_, int n_expert_,
                         Options o)
    : n_expert(n_expert_), n_pairs((int)table_.size()), n_dies((int)pools_.size()), pairs{n_expert_}, opt(o), table(table_), d_table(d_table_),
      pools(pools_) {
  slot_owner.resize(n_dies);
  for (int d = 0; d < n_dies; d++) slot_owner[d].assign(pools[d]->n_slots, -1);
  for (int k = 0; k < n_pairs; k++)
    if (on_die(table[k])) slot_owner[entry_die(table[k])][entry_slot(table[k])] = k;
  loading.assign(n_pairs, 0);
  returning.assign(n_pairs, 0);
  count.assign(n_pairs, 0);
  last_use.assign(n_pairs, -1);
  last_tick = Clock::now();
  st.started_by_die.assign(n_dies, 0);
  loader.reset(new ExpertLoader(m, pools, true));  // direct loads once the tensors are registered
  if (o.wait && !loader->wait_direct()) throw std::runtime_error("expert cache: registering the expert tensors failed");
}

ExpertCache::~ExpertCache() { loader.reset(); }

void ExpertCache::observe(int L, const MoeList* lists, int M, int nd) {
  for (int t = 0; t < M; t++)
    for (int p = 0; p <= nd; p++) {
      const MoeList& l = lists[(size_t)t * kMoeListStride + p];
      for (int j = 0; j < l.count; j++) {
        const int key = p < nd ? slot_owner[p][l.ids[j]] : pairs.key(L, l.ids[j]);
        if (key >= 0) cur.push_back(key);
      }
    }
}

void ExpertCache::rank(int n, std::vector<int>& cand, std::vector<int>& res) const {
  cand.clear();
  res.clear();
  for (int k = 0; k < n; k++) {
    if (loading[k]) continue;
    if (on_die(table[k])) {
      if (entry_die(table[k]) != opt.fixed_die) res.push_back(k);  // the fixed die's experts stay
    }
    else if (count[k] >= opt.min_count) cand.push_back(k);
  }
  std::sort(cand.begin(), cand.end(), [&](int a, int b) { return count[a] != count[b] ? count[a] > count[b] : last_use[a] > last_use[b]; });
  std::sort(res.begin(), res.end(), [&](int a, int b) { return count[a] != count[b] ? count[a] < count[b] : last_use[a] < last_use[b]; });
}

ExpertLoader::Request ExpertCache::begin_swap(int pair, int victim) {
  const int die = entry_die(table[victim]), slot = entry_slot(table[victim]);
  table[victim] = kOnCpu;
  slot_owner[die][slot] = -1;
  loading[pair] = 1;
  if (g_expert_log) {
    g_expert_log->ev("out", die, slot, pairs.layer(victim), pairs.expert(victim), "swap");
    g_expert_log->ev("load", die, slot, pairs.layer(pair), pairs.expert(pair), "swap");
  }
  return {die, slot, pairs.layer(pair), pairs.expert(pair)};
}

void ExpertCache::start_loads(const std::vector<ExpertLoader::Request>& start) {
  if (table_dirty || !start.empty()) {
    CHECK(hipMemcpy(d_table, table.data(), table.size() * sizeof(int), hipMemcpyHostToDevice));
    table_dirty = false;
  }
  // only now may the victims' slots be overwritten
  for (const ExpertLoader::Request& r : start) {
    loader->submit(r);
    st.started_by_die[r.die]++;
  }
  st.loads_started += (long)start.size();
}

void ExpertCache::rebalance() {
  st.rebalances++;
  if (g_expert_log) g_expert_log->mark("rebalance", (int)tokens);
  std::vector<int> cand, res;
  rank(n_pairs, cand, res);
  plan.clear();
  for (size_t i = 0; i < cand.size() && i < res.size(); i++) {
    if (count[cand[i]] <= count[res[i]]) break;
    plan.push_back({cand[i], res[i]});
  }
  st.swaps_planned += (long)plan.size();
}

std::vector<ExpertCache::Lent> ExpertCache::lend(size_t n) {
  std::vector<int> res;
  for (int k = 0; k < n_pairs; k++)
    if (on_die(table[k]) && entry_die(table[k]) != opt.fixed_die && !loading[k]) res.push_back(k);
  // the victims' order: least used first (ties: least recent)
  std::sort(res.begin(), res.end(), [&](int a, int b) {
    return count[a] != count[b] ? count[a] < count[b] : last_use[a] != last_use[b] ? last_use[a] < last_use[b] : a < b;
  });
  if (res.size() > n) res.resize(n);
  std::vector<Lent> out;
  is_lent.assign(n_dies, {});
  for (int d = 0; d < n_dies; d++) is_lent[d].assign(pools[d]->n_slots, 0);
  for (int k : res) {
    const int die = entry_die(table[k]), slot = entry_slot(table[k]);
    out.push_back({die, slot, k});
    is_lent[die][slot] = 1;
    table[k] = kOnCpu;
    slot_owner[die][slot] = -1;
  }
  layer_tick = Clock::now();
  return out;
}

void ExpertCache::count_layer() {
  for (int k : cur) {
    count[k]++;
    last_use[k] = tokens;
  }
  counted.insert(counted.end(), cur.begin(), cur.end());
  cur.clear();
}

std::vector<ExpertCache::Adopted> ExpertCache::adopt(int L, const std::vector<Lent>& held) {
  std::vector<Adopted> out;
  if (is_lent.empty()) return out;
  const int n = std::min((L + 1) * n_expert, n_pairs);
  for (int d = 0; d < n_dies; d++) {
    if (d == opt.fixed_die) continue;
    std::vector<int> res;  // the victims: the cache's own pairs on this die, of layers not read again in the prompt
    for (int k = 0; k < n; k++)
      if (on_die(table[k]) && entry_die(table[k]) == d && !loading[k] && !is_lent[d][entry_slot(table[k])]) res.push_back(k);
    std::sort(res.begin(), res.end(), [&](int a, int b) {
      return count[a] != count[b] ? count[a] < count[b] : last_use[a] != last_use[b] ? last_use[a] < last_use[b] : a < b;
    });
    std::vector<Lent> cand;  // the newcomers: the layer's pairs in this die's lent slots
    for (const Lent& l : held)  // (loading: a swap from before the prompt brings the pair into a slot of the cache's, and publish() enters it there)
      if (l.die == d && count[l.key] >= opt.min_count && !loading[l.key]) cand.push_back(l);
    std::sort(cand.begin(), cand.end(), [&](const Lent& a, const Lent& b) {
      return count[a.key] != count[b.key] ? count[a.key] > count[b.key] : last_use[a.key] != last_use[b.key] ? last_use[a.key] > last_use[b.key] : a.key < b.key;
    });
    for (size_t i = 0; i < cand.size() && i < res.size(); i++) {
      const Lent& c = cand[i];
      const int v = res[i], vs = entry_slot(table[v]);
      if (count[c.key] <= count[v]) break;
      table[v] = kOnCpu;  // (the device's copy: step_layer's upload, before any load into the slot)
      slot_owner[d][vs] = -1;
      is_lent[d][vs] = 1;
      is_lent[d][c.slot] = 0;
      slot_owner[d][c.slot] = c.key;
      out.push_back({d, c.slot, c.key, vs, v});
    }
  }
  if (!out.empty()) table_dirty = true;
  return out;
}

void ExpertCache::step_layer(int L) {
  count_layer();
  publish();
  // the policy of rebalance() among the layers up to L
  std::vector<int> cand, res;
  rank(std::min((L + 1) * n_expert, n_pairs), cand, res);
  const auto now = Clock::now();
  const size_t allowed = loader->direct_ready() ? (size_t)(opt.rate * std::chrono::duration<double>(now - layer_tick).count()) : 0;
  layer_tick = now;
  std::vector<ExpertLoader::Request> start;
  for (size_t i = 0; i < cand.size() && i < res.size(); i++) {
    if (count[cand[i]] <= count[res[i]]) break;
    st.layer_wanted++;
    if (i >= allowed) continue;
    start.push_back(begin_swap(cand[i], res[i]));
  }
  st.swaps_planned += (long)start.size();
  st.layer_swaps += (long)start.size();
  start_loads(start);
}

std::vector<ExpertLoader::Request> ExpertCache::lent_done() {
  publish();
  std::vector<ExpertLoader::Request> out;
  out.swap(lent_fin);
  return out;
}

void ExpertCache::publish() {
  for (const ExpertLoader::Request& r : loader->take_done()) {
    if (!is_lent.empty() && is_lent[r.die][r.slot]) {  // a prompt's load: the runtime's
      lent_fin.push_back(r);
      continue;
    }
    const int key = pairs.key(r.layer, r.expert);
    slot_owner[r.die][r.slot] = key;
    loading[key] = 0;
    table[key] = table_entry(r.die, r.slot);
    table_dirty = true;
    if (g_expert_log) g_expert_log->ev("in", r.die, r.slot, r.layer, r.expert, returning[key] ? "back" : "swap");
    if (returning[key]) st.returned_published++;
    else st.loads_published++;
    returning[key] = 0;
  }
}

void ExpertCache::lent_return(const std::vector<Lent>& back) {
  is_lent.clear();
  for (const Lent& l : back) {
    slot_owner[l.die][l.slot] = -1;
    loading[l.key] = returning[l.key] = 1;
    loader->submit({l.die, l.slot, pairs.layer(l.key), pairs.expert(l.key), true});
  }
  st.returned += (long)back.size();
}

std::vector<int> ExpertCache::refill(const std::vector<Lent>& lent) const {
  std::vector<int8_t> was(n_pairs, 0);
  for (const Lent& l : lent) was[l.key] = 1;
  std::vector<int> cand;
  for (int k = 0; k < n_pairs; k++)
    if (!on_die(table[k]) && !loading[k]) cand.push_back(k);
  auto known = [&](int k) { return was[k] || count[k] > 0; };  // the others only if these are too few: every slot gets a pair
  std::sort(cand.begin(), cand.end(), [&](int a, int b) {
    if (known(a) != known(b)) return known(a);
    return count[a] != count[b] ? count[a] > count[b] : last_use[a] != last_use[b] ? last_use[a] > last_use[b] : was[a] != was[b] ? was[a] > was[b] : a < b;
  });
  if (cand.size() > lent.size()) cand.resize(lent.size());
  return cand;
}

void ExpertCache::tokens_in(int M) {
  // the forward's tokens enter the window, the oldest leave it
  for (int k : cur) {
    count[k]++;
    last_use[k] = tokens;
  }
  cur.insert(cur.end(), counted.begin(), counted.end());  // (step_layer's: counted already)
  counted.clear();
  hist.emplace_back(M, std::move(cur));
  cur.clear();
  hist_tokens += M;
  tokens += M;
  while (!hist.empty() && hist_tokens - hist.front().first >= opt.window) {
    for (int k : hist.front().second) count[k]--;
    hist_tokens -= hist.front().first;
    hist.pop_front();
  }
}

bool ExpertCache::keep_replies(int n_past) {
  while (!replies.empty() && replies.back().pos >= n_past) {
    replies_tokens -= replies.back().tokens;
    replies.pop_back();
  }
  return replies_tokens >= kRepliesMin;
}

void ExpertCache::window_from_replies() {
  cur.clear();
  counted.clear();
  hist.clear();
  hist_tokens = 0;
  std::fill(count.begin(), count.end(), 0);
  const int want = std::min(opt.window, replies_tokens);
  int seen = 0;
  for (const Generated& g : replies) {  // a forward is taken when the taken ones lag behind their share of those seen
    if ((int64_t)hist_tokens * replies_tokens <= (int64_t)seen * want) {
      for (int k : g.keys) count[k]++;
      hist.emplace_back(g.tokens, g.keys);
      hist_tokens += g.tokens;
    }
    seen += g.tokens;
  }
  next_rebalance = tokens;  // the next step() plans by it
}

void ExpertCache::step(int M, int pos) {
  if (pos >= 0) {
    replies.push_back({pos, M, cur});
    replies_tokens += M;
    while (replies_tokens - replies.front().tokens >= kReplyTokens) {
      replies_tokens -= replies.front().tokens;
      replies.pop_front();
    }
  }
  tokens_in(M);
  // 1. publish finished loads
  publish();
  // 2. rebalance when due
  if (opt.rate > 0 && tokens >= next_rebalance) {
    rebalance();
    next_rebalance = tokens + opt.period;
  }
  // 3. start swaps within the rate: victims leave the table first
  const auto now = Clock::now();
  bucket = std::min(bucket + opt.rate * std::chrono::duration<double>(now - last_tick).count(), std::max(1.0, opt.rate * 0.2));
  last_tick = now;
  std::vector<ExpertLoader::Request> start;
  while (!plan.empty() && bucket >= 1.0 && loader->direct_ready()) {
    const Swap s = plan.front();
    plan.pop_front();
    if (!on_die(table[s.victim]) || on_die(table[s.pair]) || loading[s.pair]) continue;  // overtaken
    start.push_back(begin_swap(s.pair, s.victim));
    bucket -= 1.0;
  }
  start_loads(start);
}
