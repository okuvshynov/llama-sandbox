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

ExpertCache::ExpertCache(const Model& m, std::vector<ExpertPool*> pools_, std::vector<int>& table_, int* d_table_, int n_expert_,
                         Options o)
    : n_expert(n_expert_), n_pairs((int)table_.size()), n_dies((int)pools_.size()), opt(o), table(table_), d_table(d_table_),
      pools(pools_) {
  slot_owner.resize(n_dies);
  for (int d = 0; d < n_dies; d++) slot_owner[d].assign(pools[d]->n_slots, -1);
  for (int k = 0; k < n_pairs; k++)
    if (table[k] >= 0) slot_owner[table[k] >> 16][table[k] & 0xFFFF] = k;
  loading.assign(n_pairs, 0);
  count.assign(n_pairs, 0);
  last_use.assign(n_pairs, -1);
  last_tick = std::chrono::steady_clock::now();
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
        const int key = p < nd ? slot_owner[p][l.ids[j]] : L * n_expert + l.ids[j];
        if (key >= 0) cur.push_back(key);
      }
    }
}

void ExpertCache::rebalance() {
  st.rebalances++;
  std::vector<int> cand, res;
  for (int k = 0; k < n_pairs; k++) {
    if (loading[k]) continue;
    if (table[k] >= 0) {
      if ((table[k] >> 16) != opt.fixed_die) res.push_back(k);  // the fixed die's experts stay
    }
    else if (count[k] >= opt.min_count) cand.push_back(k);
  }
  // newcomers: most used first (ties: most recent); victims: least used first (ties: least recent)
  std::sort(cand.begin(), cand.end(), [&](int a, int b) { return count[a] != count[b] ? count[a] > count[b] : last_use[a] > last_use[b]; });
  std::sort(res.begin(), res.end(), [&](int a, int b) { return count[a] != count[b] ? count[a] < count[b] : last_use[a] < last_use[b]; });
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
    if (table[k] >= 0 && (table[k] >> 16) != opt.fixed_die && !loading[k]) res.push_back(k);
  // the victims' order: least used first (ties: least recent)
  std::sort(res.begin(), res.end(), [&](int a, int b) {
    return count[a] != count[b] ? count[a] < count[b] : last_use[a] != last_use[b] ? last_use[a] < last_use[b] : a < b;
  });
  if (res.size() > n) res.resize(n);
  std::vector<Lent> out;
  is_lent.assign(n_dies, {});
  for (int d = 0; d < n_dies; d++) is_lent[d].assign(pools[d]->n_slots, 0);
  for (int k : res) {
    const int die = table[k] >> 16, slot = table[k] & 0xFFFF;
    out.push_back({die, slot, k});
    is_lent[die][slot] = 1;
    table[k] = -1;
    slot_owner[die][slot] = -1;
  }
  layer_tick = std::chrono::steady_clock::now();
  return out;
}

void ExpertCache::step_layer(int L) {
  for (int k : cur) {
    count[k]++;
    last_use[k] = tokens;
  }
  counted.insert(counted.end(), cur.begin(), cur.end());
  cur.clear();
  publish();
  // the policy of rebalance() among the layers up to L
  std::vector<int> cand, res;
  for (int k = 0; k < (L + 1) * n_expert && k < n_pairs; k++) {
    if (loading[k]) continue;
    if (table[k] >= 0) {
      if ((table[k] >> 16) != opt.fixed_die) res.push_back(k);
    }
    else if (count[k] >= opt.min_count) cand.push_back(k);
  }
  std::sort(cand.begin(), cand.end(), [&](int a, int b) { return count[a] != count[b] ? count[a] > count[b] : last_use[a] > last_use[b]; });
  std::sort(res.begin(), res.end(), [&](int a, int b) { return count[a] != count[b] ? count[a] < count[b] : last_use[a] < last_use[b]; });
  const auto now = std::chrono::steady_clock::now();
  const size_t allowed = loader->direct_ready() ? (size_t)(opt.rate * std::chrono::duration<double>(now - layer_tick).count()) : 0;
  layer_tick = now;
  std::vector<ExpertLoader::Request> start;
  for (size_t i = 0; i < cand.size() && i < res.size(); i++) {
    if (count[cand[i]] <= count[res[i]]) break;
    st.layer_wanted++;
    if (i >= allowed) continue;
    const int die = table[res[i]] >> 16, slot = table[res[i]] & 0xFFFF;
    table[res[i]] = -1;
    slot_owner[die][slot] = -1;
    loading[cand[i]] = 1;
    start.push_back({die, slot, cand[i] / n_expert, cand[i] % n_expert});
  }
  st.swaps_planned += (long)start.size();
  st.layer_swaps += (long)start.size();
  if (table_dirty || !start.empty()) {
    CHECK(hipMemcpy(d_table, table.data(), table.size() * sizeof(int), hipMemcpyHostToDevice));
    table_dirty = false;
  }
  for (const ExpertLoader::Request& r : start) {
    loader->submit(r);
    st.started_by_die[r.die]++;
  }
  st.loads_started += (long)start.size();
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
    const int key = r.layer * n_expert + r.expert;
    slot_owner[r.die][r.slot] = key;
    loading[key] = 0;
    table[key] = r.die << 16 | r.slot;
    table_dirty = true;
    st.loads_published++;
  }
}

std::vector<int> ExpertCache::refill(const std::vector<Lent>& lent) const {
  std::vector<int8_t> was(n_pairs, 0);
  for (const Lent& l : lent) was[l.key] = 1;
  std::vector<int> cand;
  for (int k = 0; k < n_pairs; k++)
    if (table[k] < 0 && !loading[k] && (was[k] || count[k] > 0)) cand.push_back(k);
  std::sort(cand.begin(), cand.end(), [&](int a, int b) {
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

void ExpertCache::step(int M) {
  tokens_in(M);
  // 1. publish finished loads
  publish();
  // 2. rebalance when due
  if (opt.rate > 0 && tokens >= next_rebalance) {
    rebalance();
    next_rebalance = tokens + opt.period;
  }
  // 3. start swaps within the rate: victims leave the table first
  const auto now = std::chrono::steady_clock::now();
  bucket = std::min(bucket + opt.rate * std::chrono::duration<double>(now - last_tick).count(), std::max(1.0, opt.rate * 0.2));
  last_tick = now;
  std::vector<ExpertLoader::Request> start;
  while (!plan.empty() && bucket >= 1.0 && loader->direct_ready()) {
    const Swap s = plan.front();
    plan.pop_front();
    if (table[s.victim] < 0 || table[s.pair] >= 0 || loading[s.pair]) continue;  // overtaken
    const int die = table[s.victim] >> 16, slot = table[s.victim] & 0xFFFF;
    table[s.victim] = -1;
    slot_owner[die][slot] = -1;
    loading[s.pair] = 1;
    start.push_back({die, slot, s.pair / n_expert, s.pair % n_expert});
    bucket -= 1.0;
  }
  if (table_dirty || !start.empty()) {
    CHECK(hipMemcpy(d_table, table.data(), table.size() * sizeof(int), hipMemcpyHostToDevice));
    table_dirty = false;
  }
  // 4. only now may the victims' slots be overwritten
  for (const ExpertLoader::Request& r : start) {
    loader->submit(r);
    st.started_by_die[r.die]++;
  }
  st.loads_started += (long)start.size();
}

std::vector<int> ExpertCache::top_nonresident(int L, int n) const {
  std::vector<int> e;
  for (int x = 0; x < n_expert; x++) {
    const int k = L * n_expert + x;
    if (table[k] < 0 && count[k] > 0) e.push_back(x);
  }
  const int n_take = std::min(n, (int)e.size());
  std::partial_sort(e.begin(), e.begin() + n_take, e.end(), [&](int a, int b) {
    const int ka = L * n_expert + a, kb = L * n_expert + b;
    return count[ka] != count[kb] ? count[ka] > count[kb] : last_use[ka] > last_use[kb];
  });
  e.resize(n_take);
  return e;
}
