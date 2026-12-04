#include "rt.h"

#include "cpu_moe.h"
#include "env.h"
#include "fatal.h"
#include "fakequant.h"
#include "fp8_gemv.h"
#include "kernels.h"

#include "gguf.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <set>
#include <thread>
#include <utility>

#include "rt_internal.h"

// every per-token buffer from token tok_base to token t0 (null buffers stay null)
void Runtime::shift_tokens(int t0) {
  const ptrdiff_t dt = t0 - tok_base;
  for (const TokPtr& tp : tok_ptrs)
    if (*tp.p) *tp.p = (char*)*tp.p + dt * (ptrdiff_t)tp.bytes;
  tok_base = t0;
}

void Runtime::set_half(int i, int t0) {
  const size_t hb = (size_t)hp.n_embd * hp.hc_mult;
  if (cur_half >= 0) {  // keep the current half's stream pair (unshifted)
    half_h[cur_half] = h - tok_base * hb;
    half_h2[cur_half] = h2 - tok_base * hb;
  }
  shift_tokens(i < 0 ? 0 : t0);
  if (i >= 0) {
    h = half_h[i] + tok_base * hb;
    h2 = half_h2[i] + tok_base * hb;
    ev_staged = half_ev[i].staged;
    ev_dispatched = half_ev[i].dispatched;
    ev_local = half_ev[i].local;
    for (size_t d = 0; d < dies.size(); d++) dies[d].done = half_ev[i].done[d];
  } else {
    h = half_h[0];  // both halves end every layer on the same buffer (two swaps per block)
    h2 = half_h2[0];
    ev_staged = half_ev[0].staged;
    ev_dispatched = half_ev[0].dispatched;
    ev_local = half_ev[0].local;
    for (size_t d = 0; d < dies.size(); d++) dies[d].done = half_ev[0].done[d];
  }
  cur_half = i;
}

std::vector<int32_t> Runtime::verify(const std::vector<int32_t>& chunk) {
  const int M = (int)chunk.size(), HD = hp.head_dim;
  if (M < 1 || M > DSpark::kMaxChunk) throw std::runtime_error("verify: chunk of " + std::to_string(M));
  verify_p0 = n_past_;
  verify_m = M;
  // (the window ring needs no backup: a rejected draft's slots are written again, by the token
  // that takes its position, before any window reads them, and they overwrite nothing still read)
  for (int L = 0; L < hp.n_layer; L++) {
    if (!S[L].cmp_kv) continue;  // ratio > 1 KV sources: the partial group before the chunk
    const int r = m.layers[L].kind.ratio;
    if (!cmp_rows.count(L)) {
      cmp_rows[L] = dalloc<float>((size_t)DSpark::kMaxChunk * 2 * HD);
      cmp_backup[L] = dalloc<float>((size_t)2 * r * HD);
    }
    CHECK(hipMemcpyAsync(cmp_backup[L], S[L].cmp_kv, (size_t)r * HD * 4, hipMemcpyDeviceToDevice, s));
    CHECK(hipMemcpyAsync(cmp_backup[L] + (size_t)r * HD, S[L].cmp_score, (size_t)r * HD * 4, hipMemcpyDeviceToDevice, s));
  }
  verifying = true;
  const auto t_v = Clock::now();
  std::vector<int32_t> next = forward_chunk(chunk);
  trace_host(("verify " + std::to_string(M) + " tokens").c_str(), t_v, Clock::now(), 3);
  verifying = false;
  return next;
}

// M tokens at positions n_past .. in one forward: every token computed exactly as decode()
// would compute it alone (batched kernels are bit-identical per row), the greedy next token
// after each. The sequence advances by M.
std::vector<int32_t> Runtime::forward_chunk(const std::vector<int32_t>& toks, bool head) {
  const int M = (int)toks.size(), E = hp.n_embd, HC = hp.hc_mult;
  const int64_t V = hp.n_vocab;
  if (M < 1 || M > kChunk || (head && M > DSpark::kMaxChunk)) throw std::runtime_error("forward_chunk: " + std::to_string(M) + " tokens");
  head = head && has_head();
  if (n_past_ + M > opt.max_ctx) throw std::runtime_error("runtime: chunk past --max-ctx");
  auto t0 = Clock::now();
  pos = n_past_;
  for (auto& tc : topk_cur) tc.clear();
  std::fill(cand_cur.begin(), cand_cur.end(), nullptr);
  last = Times{};
  marks.clear();
  cur_layer = -1;
  trace_step_begin();
  engram_pending = toks;  // fetched once layer 0 is queued (block_post), before layer 1 reads them
  if (!has_engram) engram_pending.clear();
  engram_p0 = n_past_;
  std::vector<float> emb((size_t)M * E), one_hot((size_t)M * HC, 0.0f);
  for (int t = 0; t < M; t++) {
    const ggml_bf16_t* row = (const ggml_bf16_t*)((const char*)m.tok_embd->data + (size_t)toks[t] * m.tok_embd->nb[1]);
    for (int i = 0; i < E; i++) emb[(size_t)t * E + i] = ggml_bf16_to_fp32(row[i]);
    one_hot[(size_t)t * HC] = 1.0f;
  }
  CHECK(hipMemcpyAsync(x, emb.data(), emb.size() * 4, hipMemcpyHostToDevice, s));
  CHECK(hipMemcpyAsync(pre, one_hot.data(), one_hot.size() * 4, hipMemcpyHostToDevice, s));
  for (int t = 0; t < M; t++) k_repeat(x + (size_t)t * E, E, HC, h + (size_t)t * E * HC, s);
  chunked = true;
  // (a verify chunk goes in one pass, with or without the head)
  if (!head && !verifying && opt.prefill_overlap && M >= 2) {
    // two halves A, B: pre(L, A) pre(L, B) post(L, A) pre(L + 1, A) post(L, B) pre(L + 1, B) ...
    // The host computes A's CPU experts while the GPU runs B's attention, and B's while the GPU
    // runs A's next layer. Causal order holds: B's attention at L follows A's at L.
    const int n0 = M / 2, n[2] = {n0, M - n0}, t0[2] = {0, n0};
    half_h[0] = half_h[1] = h;
    half_h2[0] = half_h2[1] = h2;
    // (a trace, step 212: the host's time in each call: issuing a front; the CPU's experts and issuing a back)
    auto pre_h = [&](int L, int i) {
      const auto ta = Clock::now();
      set_half(i, t0[i]), pos = n_past_ + t0[i], block_pre(L, nullptr, n[i]);
      if (!trace_path.empty()) trace_host(("front L" + std::to_string(L) + half_tag() + " (issue)").c_str(), ta, Clock::now(), 3);
    };
    auto post_h = [&](int L, int i) {
      const auto ta = Clock::now();
      set_half(i, t0[i]), pos = n_past_ + t0[i], block_post(L, nullptr, n[i]);
      if (!trace_path.empty()) trace_host(("back L" + std::to_string(L) + half_tag() + " (CPU experts, issue)").c_str(), ta, Clock::now(), 3);
    };
    pre_h(0, 0);
    pre_h(0, 1);
    for (int L = 0; L < n_run; L++) {
      post_h(L, 0);
      if (L + 1 < n_run) pre_h(L + 1, 0);
      post_h(L, 1);
      if (L + 1 < n_run) pre_h(L + 1, 1);
    }
    set_half(-1, 0);
    pos = n_past_;
  } else {
    for (int L = 0; L < n_run; L++) block(L, nullptr, M);
  }
  cur_layer = -1;
  chunked = false;
  std::vector<int32_t> next;
  if (head) {
    mark("head");
    k_hc_pre(h, pre, E, x, s, M);
    k_rms_norm(x, out_norm, x, E, M, hp.rms_eps, s);
    k_gemv_bf16_m(out_w, (int)V, E, x, M, logits_d, partial, s);
    // the argmax on the GPU, M ids back (README step 88: the host's copy of all the logits and
    // its scan took ~0.5-1 ms per step); the first maximum, as std::max_element
    k_argmax_rows(logits_d, (int)V, M, next_d, s);
    mark("end");
    const auto t_h0 = Clock::now();  // README step 87: the verify step's tail on the steps track
    next.resize(M);
    CHECK(hipMemcpyAsync(next.data(), next_d, (size_t)M * 4, hipMemcpyDeviceToHost, s));
    if (keep_verify_logits) {
      verify_logits_.resize((size_t)M * V);
      CHECK(hipMemcpyAsync(verify_logits_.data(), logits_d, (size_t)M * V * 4, hipMemcpyDeviceToHost, s));
    }
    CHECK(hipStreamSynchronize(s));
    trace_host("tail: the head's wait and the ids to host", t_h0, Clock::now(), 3);
  } else {
    mark("end");
    CHECK(hipStreamSynchronize(s));
  }
  if (route_log) write_route_records(toks.data(), M);
  const auto t_c0 = Clock::now();
  if (cache) cache->step(M);  // a step boundary: the forward's GPU work has finished
  if (cache) trace_host("tail: cache step", t_c0, Clock::now(), 3);
  n_past_ += M;
  const auto t_b0 = Clock::now();
  tokens_.insert(tokens_.end(), toks.begin(), toks.end());
  if (profile) {
    last_groups.clear();
    for (size_t i = 0; i + 1 < marks.size(); i++) {
      float ms;
      CHECK(hipEventElapsedTime(&ms, marks[i].second, marks[i + 1].second));
      last_groups[marks[i].first] += ms;
    }
  }
  if (profile) fold_misses();
  trace_step_end();
  trace_host("tail: profile and trace bookkeeping", t_b0, Clock::now(), 3);
  last.total_ms = ms_since(t0);
  return next;
}

void Runtime::mark(int slot) { mark_state(false, slot); }
void Runtime::rewind(int slot) {
  if (slot < 0 || slot >= kMarks || mark_past[slot] < 0) throw std::runtime_error("rewind without a mark");
  mark_state(true, slot);
}

void Runtime::mark_state(bool restore, int slot) {
  const int HD = hp.head_dim;
  if (slot < 0 || slot >= kMarks) throw std::runtime_error("mark: no such slot");
  auto copy = [&](float* live, float* saved, size_t n) {
    CHECK(hipMemcpyAsync(restore ? live : saved, restore ? saved : live, n * 4, hipMemcpyDeviceToDevice, s));
  };
  if (mark_past[slot] < 0 && !restore) {  // the slot's first mark: the copies' buffers
    for (int L = 0; L < hp.n_layer; L++) {
      if (!S[L].win) continue;
      S[L].win_mark[slot] = dalloc<float>((size_t)ring_n * HD);
      if (S[L].cmp_kv) S[L].cmp_mark[slot] = dalloc<float>(2 * (size_t)m.layers[L].kind.ratio * HD);
    }
    // dalloc's zero fill is not on stream s: without this it could land after the first copies
    CHECK(hipDeviceSynchronize());
  }
  for (int L = 0; L < hp.n_layer; L++) {
    if (!S[L].win) continue;
    const size_t nc = S[L].cmp_kv ? (size_t)m.layers[L].kind.ratio * HD : 0;
    copy(S[L].win, S[L].win_mark[slot], (size_t)ring_n * HD);
    if (nc) {
      copy(S[L].cmp_kv, S[L].cmp_mark[slot], nc);
      copy(S[L].cmp_score, S[L].cmp_mark[slot] + nc, nc);
    }
  }
  if (dspark) dspark->mark_rings(restore, slot);
  CHECK(hipStreamSynchronize(s));
  if (restore) {
    n_past_ = mark_past[slot];
    tokens_.resize(n_past_);
  } else {
    mark_past[slot] = n_past_;
  }
}

void Runtime::commit(int n_keep) {
  const auto t_c0 = Clock::now();  // README step 86: commit's parts on the steps track
  const int HD = hp.head_dim, M = verify_m;
  if (n_keep < 1 || n_keep > M || n_past_ != verify_p0 + M) throw std::runtime_error("commit without a matching verify");
  // compressor partial groups: each slot from the last kept position writing it, else as before
  for (auto& [L, rows] : cmp_rows) {
    const int r = m.layers[L].kind.ratio;
    for (int slot = 0; slot < r; slot++) {
      int last = -1;
      for (int i = 0; i < n_keep; i++)
        if ((verify_p0 + i) % r == slot) last = i;
      const float* kv = last >= 0 ? rows + (size_t)last * 2 * HD : cmp_backup[L] + (size_t)slot * HD;
      const float* sc = last >= 0 ? rows + (size_t)last * 2 * HD + HD : cmp_backup[L] + (size_t)(r + slot) * HD;
      CHECK(hipMemcpyAsync(S[L].cmp_kv + (size_t)slot * HD, kv, HD * sizeof(float), hipMemcpyDeviceToDevice, s));
      CHECK(hipMemcpyAsync(S[L].cmp_score + (size_t)slot * HD, sc, HD * sizeof(float), hipMemcpyDeviceToDevice, s));
    }
  }
  n_past_ = verify_p0 + n_keep;
  tokens_.resize(n_past_);
  const auto t_c1 = Clock::now();
  if (dspark) {
    const size_t nh = dspark->target_layers.size() * hp.n_embd;
    for (int i = 0; i < n_keep; i++) dspark->seed(verify_p0 + i, dspark->hid_chunk + (size_t)i * nh);
    CHECK(hipMemcpyAsync(dspark->main_hidden, dspark->hid_chunk + (size_t)(n_keep - 1) * nh, nh * 4, hipMemcpyDeviceToDevice, s));
  }
  const auto t_c2 = Clock::now();
  CHECK(hipStreamSynchronize(s));
  const auto t_c3 = Clock::now();
  if (!trace_path.empty()) {
    trace_host(("commit " + std::to_string(n_keep) + " of " + std::to_string(M)).c_str(), t_c0, t_c3, 3);
    trace_host("commit: compressor rows (issue)", t_c0, t_c1, 3);
    trace_host("commit: draft seed (issue)", t_c1, t_c2, 3);
    trace_host("commit: synchronize", t_c2, t_c3, 3);
  }
  verify_m = 0;
}

DraftResult Runtime::draft(int32_t anchor, bool keep_logits) {
  if (!dspark) throw std::runtime_error("no DSpark draft loaded");
  const auto t0 = Clock::now();
  DraftResult r = dspark->draft(anchor, n_past_ - 1, keep_logits);
  trace_host("draft", t0, Clock::now(), 3);
  return r;
}

// The placement's top pairs into the dies' free memory (after everything else is allocated),
// one loader thread per die, and the [layer][expert] table the dispatch kernel reads.
void Runtime::setup_experts() {
  if (opt.placement.empty()) return;
  const int E = hp.n_embd, F = hp.n_ff_exp, X = hp.n_expert;
  if ((int)opt.moe_dies.size() > kMoeMaxDies) throw std::runtime_error("at most 4 dies for experts");
  dies.resize(opt.moe_dies.size());
  for (size_t i = 0; i < dies.size(); i++) {  // per-die buffers first, then measure what is left
    Die& d = dies[i];
    d.dev = opt.moe_dies[i];
    use(d);
    CHECK(hipMalloc(&d.scratch, opt.canon ? fp4_moe_canon_rows_scratch_bytes(E, F, kMoeMaxK, kChunk)
                                          : fp4_moe_scratch_bytes(E, F, kMoeMaxK, kChunk)));
    const size_t y_rows = (size_t)kChunk * (opt.canon ? kMoeMaxK : 1);  // canon: one row per expert
    if (!is_home(d)) {
      CHECK(hipStreamCreateWithFlags(&d.st, hipStreamNonBlocking));
      CHECK(hipEventCreateWithFlags(&d.done, hipEventDisableTiming));
      CHECK(hipEventCreateWithFlags(&d.done_more, hipEventDisableTiming));
      CHECK(hipMalloc(&d.d_in, moe_block_bytes(kChunk)));
      CHECK(hipMalloc(&d.d_y, y_rows * E * 4));
      CHECK(hipHostMalloc(&d.h_y, y_rows * E * 4, 0));
    }
    use_home();
    d.y_home = dalloc<float>((size_t)kChunk * E);
  }
  CHECK(hipStreamCreateWithFlags(&s_local, hipStreamNonBlocking));
  CHECK(hipEventCreateWithFlags(&ev_dispatched, hipEventDisableTiming));
  CHECK(hipEventCreateWithFlags(&ev_local, hipEventDisableTiming));
  if (const char* e = getenv("DS_EARLY_ROWS")) early_rows_per_tok = std::max(1, atoi(e));  // tests: 1 forces second copies
  CHECK(hipStreamCreateWithFlags(&s_gather, hipStreamNonBlocking));
  CHECK(hipEventCreateWithFlags(&ev_gathered, hipEventDisableTiming));
  mem_mark("expert path buffers (per die: scratch, staging)");
  std::vector<int> cap;
  cap.reserve(dies.size());
  // the home die's pool also holds the draft's experts, after the main model's slots
  const int n_draft = dspark ? dspark->pool_slots() : 0;
  for (const Die& d : dies)
    cap.push_back(std::max(0, pool_slots_that_fit(d.dev, E, F, (size_t)(opt.reserve_gb * 1e9)) - (is_home(d) ? n_draft : 0)));
  std::vector<bool> loaded(hp.n_layer);
  for (int L = 0; L < hp.n_layer; L++) loaded[L] = m.layers[L].loaded;
  placement = place_experts(read_placement(opt.placement), hp.n_layer, X, cap, loaded);
  auto t0 = Clock::now();
  std::vector<std::thread> th;
  std::vector<std::string> errors(dies.size());
  for (size_t i = 0; i < dies.size(); i++)
    th.emplace_back([&, i] {
      try {
        Die& d = dies[i];
        d.pool = pool_create(d.dev, placement.used[i] + (is_home(d) ? n_draft : 0), E, F);
        use(d);
        hipStream_t ls;
        CHECK(hipStreamCreate(&ls));
        for (int L = 0; L < hp.n_layer; L++)
          for (int e = 0; e < X; e++) {
            if (placement.at(L, e) != (int)i) continue;
            const Layer& l = m.layers[L];
            auto ex = [&](const ggml_tensor* t) { return (const char*)t->data + (size_t)e * t->nb[2]; };
            pool_load(d.pool, placement.slot[(size_t)L * X + e], ex(l.gate_exps), ex(l.up_exps), ex(l.down_exps), ls);
          }
        CHECK(hipStreamSynchronize(ls));
        CHECK(hipStreamDestroy(ls));
      } catch (const std::exception& ex) {
        errors[i] = ex.what();
      }
    });
  for (auto& t : th) t.join();
  for (auto& e : errors) if (!e.empty()) throw std::runtime_error("expert upload: " + e);
  use_home();
  if (n_draft > 0)
    for (size_t i = 0; i < dies.size(); i++)
      if (is_home(dies[i])) dspark->load_experts(dies[i].pool, placement.used[i]);
  mem_mark("expert slots");
  std::vector<int>& table = h_table;
  table.assign((size_t)hp.n_layer * X, kOnCpu);
  size_t n_gpu = 0;
  for (size_t k = 0; k < table.size(); k++) {
    table[k] = placement.die[k] < 0 ? kOnCpu : table_entry(placement.die[k], placement.slot[k]);
    n_gpu += placement.die[k] >= 0;
  }
  d_table = dalloc<int>(table.size());
  upload_table();
  fprintf(stderr, "# runtime: %zu experts (%.1f%% of the loaded layers' pairs) on GPUs", n_gpu,
          100.0 * n_gpu / (std::count(loaded.begin(), loaded.end(), true) * X));
  for (size_t i = 0; i < dies.size(); i++) fprintf(stderr, "%s%d: %d", i ? ", " : " (", dies[i].dev, placement.used[i]);
  fprintf(stderr, "), loaded in %.1f s\n", ms_since(t0) / 1000);
  if (opt.cache_loads > 0) {
    std::vector<ExpertPool*> pools;
    pools.reserve(dies.size());
    for (Die& d : dies) pools.push_back(&d.pool);
    int home_die = -1;  // the home die (its index in dies) keeps its startup experts (README step 86)
    for (size_t i = 0; i < dies.size(); i++)
      if (is_home(dies[i])) home_die = (int)i;
    cache.reset(new ExpertCache(m, pools, h_table, d_table, X,
                                {opt.cache_loads, opt.cache_period, opt.cache_window, opt.cache_wait, opt.cache_min, home_die}));
    fprintf(stderr, "# expert cache: up to %.0f loads/s, rebalance every %d tokens over the last %d%s\n", opt.cache_loads,
            opt.cache_period, opt.cache_window, opt.canon ? "" : " (without --canon the output depends on load timing)");
    use_home();
  }
}

Runtime::~Runtime() {
  fatal_phase("runtime: the last synchronize, trace and reports");
  (void)hipStreamSynchronize(s);
  trace_write();
  ll.loader.reset();  // its threads, before the pools they load into
  if (attn_check)
    fprintf(stderr, "# attention check (README step 68): %ld launches, %ld tokens, %ld differ from one-token launches\n",
            attn_check_calls, attn_check_tokens, attn_check_bad);
  if (cmp_check)
    fprintf(stderr, "# DS_CMP_CHECK: %ld units (%ld groups) of the compressor against the tokens one by one, %ld units differ\n", cmp_check_units, cmp_check_groups, cmp_check_bad);
  if (idx_check)
    fprintf(stderr, "# DS_IDX_CHECK: %ld queries of prompt units against one-query launches, %ld selections differ\n", idx_check_tokens, idx_check_bad);
  if (n_gather_dies)
    fprintf(stderr, "# short forwards: %ld of %ld (die, layer) results needed a second copy (%d rows per token in the first)\n",
            n_gather_more, n_gather_dies, early_rows_per_tok);
  if (cache) {
    const ExpertCache::Stats cs = cache->stats();
    fprintf(stderr, "# expert cache: %ld rebalances, %ld swaps planned, %ld loads started, %ld published\n", cs.rebalances,
            cs.swaps_planned, cs.loads_started, cs.loads_published);
    fatal_phase("runtime: the expert cache and its loader");
    cache.reset();
  }
  if (profile) {
    long tot = 0;
    for (auto& row : miss_hist) for (auto& c : row) tot += c.n;
    if (tot) {
      static const char* mn[4] = {"1", "2-3", "4-6", "7+"};
      static const char* dn[7] = {"0", "1", "2", "3", "4", "5-7", "8+"};
      fprintf(stderr, "# CPU experts per layer (generation): tokens in the forward, distinct CPU experts: layers, mean pairs, "
              "CPU ms, the GPU's wait ms (mean per layer)\n");
      for (int a = 0; a < 4; a++)
        for (int b = 0; b < 7; b++) {
          const MissCell& c = miss_hist[a][b];
          if (!c.n) continue;
          fprintf(stderr, "#   %3s tokens, %3s experts: %6ld layers (%4.1f%%), %5.2f pairs, CPU %6.3f ms, GPU waits %6.3f ms\n", mn[a], dn[b],
                  c.n, 100.0 * c.n / tot, (double)c.pairs / c.n, c.cpu_ms / c.n, c.wait_ms / c.n);
        }
    }
  }
  if (profile) {
    long tot = 0;
    for (auto& p : pred_hist) tot += p.layers;
    if (tot) {
      static const char* mn[4] = {"1", "2-3", "4-6", "7+"};
      fprintf(stderr, "# prefetch prediction (generation): tokens in the forward: layers, with CPU experts; the guess among them: "
              "cache's top-1 non-resident, any of its top 3, previous forward's top CPU expert; guesses on layers without any\n");
      for (int a = 0; a < 4; a++) {
        const PredCell& p = pred_hist[a];
        if (!p.layers) continue;
        const double w = std::max(1L, p.with_cpu);
        fprintf(stderr, "#   %3s tokens: %6ld layers, %6ld with CPU experts (%4.1f%%); top-1 %4.1f%%, top-3 %4.1f%%, previous %4.1f%%; "
                "wasted on %4.1f%% of layers\n", mn[a], p.layers, p.with_cpu, 100.0 * p.with_cpu / p.layers, 100.0 * p.freq1 / w,
                100.0 * p.freq3 / w, 100.0 * p.prev1 / w, 100.0 * p.wasted / p.layers);
      }
    }
  }
  if (profile && cpu_moe && cpu_moe->bstats.calls) {
    const auto& b = cpu_moe->bstats;
    fprintf(stderr, "# CPU experts, batched: %ld calls, %ld pairs over %ld experts (by tokens: 1 %ld, 2-3 %ld, 4-7 %ld, 8-15 %ld, 16+ %ld); "
            "ms: prep %.0f inputs %.0f gate_up %.0f act %.0f down %.0f sum %.0f (%.3f ms per pair)\n",
            b.calls, b.pairs, b.experts, b.by_tokens[0], b.by_tokens[1], b.by_tokens[2], b.by_tokens[3], b.by_tokens[4], b.prep,
            b.inputs, b.gate_up, b.act, b.down, b.sum, (b.prep + b.inputs + b.gate_up + b.act + b.down + b.sum) / b.pairs);
  }
  fatal_phase("runtime: the draft");
  dspark.reset();
  fatal_phase("runtime: the CPU expert kernel");
  cpu_moe.reset();
  fatal_phase("runtime: the dies' pools, buffers and streams");
  for (Die& d : dies) {
    (void)hipSetDevice(d.dev);
    if (d.st) (void)hipStreamSynchronize(d.st);
    pool_free(d.pool);
    (void)hipSetDevice(d.dev);
    (void)hipFree(d.scratch);
    if (d.st) {
      (void)hipEventDestroy(d.done_more);
      (void)hipFree(d.d_in);
      (void)hipFree(d.d_y);
      (void)hipHostFree(d.h_y);
      (void)hipEventDestroy(d.done);
      (void)hipStreamDestroy(d.st);
    }
    (void)hipSetDevice(opt.gpu);
    (void)hipFree(d.y_home);
  }
  fatal_phase("runtime: the home die's streams, events and buffers");
  (void)hipSetDevice(opt.gpu);
  if (d_table) (void)hipFree(d_table);
  if (s_local) {
    (void)hipStreamSynchronize(s_local);
    (void)hipStreamDestroy(s_local);
    (void)hipEventDestroy(ev_dispatched);
    (void)hipEventDestroy(ev_local);
  }
  if (s_gather) {
    (void)hipStreamSynchronize(s_gather);
    (void)hipStreamDestroy(s_gather);
    (void)hipEventDestroy(ev_gathered);
  }
  (void)hipEventDestroy(ev_staged);
  for (auto& [L, p] : cmp_rows) (void)hipFree(p);
  for (auto& [L, p] : cmp_backup) (void)hipFree(p);
  if (route_log) fclose(route_log);
  if (d_route) (void)hipFree(d_route);
  for (void* p : owned) (void)hipFree(p);
  for (const LayerState& st : S)
    for (float* p : {st.win, st.cmp_kv, st.cmp_score, st.comp, st.idx_k}) if (p) (void)hipFree(p);
  for (void* p : {(void*)h, (void*)h2, (void*)pre, (void*)a_pre, (void*)a_post, (void*)a_comb, (void*)f_pre, (void*)f_post,
                  (void*)f_comb, (void*)mixes, (void*)x, (void*)t1, (void*)qr, (void*)q, (void*)kvv, (void*)o, (void*)oa,
                  (void*)y, (void*)ysh, (void*)yr, (void*)canon_rows, (void*)canon_where, (void*)logits_d, (void*)next_d, (void*)partial, (void*)A.q, (void*)A.s, (void*)B.q, (void*)B.s, (void*)cmp_kvn,
                  (void*)cmp_sc, (void*)lat, (void*)ik, (void*)iq, (void*)iw, (void*)iscore, (void*)iscore_m, (void*)iq_m, (void*)iw_m, (void*)lat_m, (void*)ik_m, (void*)cand_keep, (void*)cand_bscore, (void*)cand_bidx, (void*)gate, (void*)up,
                  (void*)act, (void*)router_logits, (void*)d_moe.lists, (void*)rw, (void*)rids, (void*)att_scratch, (void*)erows, (void*)ekv, (void*)iota,
                  fp8_buf, (void*)freqs_buf})
    (void)hipFree(p);
  for (auto& [L, p] : topk_buf) (void)hipFree(p);
  for (void* p : {(void*)h_moe.lists, (void*)h_yr, (void*)h_erows}) (void)hipHostFree(p);
  for (void* p : {(void*)carry.h, (void*)carry.pre, (void*)carry.cand})
    if (p) (void)hipHostFree(p);
  for (auto& [L, p] : carry.topk) (void)hipHostFree(p);
  if (carry.st) {
    (void)hipStreamSynchronize(carry.st);
    for (void* p : {(void*)carry.in[0], (void*)carry.in[1], (void*)carry.out[0], (void*)carry.out[1], (void*)carry.pre_in[0], (void*)carry.pre_in[1],
                    (void*)carry.pre_out[0], (void*)carry.pre_out[1], (void*)carry.topk_in[0], (void*)carry.topk_in[1]})
      if (p) (void)hipFree(p);
    for (hipEvent_t* evs : {carry.ev_in, carry.ev_taken, carry.ev_out, carry.ev_left})
      for (int i = 0; i < 2; i++) (void)hipEventDestroy(evs[i]);
    (void)hipStreamDestroy(carry.st);
  }
  for (hipEvent_t e : ev_pool) (void)hipEventDestroy(e);
  (void)hipStreamDestroy(s);
  (void)hipStreamSynchronize(s_engram);
  (void)hipStreamDestroy(s_engram);
  (void)hipEventDestroy(ev_engram);
  fatal_phase("runtime: destroyed its GPU objects (members left)");
}

// ------------------------------------------------------------------ pieces

// act_quant an activation into a code set (once per distinct input)
void Runtime::quant(const float* xin, int n, Codes c, int M) { fp8_quant_act(xin, c.q, c.s, M, n, s); }

// the exact fp8 GEMV on a quantized input (rows_per_group: block-diagonal, attn_output_a)
void Runtime::gemv8(const Fp8W& w, Codes c, float* yout, int rows_per_group, int M) {
  // at most 8 inputs per call; every row's result is the same at any M (fp8_gemv.h)
  const int rpg = rows_per_group ? rows_per_group : w.N, Kt = w.K * (w.N / rpg);
  if (M > 8) {  // prompt chunks: the many-input kernel (the same bits as one input at a time)
    fp8_gemm(w.q, w.s, w.N, w.K, rpg, Fp8Act{c.q, c.s}, M, yout, s, w.stride);
    return;
  }
  for (int m0 = 0; m0 < M; m0 += 8)
    fp8_gemv(w.q, w.s, w.N, w.K, rpg, Fp8Act{c.q + (size_t)m0 * Kt, c.s + (size_t)m0 * Kt / 32}, std::min(8, M - m0),
             yout + (size_t)m0 * w.N, s, w.stride);
}

// for --record: the dies that hold experts, how many each got at startup, the cache's totals
Runtime::ExpertStats Runtime::expert_stats() const {
  ExpertStats r;
  for (size_t i = 0; i < dies.size(); i++) {
    r.dies.push_back(dies[i].dev);
    r.placed.push_back(i < placement.used.size() ? placement.used[i] : 0);
  }
  r.has_cache = (bool)cache;
  if (cache) r.cache = cache->stats();
  return r;
}

void Runtime::tap(Taps* taps, const char* name, const float* d, const std::vector<int64_t>& ne) {
  if (!taps) return;
  Tap t;
  t.ne = ne;
  int64_t n = 1;
  for (auto v : ne) n *= v;
  t.f.resize(n);
  CHECK(hipMemcpyAsync(t.f.data(), d, n * 4, hipMemcpyDeviceToHost, s));
  CHECK(hipStreamSynchronize(s));
  (*taps)[name] = std::move(t);
}

// The engram rows depend only on the tokens, so every engram layer's rows are gathered once per
// forward (host: hash, read the mmap'd mxfp8 rows, convert) and go to the GPU in one copy; the
// layers then only compute. Called through fetch_engram_pending(), once layer 0 is queued (README
// step 73). h_erows is rewritten by the next forward, after this one's last sync.
void Runtime::fetch_engram_rows(const std::vector<int32_t>& chunk, int p0) {
  const int n_cols = hp.engram_cols(), D = hp.engram_dim, n_slots = (int)hp.engram_layers.size();
  const size_t n = (size_t)n_cols * D;  // one token's rows of one slot
  const ggml_tensor* tab = m.engram_table;  // host mmap, mxfp8
  // the rows by pread from the page cache: through the mapping, nearly every row was a minor page
  // fault (~7 us each, ~200 per 5-token fetch; README step 73)
  size_t tab_off = 0;
  const int tab_fd = m.file_of(tab->data, tab_off);
  const size_t row_bytes = mxfp8_row_bytes(D);  // (not tab->nb[1]: model.h)
  std::vector<char> row(row_bytes);
  std::vector<int32_t> hs = tokens_;  // the history up to and including each chunk token
  for (size_t t = 0; t < chunk.size(); t++) {
    hs.push_back(chunk[t]);
    for (int e = 0; e < n_slots; e++) {
      const std::vector<int32_t> rows = engram_rows(hp, hs, e, p0 + (int)t);
      for (int c = 0; c < n_cols; c++) {
        const char* src = (const char*)tab->data + (size_t)rows[c] * row_bytes;
        if (tab_fd >= 0 && pread(tab_fd, row.data(), row_bytes, (off_t)(tab_off + (size_t)rows[c] * row_bytes)) == (ssize_t)row_bytes)
          src = row.data();
        mxfp8_to_float(src, h_erows + ((size_t)e * kChunk + t) * n + (size_t)c * D, D);
      }
    }
  }
  // only this forward's rows of each slot (README step 48: copying all kChunk rows cost a decode
  // step ~2 ms once kChunk grew to 512)
  // On their own stream: erows is free (the previous forward ended with a sync) and the engram
  // layers wait for ev_engram.
  for (int e = 0; e < n_slots; e++)
    CHECK(hipMemcpyAsync(erows + (size_t)e * kChunk * n, h_erows + (size_t)e * kChunk * n, chunk.size() * n * 4,
                         hipMemcpyHostToDevice, s_engram));
  CHECK(hipEventRecord(ev_engram, s_engram));
  engram_copied = true;
}

void Runtime::fetch_engram_pending() {
  const auto t0 = Clock::now();
  if (engram_copied) CHECK(hipStreamSynchronize(s_engram));  // no engram layer read the last copy
  fetch_engram_rows(engram_pending, engram_p0);
  engram_pending.clear();
  trace_host("engram fetch", t0, Clock::now(), 1);
}

void Runtime::engram(int L, int M) {
  const int n = hp.engram_cols() * hp.engram_dim, E = hp.n_embd, HC = hp.hc_mult;
  if (engram_copied) {
    CHECK(hipStreamWaitEvent(s, ev_engram, 0));
    engram_copied = false;
  }
  quant(erows + (size_t)m.layers[L].kind.engram * kChunk * n, n, B, M);
  gemv8(W[L].engram_kv, B, ekv, 0, M);
  for (int t = 0; t < M; t++)
    k_engram(h + (size_t)t * E * HC, ekv + (size_t)t * E * (HC + 1), W[L].engram_gate, HC, E, hp.rms_eps, s);
}

void Runtime::block(int L, Taps* taps, int M) {
  block_pre(L, taps, M);
  block_post(L, taps, M);
}

// up to the routed experts started (GPU work only: the host does not wait)
void Runtime::block_pre(int L, Taps* taps, int M) {
  cur_layer = L;
  cur_part = 0;
  const LayerW& w = W[L];
  const int E = hp.n_embd, HC = hp.hc_mult, MIX = (2 + HC) * HC;
  const float eps = hp.rms_eps;
  auto ht = [&](int t) { return h + (size_t)t * E * HC; };
  if (!engram_pending.empty() && m.layers[L].kind.engram >= 0) fetch_engram_pending();  // an engram layer first
  mark("engram");
  if (m.layers[L].kind.engram >= 0) engram(L, M);
  tap(taps, "h_in", h, {E, HC, 1});
  if (dspark) {  // the draft reads this layer's input stream, averaged over the hc copies
    const int d = dspark->target_index(L);
    const size_t nh = dspark->target_layers.size() * E;
    if (d >= 0)
      for (int t = 0; t < M; t++)  // in a chunk, per position (verify: only kept ones seed the draft)
        k_hc_pre(ht(t), dspark->quarter, E, (chunked ? dspark->hid_chunk + t * nh : dspark->main_hidden) + (size_t)d * E, s);
  }
  mark("hc");
  // each sublayer's mixes give the next sublayer's input mix (as the reference's Block)
  k_gemv_f32_m(w.hc_attn_fn, MIX, E * HC, h, M, mixes, partial, s);
  k_hc_split(h, E * HC, mixes, w.hc_attn_scale, w.hc_attn_base, eps, hp.hc_eps, hp.hc_iters, a_pre, a_post, a_comb, s, M);
  k_hc_pre_norm(h, pre, w.attn_norm, E, eps, x, s, M);
  tap(taps, "attn_in", x, {E, 1});
  attention(L, x, y, M);
  tap(taps, "attn_out", y, {E, 1});
  mark("hc");
  k_hc_post(y, h, a_post, a_comb, E, h2, s, M);
  std::swap(h, h2);
  k_gemv_f32_m(w.hc_ffn_fn, MIX, E * HC, h, M, mixes, partial, s);
  k_hc_split(h, E * HC, mixes, w.hc_ffn_scale, w.hc_ffn_base, eps, hp.hc_eps, hp.hc_iters, f_pre, f_post, f_comb, s, M);
  k_hc_pre_norm(h, a_pre, w.ffn_norm, E, eps, d_moe.x, s, M);
  tap(taps, "ffn_in", d_moe.x, {E, 1});
  moe_launch(L, M);
}

// from the CPU's experts (the host computes them) to the block output
void Runtime::block_post(int L, Taps* taps, int M) {
  cur_layer = L;
  cur_part = 1;
  if (!engram_pending.empty()) fetch_engram_pending();  // the GPU is busy with this layer's front
  const int E = hp.n_embd, HC = hp.hc_mult;
  moe_finish(L, y, M, taps);
  tap(taps, "ffn_out", y, {E, 1});
  mark("hc");
  k_hc_post(y, h, f_post, f_comb, E, h2, s, M);
  std::swap(h, h2);
  CHECK(hipMemcpyAsync(pre, f_pre, (size_t)M * HC * 4, hipMemcpyDeviceToDevice, s));
  tap(taps, "h_out", h, {E, HC, 1});
  tap(taps, "pre_out", pre, {HC, 1});
  if (taps && m.layers[L].kind.index_source && topk_cur[0].count(L)) {
    const int n_comp = (pos + 1) / m.layers[L].kind.ratio, K = std::min(hp.idx_topk, n_comp);
    Tap tp;
    tp.ne = {K, 1};
    tp.i.resize(K);
    CHECK(hipMemcpyAsync(tp.i.data(), topk_cur[0][L], K * sizeof(int), hipMemcpyDeviceToHost, s));
    CHECK(hipStreamSynchronize(s));
    (*taps)["topk"] = tp;
  }
}

// ------------------------------------------------------------------ entry points

void Runtime::begin_step(int32_t tok) {
  // the compressed caches and the top-k hold max_ctx positions
  if (n_past_ >= opt.max_ctx) throw std::runtime_error("runtime: position " + std::to_string(n_past_) + " is past --max-ctx " + std::to_string(opt.max_ctx));
  pos = n_past_;
  token = tok;
  for (auto& tc : topk_cur) tc.clear();
  std::fill(cand_cur.begin(), cand_cur.end(), nullptr);
  last = Times{};
  marks.clear();
  cur_layer = -1;
  trace_step_begin();
  engram_pending = {tok};
  if (!has_engram) engram_pending.clear();
  engram_p0 = n_past_;
}

// Routing log format (little endian):
//   header: "DSRT" magic, int32 version = 2, int32 n_layer, int32 k
//   per token forwarded: int32 pos, int32 token, int32 is_prompt, int32 step (the forward: a
//   verify chunk logs its tokens with one step, rejected drafts included; a position logged again
//   later was rolled back, the last record of a position is the committed one), int16
//   ids[n_layer][k], float w[n_layer][k]
// Layers that are not loaded log ids -1. Version 1 had no step field.
void Runtime::log_routing(const std::string& path) {
  route_log = fopen(path.c_str(), "wb");
  if (!route_log) throw std::runtime_error("cannot write " + path);
  const int32_t hdr[3] = {2, hp.n_layer, hp.n_expert_used};
  fwrite("DSRT", 1, 4, route_log);
  fwrite(hdr, 4, 3, route_log);
  d_route = dalloc<int>((size_t)kChunk * hp.n_layer * 16);
}

// the M tokens of the forward that started at position `pos`
void Runtime::write_route_records(const int32_t* toks, int M) {
  const int nl = hp.n_layer, k = hp.n_expert_used;
  std::vector<int32_t> buf((size_t)M * nl * 16);
  CHECK(hipMemcpy(buf.data(), d_route, buf.size() * 4, hipMemcpyDeviceToHost));
  for (int t = 0; t < M; t++) {
    const int32_t head[4] = {pos + t, toks[t], in_prefill ? 1 : 0, route_step};
    std::vector<int16_t> ids((size_t)nl * k, -1);
    std::vector<float> w((size_t)nl * k, 0.0f);
    for (int L = 0; L < nl; L++) {
      if (!m.layers[L].loaded) continue;
      const int32_t* r = buf.data() + ((size_t)t * nl + L) * 16;
      for (int j = 0; j < k; j++) {
        ids[L * k + j] = (int16_t)r[j];
        memcpy(&w[L * k + j], &r[8 + j], 4);
      }
    }
    fwrite(head, 4, 4, route_log);
    fwrite(ids.data(), 2, ids.size(), route_log);
    fwrite(w.data(), 4, w.size(), route_log);
  }
  route_step++;
}

void Runtime::end_step() {
  CHECK(hipStreamSynchronize(s));
  if (route_log) write_route_records(&token, 1);
  if (cache) cache->step(1);  // a step boundary: no GPU work reads a pool now
  n_past_++;
  tokens_.push_back(token);
}

Taps Runtime::run_layer(int L, const std::vector<float>& h_in, const std::vector<float>& pre_in) {
  Taps taps;
  CHECK(hipMemcpyAsync(h, h_in.data(), h_in.size() * 4, hipMemcpyHostToDevice, s));
  CHECK(hipMemcpyAsync(pre, pre_in.data(), pre_in.size() * 4, hipMemcpyHostToDevice, s));
  block(L, &taps);
  CHECK(hipStreamSynchronize(s));
  return taps;
}

void Runtime::use_home() const { CHECK(hipSetDevice(opt.gpu)); }
void Runtime::use(const Die& d) const { CHECK(hipSetDevice(d.dev)); }

void Runtime::upload_table(int L) {
  const size_t first = L < 0 ? 0 : (size_t)L * hp.n_expert, n = L < 0 ? h_table.size() : (size_t)hp.n_expert;
  CHECK(hipMemcpy(d_table + first, h_table.data() + first, n * sizeof(int), hipMemcpyHostToDevice));
}

std::vector<float> Runtime::decode(int32_t tok, bool want_logits) {
  auto t0 = Clock::now();
  begin_step(tok);
  const int E = hp.n_embd, HC = hp.hc_mult;
  // embedding (bf16 row of the host table) into hc copies; the first block's pre-mix is copy 0
  std::vector<float> emb(E), one_hot(HC, 0.0f);
  const ggml_bf16_t* row = (const ggml_bf16_t*)((const char*)m.tok_embd->data + (size_t)tok * m.tok_embd->nb[1]);
  for (int i = 0; i < E; i++) emb[i] = ggml_bf16_to_fp32(row[i]);
  one_hot[0] = 1.0f;
  CHECK(hipMemcpyAsync(x, emb.data(), E * sizeof(float), hipMemcpyHostToDevice, s));
  CHECK(hipMemcpyAsync(pre, one_hot.data(), HC * sizeof(float), hipMemcpyHostToDevice, s));
  k_repeat(x, E, HC, h, s);
  for (int L = 0; L < n_run; L++) block(L, nullptr);
  cur_layer = -1;
  if (dspark) dspark->seed(pos);  // this position's K/V into the draft's window rings
  if (!want_logits || !has_head()) {
    mark("end");
    end_step();
    step_stats();
    last.total_ms = ms_since(t0);
    trace_host("decode (no logits)", t0, Clock::now(), 3);
    return {};
  }
  // head: collapse with the last pre-mix, norm, logits
  mark("head");
  k_hc_pre(h, pre, E, x, s);
  k_rms_norm(x, out_norm, x, E, 1, hp.rms_eps, s);
  k_gemv_bf16(out_w, hp.n_vocab, E, x, logits_d, partial, s);
  std::vector<float> logits(hp.n_vocab);
  mark("end");
  CHECK(hipMemcpyAsync(logits.data(), logits_d, logits.size() * 4, hipMemcpyDeviceToHost, s));
  end_step();
  step_stats();
  last.total_ms = ms_since(t0);
  trace_host("decode", t0, Clock::now(), 3);
  return logits;
}

