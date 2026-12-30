#include "rt.h"

#include "fp8_gemv.h"
#include "kernels.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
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

void Runtime::head_logits(const float* xn, int M, float* out) {
  if (split_head) split_head->logits(xn, M, out, partial);
  else k_gemv_bf16_m(out_w, hp.n_vocab, hp.n_embd, xn, M, out, partial, s);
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
  if (!head && !verifying && M >= 2) {
    // two halves A, B: pre(L, A) pre(L, B) post(L, A) pre(L + 1, A) post(L, B) pre(L + 1, B) ...
    // The host computes A's CPU experts while the GPU runs B's attention, and B's while the GPU
    // runs A's next layer. Causal order holds: B's attention at L follows A's at L.
    const int n0 = M / 2, n[2] = {n0, M - n0}, t0[2] = {0, n0};
    half_h[0] = half_h[1] = h;
    half_h2[0] = half_h2[1] = h2;
    // (a trace, step 212: the host's time in each call: issuing a front; the CPU's experts and issuing a back)
    auto pre_h = [&](int L, int i) {
      const auto ta = Clock::now();
      set_half(i, t0[i]), pos = n_past_ + t0[i], block_pre(L, nullptr, n[i], prompt_part(L, true));
      if (!trace_path.empty()) trace_host(("front L" + std::to_string(L) + half_tag() + " (issue)").c_str(), ta, Clock::now(), 3);
    };
    auto post_h = [&](int L, int i) {
      const auto ta = Clock::now();
      set_half(i, t0[i]), pos = n_past_ + t0[i];
      if (const LayerPart part = prompt_part(L, true); part == LayerPart::all) block_post(L, nullptr, n[i]);
      else block_post_part(L, n[i], part);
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
    // greedy with the split head: each die finds its rows' greatest, the host the greatest of those. Else the
    // logits on the home die (a sampler reads them on the host) and the argmax there, M ids back (README step 88:
    // the host's copy of all the logits and its scan took ~0.5-1 ms per step); the first maximum, as std::max_element
    const bool by_die = split_head && !keep_verify_logits;
    if (by_die) {
      split_head->greedy(x, M, partial);
    } else {
      head_logits(x, M, logits_d);
      k_pick_rows(logits_d, (int)V, M, 0, next_d, s);
    }
    mark("end");
    const auto t_h0 = Clock::now();  // README step 87: the verify step's tail on the steps track
    next.resize(M);
    verify_picks_.resize(M);
    if (by_die) verify_picks_ = split_head->greedy_picks(M);
    else CHECK(hipMemcpyAsync(verify_picks_.data(), next_d, (size_t)M * sizeof(RowPick), hipMemcpyDeviceToHost, s));
    if (keep_verify_logits) {
      verify_logits_.resize((size_t)M * V);
      CHECK(hipMemcpyAsync(verify_logits_.data(), logits_d, (size_t)M * V * 4, hipMemcpyDeviceToHost, s));
    }
    CHECK(hipStreamSynchronize(s));
    for (int t = 0; t < M; t++) next[t] = verify_picks_[t].id;
    trace_host("tail: the head's wait and the ids to host", t_h0, Clock::now(), 3);
  } else {
    mark("end");
    CHECK(hipStreamSynchronize(s));
  }
  if (route_log) write_route_records(toks.data(), M);
  const auto t_c0 = Clock::now();
  if (g_expert_log) g_expert_log->mark("forward", M, n_past_);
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

void Runtime::mark(int slot) { mark_state(/*restore=*/false, slot); }
void Runtime::rewind(int slot) {
  if (slot < 0 || slot >= kMarks || mark_past[slot] < 0) throw std::runtime_error("rewind without a mark");
  mark_state(/*restore=*/true, slot);
}

// What a request can need on the home die beyond the per-token buffers, allocated at startup:
// the copies of every mark, a verify step's backups, the layer path's stages. Before the expert
// pools are sized, so that the slots get what is left. Allocated on first use (until step 320)
// they came out of the memory kept free on the die, which the page tables of the pinned expert
// tensors mostly fill: the first long request through the server then died of "out of memory".
void Runtime::alloc_request_buffers() {
  const int HD = hp.head_dim;
  for (int L = 0; L < hp.n_layer; L++) {
    if (!S[L].win) continue;
    for (int slot = 0; slot < kMarks; slot++) {
      S[L].win_mark[slot] = dalloc<float>((size_t)ring_n * HD);
      if (S[L].cmp_kv) S[L].cmp_mark[slot] = dalloc<float>(2 * (size_t)m.layers[L].kind.ratio * HD);
    }
    if (!S[L].cmp_kv) continue;
    cmp_rows[L] = dalloc<float>((size_t)DSpark::kMaxChunk * 2 * HD);
    cmp_backup[L] = dalloc<float>((size_t)2 * m.layers[L].kind.ratio * HD);
  }
  if (dspark) dspark->alloc_marks();
  if (opt.prefill_load || opt.prefill_by_layer) carry_stages((chunk_tokens() + 1) / 2);  // a unit is half a chunk
}

void Runtime::mark_state(bool restore, int slot) {
  const int HD = hp.head_dim;
  if (slot < 0 || slot >= kMarks) throw std::runtime_error("mark: no such slot");
  auto copy = [&](float* live, float* saved, size_t n) {
    CHECK(hipMemcpyAsync(restore ? live : saved, restore ? saved : live, n * 4, hipMemcpyDeviceToDevice, s));
  };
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
      const float* kv = last >= 0 ? rows + (size_t)last * HD : cmp_backup[L] + (size_t)slot * HD;
      const float* sc = last >= 0 ? rows + (size_t)(DSpark::kMaxChunk + last) * HD : cmp_backup[L] + (size_t)(r + slot) * HD;
      CHECK(hipMemcpyAsync(S[L].cmp_kv + (size_t)slot * HD, kv, HD * sizeof(float), hipMemcpyDeviceToDevice, s));
      CHECK(hipMemcpyAsync(S[L].cmp_score + (size_t)slot * HD, sc, HD * sizeof(float), hipMemcpyDeviceToDevice, s));
    }
  }
  n_past_ = verify_p0 + n_keep;
  tokens_.resize(n_past_);
  const auto t_c1 = Clock::now();
  if (dspark) {
    const size_t nh = dspark->target_layers.size() * hp.n_embd;
    dspark->seed_m(verify_p0, dspark->hid_chunk, n_keep);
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

// ------------------------------------------------------------------ pieces

// act_quant an activation into a code set (once per distinct input)
void Runtime::quant(const float* xin, int n, Codes c, int M, hipStream_t st) { fp8_quant_act(xin, c.q, c.s, M, n, st ? st : s); }

// the exact fp8 GEMV on a quantized input (rows_per_group: block-diagonal, attn_output_a)
void Runtime::gemv8(const Fp8W& w, Codes c, float* yout, int rows_per_group, int M, hipStream_t st) {
  if (!st) st = s;
  // at most 8 inputs per call; every row's result is the same at any M (fp8_gemv.h)
  const int rpg = rows_per_group ? rows_per_group : w.N, Kt = w.K * (w.N / rpg);
  if (M > 8) {  // prompt chunks: the many-input kernel (the same bits as one input at a time)
    fp8_gemm(w.q, w.s, w.N, w.K, rpg, Fp8Act{c.q, c.s}, M, yout, st, w.stride);
    return;
  }
  for (int m0 = 0; m0 < M; m0 += 8)
    fp8_gemv(w.q, w.s, w.N, w.K, rpg, Fp8Act{c.q + (size_t)m0 * Kt, c.s + (size_t)m0 * Kt / 32}, std::min(8, M - m0),
             yout + (size_t)m0 * w.N, st, w.stride);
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
  EngramReader table(m);
  std::vector<int32_t> hs = tokens_;  // the history up to and including each chunk token
  for (size_t t = 0; t < chunk.size(); t++) {
    hs.push_back(chunk[t]);
    for (int e = 0; e < n_slots; e++) table.token(hs, e, p0 + (int)t, h_erows + ((size_t)e * kChunk + t) * n);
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
  const int part = engram_part >= 0 ? engram_part : m.layers[L].kind.engram;
  quant(erows + (size_t)part * kChunk * n, n, B, M);
  gemv8(W[L].engram_kv, B, ekv, 0, M);
  if (engram_one)  // (DS_ENGRAM_ONE: a launch per token, as before step 349)
    for (int t = 0; t < M; t++)
      k_engram(h + (size_t)t * E * HC, ekv + (size_t)t * E * (HC + 1), W[L].engram_gate, HC, E, hp.rms_eps, s, 1);
  else  // step 349: the gate of every token of the chunk in one launch
    k_engram(h, ekv, W[L].engram_gate, HC, E, hp.rms_eps, s, M);
}

void Runtime::block(int L, Taps* taps, int M) {
  block_pre(L, taps, M);
  block_post(L, taps, M);
}

// up to the routed experts started (GPU work only: the host does not wait)
void Runtime::block_pre(int L, Taps* taps, int M, LayerPart part) {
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
  if (part == LayerPart::window) {
    k_hc_pre_norm(h, pre, w.attn_norm, E, eps, x, s, M);
    window_only(L, x, M);
    return;
  }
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
  moe_launch(L, M, part == LayerPart::router);
}

// Step 393: after block_pre of a part. There is no output: the stream is left as it was after the attention
void Runtime::block_post_part(int L, int M, LayerPart part) {
  if (part != LayerPart::router) return;
  cur_layer = L;
  cur_part = 1;
  moe_staged();
  if (cache) cache->observe(L, h_moe.lists, M, (int)dies.size());
  moe_lists_back();
  std::swap(h, h2);  // (two swaps per layer: set_half)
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
  // pre <- f_pre, the next layer's attention mix: the two buffers change places. Not in a prompt
  // chunk's halves: they address the same buffers at different tokens (set_half), so a copy there
  if (cur_half < 0) std::swap(pre, f_pre);
  else CHECK(hipMemcpyAsync(pre, f_pre, (size_t)M * HC * 4, hipMemcpyDeviceToDevice, s));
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
  if (g_expert_log) g_expert_log->mark("forward", 1, n_past_);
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
  head_logits(x, 1, logits_d);
  std::vector<float> logits(hp.n_vocab);
  mark("end");
  CHECK(hipMemcpyAsync(logits.data(), logits_d, logits.size() * 4, hipMemcpyDeviceToHost, s));
  end_step();
  step_stats();
  last.total_ms = ms_since(t0);
  trace_host(in_prefill ? "decode (the prompt's last token)" : "decode", t0, Clock::now(), 3);
  return logits;
}

