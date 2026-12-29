// A layer's attention (README steps 6, 21, 66-68, 221-222): attention() runs a chunk's tokens
// through the projections, the window ring, the compressor and the indexer (attn_prep,
// compress_token; in a prompt a unit at a time: compress_unit) and the attention kernel, in
// position order, so each token sees the state it would alone. Called from the layer's block
// (rt.cpp); the kernels are in kernels.hip.
#include "rt.h"

#include "kernels.h"

#include <algorithm>
#include <cmath>

#include "rt_internal.h"

// Attention for the chunk's M tokens at positions pos ..: the projections batched (one weight
// read), then per token in position order the window K/V, the compressor, the indexer and the
// attention itself (each token sees exactly the state it would alone), then the output
// projections batched.
void Runtime::attention(int L, const float* xin, float* out, int M) {
  const LayerW& w = W[L];
  const int HD = hp.head_dim, NH = hp.n_head, E = hp.n_embd;
  const float eps = hp.rms_eps;
  const int p0 = pos;

  mark("attn.q");
  quant(xin, E, A, M);  // x feeds q_a and kv
  gemv8(w.q_a, A, t1, 0, M);
  k_rms_norm(t1, w.q_a_norm, qr, hp.q_lora, M, eps, s);
  quant(qr, hp.q_lora, B, M);  // qr feeds q_b and the indexer's q_b
  gemv8(w.q_b, B, q, 0, M);
  mark("attn.kv");
  gemv8(w.kv, A, kvv, 0, M);
  // README step 67: in phases. (A) every token's rope of q and its window KV into the ring (the
  // ring holds window + a chunk: no token's write touches a position another still needs);
  // (B) token by token, the compressor and the indexer (a group completed mid-chunk makes a
  // compressed position for the later tokens only: each token's count and top-k are its own);
  // (C) each token's attention; (D) the inverse rope of every output.
  const LayerKind& kind = m.layers[L].kind;
  const int RD = hp.rope_dim, WIN = hp.window;
  k_rope_m(q, M, NH, HD, RD, w.freqs, p0, Rope::Apply, s);
  k_kv_finish_m(kvv, M, w.kv_norm, HD, RD, w.freqs, p0, eps, S[L].win, ring_n, s);
  att_K.assign(M, 0);
  att_topk.assign(M, nullptr);
  const float* comp = kind.ratio ? S[kind.kv_from].comp : nullptr;
  if (kind.ratio && kind.kv_source) {
    compress_project(L, xin, M);
    if (verifying && kind.ratio > 1) {  // every chunk position's two rows, for commit (chunk index = position - verify_p0)
      float* rows = cmp_rows.at(L);
      CHECK(hipMemcpyAsync(rows, cmp_kvn, (size_t)M * HD * 4, hipMemcpyDeviceToDevice, s));
      CHECK(hipMemcpyAsync(rows + (size_t)DSpark::kMaxChunk * HD, cmp_sc, (size_t)M * HD * 4, hipMemcpyDeviceToDevice, s));
    }
  }
  idx_defer = -1;
  idx_cand_from = -1;
  idx_unit = M > 1;
  // README step 222: a kv source's compressor for the unit's tokens from the first group that
  // starts in it (cmp_head; the tokens before it complete a group begun earlier, one by one).
  // Not when a token's own indexer reads the keys inside the loop below (candidate
  // blocks with DS_IDX_CANDS_ONE). A verify step too: its rows for commit are the projections, copied above
  cmp_unit = false;
  if (kind.ratio && kind.kv_source && idx_unit) {
    const int n_last = (p0 + M) / kind.ratio;
    cmp_head = (kind.ratio - p0 % kind.ratio) % kind.ratio;
    // (step 348: with the candidate queries in the unit's indexer too, nothing reads the keys inside the loop)
    cmp_unit = cmp_head < M && (idx_cands_unit || (n_last + hp.cand_block - 1) / hp.cand_block <= hp.cand_topk_blocks);
  }
  for (int t = 0; t < M; t++) {
    pos = p0 + t;
    idx_t = t;
    attn_prep(L, tok_base + t, xin + (size_t)t * E, Codes{B.q + (size_t)t * hp.q_lora, B.s + (size_t)t * hp.q_lora / 32},
              att_K[t], att_topk[t], cmp_kvn + (size_t)t * HD, cmp_sc + (size_t)t * HD);
  }
  if (cmp_unit) {
    mark("attn.compressor");
    compress_unit(L, p0, cmp_head, M);
    if (cmp_check) compress_unit_check(L, p0, cmp_head, M);
  }
  // README step 221: the indexer of the unit's tokens from idx_defer on (attn_prep left them: they
  // select among more keys than top-k and have no candidate blocks), a slice per launch. The keys
  // are complete by now (this unit's compressor ran above) and a query reads only its own count
  if (idx_defer >= 0) {
    mark("attn.indexer");
    const int r = kind.ratio, IH = hp.idx_heads, ID = hp.idx_dim;
    const float* keys = S[kind.kv_from].idx_k;
    const float wscale = 1.0f / sqrtf((float)ID) / sqrtf((float)IH);
    const size_t keep_row = cand_keep ? (size_t)opt.max_ctx / hp.cand_block + 1 : 0;
    for (int t0 = idx_defer; t0 < idx_defer_end;) {
      // step 348: the queries with candidate blocks are the run's tail; a slice is of one kind
      const bool cm = idx_cand_from >= 0 && t0 >= idx_cand_from;
      int n = std::min(kIdxSlice, (cm || idx_cand_from < 0 ? idx_defer_end : idx_cand_from) - t0);
      const bool inside = cm && !kind.cand_source;  // a later indexer: it selects among the source's blocks, and scores only those (step 389)
      while (!inside && n > 1 && (size_t)n * ((p0 + t0 + n) / r) > idx_m_floats) n--;
      const int stride = (p0 + t0 + n) / r;  // the slice's last query has the most keys
      gemv8(w.idx_q_b, Codes{B.q + (size_t)t0 * hp.q_lora, B.s + (size_t)t0 * hp.q_lora / 32}, iq_m, 0, n);
      k_rope_m(iq_m, n, IH, ID, RD, w.freqs, p0 + t0, Rope::Apply, s);
      k_fq4(iq_m, n * IH * ID, false, s);
      k_gemv_bf16_m(w.idx_proj, IH, E, xin + (size_t)t0 * E, n, iw_m, partial, s);
      uint8_t* keep = cm ? cand_keep + (size_t)(tok_base + t0) * keep_row : nullptr;  // the slice's rows, a token after a token
      int* sel = topk_buf.at(L) + (size_t)(tok_base + t0) * hp.idx_topk;
      if (inside) {
        k_index_topk_in_candidates_m(iq_m, IH, ID, keys, p0 + t0, r, n, iw_m, wscale, hp.cand_block, hp.cand_topk_blocks, keep, keep_row, hp.idx_topk, sel,
                                     cand_bidx_m, iscore_m, s);
      } else {
        k_index_scores_m(iq_m, IH, ID, keys, p0 + t0, r, n, iw_m, wscale, iscore_m, stride, s);
        if (cm)  // the source picks the blocks from its own scores, and selects among all of them
          k_candidate_blocks_m(iscore_m, stride, p0 + t0, r, n, hp.cand_block, hp.cand_topk_blocks, cand_bscore_m, cand_bidx_m, keep, keep_row, s);
        k_topk_m(iscore_m, stride, p0 + t0, r, hp.idx_topk, n, sel, itop_pos, itop_val, s);
      }
      if (idx_check) idx_unit_check(L, xin, p0, t0, n, cm);
      t0 += n;
    }
  }
  mark("attn.core");
  const float scale = 1.0f / sqrtf((float)HD);
  // README steps 68, 227: up to kAttnMaxTok tokens per launch
  for (int t0 = 0; t0 < M; t0 += kAttnMaxTok) {
    const int n = std::min(kAttnMaxTok, M - t0);
    k_attn_decode_m(q + (size_t)t0 * NH * HD, n, NH, HD, S[L].win, WIN, p0 + t0, comp, att_K.data() + t0,
                    att_topk.data() + t0, w.sinks, scale, o + (size_t)t0 * NH * HD, att_scratch, s, ring_n);
    if (attn_check) attn_core_check(L, p0, t0, n, comp, scale);
  }
  k_rope_m(o, M, NH, HD, RD, w.freqs, p0, Rope::Undo, s);  // take the queries' rotation back out
  pos = p0;
  mark("attn.out");
  quant(o, NH * HD, B, M);
  gemv8(w.out_a, B, oa, hp.o_lora, M);  // block-diagonal over the 8 groups
  quant(oa, hp.o_groups * hp.o_lora, B, M);
  gemv8(w.out_b, B, out, 0, M);
}

// the compressor's projections of a chunk's tokens, each weight read once (README step 97; every
// row the one-token kernel's, bit for bit)
void Runtime::compress_project(int L, const float* xin, int M) {
  const LayerW& w = W[L];
  const int HD = hp.head_dim, E = hp.n_embd;
  mark("attn.compressor");
  k_gemv_f32_m(w.cmp_kv, HD, E, xin, M, cmp_kvn, partial, s, f32_row_stride(E));
  if (m.layers[L].kind.ratio > 1) k_gemv_f32_m(w.cmp_gate, HD, E, xin, M, cmp_sc, partial, s, f32_row_stride(E));
}

// Step 393: of attention() only the tokens' window KV, the bits it leaves in the ring
void Runtime::window_only(int L, const float* xin, int M) {
  const LayerW& w = W[L];
  mark("attn.kv");
  quant(xin, hp.n_embd, A, M);
  gemv8(w.kv, A, kvv, 0, M);
  k_kv_finish_m(kvv, M, w.kv_norm, hp.head_dim, hp.rope_dim, w.freqs, pos, hp.rms_eps, S[L].win, ring_n, s);
}

// Step 362: of a kv source's attention only what later tokens read through the compressed KV: a
// unit's compressed rows, index keys and group state, the bits attention() leaves. No query runs
// and no window row is written.
void Runtime::compress_only(int L, const float* xin, int M) {
  const int HD = hp.head_dim, r = m.layers[L].kind.ratio, p0 = pos;
  const int head = std::min(M, (r - p0 % r) % r);  // these complete a group begun earlier, one by one
  compress_project(L, xin, M);
  for (int t = 0; t < head; t++) {
    pos = p0 + t;
    compress_token(L, cmp_kvn + (size_t)t * HD, cmp_sc + (size_t)t * HD);
  }
  pos = p0;
  if (head == M) return;
  compress_unit(L, p0, head, M);
  if (cmp_check) compress_unit_check(L, p0, head, M);
}

// DS_IDX_CHECK (README step 221): the n queries of a unit from token t0 again, each alone with
// the one-query kernels; the selections must be the slice's (topk_buf). Counts into
// idx_check_tokens and idx_check_bad, reported when the runtime ends.
void Runtime::idx_unit_check(int L, const float* xin, int p0, int t0, int n, bool cands) {
  const LayerW& w = W[L];
  const LayerKind& kind = m.layers[L].kind;
  const int E = hp.n_embd, RD = hp.rope_dim, r = kind.ratio, IH = hp.idx_heads, ID = hp.idx_dim, TK = hp.idx_topk;
  const float* keys = S[kind.kv_from].idx_k;
  const float wscale = 1.0f / sqrtf((float)ID) / sqrtf((float)IH);
  if (!idx_check_buf) idx_check_buf = dalloc<int>((size_t)kIdxSlice * TK);
  // step 348: with candidate blocks, the source's masks one by one too (whole rows, zeroed first as the unit's are)
  const size_t keep_row = cand_keep ? (size_t)opt.max_ctx / hp.cand_block + 1 : 0;
  const uint8_t* unit_keep = cands ? cand_keep + (size_t)(tok_base + t0) * keep_row : nullptr;
  const bool src = cands && kind.cand_source;
  if (src && !idx_check_keep) idx_check_keep = dalloc<uint8_t>((size_t)kIdxSlice * keep_row);
  if (src) CHECK(hipMemsetAsync(idx_check_keep, 0, (size_t)n * keep_row, s));
  for (int i = 0; i < n; i++) {
    const int t = t0 + i, n_comp = (p0 + t + 1) / r;
    gemv8(w.idx_q_b, Codes{B.q + (size_t)t * hp.q_lora, B.s + (size_t)t * hp.q_lora / 32}, iq);
    k_rope(iq, IH, ID, RD, w.freqs, p0 + t, Rope::Apply, s);
    k_fq4(iq, IH * ID, false, s);
    k_gemv_bf16(w.idx_proj, IH, E, xin + (size_t)t * E, iw, partial, s);
    k_index_scores(iq, IH, ID, keys, n_comp, iw, wscale, iscore, s);
    if (src) k_candidate_blocks(iscore, n_comp, hp.cand_block, hp.cand_topk_blocks, cand_bscore, cand_bidx, idx_check_keep + (size_t)i * keep_row, s);
    else if (cands) k_mask_candidates(iscore, n_comp, hp.cand_block, unit_keep + (size_t)i * keep_row, s);
    k_topk(iscore, n_comp, TK, idx_check_buf + (size_t)i * TK, s);
  }
  if (src) {
    std::vector<uint8_t> ka((size_t)n * keep_row), kb(ka.size());
    CHECK(hipMemcpyAsync(ka.data(), unit_keep, ka.size(), hipMemcpyDeviceToHost, s));
    CHECK(hipMemcpyAsync(kb.data(), idx_check_keep, kb.size(), hipMemcpyDeviceToHost, s));
    CHECK(hipStreamSynchronize(s));
    idx_check_masks += n;
    for (int i = 0; i < n; i++) idx_check_bad += memcmp(ka.data() + (size_t)i * keep_row, kb.data() + (size_t)i * keep_row, keep_row) != 0;
  }
  if (cands) idx_check_cands += n;
  std::vector<int> a((size_t)n * TK), b(a.size());
  CHECK(hipMemcpyAsync(a.data(), topk_buf.at(L) + (size_t)(tok_base + t0) * TK, a.size() * 4, hipMemcpyDeviceToHost, s));
  CHECK(hipMemcpyAsync(b.data(), idx_check_buf, b.size() * 4, hipMemcpyDeviceToHost, s));
  CHECK(hipStreamSynchronize(s));
  idx_check_tokens += n;
  for (int i = 0; i < n; i++) idx_check_bad += memcmp(a.data() + (size_t)i * TK, b.data() + (size_t)i * TK, (size_t)TK * 4) != 0;
}

// DS_ATTN_CHECK (README step 68): the n tokens of an attention launch from token t0 again, each
// alone with the one-token kernel; the outputs (o) must be the launch's, bit for bit. Counts into
// attn_check_calls, attn_check_tokens and attn_check_bad, reported when the runtime ends.
void Runtime::attn_core_check(int L, int p0, int t0, int n, const float* comp, float scale) {
  const LayerW& w = W[L];
  const int HD = hp.head_dim, NH = hp.n_head, WIN = hp.window;
  if (!attn_check_buf) attn_check_buf = dalloc<float>((size_t)kAttnMaxTok * NH * HD);
  for (int i = 0; i < n; i++)
    k_attn_decode(q + (size_t)(t0 + i) * NH * HD, NH, HD, S[L].win, WIN, p0 + t0 + i, comp, att_topk[t0 + i],
                  att_K[t0 + i], w.sinks, scale, attn_check_buf + (size_t)i * NH * HD, att_scratch, s, ring_n);
  std::vector<float> a((size_t)n * NH * HD), b(a.size());
  CHECK(hipMemcpyAsync(a.data(), o + (size_t)t0 * NH * HD, a.size() * 4, hipMemcpyDeviceToHost, s));
  CHECK(hipMemcpyAsync(b.data(), attn_check_buf, b.size() * 4, hipMemcpyDeviceToHost, s));
  CHECK(hipStreamSynchronize(s));
  attn_check_calls++;
  attn_check_tokens += n;
  for (int i = 0; i < n; i++) attn_check_bad += memcmp(a.data() + (size_t)i * NH * HD, b.data() + (size_t)i * NH * HD, (size_t)NH * HD * 4) != 0;
}

// Compressor.forward at decode, a kv source: the token at `pos` into its group; pool when complete
// (its projections of xin: cmp_kvn, cmp_sc, computed for the chunk in attention())
void Runtime::compress_token(int L, const float* cmp_kvn, const float* cmp_sc) {
  const LayerW& w = W[L];
  const int HD = hp.head_dim, RD = hp.rope_dim, r = m.layers[L].kind.ratio;
  const float eps = hp.rms_eps;
  const float* latent = nullptr;
  if (r > 1) {
    float* kv_state = S[L].cmp_kv;
    float* sc_state = S[L].cmp_score;
    CHECK(hipMemcpyAsync(kv_state + (size_t)(pos % r) * HD, cmp_kvn, HD * sizeof(float), hipMemcpyDeviceToDevice, s));
    CHECK(hipMemcpyAsync(sc_state + (size_t)(pos % r) * HD, cmp_sc, HD * sizeof(float), hipMemcpyDeviceToDevice, s));
    if ((pos + 1) % r == 0) {
      k_compress_pool(kv_state, sc_state, r, HD, lat, s);
      latent = lat;
    }
  } else {
    CHECK(hipMemcpyAsync(lat, cmp_kvn, HD * sizeof(float), hipMemcpyDeviceToDevice, s));
    latent = lat;
  }
  if (latent) {
    const int gi = pos / r, lpos = gi * r;  // a latent stands for its group's first token
    k_rms_norm(lat, w.cmp_norm, lat, HD, 1, eps, s);
    // index keys from the RoPE-free latent first
    k_gemv_f32(w.idx_k, hp.idx_dim, HD, lat, ik, partial, s);
    k_rms_norm(ik, w.idx_k_norm, ik, hp.idx_dim, 1, eps, s);
    k_rope(ik, 1, hp.idx_dim, RD, w.freqs, lpos, Rope::Apply, s);
    k_fq4(ik, hp.idx_dim, false, s);
    float* idx_cache = S[L].idx_k;
    CHECK(hipMemcpyAsync(idx_cache + (size_t)gi * hp.idx_dim, ik, hp.idx_dim * sizeof(float), hipMemcpyDeviceToDevice, s));
    k_rope(lat, 1, HD, RD, w.freqs, lpos, Rope::Apply, s);
    k_fq4(lat, HD, true, s);
    float* comp_cache = S[L].comp;
    CHECK(hipMemcpyAsync(comp_cache + (size_t)gi * HD, lat, HD * sizeof(float), hipMemcpyDeviceToDevice, s));
  }
}

// README step 222: compress_token for the unit's tokens t0 .. M - 1 (position p0 + t0 starts a
// group): every complete group's latent, index key and cache rows in one launch per kernel, each
// the one-token kernels' bits; the state rows as the tokens one by one would leave them
void Runtime::compress_unit(int L, int p0, int t0, int M) {
  const LayerW& w = W[L];
  const int HD = hp.head_dim, RD = hp.rope_dim, ID = hp.idx_dim, r = m.layers[L].kind.ratio;
  const float eps = hp.rms_eps;
  const float* kvn = cmp_kvn + (size_t)t0 * HD;
  const float* sc = cmp_sc + (size_t)t0 * HD;
  const int G = (M - t0) / r, gi0 = (p0 + t0) / r;
  if (G > 0) {
    if (r > 1) k_compress_pool_m(kvn, sc, r, HD, G, lat_m, s);
    else CHECK(hipMemcpyAsync(lat_m, kvn, (size_t)G * HD * 4, hipMemcpyDeviceToDevice, s));
    k_rms_norm(lat_m, w.cmp_norm, lat_m, HD, G, eps, s);
    k_gemv_f32_m(w.idx_k, ID, HD, lat_m, G, ik_m, partial, s);
    k_rms_norm(ik_m, w.idx_k_norm, ik_m, ID, G, eps, s);
    k_rope_step(ik_m, G, 1, ID, RD, w.freqs, gi0 * r, r, s);
    k_fq4(ik_m, G * ID, false, s);
    CHECK(hipMemcpyAsync(S[L].idx_k + (size_t)gi0 * ID, ik_m, (size_t)G * ID * 4, hipMemcpyDeviceToDevice, s));
    k_rope_step(lat_m, G, 1, HD, RD, w.freqs, gi0 * r, r, s);
    k_fq4(lat_m, G * HD, true, s);
    CHECK(hipMemcpyAsync(S[L].comp + (size_t)gi0 * HD, lat_m, (size_t)G * HD * 4, hipMemcpyDeviceToDevice, s));
  }
  if (r > 1)  // the group state: row (position % r) holds the last token that wrote it
    for (int t = std::max(t0, M - r); t < M; t++) {
      CHECK(hipMemcpyAsync(S[L].cmp_kv + (size_t)((p0 + t) % r) * HD, cmp_kvn + (size_t)t * HD, HD * sizeof(float), hipMemcpyDeviceToDevice, s));
      CHECK(hipMemcpyAsync(S[L].cmp_score + (size_t)((p0 + t) % r) * HD, cmp_sc + (size_t)t * HD, HD * sizeof(float), hipMemcpyDeviceToDevice, s));
    }
}

// DS_CMP_CHECK: the same tokens one by one over the unit's result; the cache rows, the index keys
// and the group state must not change
void Runtime::compress_unit_check(int L, int p0, int t0, int M) {
  const int HD = hp.head_dim, ID = hp.idx_dim, r = m.layers[L].kind.ratio;
  const int G = (M - t0) / r, gi0 = (p0 + t0) / r;
  const size_t n_st = r > 1 ? (size_t)r * HD : 0;
  std::vector<float> a[2], b[2], c[2], d[2];
  auto read = [&](int i) {
    a[i].resize((size_t)G * HD), b[i].resize((size_t)G * ID), c[i].resize(n_st), d[i].resize(n_st);
    if (G) CHECK(hipMemcpyAsync(a[i].data(), S[L].comp + (size_t)gi0 * HD, a[i].size() * 4, hipMemcpyDeviceToHost, s));
    if (G) CHECK(hipMemcpyAsync(b[i].data(), S[L].idx_k + (size_t)gi0 * ID, b[i].size() * 4, hipMemcpyDeviceToHost, s));
    if (n_st) CHECK(hipMemcpyAsync(c[i].data(), S[L].cmp_kv, n_st * 4, hipMemcpyDeviceToHost, s));
    if (n_st) CHECK(hipMemcpyAsync(d[i].data(), S[L].cmp_score, n_st * 4, hipMemcpyDeviceToHost, s));
    CHECK(hipStreamSynchronize(s));
  };
  read(0);
  const int pos_was = pos;
  for (int t = t0; t < M; t++) {
    pos = p0 + t;
    compress_token(L, cmp_kvn + (size_t)t * HD, cmp_sc + (size_t)t * HD);
  }
  pos = pos_was;
  read(1);
  auto differ = [](const std::vector<float>& x, const std::vector<float>& y) { return !x.empty() && memcmp(x.data(), y.data(), x.size() * 4) != 0; };
  cmp_check_units++;
  cmp_check_groups += G;
  cmp_check_bad += differ(a[0], a[1]) || differ(b[0], b[1]) || differ(c[0], c[1]) || differ(d[0], d[1]);
}

// one token (chunk index t, at position pos): the compressor and the indexer; K and topk: the
// compressed keys its attention takes (README step 67: the rope, the ring and the attention run
// for the whole chunk in attention())
void Runtime::attn_prep(int L, int t, const float* xin, Codes qr_t, int& K, const int*& topk, const float* cmp_kvn,
                        const float* cmp_sc) {
  const LayerW& w = W[L];
  const LayerKind& k = m.layers[L].kind;
  const int RD = hp.rope_dim, E = hp.n_embd;
  std::map<int, const int*>& tcur = topk_cur[t];
  topk = nullptr;
  K = 0;
  // By the layer's kind (model.h, LayerKind; the loader admits no other): a window layer does
  // nothing here; a source compresses the token and runs its indexer; an indexer runs its indexer
  // on kv_from's keys; a reader only takes idx_from's selection (the last line).
  if (k.ratio) {
    const int r = k.ratio;
    // (a mark only before work: a unit's tokens pass here 256 times a layer, and an event each
    // cost a traced 30,504-token prompt 6 s, counted as these two groups; step 356)
    if (k.kv_source && !(cmp_unit && idx_t >= cmp_head)) {  // (else: with the unit, in attention())
      mark("attn.compressor");
      compress_token(L, cmp_kvn, cmp_sc);
    }
    const int n_comp = (pos + 1) / r;
    K = std::min(hp.idx_topk, n_comp);
    // README step 74: with every compressed position picked (K == n_comp) and no candidate blocks,
    // the scores are not needed: the picks are 0 .. n_comp-1 whatever they are
    const bool cands = (n_comp + hp.cand_block - 1) / hp.cand_block > hp.cand_topk_blocks;
    if (k.index_source && K > 0 && K == n_comp && !cands) {
      if (k.cand_source) cand_cur[t] = nullptr;
      tcur[L] = iota;
    } else if (k.index_source && K > 0 && idx_unit && K < n_comp && (idx_cands_unit || !cands)) {
      // with the unit's other queries, in attention() (README step 221); the selection's place is known now
      if (idx_defer < 0) idx_defer = idx_t;
      idx_defer_end = idx_t + 1;  // (a run of tokens: the key count and the candidate rule only grow)
      // step 348: the candidate blocks too. The source's mask goes to this token's row; a later
      // indexer has the row the source (or the carry) left, or none
      if (k.cand_source) cand_cur[t] = cands ? cand_keep + (size_t)t * (opt.max_ctx / hp.cand_block + 1) : nullptr;
      const bool with_cands = (k.cand_source && cands) || (k.uses_cands && cand_cur[t]);
      if (with_cands && idx_cand_from < 0) idx_cand_from = idx_t;
      if (!with_cands && idx_cand_from >= 0) throw std::runtime_error("runtime: a query without candidate blocks after one with them");
      tcur[L] = topk_buf.at(L) + (size_t)t * hp.idx_topk;
    } else if (k.index_source && K > 0) {  // Indexer.forward, one query
      mark("attn.indexer");
      gemv8(w.idx_q_b, qr_t, iq);
      k_rope(iq, hp.idx_heads, hp.idx_dim, RD, w.freqs, pos, Rope::Apply, s);
      k_fq4(iq, hp.idx_heads * hp.idx_dim, false, s);
      k_gemv_bf16(w.idx_proj, hp.idx_heads, E, xin, iw, partial, s);
      const float* keys = S[k.kv_from].idx_k;
      const float wscale = 1.0f / sqrtf((float)hp.idx_dim) / sqrtf((float)hp.idx_heads);
      if (idx_cands_unit && k.uses_cands && cand_cur[t]) {  // inside the source's blocks: only their keys (step 389)
        int* buf = topk_buf.at(L) + (size_t)t * hp.idx_topk;
        k_index_topk_in_candidates_m(iq, hp.idx_heads, hp.idx_dim, keys, pos, r, 1, iw, wscale, hp.cand_block, hp.cand_topk_blocks, cand_cur[t], 0, K, buf,
                                     cand_bidx, iscore, s);
        tcur[L] = buf;
        topk = tcur.at(k.idx_from);
        return;
      }
      k_index_scores(iq, hp.idx_heads, hp.idx_dim, keys, n_comp, iw, wscale, iscore, s);
      // two-level top-k beyond cand_topk_blocks blocks: the source picks candidate blocks from its
      // own scores, later indexers score only inside them (a no-op below 16,384 positions)
      if (k.cand_source) {
        cand_cur[t] = nullptr;
        if (cands) {
          uint8_t* keep = cand_keep + (size_t)t * (opt.max_ctx / hp.cand_block + 1);
          k_candidate_blocks(iscore, n_comp, hp.cand_block, hp.cand_topk_blocks, cand_bscore, cand_bidx, keep, s);
          cand_cur[t] = keep;
        }
      } else if (k.uses_cands && cand_cur[t]) {
        k_mask_candidates(iscore, n_comp, hp.cand_block, cand_cur[t], s);
      }
      if (K == n_comp) {
        tcur[L] = iota;  // every compressed position is picked
      } else {
        int* buf = topk_buf.at(L) + (size_t)t * hp.idx_topk;
        k_topk_m(iscore, n_comp, pos, r, K, 1, buf, itop_pos, itop_val, s);
        tcur[L] = buf;
      }
    }
    if (K > 0) topk = tcur.at(k.idx_from);
  }
}
