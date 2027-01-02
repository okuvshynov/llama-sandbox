// The prompt (docs/prefill.md). prefill() chooses the path: chunk by chunk (prefill_chunk: each
// chunk through every layer, README steps 37-38) or layer by layer (prefill_layers: every token
// through a layer before the next, steps 215-233), where what a token carries from layer to
// layer waits in host memory (LayerCarry: carry_reserve, carry_stages) and a layer's experts
// can be loaded first (rt_prefill_load.cpp). The forward itself is in rt.cpp.
#include "rt.h"

#include "mxfp4.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>

#include "env.h"
#include "rt_internal.h"

std::vector<float> Runtime::prefill(const std::vector<int32_t>& tokens) {
  if (tokens.empty()) return {};
  in_prefill = true;
  if (cache) cache->keep_replies(n_past_);
  // chunks through forward_chunk: the dense projections are bit-identical per token at any M
  // (README step 20), the attention part runs token by token, so the window ring and the
  // compressor state end up exactly as after decode() per token
  Times sum;
  std::map<std::string, double> groups;
  int chunks = 0;
  // Which path (docs/prefill.md). Layer by layer (README step 215) when it is asked for, unless:
  // - something needs a chunk's layers together: the routing log's records, or a draft whose
  //   window is longer than a chunk (its rings are seeded from the last chunk's hiddens);
  // - the prompt is too short for its loads to pay (step 232).
  const int n_before_last = (int)tokens.size() - 1;  // the tokens of this part; the last one is decode()'s
  const bool needs_chunks = route_log || (dspark && chunk_tokens() < hp.window);
  const bool too_short_to_load = opt.prefill_load && n_before_last < opt.prefill_load_min;
  const bool by_layer = opt.prefill_by_layer && n_before_last > 0 && !needs_chunks && !too_short_to_load;
  if (by_layer && !prefill_layers(std::vector<int32_t>(tokens.begin(), tokens.end() - 1))) {
    in_prefill = false;
    return {};
  }
  for (size_t i = by_layer ? tokens.size() : 0; i + 1 < tokens.size();) {
    if (prefill_stop && prefill_stop()) {  // (README step 154) the chunks that ran stay in the sequence
      in_prefill = false;
      return {};
    }
    const size_t n = std::min<size_t>(chunk_tokens(), tokens.size() - 1 - i);
    prefill_chunk(std::vector<int32_t>(tokens.begin() + i, tokens.begin() + i + n));
    i += n;
    if (profile) {  // the prompt's chunks summed: where prompt processing goes
      sum.total_ms += last.total_ms, sum.cpu_moe_ms += last.cpu_moe_ms, sum.wait_ms += last.wait_ms;
      sum.gpu_experts += last.gpu_experts, sum.cpu_experts += last.cpu_experts;
      for (auto& [g, ms] : last_groups) groups[g] += ms;
      chunks++;
    }
  }
  if (profile && chunks) {
    fprintf(stderr, "# prompt profile: %d chunks of up to %d, %.0f ms (cpu experts %.0f, waiting for the GPU %.0f; expert-tokens gpu %d cpu %d); GPU timeline:",
            chunks, chunk_tokens(), sum.total_ms, sum.cpu_moe_ms, sum.wait_ms, sum.gpu_experts, sum.cpu_experts);
    for (auto& [g, ms] : groups) fprintf(stderr, " %s %.0f", g.c_str(), ms);
    fprintf(stderr, "\n");
  }
  std::vector<float> logits = decode(tokens.back(), true);
  in_prefill = false;
  return logits;
}

void Runtime::prefill_chunk(const std::vector<int32_t>& chunk) {
  const int p0 = n_past_;
  const size_t n = chunk.size();
  const auto t_c0 = Clock::now();
  forward_chunk(chunk, false);
  if (!trace_path.empty())  // (step 212) the chunk on the host's row; its halves' calls nest in it
    trace_host(("prompt chunk: " + std::to_string(n) + " tokens at " + std::to_string(p0)).c_str(), t_c0, Clock::now(), 3);
  if (dspark) {  // every position of the chunk into the draft's rings, as decode() does per token
    const size_t nh = dspark->target_layers.size() * hp.n_embd;
    trace_home("draft seed");
    for (size_t j = 0; j < n; j++) dspark->seed(p0 + (int)j, dspark->hid_chunk + j * nh);
    CHECK(hipMemcpyAsync(dspark->main_hidden, dspark->hid_chunk + (n - 1) * nh, nh * 4, hipMemcpyDeviceToDevice, s));
    if (!trace_path.empty()) {  // (the next step's start waits for the stream then too)
      trace_home("");
      CHECK(hipStreamSynchronize(s));
      trace_home_done();
    }
  }
}

void Runtime::carry_reserve(int T) {
  if (T <= carry.cap) return;
  const size_t n = ((size_t)T + 4095) / 4096 * 4096, hb = (size_t)hp.n_embd * hp.hc_mult;
  for (void* p : {(void*)carry.h, (void*)carry.pre, (void*)carry.cand})
    if (p) CHECK(hipHostFree(p));
  for (auto& [L, p] : carry.topk) CHECK(hipHostFree(p));
  carry.topk.clear();
  CHECK(hipHostMalloc(&carry.h, n * hb * 4, 0));
  CHECK(hipHostMalloc(&carry.pre, n * hp.hc_mult * 4, 0));
  for (auto& [L, buf] : topk_buf) CHECK(hipHostMalloc(&carry.topk[L], n * hp.idx_topk * 4, 0));
  carry.cand = nullptr;
  if (cand_keep) CHECK(hipHostMalloc(&carry.cand, n * ((size_t)opt.max_ctx / hp.cand_block + 1), 0));
  carry.cap = (int)n;
}

// the device stages of the residual stream's copies (LayerCarry), for units of up to `n` tokens
void Runtime::carry_stages(int n) {
  if (!carry.st) {
    CHECK(hipStreamCreateWithFlags(&carry.st, hipStreamNonBlocking));
    for (hipEvent_t* evs : {carry.ev_in, carry.ev_taken, carry.ev_out, carry.ev_left})
      for (int i = 0; i < 2; i++) {
        CHECK(hipEventCreateWithFlags(&evs[i], hipEventDisableTiming));
        CHECK(hipEventRecord(evs[i], s));
      }
  }
  if (n <= carry.stage_cap) return;
  const size_t hb = (size_t)hp.n_embd * hp.hc_mult;
  for (float** b : {carry.in, carry.out, carry.pre_in, carry.pre_out})
    for (int i = 0; i < 2; i++) {
      if (b[i]) CHECK(hipFree(b[i]));
      b[i] = dalloc<float>((size_t)n * (b == carry.in || b == carry.out ? hb : (size_t)hp.hc_mult));
    }
  for (int i = 0; i < 2; i++) {
    if (carry.topk_in[i]) CHECK(hipFree(carry.topk_in[i]));
    carry.topk_in[i] = dalloc<int>((size_t)n * hp.idx_topk);
  }
  carry.stage_cap = n;
}

// a prompt of T tokens as the layer path's units: chunks of chunk_tokens(), a short one first (so
// the last chunk is whole: the draft's rings are seeded from it), each in two halves (a
// chunk of one token: one unit). last_chunk_unit: the first unit of the last chunk
std::vector<Runtime::PromptUnit> Runtime::prompt_units(int T, int* last_chunk_unit) const {
  const int C = chunk_tokens();
  std::vector<PromptUnit> units;
  for (int c0 = 0; c0 < T;) {
    const int M = c0 == 0 && T % C ? T % C : C, n0 = M >= 2 ? M / 2 : M;
    *last_chunk_unit = (int)units.size();
    units.push_back({c0, n0, (int)units.size() % 2});
    if (n0 < M) units.push_back({c0 + n0, M - n0, (int)units.size() % 2});
    c0 += M;
  }
  return units;
}

// the carry before layer 0 (after carry_reserve): each token's embedding in every copy of the
// stream, the first pre-mix copy 0; no selection and no candidate blocks yet
void Runtime::carry_begin(const std::vector<int32_t>& toks) {
  const int T = (int)toks.size(), E = hp.n_embd, HC = hp.hc_mult;
  const size_t hb = (size_t)E * HC;
  for (int t = 0; t < T; t++) {
    const ggml_bf16_t* row = (const ggml_bf16_t*)((const char*)m.tok_embd->data + (size_t)toks[t] * m.tok_embd->nb[1]);
    float* dst = carry.h + (size_t)t * hb;
    for (int i = 0; i < E; i++) dst[i] = ggml_bf16_to_fp32(row[i]);
    for (int c = 1; c < HC; c++) memcpy(dst + (size_t)c * E, dst, (size_t)E * 4);
    for (int c = 0; c < HC; c++) carry.pre[(size_t)t * HC + c] = c == 0 ? 1.0f : 0.0f;
  }
  for (auto& [L, k] : carry.topk_kind) k.assign(T, 0);
  for (auto& [L, p] : carry.topk) carry.topk_kind[L].assign(T, 0);
  carry.cand_on.assign(T, 0);
}

// ------------------------------------------------------------------ a unit of a prompt, in one layer
// The three functions prefill_layers calls for unit k of the prompt in layer p.L. What a token
// carries across layers (LayerCarry) is loaded before the unit's front and stored after its back.

// where unit u's rows are in the per-token buffers, and its first position
void Runtime::unit_at(const PromptUnit& u) {
  set_half(u.slot, u.base());
  pos = n_past_ + u.t0;
}

// unit k's stream from host memory into its slot's stage, once the unit before it there has taken
// its own (step 224; nothing past the last unit)
void Runtime::unit_fetch(const PromptPass& p, int k) {
  if (k >= (int)p.units.size()) return;
  const PromptUnit& u = p.units[k];
  const int HC = hp.hc_mult;
  const LayerKind& kind = m.layers[p.L].kind;
  const size_t hb = (size_t)hp.n_embd * HC;
  const int sl = u.slot;
  CHECK(hipStreamWaitEvent(carry.st, carry.ev_taken[sl], 0));
  CHECK(hipMemcpyAsync(carry.in[sl], carry.h + (size_t)u.t0 * hb, (size_t)u.n * hb * 4, hipMemcpyHostToDevice, carry.st));
  CHECK(hipMemcpyAsync(carry.pre_in[sl], carry.pre + (size_t)u.t0 * HC, (size_t)u.n * HC * 4, hipMemcpyHostToDevice, carry.st));
  if (kind.ratio && !kind.index_source)
    CHECK(hipMemcpyAsync(carry.topk_in[sl], carry.topk.at(kind.idx_from) + (size_t)u.t0 * hp.idx_topk, (size_t)u.n * hp.idx_topk * 4,
                         hipMemcpyHostToDevice, carry.st));
  CHECK(hipEventRecord(carry.ev_in[sl], carry.st));
}

// the unit's stream and pre-mix from its slot's stage into the per-token buffers
void Runtime::unit_take(const PromptUnit& u) {
  const int HC = hp.hc_mult, sl = u.slot;
  CHECK(hipStreamWaitEvent(s, carry.ev_in[sl], 0));
  CHECK(hipMemcpyAsync(h, carry.in[sl], (size_t)u.n * hp.n_embd * HC * 4, hipMemcpyDeviceToDevice, s));
  CHECK(hipMemcpyAsync(pre, carry.pre_in[sl], (size_t)u.n * HC * 4, hipMemcpyDeviceToDevice, s));
}

// Step 369: an engram layer's rows of the units up to unit k that are not read yet, on the
// engram stream: beside the compute, where a copy from host memory in the main stream held it
// about 3 ms a unit. erows has room for a chunk per engram layer and one such layer runs at a
// time, so four units have a place each (rows_part, and the unit's own half of it). Unit k's
// place is free: its last user, unit k - 4, has had its back, and the host waited there for its front.
void Runtime::unit_rows(PromptPass& p, int k) {
  const int e = m.layers[p.L].kind.engram;
  const size_t n = (size_t)hp.engram_cols() * hp.engram_dim;  // one token's rows
  EngramReader table(m);
  for (; p.rows_next <= k && p.rows_next < (int)p.units.size(); p.rows_next++) {
    const auto te = Clock::now();
    const PromptUnit& u = p.units[p.rows_next];
    const size_t at = (size_t)rows_part(p.rows_next) * kChunk + u.base();  // its first token's place
    float* hrows = h_erows + at * n;
    for (int t = 0; t < u.n; t++) {
      p.hs.push_back(p.toks[u.t0 + t]);
      table.token(p.hs, e, n_past_ + u.t0 + t, hrows + (size_t)t * n);
    }
    // (erows is shifted to the current unit's half: set_half)
    CHECK(hipMemcpyAsync(erows + ((ptrdiff_t)at - tok_base) * (ptrdiff_t)n, hrows, (size_t)u.n * n * 4, hipMemcpyHostToDevice, s_engram));
    CHECK(hipEventRecord(ev_rows[u.slot], s_engram));
    trace_host("engram fetch", te, Clock::now(), 1);
  }
}

// step 362: a unit whose results in the last kv source no layer reads (prompt_first_token): its
// input, the attention's norm and the compressor. It has no back: the carry keeps the layer's input
void Runtime::unit_compress(const PromptPass& p, int k) {
  const PromptUnit& u = p.units[k];
  unit_at(u);
  unit_take(u);
  CHECK(hipEventRecord(carry.ev_taken[u.slot], s));
  unit_fetch(p, k + 2);
  cur_layer = p.L;
  cur_part = 0;
  mark("hc");
  k_hc_pre_norm(h, pre, W[p.L].attn_norm, hp.n_embd, hp.rms_eps, x, s, u.n);
  compress_only(p.L, x, u.n);
}

// the front: the unit's input from the carry (the stream, the pre-mix, the selection and the
// candidate blocks of the layers before), an engram layer's rows (unit_rows), block_pre; then what this
// layer gives the layers after it (its selection, its candidate blocks) into the carry
void Runtime::unit_front(PromptPass& p, int k) {
  const PromptUnit& u = p.units[k];
  const int L = p.L;
  const LayerKind& kind = m.layers[L].kind;
  const size_t cand_nb = cand_keep ? (size_t)opt.max_ctx / hp.cand_block + 1 : 0;
  unit_at(u);
  const int tb = u.base();
  const int sl = u.slot;  // the unit's rows are in its slot's stage (unit_fetch)
  unit_take(u);
  if (kind.ratio && !kind.index_source) {  // the selection of the index source it uses
    const int src = kind.idx_from;
    int* rows = topk_buf.at(src) + (size_t)tb * hp.idx_topk;
    CHECK(hipMemcpyAsync(rows, carry.topk_in[sl], (size_t)u.n * hp.idx_topk * 4, hipMemcpyDeviceToDevice, s));
    for (int t = 0; t < u.n; t++) {
      const uint8_t sel = carry.topk_kind.at(src)[u.t0 + t];  // 0 none, 1 every compressed position, 2 the rows
      if (sel) topk_cur[tb + t][src] = sel == 1 ? iota : rows + (size_t)t * hp.idx_topk;
      else topk_cur[tb + t].erase(src);
    }
  }
  if (kind.uses_cands) {  // the candidate blocks the source picked for each token
    uint8_t* rows = cand_keep + (size_t)tb * cand_nb;
    CHECK(hipMemcpyAsync(rows, carry.cand + (size_t)u.t0 * cand_nb, (size_t)u.n * cand_nb, hipMemcpyHostToDevice, s));
    for (int t = 0; t < u.n; t++) cand_cur[tb + t] = carry.cand_on[u.t0 + t] ? rows + (size_t)t * cand_nb : nullptr;
  }
  CHECK(hipEventRecord(carry.ev_taken[sl], s));
  unit_fetch(p, k + 2);  // the slot's next unit (the slots alternate) lands while this one computes
  if (kind.engram >= 0) {
    unit_rows(p, k);  // read already, but for the layer's first unit
    CHECK(hipStreamWaitEvent(s, ev_rows[sl], 0));
    engram_part = rows_part(k);
  }
  block_pre(L, nullptr, u.n, prompt_part(L, unit_counted(p, u)));
  engram_part = -1;
  if (kind.engram >= 0) unit_rows(p, k + 2);  // the next units' rows, while the GPU runs this front
  if (kind.index_source) {  // its selection, for the layers that use it
    for (int t = 0; t < u.n; t++) {
      auto it = topk_cur[tb + t].find(L);
      carry.topk_kind.at(L)[u.t0 + t] = it == topk_cur[tb + t].end() ? 0 : it->second == iota ? 1 : 2;
    }
    CHECK(hipMemcpyAsync(carry.topk.at(L) + (size_t)u.t0 * hp.idx_topk, topk_buf.at(L) + (size_t)tb * hp.idx_topk,
                         (size_t)u.n * hp.idx_topk * 4, hipMemcpyDeviceToHost, s));
  }
  if (kind.cand_source) {
    for (int t = 0; t < u.n; t++) carry.cand_on[u.t0 + t] = cand_cur[tb + t] != nullptr;
    CHECK(hipMemcpyAsync(carry.cand + (size_t)u.t0 * cand_nb, cand_keep + (size_t)tb * cand_nb, (size_t)u.n * cand_nb, hipMemcpyDeviceToHost, s));
  }
}

// step 230: with loads the cache counts the prompt's last tokens only (its window), as it
// would have at the end of a prompt it followed chunk by chunk; none when it goes by the replies before (step 420)
bool Runtime::unit_counted(const PromptPass& p, const PromptUnit& u) const {
  return !p.load || (!p.replies && u.t0 + u.n > (int)p.toks.size() - opt.cache_window);
}

// step 393 (LayerPart, rt.h). The routing log wants every layer's experts, so with it the layer runs whole
Runtime::LayerPart Runtime::prompt_part(int L, bool counted) const {
  if (L != hp.n_layer - 1 || !opt.prefill_skip_upper || route_log) return LayerPart::all;
  const LayerKind& kind = m.layers[L].kind;
  if (kind.kv_source || kind.index_source) return LayerPart::all;  // (not this model's: its attention would leave more than the window KV)
  return cache && counted ? LayerPart::router : LayerPart::window;
}

// the back: block_post, then the unit's stream and pre-mix into the carry
void Runtime::unit_back(const PromptPass& p, int k) {
  const PromptUnit& u = p.units[k];
  const int L = p.L, HC = hp.hc_mult;
  const size_t hb = (size_t)hp.n_embd * HC;
  unit_at(u);
  cache_observe = unit_counted(p, u);
  if (const LayerPart part = prompt_part(L, cache_observe); part != LayerPart::all) {  // the last layer: nothing for the carry
    block_post_part(L, u.n, part);
    cache_observe = true;
    return;
  }
  block_post(L, nullptr, u.n);
  cache_observe = true;
  const int sl = u.slot;
  CHECK(hipStreamWaitEvent(s, carry.ev_left[sl], 0));  // the slot's last result has left the stage
  CHECK(hipMemcpyAsync(carry.out[sl], h, (size_t)u.n * hb * 4, hipMemcpyDeviceToDevice, s));
  CHECK(hipMemcpyAsync(carry.pre_out[sl], pre, (size_t)u.n * HC * 4, hipMemcpyDeviceToDevice, s));
  CHECK(hipEventRecord(carry.ev_out[sl], s));
  CHECK(hipStreamWaitEvent(carry.st, carry.ev_out[sl], 0));
  CHECK(hipMemcpyAsync(carry.h + (size_t)u.t0 * hb, carry.out[sl], (size_t)u.n * hb * 4, hipMemcpyDeviceToHost, carry.st));
  CHECK(hipMemcpyAsync(carry.pre + (size_t)u.t0 * HC, carry.pre_out[sl], (size_t)u.n * HC * 4, hipMemcpyDeviceToHost, carry.st));
  CHECK(hipEventRecord(carry.ev_left[sl], carry.st));
}

// Step 347: which of a prompt's T tokens layer L must run. A token leaves two things for the
// tokens after it: the compressed KV and index keys, built by the kv sources only, and in every
// layer its window KV, read by the next window - 1 tokens. So in a layer above the last kv source
// a token far from the prompt's end leaves nothing that is read after the prompt.
// What is read after it: per layer the window KV of the last window - 1 tokens (the next token's
// attention); from the draft's target layers the hiddens of the last window tokens (its rings
// have a slot per position of the window; step 352); by the cache, the experts of the units
// that reach into its window. Call D the tokens at the end that must be right in the last layer
// for these (prompt_margin: 0 with neither). A token's result in layer L is right when its input is and
// the window - 1 tokens before it were run in L with right inputs. So with the first token run
// in L at s(L): the results are right from s(L) + window on (one more than needed, for a round
// number), s(L + 1) must not be before that, and s(L) = T - D - window * (n_layer - L).
// The tokens run before the first right one have a short window behind them (the ring's older
// slots: earlier tokens' rows or zeros, finite either way) and results nobody reads.
// The last kv source (step 362) has the same s(L): the tokens before it run its compressor alone
// (unit_compress), as only its compressed KV and index keys are read from them.

// D of prompt_first_token (step 352): the prompt's last tokens that something other than the
// next token's attention reads after the prompt
int Runtime::prompt_margin(const PromptPass& p) const {
  const int T = (int)p.toks.size();
  int D = 0;
  // the draft: its rings keep the last window positions (the debug log writes every seeded one)
  if (dspark) D = std::max(D, dspark->hidden_log ? p.last_chunk : hp.window);
  if (cache)  // the cache counts the units that reach into its window (unit_back): from the first of them
    for (const PromptUnit& u : p.units)
      if (u.t0 + u.n > T - opt.cache_window) {
        D = std::max(D, T - u.t0);
        break;
      }
  return D;
}

// The first token layer L must run (a kv source: in full), s(L) above
int Runtime::prompt_first_token(const PromptPass& p, int L) const {
  if (!p.load || !opt.prefill_skip_upper) return 0;
  int last_src = -1;
  for (int sL : hp.kv_source_layers) last_src = std::max(last_src, sL);
  if (last_src < 0 || L < last_src) return 0;
  for (int e : hp.engram_layers)
    if (e >= last_src) return 0;  // (an engram layer's history is built from the prompt's first token)
  const int T = (int)p.toks.size();
  return std::max(0, T - prompt_margin(p) - hp.window * (hp.n_layer - L));
}

int Runtime::prompt_first_unit(const PromptPass& p, int L) const {
  int k0 = 0;
  for (const int t_first = prompt_first_token(p, L); k0 + 1 < (int)p.units.size() && p.units[k0].t0 + p.units[k0].n <= t_first;) k0++;
  return k0;
}

// step 372 (SharedAway, rt.h).
bool Runtime::shared_away(const PromptPass& p, int L) const {
  return p.load && !sh.on.empty() && L < n_run && prompt_part(L, true) == LayerPart::all && (int)p.units.size() - prompt_first_unit(p, L) >= SharedAway::kMinUnits;
}

// the prompt's units through layer p.L: pre(u0) pre(u1) post(u0) pre(u2) post(u1) ..., a unit's
// front issued before the unit before it gets its back: the host computes one unit's CPU experts
// while the GPU runs the next one's attention. Ends synchronized: the layer's results are in the carry
void Runtime::prompt_layer(PromptPass& p) {
  const int L = p.L, U = (int)p.units.size();
  const LayerKind& kind = m.layers[L].kind;
  last = Times{};
  marks.clear();
  cur_layer = -1;
  trace_step_begin();
  chunked = true;
  half_h[0] = half_h[1] = h;
  half_h2[0] = half_h2[1] = h2;
  p.hs.clear();  // an engram layer: the history up to each token
  if (kind.engram >= 0) p.hs = tokens_;
  p.rows_next = 0;  // (an engram layer runs every unit: prompt_first_token)
  auto on_track = [&](const char* what, int k, const char* did, Clock::time_point ta) {  // --trace: the host's side of a unit
    if (!trace_path.empty())
      trace_host((what + std::to_string(L) + (p.units[k].slot ? " B" : " A") + " unit " + std::to_string(k) + did).c_str(), ta, Clock::now(), 3);
  };
  auto timed = [&](bool front, int k) {
    const auto ta = Clock::now();
    if (front) unit_front(p, k);
    else unit_back(p, k);
    on_track(front ? "front L" : "back L", k, front ? " (issue)" : " (experts, issue)", ta);
  };
  const int k0 = prompt_first_unit(p, L);  // step 347: the unit of the first token this layer must run
  const int k_in = kind.kv_source ? 0 : k0;  // step 362: a kv source compresses the units before it too
  // the tokens this layer ran, for the trace's "prompt layer" span (issue 199): in full from k0,
  // through the compressor alone before it (a kv source)
  p.full_tokens = 0;
  for (int k = k0; k < U; k++) p.full_tokens += p.units[k].n;
  p.compress_tokens = 0;
  for (int k = k_in; k < k0; k++) p.compress_tokens += p.units[k].n;
  for (int k = k_in; k < k_in + 2; k++) unit_fetch(p, k);  // the first unit of each slot
  for (int k = k_in; k < k0; k++) {
    const auto ta = Clock::now();
    unit_compress(p, k);
    on_track("compressor L", k, " (issue)", ta);
  }
  timed(true, k0);
  for (int k = k0; k < U; k++) {
    if (k + 1 < U) timed(true, k + 1);
    timed(false, k);
  }
  set_half(-1, 0);
  pos = n_past_;
  cur_layer = -1;
  mark("end");
  CHECK(hipStreamSynchronize(s));
  CHECK(hipStreamSynchronize(carry.st));  // the last results are in host memory
}

// README step 215. The prompt's tokens through layer 0, then through layer 1, ... Within a layer
// the work is the chunk path's: units of half a chunk in two alternating slots of the per-token
// buffers, pre(u0) pre(u1) post(u0) pre(u2) post(u1) ..., so the host computes one unit's CPU
// experts while the GPU runs the next unit's front (README step 38, with "the next unit of this
// layer" where it had "this unit's next layer"). A layer's state (window ring, compressor,
// compressed caches) sees the tokens in position order, as before. What a token carries across
// layers is loaded before its front and stored after its back (LayerCarry).
bool Runtime::prefill_layers(const std::vector<int32_t>& toks) {
  const int T = (int)toks.size(), C = chunk_tokens();
  const size_t nh = dspark ? dspark->target_layers.size() * (size_t)hp.n_embd : 0;
  if (n_past_ + T > opt.max_ctx) throw std::runtime_error("runtime: prompt past --max-ctx");
  const auto t_all = Clock::now();
  using Unit = PromptUnit;
  int last_chunk_unit = 0;  // the first unit of the last chunk
  PromptPass p{toks, prompt_units(T, &last_chunk_unit), false, false, 0, 0, {}};
  const std::vector<Unit>& units = p.units;
  const int U = (int)units.size();
  p.last_chunk = T - units[last_chunk_unit].t0;
  carry_reserve(T);
  int n_max = 0;  // README step 224: the stream's copies beside the compute, through stages on the device
  for (const Unit& u : units) n_max = std::max(n_max, u.n);
  carry_stages(n_max);
  carry_begin(toks);  // layer 0's input
  engram_pending.clear();  // the rows are fetched per unit, below
  engram_copied = false;
  Times sum;
  std::map<std::string, double> groups;
  // A prompt that can be stopped: a layer's state runs ahead of the layers after it, so a stop
  // between two layers puts the sequence back where the prompt began (the chunk path keeps its
  // finished chunks; here nothing of a stopped prompt is kept)
  if (prefill_stop) mark(kStopMark);
  // step 216: a layer's missing experts are on the dies before it runs; the next layer's are
  // loaded while it runs
  // step 420: in a conversation the cache goes by its replies, from before the slots are lent to the next reply
  const bool replies = cache && opt.prefill_load && !env_has("DS_CACHE_PROMPT") && cache->keep_replies(n_past_);
  if (replies) cache->window_from_replies();
  const bool load = opt.prefill_load && load_begin();
  p.load = load;
  p.replies = replies;
  if (load) load_submit(0);
  if (shared_away(p, 0)) shared_load(0);
  long ev_before = -1;  // --trace: the layer before, a block of trace_evs
  for (int L = 0; L < n_run; L++) {
    if (g_expert_log) g_expert_log->mark("layer", L, T);
    if (load) {  // between two layers: nothing is in flight on any die
      load_adopt(L - 1);
      loads_out_of_table(L - 1);
      if (cache && L > 0) cache->step_layer(L - 1);  // step 231: the cache's swaps among the layers done
      const auto tw = Clock::now();
      load_wait(L);
      prompt_loads.wait_ms += ms_since(tw);
      if (!trace_path.empty()) trace_host(("waiting for the loads of layer " + std::to_string(L)).c_str(), tw, Clock::now(), 3);
      loads_into_table(L);
      load_submit(L + 1);
      if (shared_away(p, L + 1)) shared_load(L + 1);
    }
    if (prefill_stop && prefill_stop()) {
      if (load) load_end(L);
      rewind(kStopMark);
      return false;
    }
    const auto t0 = Clock::now();
    p.L = L;
    sh.now = shared_away(p, L);
    prompt_layer(p);
    sh.now = false;
    if (profile) {
      for (size_t i = 0; i + 1 < marks.size(); i++) {
        float ms;
        CHECK(hipEventElapsedTime(&ms, marks[i].second, marks[i + 1].second));
        groups[marks[i].first] += ms;
      }
      fold_misses();
      sum.cpu_moe_ms += last.cpu_moe_ms, sum.wait_ms += last.wait_ms;
      sum.gpu_experts += last.gpu_experts, sum.cpu_experts += last.cpu_experts;
    }
    trace_step_end();
    if (!trace_path.empty()) {
      // issue 199: the span says how many tokens the layer really ran, not the prompt's length.
      // The name carries the full count (trace_prefill.py reads it for t/s); the prompt's length
      // and the compressor-only count go in the args. A layer that ran everything looks as before.
      std::string name = "prompt layer " + std::to_string(L) + ": " + std::to_string(p.full_tokens) + " tokens";
      if (p.compress_tokens > 0) name += " (+" + std::to_string(p.compress_tokens) + " compressor)";
      std::string args = "\"prompt tokens\":" + std::to_string(T) + ",\"full tokens\":" + std::to_string(p.full_tokens);
      if (p.compress_tokens > 0) args += ",\"compressor tokens\":" + std::to_string(p.compress_tokens);
      trace_host(name.c_str(), t0, Clock::now(), 3, args);
      const long ev = (long)trace_evs.size() - 1;
      for (size_t g = trace_load_groups.size(); load && g-- > 0;)  // its loads: of the last two groups
        if (trace_load_groups[g].L == L) {
          trace_load_groups[g].user = ev;
          trace_load_groups[g].before = L > 0 ? ev_before : -1;
          break;
        }
      ev_before = ev;
    }
  }
  chunked = false;
  if (load) {
    if (cache) {
      load_adopt(n_run - 1);
      loads_out_of_table(n_run - 1);
      cache->step_layer(n_run - 1);
    }
    if (cache && !replies) cache->tokens_in(std::min(T, opt.cache_window));
    if (g_expert_log) g_expert_log->mark("prompt-end", T);
    load_end(n_run - 1);
    if (g_expert_log) g_expert_log->mark("back-done", T);
  }
  if (dspark) {  // the draft's rings from the last chunk's positions (a chunk is at least the window), as prefill_chunk
    // (step 352) the last window of them: a ring has a slot per position of the window, and
    // with the loads the upper layers did not run the ones before (prompt_margin)
    trace_home("draft seed");
    const int seed_from = dspark->hidden_log ? 0 : T - hp.window;
    for (int k = last_chunk_unit; k < U; k++)
      for (int j = 0; j < units[k].n; j++)
        if (units[k].t0 + j >= seed_from) dspark->seed(n_past_ + units[k].t0 + j, dspark->hid_chunk + (size_t)(units[k].base() + j) * nh);
    const Unit& ul = units[U - 1];
    CHECK(hipMemcpyAsync(dspark->main_hidden, dspark->hid_chunk + (size_t)(ul.base() + ul.n - 1) * nh, nh * 4, hipMemcpyDeviceToDevice, s));
    trace_home("");
    CHECK(hipStreamSynchronize(s));
    trace_home_done();
  }
  if (load && cache) {
    const ExpertCache::Stats cs = cache->stats();
    fprintf(stderr, "# expert cache, in prompts so far: %ld swaps started between layers (%ld wanted, summed over the layers), %ld loads published by now\n",
            cs.layer_swaps, cs.layer_wanted, cs.loads_published);
  }
  if (cache) cache->step(load ? 0 : T);  // one boundary for the prompt: no forward is in flight only here (with loads: its tokens are in)
  n_past_ += T;
  tokens_.insert(tokens_.end(), toks.begin(), toks.end());
  last.total_ms = ms_since(t_all);
  if (profile) {
    fprintf(stderr, "# prompt profile: layer by layer, %d units of up to %d, %.0f ms (cpu experts %.0f, waiting for the GPU %.0f; expert-tokens gpu %d cpu %d); GPU timeline:",
            U, (C + 1) / 2, last.total_ms, sum.cpu_moe_ms, sum.wait_ms, sum.gpu_experts, sum.cpu_experts);
    for (auto& [g, ms] : groups) fprintf(stderr, " %s %.0f", g.c_str(), ms);
    fprintf(stderr, "\n");
  }
  if (load) {
    std::vector<int> lent(dies.size(), 0);  // the borrowed slots by die: a layer's loads can only be shared out as they allow
    for (const PromptLoads::Slot& sl : prompt_loads.slots) lent[sl.die]++;
    std::string by;
    for (size_t d = 0; d < dies.size(); d++)
      if (lent[d]) by += (by.empty() ? "" : ", ") + std::to_string(lent[d]) + " on GPU " + std::to_string(dies[d].dev);
    fprintf(stderr, "# prompt loads: %ld experts into %zu borrowed slots (%s; %.1f GB), the host waited %.0f ms for them; %s %.0f ms%s%s%s\n",
            prompt_loads.loads, prompt_loads.slots.size(), by.c_str(), (prompt_loads.loads + prompt_loads.slots.size()) * 3.0 * (double)mxfp4_bytes((size_t)hp.n_embd * hp.n_ff_exp) / 1e9, prompt_loads.wait_ms,
            cache ? "the borrowed slots' loads left to the cache in" : "the borrowed pairs back in", prompt_loads.back_ms,
            cache ? (" (" + std::to_string(prompt_loads.refilled) + " of the slots with other experts than before: the prompt's most used)").c_str() : "",
            cache ? ("; " + std::to_string(prompt_loads.adopted) + " loaded experts kept in place by the cache").c_str() : "",
            prompt_loads.short_of ? (std::string("; ") + std::to_string(prompt_loads.short_of) + " pairs found no free slot").c_str() : "");
  }
  return true;
}
