// The prompt (docs/prefill.md). prefill() chooses the path: chunk by chunk (prefill_chunk: each
// chunk through every layer, README steps 37-38) or layer by layer (prefill_layers: every token
// through a layer before the next, steps 215-233), where what a token carries from layer to
// layer waits in host memory (LayerCarry: carry_reserve, carry_stages) and a layer's experts
// can be loaded first (rt_prefill_load.cpp). The forward itself is in rt.cpp.
#include "rt.h"

#include "env.h"

#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>

#include "rt_internal.h"

std::vector<float> Runtime::prefill(const std::vector<int32_t>& tokens) {
  if (tokens.empty()) return {};
  in_prefill = true;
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
    if (prefill_stop && prefill_stop()) {  // (README step 154) the caller rewinds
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
    for (size_t j = 0; j < n; j++) dspark->seed(p0 + (int)j, dspark->hid_chunk + j * nh);
    CHECK(hipMemcpyAsync(dspark->main_hidden, dspark->hid_chunk + (n - 1) * nh, nh * 4, hipMemcpyDeviceToDevice, s));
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
// the last chunk is whole: the draft's rings are seeded from it), each in two halves; without
// the overlap a unit is a chunk. last_chunk_unit: the first unit of the last chunk
std::vector<Runtime::PromptUnit> Runtime::prompt_units(int T, int* last_chunk_unit) const {
  const int C = chunk_tokens();
  std::vector<PromptUnit> units;
  const bool halves = opt.prefill_overlap;
  for (int c0 = 0; c0 < T;) {
    const int M = c0 == 0 && T % C ? T % C : C, n0 = halves && M >= 2 ? M / 2 : M;
    *last_chunk_unit = (int)units.size();
    units.push_back({c0, n0, halves ? (int)units.size() % 2 : -1});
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

// README step 215. The prompt's tokens through layer 0, then through layer 1, ... Within a layer
// the work is the chunk path's: units of half a chunk in two alternating slots of the per-token
// buffers, pre(u0) pre(u1) post(u0) pre(u2) post(u1) ..., so the host computes one unit's CPU
// experts while the GPU runs the next unit's front (README step 38, with "the next unit of this
// layer" where it had "this unit's next layer"). A layer's state (window ring, compressor,
// compressed caches) sees the tokens in position order, as before. What a token carries across
// layers is loaded before its front and stored after its back (LayerCarry).
bool Runtime::prefill_layers(const std::vector<int32_t>& toks) {
  const int T = (int)toks.size(), E = hp.n_embd, HC = hp.hc_mult, C = chunk_tokens();
  const size_t hb = (size_t)E * HC, nh = dspark ? dspark->target_layers.size() * (size_t)E : 0;
  const size_t cand_nb = cand_keep ? (size_t)opt.max_ctx / hp.cand_block + 1 : 0;
  if (n_past_ + T > opt.max_ctx) throw std::runtime_error("runtime: prompt past --max-ctx");
  const auto t_all = Clock::now();
  using Unit = PromptUnit;
  const bool halves = opt.prefill_overlap;
  int last_chunk_unit = 0;  // the first unit of the last chunk
  const std::vector<Unit> units = prompt_units(T, &last_chunk_unit);
  const int U = (int)units.size();
  auto base = [&](const Unit& u) { return u.slot == 1 ? kChunk / 2 : 0; };
  carry_reserve(T);
  // README step 224: the stream's copies beside the compute (DS_CARRY_MAIN: on the main stream, as before)
  static const bool carry_main = env_has("DS_CARRY_MAIN");
  const bool aside = !carry_main;
  const int same_slot = halves ? 2 : 1;  // units[k + same_slot] is the next one in unit k's buffer slot
  auto slot = [&](const Unit& u) { return u.slot < 0 ? 0 : u.slot; };
  if (aside) {
    int n_max = 0;
    for (const Unit& u : units) n_max = std::max(n_max, u.n);
    carry_stages(n_max);
  }
  // unit k's stream from host memory into its slot's stage, once the unit before it there has taken its own
  const LayerKind* fetch_kind = nullptr;  // the layer in work
  auto fetch = [&](int k) {
    if (!aside || k >= U) return;
    const Unit& u = units[k];
    const int sl = slot(u);
    CHECK(hipStreamWaitEvent(carry.st, carry.ev_taken[sl], 0));
    CHECK(hipMemcpyAsync(carry.in[sl], carry.h + (size_t)u.t0 * hb, (size_t)u.n * hb * 4, hipMemcpyHostToDevice, carry.st));
    CHECK(hipMemcpyAsync(carry.pre_in[sl], carry.pre + (size_t)u.t0 * HC, (size_t)u.n * HC * 4, hipMemcpyHostToDevice, carry.st));
    if (fetch_kind->ratio && !fetch_kind->index_source)
      CHECK(hipMemcpyAsync(carry.topk_in[sl], carry.topk.at(fetch_kind->idx_from) + (size_t)u.t0 * hp.idx_topk, (size_t)u.n * hp.idx_topk * 4,
                           hipMemcpyHostToDevice, carry.st));
    CHECK(hipEventRecord(carry.ev_in[sl], carry.st));
  };
  carry_begin(toks);  // layer 0's input
  engram_pending.clear();  // the rows are fetched per unit, below
  engram_copied = false;
  Times sum;
  std::map<std::string, double> groups;
  // A prompt that can be stopped: a layer's state runs ahead of the layers after it, so a stop
  // between two layers puts the sequence back where the prompt began (the chunk path keeps its
  // finished chunks; here nothing of a stopped prompt is kept)
  if (prefill_stop) mark_state(false, kMarks - 1);
  // step 216: a layer's missing experts are on the dies before it runs; the next layer's are
  // loaded while it runs
  const bool load = opt.prefill_load && load_begin();
  const bool cache_layers = env_int("DS_CACHE_LAYERS", 1);  // 0: no swaps during the prompt, as in step 230
  if (load) load_submit(0);
  for (int L = 0; L < n_run; L++) {
    if (load) {  // between two layers: nothing is in flight on any die
      load_table(L - 1, false);
      if (cache && L > 0 && cache_layers) cache->step_layer(L - 1);  // step 231: the cache's swaps among the layers done
      const auto tw = Clock::now();
      load_wait(L);
      ll.wait_ms += ms_since(tw);
      if (!trace_path.empty()) trace_host(("waiting for the loads of layer " + std::to_string(L)).c_str(), tw, Clock::now(), 3);
      load_table(L, true);
      load_submit(L + 1);
    }
    if (prefill_stop && prefill_stop()) {
      if (load) load_end(L);
      mark_state(true, kMarks - 1);
      return false;
    }
    const auto t0 = Clock::now();
    const LayerKind& kind = m.layers[L].kind;
    last = Times{};
    marks.clear();
    cur_layer = -1;
    trace_step_begin();
    chunked = true;
    half_h[0] = half_h[1] = h;
    half_h2[0] = half_h2[1] = h2;
    std::vector<int32_t> hs;  // an engram layer: the history up to each token
    if (kind.engram >= 0) hs = tokens_;
    auto at = [&](const Unit& u) {  // (without halves the buffers stay whole: a set_half between a front and its back would undo the stream's swap)
      if (u.slot >= 0) set_half(u.slot, base(u));
      pos = n_past_ + u.t0;
    };
    auto pre_u = [&](const Unit& u) {
      at(u);
      const int tb = base(u);
      if (aside) {
        const int sl = slot(u);
        CHECK(hipStreamWaitEvent(s, carry.ev_in[sl], 0));
        CHECK(hipMemcpyAsync(h, carry.in[sl], (size_t)u.n * hb * 4, hipMemcpyDeviceToDevice, s));
        CHECK(hipMemcpyAsync(pre, carry.pre_in[sl], (size_t)u.n * HC * 4, hipMemcpyDeviceToDevice, s));
      } else {
        CHECK(hipMemcpyAsync(h, carry.h + (size_t)u.t0 * hb, (size_t)u.n * hb * 4, hipMemcpyHostToDevice, s));
        CHECK(hipMemcpyAsync(pre, carry.pre + (size_t)u.t0 * HC, (size_t)u.n * HC * 4, hipMemcpyHostToDevice, s));
      }
      if (kind.ratio && !kind.index_source) {  // the selection of the index source it uses
        const int src = kind.idx_from;
        int* rows = topk_buf.at(src) + (size_t)tb * hp.idx_topk;
        if (aside) CHECK(hipMemcpyAsync(rows, carry.topk_in[slot(u)], (size_t)u.n * hp.idx_topk * 4, hipMemcpyDeviceToDevice, s));
        else CHECK(hipMemcpyAsync(rows, carry.topk.at(src) + (size_t)u.t0 * hp.idx_topk, (size_t)u.n * hp.idx_topk * 4, hipMemcpyHostToDevice, s));
        for (int t = 0; t < u.n; t++) {
          const uint8_t k = carry.topk_kind.at(src)[u.t0 + t];
          if (k) topk_cur[tb + t][src] = k == 1 ? iota : rows + (size_t)t * hp.idx_topk;
          else topk_cur[tb + t].erase(src);
        }
      }
      if (kind.uses_cands) {  // the candidate blocks the source picked for each token
        uint8_t* rows = cand_keep + (size_t)tb * cand_nb;
        CHECK(hipMemcpyAsync(rows, carry.cand + (size_t)u.t0 * cand_nb, (size_t)u.n * cand_nb, hipMemcpyHostToDevice, s));
        for (int t = 0; t < u.n; t++) cand_cur[tb + t] = carry.cand_on[u.t0 + t] ? rows + (size_t)t * cand_nb : nullptr;
      }
      if (aside) {
        CHECK(hipEventRecord(carry.ev_taken[slot(u)], s));
        fetch((int)(&u - units.data()) + same_slot);  // the slot's next unit lands while this one computes
      }
      if (kind.engram >= 0) {  // this layer's engram rows of the unit (fetch_engram_rows, one slot), on the main stream:
        const auto te = Clock::now();  // the slot's host rows are free, its last unit's back has waited for its front
        const int e = kind.engram, n_cols = hp.engram_cols(), D = hp.engram_dim;
        const size_t n = (size_t)n_cols * D, row_bytes = mxfp8_row_bytes(D);
        const ggml_tensor* tab = m.engram_table;
        size_t tab_off = 0;
        const int tab_fd = m.file_of(tab->data, tab_off);
        std::vector<char> row(row_bytes);
        float* hrows = h_erows + ((size_t)e * kChunk + tb) * n;
        for (int t = 0; t < u.n; t++) {
          hs.push_back(toks[u.t0 + t]);
          const std::vector<int32_t> rows = engram_rows(hp, hs, e, pos + t);
          for (int c = 0; c < n_cols; c++) {
            const char* src = (const char*)tab->data + (size_t)rows[c] * row_bytes;
            if (tab_fd >= 0 && pread(tab_fd, row.data(), row_bytes, (off_t)(tab_off + (size_t)rows[c] * row_bytes)) == (ssize_t)row_bytes)
              src = row.data();
            mxfp8_to_float(src, hrows + (size_t)t * n + (size_t)c * D, D);
          }
        }
        CHECK(hipMemcpyAsync(erows + (size_t)e * kChunk * n, hrows, (size_t)u.n * n * 4, hipMemcpyHostToDevice, s));
        trace_host("engram fetch", te, Clock::now(), 1);
      }
      block_pre(L, nullptr, u.n);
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
    };
    auto post_u = [&](const Unit& u) {
      at(u);
      // step 230: with loads the cache counts the prompt's last tokens only (its window), as it
      // would have at the end of a prompt it followed chunk by chunk
      cache_observe = !load || u.t0 + u.n > T - opt.cache_window;
      block_post(L, nullptr, u.n);
      cache_observe = true;
      if (aside) {
        const int sl = slot(u);
        CHECK(hipStreamWaitEvent(s, carry.ev_left[sl], 0));  // the slot's last result has left the stage
        CHECK(hipMemcpyAsync(carry.out[sl], h, (size_t)u.n * hb * 4, hipMemcpyDeviceToDevice, s));
        CHECK(hipMemcpyAsync(carry.pre_out[sl], pre, (size_t)u.n * HC * 4, hipMemcpyDeviceToDevice, s));
        CHECK(hipEventRecord(carry.ev_out[sl], s));
        CHECK(hipStreamWaitEvent(carry.st, carry.ev_out[sl], 0));
        CHECK(hipMemcpyAsync(carry.h + (size_t)u.t0 * hb, carry.out[sl], (size_t)u.n * hb * 4, hipMemcpyDeviceToHost, carry.st));
        CHECK(hipMemcpyAsync(carry.pre + (size_t)u.t0 * HC, carry.pre_out[sl], (size_t)u.n * HC * 4, hipMemcpyDeviceToHost, carry.st));
        CHECK(hipEventRecord(carry.ev_left[sl], carry.st));
      } else {
        CHECK(hipMemcpyAsync(carry.h + (size_t)u.t0 * hb, h, (size_t)u.n * hb * 4, hipMemcpyDeviceToHost, s));
        CHECK(hipMemcpyAsync(carry.pre + (size_t)u.t0 * HC, pre, (size_t)u.n * HC * 4, hipMemcpyDeviceToHost, s));
      }
    };
    auto timed = [&](bool front, int k) {  // --trace: the host's side of a unit's front or back
      const auto ta = Clock::now();
      if (front) pre_u(units[k]);
      else post_u(units[k]);
      if (!trace_path.empty())
        trace_host(((front ? "front L" : "back L") + std::to_string(L) + (units[k].slot < 0 ? "" : units[k].slot ? " B" : " A") + " unit " + std::to_string(k) +
                    (front ? " (issue)" : " (experts, issue)")).c_str(), ta, Clock::now(), 3);
    };
    fetch_kind = &kind;
    for (int k = 0; k < same_slot; k++) fetch(k);  // the first unit of each slot
    if (halves) {  // a unit's front is issued before the unit before it gets its back
      timed(true, 0);
      for (int k = 0; k < U; k++) {
        if (k + 1 < U) timed(true, k + 1);
        timed(false, k);
      }
    } else {
      for (int k = 0; k < U; k++) timed(true, k), timed(false, k);
    }
    set_half(-1, 0);
    pos = n_past_;
    cur_layer = -1;
    mark("end");
    CHECK(hipStreamSynchronize(s));
    if (aside) CHECK(hipStreamSynchronize(carry.st));  // the last results are in host memory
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
    if (!trace_path.empty()) trace_host(("prompt layer " + std::to_string(L) + ": " + std::to_string(T) + " tokens").c_str(), t0, Clock::now(), 3);
  }
  chunked = false;
  if (load) {
    if (cache && cache_layers) {
      load_table(n_run - 1, false);
      cache->step_layer(n_run - 1);
    }
    if (cache) cache->tokens_in(std::min(T, opt.cache_window));
    load_end(n_run - 1, true);
  }
  if (dspark) {  // the draft's rings from the last chunk's positions (a chunk is at least the window), as prefill_chunk
    for (int k = last_chunk_unit; k < U; k++)
      for (int j = 0; j < units[k].n; j++) dspark->seed(n_past_ + units[k].t0 + j, dspark->hid_chunk + (size_t)(base(units[k]) + j) * nh);
    const Unit& ul = units[U - 1];
    CHECK(hipMemcpyAsync(dspark->main_hidden, dspark->hid_chunk + (size_t)(base(ul) + ul.n - 1) * nh, nh * 4, hipMemcpyDeviceToDevice, s));
    CHECK(hipStreamSynchronize(s));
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
            U, halves ? (C + 1) / 2 : C, last.total_ms, sum.cpu_moe_ms, sum.wait_ms, sum.gpu_experts, sum.cpu_experts);
    for (auto& [g, ms] : groups) fprintf(stderr, " %s %.0f", g.c_str(), ms);
    fprintf(stderr, "\n");
  }
  if (load)
    fprintf(stderr, "# prompt loads: %ld experts into %zu borrowed slots (%.1f GB), the host waited %.0f ms for them; the borrowed pairs back in %.0f ms%s%s\n",
            ll.loads, ll.slots.size(), (ll.loads + ll.slots.size()) * 3.0 * (hp.n_embd * (double)hp.n_ff_exp / 32 * 17) / 1e9, ll.wait_ms, ll.back_ms,
            cache ? (" (" + std::to_string(ll.refilled) + " of the slots with other experts than before: the prompt's most used)").c_str() : "",
            ll.short_of ? (std::string("; ") + std::to_string(ll.short_of) + " pairs found no free slot").c_str() : "");
  return true;
}
