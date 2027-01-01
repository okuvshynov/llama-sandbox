#include "split_head.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "rt_internal.h"

SplitHead::SplitHead(const uint16_t* w, int n_vocab, int n_embd, int max_m, const std::vector<std::pair<int, hipStream_t>>& dies, hipStream_t gather_stream)
    : V(n_vocab), E(n_embd), home(dies.at(0).first), gather(gather_stream) {
  if (dies.size() < 2) throw std::runtime_error("the split head needs another die than the home die");
  const int nd = (int)dies.size(), each = V / nd / 32 * 32;
  CHECK(hipHostMalloc(&h_x, (size_t)max_m * E * 4, 0));
  for (hipEvent_t* e : {&staged, &gathered}) CHECK(hipEventCreateWithFlags(e, hipEventDisableTiming));
  constexpr size_t kStage = (size_t)64 << 20;
  char* stage;
  CHECK(hipHostMalloc(&stage, kStage, 0));
  for (int i = 0; i < nd; i++) {
    Part p;
    p.dev = dies[i].first, p.st = dies[i].second;
    p.r0 = i * each, p.n = i + 1 < nd ? each : V - p.r0;
    CHECK(hipSetDevice(p.dev));
    const size_t bytes = (size_t)p.n * E * 2;
    CHECK(hipMalloc(&p.w, bytes));
    // Which stream copies first matters: a die's first ones keep one of its two copy engines each
    // (setup_shared_away in rt_prefill_load.cpp has the rule; README step 376 both mistakes):
    // - another die's part goes on the experts' stream. By hipMemcpy, on the die's default stream, the cache's
    //   loader was left without an engine, the experts' copies waited behind its loads, and generation lost 2%;
    // - the home die's part by hipMemcpy, as all its weights. On its main stream, that one shared an engine with the
    //   experts' rows on their way home, and a long prompt took 12% longer.
    const char* from = (const char*)w + (size_t)p.r0 * E * 2;
    if (!i) CHECK(hipMemcpy(p.w, from, bytes, hipMemcpyHostToDevice));
    for (size_t at = 0; i && at < bytes; at += kStage) {
      const size_t n = std::min(kStage, bytes - at);
      memcpy(stage, from + at, n);
      CHECK(hipMemcpyAsync((char*)p.w + at, stage, n, hipMemcpyHostToDevice, p.st));
      CHECK(hipStreamSynchronize(p.st));
    }
    p.y = dalloc<float>((size_t)max_m * p.n);
    p.best = dalloc<RowPick>(max_m);
    CHECK(hipHostMalloc(&p.h_best, max_m * sizeof(RowPick), 0));
    if (i) {
      p.x = dalloc<float>((size_t)max_m * E);
      p.partial = dalloc<float>((size_t)max_m * p.n);
      CHECK(hipHostMalloc(&p.h_y, (size_t)max_m * p.n * 4, 0));
      CHECK(hipEventCreateWithFlags(&p.done, hipEventDisableTiming));
      CHECK(hipSetDevice(home));
      p.y_home = dalloc<float>((size_t)max_m * p.n);
    }
    parts.push_back(p);
  }
  CHECK(hipSetDevice(home));
  CHECK(hipHostFree(stage));
}

SplitHead::~SplitHead() {
  for (Part& p : parts) {
    (void)hipSetDevice(p.dev);
    (void)hipStreamSynchronize(p.st);
    for (void* q : {(void*)p.w, (void*)p.y, (void*)p.best, (void*)p.x, (void*)p.partial}) (void)hipFree(q);
    if (p.done) (void)hipEventDestroy(p.done);
  }
  (void)hipSetDevice(home);
  (void)hipStreamSynchronize(gather);
  for (Part& p : parts) {
    (void)hipFree(p.y_home);
    for (void* q : {(void*)p.h_best, (void*)p.h_y})
      if (q) (void)hipHostFree(q);
  }
  (void)hipHostFree(h_x);
  (void)hipEventDestroy(staged);
  (void)hipEventDestroy(gathered);
}

void SplitHead::compute(const float* x, int M, float* partial) {
  const Part& h = parts[0];
  CHECK(hipMemcpyAsync(h_x, x, (size_t)M * E * 4, hipMemcpyDeviceToHost, h.st));
  CHECK(hipEventRecord(staged, h.st));
  k_gemv_bf16_m(h.w, h.n, E, x, M, h.y, partial, h.st);
  for (size_t i = 1; i < parts.size(); i++) {
    const Part& p = parts[i];
    CHECK(hipSetDevice(p.dev));
    CHECK(hipStreamWaitEvent(p.st, staged, 0));
    if (on_span) on_span(p.dev, false, true);
    CHECK(hipMemcpyAsync(p.x, h_x, (size_t)M * E * 4, hipMemcpyHostToDevice, p.st));
    k_gemv_bf16_m(p.w, p.n, E, p.x, M, p.y, p.partial, p.st);
  }
  CHECK(hipSetDevice(home));
}

void SplitHead::logits(const float* x, int M, float* y, float* partial) {
  compute(x, M, partial);
  const Part& h = parts[0];
  k_place_cols(h.y, h.n, M, y, V, h.r0, h.st);
  for (size_t i = 1; i < parts.size(); i++) {
    const Part& p = parts[i];
    const size_t bytes = (size_t)M * p.n * 4;
    CHECK(hipSetDevice(p.dev));
    CHECK(hipMemcpyAsync(p.h_y, p.y, bytes, hipMemcpyDeviceToHost, p.st));
    CHECK(hipEventRecord(p.done, p.st));
    if (on_span) on_span(p.dev, false, false);
    CHECK(hipSetDevice(home));
    CHECK(hipStreamWaitEvent(gather, p.done, 0));
    if (on_span) on_span(p.dev, true, true);
    CHECK(hipMemcpyAsync(p.y_home, p.h_y, bytes, hipMemcpyHostToDevice, gather));
    k_place_cols(p.y_home, p.n, M, y, V, p.r0, gather);
    if (on_span) on_span(p.dev, true, false);
  }
  CHECK(hipEventRecord(gathered, gather));
  CHECK(hipStreamWaitEvent(h.st, gathered, 0));
}

void SplitHead::greedy(const float* x, int M, float* partial) {
  compute(x, M, partial);
  for (const Part& p : parts) {
    CHECK(hipSetDevice(p.dev));
    k_pick_rows(p.y, p.n, M, p.r0, p.best, p.st);
    CHECK(hipMemcpyAsync(p.h_best, p.best, (size_t)M * sizeof(RowPick), hipMemcpyDeviceToHost, p.st));
    if (on_span && p.dev != home) on_span(p.dev, false, false);
  }
  CHECK(hipSetDevice(home));
}

std::vector<RowPick> SplitHead::greedy_picks(int M) {
  for (const Part& p : parts) CHECK(hipStreamSynchronize(p.st));
  std::vector<RowPick> out(M);
  for (int m = 0; m < M; m++) {
    RowPick r = parts[0].h_best[m];
    for (size_t i = 1; i < parts.size(); i++) {  // in the order of the rows, so a tie stays with the lower id
      const Part& p = parts[i];
      const RowPick& b = p.h_best[m];
      if (b.v > r.v) {
        const bool own = b.v2 > r.v;  // its second one, or the one that was first (the lower id on a tie)
        r.id2 = own ? p.r0 + b.id2 : r.id, r.v2 = own ? b.v2 : r.v;
        r.id = p.r0 + b.id, r.v = b.v;
      } else if (b.v > r.v2) {
        r.id2 = p.r0 + b.id, r.v2 = b.v;
      }
      r.hash += b.hash;
    }
    out[m] = r;
  }
  return out;
}
