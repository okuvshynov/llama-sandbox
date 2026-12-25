// The output head (bf16, 129280 x 5120, 1.32 GB) with its rows split over the dies, against the whole
// matrix on die 0 as the engine has it. Two uses of the head (rt.cpp, forward_chunk; dspark.cpp):
//
//   verify  M rows of activations -> each row's greatest logit's id at the host. Split: x to the host
//           and from there to the other dies; each die the logits of its rows, their greatest and its
//           value; the host takes the greatest of the parts (a tie: the lower id, as k_argmax_rows).
//   draft   5 rows -> logits, then the Markov part on die 0, one position after another, which needs
//           every logit there. Split: the other dies' logits come to die 0 through the host.
//
// Copies go through host memory (PCIe), as all the engine's do. The time is the host's, from the first
// call to the ids in host memory, less that of the stand-in alone: a kernel in front of the head on die 0,
// which is how far the host is ahead of the GPU (0: not at all, the launches' time is all seen).
// Random weights and activations; no model. The other dies have nothing else to do here.
//
//   bin-hip/bench-split-head [rounds]     (40)
#include "kernels.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); exit(1); } } while (0)

constexpr int V = 129280, E = 5120, RANK = 256, MAXM = 6, B = 5;
using Clk = std::chrono::steady_clock;

__global__ void fill_bf16_kernel(uint16_t* x, size_t n, uint32_t seed) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint32_t h = (uint32_t)i * 2654435761u ^ seed;
    h ^= h >> 13; h *= 0x5bd1e995; h ^= h >> 15;
    x[i] = (uint16_t)(__float_as_uint(((h & 0xFFFF) / 32768.0f - 1.0f) * 0.05f) >> 16);
  }
}
struct Best { int id; float v; };
__global__ void pick_kernel(const float* y, int n, const int* id, Best* out) {
  const int m = threadIdx.x;
  if (m < MAXM) out[m] = {id[m], y[(size_t)m * n + id[m]]};
}
// a die's part [M][n] into the whole [M][V] at column r0
__global__ void place_kernel(const float* part, int n, int r0, float* y) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y;
  if (i < n) y[(size_t)m * V + r0 + i] = part[(size_t)m * n + i];
}

// hipMemset may return before it is done, and the streams here do not wait for the default one it runs on
static void zero(void* p, size_t bytes) { CHECK(hipMemset(p, 0, bytes)); CHECK(hipDeviceSynchronize()); }
template <class T> static T* dev(size_t n) { T* p; CHECK(hipMalloc(&p, n * sizeof(T))); zero(p, n * sizeof(T)); return p; }
template <class T> static T* host(size_t n) { T* p; CHECK(hipHostMalloc(&p, n * sizeof(T), 0)); memset(p, 0, n * sizeof(T)); return p; }
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

struct Die {
  hipStream_t st;
  uint16_t* w;  // the whole matrix on every die: a part is a range of its rows, so any split can be tried
  float *x, *y, *partial, *h_y;
  int* id;
  Best *best, *h_best;
  hipEvent_t done, t[4];
};
struct Split { std::string name; std::vector<int> rows; };  // rows of each die

int main(int argc, char** argv) {
  const int rounds = argc > 1 ? atoi(argv[1]) : 40;
  int nd = 0;
  CHECK(hipGetDeviceCount(&nd));
  if (nd != 4) { fprintf(stderr, "needs 4 GPUs, there are %d\n", nd); return 1; }
  std::vector<Die> D(nd);
  for (int d = 0; d < nd; d++) {
    CHECK(hipSetDevice(d));
    Die& a = D[d];
    CHECK(hipStreamCreateWithFlags(&a.st, hipStreamNonBlocking));
    a.w = dev<uint16_t>((size_t)V * E);
    fill_bf16_kernel<<<4096, 256, 0, a.st>>>(a.w, (size_t)V * E, 7);
    a.x = dev<float>((size_t)MAXM * E), a.y = dev<float>((size_t)MAXM * V), a.partial = dev<float>((size_t)MAXM * V + (size_t)kSplitMax * 4096);
    a.id = dev<int>(MAXM), a.best = dev<Best>(MAXM), a.h_best = host<Best>(MAXM), a.h_y = host<float>((size_t)MAXM * V);
    CHECK(hipEventCreateWithFlags(&a.done, hipEventDisableTiming));
    for (hipEvent_t& e : a.t) CHECK(hipEventCreate(&e));
    CHECK(hipStreamSynchronize(a.st));
  }
  CHECK(hipSetDevice(0));
  Die& h = D[0];
  hipStream_t gather;  // die 0's copies in, next to its own part
  CHECK(hipStreamCreateWithFlags(&gather, hipStreamNonBlocking));
  hipEvent_t staged, gathered;
  for (hipEvent_t* e : {&staged, &gathered}) CHECK(hipEventCreateWithFlags(e, hipEventDisableTiming));
  uint16_t *w1 = dev<uint16_t>((size_t)V * RANK), *w2 = dev<uint16_t>((size_t)V * RANK);
  fill_bf16_kernel<<<4096, 256, 0, h.st>>>(w1, (size_t)V * RANK, 21);
  fill_bf16_kernel<<<4096, 256, 0, h.st>>>(w2, (size_t)V * RANK, 22);
  float *x0 = dev<float>((size_t)MAXM * E), *y = dev<float>((size_t)MAXM * V), *in = dev<float>((size_t)MAXM * V);
  float *memb = dev<float>(RANK), *mbias = dev<float>(V), *busy_y = dev<float>((size_t)MAXM * V);
  int *ids = dev<int>(MAXM + 1), *h_ids = host<int>(MAXM + 1);
  float* hx = host<float>((size_t)MAXM * E);
  {
    std::vector<float> xs((size_t)MAXM * E);
    uint32_t r = 12345;
    for (float& f : xs) r = r * 1664525u + 1013904223u, f = ((r >> 16) / 32768.0f - 1.0f) * 2;
    CHECK(hipMemcpy(x0, xs.data(), xs.size() * 4, hipMemcpyHostToDevice));
  }

  // ---- the pieces. Whole: `rows` empty
  auto busy = [&](int n) { for (int i = 0; i < n; i++) k_gemv_bf16_m(h.w, 16384, E, x0, 1, busy_y, h.partial, h.st); };
  bool timing = false;
  // x to the other dies, each die's logits; `after(d, rows, r0)` issues what follows on that die's stream
  auto parts = [&](const Split& sp, int M, auto after) {
    CHECK(hipMemcpyAsync(hx, x0, (size_t)M * E * 4, hipMemcpyDeviceToHost, h.st));
    CHECK(hipEventRecord(staged, h.st));
    int r0 = 0;
    for (int d = 0; d < nd; d++) {
      const int n = sp.rows[d];
      if (!n) continue;
      Die& a = D[d];
      CHECK(hipSetDevice(d));
      if (d) CHECK(hipStreamWaitEvent(a.st, staged, 0));
      if (timing) CHECK(hipEventRecord(a.t[0], a.st));
      if (d) CHECK(hipMemcpyAsync(a.x, hx, (size_t)M * E * 4, hipMemcpyHostToDevice, a.st));
      if (timing) CHECK(hipEventRecord(a.t[1], a.st));
      k_gemv_bf16_m(a.w + (size_t)r0 * E, n, E, d ? a.x : x0, M, a.y, a.partial, a.st);
      if (timing) CHECK(hipEventRecord(a.t[2], a.st));
      after(d, n, r0);
      if (timing) CHECK(hipEventRecord(a.t[3], a.st));
      r0 += n;
    }
    CHECK(hipSetDevice(0));
  };
  auto verify = [&](const Split& sp, int M, int* out) {
    if (sp.rows.empty()) {
      k_gemv_bf16_m(h.w, V, E, x0, M, y, h.partial, h.st);
      k_argmax_rows(y, V, M, ids, h.st);
      CHECK(hipMemcpyAsync(h_ids, ids, (size_t)M * 4, hipMemcpyDeviceToHost, h.st));
      CHECK(hipStreamSynchronize(h.st));
      memcpy(out, h_ids, (size_t)M * 4);
      return;
    }
    parts(sp, M, [&](int d, int n, int) {
      Die& a = D[d];
      k_argmax_rows(a.y, n, M, a.id, a.st);
      pick_kernel<<<1, 64, 0, a.st>>>(a.y, n, a.id, a.best);
      CHECK(hipMemcpyAsync(a.h_best, a.best, (size_t)M * sizeof(Best), hipMemcpyDeviceToHost, a.st));
    });
    for (int d = 0; d < nd; d++) if (sp.rows[d]) CHECK(hipStreamSynchronize(D[d].st));
    for (int m = 0; m < M; m++) {
      float v = -INFINITY;
      int r0 = 0;
      for (int d = 0; d < nd; r0 += sp.rows[d++])
        if (sp.rows[d] && D[d].h_best[m].v > v) v = D[d].h_best[m].v, out[m] = r0 + D[d].h_best[m].id;
    }
  };
  auto draft = [&](const Split& sp, int* out) {
    if (sp.rows.empty()) {
      k_gemv_bf16_m(h.w, V, E, x0, B, y, h.partial, h.st);
    } else {
      parts(sp, B, [&](int d, int n, int r0) {
        Die& a = D[d];
        if (!d) { place_kernel<<<dim3((n + 255) / 256, B), 256, 0, a.st>>>(a.y, n, r0, y); return; }
        CHECK(hipMemcpyAsync(a.h_y, a.y, (size_t)B * n * 4, hipMemcpyDeviceToHost, a.st));
        CHECK(hipEventRecord(a.done, a.st));
      });
      for (int d = 1, r0 = sp.rows[0]; d < nd; r0 += sp.rows[d++]) {
        const int n = sp.rows[d];
        if (!n) continue;
        float* at = in + (size_t)B * r0;
        CHECK(hipStreamWaitEvent(gather, D[d].done, 0));
        CHECK(hipMemcpyAsync(at, D[d].h_y, (size_t)B * n * 4, hipMemcpyHostToDevice, gather));
        place_kernel<<<dim3((n + 255) / 256, B), 256, 0, gather>>>(at, n, r0, y);
      }
      CHECK(hipEventRecord(gathered, gather));
      CHECK(hipStreamWaitEvent(h.st, gathered, 0));
    }
    for (int i = 0; i < B; i++) {  // dspark.cpp, "markov"
      float* lg = y + (size_t)i * V;
      k_gather_bf16_row(w1, ids + i, RANK, memb, h.st);
      k_gemv_bf16(w2, V, RANK, memb, mbias, h.partial, h.st);
      const float* p[1] = {mbias};
      k_add_parts(lg, p, 1, lg, V, h.st);
      k_argmax(lg, V, ids + i + 1, h.st);
    }
    CHECK(hipMemcpyAsync(h_ids, ids, (B + 1) * 4, hipMemcpyDeviceToHost, h.st));
    CHECK(hipStreamSynchronize(h.st));
    memcpy(out, h_ids + 1, B * 4);
  };
  auto reset = [&] {  // the token before the block; every die idle
    for (int d = 0; d < nd; d++) { CHECK(hipSetDevice(d)); CHECK(hipDeviceSynchronize()); }
    CHECK(hipSetDevice(0));
    zero(ids, (MAXM + 1) * 4);
  };

  const int Q = V / 4;  // 32320
  auto of = [&](int home) { const int o = (V - home) / 3 / 32 * 32; return std::vector<int>{V - 3 * o, o, o, o}; };
  const std::vector<Split> splits = {{"whole on die 0 (today)", {}},     {"1/4 on each", {Q, Q, Q, Q}},
                                     {"die 0 35%, others 22%", of(V * 35 / 100)}, {"die 0 45%, others 18%", of(V * 45 / 100)},
                                     {"dies 1-3, a third each", {0, 43104, 43088, 43088}}, {"dies 0 and 1, a half each", {V / 2, V / 2, 0, 0}}};

  // ---- the same weights on every die (a sample: every 4 MB's first 4 KB)
  CHECK(hipDeviceSynchronize());
  for (size_t at = 0; at + 2048 <= (size_t)V * E; at += (size_t)2 << 20) {
    uint16_t a[2048], b[2048];
    CHECK(hipMemcpy(a, h.w + at, sizeof(a), hipMemcpyDeviceToHost));
    for (int d = 1; d < nd; d++) {
      CHECK(hipMemcpy(b, D[d].w + at, sizeof(b), hipMemcpyDeviceToHost));
      if (memcmp(a, b, sizeof(a))) { fprintf(stderr, "die %d's weights differ from die 0's at element %zu\n", d, at); return 1; }
    }
  }

  // ---- the same bits: the logits of every split against the whole's
  int bad = 0;
  std::vector<float> ref((size_t)MAXM * V), got((size_t)MAXM * V);
  for (int M = 1; M <= MAXM; M++) {
    k_gemv_bf16_m(h.w, V, E, x0, M, y, h.partial, h.st);
    CHECK(hipMemcpyAsync(ref.data(), y, (size_t)M * V * 4, hipMemcpyDeviceToHost, h.st));
    CHECK(hipStreamSynchronize(h.st));
    int want[MAXM], have[MAXM];
    verify(splits[0], M, want);
    for (size_t i = 1; i < splits.size(); i++) {
      verify(splits[i], M, have);
      int r0 = 0;
      bool same = !memcmp(want, have, (size_t)M * 4);
      for (int d = 0; d < nd; r0 += splits[i].rows[d++]) {
        const int n = splits[i].rows[d];
        if (!n) continue;
        CHECK(hipMemcpy(got.data(), D[d].y, (size_t)M * n * 4, hipMemcpyDeviceToHost));
        for (int m = 0; m < M; m++) same &= !memcmp(got.data() + (size_t)m * n, ref.data() + (size_t)m * V + r0, (size_t)n * 4);
      }
      if (r0 != V || !same) bad++, printf("DIFFERS: verify, %d tokens, %s\n", M, splits[i].name.c_str());
    }
  }
  bool usable = false;
  for (float v : ref) { if (!std::isfinite(v)) { fprintf(stderr, "a logit is not finite\n"); return 1; } usable |= v != 0; }
  if (!usable) { fprintf(stderr, "every logit is 0\n"); return 1; }
  {
    int want[B], have[B];
    for (size_t i = 0; i < splits.size(); i++) {
      reset();
      zero(y, (size_t)B * V * 4);
      draft(splits[i], i ? have : want);
      CHECK(hipMemcpy(i ? got.data() : ref.data(), y, (size_t)B * V * 4, hipMemcpyDeviceToHost));
      if (i && (memcmp(want, have, sizeof(want)) || memcmp(got.data(), ref.data(), (size_t)B * V * 4))) bad++, printf("DIFFERS: draft, %s\n", splits[i].name.c_str());
    }
    printf("ids of the draft: %d %d %d %d %d\n", want[0], want[1], want[2], want[3], want[4]);
  }
  printf("logits and ids of every split against the whole matrix: %s\n", bad ? "DIFFERENT" : "the same bytes");
  if (bad) return 1;

  // ---- the times
  struct Case { const char* name; int M; };  // M = 0: the draft's block
  const Case cases[] = {{"verify 1", 1}, {"verify 3", 3}, {"verify 4", 4}, {"verify 5", 5}, {"verify 6", 6}, {"draft, Markov too", 0}};
  constexpr int NC = 6;
  int out[MAXM];
  auto us = [](Clk::time_point a) { return std::chrono::duration<double, std::micro>(Clk::now() - a).count(); };
  auto one = [&](int nb, const Case* c, const Split* sp) {
    reset();
    const auto a = Clk::now();
    busy(nb);
    if (!c) CHECK(hipStreamSynchronize(h.st));
    else if (c->M) verify(*sp, c->M, out);
    else draft(*sp, out);
    return us(a);
  };
  for (int nb : {0, 1, 8}) {
    std::vector<double> base;
    std::vector<std::vector<double>> t(splits.size() * NC);
    for (int r = -3; r < rounds; r++) {  // three rounds of warm-up; every variant once a round
      const double b = one(nb, nullptr, nullptr);
      if (r >= 0) base.push_back(b);
      for (size_t i = 0; i < splits.size(); i++)
        for (int c = 0; c < NC; c++) {
          const double v = one(nb, &cases[c], &splits[i]);
          if (r >= 0) t[i * NC + c].push_back(v);
        }
    }
    const double b0 = nb ? median(base) : 0;
    printf("\n## the host ahead of die 0 by %.0f us; median us of %d (and what the split saves)\n%-28s", b0, rounds, "");
    for (const Case& c : cases) printf(" %18s", c.name);
    printf("\n");
    for (size_t i = 0; i < splits.size(); i++) {
      printf("%-28s", splits[i].name.c_str());
      for (int c = 0; c < NC; c++) {
        const double v = median(t[i * NC + c]) - b0, w = median(t[c]) - b0;
        if (i) printf("   %6.0f (%+6.0f)", v, w - v);
        else printf(" %18.0f", v);
      }
      printf("\n");
    }
    fflush(stdout);
  }

  // ---- where a split's time goes, by events on each die (these add a little)
  timing = true;
  printf("\n## 1/4 on each, by die: us of x in, logits, the rest (verify: greatest + copy out; draft: logits out), medians of 15\n");
  for (int M : {1, 5, 0}) {
    std::vector<double> p[4][3];
    for (int r = 0; r < 15; r++) {
      reset();
      busy(8);
      if (M) verify(splits[1], M, out);
      else draft(splits[1], out);
      for (int d = 0; d < nd; d++)
        for (int k = 0; k < 3; k++) {
          float el;
          CHECK(hipEventElapsedTime(&el, D[d].t[k], D[d].t[k + 1]));
          p[d][k].push_back(el * 1000);
        }
    }
    printf("%-10s", M ? ("verify " + std::to_string(M)).c_str() : "draft");
    for (int d = 0; d < nd; d++) printf("   die %d: %4.0f %5.0f %4.0f", d, median(p[d][0]), median(p[d][1]), median(p[d][2]));
    printf("\n");
  }
}
