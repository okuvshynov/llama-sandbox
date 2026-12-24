// The shared expert of a prompt's unit (256 tokens) on another die than die 0, its input and output
// through host memory (PCIe), step 372. Two parts:
//
//   alone   the shared expert's kernels on each die, and the copy of its output to the host and from
//           there into die 0; the output's bytes against die 0's.
//   units   the engine's pipeline for a prompt layer (rt_prefill.cpp, prompt_layer), with stand-ins of
//           the same length for the other work: die 0's front (fp8 matrix multiplies), the staged input, the
//           other dies' experts and their rows' way back (31 MB a unit), the stream's copies in and out
//           (21 MB each). The time of a unit with the shared expert on die 0, on another die, and nowhere
//           (what the best way could give).
//
// Random weights and inputs; no model.
//
//   bin-hip/bench-shared-die [units] [front ms] [experts ms] [tokens per launch of the stand-ins]
//   (60, 17.5, 12, 32: layer 10 of a 6,106-token prompt at step 369, a unit in 20.2 ms)
#include "fp8_gemv.h"
#include "kernels.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); exit(1); } } while (0)

constexpr int E = 5120, F = 2304, M = 256, KO = 8192;
constexpr size_t XB = (size_t)M * E * 4;       // a unit's input or output of the shared expert: 5.2 MB
constexpr size_t ROWS = 2 * XB;                // a die's rows: 6 pairs a token over three dies
constexpr size_t CARRY = (size_t)M * E * 4 * 4;  // the stream's four copies

using Clk = std::chrono::steady_clock;
static double ms(Clk::time_point a) { return std::chrono::duration<double, std::milli>(Clk::now() - a).count(); }

struct Mat {
  uint8_t *q, *s;
  int N, K, stride;
};
static std::mt19937 rng(1);
static Mat mat(int N, int K) {
  Mat m{nullptr, nullptr, N, K, fp8_row_stride(K)};
  const size_t nb = (size_t)N * m.stride, ns = (size_t)(N / 32) * (K / 32);
  std::vector<uint8_t> q(nb), s(ns, 120);
  for (uint8_t& c : q) c = (uint8_t)((rng() & 0x80) | (rng() % 0x60));
  CHECK(hipMalloc(&m.q, nb));
  CHECK(hipMalloc(&m.s, ns));
  CHECK(hipMemcpy(m.q, q.data(), nb, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(m.s, s.data(), ns, hipMemcpyHostToDevice));
  return m;
}
template <class T> static T* dev(size_t n) { T* p; CHECK(hipMalloc(&p, n * sizeof(T))); return p; }
template <class T> static T* host(size_t n) { T* p; CHECK(hipHostMalloc(&p, n * sizeof(T), 0)); memset(p, 0, n * sizeof(T)); return p; }

struct Die {
  int d;
  hipStream_t st;
  Mat gate, up, down, big;
  float *x, *g, *u, *act, *y, *y_big, *rows;
  uint8_t *qa, *qb, *q_big;
  float *sa, *sb, *s_big;
  hipEvent_t done[2];
};

static void shared(Die& a, const float* x, float* y) {  // rt_moe.cpp, "ffn.shared"
  fp8_quant_act(x, a.qa, a.sa, M, E, a.st);
  fp8_gemm(a.gate.q, a.gate.s, F, E, F, Fp8Act{a.qa, a.sa}, M, a.g, a.st, a.gate.stride);
  fp8_gemm(a.up.q, a.up.s, F, E, F, Fp8Act{a.qa, a.sa}, M, a.u, a.st, a.up.stride);
  k_swiglu(a.g, a.u, 10.0f, M * F, a.act, a.st);
  fp8_quant_act(a.act, a.qb, a.sb, M, F, a.st);
  fp8_gemm(a.down.q, a.down.s, E, F, E, Fp8Act{a.qb, a.sb}, M, y, a.st, a.down.stride);
}
// The stand-in in launches of PIECE tokens (256: longer launches than the engine's; it made no difference)
static int PIECE = 32;
static double big_ms = 0;  // of one launch of the stand-in
static void busy(Die& a, double want) {  // about `want` ms of compute
  for (double left = want; left > 0; left -= big_ms) {
    const int m = left >= big_ms || PIECE <= 16 ? PIECE : std::max(16, (int)(PIECE * left / big_ms) / 16 * 16);
    fp8_gemm(a.big.q, a.big.s, E, KO, E, Fp8Act{a.q_big, a.s_big}, m, a.y_big, a.st, a.big.stride);
  }
}
template <class Fn> static double timed(hipStream_t st, int reps, Fn fn) {
  std::vector<double> t;
  for (int r = 0; r < reps; r++) {
    CHECK(hipStreamSynchronize(st));
    const auto a = Clk::now();
    fn();
    CHECK(hipStreamSynchronize(st));
    t.push_back(ms(a));
  }
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

int main(int argc, char** argv) {
  const int U = argc > 1 ? atoi(argv[1]) : 60;
  const double front = argc > 2 ? atof(argv[2]) : 17.5, experts = argc > 3 ? atof(argv[3]) : 12;
  if (argc > 4) PIECE = atoi(argv[4]);
  int n_dev = 0;
  CHECK(hipGetDeviceCount(&n_dev));
  if (n_dev < 2 || n_dev > 4) { fprintf(stderr, "needs 2 to 4 GPUs, there are %d\n", n_dev); return 1; }
  std::vector<float> x0((size_t)M * E);
  std::normal_distribution<float> nd(0, 1);
  for (float& v : x0) v = nd(rng);
  std::vector<Die> D(n_dev);
  for (int d = 0; d < n_dev; d++) {
    CHECK(hipSetDevice(d));
    rng.seed(7);  // the same weights on every die
    Die& a = D[d];
    a.d = d;
    CHECK(hipStreamCreateWithFlags(&a.st, hipStreamNonBlocking));
    a.gate = mat(F, E), a.up = mat(F, E), a.down = mat(E, F), a.big = mat(E, KO);
    a.x = dev<float>((size_t)M * E), a.g = dev<float>((size_t)M * F), a.u = dev<float>((size_t)M * F), a.act = dev<float>((size_t)M * F);
    a.y = dev<float>((size_t)M * E), a.y_big = dev<float>((size_t)M * E), a.rows = dev<float>(ROWS / 4);
    a.qa = dev<uint8_t>((size_t)M * E), a.qb = dev<uint8_t>((size_t)M * F), a.q_big = dev<uint8_t>((size_t)M * KO);
    a.sa = dev<float>((size_t)M * E / 32), a.sb = dev<float>((size_t)M * F / 32), a.s_big = dev<float>((size_t)M * KO / 32);
    CHECK(hipMemcpy(a.x, x0.data(), XB, hipMemcpyHostToDevice));
    float* xb = dev<float>((size_t)M * KO);
    CHECK(hipMemsetD32(xb, 0x3f400000, (size_t)M * KO));
    fp8_quant_act(xb, a.q_big, a.s_big, M, KO, a.st);
    CHECK(hipStreamSynchronize(a.st));
    CHECK(hipFree(xb));
    for (hipEvent_t& e : a.done) CHECK(hipEventCreateWithFlags(&e, hipEventDisableTiming));
  }
  float* hy = host<float>((size_t)M * E);

  printf("## alone (medians of 15)\n%-5s %12s %14s %18s %s\n", "die", "shared ms", "output to host", "from host to die 0", "the bytes of die 0");
  std::vector<float> ref((size_t)M * E), got((size_t)M * E);
  for (Die& a : D) {
    CHECK(hipSetDevice(a.d));
    const double t = timed(a.st, 15, [&] { shared(a, a.x, a.y); });
    const double out = timed(a.st, 15, [&] { CHECK(hipMemcpyAsync(hy, a.y, XB, hipMemcpyDeviceToHost, a.st)); });
    CHECK(hipMemcpy(got.data(), a.y, XB, hipMemcpyDeviceToHost));
    if (a.d == 0) {
      ref = got;
      big_ms = timed(a.st, 15, [&] { fp8_gemm(a.big.q, a.big.s, E, KO, E, Fp8Act{a.q_big, a.s_big}, PIECE, a.y_big, a.st, a.big.stride); });
    }
    CHECK(hipSetDevice(0));
    const double in = timed(D[0].st, 15, [&] { CHECK(hipMemcpyAsync(D[0].y_big, hy, XB, hipMemcpyHostToDevice, D[0].st)); });
    printf("%-5d %12.3f %14.3f %18.3f %s\n", a.d, t, out, in, memcmp(ref.data(), got.data(), XB) ? "DIFFER" : "same");
  }
  bool finite = true, nonzero = false;
  for (float v : ref) finite &= std::isfinite(v), nonzero |= v != 0;
  if (!finite || !nonzero) { fprintf(stderr, "the output is not a usable one (finite %d, nonzero %d)\n", finite, nonzero); return 1; }

  // ---- the pipeline
  CHECK(hipSetDevice(0));
  Die& h = D[0];
  hipStream_t gather, carry_st;
  CHECK(hipStreamCreateWithFlags(&gather, hipStreamNonBlocking));
  CHECK(hipStreamCreateWithFlags(&carry_st, hipStreamNonBlocking));
  hipEvent_t staged[2], in_[2], taken[2], home_rows[2], combined[2], out_[2], left[2];
  for (hipEvent_t* p : {staged, in_, taken, home_rows, combined, out_, left})
    for (int i = 0; i < 2; i++) CHECK(hipEventCreateWithFlags(&p[i], hipEventDisableTiming));
  float *d_h = dev<float>(CARRY / 4), *d_in[2], *d_out[2];
  for (int i = 0; i < 2; i++) d_in[i] = dev<float>(CARRY / 4), d_out[i] = dev<float>(CARRY / 4);
  float* d_rows = dev<float>(ROWS / 4 * 3);
  float* d_ysh = dev<float>((size_t)M * E);
  float* sum = dev<float>((size_t)M * E);
  float *h_in = host<float>(CARRY / 4), *h_out = host<float>(CARRY / 4), *hx[2], *h_ysh[2];
  std::vector<float*> h_rows(n_dev * 2);
  for (int i = 0; i < 2; i++) hx[i] = host<float>((size_t)M * E), h_ysh[i] = host<float>((size_t)M * E);
  for (float*& p : h_rows) p = host<float>(ROWS / 4);

  // Two copy engines a die; HIP gives a stream one that is free at its first copy, and an engine
  // runs its copies in the order of issue: a unit's input to the host, issued while its front has yet to run,
  // holds up every later copy on the same engine. In the runtime the rows' copies are on the other one
  // (its traces: the rows are home 7 ms before they are needed), so here too: the main stream's first copy is a long
  // one, and the others make theirs during it. ENGINES=same: without this.
  if (!getenv("ENGINES")) {
    CHECK(hipStreamCreateWithFlags(&h.st, hipStreamNonBlocking));
    for (int i = 0; i < 10; i++) CHECK(hipMemcpyAsync(h_out, d_out[0], CARRY, hipMemcpyDeviceToHost, h.st));
    for (hipStream_t st : {gather, carry_st}) {
      CHECK(hipMemcpyAsync(d_ysh, h_ysh[0], XB, hipMemcpyHostToDevice, st));
      CHECK(hipStreamSynchronize(st));
    }
    CHECK(hipMemcpyAsync(h_in, d_in[0], XB, hipMemcpyDeviceToHost, carry_st));
    CHECK(hipStreamSynchronize(carry_st));
    CHECK(hipStreamSynchronize(h.st));
  }
  // die 0's stream by what it does: an event before each part, the elapsed times summed by name
  std::vector<std::pair<int, hipEvent_t>> marks;
  static const char* parts_of[] = {"wait: stream in", "front", "x to host", "shared", "wait: rows", "sum, out"};
  constexpr int NP = 6;
  std::vector<hipEvent_t> evs((size_t)U * 7 + 8);
  for (hipEvent_t& e : evs) CHECK(hipEventCreate(&e));
  auto mark = [&](int p) {
    hipEvent_t e = evs[marks.size()];
    CHECK(hipEventRecord(e, h.st));
    marks.push_back({p, e});
  };
  // where: 0 the shared expert on die 0; 1.. on that die; -1 nowhere; 100 on dies 1, 2, 3 in turn
  std::vector<double> split;  // of the last run
  auto run = [&](int where) {
    for (Die& a : D) {
      CHECK(hipSetDevice(a.d));
      CHECK(hipDeviceSynchronize());
    }
    CHECK(hipSetDevice(0));
    for (hipEvent_t* p : {taken, left})
      for (int i = 0; i < 2; i++) CHECK(hipEventRecord(p[i], h.st));
    auto fetch = [&](int k) {  // unit_fetch: a unit's stream in, as soon as the slot's last one is taken
      if (k >= U) return;
      const int sl = k & 1;
      CHECK(hipStreamWaitEvent(carry_st, taken[sl], 0));
      CHECK(hipMemcpyAsync(d_in[sl], h_in, CARRY, hipMemcpyHostToDevice, carry_st));
      CHECK(hipEventRecord(in_[sl], carry_st));
    };
    auto fr = [&](int k) {
      const int sl = k & 1;
      const int on = where == 100 ? 1 + k % (n_dev - 1) : where;
      CHECK(hipSetDevice(0));
      mark(0);
      CHECK(hipStreamWaitEvent(h.st, in_[sl], 0));
      mark(1);
      CHECK(hipMemcpyAsync(d_h, d_in[sl], CARRY, hipMemcpyDeviceToDevice, h.st));
      CHECK(hipEventRecord(taken[sl], h.st));
      fetch(k + 2);
      busy(h, front);
      mark(2);
      CHECK(hipMemcpyAsync(hx[sl], h.x, XB, hipMemcpyDeviceToHost, h.st));
      CHECK(hipEventRecord(staged[sl], h.st));
      mark(3);
      if (on == 0) shared(h, h.x, d_ysh);
      for (int d = 1; d < n_dev; d++) {
        Die& a = D[d];
        CHECK(hipSetDevice(d));
        CHECK(hipStreamWaitEvent(a.st, staged[sl], 0));
        CHECK(hipMemcpyAsync(a.x, hx[sl], XB, hipMemcpyHostToDevice, a.st));
        busy(a, experts);
        if (on == d) {
          shared(a, a.x, a.y);
          CHECK(hipMemcpyAsync(h_ysh[sl], a.y, XB, hipMemcpyDeviceToHost, a.st));
        }
        CHECK(hipMemcpyAsync(h_rows[d * 2 + sl], a.rows, ROWS, hipMemcpyDeviceToHost, a.st));
        CHECK(hipEventRecord(a.done[sl], a.st));
      }
      CHECK(hipSetDevice(0));
    };
    auto back = [&](int k) {
      const int sl = k & 1;
      const int on = where == 100 ? 1 + k % (n_dev - 1) : where;
      CHECK(hipEventSynchronize(staged[sl]));  // (the engine's host reads the lists here)
      if (k >= 1) CHECK(hipStreamWaitEvent(gather, combined[!sl], 0));
      for (int d = 1; d < n_dev; d++) {
        CHECK(hipStreamWaitEvent(gather, D[d].done[sl], 0));
        CHECK(hipMemcpyAsync((char*)d_rows + (d - 1) * ROWS, h_rows[d * 2 + sl], ROWS, hipMemcpyHostToDevice, gather));
        if (on == d) CHECK(hipMemcpyAsync(d_ysh, h_ysh[sl], XB, hipMemcpyHostToDevice, gather));
      }
      CHECK(hipEventRecord(home_rows[sl], gather));
      mark(4);
      CHECK(hipStreamWaitEvent(h.st, home_rows[sl], 0));
      mark(5);
      const float* parts[] = {d_rows, d_rows + (size_t)M * E, d_rows + (size_t)M * E * 2};
      k_add_parts(d_ysh, parts, 3, sum, M * E, h.st);
      CHECK(hipEventRecord(combined[sl], h.st));
      CHECK(hipStreamWaitEvent(h.st, left[sl], 0));
      CHECK(hipMemcpyAsync(d_out[sl], d_h, CARRY, hipMemcpyDeviceToDevice, h.st));
      CHECK(hipEventRecord(out_[sl], h.st));
      CHECK(hipStreamWaitEvent(carry_st, out_[sl], 0));
      CHECK(hipMemcpyAsync(h_out, d_out[sl], CARRY, hipMemcpyDeviceToHost, carry_st));
      CHECK(hipEventRecord(left[sl], carry_st));
    };
    marks.clear();
    const auto a = Clk::now();
    fetch(0), fetch(1);
    fr(0);
    for (int k = 0; k < U; k++) {
      if (k + 1 < U) fr(k + 1);
      back(k);
    }
    CHECK(hipStreamSynchronize(h.st));
    CHECK(hipStreamSynchronize(carry_st));
    const double total = ms(a) / U;
    split.assign(NP, 0);
    for (size_t i = 0; i + 1 < marks.size(); i++) {
      float el;
      CHECK(hipEventElapsedTime(&el, marks[i].second, marks[i + 1].second));
      split[marks[i].first] += el / U;
    }
    return total;
  };
  const double tf = timed(h.st, 5, [&] { busy(h, front); }), te = timed(h.st, 5, [&] { busy(h, experts); });
  printf("\nthe stand-ins really take: front %.2f ms, experts %.2f ms; a launch %.2f ms\n", tf, te, big_ms);
  printf("\n## units: %d of them, a front of %.1f ms and %.1f ms of experts a die; ms per unit, four rounds in turn\n", U, front, experts);
  struct V { const char* name; int where; };
  std::vector<V> vs = {{"on die 0 (today)", 0}};
  static const char* names[] = {"", "on die 1", "on die 2", "on die 3"};
  for (int d = 1; d < n_dev; d++) vs.push_back({names[d], d});
  vs.push_back({"on the others in turn", 100});
  vs.push_back({"nowhere (the bound)", -1});
  std::vector<std::vector<double>> t(vs.size());
  run(0);  // warm-up
  for (int r = 0; r < 4; r++)
    for (size_t i = 0; i < vs.size(); i++) {
      t[i].push_back(run(vs[i].where));
      if (r) continue;
      printf("%-24s", vs[i].name);
      for (int p = 0; p < NP; p++) printf(" | %s %.2f", parts_of[p], split[p]);
      printf("\n");
    }
  printf("\n");
  double base = 0;
  for (size_t i = 0; i < vs.size(); i++) {
    double mean = 0;
    for (double v : t[i]) mean += v / t[i].size();
    if (i == 0) base = mean;
    printf("%-24s", vs[i].name);
    for (double v : t[i]) printf(" %7.3f", v);
    printf("   mean %7.3f  %+6.2f%%\n", mean, (mean / base - 1) * 100);
  }
}
