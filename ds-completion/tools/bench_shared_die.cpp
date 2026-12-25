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
// And the attention's output (attn_output_a, attn_output_b) on the other dies (step 378), in the order of the
// engine since step 372: `attn_out` below.
//
//   bin-hip/bench-shared-die out FILE [front ms] [ms after the output] [rounds]     (17.0, 1.95, 3: the trace of the experts' file)
//   FILE: a line per unit, ms of experts on dies 1, 2, 3 (results/prefill/1225-attn-out/experts.txt)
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
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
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
// Host to device, not by hipMemcpy: its copies are on the die's default stream, which then keeps one of the two copy engines
// (step 376), and on die 0 the rows' copies home then wait behind x's, so for a whole front. A stream that is destroyed gives its engine back.
static void put(void* dst, const void* src, size_t bytes) {
  hipStream_t st;
  CHECK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
  CHECK(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, st));
  CHECK(hipStreamSynchronize(st));
  CHECK(hipStreamDestroy(st));
}
static Mat mat(int N, int K) {
  Mat m{nullptr, nullptr, N, K, fp8_row_stride(K)};
  const size_t nb = (size_t)N * m.stride, ns = (size_t)(N / 32) * (K / 32);
  std::vector<uint8_t> q(nb), s(ns, 120);
  for (uint8_t& c : q) c = (uint8_t)((rng() & 0x80) | (rng() % 0x60));
  CHECK(hipMalloc(&m.q, nb));
  CHECK(hipMalloc(&m.s, ns));
  put(m.q, q.data(), nb);
  put(m.s, s.data(), ns);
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

// ------------------------------------------------------------------ the attention's output on the other dies

constexpr int KO_ALL = 32768, GROUPS = 8, OA = 8192;  // o: 64 heads x 512; attn_output_a: 8 groups of 4096 -> 1024; b: 8192 -> 5120
constexpr size_t OQ = KO_ALL, OS = KO_ALL / 32 * 4;   // a token's o as codes and scales: 32 KB + 4 KB

struct OutDie {
  Mat a, b;
  uint8_t *q, *q2;  // o's codes [M][KO_ALL], oa's
  float *s, *s2, *oa, *y;
  hipStream_t beside;  // a stream beside the experts', made for each run
  hipEvent_t done[2];
};
// m tokens' output from o's codes; rt_attn.cpp, "attn.out", after its first quant
static void out_work(OutDie& o, const uint8_t* q, const float* s, int m, float* y, hipStream_t st) {
  fp8_gemm(o.a.q, o.a.s, OA, KO_ALL / GROUPS, OA / GROUPS, Fp8Act{q, s}, m, o.oa, st, o.a.stride);
  fp8_quant_act(o.oa, o.q2, o.s2, m, OA, st);
  fp8_gemm(o.b.q, o.b.s, E, OA, E, Fp8Act{o.q2, o.s2}, m, y, st, o.b.stride);
}

// A unit's cycle on die 0, as a trace of a long prompt has it: front(k + 1) = [the stream in] [before: hc, q, kv, the core] [the output]
// [after: hc, router] [x to the host], then back(k) = [k's rows home] [sum] [the stream out]. The other dies start k's
// experts when its x is staged. With the output away: die 0 makes o's codes, each die takes its tokens' (and has both matrices), and
// their rows come home on the gather stream, before k's experts' rows. The question is whether the dies answer in time:
// they are still at the experts of unit k when unit k + 1 has its o.
static int attn_out(std::vector<Die>& D, int argc, char** argv) {
  if (argc < 3 || D.size() != 4) { fprintf(stderr, "bench-shared-die out FILE [front ms] [ms after the output] [rounds], with 4 GPUs\n"); return 2; }
  std::vector<std::vector<double>> ex;  // [unit][die - 1]
  std::ifstream f(argv[2]);
  for (std::string l; std::getline(f, l);) {
    if (l.empty() || l[0] == '#') continue;
    std::istringstream is(l);
    std::vector<double> v(3);
    if (!(is >> v[0] >> v[1] >> v[2])) { fprintf(stderr, "%s: not three numbers: %s\n", argv[2], l.c_str()); return 1; }
    ex.push_back(v);
  }
  const int U = (int)ex.size();
  if (U < 10) { fprintf(stderr, "%s: %d units\n", argv[2], U); return 1; }
  const double want = argc > 3 ? atof(argv[3]) : 17.0, after = argc > 4 ? atof(argv[4]) : 1.95;
  const int rounds = argc > 5 ? atoi(argv[5]) : 3;

  Die& h = D[0];
  std::vector<OutDie> O(4);
  for (int d = 0; d < 4; d++) {
    CHECK(hipSetDevice(d));
    rng.seed(11);
    OutDie& o = O[d];
    o.a = mat(OA, KO_ALL / GROUPS), o.b = mat(E, OA);
    o.q = dev<uint8_t>(M * OQ), o.s = dev<float>(M * OS / 4), o.q2 = dev<uint8_t>((size_t)M * OA), o.s2 = dev<float>((size_t)M * OA / 32);
    o.oa = dev<float>((size_t)M * OA), o.y = dev<float>((size_t)M * E);
    for (hipEvent_t& e : o.done) CHECK(hipEventCreateWithFlags(&e, hipEventDisableTiming));
  }
  CHECK(hipSetDevice(0));
  hipStream_t gather, carry_st;
  CHECK(hipStreamCreateWithFlags(&gather, hipStreamNonBlocking));
  CHECK(hipStreamCreateWithFlags(&carry_st, hipStreamNonBlocking));
  hipEvent_t staged[2], in_[2], taken[2], home_rows[2], combined[2], out_[2], left[2], o_out[2], o_home[2];
  for (hipEvent_t* p : {staged, in_, taken, home_rows, combined, out_, left, o_out, o_home})
    for (int i = 0; i < 2; i++) CHECK(hipEventCreateWithFlags(&p[i], hipEventDisableTiming));
  float *d_o = dev<float>((size_t)M * KO_ALL), *d_out = dev<float>((size_t)M * E);
  float *d_h = dev<float>(CARRY / 4), *d_in[2], *d_left[2], *hx[2], *h_oy[2], *h_os[2];
  uint8_t* h_oq[2];
  std::vector<float*> h_rows(8);
  for (int i = 0; i < 2; i++) {
    d_in[i] = dev<float>(CARRY / 4), d_left[i] = dev<float>(CARRY / 4), hx[i] = host<float>((size_t)M * E);
    h_oq[i] = host<uint8_t>(M * OQ), h_os[i] = host<float>(M * OS / 4), h_oy[i] = host<float>((size_t)M * E);
  }
  for (float*& p : h_rows) p = host<float>(ROWS / 4);
  float *d_rows = dev<float>(ROWS / 4 * 3), *ysh = dev<float>((size_t)M * E), *sum = dev<float>((size_t)M * E);
  float *h_in = host<float>(CARRY / 4), *h_left = host<float>(CARRY / 4);
  {
    std::vector<float> v((size_t)M * KO_ALL);
    std::normal_distribution<float> nd(0, 1);
    for (float& x : v) x = nd(rng);
    put(d_o, v.data(), v.size() * 4);
  }
  // which stream has which copy engine (the comment in main): die 0's main stream first, during a long copy the others
  for (int i = 0; i < 10; i++) CHECK(hipMemcpyAsync(h_left, d_left[0], CARRY, hipMemcpyDeviceToHost, h.st));
  for (hipStream_t st : {gather, carry_st}) {
    CHECK(hipMemcpyAsync(ysh, hx[0], XB, hipMemcpyHostToDevice, st));
    CHECK(hipStreamSynchronize(st));
  }
  CHECK(hipMemcpyAsync(h_in, d_in[0], XB, hipMemcpyDeviceToHost, carry_st));
  CHECK(hipStreamSynchronize(carry_st));
  CHECK(hipStreamSynchronize(h.st));
  for (int d = 1; d < 4; d++) {  // the experts' stream, as setup_shared_away does
    CHECK(hipSetDevice(d));
    CHECK(hipMemcpyAsync(D[d].x, hx[0], XB, hipMemcpyHostToDevice, D[d].st));
    CHECK(hipStreamSynchronize(D[d].st));
  }

  // ---- alone: the time by tokens, and the same bytes whoever computes them
  CHECK(hipSetDevice(0));
  fp8_quant_act(d_o, O[0].q, O[0].s, M, KO_ALL, h.st);
  CHECK(hipStreamSynchronize(h.st));
  std::vector<uint8_t> cq(M * OQ);
  std::vector<float> cs(M * OS / 4), ref((size_t)M * E), got((size_t)M * E);
  CHECK(hipMemcpyAsync(cq.data(), O[0].q, cq.size(), hipMemcpyDeviceToHost, h.st));
  CHECK(hipStreamSynchronize(h.st));
  CHECK(hipMemcpyAsync(cs.data(), O[0].s, cs.size() * 4, hipMemcpyDeviceToHost, h.st));
  CHECK(hipStreamSynchronize(h.st));
  out_work(O[0], O[0].q, O[0].s, M, O[0].y, h.st);
  CHECK(hipStreamSynchronize(h.st));
  CHECK(hipMemcpyAsync(ref.data(), O[0].y, XB, hipMemcpyDeviceToHost, h.st));
  CHECK(hipStreamSynchronize(h.st));
  bool usable = false;
  for (float v : ref) { if (!std::isfinite(v)) { fprintf(stderr, "the output is not finite\n"); return 1; } usable |= v != 0; }
  if (!usable) { fprintf(stderr, "the output is all 0\n"); return 1; }
  printf("## alone (medians of 15)\no's codes on die 0 %.3f ms; the output for 256 / 96 / 80 / 64 / 48 tokens",
         timed(h.st, 15, [&] { fp8_quant_act(d_o, O[0].q, O[0].s, M, KO_ALL, h.st); }));
  for (int m : {256, 96, 80, 64, 48}) printf(" %.3f", timed(h.st, 15, [&] { out_work(O[0], O[0].q, O[0].s, m, O[0].y, h.st); }));
  printf(" ms\n");
  for (int d = 1; d < 4; d++) {
    CHECK(hipSetDevice(d));
    const int t0 = 80 * (d - 1), m = d == 3 ? 96 : 80;
    put(O[d].q, cq.data() + t0 * OQ, m * OQ);
    put(O[d].s, cs.data() + t0 * OS / 4, m * OS);
    CHECK(hipDeviceSynchronize());
    out_work(O[d], O[d].q, O[d].s, m, O[d].y, D[d].st);
    CHECK(hipStreamSynchronize(D[d].st));
    CHECK(hipMemcpyAsync(got.data() + (size_t)t0 * E, O[d].y, (size_t)m * E * 4, hipMemcpyDeviceToHost, D[d].st));
    CHECK(hipStreamSynchronize(D[d].st));
  }
  const bool same = !memcmp(got.data(), ref.data(), XB);
  printf("80 / 80 / 96 tokens on dies 1, 2, 3 against 256 on die 0: %s\n", same ? "the same bytes" : "DIFFERENT");
  if (!same) return 1;
  CHECK(hipSetDevice(0));
  big_ms = timed(h.st, 15, [&] { fp8_gemm(h.big.q, h.big.s, E, KO, E, Fp8Act{h.q_big, h.s_big}, PIECE, h.y_big, h.st, h.big.stride); });

  // ---- the pipeline
  enum How { home, on_experts, on_own, on_high, nowhere };
  struct V { const char* name; How how; int n[4]; };  // n: tokens by die
  const std::vector<V> vs = {{"on die 0 (today)", home, {256, 0, 0, 0}},
                             {"dies 1-3, on the experts' stream", on_experts, {0, 80, 80, 96}},
                             {"dies 1-3, a stream beside it", on_own, {0, 80, 80, 96}},
                             {"64 tokens on die 0, first", on_high, {64, 64, 64, 64}},
                             {"88 tokens on die 0, beside it", on_own, {88, 56, 56, 56}},
                             {"112 tokens on die 0, beside it", on_own, {112, 48, 48, 48}},
                             {"136 tokens on die 0, beside it", on_own, {136, 40, 40, 40}},
                             {"112 on die 0, experts' stream", on_experts, {112, 48, 48, 48}},
                             {"nowhere (the bound)", nowhere, {0, 0, 0, 0}}};
  static const char* parts_of[] = {"stream in", "before", "output", "wait: output", "after", "x out", "wait: rows", "sum, out"};
  constexpr int NP = 8;
  std::vector<hipEvent_t> evs((size_t)U * 9 + 9);
  for (hipEvent_t& e : evs) CHECK(hipEventCreate(&e));
  std::vector<int> marks;
  std::vector<double> split(NP);
  double before = want - after - 5.5;  // set below, so that today's front, without its waits, takes `want`
  // A run is 2 s of full load. One after another they brought die 0 to 101 C after a minute, and dies 0 and 1 to 1000 MHz until the
  // clock was set again: a rest before each, and the clock read after each.
  bool slowed = false;
  auto clock_mhz = [&](int d) {
    char bus[32];
    CHECK(hipDeviceGetPCIBusId(bus, sizeof bus, d));
    std::ifstream c(std::string("/sys/bus/pci/devices/") + bus + "/pp_dpm_sclk");
    for (std::string l; std::getline(c, l);)
      if (l.find('*') != std::string::npos) return atoi(l.c_str() + l.find(':') + 1);
    return 0;
  };
  int mhz[4];
  for (int d = 0; d < 4; d++) mhz[d] = clock_mhz(d);
  printf("\nclocks at the start: %d %d %d %d MHz\n", mhz[0], mhz[1], mhz[2], mhz[3]);
  auto run = [&](const V& v) {
    std::this_thread::sleep_for(std::chrono::seconds(4));
    for (int d = 0; d < 4; d++) { CHECK(hipSetDevice(d)); CHECK(hipDeviceSynchronize()); }
    CHECK(hipSetDevice(0));
    marks.clear();
    const bool beside = v.how == on_own || v.how == on_high;
    for (int d = 1; d < 4 && beside; d++) {
      CHECK(hipSetDevice(d));
      int low = 0, top = 0;
      CHECK(hipDeviceGetStreamPriorityRange(&low, &top));
      CHECK(hipStreamCreateWithPriority(&O[d].beside, hipStreamNonBlocking, v.how == on_high ? top : 0));
      CHECK(hipMemcpyAsync(O[d].q, h_oq[0], OQ, hipMemcpyHostToDevice, O[d].beside));  // the die's other copy engine is its own
      CHECK(hipStreamSynchronize(O[d].beside));
    }
    CHECK(hipSetDevice(0));
    auto mark = [&](int p) { CHECK(hipEventRecord(evs[marks.size()], h.st)); marks.push_back(p); };
    for (hipEvent_t* p : {taken, left}) for (int i = 0; i < 2; i++) CHECK(hipEventRecord(p[i], h.st));
    auto fetch = [&](int k) {
      if (k >= U) return;
      const int sl = k & 1;
      CHECK(hipStreamWaitEvent(carry_st, taken[sl], 0));
      CHECK(hipMemcpyAsync(d_in[sl], h_in, CARRY, hipMemcpyHostToDevice, carry_st));
      CHECK(hipEventRecord(in_[sl], carry_st));
    };
    auto output = [&](int sl) {
      if (v.how == nowhere) return;
      OutDie& o0 = O[0];
      fp8_quant_act(d_o, o0.q, o0.s, M, KO_ALL, h.st);
      if (v.how == home) { out_work(o0, o0.q, o0.s, M, d_out, h.st); return; }
      const int n0 = v.n[0];
      CHECK(hipMemcpyAsync(h_oq[sl] + n0 * OQ, o0.q + n0 * OQ, (M - n0) * OQ, hipMemcpyDeviceToHost, h.st));
      CHECK(hipMemcpyAsync((char*)h_os[sl] + n0 * OS, (char*)o0.s + n0 * OS, (M - n0) * OS, hipMemcpyDeviceToHost, h.st));
      CHECK(hipEventRecord(o_out[sl], h.st));
      if (n0) out_work(o0, o0.q, o0.s, n0, d_out, h.st);
      for (int d = 1, t0 = n0; d < 4; t0 += v.n[d++]) {
        const int m = v.n[d];
        OutDie& o = O[d];
        hipStream_t st = v.how == on_experts ? D[d].st : o.beside;
        CHECK(hipSetDevice(d));
        CHECK(hipStreamWaitEvent(st, o_out[sl], 0));
        CHECK(hipMemcpyAsync(o.q, h_oq[sl] + t0 * OQ, m * OQ, hipMemcpyHostToDevice, st));
        CHECK(hipMemcpyAsync(o.s, (char*)h_os[sl] + t0 * OS, m * OS, hipMemcpyHostToDevice, st));
        out_work(o, o.q, o.s, m, o.y, st);
        CHECK(hipMemcpyAsync(h_oy[sl] + (size_t)t0 * E, o.y, (size_t)m * E * 4, hipMemcpyDeviceToHost, st));
        CHECK(hipEventRecord(o.done[sl], st));
        CHECK(hipSetDevice(0));
        CHECK(hipStreamWaitEvent(gather, o.done[sl], 0));
        CHECK(hipMemcpyAsync(d_out + (size_t)t0 * E, h_oy[sl] + (size_t)t0 * E, (size_t)m * E * 4, hipMemcpyHostToDevice, gather));
      }
      CHECK(hipEventRecord(o_home[sl], gather));
      mark(3);
      CHECK(hipStreamWaitEvent(h.st, o_home[sl], 0));
    };
    auto front = [&](int k) {
      const int sl = k & 1;
      mark(0);
      CHECK(hipStreamWaitEvent(h.st, in_[sl], 0));
      CHECK(hipMemcpyAsync(d_h, d_in[sl], CARRY, hipMemcpyDeviceToDevice, h.st));
      CHECK(hipEventRecord(taken[sl], h.st));
      fetch(k + 2);
      mark(1);
      busy(h, before);
      mark(2);
      output(sl);
      mark(4);
      busy(h, after);
      mark(5);
      CHECK(hipMemcpyAsync(hx[sl], h.x, XB, hipMemcpyDeviceToHost, h.st));
      CHECK(hipEventRecord(staged[sl], h.st));
      for (int d = 1; d < 4; d++) {
        Die& a = D[d];
        CHECK(hipSetDevice(d));
        CHECK(hipStreamWaitEvent(a.st, staged[sl], 0));
        CHECK(hipMemcpyAsync(a.x, hx[sl], XB, hipMemcpyHostToDevice, a.st));
        busy(a, ex[k][d - 1]);
        CHECK(hipMemcpyAsync(h_rows[d * 2 + sl], a.rows, ROWS, hipMemcpyDeviceToHost, a.st));
        CHECK(hipEventRecord(a.done[sl], a.st));
      }
      CHECK(hipSetDevice(0));
    };
    auto back = [&](int k) {
      const int sl = k & 1;
      CHECK(hipEventSynchronize(staged[sl]));  // (the engine's host reads the lists here)
      if (k >= 1) CHECK(hipStreamWaitEvent(gather, combined[!sl], 0));
      for (int d = 1; d < 4; d++) {
        CHECK(hipStreamWaitEvent(gather, D[d].done[sl], 0));
        CHECK(hipMemcpyAsync((char*)d_rows + (d - 1) * ROWS, h_rows[d * 2 + sl], ROWS, hipMemcpyHostToDevice, gather));
      }
      CHECK(hipEventRecord(home_rows[sl], gather));
      mark(6);
      CHECK(hipStreamWaitEvent(h.st, home_rows[sl], 0));
      mark(7);
      const float* parts[] = {d_rows, d_rows + (size_t)M * E, d_rows + (size_t)M * E * 2};
      k_add_parts(ysh, parts, 3, sum, M * E, h.st);
      CHECK(hipEventRecord(combined[sl], h.st));
      CHECK(hipStreamWaitEvent(h.st, left[sl], 0));
      CHECK(hipMemcpyAsync(d_left[sl], d_h, CARRY, hipMemcpyDeviceToDevice, h.st));
      CHECK(hipEventRecord(out_[sl], h.st));
      CHECK(hipStreamWaitEvent(carry_st, out_[sl], 0));
      CHECK(hipMemcpyAsync(h_left, d_left[sl], CARRY, hipMemcpyDeviceToHost, carry_st));
      CHECK(hipEventRecord(left[sl], carry_st));
    };
    const auto a = Clk::now();
    fetch(0), fetch(1);
    front(0);
    for (int k = 0; k < U; k++) {
      if (k + 1 < U) front(k + 1);
      back(k);
    }
    CHECK(hipStreamSynchronize(h.st));
    CHECK(hipStreamSynchronize(carry_st));
    const double total = ms(a) / U;
    for (int d = 1; d < 4 && beside; d++) CHECK(hipStreamDestroy(O[d].beside));
    for (int d = 0; d < 4; d++) slowed |= clock_mhz(d) < mhz[d] * 9 / 10;
    split.assign(NP, 0);
    for (size_t i = 0; i + 1 < marks.size(); i++) {
      float el;
      CHECK(hipEventElapsedTime(&el, evs[i], evs[i + 1]));
      split[marks[i]] += el / U;
    }
    return total;
  };
  run(vs[0]);
  for (int i = 0; i < 3; i++) {  // (the copies slow the stand-in, so by trying; not by the unit's time, which the experts may set)
    run(vs[0]);
    before += want - (split[0] + split[1] + split[2] + split[4] + split[5]);
  }
  printf("\n## units: %d, today's front set to %.2f ms: %.2f ms before the output, %.2f after it; experts by die from %s\n", U, want, before, after, argv[2]);
  std::vector<std::vector<double>> t(vs.size());
  std::vector<std::vector<double>> parts(vs.size());
  for (int r = 0; r < rounds; r++)
    for (size_t i = 0; i < vs.size(); i++) {
      t[i].push_back(run(vs[i]));
      if (!r) parts[i] = split;
    }
  printf("ms of die 0 per unit, round 1:\n");
  for (size_t i = 0; i < vs.size(); i++) {
    printf("%-36s", vs[i].name);
    for (int p = 0; p < NP; p++) printf(" | %s %.2f", parts_of[p], parts[i][p]);
    printf("\n");
  }
  printf("\nms per unit, the rounds in turn:\n");
  double base = 0;
  for (size_t i = 0; i < vs.size(); i++) {
    double mean = 0;
    for (double v : t[i]) mean += v / (double)t[i].size();
    if (!i) base = mean;
    printf("%-36s", vs[i].name);
    for (double v : t[i]) printf(" %7.3f", v);
    printf("   mean %7.3f  %+6.2f%%\n", mean, (mean / base - 1) * 100);
  }
  if (slowed) { printf("A CLOCK FELL DURING THE RUNS: not a measurement\n"); return 1; }
  return 0;
}

int main(int argc, char** argv) {
  const bool out_part = argc > 1 && !strcmp(argv[1], "out");
  const int U = argc > 1 && !out_part ? atoi(argv[1]) : 60;
  const double front = argc > 2 && !out_part ? atof(argv[2]) : 17.5, experts = argc > 3 && !out_part ? atof(argv[3]) : 12;
  if (argc > 4 && !out_part) PIECE = atoi(argv[4]);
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
    put(a.x, x0.data(), XB);
    float* xb = dev<float>((size_t)M * KO);
    CHECK(hipMemsetD32(xb, 0x3f400000, (size_t)M * KO));
    fp8_quant_act(xb, a.q_big, a.s_big, M, KO, a.st);
    CHECK(hipStreamSynchronize(a.st));
    CHECK(hipFree(xb));
    for (hipEvent_t& e : a.done) CHECK(hipEventCreateWithFlags(&e, hipEventDisableTiming));
  }
  if (out_part) return attn_out(D, argc, argv);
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
