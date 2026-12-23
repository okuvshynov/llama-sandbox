// bench-fp4-decode: what the CPU's expert kernel costs per weight once memory is out of the way
// (README step 78). Each thread works on its own 64 rows (K = 5120, the gate / up shape: ~174 KB,
// resident in its L2), over and over, so every variant is a compute ceiling:
//   canon      canon_dot_rows, today's canonical kernel (mxfp4 rows of 17-byte blocks, one token)
//   fast       the old fast kernel's dot_rows<4> (cpu_moe.cpp had it until badbccd: fp32 products, lane order)
//   decode17   the canonical kernel's decode alone, today's layout: two 17-byte blocks -> 64 int8
//              (2 w + 12) per register (loads, broadcast, insert, shift, and, pshufb)
//   decode64   decode alone in a CPU layout: a row's codes contiguous (64-byte aligned), scales
//              apart; one 64-byte load -> 128 int8 (and, shift, and, two pshufb)
//   arith      the canonical arithmetic alone: 3 vpdpbusd + 2 shifts per 64 weights, the
//              transpose-reduce and the scaling per 16 blocks, weights from a register (no loads)
// Reports G weights/s per core and per clock (the clock measured with a chain of dependent adds),
// at 1 and at 16 threads, and what that rate would make one expert (35.4M weights) on 16 threads.
//   bin/bench-fp4-decode [threads] [K]   (K: 5120, gate / up rows; 2304, down rows)
//   bin/bench-fp4-decode act   canon_act_blocks (AVX-512) against canon_act_blocks_ref byte for byte on
//     mixed inputs (README step 80), and both timed on one thread for 160 and 72 blocks
//   bin/bench-fp4-decode sched [gap_us]   a one-token call's two phases under task schedulers (README step 82):
//     OpenMP dynamic (the runtime's), static, and claim-ahead (an atomic counter; a thread claims its next
//     task when it starts one and prefetches that task's first 0 / 16 / 32 KB or all of it into L2), guided, and
//     dynamic with chunks of 2, 3, 5 tasks; SCHEDS=a,b,... picks some
//   bin/bench-fp4-decode layout [gap_us]   the canonical kernel on a CPU layout (README step 83): each row's
//     codes contiguous (byte j of a 64-byte group: element j low, j + 64 high; = two registers of two blocks
//     in natural order) and the scales in their own array; bits against canon_dot_rows, compute in L2,
//     and a whole call (dynamic chunks of 2) cold and warm after the gap, both layouts
//   bin/bench-fp4-decode call [threads]   a whole one-token call as forward_batch runs it: gate +
//     up in 32-row tasks, then down in 32-row tasks (canon_dot_rows), on whole experts in today's
//     layout; warm (the same expert every call: L2 + L3) and cold (24 experts in turn, 450 MB:
//     DRAM); the dynamic schedule (the runtime's) and static (contiguous rows per thread).
//     bin/bench-fp4-decode call 16 4k: the experts on 4 KB pages (the model's mapping), else 2 MB
//     bin/bench-fp4-decode call 16 2m 1500: an idle gap of 1500 us before every call (the runtime's GPU
//     bin/bench-fp4-decode call 16 2m 0 once|rewrite|copy N: only the dynamic warm case, N calls, with the
//     activations written once (as above), rewritten by the team every call (as forward_batch does),
//     or rewritten and then copied by each thread into its own buffer, or rewritten by one thread only
//     (single: no two writers share a line), or rewritten by the team in 16-block chunks of the
//     64-byte aligned arrays (aligned16: every thread whole lines of its own) (README step 79: under perf stat),
//     or rewritten by one worker, not the master (worker: its core spun through the gap; README step 81)
//     part; -1500: the master spins through it instead of sleeping); 'late' is when the last thread entered the call's parallel region, after the call began
#include "canon_dot.h"

#include <immintrin.h>
#include <omp.h>

#include <atomic>
#include <chrono>
#include <sys/mman.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
constexpr int QB = 32, BLK = 17, ROWS = 64;
int K = 5120, NB = 5120 / 32;  // the row length: 5120 (gate, up) or 2304 (down)
constexpr double kExpertWeights = 3.0 * 2304 * 5120;  // gate + up + down
volatile uint64_t g_sink;

// GHz of the calling thread: 2^28 dependent 1-cycle adds
double measure_ghz() {
  uint64_t x = 0;
  const auto t0 = Clock::now();
  for (int i = 0; i < (1 << 28); i++) asm volatile("add $1, %0" : "+r"(x));
  const double s = std::chrono::duration<double>(Clock::now() - t0).count();
  g_sink = x;
  return (1 << 28) / s / 1e9;
}

// ---- fast: the old cpu_moe.cpp's dot_rows<4>, unchanged (without its prefetch: the rows are in L2)
const float kScaleV[2] = {1.0f, 0.5f};
inline void fast_rows4(const uint8_t* rows, size_t row_bytes, int nb, const float* x, float* out) {
  const __m512 lut = _mm512_setr_ps(0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f,
                                    -4.0f, -6.0f);
  const __m512i sh_lo = _mm512_setr_epi32(0, 0, 0, 0, 8, 8, 8, 8, 16, 16, 16, 16, 24, 24, 24, 24);
  const __m512i sh_hi = _mm512_add_epi32(sh_lo, _mm512_set1_epi32(4));
  __m512 acc[4];
  for (int i = 0; i < 4; i++) acc[i] = _mm512_setzero_ps();
  for (int b = 0; b < nb; b++) {
    const __m512 xl = _mm512_loadu_ps(x + b * QB), xh = _mm512_loadu_ps(x + b * QB + 16);
#pragma GCC unroll 4
    for (int i = 0; i < 4; i++) {
      const uint8_t* blk = rows + i * row_bytes + (size_t)b * BLK;
      const __m512i q = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*)(blk + 1)));
      const __m512 wl = _mm512_permutexvar_ps(_mm512_srlv_epi32(q, sh_lo), lut);
      const __m512 wh = _mm512_permutexvar_ps(_mm512_srlv_epi32(q, sh_hi), lut);
      const __m512 t = _mm512_fmadd_ps(wh, xh, _mm512_mul_ps(wl, xl));
      acc[i] = _mm512_fmadd_ps(t, _mm512_set1_ps(kScaleV[blk[0] & 1]), acc[i]);
    }
  }
  for (int i = 0; i < 4; i++) out[i] = _mm512_reduce_add_ps(acc[i]);
}

// ---- decode17: two blocks of today's layout per register, as canon_dot.cpp decodes them
uint64_t decode17(const uint8_t* rows, int nrows) {
  const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0));
  const __m512i sh = _mm512_setr_epi64(0, 0, 4, 4, 0, 0, 4, 4), low4 = _mm512_set1_epi8(0x0F);
  __m512i acc0 = _mm512_setzero_si512(), acc1 = _mm512_setzero_si512();
  for (int r = 0; r < nrows; r++) {
    const uint8_t* row = rows + (size_t)r * NB * BLK;
    for (int b = 0; b < NB; b += 2) {
      const __m128i c0 = _mm_loadu_si128((const __m128i*)(row + (size_t)b * BLK + 1));
      const __m128i c1 = _mm_loadu_si128((const __m128i*)(row + (size_t)(b + 1) * BLK + 1));
      const __m512i v = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_broadcastsi128_si256(c0)), _mm256_broadcastsi128_si256(c1), 1);
      const __m512i w = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srlv_epi64(v, sh), low4));
      if (b & 2) acc1 = _mm512_add_epi8(acc1, w); else acc0 = _mm512_add_epi8(acc0, w);
    }
  }
  return (uint64_t)_mm512_reduce_add_epi64(_mm512_add_epi8(acc0, acc1));
}

// ---- decode64: a CPU layout, a row's 2560 code bytes contiguous; byte j of a 64-byte group holds
// element j in its low nibble and element j + 64 in its high one
uint64_t decode64(const uint8_t* codes, int nrows) {
  const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0));
  const __m512i low4 = _mm512_set1_epi8(0x0F);
  __m512i acc0 = _mm512_setzero_si512(), acc1 = _mm512_setzero_si512();
  for (int r = 0; r < nrows; r++) {
    const uint8_t* row = codes + (size_t)r * K / 2;
    for (int g = 0; g < K / 128; g++) {
      const __m512i v = _mm512_load_si512(row + (size_t)g * 64);
      acc0 = _mm512_add_epi8(acc0, _mm512_shuffle_epi8(lut, _mm512_and_si512(v, low4)));
      acc1 = _mm512_add_epi8(acc1, _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(v, 4), low4)));
    }
  }
  return (uint64_t)_mm512_reduce_add_epi64(_mm512_add_epi8(acc0, acc1));
}

// ---- arith: the canonical kernel's arithmetic for R = 4 rows with no weight loads: the weights
// are a register stepped by one add per 64 (so the compiler cannot hoist the products)
inline __m512i reduce8(const __m512i* T) {
  __m512i U[4], V[2];
  for (int k = 0; k < 4; k++)
    U[k] = _mm512_add_epi32(_mm512_unpacklo_epi32(T[2 * k], T[2 * k + 1]), _mm512_unpackhi_epi32(T[2 * k], T[2 * k + 1]));
  for (int k = 0; k < 2; k++)
    V[k] = _mm512_add_epi32(_mm512_unpacklo_epi64(U[2 * k], U[2 * k + 1]), _mm512_unpackhi_epi64(U[2 * k], U[2 * k + 1]));
  return _mm512_add_epi32(_mm512_shuffle_i32x4(V[0], V[1], _MM_SHUFFLE(2, 0, 2, 0)), _mm512_shuffle_i32x4(V[0], V[1], _MM_SHUFFLE(3, 1, 3, 1)));
}
float arith4(const int8_t* d0, const int8_t* d1, const int8_t* d2, int nrows) {
  __m512 tot = _mm512_setzero_ps();
  const __m512 c = _mm512_set1_ps(0x1p-20f);
  for (int r = 0; r < nrows; r += 4) {
    __m512 acc[4];
    __m512i w = _mm512_set1_epi8((char)(13 + r));
    for (int i = 0; i < 4; i++) acc[i] = _mm512_setzero_ps();
    for (int b0 = 0; b0 < NB; b0 += 16) {
      __m512i T[4][8];
      const int nk = NB - b0 >= 16 ? 8 : (NB - b0) / 2;  // down: 72 blocks, the last group half full
      for (int k = 0; k < 8; k++) {
        if (k >= nk) { for (int i = 0; i < 4; i++) T[i][k] = _mm512_setzero_si512(); continue; }
        const size_t off = (size_t)(b0 + 2 * k) * QB;
        const __m512i x2 = _mm512_loadu_si512(d2 + off), x1 = _mm512_loadu_si512(d1 + off), x0 = _mm512_loadu_si512(d0 + off);
        for (int i = 0; i < 4; i++) {
          w = _mm512_add_epi8(w, _mm512_set1_epi8(1));
          __m512i t = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, x2);
          t = _mm512_dpbusd_epi32(_mm512_slli_epi32(t, 7), w, x1);
          T[i][k] = _mm512_dpbusd_epi32(_mm512_slli_epi32(t, 7), w, x0);
        }
      }
      for (int i = 0; i < 4; i++)
        acc[i] = _mm512_add_ps(acc[i], _mm512_mul_ps(_mm512_cvtepi32_ps(reduce8(T[i])), c));
    }
    for (int i = 0; i < 4; i++) tot = _mm512_add_ps(tot, acc[i]);
  }
  return _mm512_reduce_add_ps(tot);
}

}  // namespace

int call_main(int T, bool small_pages, int gap_us, int act, int calls);
int act_main();
int sched_main(int gap_us);
int layout_main(int gap_us);
int main(int argc, char** argv) {
  if (argc > 1 && !strcmp(argv[1], "act")) return act_main();
  if (argc > 1 && !strcmp(argv[1], "sched")) return sched_main(argc > 2 ? atoi(argv[2]) : 0);
  if (argc > 1 && !strcmp(argv[1], "layout")) return layout_main(argc > 2 ? atoi(argv[2]) : 1500);
  if (argc > 1 && !strcmp(argv[1], "call"))
    return call_main(argc > 2 ? atoi(argv[2]) : 16, argc > 3 && !strcmp(argv[3], "4k"), argc > 4 ? atoi(argv[4]) : 0,
                     argc > 5 ? (!strcmp(argv[5], "once") ? 0 : !strcmp(argv[5], "rewrite") ? 1 : !strcmp(argv[5], "copy") ? 2 : !strcmp(argv[5], "single") ? 3 : !strcmp(argv[5], "aligned16") ? 4 : !strcmp(argv[5], "worker") ? 5 : -1) : -1,
                     argc > 6 ? atoi(argv[6]) : 400);
  const int T = argc > 1 ? atoi(argv[1]) : 16;
  if (argc > 2) { K = atoi(argv[2]); NB = K / QB; }
  if (K % 128) { fprintf(stderr, "K must be a multiple of 128\n"); return 1; }
  printf("# bench-fp4-decode: per thread %d rows x K = %d (%zu KB in today's layout, in L2), repeated\n", ROWS, K,
         (size_t)ROWS * NB * BLK / 1024);
  struct Buf {
    std::vector<uint8_t> rows17;  // today's layout
    uint8_t* codes = nullptr;     // CPU layout, 64-byte aligned
    CanonAct act;
    std::vector<float> xf;
  };
  const int maxT = std::max(T, 1);
  std::vector<Buf> buf(maxT);
  for (int t = 0; t < maxT; t++) {
    std::mt19937 rng(17 + t);
    Buf& b = buf[t];
    b.rows17.resize((size_t)ROWS * NB * BLK + 64);
    for (size_t i = 0; i < b.rows17.size(); i++) b.rows17[i] = (uint8_t)rng();
    for (int r = 0; r < ROWS; r++)
      for (int k = 0; k < NB; k++) b.rows17[((size_t)r * NB + k) * BLK] = (uint8_t)(118 + rng() % 8);  // sane scales
    b.codes = (uint8_t*)aligned_alloc(64, (size_t)ROWS * K / 2);
    for (size_t i = 0; i < (size_t)ROWS * K / 2; i++) b.codes[i] = (uint8_t)rng();
    std::normal_distribution<float> nd(0.0f, 1.0f);
    b.xf.resize(K);
    for (auto& v : b.xf) v = nd(rng);
    canon_act(b.xf.data(), K, b.act);
  }
  const char* names[] = {"canon", "fast", "decode17", "decode64", "arith"};
  for (int nt : {1, T}) {
    std::vector<double> ghz(nt);
#pragma omp parallel num_threads(nt)
    ghz[omp_get_thread_num()] = measure_ghz();
    double g = 0;
    for (double v : ghz) g += v / nt;
    printf("\n## %d thread%s, clock %.2f GHz (dependent adds, while all %d run)\n", nt, nt > 1 ? "s" : "", g, nt);
    printf("%-9s %9s %9s %16s\n", "variant", "Gw/s/core", "w/clock", "ms/expert @16");
    for (int v = 0; v < 5; v++) {
      const int reps = v == 0 || v == 1 ? 60 : v == 4 ? 60 : 300;
      double secs = 0;
#pragma omp parallel num_threads(nt) reduction(max : secs)
      {
        Buf& b = buf[omp_get_thread_num()];
        float y[ROWS];
        uint64_t s = 0;
        for (int pass = 0; pass < 2; pass++) {  // the first warms the caches
          const auto t0 = Clock::now();
          for (int r = 0; r < reps; r++) {
            switch (v) {
              case 0: canon_dot_rows(b.rows17.data(), (size_t)NB * BLK, b.act, 0, ROWS, y); s += (uint64_t)y[r % ROWS]; break;
              case 1:
                for (int i = 0; i < ROWS; i += 4) fast_rows4(b.rows17.data() + (size_t)i * NB * BLK, (size_t)NB * BLK, NB, b.xf.data(), y + i);
                s += (uint64_t)y[r % ROWS];
                break;
              case 2: s += decode17(b.rows17.data(), ROWS); break;
              case 3: s += decode64(b.codes, ROWS); break;
              case 4: s += (uint64_t)arith4(b.act.d0.data(), b.act.d1.data(), b.act.d2.data(), ROWS); break;
            }
          }
          if (pass) secs = std::chrono::duration<double>(Clock::now() - t0).count();
        }
        g_sink = s;
      }
      const double w = (double)ROWS * K * (v == 0 || v == 1 || v == 4 ? 60 : 300);  // per thread
      const double per_core = w / secs / 1e9;
      printf("%-9s %9.2f %9.2f %16.3f\n", names[v], per_core, per_core / g, kExpertWeights / (per_core * 1e9 * 16) * 1e3);
    }
  }
  printf("\n# ms/expert @16: one expert (gate + up + down, %.1fM weights) as if all its rows ran at this K's per-core rate on 16 cores\n",
         kExpertWeights / 1e6);
  return 0;
}

// ---------------------------------------------------------------- call: a whole one-token call
// what canon_dot_rows reads of an activation (not x9): dst sized for the same n
static void copy_act(const CanonAct& src, CanonAct& dst) {
  memcpy(dst.d0.data(), src.d0.data(), src.d0.size());
  memcpy(dst.d1.data(), src.d1.data(), src.d1.size());
  memcpy(dst.d2.data(), src.d2.data(), src.d2.size());
  memcpy(dst.corr.data(), src.corr.data(), src.corr.size() * 4);
  memcpy(dst.c.data(), src.c.data(), src.c.size() * 4);
}

int call_main(int T, bool small_pages, int gap_us, int act, int calls) {
  constexpr int E = 5120, F = 2304, CH = 32, NE = 24;
  const size_t gu_row = (size_t)E / QB * BLK, d_row = (size_t)F / QB * BLK;
  const size_t gu_bytes = (size_t)F * gu_row, d_bytes = (size_t)E * d_row;
  struct Ex { uint8_t *gate, *up, *down; };
  std::vector<Ex> ex(NE);
  std::mt19937 rng(5);
  auto fill = [&](size_t n) {
    const size_t len = (n + 64 + (2u << 20) - 1) / (2u << 20) * (2u << 20);
    uint8_t* p = (uint8_t*)mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    madvise(p, len, small_pages ? MADV_NOHUGEPAGE : MADV_HUGEPAGE);
    for (size_t i = 0; i < n + 64; i++) p[i] = (uint8_t)rng();
    for (size_t i = 0; i < n; i += BLK) p[i] = (uint8_t)(118 + rng() % 8);
    return p;
  };
  for (auto& e : ex) e = {fill(gu_bytes), fill(gu_bytes), fill(d_bytes)};
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> x(E), a(F);
  for (auto& v : x) v = nd(rng);
  for (auto& v : a) v = nd(rng);
  CanonAct xc, ac;
  canon_act(x.data(), E, xc);
  canon_act(a.data(), F, ac);
  std::vector<CanonAct> pxc(T), pac(T);  // per-thread copies (act = copy)
  for (int i = 0; i < T; i++) { canon_act_size(E, pxc[i]); canon_act_size(F, pac[i]); }
  std::vector<float> yg(F), yu(F), yd(E);
  const double bytes = 2.0 * gu_bytes + d_bytes;
  printf("# bench-fp4-decode call: one token, one expert per call (%.1f MB), %d threads, 32-row tasks, %s pages; ms per call\n", bytes / 1e6, T,
         small_pages ? "4 KB" : "2 MB");
  printf("# (phases timed by the master thread: gate + up, then down, each ending at the team's barrier)\n");
  printf("# idle gap before each call: %d us%s\n", gap_us < 0 ? -gap_us : gap_us, gap_us < 0 ? " (the master spinning)" : gap_us ? " (the master sleeping)" : "");
  printf("%-8s %-6s %8s %8s %8s %8s %8s\n", "schedule", "data", "call", "gate_up", "down", "GB/s", "late");
  auto mis = [](const CanonAct& a) {
    return (int)(((uintptr_t)a.d0.data() | (uintptr_t)a.d1.data() | (uintptr_t)a.d2.data() | (uintptr_t)a.corr.data() | (uintptr_t)a.c.data()) % 64);
  };
  if (act >= 0) printf("# arrays 64-byte aligned: %s\n", mis(xc) == 0 && mis(ac) == 0 ? "yes" : "NO");
  if (act >= 0) printf("# activations: %s; %d calls\n", act == 0 ? "written once" : act == 1 ? "rewritten every call" : act == 2 ? "rewritten, then per-thread copies" : act == 3 ? "rewritten by one thread" : act == 4 ? "rewritten in 16-block chunks (whole lines per thread)" : "rewritten by one worker (not the master)", calls);
  for (int sched = 0; sched < (act >= 0 ? 1 : 2); sched++) {
    omp_set_schedule(sched ? omp_sched_static : omp_sched_dynamic, 0);
    for (int hot = 1; hot >= (act >= 0 ? 1 : 0); hot--) {
      const int N = act >= 0 ? calls : 400;
      double t_gu = 0, t_d = 0, t_all = 0, t_late = 0;
      std::vector<double> entry(T);
      for (int c = -8; c < N; c++) {
        const Ex& e = ex[hot ? 0 : (c + 8) % NE];
        if (gap_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(gap_us));
        if (gap_us < 0) {  // the same gap, the master spinning instead of sleeping
          const double until = omp_get_wtime() - gap_us * 1e-6;
          while (omp_get_wtime() < until) {}
        }
        double a1 = 0, a2 = 0;
        const double start = omp_get_wtime();
#pragma omp parallel num_threads(T)
        {
          const int tid = omp_get_thread_num();
          entry[tid] = omp_get_wtime();
          const CanonAct *xa = &xc, *aa = &ac;
          if (act == 1 || act == 2) {
#pragma omp for schedule(static)
            for (int b0 = 0; b0 < E / QB; b0 += 8) canon_act_blocks(x.data(), b0, b0 + 8, xc);
          }
          if (act == 3) {
#pragma omp single
            canon_act_blocks(x.data(), 0, E / QB, xc);
          }
          if (act == 4) {
#pragma omp for schedule(static)
            for (int b0 = 0; b0 < E / QB; b0 += 16) canon_act_blocks(x.data(), b0, std::min(b0 + 16, E / QB), xc);
          }
          if (act == 5) {
            if (tid == std::min(1, T - 1)) canon_act_blocks(x.data(), 0, E / QB, xc);
#pragma omp barrier
          }
          if (act == 2) { copy_act(xc, pxc[tid]); xa = &pxc[tid]; }
#pragma omp for schedule(runtime)
          for (int task = 0; task < 2 * (F / CH); task++) {
            const int m = task / (F / CH), r = (task % (F / CH)) * CH;
            canon_dot_rows(m ? e.up : e.gate, gu_row, *xa, r, r + CH, m ? yu.data() : yg.data());
          }
          if (act == 1 || act == 2) {
#pragma omp for schedule(static)
            for (int b0 = 0; b0 < F / QB; b0 += 8) canon_act_blocks(a.data(), b0, b0 + 8, ac);
          }
          if (act == 3) {
#pragma omp single
            canon_act_blocks(a.data(), 0, F / QB, ac);
          }
          if (act == 4) {
#pragma omp for schedule(static)
            for (int b0 = 0; b0 < F / QB; b0 += 16) canon_act_blocks(a.data(), b0, std::min(b0 + 16, F / QB), ac);
          }
          if (act == 5) {
            if (tid == std::min(1, T - 1)) canon_act_blocks(a.data(), 0, F / QB, ac);
#pragma omp barrier
          }
          if (act == 2) { copy_act(ac, pac[tid]); aa = &pac[tid]; }
#pragma omp master
          a1 = omp_get_wtime();
#pragma omp for schedule(runtime)
          for (int task = 0; task < E / CH; task++) canon_dot_rows(e.down, d_row, *aa, task * CH, task * CH + CH, yd.data());
#pragma omp master
          a2 = omp_get_wtime();
        }
        if (c >= 0) {
          t_gu += a1 - start; t_d += a2 - a1; t_all += a2 - start;  // from the call's start (the wake-up counts)
          double last = start;
          for (double v : entry) last = std::max(last, v);
          t_late += last - start;
        }
      }
      printf("%-8s %-6s %8.3f %8.3f %8.3f %8.0f %8.3f\n", sched ? "static" : "dynamic", hot ? "warm" : "cold", t_all / N * 1e3, t_gu / N * 1e3,
             t_d / N * 1e3, bytes / (t_all / N) / 1e9, t_late / N * 1e3);
    }
  }
  g_sink = (uint64_t)(yg[3] + yu[5] + yd[7]);
  return 0;
}

// ---------------------------------------------------------------- act: the activation digits
int act_main() {
  std::mt19937 rng(80);
  std::uniform_real_distribution<float> u(-1.0f, 1.0f);
  std::uniform_int_distribution<int> kind(0, 9), ex(-40, 40);
  const int NB = 1 << 21;  // blocks checked
  std::vector<float> x((size_t)NB * QB);
  for (int b = 0; b < NB; b++) {
    const int k = kind(rng);  // per block: a magnitude regime
    const float scale = ldexpf(1.0f, ex(rng));
    for (int j = 0; j < QB; j++) {
      float v = u(rng) * scale;
      const int r = (int)(rng() % 16);
      if (k == 0 && r < 4) v = 0.0f;                                  // zeros
      if (k == 1) v = ldexpf(u(rng), -140);                            // subnormal inputs
      if (k == 2 && r < 8) v = (float)((int)(rng() % 17) * 2 + 1) * ldexpf(1.0f, ex(rng) / 4 - 4);  // odd multiples: ties
      if (k == 3) v = u(rng) * 1e-6f;                                  // amax below 1e-4
      if (k == 4 && r == 0) v = -v;
      if (k == 5) v = u(rng) * 3e4f;                                   // amax above 448
      if (k == 6 && j == 0) v = 448.0f * scale;                        // a power-of-two-exact amax
      x[(size_t)b * QB + j] = v;
    }
  }
  CanonAct a, r;
  canon_act_size(NB * QB, a);
  canon_act_size(NB * QB, r);
  canon_act_blocks(x.data(), 0, NB, a);
  canon_act_blocks_ref(x.data(), 0, NB, r);
  long bad[6] = {};
  for (size_t i = 0; i < (size_t)NB * QB; i++) {
    bad[0] += a.d0[i] != r.d0[i];
    bad[1] += a.d1[i] != r.d1[i];
    bad[2] += a.d2[i] != r.d2[i];
    bad[3] += a.x9[i] != r.x9[i];
  }
  for (int b = 0; b < NB; b++) {
    bad[4] += a.corr[b] != r.corr[b];
    bad[5] += memcmp(&a.c[b], &r.c[b], 4) != 0;
  }
  printf("# canon_act_blocks (AVX-512) vs canon_act_blocks_ref, %d blocks of mixed inputs: differing d0 %ld, d1 %ld, d2 %ld, x9 %ld, corr %ld, c %ld\n",
         NB, bad[0], bad[1], bad[2], bad[3], bad[4], bad[5]);
  // speed: one thread, the input of gate / up (160 blocks) and of down (72)
  for (int nb : {160, 72}) {
    CanonAct t;
    canon_act_size(nb * QB, t);
    double best[2] = {1e9, 1e9};
    for (int rep = 0; rep < 5; rep++)
      for (int v = 0; v < 2; v++) {
        const int n = 2000;
        const auto t0 = Clock::now();
        for (int i = 0; i < n; i++) (v ? canon_act_blocks_ref : canon_act_blocks)(x.data() + (size_t)(i % 64) * nb * QB, 0, nb, t);
        best[v] = std::min(best[v], std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / n);
      }
    printf("%d blocks (%d values), one thread: AVX-512 %.2f us, scalar %.2f us (x%.1f)\n", nb, nb * QB, best[0], best[1], best[1] / best[0]);
  }
  g_sink = (uint64_t)a.corr[7];
  return 0;
}

// ---------------------------------------------------------------- sched: task schedulers for a call
int sched_main(int gap_us) {
  constexpr int E = 5120, F = 2304, CH = 32, NE = 24, T = 16;
  const size_t gu_row = (size_t)E / QB * BLK, d_row = (size_t)F / QB * BLK;
  const size_t gu_bytes = (size_t)F * gu_row, d_bytes = (size_t)E * d_row;
  struct Ex { uint8_t *gate, *up, *down; };
  std::vector<Ex> ex(NE);
  std::mt19937 rng(5);
  auto fill = [&](size_t n) {
    uint8_t* p = (uint8_t*)aligned_alloc(64, (n + 63) / 64 * 64 + 64);
    for (size_t i = 0; i < n + 64; i++) p[i] = (uint8_t)rng();
    for (size_t i = 0; i < n; i += BLK) p[i] = (uint8_t)(118 + rng() % 8);
    return p;
  };
  for (auto& e : ex) e = {fill(gu_bytes), fill(gu_bytes), fill(d_bytes)};
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> x(E), a(F), yg(F), yu(F), yd(E);
  for (auto& v : x) v = nd(rng);
  for (auto& v : a) v = nd(rng);
  CanonAct xc, ac;
  canon_act(x.data(), E, xc);
  canon_act(a.data(), F, ac);
  const double bytes = 2.0 * gu_bytes + d_bytes;
  const int n_gu = 2 * (F / CH), n_d = E / CH;
  // a task's rows: gate + up tasks 0..n_gu, down tasks 0..n_d
  auto gu_task = [&](const Ex& e, int task, const uint8_t*& base, int& r) { const int m = task / (F / CH); r = (task % (F / CH)) * CH; base = m ? e.up : e.gate; };
  enum { kOmp, kAhead };
  struct Sch { const char* name; int kind; size_t pf; omp_sched_t os; int chunk; };
  const Sch all[] = {{"dynamic", kOmp, 0, omp_sched_dynamic, 1}, {"static", kOmp, 0, omp_sched_static, 0},
                     {"ahead0", kAhead, 0, omp_sched_dynamic, 0}, {"ahead16", kAhead, 16384, omp_sched_dynamic, 0},
                     {"ahead32", kAhead, 32768, omp_sched_dynamic, 0}, {"aheadall", kAhead, (size_t)1 << 30, omp_sched_dynamic, 0},
                     {"guided", kOmp, 0, omp_sched_guided, 1}, {"dynamic2", kOmp, 0, omp_sched_dynamic, 2},
                     {"dynamic3", kOmp, 0, omp_sched_dynamic, 3}, {"dynamic5", kOmp, 0, omp_sched_dynamic, 5}};
  std::vector<Sch> scheds;
  const char* only = getenv("SCHEDS");  // e.g. SCHEDS=dynamic,static,guided
  for (const Sch& sc : all)
    if (!only || strstr((std::string(",") + only + ",").c_str(), (std::string(",") + sc.name + ",").c_str())) scheds.push_back(sc);
  printf("# bench-fp4-decode sched: one token, one expert per call (%.1f MB), %d threads, 32-row tasks, digits written once;\n", bytes / 1e6, T);
  printf("# idle gap before each call: %d us; ms per call (phases from the call's start, at the team's barriers)\n", gap_us);
  printf("%-9s %-5s %8s %8s %8s %8s\n", "schedule", "data", "call", "gate_up", "down", "GB/s");
  std::atomic<int> c_gu{0}, c_d{0};
  for (int rep = 0; rep < 2; rep++)
    for (const Sch& sc : scheds)
      for (int hot = 0; hot < 2; hot++) {
        omp_set_schedule(sc.os, sc.chunk);
        const int N = 400;
        double t_gu = 0, t_d = 0, t_all = 0;
        for (int c = -8; c < N; c++) {
          const Ex& e = ex[hot ? 0 : (c + 8) % NE];
          if (gap_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(gap_us));
          c_gu = 0;
          c_d = 0;
          double a1 = 0, a2 = 0;
          const double start = omp_get_wtime();
#pragma omp parallel num_threads(T)
          {
            auto prefetch = [&](const uint8_t* p, size_t n) { for (size_t o = 0; o < n; o += 64) _mm_prefetch((const char*)p + o, _MM_HINT_T1); };
            if (sc.kind != kAhead) {
#pragma omp for schedule(runtime)
              for (int task = 0; task < n_gu; task++) {
                const uint8_t* base; int r; gu_task(e, task, base, r);
                canon_dot_rows(base, gu_row, xc, r, r + CH, (base == e.up ? yu : yg).data());
              }
            } else {
              int cur = c_gu.fetch_add(1);
              while (cur < n_gu) {
                const int nxt = c_gu.fetch_add(1);
                if (nxt < n_gu && sc.pf) { const uint8_t* b; int r; gu_task(e, nxt, b, r); prefetch(b + (size_t)r * gu_row, std::min(sc.pf, CH * gu_row)); }
                const uint8_t* base; int r; gu_task(e, cur, base, r);
                canon_dot_rows(base, gu_row, xc, r, r + CH, (base == e.up ? yu : yg).data());
                cur = nxt;
              }
#pragma omp barrier
            }
#pragma omp master
            a1 = omp_get_wtime();
            if (sc.kind != kAhead) {
#pragma omp for schedule(runtime)
              for (int task = 0; task < n_d; task++) canon_dot_rows(e.down, d_row, ac, task * CH, task * CH + CH, yd.data());
            } else {
              int cur = c_d.fetch_add(1);
              while (cur < n_d) {
                const int nxt = c_d.fetch_add(1);
                if (nxt < n_d && sc.pf) prefetch(e.down + (size_t)nxt * CH * d_row, std::min(sc.pf, CH * d_row));
                canon_dot_rows(e.down, d_row, ac, cur * CH, cur * CH + CH, yd.data());
                cur = nxt;
              }
#pragma omp barrier
            }
#pragma omp master
            a2 = omp_get_wtime();
          }
          if (c >= 0) { t_gu += a1 - start; t_d += a2 - a1; t_all += a2 - start; }
        }
        printf("%-9s %-5s %8.3f %8.3f %8.3f %8.0f\n", sc.name, hot ? "warm" : "cold", t_all / N * 1e3, t_gu / N * 1e3, t_d / N * 1e3,
               bytes / (t_all / N) / 1e9);
      }
  g_sink = (uint64_t)(yg[3] + yu[5] + yd[7]);
  return 0;
}

// ---------------------------------------------------------------- layout: a CPU layout for the experts
// repack: rows of nb 17-byte mxfp4 blocks -> codes [N][nb * 16] and scales [N][nb]
static void repack64(const uint8_t* src, int N, int nb, uint8_t* codes, uint8_t* scales) {
  for (int r = 0; r < N; r++) {
    const uint8_t* row = src + (size_t)r * nb * BLK;
    uint8_t* cr = codes + (size_t)r * nb * 16;
    for (int b = 0; b < nb; b++) scales[(size_t)r * nb + b] = row[(size_t)b * BLK];
    auto code = [&](int i) {  // element i of the row (block i / 32, ggml: byte j low = j, high = j + 16)
      const uint8_t* blk = row + (size_t)(i / 32) * BLK + 1;
      const int j = i % 32;
      return j < 16 ? blk[j] & 15 : blk[j - 16] >> 4;
    };
    for (int g = 0; g < nb / 4; g++)
      for (int j = 0; j < 64; j++) cr[g * 64 + j] = (uint8_t)(code(128 * g + j) | code(128 * g + 64 + j) << 4);
  }
}

struct Consts64 {
  __m512i lut, low4, unperm, xor_idx[4];
  Consts64() {
    lut = _mm512_broadcast_i32x4(_mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0));
    low4 = _mm512_set1_epi8(0x0F);
    unperm = _mm512_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15);
    for (int i = 0, o = 8; o > 0; i++, o >>= 1) {
      alignas(64) int32_t t[16];
      for (int l = 0; l < 16; l++) t[l] = l ^ o;
      xor_idx[i] = _mm512_load_si512(t);
    }
  }
};

// canon_dot_rows' arithmetic on the CPU layout: R rows; per 16-block group four 64-byte loads per row
// give its 8 two-block registers, and one 16-byte load its scales
static int kPf64 = 8192;  // prefetch distance (bytes; 0 = none; 8 KB best, README step 83); BENCH_PF64 overrides
template <int R>
static inline void dot_rows64_r(const Consts64& K, const uint8_t* codes, size_t crow, const uint8_t* scales, int nb, const CanonAct& a, float* y) {
  __m512 acc[R];
  for (int i = 0; i < R; i++) acc[i] = _mm512_setzero_ps();
  for (int b0 = 0; b0 < nb; b0 += 16) {
    const int nk = nb - b0 >= 16 ? 8 : (nb - b0) / 2;
    const __mmask16 live = nk == 8 ? (__mmask16)0xFFFF : (__mmask16)((1u << (2 * nk)) - 1);
    __m512i T[R][8];
    for (int q = 0; q < 4; q++) {
      const int k = 2 * q;
      if (k >= nk) {
        for (int i = 0; i < R; i++) T[i][k] = T[i][k + 1] = _mm512_setzero_si512();
        continue;
      }
      const size_t offA = (size_t)(b0 + 2 * k) * QB, offB = offA + 2 * QB;
      const __m512i a2 = _mm512_loadu_si512(a.d2.data() + offA), a1 = _mm512_loadu_si512(a.d1.data() + offA), a0 = _mm512_loadu_si512(a.d0.data() + offA);
      const __m512i b2 = _mm512_loadu_si512(a.d2.data() + offB), b1 = _mm512_loadu_si512(a.d1.data() + offB), bb0 = _mm512_loadu_si512(a.d0.data() + offB);
      for (int i = 0; i < R; i++) {
        const uint8_t* line = codes + i * crow + (size_t)(b0 / 4 + q) * 64;
        if (kPf64) _mm_prefetch((const char*)line + kPf64, _MM_HINT_T1);  // as canon_dot_rows: 16 KB ahead, into L2
        const __m512i v = _mm512_loadu_si512(line);
        const __m512i wA = _mm512_shuffle_epi8(K.lut, _mm512_and_si512(v, K.low4));
        const __m512i wB = _mm512_shuffle_epi8(K.lut, _mm512_and_si512(_mm512_srli_epi16(v, 4), K.low4));
        __m512i t = _mm512_dpbusd_epi32(_mm512_setzero_si512(), wA, a2);
        t = _mm512_dpbusd_epi32(_mm512_slli_epi32(t, 7), wA, a1);
        T[i][k] = _mm512_dpbusd_epi32(_mm512_slli_epi32(t, 7), wA, a0);
        __m512i u = _mm512_dpbusd_epi32(_mm512_setzero_si512(), wB, b2);
        u = _mm512_dpbusd_epi32(_mm512_slli_epi32(u, 7), wB, b1);
        T[i][k + 1] = _mm512_dpbusd_epi32(_mm512_slli_epi32(u, 7), wB, bb0);
      }
    }
    const __m512i corr = _mm512_maskz_loadu_epi32(live, a.corr.data() + b0);
    const __m512 c = _mm512_maskz_loadu_ps(live, a.c.data() + b0);
    for (int i = 0; i < R; i++) {
      const __m512i S = _mm512_sub_epi32(_mm512_permutexvar_epi32(K.unperm, reduce8(T[i])), corr);
      const __m512i e = _mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(live, scales + (size_t)i * nb + b0));
      const __m512 scale = _mm512_mul_ps(_mm512_castsi512_ps(_mm512_slli_epi32(e, 23)), c);
      acc[i] = _mm512_mask_add_ps(acc[i], live, acc[i], _mm512_mul_ps(_mm512_cvtepi32_ps(S), scale));
    }
  }
  for (int i = 0; i < R; i++) {
    __m512 v = acc[i];
    for (int j = 0; j < 4; j++) v = _mm512_add_ps(v, _mm512_permutexvar_ps(K.xor_idx[j], v));
    y[i] = _mm512_cvtss_f32(v);
  }
}

static void canon_dot_rows64(const uint8_t* codes, const uint8_t* scales, int nb, const CanonAct& a, int r0, int r1, float* y) {
  static const Consts64 K;
  const size_t crow = (size_t)nb * 16;
  int r = r0;
  for (; r + 4 <= r1; r += 4) dot_rows64_r<4>(K, codes + (size_t)r * crow, crow, scales + (size_t)r * nb, nb, a, y + r);
  for (; r < r1; r++) dot_rows64_r<1>(K, codes + (size_t)r * crow, crow, scales + (size_t)r * nb, nb, a, y + r);
}

int layout_main(int gap_us) {
  if (getenv("BENCH_PF64")) kPf64 = atoi(getenv("BENCH_PF64"));
  printf("# CPU layout prefetch distance: %d bytes\n", kPf64);
  constexpr int E = 5120, F = 2304, CH = 32, NE = 24, T = 16, PAIR = 2;
  const int nbe = E / QB, nbf = F / QB;
  const size_t gu_row = (size_t)nbe * BLK, d_row = (size_t)nbf * BLK;
  struct Ex { uint8_t *gate, *up, *down; uint8_t *gc, *gs, *uc, *us, *dc, *ds; };
  std::vector<Ex> ex(NE);
  std::mt19937 rng(5);
  auto alloc = [](size_t n) { return (uint8_t*)aligned_alloc(64, (n + 63) / 64 * 64 + 64); };
  auto fill = [&](size_t n) {
    uint8_t* p = alloc(n);
    for (size_t i = 0; i < n + 64; i++) p[i] = (uint8_t)rng();
    for (size_t i = 0; i < n; i += BLK) p[i] = (uint8_t)(118 + rng() % 8);
    return p;
  };
  for (auto& e : ex) {
    e.gate = fill(F * gu_row); e.up = fill(F * gu_row); e.down = fill(E * d_row);
    e.gc = alloc((size_t)F * nbe * 16); e.gs = alloc((size_t)F * nbe); repack64(e.gate, F, nbe, e.gc, e.gs);
    e.uc = alloc((size_t)F * nbe * 16); e.us = alloc((size_t)F * nbe); repack64(e.up, F, nbe, e.uc, e.us);
    e.dc = alloc((size_t)E * nbf * 16); e.ds = alloc((size_t)E * nbf); repack64(e.down, E, nbf, e.dc, e.ds);
  }
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> x(E), a(F);
  for (auto& v : x) v = nd(rng);
  for (auto& v : a) v = nd(rng);
  CanonAct xc, ac;
  canon_act(x.data(), E, xc);
  canon_act(a.data(), F, ac);
  // 1. bits: every row of expert 0's three matrices, both layouts
  {
    std::vector<float> y1(E), y2(E);
    long bad = 0;
    canon_dot_rows(ex[0].gate, gu_row, xc, 0, F, y1.data()); canon_dot_rows64(ex[0].gc, ex[0].gs, nbe, xc, 0, F, y2.data());
    bad += memcmp(y1.data(), y2.data(), F * 4) != 0;
    canon_dot_rows(ex[0].up, gu_row, xc, 0, F, y1.data()); canon_dot_rows64(ex[0].uc, ex[0].us, nbe, xc, 0, F, y2.data());
    bad += memcmp(y1.data(), y2.data(), F * 4) != 0;
    long rows_bad = 0;
    canon_dot_rows(ex[0].down, d_row, ac, 0, E, y1.data()); canon_dot_rows64(ex[0].dc, ex[0].ds, nbf, ac, 0, E, y2.data());
    for (int i = 0; i < E; i++) rows_bad += memcmp(&y1[i], &y2[i], 4) != 0;
    printf("# bits: canon_dot_rows64 vs canon_dot_rows, gate / up (%d rows each): %s; down (%d rows): %ld differ\n", F,
           bad ? "DIFFER" : "same", E, rows_bad);
  }
  // 2. compute alone: one thread, 64 rows in L2, repeated
  {
    const int R = 64, n = 400;
    std::vector<float> y(R);
    double best[2][2] = {{1e9, 1e9}, {1e9, 1e9}};  // [layout][shape]
    for (int rep = 0; rep < 3; rep++)
      for (int shape = 0; shape < 2; shape++)
        for (int lay = 0; lay < 2; lay++) {
          const int nb = shape ? nbf : nbe;
          const auto t0 = Clock::now();
          for (int i = 0; i < n; i++) {
            if (lay == 0) canon_dot_rows(shape ? ex[0].down : ex[0].gate, shape ? d_row : gu_row, shape ? ac : xc, 0, R, y.data());
            else canon_dot_rows64(shape ? ex[0].dc : ex[0].gc, shape ? ex[0].ds : ex[0].gs, nb, shape ? ac : xc, 0, R, y.data());
          }
          best[lay][shape] = std::min(best[lay][shape], std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / n);
        }
    for (int shape = 0; shape < 2; shape++) {
      const double w = 64.0 * (shape ? F : E);
      printf("# compute, one thread, 64 rows of K = %d in L2: today %.2f us (%.1f Gw/s), CPU layout %.2f us (%.1f Gw/s), x%.2f\n",
             shape ? F : E, best[0][shape], w / best[0][shape] / 1e3, best[1][shape], w / best[1][shape] / 1e3, best[0][shape] / best[1][shape]);
    }
  }
  // 3. a whole call, 16 threads, dynamic chunks of 2 (the runtime's schedule), cold and warm, with the gap
  omp_set_schedule(omp_sched_dynamic, PAIR);
  std::vector<float> yg(F), yu(F), yd(E);
  printf("# a whole one-token call, %d threads, dynamic chunks of %d tasks, idle gap %d us; ms per call\n", T, PAIR, gap_us);
  printf("%-7s %-5s %8s %8s %8s\n", "layout", "data", "call", "gate_up", "down");
  for (int rep = 0; rep < 2; rep++)
    for (int lay = 0; lay < 2; lay++)
      for (int hot = 0; hot < 2; hot++) {
        const int N = 400;
        double t_gu = 0, t_d = 0;
        for (int c = -8; c < N; c++) {
          const Ex& e = ex[hot ? 0 : (c + 8) % NE];
          if (gap_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(gap_us));
          double a1 = 0, a2 = 0;
          const double start = omp_get_wtime();
#pragma omp parallel num_threads(T)
          {
#pragma omp for schedule(runtime)
            for (int task = 0; task < 2 * (F / CH); task++) {
              const int m = task / (F / CH), r = (task % (F / CH)) * CH;
              float* y = (m ? yu : yg).data();
              if (lay == 0) canon_dot_rows(m ? e.up : e.gate, gu_row, xc, r, r + CH, y);
              else canon_dot_rows64(m ? e.uc : e.gc, m ? e.us : e.gs, nbe, xc, r, r + CH, y);
            }
#pragma omp master
            a1 = omp_get_wtime();
#pragma omp for schedule(runtime)
            for (int task = 0; task < E / CH; task++) {
              if (lay == 0) canon_dot_rows(e.down, d_row, ac, task * CH, task * CH + CH, yd.data());
              else canon_dot_rows64(e.dc, e.ds, nbf, ac, task * CH, task * CH + CH, yd.data());
            }
#pragma omp master
            a2 = omp_get_wtime();
          }
          if (c >= 0) { t_gu += a1 - start; t_d += a2 - a1; }
        }
        printf("%-7s %-5s %8.3f %8.3f %8.3f\n", lay ? "cpu64" : "today", hot ? "warm" : "cold", (t_gu + t_d) / N * 1e3, t_gu / N * 1e3, t_d / N * 1e3);
      }
  g_sink = (uint64_t)(yg[3] + yu[5] + yd[7]);
  return 0;
}
