// A die's routed experts for a prompt unit of 256 tokens, placement-invariant numerics (--canon):
// the engine's kernels, where every (token, expert) pair is a block of its own that reads and
// decodes the expert's weights, against kernels that take an expert with up to TB of its tokens
// per block: a weight word is read and decoded once, and meets each token's activations. Every
// output row is compared bit for bit with the engine's. Random weights and activations; no model.
//
//   bin-hip/bench-expert-tokens [reps]
//
// 128 experts on the die (2.4 GB), a third of a layer's 384; each token routes to 6 of the 384,
// uniformly or with a skew, and the die computes those it holds.
#include "fp4_moe.hip"  // one translation unit: its kernels and helpers are not declared outside it

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <random>
#include <vector>

__global__ void fill_bytes_kernel(uint8_t* x, size_t n, uint32_t seed, int lo, int span) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint32_t h = (uint32_t)i * 2654435761u ^ (uint32_t)(i >> 32) * 40503u ^ seed;
  h ^= h >> 13; h *= 0x5bd1e995; h ^= h >> 15;
  x[i] = (uint8_t)(lo + (h >> 8) % (uint32_t)span);
}
__global__ void fill_floats_kernel(float* x, size_t n, uint32_t seed) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint32_t h = (uint32_t)i * 2654435761u ^ seed;
  h ^= h >> 13; h *= 0x5bd1e995; h ^= h >> 15;
  x[i] = (h & 0xFFFF) / 32768.0f - 1.0f;
}

// ---- an expert with a group of its tokens per block

constexpr int kTBMax = 8;
// group g: expert[g] (a slot of the matrices) with n[g] <= TB of its pairs; pair u of it is token
// tok[g * kTBMax + u], entry tj = token * k + j of the per-token layouts, output row `row`
struct Groups { const int *expert, *n, *tok, *tj, *row; };

struct CanonW { int wl[4], wh[4]; };  // a block's 32 weights as signed bytes 2 w
__device__ inline CanonW canon_decode(uint4 w) {
  const uint32_t wv[4] = {w.x, w.y, w.z, w.w};
  CanonW d;
#pragma unroll
  for (int g = 0; g < 4; g++) {
    d.wl[g] = canon_w4(wv[g] & 0x0F0F0F0Fu);
    d.wh[g] = canon_w4((wv[g] >> 4) & 0x0F0F0F0Fu);
  }
  return d;
}
__device__ inline int canon_dot(const CanonW& w, const CanonX& x) {  // canon_block's sum
  int P0 = 0, P1 = 0, P2 = 0;
#pragma unroll
  for (int g = 0; g < 4; g++) {
    P0 = __builtin_amdgcn_sdot4(w.wl[g], x.v[0][0][g], P0, false);
    P0 = __builtin_amdgcn_sdot4(w.wh[g], x.v[0][1][g], P0, false);
    P1 = __builtin_amdgcn_sdot4(w.wl[g], x.v[1][0][g], P1, false);
    P1 = __builtin_amdgcn_sdot4(w.wh[g], x.v[1][1][g], P1, false);
    P2 = __builtin_amdgcn_sdot4(w.wl[g], x.v[2][0][g], P2, false);
    P2 = __builtin_amdgcn_sdot4(w.wh[g], x.v[2][1][g], P2, false);
  }
  return P0 + (P1 << 7) + (P2 << 14);
}

// canon_rows for n <= TB activation vectors (vector u at element offset off[u] of a): R rows,
// lane l of 16 per row takes blocks l, l + 16, ...; per (row, vector) canon_rows' arithmetic
template <int R, int TB>
__device__ inline void canon_rows_tokens(const uint8_t* __restrict__ wc, const uint8_t* __restrict__ ws, int nb, CanonActDev a,
                                         const size_t* off, int n, int l, float out[R][TB]) {
  float acc[R][TB];
#pragma unroll
  for (int i = 0; i < R; i++)
#pragma unroll
    for (int u = 0; u < TB; u++) acc[i][u] = 0.0f;
  for (int b = l; b < nb; b += 16) {
    CanonW w[R];
    float sc[R];
#pragma unroll
    for (int i = 0; i < R; i++) {
      w[i] = canon_decode(*(const uint4*)(wc + (size_t)i * nb * 16 + (size_t)b * 16));
      sc[i] = __uint_as_float((uint32_t)ws[(size_t)i * nb + b] << 23);
    }
#pragma unroll
    for (int u = 0; u < TB; u++) {
      if (u < n) {  // (the same for the whole block)
        const size_t o = off[u] + (size_t)b * 32;
        const CanonX x = canon_load(a.d0 + o, a.d1 + o, a.d2 + o);
        const float c = a.c[o / 32];
#pragma unroll
        for (int i = 0; i < R; i++)
          acc[i][u] = __fadd_rn(acc[i][u], __fmul_rn((float)canon_dot(w[i], x), __fmul_rn(sc[i], c)));
      }
    }
  }
#pragma unroll
  for (int i = 0; i < R; i++)
#pragma unroll
    for (int u = 0; u < TB; u++) {
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) acc[i][u] = __fadd_rn(acc[i][u], __shfl_xor(acc[i][u], o, 16));
      out[i][u] = acc[i][u];
    }
}

template <int TB>
__global__ void __launch_bounds__(256) gate_up_tokens_kernel(GpuMatrix gate, GpuMatrix up, Groups g, CanonActDev x,
                                                             float* __restrict__ gu) {
  const int grp = blockIdx.z, n = g.n[grp], e = g.expert[grp];
  const GpuMatrix& m = blockIdx.y ? up : gate;
  const int N = m.N, nb = m.K / 32, lane = threadIdx.x & 63, l = lane % 16;
  const int row = ((blockIdx.x * 4 + (threadIdx.x >> 6)) * 4 + lane / 16) * kCanonR;
  const int r = row < N ? row : N - kCanonR;
  size_t off[TB];
#pragma unroll
  for (int u = 0; u < TB; u++) off[u] = u < n ? (size_t)g.tok[grp * kTBMax + u] * m.K : 0;
  float v[kCanonR][TB];
  canon_rows_tokens<kCanonR, TB>(m.codes + (size_t)e * m.codes_stride + (size_t)r * (m.K / 2),
                                 m.scales + (size_t)e * m.scales_stride + (size_t)r * nb, nb, x, off, n, l, v);
  if (row < N && l == 0)
#pragma unroll
    for (int u = 0; u < TB; u++)
      if (u < n) {
        float* y = gu + ((size_t)g.tj[grp * kTBMax + u] * 2 + blockIdx.y) * N + row;
        for (int i = 0; i < kCanonR; i++) y[i] = v[i][u];
      }
}

template <int TB>
__global__ void __launch_bounds__(256) down_tokens_kernel(GpuMatrix down, Groups g, CanonActDev a, float* __restrict__ rows) {
  const int grp = blockIdx.y, n = g.n[grp], e = g.expert[grp];
  const int N = down.N, F = down.K, nb = F / 32, lane = threadIdx.x & 63, l = lane % 16;
  const int row = ((blockIdx.x * 4 + (threadIdx.x >> 6)) * 4 + lane / 16) * kCanonR;
  const int r = row < N ? row : N - kCanonR;
  size_t off[TB];
#pragma unroll
  for (int u = 0; u < TB; u++) off[u] = u < n ? (size_t)g.tj[grp * kTBMax + u] * F : 0;
  float v[kCanonR][TB];
  canon_rows_tokens<kCanonR, TB>(down.codes + (size_t)e * down.codes_stride + (size_t)r * (F / 2),
                                 down.scales + (size_t)e * down.scales_stride + (size_t)r * nb, nb, a, off, n, l, v);
  if (row < N && l == 0)
#pragma unroll
    for (int u = 0; u < TB; u++)
      if (u < n) {
        float* y = rows + (size_t)g.row[grp * kTBMax + u] * N + row;
        for (int i = 0; i < kCanonR; i++) y[i] = v[i][u];
      }
}

template <class T>
static T* dalloc(size_t n) {
  void* p;
  CHECK(hipMalloc(&p, n * sizeof(T)));
  return (T*)p;
}
template <class T>
static T* dput(const std::vector<T>& v) {
  T* p = dalloc<T>(std::max<size_t>(v.size(), 1));
  if (!v.empty()) CHECK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
  return p;
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  const int reps = argc > 1 ? atoi(argv[1]) : 5;
  constexpr int E = 5120, F = 2304, NE = 128, NX = 384, M = 256, K = 6, ST = 8;
  const float limit = 10.0f;
  hipStream_t s;
  CHECK(hipStreamCreate(&s));

  GpuExperts ex;
  auto matrix = [&](int N, int Kc, uint32_t seed) {
    GpuMatrix m;
    m.N = N;
    m.K = Kc;
    const size_t blocks = (size_t)N * Kc / 32;
    m.codes_stride = blocks * 16;
    m.scales_stride = blocks;
    m.codes = dalloc<uint8_t>(blocks * 16 * NE);
    m.scales = dalloc<uint8_t>(blocks * NE);
    fill_bytes_kernel<<<(unsigned)((blocks * 16 * NE + 255) / 256), 256, 0, s>>>(m.codes, blocks * 16 * NE, seed, 0, 256);
    fill_bytes_kernel<<<(unsigned)((blocks * NE + 255) / 256), 256, 0, s>>>(m.scales, blocks * NE, seed + 1, 116, 8);
    return m;
  };
  ex.gate = matrix(F, E, 11);
  ex.up = matrix(F, E, 21);
  ex.down = matrix(E, F, 31);
  float* x = dalloc<float>((size_t)M * E);
  fill_floats_kernel<<<(M * E + 255) / 256, 256, 0, s>>>(x, (size_t)M * E, 5);
  CHECK(hipStreamSynchronize(s));

  const size_t mk = (size_t)M * K;
  CanonActDev xa = {dalloc<int8_t>((size_t)M * E), dalloc<int8_t>((size_t)M * E), dalloc<int8_t>((size_t)M * E), dalloc<float>((size_t)M * E / 32)};
  CanonActDev aa = {dalloc<int8_t>(mk * F), dalloc<int8_t>(mk * F), dalloc<int8_t>(mk * F), dalloc<float>(mk * F / 32)};
  float* gu = dalloc<float>(mk * F * 2);
  float* rows_ref = dalloc<float>(mk * E);
  float* rows = dalloc<float>(mk * E);
  int* d_base = dalloc<int>(M);

  auto ms_of = [&](const std::function<void()>& f) {
    CHECK(hipStreamSynchronize(s));
    const auto t0 = std::chrono::steady_clock::now();
    f();
    CHECK(hipStreamSynchronize(s));
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };
  struct Times { double gu = 1e30, act = 1e30, down = 1e30, all = 1e30; };

  for (int skew = 0; skew < 2; skew++) {
    // each token: 6 distinct experts of the layer's 384; the die holds those with id % 3 == 0, at slot id / 3
    std::mt19937 rng(7 + skew);
    std::vector<double> p(NX);
    for (int e = 0; e < NX; e++) p[e] = skew ? 1.0 / (e + 12) : 1.0;
    std::discrete_distribution<int> pick(p.begin(), p.end());
    std::uniform_real_distribution<float> uw(0.05f, 0.6f);
    std::vector<int> ids((size_t)M * ST, 0), count((size_t)M * ST, 0);
    std::vector<float> w((size_t)M * ST, 0.0f);
    std::map<int, std::vector<std::pair<int, int>>> by_expert;  // slot -> (token, j)
    std::vector<int> base(M + 1, 0);
    for (int t = 0; t < M; t++) {
      std::vector<int> got;
      while ((int)got.size() < K) {
        const int e = pick(rng);
        if (std::find(got.begin(), got.end(), e) == got.end()) got.push_back(e);
      }
      int c = 0;
      for (int e : got)
        if (e % 3 == 0) {
          ids[(size_t)t * ST + c] = e / 3;
          w[(size_t)t * ST + c] = uw(rng);
          by_expert[e / 3].push_back({t, c});
          c++;
        }
      count[(size_t)t * ST] = c;
      base[t + 1] = base[t] + c;
    }
    const int pairs = base[M];
    size_t most = 0;
    for (auto& kv : by_expert) most = std::max(most, kv.second.size());
    printf("\n%s routing: %d pairs on the die over %zu experts (%.1f tokens an expert, at most %zu), %.1f GB of weights by pair\n",
           skew ? "skewed" : "uniform", pairs, by_expert.size(), (double)pairs / by_expert.size(), most,
           pairs * 1.5 * E * F * (1 + 1.0 / 16) / 1e9);
    int* d_ids = dput(ids);
    int* d_count = dput(count);
    float* d_w = dput(w);
    const ExpertSel sel{d_ids, d_w, d_count, ST};

    // the engine's kernels, as fp4_moe_canon_rows launches them
    Times ref;
    CHECK(hipMemsetAsync(rows_ref, 0, mk * E * 4, s));
    for (int r = 0; r <= reps; r++) {
      canon_quant_kernel<<<cdiv(M * E, 256), 256, 0, s>>>(x, xa.d0, xa.d1, xa.d2, xa.c, M * E);
      const double a = ms_of([&] { canon_gate_up_kernel<<<dim3(cdiv(F, 16 * kCanonR), 2 * K, M), 256, 0, s>>>(ex.gate, ex.up, sel, K, xa, gu); });
      const double b = ms_of([&] { canon_act_kernel<<<cdiv((int)(mk * F), 256), 256, 0, s>>>(gu, sel, K, limit, F, (int)(mk * F), aa); });
      const double c = ms_of([&] {
        canon_base_kernel<<<cdiv(M, 256), 256, 0, s>>>(sel, K, M, d_base);
        canon_down_kernel<<<dim3(cdiv(E, 16 * kCanonR), K, M), 256, 0, s>>>(ex.down, sel, K, aa, d_base, rows_ref);
      });
      if (r && a + b + c < ref.all) ref = {a, b, c, a + b + c};
    }
    std::vector<float> h_ref((size_t)pairs * E), h((size_t)pairs * E);
    CHECK(hipMemcpy(h_ref.data(), rows_ref, h_ref.size() * 4, hipMemcpyDeviceToHost));
    printf("  %-44s gate and up %7.2f ms  activation %5.2f  down %7.2f  together %7.2f ms = %5.1f us a pair, %3.0f GB/s\n",
           "the engine's (a pair a block)", ref.gu, ref.act, ref.down, ref.all, ref.all * 1e3 / pairs,
           pairs * 1.5 * E * F * (1 + 1.0 / 16) / 1e9 / (ref.all / 1e3));

    auto variant = [&](int TB, bool by_exp, const std::function<void(Groups, int)>& launch_gu, const std::function<void(Groups, int)>& launch_down) {
      // groups of up to TB pairs of an expert; by_exp false: every pair a group of its own, in token order
      std::vector<int> g_e, g_n, g_tok, g_tj, g_row;
      auto add = [&](int e, const std::pair<int, int>* pr, int n) {
        g_e.push_back(e);
        g_n.push_back(n);
        for (int u = 0; u < kTBMax; u++) {
          g_tok.push_back(u < n ? pr[u].first : 0);
          g_tj.push_back(u < n ? pr[u].first * K + pr[u].second : 0);
          g_row.push_back(u < n ? base[pr[u].first] + pr[u].second : 0);
        }
      };
      if (by_exp) {
        for (auto& kv : by_expert)
          for (size_t i = 0; i < kv.second.size(); i += TB) add(kv.first, &kv.second[i], (int)std::min<size_t>(TB, kv.second.size() - i));
      } else {
        for (int t = 0; t < M; t++)
          for (int j = 0; j < count[(size_t)t * ST]; j++) {
            const std::pair<int, int> pr{t, j};
            add(ids[(size_t)t * ST + j], &pr, 1);
          }
      }
      const int G = (int)g_e.size();
      const Groups g{dput(g_e), dput(g_n), dput(g_tok), dput(g_tj), dput(g_row)};
      Times tm;
      CHECK(hipMemsetAsync(rows, 0, mk * E * 4, s));
      for (int r = 0; r <= reps; r++) {
        canon_quant_kernel<<<cdiv(M * E, 256), 256, 0, s>>>(x, xa.d0, xa.d1, xa.d2, xa.c, M * E);
        const double a = ms_of([&] { launch_gu(g, G); });
        const double b = ms_of([&] { canon_act_kernel<<<cdiv((int)(mk * F), 256), 256, 0, s>>>(gu, sel, K, limit, F, (int)(mk * F), aa); });
        const double c = ms_of([&] { launch_down(g, G); });
        if (r && a + b + c < tm.all) tm = {a, b, c, a + b + c};
      }
      CHECK(hipMemcpy(h.data(), rows, h.size() * 4, hipMemcpyDeviceToHost));
      size_t bad = 0;
      for (size_t i = 0; i < h.size(); i++) bad += memcmp(&h[i], &h_ref[i], 4) != 0;
      char nm[64], verdict[64];
      if (by_exp) snprintf(nm, sizeof nm, "an expert with up to %d tokens a block", TB);
      else snprintf(nm, sizeof nm, "a pair a block, these kernels");
      if (bad) snprintf(verdict, sizeof verdict, "%zu of %zu outputs differ", bad, h.size());
      else snprintf(verdict, sizeof verdict, "the same bits");
      printf("  %-44s gate and up %7.2f ms  activation %5.2f  down %7.2f  together %7.2f ms = %5.1f us a pair  x%.2f  %d blocks' groups  %s\n",
             nm, tm.gu, tm.act, tm.down, tm.all, tm.all * 1e3 / pairs, ref.all / tm.all, G, verdict);
      for (const int* q : {g.expert, g.n, g.tok, g.tj, g.row}) CHECK(hipFree((void*)q));
    };
#define V(TB, BY)                                                                                                                       \
  variant(TB, BY,                                                                                                                       \
          [&](Groups g, int G) { gate_up_tokens_kernel<TB><<<dim3(cdiv(F, 16 * kCanonR), 2, G), 256, 0, s>>>(ex.gate, ex.up, g, xa, gu); }, \
          [&](Groups g, int G) { down_tokens_kernel<TB><<<dim3(cdiv(E, 16 * kCanonR), G), 256, 0, s>>>(ex.down, g, aa, rows); });
    V(1, false)
    V(1, true)
    V(2, true)
    V(4, true)
    V(3, true)
    V(8, true)
#undef V
    CHECK(hipFree(d_ids));
    CHECK(hipFree(d_count));
    CHECK(hipFree(d_w));
  }
  return 0;
}
