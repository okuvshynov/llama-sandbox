#include "fp4_moe.h"

#include "canon_math.h"
#include "lanes.h"
#include "mxfp4.h"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#define CHECK(x)                                                                                   \
  do {                                                                                             \
    hipError_t e_ = (x);                                                                           \
    if (e_ != hipSuccess) throw std::runtime_error(std::string(#x) + ": " + hipGetErrorString(e_)); \
  } while (0)

static inline int cdiv(int a, int b) { return (a + b - 1) / b; }

// ------------------------------------------------------------------ upload

// ggml block_mxfp4 (scale byte + 16 code bytes) -> separate aligned codes and scales
// A workgroup takes 256 blocks (4,352 contiguous bytes) into shared memory by coalesced 4-byte
// loads, then each thread writes its block's 16 codes as one 16-byte store and its scale (README
// step 86: one thread per block reading and writing byte by byte took 153 us per expert matrix,
// with every CU busy, while the expert cache's loads ran next to the draft; this takes 21 us)
constexpr int kUnpackGroup = 256;
__global__ void unpack_blocks_kernel(const uint8_t* src, size_t n_blocks, uint8_t* codes, uint8_t* scales) {
  __shared__ uint32_t sh[kUnpackGroup * kMxfp4BlockBytes / 4 + 1];
  const size_t g0 = (size_t)blockIdx.x * kUnpackGroup;
  const size_t nb = n_blocks - g0 < (size_t)kUnpackGroup ? n_blocks - g0 : kUnpackGroup;
  const uint8_t* s = src + g0 * kMxfp4BlockBytes;  // 4-aligned: kUnpackGroup * 17 is a multiple of 4
  const size_t bytes = nb * kMxfp4BlockBytes;
  for (size_t i = threadIdx.x; i < (bytes + 3) / 4; i += blockDim.x) {
    uint32_t v = 0;
    if (i * 4 + 4 <= bytes) v = ((const uint32_t*)s)[i];
    else
      for (size_t k = i * 4; k < bytes; k++) v |= (uint32_t)s[k] << (8 * (k - i * 4));
    sh[i] = v;
  }
  __syncthreads();
  const int t = threadIdx.x;
  if ((size_t)t < nb) {
    const uint8_t* sb = (const uint8_t*)sh + t * kMxfp4BlockBytes;
    scales[g0 + t] = sb[0];
    uint8_t c[16];
    for (int i = 0; i < 16; i++) c[i] = sb[1 + i];
    uint4 w;
    memcpy(&w, c, 16);
    ((uint4*)(codes + (g0 + t) * 16))[0] = w;
  }
}

void fp4_unpack(const uint8_t* blocks, size_t n_blocks, uint8_t* codes, uint8_t* scales, hipStream_t s) {
  if ((uintptr_t)blocks % 4 || (uintptr_t)codes % 16) throw std::runtime_error("fp4_unpack: misaligned buffers");
  unpack_blocks_kernel<<<(unsigned)((n_blocks + kUnpackGroup - 1) / kUnpackGroup), kUnpackGroup, 0, s>>>(blocks, n_blocks, codes, scales);
}

GpuMatrix fp4_upload(const void* src, int K, int N, int n_expert, hipStream_t s) {
  GpuMatrix m;
  m.N = N;
  m.K = K;
  const size_t blocks_per_expert = (size_t)N * K / kMxfp4Block;
  m.codes_stride = blocks_per_expert * 16;
  m.scales_stride = blocks_per_expert;
  CHECK(hipMalloc(&m.codes, blocks_per_expert * n_expert * 16));
  CHECK(hipMalloc(&m.scales, blocks_per_expert * n_expert));
  // through a staging buffer, 32 experts at a time
  const int chunk = 32;
  uint8_t *stage, *host;  // through pinned host memory, not straight from the mmap (expert_pool.h)
  CHECK(hipMalloc(&stage, blocks_per_expert * chunk * kMxfp4BlockBytes));
  CHECK(hipHostMalloc(&host, blocks_per_expert * chunk * kMxfp4BlockBytes, 0));
  for (int e0 = 0; e0 < n_expert; e0 += chunk) {
    const int ne = std::min(chunk, n_expert - e0);
    const size_t nb = blocks_per_expert * ne;
    CHECK(hipStreamSynchronize(s));  // the previous chunk's copy out of `host` is done
    memcpy(host, (const uint8_t*)src + blocks_per_expert * e0 * kMxfp4BlockBytes, nb * kMxfp4BlockBytes);
    CHECK(hipMemcpyAsync(stage, host, nb * kMxfp4BlockBytes, hipMemcpyHostToDevice, s));
    fp4_unpack(stage, nb, m.codes + blocks_per_expert * e0 * 16, m.scales + blocks_per_expert * e0, s);
  }
  CHECK(hipStreamSynchronize(s));
  CHECK(hipFree(stage));
  CHECK(hipHostFree(host));
  return m;
}

void fp4_free(GpuMatrix& m) {
  (void)hipFree(m.codes);
  (void)hipFree(m.scales);
  m.codes = m.scales = nullptr;
}

// ------------------------------------------------------------------ helpers

__device__ inline float e4m3_round(float v) {
  const float a = fminf(fabsf(v), 448.0f);
  if (a == 0.0f) return copysignf(0.0f, v);
  int e;
  frexpf(a, &e);
  const int binade = max(e - 1, -6);
  const float q = ldexpf(1.0f, binade - 3);
  return copysignf(fminf(rintf(a / q) * q, 448.0f), v);
}

__device__ inline float pow2_ceil(float v) {
  int e;
  const float m = frexpf(v, &e);
  return ldexpf(1.0f, m == 0.5f ? e - 1 : e);
}

// ------------------------------------------------------------------ placement-invariant (canon)
//
// canon_dot.h's specification: exact integer block sums (v_dot4_i32_i8: weights 2 w as signed
// bytes, activations as three signed 7-bit digits of 2^9 x), float(S) times the block's scale,
// 16 lanes per row (lane l: blocks l, l + 16, ...), then xor shuffles 8, 4, 2, 1. __fmul_rn /
// __fadd_rn keep the compiler from fusing what the CPU computes as a multiply and an add.

// act_quant per 32-block, then 2^9 x split into digits (natural element order) and c = s 2^-10
__global__ void canon_quant_kernel(const float* x, int8_t* d0, int8_t* d1, int8_t* d2, float* c, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const float v = i < n ? x[i] : 0.0f;
  float amax = fabsf(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
  const float sc = pow2_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
  if (i < n) {
    const int x9 = (int)(e4m3_round(fminf(fmaxf(v / sc, -448.0f), 448.0f)) * 512.0f);
    const int m = abs(x9), sg = x9 < 0 ? -1 : 1;
    d0[i] = (int8_t)(sg * (m & 127));
    d1[i] = (int8_t)(sg * ((m >> 7) & 127));
    d2[i] = (int8_t)(sg * (m >> 14));
    if ((i & 31) == 0) c[i / 32] = sc * 0x1p-10f;
  }
}

// 4 e2m1 codes (one per byte, low nibble) -> 4 signed bytes 2 w
__device__ inline int canon_w4(uint32_t n) {
  const uint32_t sel = n & 0x07070707u;
  const uint32_t pos = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, sel);  // 0 1 2 3 4 6 8 12
  const uint32_t neg = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, sel);  // their negatives
  const uint32_t m = ((n >> 3) & 0x01010101u) * 0xFFu;
  return (int)((neg & m) | (pos & ~m));
}

// one block's 32 activations as digits: [digit][low 16 / high 16 elements][4 x 4 bytes]
struct CanonX { int v[3][2][4]; };
__device__ inline CanonX canon_load(const int8_t* d0, const int8_t* d1, const int8_t* d2) {
  CanonX x;
  const int8_t* d[3] = {d0, d1, d2};
#pragma unroll
  for (int k = 0; k < 3; k++)
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int4 t = *(const int4*)(d[k] + 16 * h);
      x.v[k][h][0] = t.x; x.v[k][h][1] = t.y; x.v[k][h][2] = t.z; x.v[k][h][3] = t.w;
    }
  return x;
}

// a block's 32 weights as signed bytes 2 w: [low / high nibbles][4 x 4 bytes]
struct CanonW { int wl[4], wh[4]; };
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

// one block's exact sum: its 32 weights against the digits of its 32 activations
__device__ inline int canon_dot(const CanonW& w, const CanonX& x) {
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

struct CanonActDev { int8_t *d0, *d1, *d2; float* c; };

// the specification's sum over the 16 lanes of a row: 8 lanes apart first, 1 last
__device__ inline float canon_lane_sum(float v) {
  v = __fadd_rn(v, lane_move<DPP_ROR8>(v));
  v = __fadd_rn(v, lane_xor4(v));
  v = __fadd_rn(v, lane_move<DPP_XOR2>(v));
  return __fadd_rn(v, lane_move<DPP_XOR1>(v));
}

// R consecutive rows (codes stride K/2, scales stride nb) against n <= TB activation vectors
// (vector u at element offset off[u] of a), lane l (of 16 per row): blocks l, l + 16, ...; then
// the xor tree; out has the n vectors' sums. A weight block is read and decoded once for the n vectors (step 358), and the R
// rows share each activation load; per (row, vector) the arithmetic is the one-row specification.
template <int R, int TB>
__device__ inline void canon_rows(const uint8_t* __restrict__ wc, const uint8_t* __restrict__ ws, int nb, CanonActDev a,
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
      if (u < n) {  // (the same for the whole block of threads; a break here keeps the loop from being unrolled)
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
  for (int u = 0; u < TB; u++)
    if (u < n)
#pragma unroll
      for (int i = 0; i < R; i++) out[i][u] = canon_lane_sum(acc[i][u]);
}
constexpr int kCanonR = 2;   // rows per lane group
constexpr int kCanonTB = 8;  // pairs of one expert per block (bench-expert-tokens: 19 us a pair for a unit, 21 with 4)

// Chunks: token t = blockIdx.z uses sel's entries j < count_t (expert ids / slots, weights). Its
// rows land at (base_t + j), base_t = the counts of the tokens before it: the rows are compact.
__device__ inline int canon_count(const ExpertSel& sel, int k, int t) { return sel.count ? sel.count[t * sel.stride] : k; }
__device__ inline int canon_base(const ExpertSel& sel, int k, int t) {
  int b = 0;
  for (int u = 0; u < t; u++) b += canon_count(sel, k, u);
  return b;
}

// Step 358: the pairs (token t, entry j: pair t * k + j) of one expert in groups of up to kCanonTB,
// in the pairs' order. The first pair of a group is its leader: n[leader] = the group's size,
// tj[leader][u] = its pairs; n is 0 for every other pair and for an unused entry. A pair looks at
// every pair of the launch for its expert's: M * k loads a thread, once per launch.
struct CanonGroups { int* n; int* tj; };
__global__ void canon_groups_kernel(ExpertSel sel, int k, int M, CanonGroups g) {
  const int p = blockIdx.x * blockDim.x + threadIdx.x, t = p / k, j = p - t * k;
  if (p >= M * k) return;
  if (j >= canon_count(sel, k, t)) {
    g.n[p] = 0;
    return;
  }
  const int e = sel.ids[t * sel.stride + j];
  int r = 0, total = 0, leader = p;  // r: its expert's pairs before p
  for (int u = 0; u < M; u++) {
    const int c = canon_count(sel, k, u);
    for (int i = 0; i < c; i++)
      if (sel.ids[u * sel.stride + i] == e) {
        const int q = u * k + i;
        if (q < p) {
          if (r % kCanonTB == 0) leader = q;
          r++;
        }
        total++;
      }
  }
  if (r % kCanonTB == 0) leader = p;
  g.tj[leader * kCanonTB + r % kCanonTB] = p;
  g.n[p] = leader == p ? min(kCanonTB, total - r) : 0;
}

// A block: R rows of a group's expert against the group's tokens; the block of a pair that leads
// no group has nothing to do.
__global__ void __launch_bounds__(256) canon_gate_up_kernel(GpuMatrix gate, GpuMatrix up, ExpertSel sel, int k, CanonGroups g,
                                                            CanonActDev x, float* __restrict__ gu) {
  const int p = blockIdx.z * k + (blockIdx.y >> 1), n = g.n[p];
  if (n == 0) return;
  const GpuMatrix& m = (blockIdx.y & 1) ? up : gate;
  const int N = m.N, nb = m.K / 32, lane = threadIdx.x & 63, l = lane % 16;
  const int row = ((blockIdx.x * 4 + (threadIdx.x >> 6)) * 4 + lane / 16) * kCanonR;  // N % kCanonR == 0
  const int r = row < N ? row : N - kCanonR;
  const int e = sel.ids[blockIdx.z * sel.stride + (blockIdx.y >> 1)];
  size_t off[kCanonTB];
#pragma unroll
  for (int u = 0; u < kCanonTB; u++) off[u] = u < n ? (size_t)(g.tj[p * kCanonTB + u] / k) * m.K : 0;
  float v[kCanonR][kCanonTB];
  canon_rows<kCanonR, kCanonTB>(m.codes + (size_t)e * m.codes_stride + (size_t)r * (m.K / 2),
                                m.scales + (size_t)e * m.scales_stride + (size_t)r * nb, nb, x, off, n, l, v);
  if (row < N && l == 0)
#pragma unroll
    for (int u = 0; u < kCanonTB; u++)
      if (u < n) {
        float* y = gu + ((size_t)g.tj[p * kCanonTB + u] * 2 + (blockIdx.y & 1)) * N + row;
        for (int i = 0; i < kCanonR; i++) y[i] = v[i][u];
      }
}

// w_j * silu(min(gate, lim)) * clamp(up, +-lim) (canon_math.h), then act_quant into digits;
// i over [M][k][F] (unused entries are computed from garbage and never read)
__global__ void canon_act_kernel(const float* __restrict__ gu, ExpertSel sel, int k, float lim, int F, int n, CanonActDev a) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int tj = i / F, f = i - tj * F, t = tj / k, j = tj - t * k;
  float v = 0.0f;
  if (i < n && j < canon_count(sel, k, t)) {
    const float g = fminf(gu[(size_t)(2 * tj) * F + f], lim), u = fminf(fmaxf(gu[(size_t)(2 * tj + 1) * F + f], -lim), lim);
    v = __fmul_rn(sel.w[t * sel.stride + j], __fmul_rn(canon_silu(g), u));
  }
  float amax = fabsf(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
  const float sc = pow2_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
  if (i < n) {
    const int x9 = (int)(e4m3_round(fminf(fmaxf(v / sc, -448.0f), 448.0f)) * 512.0f);
    const int m = abs(x9), sg = x9 < 0 ? -1 : 1;
    a.d0[i] = (int8_t)(sg * (m & 127));
    a.d1[i] = (int8_t)(sg * ((m >> 7) & 127));
    a.d2[i] = (int8_t)(sg * (m >> 14));
    if ((i & 31) == 0) a.c[i / 32] = sc * 0x1p-10f;
  }
}

// base[t] = canon_base(t) for the M tokens, once (step 357: canon_down_kernel made that sum in every
// thread, up to M - 1 loads before a row's first weight)
__global__ void canon_base_kernel(ExpertSel sel, int k, int M, int* base) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < M) base[t] = canon_base(sel, k, t);
}

// a group's down rows: pair (t, j)'s at rows[base_t + j] (no sum)
__global__ void __launch_bounds__(256) canon_down_kernel(GpuMatrix down, ExpertSel sel, int k, CanonGroups g, CanonActDev a,
                                                         const int* base, float* __restrict__ rows) {
  const int p = blockIdx.z * k + blockIdx.y, n = g.n[p];
  if (n == 0) return;
  const int N = down.N, F = down.K, nb = F / 32, lane = threadIdx.x & 63, l = lane % 16;
  const int row = ((blockIdx.x * 4 + (threadIdx.x >> 6)) * 4 + lane / 16) * kCanonR;
  const int r = row < N ? row : N - kCanonR;
  const int e = sel.ids[blockIdx.z * sel.stride + blockIdx.y];
  size_t off[kCanonTB];
#pragma unroll
  for (int u = 0; u < kCanonTB; u++) off[u] = u < n ? (size_t)g.tj[p * kCanonTB + u] * F : 0;
  float v[kCanonR][kCanonTB];
  canon_rows<kCanonR, kCanonTB>(down.codes + (size_t)e * down.codes_stride + (size_t)r * (F / 2),
                                down.scales + (size_t)e * down.scales_stride + (size_t)r * nb, nb, a, off, n, l, v);
  if (row < N && l == 0)
#pragma unroll
    for (int u = 0; u < kCanonTB; u++)
      if (u < n) {
        const int tj = g.tj[p * kCanonTB + u];
        float* y = rows + (size_t)(base[tj / k] + tj % k) * N + row;
        for (int i = 0; i < kCanonR; i++) y[i] = v[i][u];
      }
}

size_t fp4_moe_canon_rows_scratch_bytes(int E, int F, int k, int M) {
  const size_t mk = (size_t)M * k;
  return (size_t)M * E * 3 + (size_t)M * E / 32 * 4 + mk * F * 4 * 2 + mk * F * 3 + mk * F / 32 * 4 + (size_t)M * 4 + mk * 4 * (1 + kCanonTB) + 256 * 12;
}

void fp4_moe_canon_rows(const GpuExperts& ex, const float* x, ExpertSel sel, int k, int M, float limit, float* rows,
                        void* scratch, hipStream_t s) {
  const int E = ex.gate.K, F = ex.gate.N;
  char* p = (char*)scratch;
  auto take = [&](size_t bytes) { char* r = p; p += (bytes + 255) / 256 * 256; return r; };
  const size_t mk = (size_t)M * k;
  CanonActDev xa = {(int8_t*)take((size_t)M * E), (int8_t*)take((size_t)M * E), (int8_t*)take((size_t)M * E),
                    (float*)take((size_t)M * E / 32 * 4)};
  float* gu = (float*)take(mk * F * 4 * 2);
  CanonActDev aa = {(int8_t*)take(mk * F), (int8_t*)take(mk * F), (int8_t*)take(mk * F), (float*)take(mk * F / 32 * 4)};
  int* base = (int*)take((size_t)M * 4);
  const CanonGroups g = {(int*)take(mk * 4), (int*)take(mk * 4 * kCanonTB)};
  canon_base_kernel<<<cdiv(M, 256), 256, 0, s>>>(sel, k, M, base);
  canon_groups_kernel<<<cdiv((int)mk, 256), 256, 0, s>>>(sel, k, M, g);
  canon_quant_kernel<<<cdiv(M * E, 256), 256, 0, s>>>(x, xa.d0, xa.d1, xa.d2, xa.c, M * E);
  canon_gate_up_kernel<<<dim3(cdiv(F, 16 * kCanonR), 2 * k, M), 256, 0, s>>>(ex.gate, ex.up, sel, k, g, xa, gu);
  canon_act_kernel<<<cdiv((int)(mk * F), 256), 256, 0, s>>>(gu, sel, k, limit, F, (int)(mk * F), aa);
  canon_down_kernel<<<dim3(cdiv(E, 16 * kCanonR), k, M), 256, 0, s>>>(ex.down, sel, k, g, aa, base, rows);
}
