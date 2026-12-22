#include <stdexcept>
#include <string>
#include "fp8_gemv.h"
#include "env.h"

#include <cstdlib>

#include <algorithm>

// ---------------------------------------------------------------- activation fake-quant

// nearest e4m3fn value (ties to even), |v| <= 448 (same rule as src/fakequant.cpp)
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

// an exactly representable e4m3 value -> its code: fp16(v * 2^-8) has the code in bits 14:7
__device__ inline uint8_t e4m3_code(float v) {
  const uint16_t h = __half_as_ushort(__float2half(v * (1.0f / 256.0f)));
  return (uint8_t)(((h >> 7) & 0x7F) | ((h >> 8) & 0x80));
}

// one thread per value, 32 lanes per block of the reference's act_quant(x, 32, "ue8m0"):
// the block's absmax by shuffles, then every lane rounds its own value
__global__ void quant_act_kernel(const float* x, uint8_t* q, float* s, int n, int b0) {
  const int i = (blockIdx.x + b0) * blockDim.x + threadIdx.x;
  const float v = i < n ? x[i] : 0.0f;
  float amax = fabsf(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
  const float sc = pow2_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
  if (i < n) {
    q[i] = e4m3_code(e4m3_round(fminf(fmaxf(v / sc, -448.0f), 448.0f)));
    if ((i & 31) == 0) s[i / 32] = sc;
  }
}

void fp8_quant_act(const float* x, uint8_t* q, float* s, int M, int K_total, hipStream_t stream) {
  const int n = M * K_total;
  const int nx = (n + 255) / 256, b1 = stall_split(nx, 1, 4);  // 4 tokens of the attention output: 512 blocks
  quant_act_kernel<<<b1, 256, 0, stream>>>(x, q, s, n, 0);
  if (b1 < nx) quant_act_kernel<<<nx - b1, 256, 0, stream>>>(x, q, s, n, b1);
}

// ---------------------------------------------------------------- GEMV

// 4 e4m3 codes -> two half2 = (code0, code1), (code2, code3), each the e4m3 value * 2^-8.
// v_perm places code i in the high byte of its 16-bit half (bits 15:8); the sign is then in
// place and the 7 magnitude bits are one position too high: shift those right by one.
__device__ inline void e4m3x4_to_half2x2(uint32_t v, uint32_t& h01, uint32_t& h23) {
  const uint32_t t01 = __builtin_amdgcn_perm(0, v, 0x010c000c);  // bytes: [0, c0, 0, c1]
  const uint32_t t23 = __builtin_amdgcn_perm(0, v, 0x030c020c);  // bytes: [0, c2, 0, c3]
  h01 = ((t01 >> 1) & 0x3F803F80u) | (t01 & 0x80008000u);
  h23 = ((t23 >> 1) & 0x3F803F80u) | (t23 & 0x80008000u);
}

__device__ inline void decode16(const uint4 v, uint32_t* h) {
  e4m3x4_to_half2x2(v.x, h[0], h[1]);
  e4m3x4_to_half2x2(v.y, h[2], h[3]);
  e4m3x4_to_half2x2(v.z, h[4], h[5]);
  e4m3x4_to_half2x2(v.w, h[6], h[7]);
}

typedef _Float16 half2_t __attribute__((ext_vector_type(2)));

__device__ inline float dot2(uint32_t a, uint32_t b, float c) {
  return __builtin_amdgcn_fdot2(__builtin_bit_cast(half2_t, a), __builtin_bit_cast(half2_t, b), c, false);
}

// A wave covers 64 / LPR row sets of R consecutive rows; LPR lanes split K for each set, each
// lane stepping 16 codes at a time. R divides 32, so the R rows share one weight scale row.
template <int LPR, int R, int M>
__global__ void __launch_bounds__(256) fp8_gemv_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                                                       int N, int K, int ST, int rpg, const uint8_t* __restrict__ xq,
                                                       const float* __restrict__ xs, float* __restrict__ y) {
  const int lane = threadIdx.x & 63;
  const int set = (blockIdx.x * (blockDim.x >> 6) + (threadIdx.x >> 6)) * (64 / LPR) + lane / LPR;
  const int row0 = set * R;
  const int l = lane % LPR;
  const bool live = row0 < N;
  const int r0 = live ? row0 : N - R;  // dead lanes still take part in the shuffles
  const int g = r0 / rpg;              // R rows never straddle a group (rpg is a multiple of 32)
  const int K_total = K * (N / rpg);
  const uint8_t* wr = w + (size_t)r0 * ST;
  const uint8_t* sr = ws + (size_t)(r0 / 32) * (K / 32);
  const uint8_t* xr = xq + (size_t)g * K;
  const float* xsr = xs + (size_t)g * (K / 32);
  float acc[R][M];
#pragma unroll
  for (int i = 0; i < R; i++)
#pragma unroll
    for (int m = 0; m < M; m++) acc[i][m] = 0.0f;

  for (int k = l * 16; k < K; k += LPR * 16) {
    uint32_t hx[M][8];
    float sx[M];
#pragma unroll
    for (int m = 0; m < M; m++) {
      decode16(*(const uint4*)(xr + (size_t)m * K_total + k), hx[m]);
      sx[m] = xsr[(size_t)m * (K_total / 32) + k / 32];
    }
    const float wscale = __uint_as_float((uint32_t)sr[k / 32] << 23) * 65536.0f;  // 2^(e-127), times the 2^16 undone
#pragma unroll
    for (int i = 0; i < R; i++) {
      uint32_t hw[8];
      decode16(*(const uint4*)(wr + (size_t)i * ST + k), hw);
#pragma unroll
      for (int m = 0; m < M; m++) {
        float p = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; j++) p = dot2(hw[j], hx[m][j], p);
        acc[i][m] += p * (wscale * sx[m]);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < R; i++)
#pragma unroll
    for (int m = 0; m < M; m++) {
      float v = acc[i][m];
#pragma unroll
      for (int o = LPR / 2; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
      if (live && l == 0) y[(size_t)m * N + row0 + i] = v;
    }
}

// Several inputs (M >= 2). A one-input call is bound by memory; with M inputs the old loop
// was bound by arithmetic, and mostly by decoding: every row set decoded all M inputs again
// (~240 of ~350 instructions per step at M = 6). Here the block decodes each tile of the inputs
// once, into shared memory as fp16 (low and high halves of every 16 codes in two arrays, so a
// lane's 16-byte reads are consecutive across lanes); a lane then decodes its R weight rows and
// reuses each input's fp16 values for all of them.
// Same work split, same per-lane order of k steps and the same per-element expression as
// fp8_gemv_kernel, so every row's result is bit-identical to a one-input call. A block's rows
// lie in one group.
template <int LPR, int R, int M>
__global__ void __launch_bounds__(256) fp8_gemv_lds_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                                                           int N, int K, int ST, int rpg, const uint8_t* __restrict__ xq,
                                                           const float* __restrict__ xs, float* __restrict__ y) {
  constexpr int KT = 1024, ROWS = 4 * (64 / LPR) * R;
  __shared__ uint4 xlo[M][KT / 16], xhi[M][KT / 16];  // fp16 of codes 0-7 / 8-15 of each 16
  __shared__ float st[M][KT / 32];
  const int lane = threadIdx.x & 63;
  const int set = (blockIdx.x * (blockDim.x >> 6) + (threadIdx.x >> 6)) * (64 / LPR) + lane / LPR;
  const int row0 = set * R;
  const int l = lane % LPR;
  const bool live = row0 < N;
  const int r0 = live ? row0 : N - R;  // dead lanes still load tiles and take part in the shuffles
  const int g = (blockIdx.x * ROWS) / rpg;
  const int K_total = K * (N / rpg);
  const uint8_t* wr = w + (size_t)r0 * ST;
  const uint8_t* sr = ws + (size_t)(r0 / 32) * (K / 32);
  const uint8_t* xg = xq + (size_t)g * K;
  const float* xsg = xs + (size_t)g * (K / 32);
  float acc[R][M];
#pragma unroll
  for (int i = 0; i < R; i++)
#pragma unroll
    for (int m = 0; m < M; m++) acc[i][m] = 0.0f;

  for (int k0 = 0; k0 < K; k0 += KT) {
    const int kn = min(KT, K - k0);  // a multiple of LPR * 16, as K and KT are
    __syncthreads();                 // the previous tile is consumed
    for (int i = threadIdx.x; i < M * (kn / 16); i += blockDim.x) {
      const int m = i / (kn / 16), j = i % (kn / 16);
      uint32_t h[8];
      decode16(*(const uint4*)(xg + (size_t)m * K_total + k0 + j * 16), h);
      xlo[m][j] = make_uint4(h[0], h[1], h[2], h[3]);
      xhi[m][j] = make_uint4(h[4], h[5], h[6], h[7]);
    }
    for (int i = threadIdx.x; i < M * (kn / 32); i += blockDim.x) {
      const int m = i / (kn / 32), j = i % (kn / 32);
      st[m][j] = xsg[(size_t)m * (K_total / 32) + k0 / 32 + j];
    }
    __syncthreads();
    for (int k = k0 + l * 16; k < k0 + kn; k += LPR * 16) {  // this lane's steps, in order
      const float wscale = __uint_as_float((uint32_t)sr[k / 32] << 23) * 65536.0f;
      uint32_t hw[R][8];
#pragma unroll
      for (int i = 0; i < R; i++) decode16(*(const uint4*)(wr + (size_t)i * ST + k), hw[i]);
      const int j = (k - k0) / 16;
#pragma unroll
      for (int m = 0; m < M; m++) {
        const uint4 a = xlo[m][j], b = xhi[m][j];
        const uint32_t hx[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        const float sc = wscale * st[m][(k - k0) / 32];
#pragma unroll
        for (int i = 0; i < R; i++) {
          float p = 0.0f;
#pragma unroll
          for (int e = 0; e < 8; e++) p = dot2(hw[i][e], hx[e], p);
          acc[i][m] += p * sc;
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < R; i++)
#pragma unroll
    for (int m = 0; m < M; m++) {
      float v = acc[i][m];
#pragma unroll
      for (int o = LPR / 2; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
      if (live && l == 0) y[(size_t)m * N + row0 + i] = v;
    }
}

// Several inputs on 64-lane rows (README step 104): the rows' work split over P physical lanes
// as in fp8_gemv_lds_kernel, the additions kept in the 64-lane order. Physical lane l of a row
// carries V = 64 / P of the specification's 64 partial sums, those of lanes l, l + P, l + 2 P, ...:
// in a 1024-code tile its step s is spec lane l + s P's one step there (k0 + 16 (l + s P)), added
// to accumulator s. At the end the tree's first levels (lanes 32, 16, ... P apart) are sums inside
// the lane, the rest the shuffles over P lanes. Same expression per step as fp8_gemv_kernel:
// bit-identical to a one-input call. K a multiple of 1024; a block's rows lie in one group.
template <int P, int R, int M>
__global__ void __launch_bounds__(256) fp8_gemv_virt_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                                                            int N, int K, int ST, int rpg, const uint8_t* __restrict__ xq,
                                                            const float* __restrict__ xs, float* __restrict__ y) {
  constexpr int KT = 1024, V = 64 / P, ROWS = 4 * (64 / P) * R;
  __shared__ uint4 xlo[M][KT / 16], xhi[M][KT / 16];
  __shared__ float st[M][KT / 32];
  const int lane = threadIdx.x & 63;
  const int set = (blockIdx.x * (blockDim.x >> 6) + (threadIdx.x >> 6)) * (64 / P) + lane / P;
  const int row0 = set * R;
  const int l = lane % P;
  const bool live = row0 < N;
  const int r0 = live ? row0 : N - R;
  const int g = (blockIdx.x * ROWS) / rpg;
  const int K_total = K * (N / rpg);
  const uint8_t* wr = w + (size_t)r0 * ST;
  const uint8_t* sr = ws + (size_t)(r0 / 32) * (K / 32);
  const uint8_t* xg = xq + (size_t)g * K;
  const float* xsg = xs + (size_t)g * (K / 32);
  float acc[V][R][M];
#pragma unroll
  for (int s = 0; s < V; s++)
#pragma unroll
    for (int i = 0; i < R; i++)
#pragma unroll
      for (int m = 0; m < M; m++) acc[s][i][m] = 0.0f;

  for (int k0 = 0; k0 < K; k0 += KT) {
    __syncthreads();
    for (int i = threadIdx.x; i < M * (KT / 16); i += blockDim.x) {
      const int m = i / (KT / 16), j = i % (KT / 16);
      uint32_t h[8];
      decode16(*(const uint4*)(xg + (size_t)m * K_total + k0 + j * 16), h);
      xlo[m][j] = make_uint4(h[0], h[1], h[2], h[3]);
      xhi[m][j] = make_uint4(h[4], h[5], h[6], h[7]);
    }
    for (int i = threadIdx.x; i < M * (KT / 32); i += blockDim.x) {
      const int m = i / (KT / 32), j = i % (KT / 32);
      st[m][j] = xsg[(size_t)m * (K_total / 32) + k0 / 32 + j];
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < V; s++) {
      const int j = l + s * P, k = k0 + j * 16;  // spec lane j's step of this tile
      const float wscale = __uint_as_float((uint32_t)sr[k / 32] << 23) * 65536.0f;
      uint32_t hw[R][8];
#pragma unroll
      for (int i = 0; i < R; i++) decode16(*(const uint4*)(wr + (size_t)i * ST + k), hw[i]);
#pragma unroll
      for (int m = 0; m < M; m++) {
        const uint4 a = xlo[m][j], b = xhi[m][j];
        const uint32_t hx[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        const float sc = wscale * st[m][j / 2];
#pragma unroll
        for (int i = 0; i < R; i++) {
          float p = 0.0f;
#pragma unroll
          for (int e = 0; e < 8; e++) p = dot2(hw[i][e], hx[e], p);
          acc[s][i][m] += p * sc;
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < R; i++)
#pragma unroll
    for (int m = 0; m < M; m++) {
#pragma unroll
      for (int o = V / 2; o > 0; o >>= 1)  // the tree's levels 32 ... P lanes apart
#pragma unroll
        for (int s = 0; s < o; s++) acc[s][i][m] += acc[s + o][i][m];
      float v = acc[0][i][m];
#pragma unroll
      for (int o = P / 2; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
      if (live && l == 0) y[(size_t)m * N + row0 + i] = v;
    }
}

template <int P, int R>
static bool launch_virt(const uint8_t* w, const uint8_t* ws, int N, int K, int ST, int rpg, Fp8Act x, int M, float* y,
                        hipStream_t stream) {
  const int rows_per_block = 4 * (64 / P) * R;
  if (K % 1024 || rpg % rows_per_block || M < 2 || M > 8) return false;
  const dim3 grid((N + rows_per_block - 1) / rows_per_block), block(256);
  switch (M) {
#define CASE(m) case m: fp8_gemv_virt_kernel<P, R, m><<<grid, block, 0, stream>>>(w, ws, N, K, ST, rpg, x.q, x.s, y); break;
    CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
#undef CASE
    default: throw std::runtime_error("fp8_gemv: " + std::to_string(M) + " inputs (a call takes 1..8)");
  }
  return true;
}

bool fp8_gemv_virt(const uint8_t* w, const uint8_t* w_scale, int N, int K, int rows_per_group, Fp8Act x, int M,
                   float* y, hipStream_t stream, int phys, int r, int w_stride) {
  const int ST = w_stride ? w_stride : K;
#define V(P_, R_) if (phys == P_ && r == R_) return launch_virt<P_, R_>(w, w_scale, N, K, ST, rows_per_group, x, M, y, stream);
  V(8, 1) V(8, 2) V(16, 1) V(16, 2) V(16, 4) V(32, 1) V(32, 2) V(32, 4)
#undef V
  return false;
}

// Many inputs (prompt chunks): the same per-element arithmetic as fp8_gemv_kernel for the same
// lanes-per-row split, so every result is bit-identical to a one-input fp8_gemv call. A block
// takes MT inputs (blockIdx.y picks the tile), decodes their K tile into shared memory once, and
// every lane reuses each input's fp16 values for its R weight rows and each decoded weight row
// for the MT inputs. A lane takes the steps that are its own in the specification (k = 16 l mod
// 16 LPR), in increasing order, whatever the K tile.
// MINB: blocks per CU the compiler must allow (caps registers; 3: 2 rows x 16 inputs at 3 blocks)
template <int LPR, int R, int MT, int MINB>
__global__ void __launch_bounds__(256, MINB) fp8_gemm_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                                                       int N, int K, int ST, int rpg, int M, const uint8_t* __restrict__ xq,
                                                       const float* __restrict__ xs, float* __restrict__ y) {
  // K tile: at least one lane stride, so every lane has a step in every tile
  constexpr int S = LPR * 16, KT = S > 512 ? S : 512, ROWS = 4 * (64 / LPR) * R;
  __shared__ uint4 xlo[MT][KT / 16], xhi[MT][KT / 16];
  __shared__ float st[MT][KT / 32];
  const int lane = threadIdx.x & 63;
  const int set = (blockIdx.x * (blockDim.x >> 6) + (threadIdx.x >> 6)) * (64 / LPR) + lane / LPR;
  const int row0 = set * R;
  const int l = lane % LPR;
  const bool live = row0 < N;
  const int r0 = live ? row0 : N - R;
  const int g = (blockIdx.x * ROWS) / rpg;
  const int K_total = K * (N / rpg);
  const int m0 = blockIdx.y * MT, mc = min(MT, M - m0);
  const uint8_t* wr = w + (size_t)r0 * ST;
  const uint8_t* sr = ws + (size_t)(r0 / 32) * (K / 32);
  const uint8_t* xg = xq + (size_t)m0 * K_total + (size_t)g * K;
  const float* xsg = xs + (size_t)m0 * (K_total / 32) + (size_t)g * (K / 32);
  float acc[R][MT];
#pragma unroll
  for (int i = 0; i < R; i++)
#pragma unroll
    for (int m = 0; m < MT; m++) acc[i][m] = 0.0f;
  for (int k0 = 0; k0 < K; k0 += KT) {
    const int kn = min(KT, K - k0);
    __syncthreads();
    for (int i = threadIdx.x; i < MT * (kn / 16); i += blockDim.x) {
      const int m = i / (kn / 16), j = i % (kn / 16);
      uint32_t hh[8] = {};
      if (m < mc) decode16(*(const uint4*)(xg + (size_t)m * K_total + k0 + j * 16), hh);
      xlo[m][j] = make_uint4(hh[0], hh[1], hh[2], hh[3]);
      xhi[m][j] = make_uint4(hh[4], hh[5], hh[6], hh[7]);
    }
    for (int i = threadIdx.x; i < MT * (kn / 32); i += blockDim.x) {
      const int m = i / (kn / 32), j = i % (kn / 32);
      st[m][j] = m < mc ? xsg[(size_t)m * (K_total / 32) + k0 / 32 + j] : 0.0f;
    }
    __syncthreads();
    const int first = k0 + (((l * 16 - k0) % S) + S) % S;  // this lane's first step in the tile
    for (int k = first; k < k0 + kn; k += S) {
      const float wscale = __uint_as_float((uint32_t)sr[k / 32] << 23) * 65536.0f;
      uint32_t hw[R][8];
#pragma unroll
      for (int i = 0; i < R; i++) decode16(*(const uint4*)(wr + (size_t)i * ST + k), hw[i]);
      const int j = (k - k0) / 16;
#pragma unroll
      for (int m = 0; m < MT; m++) {
        const uint4 a = xlo[m][j], b = xhi[m][j];
        const uint32_t hx[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        const float sc = wscale * st[m][(k - k0) / 32];
#pragma unroll
        for (int i = 0; i < R; i++) {
          float p = 0.0f;
#pragma unroll
          for (int e = 0; e < 8; e++) p = dot2(hw[i][e], hx[e], p);
          acc[i][m] += p * sc;
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < R; i++)
#pragma unroll
    for (int m = 0; m < MT; m++) {
      float v = acc[i][m];
#pragma unroll
      for (int o = LPR / 2; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
      if (live && l == 0 && m < mc) y[(size_t)(m0 + m) * N + row0 + i] = v;
    }
}

// README step 226. Many inputs over 64-lane rows, the layout of fp8_gemv_virt_kernel: a row's 64
// specification lanes on P physical lanes (V = 64 / P accumulators each), so a block covers
// 4 * V * R rows and the decoded tile of MT inputs is shared by that many more rows. blockIdx.y
// picks the input tile. Every result bit-identical to a one-input call: the same steps per
// specification lane in increasing order, the same tree. K a multiple of 1024.
template <int P, int R, int MT>
__global__ void __launch_bounds__(256) fp8_gemm_virt_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                                                            int N, int K, int ST, int rpg, int M, const uint8_t* __restrict__ xq,
                                                            const float* __restrict__ xs, float* __restrict__ y) {
  constexpr int KT = 1024, V = 64 / P, ROWS = 4 * (64 / P) * R;
  __shared__ uint4 xlo[MT][KT / 16], xhi[MT][KT / 16];
  __shared__ float st[MT][KT / 32];
  const int lane = threadIdx.x & 63;
  const int set = (blockIdx.x * (blockDim.x >> 6) + (threadIdx.x >> 6)) * (64 / P) + lane / P;
  const int row0 = set * R;
  const int l = lane % P;
  const bool live = row0 < N;
  const int r0 = live ? row0 : N - R;
  const int g = (blockIdx.x * ROWS) / rpg;
  const int K_total = K * (N / rpg);
  const int m0 = blockIdx.y * MT, mc = min(MT, M - m0);
  const uint8_t* wr = w + (size_t)r0 * ST;
  const uint8_t* sr = ws + (size_t)(r0 / 32) * (K / 32);
  const uint8_t* xg = xq + (size_t)m0 * K_total + (size_t)g * K;
  const float* xsg = xs + (size_t)m0 * (K_total / 32) + (size_t)g * (K / 32);
  float acc[V][R][MT];
#pragma unroll
  for (int s = 0; s < V; s++)
#pragma unroll
    for (int i = 0; i < R; i++)
#pragma unroll
      for (int m = 0; m < MT; m++) acc[s][i][m] = 0.0f;

  for (int k0 = 0; k0 < K; k0 += KT) {
    __syncthreads();
    for (int i = threadIdx.x; i < MT * (KT / 16); i += blockDim.x) {
      const int m = i / (KT / 16), j = i % (KT / 16);
      uint32_t h[8] = {};
      if (m < mc) decode16(*(const uint4*)(xg + (size_t)m * K_total + k0 + j * 16), h);
      xlo[m][j] = make_uint4(h[0], h[1], h[2], h[3]);
      xhi[m][j] = make_uint4(h[4], h[5], h[6], h[7]);
    }
    for (int i = threadIdx.x; i < MT * (KT / 32); i += blockDim.x) {
      const int m = i / (KT / 32), j = i % (KT / 32);
      st[m][j] = m < mc ? xsg[(size_t)m * (K_total / 32) + k0 / 32 + j] : 0.0f;
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < V; s++) {
      const int j = l + s * P, k = k0 + j * 16;  // spec lane j's step of this tile
      const float wscale = __uint_as_float((uint32_t)sr[k / 32] << 23) * 65536.0f;
      uint32_t hw[R][8];
#pragma unroll
      for (int i = 0; i < R; i++) decode16(*(const uint4*)(wr + (size_t)i * ST + k), hw[i]);
#pragma unroll
      for (int m = 0; m < MT; m++) {
        const uint4 a = xlo[m][j], b = xhi[m][j];
        const uint32_t hx[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        const float sc = wscale * st[m][j / 2];
#pragma unroll
        for (int i = 0; i < R; i++) {
          float p = 0.0f;
#pragma unroll
          for (int e = 0; e < 8; e++) p = dot2(hw[i][e], hx[e], p);
          acc[s][i][m] += p * sc;
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < R; i++)
#pragma unroll
    for (int m = 0; m < MT; m++) {
#pragma unroll
      for (int o = V / 2; o > 0; o >>= 1)  // the tree's levels 32 ... P lanes apart
#pragma unroll
        for (int s = 0; s < o; s++) acc[s][i][m] += acc[s + o][i][m];
      float v = acc[0][i][m];
#pragma unroll
      for (int o = P / 2; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
      if (live && l == 0 && m < mc) y[(size_t)(m0 + m) * N + row0 + i] = v;
    }
}

template <int P, int R, int MT>
static bool launch_gemm_virt(const uint8_t* w, const uint8_t* ws, int N, int K, int ST, int rpg, Fp8Act x, int M, float* y,
                             hipStream_t stream) {
  const int rows_per_block = 4 * (64 / P) * R;
  if (K % 1024 || rpg % rows_per_block) return false;
  const dim3 grid((N + rows_per_block - 1) / rows_per_block, (M + MT - 1) / MT), block(256);
  fp8_gemm_virt_kernel<P, R, MT><<<grid, block, 0, stream>>>(w, ws, N, K, ST, rpg, M, x.q, x.s, y);
  return true;
}

bool fp8_gemm_virt(const uint8_t* w, const uint8_t* w_scale, int N, int K, int rows_per_group, Fp8Act x, int M,
                   float* y, hipStream_t stream, int phys, int r, int mt, int w_stride) {
  const int ST = w_stride ? w_stride : K;
  if (fp8_lpr(N, K) != 64) return false;
#define V(P_, R_, MT_) if (phys == P_ && r == R_ && mt == MT_) return launch_gemm_virt<P_, R_, MT_>(w, w_scale, N, K, ST, rows_per_group, x, M, y, stream);
  V(8, 1, 8) V(8, 2, 8) V(16, 1, 8) V(16, 2, 8) V(16, 1, 16) V(32, 1, 8) V(32, 2, 8) V(32, 1, 16) V(32, 2, 16) V(32, 4, 8) V(32, 2, 4) V(32, 2, 12) V(32, 2, 6)
#undef V
  return false;
}

// Step 363. A prompt unit's inputs over 64-lane rows: fp8_gemm_virt_kernel's sums (32 physical lanes, 2
// rows per lane group), in a shape that waits less for memory:
//   - blocks of 8 waves, so 32 rows share a decoded input tile, and tiles of 16 inputs, so a pass over
//     the weights serves 16; a tile is 512 codes of K, or two blocks would not fit a CU's shared memory;
//   - a step's weights are requested one step ahead and a tile's inputs one tile ahead (held in
//     registers), so they arrive while the waves compute;
//   - the empty asm statements end what may be reordered: without them the compiler moves the shared
//     memory's reads of all inputs to the front, needs over 128 registers and spills (8 times slower:
//     tests/kernel_regs_check.py looks for that).
// Every result is bit-identical to a one-input call: the same steps per specification lane in
// increasing order, the same tree. K a multiple of 1024, a block's 32 rows in one group.
constexpr int AH_NT = 512, AH_P = 32, AH_R = 2, AH_MT = 16, AH_KT = 512, AH_ROWS = AH_NT / AH_P * AH_R;
__global__ void __launch_bounds__(AH_NT) fp8_gemm_ahead_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                                                               int N, int K, int ST, int rpg, int M, const uint8_t* __restrict__ xq,
                                                               const float* __restrict__ xs, float* __restrict__ y) {
  constexpr int NT = AH_NT, P = AH_P, R = AH_R, MT = AH_MT, KT = AH_KT, V = 64 / P;
  static_assert(KT == P * 16 && MT * (KT / 16) == NT);  // one step per lane in a tile; one read of 16 codes per thread fills it
  __shared__ uint4 xlo[MT][KT / 16], xhi[MT][KT / 16];
  __shared__ float st[MT][KT / 32];
  const int tid = threadIdx.x, l = tid % P;
  const int row0 = (blockIdx.x * (NT / P) + tid / P) * R;
  const bool live = row0 < N;
  const int r0 = live ? row0 : N - R;
  const int g = (blockIdx.x * AH_ROWS) / rpg;
  const int K_total = K * (N / rpg);
  const int m0 = blockIdx.y * MT, mc = min(MT, M - m0);
  const uint8_t* wr = w + (size_t)r0 * ST;
  const uint8_t* sr = ws + (size_t)(r0 / 32) * (K / 32);
  const uint8_t* xg = xq + (size_t)m0 * K_total + (size_t)g * K;
  const float* xsg = xs + (size_t)m0 * (K_total / 32) + (size_t)g * (K / 32);
  float acc[V][R][MT];
#pragma unroll
  for (int s = 0; s < V; s++)
#pragma unroll
    for (int i = 0; i < R; i++)
#pragma unroll
      for (int m = 0; m < MT; m++) acc[s][i][m] = 0.0f;

  // this thread's part of a tile: 16 codes of one input, and one scale (the first half of the threads)
  const int xm = tid / (KT / 16), xj = tid % (KT / 16), sm = tid / (KT / 32), sj = tid % (KT / 32);
  uint4 x_next, w_next[R];
  float xs_next;
  uint32_t ws_next;
  auto request_x = [&](int k0) {
    x_next = xm < mc ? *(const uint4*)(xg + (size_t)xm * K_total + k0 + xj * 16) : make_uint4(0, 0, 0, 0);
    xs_next = sm < mc ? xsg[(size_t)sm * (K_total / 32) + k0 / 32 + sj] : 0.0f;
  };
  auto request_w = [&](int k) {
#pragma unroll
    for (int i = 0; i < R; i++) w_next[i] = *(const uint4*)(wr + (size_t)i * ST + k);
    ws_next = sr[k / 32];
  };
  request_x(0);
  request_w(l * 16);
  for (int kk = 0; kk < K; kk += V * KT) {
#pragma unroll
    for (int s = 0; s < V; s++) {  // a tile is one step of the specification lanes s * P ... s * P + P - 1
      const int k0 = kk + s * KT;
      uint32_t hd[8];
      decode16(x_next, hd);
      __syncthreads();
      xlo[xm][xj] = make_uint4(hd[0], hd[1], hd[2], hd[3]);
      xhi[xm][xj] = make_uint4(hd[4], hd[5], hd[6], hd[7]);
      if (sm < MT) st[sm][sj] = xs_next;
      __syncthreads();
      // after the last tile the last one again: a read nobody uses
      request_x(min(k0 + KT, K - KT));
      asm volatile("" : : : "memory");
      const float wscale = __uint_as_float(ws_next << 23) * 65536.0f;
      uint32_t hw[R][8];
#pragma unroll
      for (int i = 0; i < R; i++) decode16(w_next[i], hw[i]);
      asm volatile("" : : "v"(hw[0][0]) : "memory");
      request_w(min(k0 + l * 16 + KT, K - 16));
      asm volatile("" : : : "memory");
#pragma unroll
      for (int m = 0; m < MT; m++) {
        const uint4 a = xlo[m][l], b = xhi[m][l];
        const uint32_t hx[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        const float sc = wscale * st[m][l / 2];
#pragma unroll
        for (int i = 0; i < R; i++) {
          float p = 0.0f;
#pragma unroll
          for (int e = 0; e < 8; e++) p = dot2(hw[i][e], hx[e], p);
          acc[s][i][m] += p * sc;
        }
        if (m % 8 == 7) {
#pragma unroll
          for (int f = m - 7; f <= m; f++)
#pragma unroll
            for (int i = 0; i < R; i++) asm volatile("" : "+v"(acc[s][i][f]) : : "memory");
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < R; i++)
#pragma unroll
    for (int m = 0; m < MT; m++) {
      float v = acc[0][i][m] + acc[1][i][m];  // the tree's level 32 lanes apart
#pragma unroll
      for (int o = P / 2; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
      if (live && l == 0 && m < mc) y[(size_t)(m0 + m) * N + row0 + i] = v;
    }
}

bool fp8_gemm_ahead(const uint8_t* w, const uint8_t* w_scale, int N, int K, int rows_per_group, Fp8Act x, int M,
                    float* y, hipStream_t stream, int w_stride) {
  if (fp8_lpr(N, K) != 64 || K % 1024 || rows_per_group % AH_ROWS) return false;
  const dim3 grid((N + AH_ROWS - 1) / AH_ROWS, (M + AH_MT - 1) / AH_MT);
  fp8_gemm_ahead_kernel<<<grid, AH_NT, 0, stream>>>(w, w_scale, N, K, w_stride ? w_stride : K, rows_per_group, M, x.q, x.s, y);
  return true;
}

template <int LPR, int R>
static void launch_r(const uint8_t* w, const uint8_t* ws, int N, int K, int ST, int rpg, Fp8Act x, int M, float* y,
                     hipStream_t stream) {
  const int rows_per_block = 4 * (64 / LPR) * R;  // 4 waves
  const dim3 grid((N + rows_per_block - 1) / rows_per_block), block(256);
  // several inputs, rows split over 8 or 16 lanes: through shared memory (results/bench-fp8-multi.txt;
  // with 64 lanes per row a block covers too few rows to pay for decoding the tiles)
  if (M >= 2 && LPR <= 16 && rpg % rows_per_block == 0) {
    switch (M) {
#define CASE(m) case m: fp8_gemv_lds_kernel<LPR, R, m><<<grid, block, 0, stream>>>(w, ws, N, K, ST, rpg, x.q, x.s, y); break;
      CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
#undef CASE
    default: throw std::runtime_error("fp8_gemv: " + std::to_string(M) + " inputs (a call takes 1..8)");
    }
    return;
  }
  switch (M) {
#define CASE(m) case m: fp8_gemv_kernel<LPR, R, m><<<grid, block, 0, stream>>>(w, ws, N, K, ST, rpg, x.q, x.s, y); break;
    CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
#undef CASE
    default: throw std::runtime_error("fp8_gemv: " + std::to_string(M) + " inputs (a call takes 1..8)");
  }
}

template <int LPR>
static void launch_lpr(const uint8_t* w, const uint8_t* ws, int N, int K, int ST, int rpg, Fp8Act x, int M, float* y,
                       hipStream_t stream, int r) {
  switch (r) {
    case 8: launch_r<LPR, 8>(w, ws, N, K, ST, rpg, x, M, y, stream); break;
    case 4: launch_r<LPR, 4>(w, ws, N, K, ST, rpg, x, M, y, stream); break;
    case 2: launch_r<LPR, 2>(w, ws, N, K, ST, rpg, x, M, y, stream); break;
    default: launch_r<LPR, 1>(w, ws, N, K, ST, rpg, x, M, y, stream); break;
  }
}

int fp8_row_stride(int K) {
  return K % 4096 == 0 ? K + 64 : K;
}

// the lanes-per-row split for a shape: it fixes the order of every output's fp32 additions
int fp8_lpr(int N, int K) {
  // from the sweep in results/bench-fp8-sweep.txt: at most ~10 16-byte steps per lane; all 64
  // lanes once K >= 4096
  int lpr = 8;
  while (lpr < 64 && K / (lpr * 16) > 10) lpr *= 2;
  if (K >= 4096) lpr = 64;
  // then keep >= 1024 waves in flight (16 per CU) when the rows are few
  while (lpr < 64 && (int64_t)N * lpr / 64 < 1024 && K % (2 * lpr * 16) == 0) lpr *= 2;
  return lpr;
}

template <int LPR, int R, int MT, int MINB>
static bool launch_gemm(const uint8_t* w, const uint8_t* ws, int N, int K, int ST, int rpg, Fp8Act x, int M, float* y,
                        hipStream_t stream) {
  const int rows_per_block = 4 * (64 / LPR) * R;
  if (rpg % rows_per_block) return false;  // a block's rows must lie in one group
  const dim3 grid((N + rows_per_block - 1) / rows_per_block, (M + MT - 1) / MT), block(256);
  fp8_gemm_kernel<LPR, R, MT, MINB><<<grid, block, 0, stream>>>(w, ws, N, K, ST, rpg, M, x.q, x.s, y);
  return true;
}

template <int LPR>
static bool gemm_lpr(const uint8_t* w, const uint8_t* ws, int N, int K, int ST, int rpg, Fp8Act x, int M, float* y,
                     hipStream_t stream, int r, int mt, int minb) {
#define G(R_, MT_, MINB_) if (r == R_ && mt == MT_ && minb == MINB_) return launch_gemm<LPR, R_, MT_, MINB_>(w, ws, N, K, ST, rpg, x, M, y, stream);
  G(2, 8, 1) G(2, 8, 2) G(2, 16, 1) G(2, 16, 3) G(4, 8, 1) G(4, 8, 2) G(4, 16, 1) G(4, 16, 2)
#undef G
  return false;
}

void fp8_gemm_cfg(const uint8_t* w, const uint8_t* w_scale, int N, int K, int rows_per_group, Fp8Act x, int M,
                  float* y, hipStream_t stream, int r, int mt, int minb, int w_stride) {
  const int lpr = fp8_lpr(N, K), ST = w_stride ? w_stride : K;
  // built-in choice (results/prefill/bench-fp8-gemm*.txt): 64-lane rows 2 rows x 8 inputs; 8- and
  // 16-lane rows 2 x 16 at 3 blocks per CU
  if (r == 0 && mt == 0) {
    // 64-lane rows: step 363's kernel, or (DS_FP8_AHEAD=0) step 226's at 32 physical lanes, 2 rows, tiles
    // of 8 (bench-fp8 --gemm-virt). The same bits.
    static const bool ahead = env_int("DS_FP8_AHEAD", 1) != 0;
    // Below 64 inputs its large blocks are too few to fill the die on the small matrices.
    if (ahead && M >= 64 && fp8_gemm_ahead(w, w_scale, N, K, rows_per_group, x, M, y, stream, w_stride)) return;
    if (lpr == 64 && fp8_gemm_virt(w, w_scale, N, K, rows_per_group, x, M, y, stream, 32, 2, 8, w_stride)) return;
    r = 2;
    mt = lpr == 64 ? 8 : 16;
    minb = lpr == 64 ? 1 : 3;
  }
  if (minb == 0) minb = 1;
  bool ok = false;
  switch (lpr) {
    case 64: ok = gemm_lpr<64>(w, w_scale, N, K, ST, rows_per_group, x, M, y, stream, r, mt, minb); break;
    case 32: ok = gemm_lpr<32>(w, w_scale, N, K, ST, rows_per_group, x, M, y, stream, r, mt, minb); break;
    case 16: ok = gemm_lpr<16>(w, w_scale, N, K, ST, rows_per_group, x, M, y, stream, r, mt, minb); break;
    default: ok = gemm_lpr<8>(w, w_scale, N, K, ST, rows_per_group, x, M, y, stream, r, mt, minb); break;
  }
  if (!ok)  // no instance for this split: slices of 8 through the GEMV (the same bits)
    for (int m0 = 0; m0 < M; m0 += 8)
      fp8_gemv(w, w_scale, N, K, rows_per_group, Fp8Act{x.q + (size_t)m0 * K * (N / rows_per_group), x.s + (size_t)m0 * K * (N / rows_per_group) / 32},
               std::min(8, M - m0), y + (size_t)m0 * N, stream, w_stride);
}

void fp8_gemm(const uint8_t* w, const uint8_t* w_scale, int N, int K, int rows_per_group, Fp8Act x, int M, float* y,
              hipStream_t stream, int w_stride) {
  fp8_gemm_cfg(w, w_scale, N, K, rows_per_group, x, M, y, stream, 0, 0, 0, w_stride);
}

// 64-lane rows at 3-8 inputs: the physical lanes per row and rows per lane group of
// fp8_gemv_virt, as measured (bench-fp8 --virt, results/decode-next/fp8-virt.txt); false: the
// 64-lane kernel is as fast or faster (2 inputs; few rows). The choice does not touch the bits.
static bool virt_choice(int N, int K, int M, int& phys, int& r) {
  struct C { int phys, r; };
  static const C none = {0, 0};
  //                         M = 3        4        5        6        7        8
  static const C out_a[6] = {{32, 2}, {16, 4}, {32, 2}, {16, 1}, {8, 2}, {32, 2}};   // 8192 x 4096
  static const C out_b[6] = {{32, 4}, {16, 2}, {32, 2}, {32, 2}, {32, 2}, {32, 2}};  // 5120 x 8192
  static const C many[6] = {{32, 2}, {32, 2}, {32, 2}, {16, 1}, {32, 2}, {32, 2}};   // engram: 25600 x 6144
  static const C mid[6] = {{32, 1}, {32, 1}, {32, 1}, {16, 1}, {32, 2}, {16, 1}};    // shared gate / up: 2304 x 5120
  static const C few[6] = {{32, 1}, {32, 1}, none, {32, 1}, {32, 1}, {32, 1}};       // query A: 1280 x 5120
  if (M < 3 || M > 8 || N < 1024) return false;
  const C c = (N >= 4096 ? (K == 4096 ? out_a : K == 8192 ? out_b : many) : N >= 2048 ? mid : few)[M - 3];
  phys = c.phys;
  r = c.r;
  return c.phys != 0;
}

void fp8_gemv_cfg(const uint8_t* w, const uint8_t* w_scale, int N, int K, int rows_per_group, Fp8Act x, int M,
                  float* y, hipStream_t stream, int lpr, int r, int w_stride) {
  const int ST = w_stride ? w_stride : K;
  int vp, vr;
  if (lpr == 0 && r == 0 && fp8_lpr(N, K) == 64 && virt_choice(N, K, M, vp, vr) &&
      fp8_gemv_virt(w, w_scale, N, K, rows_per_group, x, M, y, stream, vp, vr, w_stride))
    return;
  if (lpr == 0) lpr = fp8_lpr(N, K);
  // several inputs: two rows per lane group; four for 8 inputs over 64-lane rows (sweeps at M = 6, 8)
  if (r == 0) r = M == 1 ? 1 : (M >= 8 && lpr == 64 && N >= 2048) ? 4 : 2;
  switch (lpr) {
    case 64: launch_lpr<64>(w, w_scale, N, K, ST, rows_per_group, x, M, y, stream, r); break;
    case 32: launch_lpr<32>(w, w_scale, N, K, ST, rows_per_group, x, M, y, stream, r); break;
    case 16: launch_lpr<16>(w, w_scale, N, K, ST, rows_per_group, x, M, y, stream, r); break;
    default: launch_lpr<8>(w, w_scale, N, K, ST, rows_per_group, x, M, y, stream, r); break;
  }
}

void fp8_gemv(const uint8_t* w, const uint8_t* w_scale, int N, int K, int rows_per_group, Fp8Act x, int M, float* y,
              hipStream_t stream, int w_stride) {
  fp8_gemv_cfg(w, w_scale, N, K, rows_per_group, x, M, y, stream, 0, 0, w_stride);
}
