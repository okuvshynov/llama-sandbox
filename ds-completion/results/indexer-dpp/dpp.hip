// Step 396: the indexer's scores with a query's values shared by four lanes. Of 16 dims lane l of a quad reads dims
// 4 l .. 4 l + 3 from shared memory, and v_fmac_f32_dpp's quad_perm hands each to the other three: 16 multiply-adds for a
// read of 16 bytes, where the engine's kernel (step 355) has 4. The chain over the dims and the heads' sum are the engine's.
#pragma once
#include "kernels.h"

// d += q . k over 16 dims in order; q: this lane's 4 of them, k: all 16 of this lane's key. Every lane of a quad must be active.
#define FM(l, c, k) "v_fmac_f32_dpp %0, %" #c ", %" #k " quad_perm:[" #l "," #l "," #l "," #l "] row_mask:0xf bank_mask:0xf\n"
__device__ __forceinline__ void fmac16(float& d, float4 q, const float4* k) {
  asm volatile(FM(0, 1, 5) FM(0, 2, 6) FM(0, 3, 7) FM(0, 4, 8) FM(1, 1, 9) FM(1, 2, 10) FM(1, 3, 11) FM(1, 4, 12)
               FM(2, 1, 13) FM(2, 2, 14) FM(2, 3, 15) FM(2, 4, 16) FM(3, 1, 17) FM(3, 2, 18) FM(3, 3, 19) FM(3, 4, 20)
               : "+v"(d)
               : "v"(q.x), "v"(q.y), "v"(q.z), "v"(q.w), "v"(k[0].x), "v"(k[0].y), "v"(k[0].z), "v"(k[0].w), "v"(k[1].x), "v"(k[1].y),
                 "v"(k[1].z), "v"(k[1].w), "v"(k[2].x), "v"(k[2].y), "v"(k[2].z), "v"(k[2].w), "v"(k[3].x), "v"(k[3].y), "v"(k[3].z), "v"(k[3].w));
}

// QB heads a pass; AHEAD: the next 16 dims' reads are asked for before this 16's arithmetic;
// NEXT: the next query's values are on their way from the die's memory into registers while this one is computed
template <int QB, bool AHEAD, bool NEXT>
__global__ void __launch_bounds__(256) scores_dpp_kernel(const float* q, const float* keys, int pos0, int ratio, int M, const float* w,
                                                         float wscale, float* score, int stride, int qpb) {
#pragma clang fp contract(off)
  constexpr int DIM = 128, HEADS = 32, D4 = DIM / 4, NP = HEADS / QB, G = DIM / 16;
  __shared__ float4 qs[HEADS][D4];
  __shared__ float ws[HEADS];
  const int tile0 = blockIdx.x * blockDim.x, key = tile0 + threadIdx.x, l = threadIdx.x & 3;
  const int y_end = min(M, ((int)blockIdx.y + 1) * qpb);
  if (tile0 >= (pos0 + y_end) / ratio) return;
  const float4* kp = (const float4*)(keys + (size_t)min(key, (pos0 + M) / ratio - 1) * DIM);
  float4 kv[D4];
#pragma unroll
  for (int i = 0; i < D4; i++) kv[i] = kp[i];
  const int y0 = max((int)blockIdx.y * qpb, (tile0 + 1) * ratio - pos0 - 1);  // the first query that has a key of the tile
  constexpr int QT = HEADS * D4 / 256;                                      // of a query's reads, a thread's (blocks of 256 threads)
  float4 nq[QT];
  float nw = 0;
  auto fetch = [&](int y) {
#pragma unroll
    for (int i = 0; i < QT; i++) nq[i] = ((const float4*)(q + (size_t)y * HEADS * DIM))[threadIdx.x + 256 * i];
    nw = w[y * HEADS + (threadIdx.x & 31)];
  };
  if (NEXT) fetch(y0);
  for (int y = y0; y < y_end; y++) {
    const int n = (pos0 + y + 1) / ratio;
    if (!NEXT) fetch(y);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < QT; i++) qs[(threadIdx.x + 256 * i) / D4][threadIdx.x % D4] = nq[i];
    if (threadIdx.x < HEADS) ws[threadIdx.x] = nw * wscale;
    __syncthreads();
    if (NEXT && y + 1 < y_end) fetch(y + 1);
    float part[NP];
#pragma unroll 1
    for (int p = 0; p < NP; p++) {  // not unrolled: a DPP instruction is 8 bytes, 4,096 of them would be the instruction cache
      float d[QB];
      float4 qn[QB];
#pragma unroll
      for (int j = 0; j < QB; j++) d[j] = 0.0f, qn[j] = qs[p + NP * j][l];
#pragma unroll
      for (int g = 0; g < G; g++) {
        float4 qc[QB];
#pragma unroll
        for (int j = 0; j < QB; j++) qc[j] = AHEAD || g == 0 ? qn[j] : qs[p + NP * j][4 * g + l];
        if (AHEAD && g + 1 < G)
#pragma unroll
          for (int j = 0; j < QB; j++) qn[j] = qs[p + NP * j][4 * (g + 1) + l];
#pragma unroll
        for (int j = 0; j < QB; j++) fmac16(d[j], qc[j], kv + 4 * g);
      }
      float v[QB / 2];
#pragma unroll
      for (int j = 0; j < QB / 2; j++)
        v[j] = __builtin_fmaf(fmaxf(d[j], 0.0f), ws[p + NP * j], fmaxf(d[j + QB / 2], 0.0f) * ws[p + NP * (j + QB / 2)]);
#pragma unroll
      for (int o = QB / 4; o > 0; o >>= 1)
#pragma unroll
        for (int j = 0; j < o; j++) v[j] = v[j] + v[j + o];
#pragma unroll
      for (int i = 0; i < NP; i++) part[i] = i == p ? v[0] : part[i];
    }
#pragma unroll
    for (int o = NP / 2; o > 0; o >>= 1)
#pragma unroll
      for (int p = 0; p < o; p++) part[p] = part[p] + part[p + o];
    if (key < n) score[(size_t)y * stride + key] = part[0];
  }
}
