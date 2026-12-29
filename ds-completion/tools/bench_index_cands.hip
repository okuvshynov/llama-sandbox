// The indexers after the candidate source (layers 24, 28, 32, 36) at a long context, step by step (step 389): today's way, every key
// scored, the ones outside the source's candidate blocks masked, 512 selected from all of them; and only the candidates' keys scored,
// 512 selected from those. The picks are compared: they must be the same, in the same order. Random keys and queries; no model.
//
//   bin-hip/bench-index-cands [reps]
//
// M queries at positions pos0 .., a key a position; 2,048 blocks of 8 keys a query, picked from another layer's (random) scores.
#include "kernels.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>
#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); abort(); } } while (0)

constexpr int IH = 32, ID = 128, TOPK = 512, BLOCK = 8, NB = 2048, NC = NB * BLOCK;

__global__ void fill_kernel(float* x, size_t n, uint32_t seed) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint32_t h = (uint32_t)i * 2654435761u ^ seed;
  h ^= h >> 13; h *= 0x5bd1e995; h ^= h >> 15;
  x[i] = ((h & 0xFFFF) / 32768.0f - 1.0f) * 0.25f;
}

// Query y's scores of its candidates' keys, in the order of the positions: score[y * stride + c] is the key at place c % 8 of block
// bidx[y * NB + c / 8] (ascending), -inf past the query's last key. The arithmetic is index_scores_m_kernel's (src/kernels.hip), term by
// term; a thread has one key of one query, as two queries' candidates differ
__global__ void __launch_bounds__(256) cand_scores_kernel(const float* q, const float* keys, int pos0, const float* w, float wscale,
                                                          const int* bidx, float* score, int stride) {
#pragma clang fp contract(off)
  constexpr int D4 = ID / 4, QB = 8, NP = IH / QB;
  __shared__ float4 qs[IH][D4];
  __shared__ float ws[IH];
  const int y = blockIdx.y, n = pos0 + y + 1, c = blockIdx.x * blockDim.x + threadIdx.x;
  const int key = bidx[y * NB + c / BLOCK] * BLOCK + c % BLOCK;
  for (int i = threadIdx.x; i < IH * D4; i += blockDim.x) qs[i / D4][i % D4] = ((const float4*)(q + (size_t)y * IH * ID))[i];
  for (int i = threadIdx.x; i < IH; i += blockDim.x) ws[i] = w[y * IH + i] * wscale;
  const float4* kp = (const float4*)(keys + (size_t)min(key, n - 1) * ID);
  float4 kv[D4];
#pragma unroll
  for (int i = 0; i < D4; i++) kv[i] = kp[i];
  __syncthreads();
  float part[NP];
#pragma unroll
  for (int p = 0; p < NP; p++) {
    float d[QB];
#pragma unroll
    for (int j = 0; j < QB; j++) d[j] = 0.0f;
#pragma unroll
    for (int i = 0; i < D4; i++) {
#pragma unroll
      for (int j = 0; j < QB; j++) {
        const float4 qv = qs[p + NP * j][i];
        d[j] = __builtin_fmaf(qv.x, kv[i].x, d[j]);
        d[j] = __builtin_fmaf(qv.y, kv[i].y, d[j]);
        d[j] = __builtin_fmaf(qv.z, kv[i].z, d[j]);
        d[j] = __builtin_fmaf(qv.w, kv[i].w, d[j]);
      }
    }
    float v[QB / 2];
#pragma unroll
    for (int j = 0; j < QB / 2; j++)
      v[j] = __builtin_fmaf(fmaxf(d[j], 0.0f), ws[p + NP * j], fmaxf(d[j + QB / 2], 0.0f) * ws[p + NP * (j + QB / 2)]);
#pragma unroll
    for (int o = QB / 4; o > 0; o >>= 1)
#pragma unroll
      for (int j = 0; j < o; j++) v[j] = v[j] + v[j + o];
    part[p] = v[0];
  }
#pragma unroll
  for (int o = NP / 2; o > 0; o >>= 1)
#pragma unroll
    for (int p = 0; p < o; p++) part[p] = part[p] + part[p + o];
  score[(size_t)y * stride + c] = key < n ? part[0] : -INFINITY;
}

// the picks' places among the candidates to positions
__global__ void cand_place_kernel(const int* bidx, int* idx) {
  const int y = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= TOPK) return;
  const int c = idx[y * TOPK + i];
  idx[y * TOPK + i] = bidx[y * NB + c / BLOCK] * BLOCK + c % BLOCK;
}

int main(int argc, char** argv) {
  const int reps = argc > 1 ? atoi(argv[1]) : 20;
  constexpr int MM = 32, MAXN = 250000 + MM;
  hipStream_t s;
  CHECK(hipStreamCreate(&s));
  float *q, *keys, *w, *score, *cscore, *bscore;
  int *idx, *cidx, *bidx;
  uint8_t* keep;
  const size_t keep_row = MAXN / BLOCK + 1;
  const int cstride = NC + MM;  // (k_topk_m gives query y NC + y scores: the ones past NC stay -inf)
  CHECK(hipMalloc(&q, (size_t)MM * IH * ID * 4));
  CHECK(hipMalloc(&keys, (size_t)MAXN * ID * 4));
  CHECK(hipMalloc(&w, (size_t)MM * IH * 4));
  CHECK(hipMalloc(&score, (size_t)MM * MAXN * 4));
  CHECK(hipMalloc(&cscore, (size_t)MM * cstride * 4));
  CHECK(hipMalloc(&bscore, (size_t)MM * keep_row * 4));
  CHECK(hipMalloc(&idx, (size_t)MM * TOPK * 4));
  CHECK(hipMalloc(&cidx, (size_t)MM * TOPK * 4));
  CHECK(hipMalloc(&bidx, (size_t)MM * NB * 4));
  CHECK(hipMalloc(&keep, (size_t)MM * keep_row));
  fill_kernel<<<(MM * IH * ID + 255) / 256, 256, 0, s>>>(q, (size_t)MM * IH * ID, 3);
  fill_kernel<<<(MAXN * ID + 255) / 256, 256, 0, s>>>(keys, (size_t)MAXN * ID, 5);
  fill_kernel<<<(MM * IH + 255) / 256, 256, 0, s>>>(w, (size_t)MM * IH, 7);
  CHECK(hipMemsetD32Async((hipDeviceptr_t)cscore, 0xff800000, (size_t)MM * cstride, s));
  CHECK(hipStreamSynchronize(s));
  const float wscale = 1.0f / sqrtf((float)ID) / sqrtf((float)IH);

  auto time_ms = [&](const std::function<void()>& f) {  // the median of reps, after one that is not counted
    std::vector<double> t;
    for (int r = 0; r <= reps; r++) {
      CHECK(hipStreamSynchronize(s));
      const auto t0 = std::chrono::steady_clock::now();
      f();
      CHECK(hipStreamSynchronize(s));
      if (r) t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
  };

  printf("%8s %3s | %8s %8s %8s %8s | %8s %8s %8s %8s | %6s  %s | %s\n", "keys", "M", "scores", "mask", "select", "all", "cand sc", "select", "place", "all", "ratio",
         "the picks", "the source's blocks");
  int rc = 0;
  for (int n : {20000, 30000, 60000, 100000, 150000, 250000})
    for (int M : {1, 2, 3, 6, 32}) {
      const int pos0 = n - 1, stride = n + M - 1;
      // the source's candidates: from scores of its own (other weights)
      auto blocks = [&] { k_candidate_blocks_m(score, stride, pos0, 1, M, BLOCK, NB, bscore, bidx, keep, keep_row, s); };
      k_index_scores_m(q + IH, IH, ID, keys, pos0, 1, M - (M == MM), w, wscale, score, stride, s);
      if (M == MM) k_index_scores(q, IH, ID, keys, n + M - 1, w, wscale, score + (size_t)(M - 1) * stride, s);
      const double t_blocks = time_ms(blocks);
      auto scores = [&] { k_index_scores_m(q, IH, ID, keys, pos0, 1, M, w, wscale, score, stride, s); };
      auto mask = [&] { k_mask_candidates_m(score, stride, pos0, 1, M, BLOCK, keep, keep_row, s); };
      auto select = [&] { k_topk_m(score, stride, pos0, 1, TOPK, M, idx, s); };
      auto cscores = [&] { cand_scores_kernel<<<dim3(NC / 256, M), 256, 0, s>>>(q, keys, pos0, w, wscale, bidx, cscore, cstride); };
      auto cselect = [&] { k_topk_m(cscore, cstride, NC - 1, 1, TOPK, M, cidx, s); };
      auto place = [&] { cand_place_kernel<<<dim3(TOPK / 256, M), 256, 0, s>>>(bidx, cidx); };
      const double a = time_ms(scores), b = time_ms(mask), c = time_ms(select);
      const double all = time_ms([&] { scores(); mask(); select(); });
      const double d = time_ms(cscores), e = time_ms(cselect);
      const double f = time_ms([&] { cselect(); place(); }) - e;  // (it works in place: with the selection before it)
      const double call = time_ms([&] { cscores(); cselect(); place(); });
      std::vector<int> x((size_t)M * TOPK), y(x.size());
      CHECK(hipMemcpy(x.data(), idx, x.size() * 4, hipMemcpyDeviceToHost));
      CHECK(hipMemcpy(y.data(), cidx, y.size() * 4, hipMemcpyDeviceToHost));
      size_t bad = 0;
      for (size_t i = 0; i < x.size(); i++) bad += x[i] != y[i];
      rc |= bad != 0;
      printf("%8d %3d | %8.3f %8.3f %8.3f %8.3f | %8.3f %8.3f %8.3f %8.3f | x%5.2f  %s | %.3f\n", n, M, a, b, c, all, d, e, f, call, all / call,
             bad ? "DIFFER" : "the same", t_blocks);
      fflush(stdout);
    }
  return rc;
}
