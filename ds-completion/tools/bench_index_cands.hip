// The indexers after the candidate source (layers 24, 28, 32, 36) at a long context (step 389): the way until step 389, every key
// scored, the ones outside the source's candidate blocks masked, 512 selected from all of them; and the engine's,
// k_index_topk_in_candidates_m: only the candidates' keys scored, 512 selected from those. The picks must be the same, in the same
// order: exit code 1 if not. Random keys and queries; no model.
//
//   bin-hip/bench-index-cands [reps]      reps 0: only the comparison (scripts/check.py unit)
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

static int cdiv(int a, int b) { return (a + b - 1) / b; }

// The mask the engine used until step 389
__global__ void mask_candidates_m_kernel(float* score, int stride, int pos0, int ratio, int block, const uint8_t* keep,
                                         size_t keep_stride) {
  const int n = (pos0 + (int)blockIdx.y + 1) / ratio;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && !keep[blockIdx.y * keep_stride + i / block]) score[(size_t)blockIdx.y * stride + i] = -INFINITY;
}

void k_mask_candidates_m(float* score, int stride, int pos0, int ratio, int M, int block, const uint8_t* keep, size_t keep_stride,
                         hipStream_t s) {
  mask_candidates_m_kernel<<<dim3(cdiv((pos0 + M) / ratio, 256), M), 256, 0, s>>>(score, stride, pos0, ratio, block, keep, keep_stride);
}

int main(int argc, char** argv) {
  const int reps = argc > 1 ? atoi(argv[1]) : 20;
  constexpr int MM = 32, MAXN = 250000 + MM;
  hipStream_t s;
  CHECK(hipStreamCreate(&s));
  float *q, *keys, *w, *score, *cscore, *bscore;
  int *idx, *cidx, *bidx, *list;
  uint8_t* keep;
  const size_t keep_row = MAXN / BLOCK + 1;
  CHECK(hipMalloc(&q, (size_t)MM * IH * ID * 4));
  CHECK(hipMalloc(&keys, (size_t)MAXN * ID * 4));
  CHECK(hipMalloc(&w, (size_t)MM * IH * 4));
  CHECK(hipMalloc(&score, (size_t)MM * MAXN * 4));
  CHECK(hipMalloc(&cscore, (size_t)MM * NC * 4));
  CHECK(hipMalloc(&bscore, (size_t)MM * keep_row * 4));
  CHECK(hipMalloc(&idx, (size_t)MM * TOPK * 4));
  CHECK(hipMalloc(&cidx, (size_t)MM * TOPK * 4));
  CHECK(hipMalloc(&bidx, (size_t)MM * NB * 4));
  CHECK(hipMalloc(&list, (size_t)MM * NB * 4));
  CHECK(hipMalloc(&keep, (size_t)MM * keep_row));
  fill_kernel<<<(MM * IH * ID + 255) / 256, 256, 0, s>>>(q, (size_t)MM * IH * ID, 3);
  fill_kernel<<<(MAXN * ID + 255) / 256, 256, 0, s>>>(keys, (size_t)MAXN * ID, 5);
  fill_kernel<<<(MM * IH + 255) / 256, 256, 0, s>>>(w, (size_t)MM * IH, 7);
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
    return t.empty() ? 0.0 : t[t.size() / 2];
  };

  printf("%8s %3s | %8s %8s %8s %8s | %8s | %6s  %s | %s\n", "keys", "M", "scores", "mask", "select", "all", "inside", "ratio", "the picks", "the source's blocks");
  int rc = 0;
  for (int n : {16385, 16390, 20001, 30000, 60000, 100000, 150000, 250000})
    for (int M : {1, 2, 3, 6, 32}) {
      const int pos0 = n - 1, stride = n + M - 1;
      // the source's candidates: from scores of its own (other weights)
      auto blocks = [&] { k_candidate_blocks_m(score, stride, pos0, 1, M, BLOCK, NB, bscore, bidx, keep, keep_row, s); };
      k_index_scores_m(q + IH, IH, ID, keys, pos0, 1, M - (M == MM), w, wscale, score, stride, s);
      if (M == MM) k_index_scores(q, IH, ID, keys, n + M - 1, w, wscale, score + (size_t)(M - 1) * stride, s);
      const double t_blocks = time_ms(blocks);
      auto scores = [&] { k_index_scores_m(q, IH, ID, keys, pos0, 1, M, w, wscale, score, stride, s); };
      auto mask = [&] { k_mask_candidates_m(score, stride, pos0, 1, M, BLOCK, keep, keep_row, s); };
      auto select = [&] { k_topk_m(score, stride, pos0, 1, TOPK, M, idx, nullptr, nullptr, s); };
      auto inside = [&] {
        k_index_topk_in_candidates_m(q, IH, ID, keys, pos0, 1, M, w, wscale, BLOCK, NB, keep, keep_row, TOPK, cidx, list, cscore, s);
      };
      const double a = time_ms(scores), b = time_ms(mask), c = time_ms(select);
      const double all = time_ms([&] { scores(); mask(); select(); }), in = time_ms(inside);
      std::vector<int> x((size_t)M * TOPK), y(x.size());
      CHECK(hipMemcpy(x.data(), idx, x.size() * 4, hipMemcpyDeviceToHost));
      CHECK(hipMemcpy(y.data(), cidx, y.size() * 4, hipMemcpyDeviceToHost));
      size_t bad = 0;
      for (size_t i = 0; i < x.size(); i++) bad += x[i] != y[i];
      rc |= bad != 0;
      printf("%8d %3d | %8.3f %8.3f %8.3f %8.3f | %8.3f | x%5.2f  %s | %.3f\n", n, M, a, b, c, all, in, in > 0 ? all / in : 0.0,
             bad ? "DIFFER" : "the same", t_blocks);
      fflush(stdout);
    }
  return rc;
}
