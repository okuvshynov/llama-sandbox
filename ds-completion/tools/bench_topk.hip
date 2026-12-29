// The indexer's selection of 512 keys from a query's row of scores (step 390): one block of 1,024 threads a row as until then
// ("before"), the engine's k_topk_m without its scratch (one block), and with it (a long row in chunks). The picks must be the same
// in the same order, ties to the lower position: exit code 1 if not.
//
//   bin-hip/bench-topk [reps]      reps 0: only the comparison (scripts/check.py unit)
//
#include "kernels.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>
#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); abort(); } } while (0)

constexpr int TOPK = 512, MM = 32, MAXN = 250000 + MM;

// score kinds: 0 uniform, 1 a sum of 16 (close to normal), 2 few values (ties), 3 mostly -inf
__global__ void fill_scores(float* x, size_t n, uint32_t seed, int kind) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint32_t h = (uint32_t)i * 2654435761u ^ seed;
  auto next = [&] { h ^= h >> 13; h *= 0x5bd1e995; h ^= h >> 15; return (h & 0xFFFFFF) / 8388608.0f - 1.0f; };
  float v = next();
  if (kind == 1) for (int j = 0; j < 15; j++) v += next();
  if (kind == 2) v = floorf(v * 20) / 20;
  if (kind == 3 && next() < 0.99f) v = -INFINITY;
  x[i] = v;
}

__device__ inline uint32_t key_of(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ inline int scan(int v, int* tmp, int* total) {  // as block_exclusive_scan of src/kernels.hip
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
  int x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up(x, o, 32); if (lane >= o) x += y; }
  if (lane == 31) tmp[wid] = x;
  __syncthreads();
  if (wid == 0) {
    int w = lane < nw ? tmp[lane] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up(w, o, 32); if (lane >= o) w += y; }
    if (lane < nw) tmp[lane] = w;
  }
  __syncthreads();
  const int before = (wid ? tmp[wid - 1] : 0) + x - v;
  *total = tmp[nw - 1];
  __syncthreads();
  return before;
}

// The engine's until step 390: thread i owns positions [i * per, (i + 1) * per) in the counting passes too
__global__ void __launch_bounds__(1024) before_kernel(const float* score, int n, int k, int* idx, int pos0, int ratio, int stride,
                                                    int block) {
  if (pos0 >= 0) {
    n = ((pos0 + (int)blockIdx.x + 1) / ratio + block - 1) / block;
    score += (size_t)blockIdx.x * stride;
    idx += (size_t)blockIdx.x * k;
  }
  __shared__ int hist[256];
  __shared__ int tmp[32];
  __shared__ uint32_t s_prefix;
  __shared__ int s_krem;
  const int per = (n + blockDim.x - 1) / blockDim.x, i0 = min(n, threadIdx.x * per), i1 = min(n, i0 + per);
  // radix select, 8 bits at a time from the top: the k-th largest key and how many of its ties to take
  uint32_t prefix = 0;
  int krem = k;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
    __syncthreads();
    const uint32_t hi_mask = shift == 24 ? 0u : ~0u << (shift + 8);
    for (int i = i0; i < i1; i++) {
      const uint32_t key = key_of(score[i]);
      if ((key & hi_mask) == prefix) atomicAdd(&hist[(key >> shift) & 255], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int d = 255, above = 0;
      while (d > 0 && above + hist[d] < krem) above += hist[d--];  // (d > 0: k beyond the count must not leave the histogram)
      s_prefix = prefix | ((uint32_t)d << shift);
      s_krem = krem - above;
    }
    __syncthreads();
    prefix = s_prefix;
    krem = s_krem;
    __syncthreads();
  }
  const uint32_t T = prefix;  // the k-th largest key; take every larger key and the first krem equal ones
  int gt = 0, eq = 0;
  for (int i = i0; i < i1; i++) {
    const uint32_t key = key_of(score[i]);
    gt += key > T;
    eq += key == T;
  }
  int total;
  const int eq_before = scan(eq, tmp, &total);
  const int take_eq = max(0, min(eq, krem - eq_before));
  int out = scan(gt + take_eq, tmp, &total);
  int eq_seen = 0;
  for (int i = i0; i < i1; i++) {
    const uint32_t key = key_of(score[i]);
    if (key > T || (key == T && eq_seen++ < take_eq)) idx[out++] = i;
  }
}

int main(int argc, char** argv) {
  const int reps = argc > 1 ? atoi(argv[1]) : 20;
  hipStream_t s;
  CHECK(hipStreamCreate(&s));
  float *score, *val;
  int *ref, *got, *pos;
  CHECK(hipMalloc(&score, (size_t)MM * MAXN * 4));
  CHECK(hipMalloc(&val, (size_t)MM * kTopkChunks * TOPK * 4));
  CHECK(hipMalloc(&pos, (size_t)MM * kTopkChunks * TOPK * 4));
  CHECK(hipMalloc(&ref, (size_t)MM * TOPK * 4));
  CHECK(hipMalloc(&got, (size_t)MM * TOPK * 4));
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
  const char* kinds[] = {"uniform", "normal", "ties", "-inf"};
  printf("%8s %-8s %3s | %8s %9s %8s |  ratio  the picks\n", "keys", "scores", "M", "before", "one block", "engine");
  int rc = 0;
  for (int kind = 0; kind < 4; kind++)
    for (int n : {513, 1100, 8192, 16384, 30000, 39999, 40000, 60000, 125000, 250000})
      for (int M : {1, 3, 6, 32}) {
        if (kind != 1 && reps && M != 3) continue;
        const int pos0 = n - 1, stride = n + M - 1;
        fill_scores<<<(unsigned)(((size_t)M * stride + 255) / 256), 256, 0, s>>>(score, (size_t)M * stride, 11 + n, kind);
        std::vector<int> x((size_t)M * TOPK), y(x.size());
        const double before = time_ms([&] { before_kernel<<<M, 1024, 0, s>>>(score, 0, TOPK, ref, pos0, 1, stride, 1); });
        CHECK(hipMemcpy(x.data(), ref, x.size() * 4, hipMemcpyDeviceToHost));
        double t[2];
        bool bad = false;
        for (int split = 0; split < 2; split++) {
          CHECK(hipMemset(got, 0xff, y.size() * 4));
          t[split] = time_ms([&] { k_topk_m(score, stride, pos0, 1, TOPK, M, got, split ? pos : nullptr, val, s); });
          CHECK(hipMemcpy(y.data(), got, y.size() * 4, hipMemcpyDeviceToHost));
          bad |= x != y;
        }
        rc |= bad;
        printf("%8d %-8s %3d | %8.3f %9.3f %8.3f | x%5.2f  %s\n", n, kinds[kind], M, before, t[0], t[1], reps ? before / t[1] : 0.0, bad ? "DIFFER" : "the same");
        fflush(stdout);
      }
  return rc;
}
