// scratch: K small kernels in a row against one kernel doing the same K passes, on one stream, untraced.
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
// one pass over n floats, `iters` times: the work of a small elementwise op (a norm, a quantize)
__global__ void pass(float* y, int n, int iters) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = y[i];
  for (int k = 0; k < iters; k++) v = v * 1.0001f + 1.0f;
  y[i] = v;
}
__global__ void passK(float* y, int n, int iters, int K) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  for (int j = 0; j < K; j++) {  // K ops, each reading and writing memory as K kernels would
    float v = y[i];
    for (int k = 0; k < iters; k++) v = v * 1.0001f + 1.0f;
    y[i] = v;
    __syncthreads();
  }
}
int main() {
  (void)hipSetDevice(0);
  hipStream_t s; (void)hipStreamCreateWithFlags(&s, hipStreamNonBlocking);
  float* y; (void)hipMalloc(&y, (1 << 20) * 4);
  using C = std::chrono::steady_clock;
  auto us = [](C::time_point a) { return std::chrono::duration<double, std::micro>(C::now() - a).count(); };
  const int R = 5000;
  printf("# n floats, iterations per pass, K: K kernels (submit, until done; us per chain) | one fused kernel (until done) | per launch saved\n");
  for (int rep = 0; rep < 2; rep++)
    for (int n : {4096, 20480, 131072})
      for (int iters : {1, 64, 512})
        for (int K : {2, 5, 8}) {
          const int blocks = (n + 255) / 256;
          auto t0 = C::now();
          for (int r = 0; r < R; r++) for (int j = 0; j < K; j++) pass<<<blocks, 256, 0, s>>>(y, n, iters);
          double sub = us(t0); (void)hipStreamSynchronize(s); double sep = us(t0);
          t0 = C::now();
          for (int r = 0; r < R; r++) passK<<<blocks, 256, 0, s>>>(y, n, iters, K);
          (void)hipStreamSynchronize(s); double fused = us(t0);
          if (rep) printf("%7d %4d %2d   %7.2f %7.2f  | %7.2f | %5.2f\n", n, iters, K, sub / R, sep / R, fused / R, (sep - fused) / R / (K - 1));
        }
  return 0;
}
