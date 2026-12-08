// what a small device-to-device hipMemcpyAsync costs on a stream, against a kernel that copies
// the same bytes, and against both in between other kernels (the runtime's use)
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
__global__ void copyk(float* d, const float* s, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) d[i] = s[i]; }
__global__ void small(float* y, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = y[i] * 1.0001f + 1.0f; }
int main() {
  (void)hipSetDevice(0);
  hipStream_t s;
  (void)hipStreamCreateWithFlags(&s, hipStreamNonBlocking);
  float *a, *b, *y;
  (void)hipMalloc(&a, 1 << 22); (void)hipMalloc(&b, 1 << 22); (void)hipMalloc(&y, 5120 * 4 * 8);
  (void)hipMemset(a, 0, 1 << 22); (void)hipMemset(y, 0, 5120 * 4 * 8);
  using C = std::chrono::steady_clock;
  auto ms = [](C::time_point t) { return std::chrono::duration<double, std::milli>(C::now() - t).count(); };
  const int N = 5000;
  for (int rep = 0; rep < 2; rep++)
    for (int n : {16, 512, 30720}) {  // floats: a pre-mix row, a compressor row, a verify chunk's x
      auto t0 = C::now();
      for (int i = 0; i < N; i++) (void)hipMemcpyAsync(b, a, (size_t)n * 4, hipMemcpyDeviceToDevice, s);
      double sub = ms(t0); (void)hipStreamSynchronize(s); double tot = ms(t0);
      printf("%6d floats: memcpy D2D: submit %.2f us, until done %.2f us each", n, sub * 1000 / N, tot * 1000 / N);
      t0 = C::now();
      for (int i = 0; i < N; i++) copyk<<<(n + 255) / 256, 256, 0, s>>>(b, a, n);
      sub = ms(t0); (void)hipStreamSynchronize(s); tot = ms(t0);
      printf(" | copy kernel: submit %.2f us, until done %.2f us each", sub * 1000 / N, tot * 1000 / N);
      // between other kernels: K small, then one copy
      t0 = C::now();
      for (int i = 0; i < N; i++) { small<<<80, 256, 0, s>>>(y, 5120 * 4); small<<<80, 256, 0, s>>>(y, 5120 * 4); }
      (void)hipStreamSynchronize(s); const double base = ms(t0);
      t0 = C::now();
      for (int i = 0; i < N; i++) { small<<<80, 256, 0, s>>>(y, 5120 * 4); (void)hipMemcpyAsync(b, a, (size_t)n * 4, hipMemcpyDeviceToDevice, s); small<<<80, 256, 0, s>>>(y, 5120 * 4); }
      (void)hipStreamSynchronize(s); const double wm = ms(t0);
      t0 = C::now();
      for (int i = 0; i < N; i++) { small<<<80, 256, 0, s>>>(y, 5120 * 4); copyk<<<(n + 255) / 256, 256, 0, s>>>(b, a, n); small<<<80, 256, 0, s>>>(y, 5120 * 4); }
      (void)hipStreamSynchronize(s); const double wk = ms(t0);
      printf(" | between two kernels: memcpy adds %.2f us, kernel adds %.2f us\n", (wm - base) * 1000 / N, (wk - base) * 1000 / N);
    }
  return 0;
}
