// Two HIP streams that share nothing, and one waits for the other's input: a copy that waits for a
// kernel holds up a copy that waits for nothing, when HIP puts both on one copy (SDMA) engine.
//
//   stream K: a kernel of about 50 ms
//   stream A: wait for K, then copy 1 MB to the GPU        (issued first)
//   stream B: copy 1 MB to the GPU, waits for nothing      (issued second; timed)
//   stream X: does nothing but one copy at the start
//
// Every line of output does the same work. The only difference is the order in which the streams made
// their first copy, one small copy each, long done when the measurement begins.
//
//   hipcc -O2 -o engine_demo engine_demo.cpp && ./engine_demo
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); exit(1); } } while (0)
using Clk = std::chrono::steady_clock;
static double ms(Clk::time_point a) { return std::chrono::duration<double, std::milli>(Clk::now() - a).count(); }

__global__ void spin(float* out, int n) {
  float v = threadIdx.x;
  for (int i = 0; i < n; i++) v = v * 0.999f + 1.0f;
  out[threadIdx.x] = v;
}

int main() {
  const size_t N = 1 << 20;
  char *h, *d;
  float* out;
  CHECK(hipHostMalloc(&h, 4 * N, 0));
  CHECK(hipMalloc(&d, 4 * N));
  CHECK(hipMalloc(&out, 64 * sizeof(float)));
  int n = 1 << 20;  // the kernel's length: set to about 50 ms below
  printf("first copies | B's copy, ms: median and worst of 20\n             | A's copy waits for nothing | A's copy waits for the kernel\n");
  for (const char* order : {"XAB", "XBA", "AXB", "ABX", "BXA", "BAX"}) {
    hipStream_t st[4];  // A, B, X, K
    for (hipStream_t& s : st) CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    const hipStream_t A = st[0], B = st[1], K = st[3];
    hipEvent_t kernel_done;
    CHECK(hipEventCreate(&kernel_done));
    for (const char* c = order; *c; c++) {
      const hipStream_t s = st[*c == 'X' ? 2 : *c - 'A'];
      CHECK(hipMemcpyAsync(d + 2 * N, h + 2 * N, N, hipMemcpyHostToDevice, s));
      CHECK(hipStreamSynchronize(s));
    }
    for (int i = 0; i < 2; i++) {
      const auto t = Clk::now();
      spin<<<1, 64, 0, K>>>(out, n);
      CHECK(hipStreamSynchronize(K));
      n = (int)(n * std::min(1000.0, 50.0 / ms(t)));
    }
    printf("     %s     |", order);
    for (const bool waits : {false, true}) {
      std::vector<double> b;
      for (int r = 0; r < 20; r++) {
        spin<<<1, 64, 0, K>>>(out, n);
        CHECK(hipEventRecord(kernel_done, K));
        if (waits) CHECK(hipStreamWaitEvent(A, kernel_done, 0));
        CHECK(hipMemcpyAsync(d, h, N, hipMemcpyHostToDevice, A));
        const auto t = Clk::now();
        CHECK(hipMemcpyAsync(d + N, h + N, N, hipMemcpyHostToDevice, B));
        CHECK(hipStreamSynchronize(B));
        b.push_back(ms(t));
        for (hipStream_t s : st) CHECK(hipStreamSynchronize(s));
      }
      std::sort(b.begin(), b.end());
      printf(waits ? "        %6.2f %6.2f\n" : "       %6.2f %6.2f        |", b[b.size() / 2], b.back());
    }
    CHECK(hipEventDestroy(kernel_done));
    for (hipStream_t s : st) CHECK(hipStreamDestroy(s));
  }
}
