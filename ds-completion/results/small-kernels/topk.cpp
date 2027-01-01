// The router's top 6 (step 409): us a launch, warm and with the L2 and the instruction cache emptied before it, and a hash of the picks and weights
//   git show a81edf2:ds-completion/src/kernels.hip > DIR/before.hip    (before step 409; for the present kernels -DKERNELS='"src/kernels.hip"' -I.)
//   /opt/rocm-6.3.4/bin/hipcc -O3 -std=c++17 --offload-arch=gfx906 -Isrc -DKERNELS='"DIR/before.hip"' -o DIR/topk results/small-kernels/topk.cpp && DIR/topk
// The hash is over 4096 tokens, k 3, 6, 8, 384 and 100 experts; random scores, scores with many ties, and all equal. Columns: tokens, case, us, hash
// The router's top-k, variants of it, and the dispatch after it: warm, and as in the engine, with code and data out of the caches (issue 286)
//   /opt/rocm-6.3.4/bin/hipcc -O3 -std=c++17 --offload-arch=gfx906 -Isrc -DKERNELS='"DIR/before.hip"' -o DIR/router results/router/router.cpp && DIR/router
// us per launch: a chain of launches, less the same chain without the kernel. "warm": the kernel again and again. "cold": before each, 16 MB are read (the
// L2 is emptied) and 32 KB of other code run (the instruction cache is). The variants' results are compared with the present kernel's.
#ifndef KERNELS
#define KERNELS "../../src/kernels.hip"
#endif
#include KERNELS  // "now" is the kernel of this file: before step 403, git show 93630ec:ds-completion/src/kernels.hip
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>
#define CHECK(x) do { if ((x) != hipSuccess) { fprintf(stderr, "HIP error, line %d\n", __LINE__); exit(1); } } while (0)

__global__ void evict(int* out) {
  int a = threadIdx.x;
  asm volatile(".rept 64\n s_sleep 1\n .endr\n .rept 4096\n v_add3_u32 %0, %0, %0, %0\n .endr" : "+v"(a));
  if (a == 0x7fffffff) out[0] = a;
}
__global__ void read16(const int* d, int* out) {
  const int n = 16 << 20 >> 2, me = blockIdx.x * blockDim.x + threadIdx.x, all = gridDim.x * blockDim.x;
  int sum = 0;
  for (int i = me * 16; i < n; i += all * 16) sum += d[i];
  if (sum == 0x7fffffff) out[0] = sum;
}

__global__ void canon_empty() {}
int main() {
  hipStream_t s; CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
  constexpr int N = 384, MM = 4096;
  std::mt19937 rng(5); std::normal_distribution<float> g(0, 3); std::uniform_int_distribution<int> few(0, 5);
  float *lg, *bias, *w; int *ids, *ev; CHECK(hipMalloc(&lg, MM * N * 4)); CHECK(hipMalloc(&bias, N * 4)); CHECK(hipMalloc(&w, MM * 32)); CHECK(hipMalloc(&ids, MM * 32)); CHECK(hipMalloc(&ev, 16 << 20));
  uint64_t x = 1469598103934665603ull;
  for (int ties = 0; ties < 3; ties++) {  // 1: six values of the logits, 2: all equal
    std::vector<float> h(MM * N), b(N); for (float& f : h) f = ties == 0 ? g(rng) : ties == 1 ? few(rng) : 1.0f; for (float& f : b) f = ties ? 0.0f : g(rng) * 0.1f;
    CHECK(hipMemcpy(lg, h.data(), h.size() * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(bias, b.data(), N * 4, hipMemcpyHostToDevice));
    for (int k : {3, 6, 8}) for (int n : {384, 100}) {
      CHECK(hipMemsetAsync(ids, 0, MM * 32, s)); CHECK(hipMemsetAsync(w, 0, MM * 32, s));
      k_router(lg, bias, n, k, true, 1.5f, ids, w, s, MM, 8); CHECK(hipStreamSynchronize(s));
      std::vector<uint32_t> o(MM * 16); CHECK(hipMemcpy(o.data(), ids, MM * 32, hipMemcpyDeviceToHost)); CHECK(hipMemcpy(o.data() + MM * 8, w, MM * 32, hipMemcpyDeviceToHost));
      for (uint32_t u : o) x = (x ^ u) * 1099511628211ull;
    }
  }
  {
    std::vector<float> h(MM * N), b(N); for (float& f : h) f = g(rng); for (float& f : b) f = g(rng) * 0.1f;
    CHECK(hipMemcpy(lg, h.data(), h.size() * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(bias, b.data(), N * 4, hipMemcpyHostToDevice));
  }
  auto us = [&](int n, auto f) { float best = 1e9f; for (int r = 0; r < 7; r++) { CHECK(hipStreamSynchronize(s)); const auto t0 = std::chrono::steady_clock::now(); for (int i = 0; i < n; i++) f(); CHECK(hipStreamSynchronize(s)); best = std::min(best, (float)std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n); } return best; };
  printf("0\tempty\t%.2f\t%016lx\n", us(1000, [&] { canon_empty<<<1, 64, 0, s>>>(); }), x);
  for (int M : {1, 6, 256}) {
    auto rt = [&] { k_router(lg, bias, N, 6, true, 1.5f, ids, w, s, M, 8); };
    auto cold = [&] { read16<<<64, 256, 0, s>>>(ev, ev); evict<<<256, 256, 0, s>>>(ev); };
    printf("%d\twarm\t%.2f\t%016lx\n", M, us(1000, rt), x);
    const float c0 = us(300, cold); printf("%d\tcold\t%.2f\t%016lx\n", M, us(300, [&] { cold(); rt(); }) - c0, x);
  }
}
