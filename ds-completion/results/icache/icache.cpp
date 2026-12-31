// Does a kernel launch start with its code out of the instruction cache, and what does that cost? (issue 309)
//   /opt/rocm-6.3.4/bin/hipcc -O3 --offload-arch=gfx906 -o DIR/icache results/icache/icache.cpp && DIR/icache
// A kernel of KB kilobytes of straight code (8-byte vector instructions) sleeps ~5 us first, so that the die and not the host sets the pace, then
// runs that code `passes` times. T(p): the time per launch. A later pass finds the code in the cache, if it fits: warm = (T(3) - T(1)) / 2.
// The first pass costs T(1) - T(0); what it costs more than a warm one is the cold start: cold = T(1) - T(0) - warm.
// Orders: "same": one kernel again and again; "turns": 8 kernels of that size in turn; "same, read"
// and "turns, read": before each launch a small kernel reads 16 MB, which empties the L2, so that code not in the instruction cache has to come
// from HBM (the reading kernel's own time is in every T and cancels).
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
#define CHECK(x) do { if ((x) != hipSuccess) { fprintf(stderr, "HIP error, line %d\n", __LINE__); exit(1); } } while (0)

template <int KB, int V>
__global__ void code(int passes, int* out) {
  int a = threadIdx.x + V;
  asm volatile(".rept 64\n s_sleep 2\n .endr" ::);
#pragma clang loop unroll(disable)
  for (int p = 0; p < passes; p++) asm volatile(".rept %c1\n v_add3_u32 %0, %0, %0, %0\n .endr" : "+v"(a) : "i"(KB * 128));
  if (a == 0x7fffffff && out) out[0] = a;
}
__global__ void read16(const int* d, int* out) {  // 16 MB, a value per cache line
  const int n = 16 << 20 >> 2, me = blockIdx.x * blockDim.x + threadIdx.x, all = gridDim.x * blockDim.x;
  int sum = 0;
  for (int i = me * 16; i < n; i += all * 16) sum += d[i];
  if (sum == 0x7fffffff) out[0] = sum;
}

int *g_out, *g_data;
hipStream_t g_s;
using K = void (*)(int, int*);
enum Order { same, turns, same_read, turns_read };

double per_launch(const std::vector<K>& ks, Order o, int blocks, int passes) {
  const bool read = o >= same_read, turn = o == turns || o == turns_read;
  const int N = read ? 200 : 480;
  auto go = [&](int n) {
    for (int i = 0; i < n; i++) {
      if (read) read16<<<256, 256, 0, g_s>>>(g_data, g_out);
      ks[turn ? i % ks.size() : 0]<<<blocks, 256, 0, g_s>>>(passes, g_out);
    }
    CHECK(hipStreamSynchronize(g_s));
  };
  go(16);
  const auto t = std::chrono::steady_clock::now();
  go(N);
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / N;
}

template <int KB>
void size(int blocks) {
  const std::vector<K> ks = {code<KB, 0>, code<KB, 1>, code<KB, 2>, code<KB, 3>, code<KB, 4>, code<KB, 5>, code<KB, 6>, code<KB, 7>};
  const char* name[] = {"same", "turns", "same, read", "turns, read"};
  for (Order o : {same, turns, same_read, turns_read}) {
    std::vector<double> cold, warm, t0;
    for (int rep = 0; rep < 9; rep++) {
      double T[4];
      for (int p : {0, 1, 3}) T[p] = per_launch(ks, o, blocks, p);
      warm.push_back((T[3] - T[1]) / 2), cold.push_back(T[1] - T[0] - warm.back()), t0.push_back(T[0]);
    }
    for (auto* v : {&cold, &warm, &t0}) std::sort(v->begin(), v->end());
    printf("%d\t%d\t%s\t%.2f\t%.2f\t%.2f\t%.2f\t%.2f\n", blocks, KB, name[o], t0[4], warm[4], cold[4], cold[2], cold[6]);
    fflush(stdout);
  }
}

int main() {
  CHECK(hipSetDevice(0));
  CHECK(hipStreamCreateWithFlags(&g_s, hipStreamNonBlocking));
  CHECK(hipMalloc(&g_out, 64));
  CHECK(hipMalloc(&g_data, 16 << 20));
  CHECK(hipMemset(g_data, 0, 16 << 20));
  printf("groups\tKB\torder\tT0_us\twarm_us\tcold_us\tcold_q1\tcold_q3\n");
  for (int blocks : {64, 256}) size<1>(blocks), size<2>(blocks), size<4>(blocks), size<8>(blocks), size<16>(blocks), size<24>(blocks), size<48>(blocks);
}
