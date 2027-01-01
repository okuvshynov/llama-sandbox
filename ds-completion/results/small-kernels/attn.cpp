// The attention core in launches of 1 to 64 tokens, with the kernels of a given file: us a launch and a hash of the outputs (step 408, issue 286)
//   git show cfea654:ds-completion/src/kernels.hip > DIR/before.hip    (the kernels before step 408); the same for src/kernels.hip with -DKERNELS='"src/kernels.hip"'
//   /opt/rocm-6.3.4/bin/hipcc -O3 -std=c++17 --offload-arch=gfx906 -Isrc -I. -DKERNELS='"DIR/before.hip"' -o DIR/attn results/small-kernels/attn.cpp && DIR/attn
// Columns: compressed keys a token (the window adds 128), tokens, us a launch (the best of 3 means), the hash: equal hashes, equal bits. Random data, no model
#include KERNELS
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <vector>
#define CHECK(x) do { if ((x) != hipSuccess) { fprintf(stderr, "HIP error, line %d\n", __LINE__); exit(1); } } while (0)
__global__ void fill(float* x, size_t n, uint32_t seed) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint32_t h = (uint32_t)i * 2654435761u ^ seed;
  h ^= h >> 13; h *= 0x5bd1e995; h ^= h >> 15;
  x[i] = (h & 0xFFFF) / 32768.0f - 1.0f;
}
int main() {
  constexpr int NH = 64, HD = 512, WIN = 128, RING = 640, NC = 8000, MM = 64;
  hipStream_t s; CHECK(hipStreamCreate(&s));
  auto df = [&](size_t n, uint32_t seed) { float* p; CHECK(hipMalloc(&p, n * 4)); fill<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(p, n, seed); return p; };
  float *q = df((size_t)MM * NH * HD, 1), *ring = df((size_t)RING * HD, 2), *comp = df((size_t)NC * HD, 3), *sinks = df(NH, 4), *o = df((size_t)MM * NH * HD, 5);
  float* scratch = df((size_t)MM * 24 * NH * (HD + 2), 6);
  std::vector<int> tk((size_t)MM * 600);
  for (int t = 0; t < MM; t++) for (int i = 0; i < 600; i++) tk[t * 600 + i] = (int)(((long)t * 131 + (long)i * 7919) % NC);
  int* dt; CHECK(hipMalloc(&dt, tk.size() * 4)); CHECK(hipMemcpy(dt, tk.data(), tk.size() * 4, hipMemcpyHostToDevice));
  std::vector<const int*> tks(MM); for (int t = 0; t < MM; t++) tks[t] = dt + t * 600;
  CHECK(hipStreamSynchronize(s));
  std::vector<float> h((size_t)MM * NH * HD);
  hipEvent_t e0, e1; CHECK(hipEventCreate(&e0)); CHECK(hipEventCreate(&e1));
  // the keys: the window, a short prompt's, full, past ATT_MAXK (partial64 at 16 and more)
  for (int K : {0, 96, 200, 512}) for (int M : {1, 2, 4, 6, 8, 16, 32, 64}) {
    std::vector<int> ks(M, K);
    for (int t = 0; t < M; t++) ks[t] = std::max(0, K - t % 3);
    auto run = [&](int pos) { k_attn_decode_m(q, M, NH, HD, ring, WIN, pos, comp, ks.data(), tks.data(), sinks, 0.044f, o, scratch, s, RING); };
    uint64_t hash = 1469598103934665603ull;
    for (int pos : {40, 6000}) {
      run(pos); CHECK(hipStreamSynchronize(s));
      CHECK(hipMemcpy(h.data(), o, (size_t)M * NH * HD * 4, hipMemcpyDeviceToHost));
      const uint32_t* u = (const uint32_t*)h.data();
      for (size_t i = 0; i < (size_t)M * NH * HD; i++) hash = (hash ^ u[i]) * 1099511628211ull;
    }
    const int reps = M > 8 ? 20 : 150;
    float best = 1e9f;
    for (int r = 0; r < 3; r++) {
      CHECK(hipEventRecord(e0, s)); for (int i = 0; i < reps; i++) run(6000); CHECK(hipEventRecord(e1, s)); CHECK(hipEventSynchronize(e1));
      float ms; CHECK(hipEventElapsedTime(&ms, e0, e1)); best = std::min(best, ms * 1000 / reps);
    }
    printf("%d\t%d\t%.2f\t%016lx\n", K, M, best, hash); fflush(stdout);
  }
}
