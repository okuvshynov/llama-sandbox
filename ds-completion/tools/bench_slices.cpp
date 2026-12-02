// bench-slices: a prompt unit's 8-token slices back to back on an idle die (README step 223): the
// stream mixing's projection (24 rows of 4 x n_embd), the router-sized and compressor-sized ones,
// and the attention core, each as the engine issues them: 32 slices of 8 tokens, no host wait.
// Per slice: the time on the stream (events around the run) against the kernels' own time under
// rocprofv3 (docs/rocprof.md): the difference is the stream idle between launches.
//   bin-hip/bench-slices [reps]
#include "kernels.h"

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); exit(1); } } while (0)
template <typename T> static T* dmalloc(size_t n) {
  T* p;
  CHECK(hipMalloc(&p, n * sizeof(T)));
  CHECK(hipMemset(p, 0, n * sizeof(T)));
  return p;
}

int main(int argc, char** argv) {
  const int reps = argc > 1 ? atoi(argv[1]) : 50;
  hipStream_t s;
  CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
  hipEvent_t e0, e1;
  CHECK(hipEventCreate(&e0));
  CHECK(hipEventCreate(&e1));
  const int E = 5120, HC = 4, HD = 512, NH = 64, WIN = 128, K = 512, M = 256;
  float* h = dmalloc<float>((size_t)M * HC * E);
  float* y = dmalloc<float>((size_t)M * 1024);
  float* w_hc = dmalloc<float>((size_t)24 * HC * E);
  float* w_hc_pad = dmalloc<float>((size_t)24 * (HC * E + 16));
  float* w_rt = dmalloc<float>((size_t)384 * (E + 16));
  float* w_cmp = dmalloc<float>((size_t)HD * (E + 16));
  float* part = dmalloc<float>((size_t)kSplitMax * 32768 * 8);
  float* q = dmalloc<float>((size_t)M * NH * HD);
  float* o = dmalloc<float>((size_t)M * NH * HD);
  float* ring = dmalloc<float>((size_t)(WIN + 512) * HD);
  float* comp = dmalloc<float>((size_t)8192 * HD);
  float* sinks = dmalloc<float>(NH);
  float* scratch = dmalloc<float>((size_t)8 * 24 * NH * (HD + 2));
  int* topk = dmalloc<int>(K);
  std::vector<int> ks(8, K);
  std::vector<const int*> tks(8, topk);
  auto time = [&](const char* name, int slices, const std::function<void()>& f) {
    f();
    CHECK(hipStreamSynchronize(s));
    CHECK(hipEventRecord(e0, s));
    for (int i = 0; i < reps; i++) f();
    CHECK(hipEventRecord(e1, s));
    CHECK(hipEventSynchronize(e1));
    float ms;
    CHECK(hipEventElapsedTime(&ms, e0, e1));
    printf("%-64s %8.1f us per slice of 8\n", name, ms * 1000 / reps / slices);
    fflush(stdout);
  };
  for (int round = 0; round < 2; round++) {
    time("mixing: 24 x 20480 f32, rows 81920 B apart", M / 8, [&] { k_gemv_f32_m(w_hc, 24, HC * E, h, M, y, part, s); });
    time("mixing, rows 16 floats further apart", M / 8, [&] { k_gemv_f32_m(w_hc_pad, 24, HC * E, h, M, y, part, s, HC * E + 16); });
    time("mixing, one slice at a time (M = 8, 32 calls)", M / 8, [&] { for (int i = 0; i < M / 8; i++) k_gemv_f32_m(w_hc, 24, HC * E, h + (size_t)i * 8 * HC * E, 8, y, part, s); });
    time("router-sized: 384 x 5120 f32 (padded rows)", M / 8, [&] { k_gemv_f32_m(w_rt, 384, E, h, M, y, part, s, E + 16); });
    time("compressor-sized: 512 x 5120 f32 (padded rows)", M / 8, [&] { k_gemv_f32_m(w_cmp, HD, E, h, M, y, part, s, E + 16); });
    time("attention core: window 128 + 512 compressed keys", M / 8, [&] {
      for (int t0 = 0; t0 < M; t0 += 8)
        k_attn_decode_m(q + (size_t)t0 * NH * HD, 8, NH, HD, ring, WIN, 6000 + t0, comp, ks.data(), tks.data(), sinks, 0.044f,
                        o + (size_t)t0 * NH * HD, scratch, s, WIN + 512);
    });
    time("attention core: window only", M / 8, [&] {
      std::vector<int> k0(8, 0);
      std::vector<const int*> t0s(8, nullptr);
      for (int t0 = 0; t0 < M; t0 += 8)
        k_attn_decode_m(q + (size_t)t0 * NH * HD, 8, NH, HD, ring, WIN, 6000 + t0, nullptr, k0.data(), t0s.data(), sinks, 0.044f,
                        o + (size_t)t0 * NH * HD, scratch, s, WIN + 512);
    });
  }
  return 0;
}
