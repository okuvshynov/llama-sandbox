// bench-slices: a prompt unit's 8-token slices back to back on an idle die (README step 223): the
// stream mixing's projection (24 rows of 4 x n_embd), the router-sized and compressor-sized ones,
// and the attention core, each as the engine issues them: 32 slices of 8 tokens, no host wait.
// Per slice: the time on the stream (events around the run) against the kernels' own time under
// rocprofv3 (docs/rocprof.md): the difference is the stream idle between launches.
//   bin-hip/bench-slices [reps]
#include "env.h"
#include "kernels.h"

#include <hip/hip_runtime.h>
#include <algorithm>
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
  float* scratch = dmalloc<float>((size_t)kAttnMaxTok * 24 * NH * (HD + 2));
  // README step 227: values and selections as a prompt has them (zeros and one key hid the memory side):
  // random queries and keys, per token its own 512 of 1,526 compressed rows (6,106 tokens at ratio 4), ascending
  const int NC = 1526;
  {
    std::vector<float> r((size_t)M * NH * HD);
    uint32_t x = 12345;
    auto rnd = [&] { x = x * 1664525u + 1013904223u; return ((x >> 8) & 0xffff) / 32768.0f - 1.0f; };
    for (float& v : r) v = rnd();
    CHECK(hipMemcpy(q, r.data(), r.size() * 4, hipMemcpyHostToDevice));
    for (float& v : r) v = rnd();
    CHECK(hipMemcpy(ring, r.data(), (size_t)(WIN + 512) * HD * 4, hipMemcpyHostToDevice));
    for (float& v : r) v = rnd();
    CHECK(hipMemcpy(comp, r.data(), (size_t)8192 * HD * 4, hipMemcpyHostToDevice));
  }
  int* topk = dmalloc<int>((size_t)M * K);
  {
    std::vector<int> all((size_t)M * K);
    uint32_t x = 777;
    for (int t = 0; t < M; t++) {
      std::vector<char> in(NC, 0);
      for (int n = 0; n < K;) {
        x = x * 1664525u + 1013904223u;
        const int i = (x >> 8) % NC;
        if (!in[i]) in[i] = 1, n++;
      }
      for (int i = 0, n = 0; i < NC; i++)
        if (in[i]) all[(size_t)t * K + n++] = i;
    }
    CHECK(hipMemcpy(topk, all.data(), all.size() * 4, hipMemcpyHostToDevice));
  }
  std::vector<int> ks(M, K);
  std::vector<const int*> tks(M);
  for (int t = 0; t < M; t++) tks[t] = topk + (size_t)t * K;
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
    for (int per : {8, 16, 32, kAttnMaxTok}) {  // README step 227: tokens per launch
      char name[96];
      snprintf(name, sizeof name, "attention core: window 128 + 512 compressed keys, %d per launch", per);
      time(name, M / 8, [&] {
        for (int t0 = 0; t0 < M; t0 += per)
          k_attn_decode_m(q + (size_t)t0 * NH * HD, per, NH, HD, ring, WIN, 6000 + t0, comp, ks.data() + t0, tks.data() + t0, sinks, 0.044f,
                          o + (size_t)t0 * NH * HD, scratch, s, WIN + 512);
      });
      snprintf(name, sizeof name, "attention core: window only, %d per launch", per);
      time(name, M / 8, [&] {
        std::vector<int> k0(per, 0);
        std::vector<const int*> t0s(per, nullptr);
        for (int t0 = 0; t0 < M; t0 += per)
          k_attn_decode_m(q + (size_t)t0 * NH * HD, per, NH, HD, ring, WIN, 6000 + t0, nullptr, k0.data(), t0s.data(), sinks, 0.044f,
                          o + (size_t)t0 * NH * HD, scratch, s, WIN + 512);
      });
    }
  }
  // README step 227: the attention core's two partial kernels and any number of tokens per launch, bit for bit:
  // the kernel follows the tokens per launch (the second one from 16), DS_ATTN_PER sets them (default 8); DS_ATTN_DUMP=FILE
  // writes the results of three passes, and the files of two runs are compared with cmp
  if (const char* f = getenv("DS_ATTN_DUMP")) {
    std::vector<int> k0(8, 0);
    std::vector<const int*> t0s(8, nullptr);
    std::vector<float> out((size_t)M * NH * HD);
    FILE* fp = fopen(f, "wb");
    for (int pass = 0; pass < 3; pass++) {  // all keys; window only; mixed counts, one below a chunk's end
      std::vector<int> kk(M);
      for (int t = 0; t < M; t++) kk[t] = pass == 0 ? K : pass == 1 ? 0 : (t * 37) % (K + 1);
      const int per = env_int("DS_ATTN_PER", 8);
      for (int t0 = 0; t0 < M; t0 += per)
        k_attn_decode_m(q + (size_t)t0 * NH * HD, std::min(per, M - t0), NH, HD, ring, WIN, (pass == 2 ? 40 : 6000) + t0, comp, kk.data() + t0, tks.data() + t0, sinks, 0.044f,
                        o + (size_t)t0 * NH * HD, scratch, s, WIN + 512);
      CHECK(hipStreamSynchronize(s));
      CHECK(hipMemcpy(out.data(), o, out.size() * 4, hipMemcpyDeviceToHost));
      fwrite(out.data(), 4, out.size(), fp);
    }
    fclose(fp);
  }
  return 0;
}
