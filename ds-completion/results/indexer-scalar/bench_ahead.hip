// Step 391: ahead.hip against the engine's k_index_scores_m: bits, and ms (best and median of 15, forms alternating)
#include "ahead.hip"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>
#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); abort(); } } while (0)
__global__ void fill_kernel(float* x, size_t n, uint32_t seed) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint32_t h = (uint32_t)i * 2654435761u ^ seed;
  h ^= h >> 13; h *= 0x5bd1e995; h ^= h >> 15;
  x[i] = ((h & 0xFFFF) / 32768.0f - 1.0f) * 0.25f;
}
int main() {
  hipStream_t s; CHECK(hipStreamCreate(&s));
  constexpr int MAXN = 250000, MAXM = 32;
  float *q, *keys, *w, *ref, *out;
  const size_t cells = (size_t)MAXN * MAXM;
  constexpr int C = 16; CHECK(hipMalloc(&q, (size_t)C * MAXM * 4096 * 4)); CHECK(hipMalloc(&keys, (size_t)MAXN * 128 * 4)); CHECK(hipMalloc(&w, MAXM * 32 * 4));
  CHECK(hipMalloc(&ref, cells * 4)); CHECK(hipMalloc(&out, cells * 4));
  fill_kernel<<<MAXM * 16, 256, 0, s>>>(q, (size_t)MAXM * 4096, 3);
  for (int c = 1; c < C; c++) CHECK(hipMemcpyAsync(q + (size_t)c * MAXM * 4096, q, (size_t)MAXM * 4096 * 4, hipMemcpyDeviceToDevice, s));
  fill_kernel<<<MAXN / 2, 256, 0, s>>>(keys, (size_t)MAXN * 128, 5);
  fill_kernel<<<4, 256, 0, s>>>(w, MAXM * 32, 7);
  const float ws = 1.0f / sqrtf(128.0f) / sqrtf(32.0f);
  std::vector<float> a(cells), b(cells);
  for (int M : {32, 3, 1}) for (int n : {30504, 250000}) {
    const int pos0 = n - M, tiles = (n + 255) / 256;
    std::vector<std::pair<const char*, std::function<void()>>> f;
    f.push_back({"engine", [&] { k_index_scores_m(q, 32, 128, keys, pos0, 1, M, w, ws, ref, n, s); }});
    static char nm[8][40]; int c = 0;
    for (int qpb : {1, 8}) for (int copies : {1, C}) if (qpb <= M) { snprintf(nm[c], 40, "ahead qpb %d copies %d", qpb, copies);
      f.push_back({nm[c++], [&, qpb, copies] { scores_ahead_kernel<<<dim3(tiles, (M + qpb - 1) / qpb), 256, 0, s>>>(q, keys, pos0, 1, M, w, ws, out, n, qpb, copies, MAXM * 4096); }}); }
    printf("M %2d keys %6d:", M, n);
    std::vector<std::vector<double>> t(f.size());
    for (int r = 0; r < 16; r++) for (size_t i = 0; i < f.size(); i++) {
      CHECK(hipStreamSynchronize(s)); const auto t0 = std::chrono::steady_clock::now(); f[i].second(); CHECK(hipStreamSynchronize(s));
      if (r) t[i].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    for (size_t i = 0; i < f.size(); i++) {
      size_t bad = 0;
      if (i) { CHECK(hipMemsetAsync(out, 0x7f, (size_t)M * n * 4, s)); f[i].second(); CHECK(hipStreamSynchronize(s));
        CHECK(hipMemcpy(a.data(), ref, (size_t)M * n * 4, hipMemcpyDeviceToHost)); CHECK(hipMemcpy(b.data(), out, (size_t)M * n * 4, hipMemcpyDeviceToHost));
        for (int y = 0; y < M; y++) bad += memcmp(&a[(size_t)y * n], &b[(size_t)y * n], (size_t)(pos0 + y + 1) * 4) != 0; }
      std::sort(t[i].begin(), t[i].end());
      printf("  %s %.3f/%.3f%s", f[i].first, t[i][0], t[i][t[i].size() / 2], !i ? "" : bad ? " DIFFERS" : " same");
    }
    printf("\n"); fflush(stdout);
  }
}
