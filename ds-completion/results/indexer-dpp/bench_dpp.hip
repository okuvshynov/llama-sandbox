// Step 396: (1) how many bytes a clock a compute unit's shared memory gives; (2) the engine's k_index_scores_m against
// dpp.hip's forms, times and bits. Random keys and queries, no model. run.sh builds and runs it.
#include "dpp.hip"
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
// 16 reads of 16 bytes a pass and nothing else; same: all lanes one address, else neighbouring ones
__global__ void __launch_bounds__(256) lds_kernel(int passes, int same, float* out) {
  __shared__ float4 a[1024];
  for (int i = threadIdx.x; i < 1024; i += 256) a[i] = make_float4(i, i, i, i);
  __syncthreads();
  const int at = (same ? 0 : threadIdx.x % 64) * 16;
  const int addr = at;  // (a is the kernel's only shared array: it starts at 0)
  float4 r = {};
  for (int p = 0; p < passes; p++) {
#define RD "ds_read_b128 %0, %1\n"
    asm volatile(RD RD RD RD RD RD RD RD RD RD RD RD RD RD RD RD "s_waitcnt lgkmcnt(0)\n" : "=&v"(r) : "v"(addr));
  }
  if (r.x == -1.0f) out[0] = r.y;
}
int main() {
  constexpr int MAXM = 32, MAXN = 250000, IH = 32, ID = 128, REPS = 15;
  hipStream_t s;
  CHECK(hipStreamCreate(&s));
  float *q, *keys, *w, *ref, *out;
  CHECK(hipMalloc(&q, (size_t)MAXM * IH * ID * 4));
  CHECK(hipMalloc(&keys, (size_t)MAXN * ID * 4));
  CHECK(hipMalloc(&w, (size_t)MAXM * IH * 4));
  CHECK(hipMalloc(&ref, (size_t)MAXM * MAXN * 4));
  CHECK(hipMalloc(&out, (size_t)MAXM * MAXN * 4));
  fill_kernel<<<(MAXM * IH * ID + 255) / 256, 256, 0, s>>>(q, (size_t)MAXM * IH * ID, 3);
  fill_kernel<<<(MAXN * ID + 255) / 256, 256, 0, s>>>(keys, (size_t)MAXN * ID, 5);
  fill_kernel<<<(MAXM * IH + 255) / 256, 256, 0, s>>>(w, (size_t)MAXM * IH, 7);
  CHECK(hipStreamSynchronize(s));
  auto ms1 = [&](const std::function<void()>& f) {
    CHECK(hipStreamSynchronize(s));
    const auto t0 = std::chrono::steady_clock::now();
    f();
    CHECK(hipStreamSynchronize(s));
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };
  for (int same = 0; same < 2; same++) {  // 64 compute units, a block each; the difference of two lengths, so no launch in it
    double a = 1e30, b = 1e30;
    for (int r = 0; r < 5; r++) {
      a = std::min(a, ms1([&] { lds_kernel<<<64, 256, 0, s>>>(2000, same, out); }));
      b = std::min(b, ms1([&] { lds_kernel<<<64, 256, 0, s>>>(22000, same, out); }));
    }
    printf("shared memory, %-28s %6.1f bytes a clock and compute unit (at 1608 MHz)\n", same ? "all lanes one address:" : "neighbouring addresses:",
           20000.0 * 16 * 16 * 256 / ((b - a) * 1e-3 * 1608e6));
  }
  const float wscale = 1.0f / sqrtf((float)ID) / sqrtf((float)IH);
  struct Shape { int M, n; };
  for (const Shape sh : {Shape{32, 30504}, {32, 250000}, {3, 250000}, {3, 125000}, {3, 30504}, {1, 250000}, {1, 5000}}) {
    const int M = sh.M, pos0 = sh.n - M, stride = sh.n, qpb = std::max(1, std::min(M, ((sh.n + 255) / 256) / 4));
    double madds = 0;
    for (int y = 0; y < M; y++) madds += (double)(pos0 + y + 1) * IH * ID;
    struct Form { const char* name; std::function<void()> f; std::vector<double> t; size_t bad; };
#define F(QB, AH, NX) [&] { scores_dpp_kernel<QB, AH, NX><<<dim3((sh.n + 255) / 256, (M + qpb - 1) / qpb), 256, 0, s>>>(q, keys, pos0, 1, M, w, wscale, out, stride, qpb); }
    std::vector<Form> forms;
    forms.push_back({"the engine", [&] { k_index_scores_m(q, IH, ID, keys, pos0, 1, M, w, wscale, out, stride, s); }, {}, 0});
    forms.push_back({"dpp, 8 heads", F(8, false, false), {}, 0});
    forms.push_back({"dpp, 8 heads, next query", F(8, false, true), {}, 0});
    forms.push_back({"dpp, 8 heads, ahead, next query", F(8, true, true), {}, 0});
    forms.push_back({"dpp, 4 heads, next query", F(4, false, true), {}, 0});
    forms.push_back({"dpp, 4 heads, ahead, next query", F(4, true, true), {}, 0});
    CHECK(hipMemsetAsync(ref, 0, (size_t)M * stride * 4, s));
    k_index_scores_m(q, IH, ID, keys, pos0, 1, M, w, wscale, ref, stride, s);
    std::vector<uint32_t> hr((size_t)M * stride), ho(hr.size());
    CHECK(hipStreamSynchronize(s));
    CHECK(hipMemcpy(hr.data(), ref, hr.size() * 4, hipMemcpyDeviceToHost));
    for (Form& f : forms) {
      CHECK(hipMemsetAsync(out, 0, (size_t)M * stride * 4, s));
      f.f();
      CHECK(hipStreamSynchronize(s));
      CHECK(hipMemcpy(ho.data(), out, ho.size() * 4, hipMemcpyDeviceToHost));
      for (size_t i = 0; i < hr.size(); i++) f.bad += hr[i] != ho[i];
    }
    for (int r = 0; r < REPS; r++)
      for (Form& f : forms) f.t.push_back(ms1(f.f));
    printf("%d queries, %d keys, qpb %d\n", M, sh.n, qpb);
    double base = 0;
    for (Form& f : forms) {
      std::sort(f.t.begin(), f.t.end());
      if (!base) base = f.t[REPS / 2];
      printf("  %-34s %7.3f / %7.3f ms  %5.1f%% of the peak  x%.2f  %s\n", f.name, f.t[0], f.t[REPS / 2],
             100 * madds / (f.t[0] * 1e-3 * 4096 * 1608e6), base / f.t[REPS / 2], f.bad ? (std::to_string(f.bad) + " scores differ").c_str() : "the same bits");
    }
    fflush(stdout);
  }
}
