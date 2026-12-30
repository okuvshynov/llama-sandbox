// Step 396: the rate of v_fmac_f32 in its three encodings, registers only: 4 bytes (e32), 8 bytes (e64's v_fma_f32), 8 bytes with DPP;
// a loop body of 256 or 2,048 instructions; 1, 2 or 4 waves a SIMD. Percent of 64 multiply-adds a clock and compute unit.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#define R4(x) x x x x
#define R16(x) R4(R4(x))
#define R256(x) R16(R16(x))
#define E32 "v_fmac_f32_e32 %0, %4, %5\nv_fmac_f32_e32 %1, %4, %5\nv_fmac_f32_e32 %2, %4, %5\nv_fmac_f32_e32 %3, %4, %5\n"
#define E64 "v_fma_f32 %0, %4, %5, %0\nv_fma_f32 %1, %4, %5, %1\nv_fma_f32 %2, %4, %5, %2\nv_fma_f32 %3, %4, %5, %3\n"
#define D1(r) "v_fmac_f32_dpp %" #r ", %4, %5 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf\n"
#define DPP D1(0) D1(1) D1(2) D1(3)
#define MIX "v_fmac_f32_e32 %0, %4, %5\n" D1(1) "v_fmac_f32_e32 %2, %4, %5\n" D1(3)
#define BODY(X) asm volatile(X : "+v"(a), "+v"(b), "+v"(c), "+v"(d) : "v"(x), "v"(y))
template <int KIND, bool LONG>
__global__ void rate_kernel(int n, float x0, float* out) {
  float a = 0, b = 1, c = 2, d = 3, x = x0 + threadIdx.x, y = x0;
  for (int i = 0; i < n; i++) {
    if (KIND == 0) { if (LONG) { BODY(R256(E32) R256(E32)); } else BODY(R4(R16(E32))); }
    if (KIND == 1) { if (LONG) { BODY(R256(E64) R256(E64)); } else BODY(R4(R16(E64))); }
    if (KIND == 2) { if (LONG) { BODY(R256(DPP) R256(DPP)); } else BODY(R4(R16(DPP))); }
    if (KIND == 3) { if (LONG) { BODY(R256(MIX) R256(MIX)); } else BODY(R4(R16(MIX))); }
  }
  if (a + b + c + d == 12345.0f) out[0] = a;
}
int main() {
  hipStream_t s; hipStreamCreate(&s);
  float* out; hipMalloc(&out, 64);
  auto run = [&](auto k, int n, int waves) {
    double best = 1e30;
    for (int r = 0; r < 5; r++) {
      hipStreamSynchronize(s);
      const auto t0 = std::chrono::steady_clock::now();
      k(n, waves);
      hipStreamSynchronize(s);
      best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    return best;
  };
#define ROW(name, KIND, LONG) { \
    auto k = [&](int n, int waves) { rate_kernel<KIND, LONG><<<64 * waves, 256, 0, s>>>(n, 0.0f, out); }; \
    printf("%-22s body %4d:", name, LONG ? 2048 : 256); \
    for (int waves : {1, 2, 4}) { \
      const int n1 = LONG ? 250 : 2000, n2 = 11 * n1; \
      const double t = run(k, n2, waves) - run(k, n1, waves); \
      printf("  %d waves %5.1f%%", waves, 100.0 * (n2 - n1) * (LONG ? 2048 : 256) * 256.0 * 64 * waves / (t * 4096 * 1608e6)); } \
    printf("\n"); }
  ROW("e32, 4 bytes", 0, false) ROW("e32, 4 bytes", 0, true)
  ROW("e64, 8 bytes", 1, false) ROW("e64, 8 bytes", 1, true)
  ROW("dpp, 8 bytes", 2, false) ROW("dpp, 8 bytes", 2, true)
  ROW("e32 and dpp in turn", 3, false) ROW("e32 and dpp in turn", 3, true)
}
