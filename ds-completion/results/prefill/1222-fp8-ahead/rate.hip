// How many clocks a wave's instruction takes on a compute unit, all CUs full of 4-wave blocks.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <algorithm>
#define X4(a) a a a a
#define X16(a) X4(X4(a))
// CH: independent chains the instructions rotate over (1: each needs the one before it)
enum { FMAC, FMA64, DOT2, MADMIX, PERM, MUL, DOT2MIX };
template <int OP, int CH> __global__ void rate(float* out, int n) {
  float a = threadIdx.x, b = n, c0 = 0, c1 = 1, c2 = 2, c3 = 3;
  for (int i = 0; i < n; i++) {
#define ONE(INS, T) if constexpr (CH == 1) asm volatile(X16(X4(INS(0) T)) : "+v"(c0) : "v"(a), "v"(b)); \
   else if constexpr (CH == 2) asm volatile(X16(X4(INS(0) T) ) : "+v"(c0), "+v"(c1) : "v"(a), "v"(b));
#define V4(I0, I1, I2, I3) asm volatile(X16(I0 I1 I2 I3) : "+v"(c0), "+v"(c1), "+v"(c2), "+v"(c3) : "v"(a), "v"(b))
#define S_(op, r, tail) op " %" #r ", %4, %5" tail "\n"
#define RUN(op, tl0, tl1, tl2, tl3) \
   if constexpr (CH == 1) V4(S_(op, 0, tl0), S_(op, 0, tl0), S_(op, 0, tl0), S_(op, 0, tl0)); \
   else if constexpr (CH == 2) V4(S_(op, 0, tl0), S_(op, 1, tl1), S_(op, 0, tl0), S_(op, 1, tl1)); \
   else V4(S_(op, 0, tl0), S_(op, 1, tl1), S_(op, 2, tl2), S_(op, 3, tl3));
    if constexpr (OP == FMAC) { RUN("v_fmac_f32_e32", "", "", "", "") }
    if constexpr (OP == FMA64) { RUN("v_fma_f32", ", %0", ", %1", ", %2", ", %3") }
    if constexpr (OP == DOT2) { RUN("v_dot2_f32_f16", ", %0", ", %1", ", %2", ", %3") }
    if constexpr (OP == MADMIX) { RUN("v_fma_mix_f32", ", %0", ", %1", ", %2", ", %3") }
    if constexpr (OP == PERM) { RUN("v_perm_b32", ", %0", ", %1", ", %2", ", %3") }
    if constexpr (OP == MUL) { RUN("v_mul_f32_e32", "", "", "", "") }
    if constexpr (OP == DOT2MIX) V4("v_dot2_f32_f16 %0, %4, %5, %0\n", "v_mul_f32_e32 %1, %4, %5\n", "v_dot2_f32_f16 %2, %4, %5, %2\n", "v_mul_f32_e32 %3, %4, %5\n");
  }
  if (c0 + c1 + c2 + c3 == 12345.678f) out[0] = 1;
}
static float* out;
template <int OP, int CH> void go(const char* name) {
  hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
  const int n = 4000, blocks = 64 * 4;  // 4 blocks of 4 waves per CU = 4 waves per SIMD
  float best = 1e9;
  for (int r = 0; r < 5; r++) {
    hipEventRecord(e0); rate<OP, CH><<<blocks, 256>>>(out, n); hipEventRecord(e1); hipEventSynchronize(e1);
    float ms; hipEventElapsedTime(&ms, e0, e1); best = std::min(best, ms);
  }
  const double inst = 64.0 * n * 16;  // per CU: 16 waves x n x 64
  printf("%-34s chains %d: %.3f ms, %.2f clocks per instruction at 1608 MHz\n", name, CH, best, best * 1e-3 * 1608e6 / inst);
}
int main() {
  hipMalloc(&out, 64);
  go<FMAC, 1>("v_fmac_f32 (4 bytes)"); go<FMAC, 4>("v_fmac_f32 (4 bytes)"); go<FMA64, 1>("v_fma_f32 (8 bytes)"); go<FMA64, 4>("v_fma_f32 (8 bytes)");
  go<DOT2, 1>("v_dot2_f32_f16"); go<DOT2, 2>("v_dot2_f32_f16"); go<DOT2, 4>("v_dot2_f32_f16");
  go<DOT2MIX, 4>("v_dot2, v_mul alternating"); go<MADMIX, 4>("v_fma_mix_f32"); go<PERM, 4>("v_perm_b32"); go<MUL, 4>("v_mul_f32");
}
