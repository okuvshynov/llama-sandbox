// Step 391, first form: the query in scalar registers (one value a wave), the key in vector registers; no shared memory, no barrier. Not kept.
#include "../../src/kernels.h"
typedef float f16 __attribute__((ext_vector_type(16)));
typedef const __attribute__((address_space(4))) f16* cf16;
typedef const __attribute__((address_space(4))) float* cf;
__device__ __forceinline__ float dot_head(cf16 q, const float (&k)[128]) {
#pragma clang fp contract(off)
  float d = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const f16 v = q[i];
#pragma unroll
    for (int j = 0; j < 16; j++) d = __builtin_fmaf(v[j], k[i * 16 + j], d);
  }
  return fmaxf(d, 0.0f);
}
// the sum of heads B, B + S, ...: first h with h + 16, the last addition joins the even and the odd heads
template <int B, int S>
__device__ __forceinline__ float heads(const float* q, cf w, float ws, const float (&k)[128]) {
#pragma clang fp contract(off)
  if constexpr (S == 16) {
    const float a = dot_head((cf16)(q + B * 128), k), b = dot_head((cf16)(q + (B + 16) * 128), k);
    return __builtin_fmaf(a, w[B] * ws, b * (w[B + 16] * ws));
  } else {
    const float a = heads<B, 2 * S>(q, w, ws, k);
    return a + heads<B + S, 2 * S>(q, w, ws, k);
  }
}
__global__ void __launch_bounds__(256) scores_scalar_kernel(const float* q, const float* keys, int pos0, int ratio, int M, const float* w,
                                                            float wscale, float* score, int stride, int qpb) {
  const int tile0 = blockIdx.x * blockDim.x, key = tile0 + threadIdx.x;
  const int y_end = min(M, ((int)blockIdx.y + 1) * qpb);
  if (tile0 >= (pos0 + y_end) / ratio) return;
  const float4* kp = (const float4*)(keys + (size_t)min(key, (pos0 + M) / ratio - 1) * 128);
  float k[128];
#pragma unroll
  for (int i = 0; i < 32; i++) { const float4 v = kp[i]; k[4 * i] = v.x; k[4 * i + 1] = v.y; k[4 * i + 2] = v.z; k[4 * i + 3] = v.w; }
  for (int y = blockIdx.y * qpb; y < y_end; y++) {
    const int n = (pos0 + y + 1) / ratio;
    if (tile0 >= n) continue;
    const float s = heads<0, 1>(q + (size_t)y * 32 * 128, (cf)(w + (size_t)y * 32), wscale, k);
    if (key < n) score[(size_t)y * stride + key] = s;
  }
}
