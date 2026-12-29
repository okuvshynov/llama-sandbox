// Step 391, second form: as late.hip, the next 32 values asked for a batch (32 multiply-adds, 128 cycles) before their use. Not kept.
#include "../../src/kernels.h"
typedef float f16 __attribute__((ext_vector_type(16)));
typedef const __attribute__((address_space(4))) f16* cf16;
constexpr int rev5(int i) { return (i & 1) << 4 | (i & 2) << 2 | (i & 4) | (i & 8) >> 2 | (i & 16) >> 4; }
struct Stream { cf16 q; f16 a, b; };
template <int T>  // batch T of the query's 128: 32 dims of head rev5(T / 4)
__device__ __forceinline__ void load(Stream& s) {
  if constexpr (T < 128) { constexpr int o = rev5(T / 4) * 8 + (T % 4) * 2; s.a = s.q[o]; s.b = s.q[o + 1]; }
}
template <int T>
__device__ __forceinline__ float batch(Stream& s, const float (&k)[128], float d) {
#pragma clang fp contract(off)
  const f16 a = s.a, b = s.b;
  constexpr int k0 = (T % 4) * 32;
  d = __builtin_fmaf(a[0], k[k0], d);            // waits for this batch; then nothing is outstanding
  asm volatile("" : "+s"(s.q), "+v"(d));          // the next batch's address is known only now
  load<T + 1>(s);
#pragma unroll
  for (int j = 1; j < 16; j++) d = __builtin_fmaf(a[j], k[k0 + j], d);
#pragma unroll
  for (int j = 0; j < 16; j++) d = __builtin_fmaf(b[j], k[k0 + 16 + j], d);
  asm volatile("" : "+v"(d));
  return d;
}
template <int H>
__device__ __forceinline__ float head(Stream& s, const float (&k)[128]) {
  float d = batch<4 * H>(s, k, 0.0f);
  d = batch<4 * H + 1>(s, k, d); d = batch<4 * H + 2>(s, k, d); d = batch<4 * H + 3>(s, k, d);
  return fmaxf(d, 0.0f);
}
template <int I, int N>  // the leaves I .. I + N - 1 in the order of the sum's tree
__device__ __forceinline__ float tree(Stream& s, const float (&k)[128], const float (&w)[32]) {
#pragma clang fp contract(off)
  if constexpr (N == 2) {
    const float a = head<I>(s, k), b = head<I + 1>(s, k);
    return __builtin_fmaf(a, w[rev5(I)], b * w[rev5(I + 1)]);
  } else {
    const float a = tree<I, N / 2>(s, k, w);
    return a + tree<I + N / 2, N / 2>(s, k, w);
  }
}
// COPIES: q is that many copies of the slice's queries, stride_q floats apart; a block reads one of them
__global__ void __launch_bounds__(256) scores_ahead_kernel(const float* q, const float* keys, int pos0, int ratio, int M, const float* w,
                                                           float wscale, float* score, int stride, int qpb, int copies, int stride_q) {
  const int tile0 = blockIdx.x * blockDim.x, key = tile0 + threadIdx.x;
  const int y_end = min(M, ((int)blockIdx.y + 1) * qpb);
  if (tile0 >= (pos0 + y_end) / ratio) return;
  q += (size_t)((blockIdx.x + blockIdx.y) % copies) * stride_q;
  const float4* kp = (const float4*)(keys + (size_t)min(key, (pos0 + M) / ratio - 1) * 128);
  float k[128];
#pragma unroll
  for (int i = 0; i < 32; i++) { const float4 v = kp[i]; k[4 * i] = v.x; k[4 * i + 1] = v.y; k[4 * i + 2] = v.z; k[4 * i + 3] = v.w; }
  int z; asm volatile("v_mov_b32_e32 %0, 0" : "=v"(z));  // a zero the compiler takes for a thread's own: w by vector loads
  for (int y = blockIdx.y * qpb; y < y_end; y++) {
    const int n = (pos0 + y + 1) / ratio;
    if (tile0 >= n) continue;
    float wv[32];
    const float4* wp = (const float4*)(w + (size_t)y * 32) + z;
#pragma unroll
    for (int i = 0; i < 8; i++) { const float4 v = wp[i]; wv[4 * i] = v.x * wscale; wv[4 * i + 1] = v.y * wscale; wv[4 * i + 2] = v.z * wscale; wv[4 * i + 3] = v.w * wscale; }
    Stream s; s.q = (cf16)(q + (size_t)y * 4096);
    load<0>(s);
    const float r = tree<0, 32>(s, k, wv);
    if (key < n) score[(size_t)y * stride + key] = r;
  }
}
