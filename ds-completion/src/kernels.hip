#include "kernels.h"
#include "row_hash.h"
#include "fp8_gemv.h"
#include "lanes.h"

#include <stdexcept>
#include <string>

#include <algorithm>

// ================================================================== helpers

__device__ inline float warp_sum(float v) { return lane_sum<64>(v); }

// sum over the block (blockDim.x a multiple of 64, <= 1024); every thread gets the result
__device__ inline float block_sum(float v) {
  __shared__ float red[16];
  __shared__ float total;
  v = warp_sum(v);
  const int w = threadIdx.x >> 6, l = threadIdx.x & 63;
  if (l == 0) red[w] = v;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0;
    for (int i = 0; i < (int)(blockDim.x >> 6); i++) t += red[i];
    total = t;
  }
  __syncthreads();
  const float r = total;
  __syncthreads();
  return r;
}

__device__ inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

// the fake-quant rounding rules, identical to src/fakequant.cpp (ties to even, saturating)
__device__ inline float e4m3_round(float v) {
  const float a = fminf(fabsf(v), 448.0f);
  if (a == 0.0f) return copysignf(0.0f, v);
  int e;
  frexpf(a, &e);
  const int binade = max(e - 1, -6);
  const float q = ldexpf(1.0f, binade - 3);
  return copysignf(fminf(rintf(a / q) * q, 448.0f), v);
}

__device__ inline float e2m1_round(float v) {
  const float a = fminf(fabsf(v), 6.0f);
  const float q = a < 2.0f ? 0.5f : a < 4.0f ? 1.0f : 2.0f;
  return copysignf(rintf(a / q) * q, v);
}

__device__ inline float pow2_ceil(float v) {
  int e;
  const float m = frexpf(v, &e);
  return ldexpf(1.0f, m == 0.5f ? e - 1 : e);
}

static inline int cdiv(int a, int b) { return (a + b - 1) / b; }

// ================================================================== norms, fake quantization

__global__ void rms_norm_kernel(const float* x, const float* w, float* y, int n, float eps) {
  const float* xr = x + (size_t)blockIdx.x * n;
  float* yr = y + (size_t)blockIdx.x * n;
  float ss = 0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
  const float r = rsqrtf(block_sum(ss) / n + eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * (w ? w[i] : 1.0f);
}

void k_rms_norm(const float* x, const float* w, float* y, int n, int rows, float eps, hipStream_t s) {
  rms_norm_kernel<<<rows, 256, 0, s>>>(x, w, y, n, eps);
}

template <int B, bool E4M3_SCALE>
__global__ void fq4_kernel(float* x, int n_blocks) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= n_blocks) return;
  float* xb = x + (size_t)b * B;
  float amax = 0;
  for (int j = 0; j < B; j++) amax = fmaxf(amax, fabsf(xb[j]));
  float sc;
  if (E4M3_SCALE) sc = e4m3_round(fmaxf(amax, 6.0f * 0x1p-9f) / 6.0f);
  else sc = pow2_ceil(fmaxf(amax, 6.0f * 0x1p-126f) * (1.0f / 6.0f));
  for (int j = 0; j < B; j++) xb[j] = e2m1_round(fminf(fmaxf(xb[j] / sc, -6.0f), 6.0f)) * sc;
}

void k_fq4(float* x, int n, bool e4m3_scale_16, hipStream_t s) {
  if (e4m3_scale_16) fq4_kernel<16, true><<<cdiv(n / 16, 256), 256, 0, s>>>(x, n / 16);
  else fq4_kernel<32, false><<<cdiv(n / 32, 256), 256, 0, s>>>(x, n / 32);
}

// ================================================================== matrix-vector

// One load step of a GEMV lane: the activations (XV, loaded once and reusable for several rows)
// against one row's weights. load_dot = dotw(load_x): every GEMV uses the same expression, so the
// single- and multi-row kernels round identically.
template <typename T> struct XV;
template <> struct XV<float> { float4 a; };
template <> struct XV<uint16_t> { float4 a, b; };

template <typename T>
__device__ inline XV<T> load_x(const float* x, int k);
template <>
__device__ inline XV<float> load_x<float>(const float* x, int k) { return {*(const float4*)(x + k)}; }
template <>
__device__ inline XV<uint16_t> load_x<uint16_t>(const float* x, int k) {
  return {*(const float4*)(x + k), *(const float4*)(x + k + 4)};
}

template <typename T>
__device__ inline float dotw(const T* w, int k, const XV<T>& x);
template <>
__device__ inline float dotw<float>(const float* w, int k, const XV<float>& x) {
  const float4 a = *(const float4*)(w + k), b = x.a;
  return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}
template <>
__device__ inline float dotw<uint16_t>(const uint16_t* w, int k, const XV<uint16_t>& x) {  // 8 bf16
  const uint4 a = *(const uint4*)(w + k);
  const float4 b0 = x.a, b1 = x.b;
  auto lo = [](uint32_t v) { return __uint_as_float(v << 16); };
  auto hi = [](uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); };
  return lo(a.x) * b0.x + hi(a.x) * b0.y + lo(a.y) * b0.z + hi(a.y) * b0.w + lo(a.z) * b1.x + hi(a.z) * b1.y +
         lo(a.w) * b1.z + hi(a.w) * b1.w;
}

template <typename T>
__device__ inline float load_dot(const T* w, const float* x, int k) { return dotw<T>(w, k, load_x<T>(x, k)); }

// one wave per (row, K chunk); partial[split][row], then a reduction over the splits
template <typename T, int VEC>
__global__ void gemv_partial_kernel(const T* W, int N, int K, int ST, int chunk, int b0, const float* x, float* partial) {
  const int row = (blockIdx.x + b0) * 4 + (threadIdx.x >> 6), lane = threadIdx.x & 63;
  if (row >= N) return;  // whole waves exit together
  const int k0 = blockIdx.y * chunk, k1 = min(K, k0 + chunk);
  const T* wr = W + (size_t)row * ST;
  float acc = 0;
  for (int k = k0 + lane * VEC; k < k1; k += 64 * VEC) acc += load_dot<T>(wr, x, k);
  acc = warp_sum(acc);
  if (lane == 0) partial[(size_t)blockIdx.y * N + row] = acc;
}

// the compressor's 512 x 5120 f32 has 2048 waves (stall_split, fp8_gemv.h): up to 3 inputs its work
// is shorter than that launch's ~48 us, so it goes out as two launches (the same rows, the same bits)
static int gemv_split(int nx, int ny, int M) { return M <= 3 ? stall_split(nx, ny, 4) : nx; }

// f32 rows a multiple of 4096 bytes apart read slowly, as the fp8 ones (README steps 101, 102)
int f32_row_stride(int K) {
  return (K * 4) % 4096 == 0 ? K + 16 : K;
}

// A row's K in chunks: enough (row, chunk) waves to fill the GPU; a chunk is a multiple of one wave step. Every GEMV of a matrix
// takes the same chunks, whatever its number of inputs: they are part of the sum's order, so of its bits
struct KChunks { int splits, chunk; };
static KChunks k_chunks(int N, int K, int step) {
  int splits = 1;
  while (splits < kSplitMax && (int64_t)N * splits < 2048 && K / (splits * 2) >= step * 2) splits *= 2;
  const int chunk = cdiv(cdiv(K, splits), step) * step;
  return {cdiv(K, chunk), chunk};
}

static void split_sum(const float* partial, int N, int splits, int M, float* y, hipStream_t s);  // below

template <typename T, int VEC>
static void gemv(const T* W, int N, int K, int ST, const float* x, float* y, float* partial, hipStream_t s) {
  const auto [splits, chunk] = k_chunks(N, K, 64 * VEC);
  const int nx = cdiv(N, 4), b1 = gemv_split(nx, splits, 1);
  gemv_partial_kernel<T, VEC><<<dim3(b1, splits), 256, 0, s>>>(W, N, K, ST ? ST : K, chunk, 0, x, partial);
  if (b1 < nx) gemv_partial_kernel<T, VEC><<<dim3(nx - b1, splits), 256, 0, s>>>(W, N, K, ST ? ST : K, chunk, b1, x, partial);
  split_sum(partial, N, splits, 1, y, s);
}

// M inputs: the same splits and lane order as gemv_partial_kernel, one accumulator per input
// and row. A wave takes R rows and loads each input's activations once per step for all of them
// (without that, the activation loads, not the weights, bound a long matrix like the head).
template <typename T, int VEC, int M, int R>
__global__ void gemv_partial_m_kernel(const T* W, int N, int K, int ST, int chunk, int b0, const float* x, float* partial) {
  const int row0 = ((blockIdx.x + b0) * 4 + (threadIdx.x >> 6)) * R, lane = threadIdx.x & 63;
  if (row0 >= N) return;
  const int k0 = blockIdx.y * chunk, k1 = min(K, k0 + chunk);
  float acc[R][M];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int m = 0; m < M; m++) acc[r][m] = 0;
  for (int k = k0 + lane * VEC; k < k1; k += 64 * VEC) {
    XV<T> xv[M];
#pragma unroll
    for (int m = 0; m < M; m++) xv[m] = load_x<T>(x + (size_t)m * K, k);
#pragma unroll
    for (int r = 0; r < R; r++) {
      const T* wr = W + (size_t)min(row0 + r, N - 1) * ST;  // rows past N redo the last one, unwritten
#pragma unroll
      for (int m = 0; m < M; m++) acc[r][m] += dotw<T>(wr, k, xv[m]);
    }
  }
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int m = 0; m < M; m++) {
      const float v = warp_sum(acc[r][m]);
      if (lane == 0 && row0 + r < N) partial[((size_t)m * gridDim.y + blockIdx.y) * N + row0 + r] = v;
    }
}

// a row's chunks into its result, per input; B chunks are read together (one after another each waits for memory, step 407), added in their order
template <int B>
__global__ void split_sum_m_kernel(const float* partial, int N, int splits, float* y) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y;
  if (n >= N) return;
  partial += (size_t)m * splits * N + n;
  float v = 0;
  for (int s = 0; s < splits; s += B) {
    float a[B];
#pragma unroll
    for (int b = 0; b < B; b++) a[b] = partial[(size_t)min(s + b, splits - 1) * N];
#pragma unroll
    for (int b = 0; b < B; b++)
      if (s + b < splits) v += a[b];
  }
  y[(size_t)m * N + n] = v;
}

static void split_sum(const float* partial, int N, int splits, int M, float* y, hipStream_t s) {
  const dim3 grid(cdiv(N, 256), M);
  if (splits > 1) split_sum_m_kernel<8><<<grid, 256, 0, s>>>(partial, N, splits, y);
  else split_sum_m_kernel<1><<<grid, 256, 0, s>>>(partial, N, splits, y);
}

// The head (bf16, many rows, one K chunk; README step 62): the block's waves share each step's
// activations through LDS, loaded once per block instead of once per wave from L2. Per lane and
// row the same dotw over the same k in the same order as gemv_partial_m_kernel: the same bits.
template <int M, int R, int WAVES>
__global__ void __launch_bounds__(64 * WAVES) gemv_head_m_kernel(const uint16_t* W, int N, int K, int ST,
                                                                 const float* x, float* partial) {
  constexpr int STEP = 64 * 8;  // elements per load step (64 lanes x 8 bf16)
  __shared__ float4 xs[M][STEP / 4];
  const int lane = threadIdx.x & 63, row0 = (blockIdx.x * WAVES + (threadIdx.x >> 6)) * R;
  float acc[R][M];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int m = 0; m < M; m++) acc[r][m] = 0;
  for (int k = 0; k < K; k += STEP) {
    __syncthreads();
    for (int i = threadIdx.x; i < M * (STEP / 4); i += blockDim.x) {
      const int m = i / (STEP / 4), j = i - m * (STEP / 4);
      xs[m][j] = *(const float4*)(x + (size_t)m * K + k + j * 4);
    }
    __syncthreads();
    if (row0 < N) {  // no early return: every wave takes part in the barriers
      XV<uint16_t> xv[M];
#pragma unroll
      for (int m = 0; m < M; m++) xv[m] = {xs[m][lane * 2], xs[m][lane * 2 + 1]};
#pragma unroll
      for (int r = 0; r < R; r++) {
        const uint16_t* wr = W + (size_t)min(row0 + r, N - 1) * ST;
#pragma unroll
        for (int m = 0; m < M; m++) acc[r][m] += dotw<uint16_t>(wr, k + lane * 8, xv[m]);
      }
    }
  }
  if (row0 >= N) return;
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int m = 0; m < M; m++) {
      const float v = warp_sum(acc[r][m]);
      if (lane == 0 && row0 + r < N) partial[(size_t)m * N + row0 + r] = v;
    }
}

template <int R, int WAVES>
static bool gemv_head_launch(const uint16_t* W, int N, int K, int ST, const float* x, int M, float* partial, hipStream_t s) {
  const dim3 grid(cdiv(N, WAVES * R));
  switch (M) {
#define HC(mm) case mm: gemv_head_m_kernel<mm, R, WAVES><<<grid, 64 * WAVES, 0, s>>>(W, N, K, ST, x, partial); return true;
    HC(1) HC(2) HC(3) HC(4) HC(5) HC(6) HC(7) HC(8)
#undef HC
    default: return false;
  }
}

template <typename T, int VEC>
static void gemv_m(const T* W, int N, int K, int ST, const float* x, int M, float* y, float* partial, hipStream_t s) {
  if (!ST) ST = K;
  const auto [splits, chunk] = k_chunks(N, K, 64 * VEC);
  // several rows per wave only when the rows alone fill the GPU many times over (the head);
  // measured on the head (bench-kernels --bitwise): 4 rows best up to 3 inputs, 2 above
  if constexpr (sizeof(T) == 2) {
    // measured (bench-kernels --bitwise, the head at 2-8 inputs): 2 rows per wave, 8 waves per
    // block (16 at 8 inputs, where 8 waves spill); 4 / 8 rows per wave or 4 / 16 waves were slower
    if (N >= 16384 && splits == 1 && K % 512 == 0) {
      const bool ok = M == 8 ? gemv_head_launch<2, 16>((const uint16_t*)W, N, K, ST, x, M, partial, s)
                             : gemv_head_launch<2, 8>((const uint16_t*)W, N, K, ST, x, M, partial, s);
      if (ok) {
        split_sum(partial, N, 1, M, y, s);
        return;
      }
    }
  }
  const int R = N < 16384 ? 1 : M <= 3 ? 4 : 2;
  const int nx = cdiv(N, 4 * R), b1 = gemv_split(nx, splits, M);
  for (int b0 = 0; b0 < nx; b0 = b0 ? nx : b1) {  // one launch, or two: [0, b1) and [b1, nx)
    const dim3 grid(b0 ? nx - b1 : b1, splits);
    switch (M * 8 + R) {
#define CASE(mm)                                                                                                        \
  case mm * 8 + 1: gemv_partial_m_kernel<T, VEC, mm, 1><<<grid, 256, 0, s>>>(W, N, K, ST, chunk, b0, x, partial); break; \
  case mm * 8 + 2: gemv_partial_m_kernel<T, VEC, mm, 2><<<grid, 256, 0, s>>>(W, N, K, ST, chunk, b0, x, partial); break; \
  case mm * 8 + 4: gemv_partial_m_kernel<T, VEC, mm, 4><<<grid, 256, 0, s>>>(W, N, K, ST, chunk, b0, x, partial); break;
      CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
#undef CASE
      default: throw std::runtime_error("gemv_m: M = " + std::to_string(M));
    }
  }
  split_sum(partial, N, splits, M, y, s);
}

// f32, a matrix of many rows or more than 8 inputs (a prompt's unit in one launch, step 404; a verify step's router and compressor, step 405).
// A wave does R rows for a tile of MT inputs in one K chunk, and the group's four waves share the inputs, read once a step into shared memory. Per row and input the steps, lanes, tree and chunks of
// gemv_partial_kernel, in its order: the same bits.
constexpr int GM_WAVES = 4, GM_STEP = 256;  // the shapes: results/prefill/1230-gemm-f32/gemm.txt, results/verify-gemm/verify.txt
template <int MT, int R>
__global__ void __launch_bounds__(64 * GM_WAVES) gemm_f32_partial_kernel(const float* __restrict__ W, int N, int K, int ST, int chunk, int splits, int M,
                                                                         const float* __restrict__ x, float* __restrict__ partial) {
  constexpr int EACH = (MT + GM_WAVES - 1) / GM_WAVES;  // a thread's reads of a step's inputs; the last ones may be past MT
  __shared__ float4 xt[MT][64];
  const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63, row0 = ((int)blockIdx.x * GM_WAVES + wave) * R;
  const int m0 = blockIdx.y * MT, split = blockIdx.z, k1 = min(K, (split + 1) * chunk);
  const float* wr[R];
  float acc[R][MT];
#pragma unroll
  for (int r = 0; r < R; r++) {
    wr[r] = W + (size_t)min(row0 + r, N - 1) * ST;  // rows past N redo the last one, unwritten; so do inputs past M
#pragma unroll
    for (int m = 0; m < MT; m++) acc[r][m] = 0.0f;
  }
  for (int k = split * chunk; k < k1; k += GM_STEP) {
    float4 in[EACH];
#pragma unroll
    for (int e = 0; e < EACH; e++)
      if (wave + e * GM_WAVES < MT) in[e] = load_x<float>(x + (size_t)min(m0 + wave + e * GM_WAVES, M - 1) * K, k + lane * 4).a;
    __syncthreads();
#pragma unroll
    for (int e = 0; e < EACH; e++)
      if (wave + e * GM_WAVES < MT) xt[wave + e * GM_WAVES][lane] = in[e];
    __syncthreads();
    float4 wv[R];
#pragma unroll
    for (int r = 0; r < R; r++) wv[r] = *(const float4*)(wr[r] + k + lane * 4);
#pragma unroll
    for (int m = 0; m < MT; m++) {
      const XV<float> xv = {xt[m][lane]};
#pragma unroll
      for (int r = 0; r < R; r++) acc[r][m] += dotw<float>((const float*)&wv[r], 0, xv);
    }
  }
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int m = 0; m < MT; m++) {
      const float v = warp_sum(acc[r][m]);
      if (lane == 0 && row0 + r < N && m0 + m < M) partial[((size_t)(m0 + m) * splits + split) * N + row0 + r] = v;
    }
}

void k_gemv_f32_m(const float* W, int N, int K, const float* x, int M, float* y, float* partial, hipStream_t s, int stride) {
  if ((M > 8 || (M > 1 && N >= 256)) && K % GM_STEP == 0) {  // few inputs and few rows (the stream mixing's 24): no faster
    const auto [splits, chunk] = k_chunks(N, K, GM_STEP);
    switch (std::min(M, 9)) {
#define CASE(mm) case mm: gemm_f32_partial_kernel<mm, 2><<<dim3(cdiv(N, GM_WAVES * 2), 1, splits), 64 * GM_WAVES, 0, s>>>(W, N, K, stride ? stride : K, chunk, splits, M, x, partial); break;
      CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
#undef CASE
      default: gemm_f32_partial_kernel<8, 4><<<dim3(cdiv(N, GM_WAVES * 4), cdiv(M, 8), splits), 64 * GM_WAVES, 0, s>>>(W, N, K, stride ? stride : K, chunk, splits, M, x, partial);
    }
    split_sum(partial, N, splits, M, y, s);
    return;
  }
  for (int m0 = 0; m0 < M; m0 += 8) gemv_m<float, 4>(W, N, K, stride, x + (size_t)m0 * K, std::min(8, M - m0), y + (size_t)m0 * N, partial, s);
}
// bf16: slices of 8 inputs (each row's result does not depend on M)
void k_gemv_bf16_m(const uint16_t* W, int N, int K, const float* x, int M, float* y, float* partial, hipStream_t s, int stride) {
  for (int m0 = 0; m0 < M; m0 += 8) gemv_m<uint16_t, 8>(W, N, K, stride, x + (size_t)m0 * K, std::min(8, M - m0), y + (size_t)m0 * N, partial, s);
}

void k_gemv_f32(const float* W, int N, int K, const float* x, float* y, float* partial, hipStream_t s, int stride) {
  gemv<float, 4>(W, N, K, stride, x, y, partial, s);
}
void k_gemv_bf16(const uint16_t* W, int N, int K, const float* x, float* y, float* partial, hipStream_t s, int stride) {
  gemv<uint16_t, 8>(W, N, K, stride, x, y, partial, s);
}

// ================================================================== rope

// token blockIdx.y of a chunk: x + y * x_stride at position pos + y (one token: y = 0)
__global__ void rope_kernel(float* x, int n_heads, int head_dim, int rope_dim, const float* freqs, int pos, bool inverse,
                            int x_stride, int pos_step) {
  x += (size_t)blockIdx.y * x_stride;
  pos += blockIdx.y * pos_step;
  const int half = rope_dim / 2;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n_heads * half) return;
  const int h = t / half, i = t % half;
  float* p = x + (size_t)h * head_dim + (head_dim - rope_dim) + 2 * i;
  const float ang = (float)pos * freqs[i];
  const float c = cosf(ang), sn = inverse ? -sinf(ang) : sinf(ang);
  const float a = p[0], b = p[1];
  p[0] = a * c - b * sn;
  p[1] = a * sn + b * c;
}

void k_rope(float* x, int n_heads, int head_dim, int rope_dim, const float* freqs, int pos, Rope dir, hipStream_t s) {
  const int n = n_heads * rope_dim / 2;
  rope_kernel<<<cdiv(n, 256), 256, 0, s>>>(x, n_heads, head_dim, rope_dim, freqs, pos, dir == Rope::Undo, 0, 1);
}
void k_rope_m(float* x, int M, int n_heads, int head_dim, int rope_dim, const float* freqs, int pos0, Rope dir,
              hipStream_t s) {
  const int n = n_heads * rope_dim / 2;
  rope_kernel<<<dim3(cdiv(n, 256), M), 256, 0, s>>>(x, n_heads, head_dim, rope_dim, freqs, pos0, dir == Rope::Undo, n_heads * head_dim, 1);
}
void k_rope_step(float* x, int M, int n_heads, int head_dim, int rope_dim, const float* freqs, int pos0, int pos_step, hipStream_t s) {
  const int n = n_heads * rope_dim / 2;
  rope_kernel<<<dim3(cdiv(n, 256), M), 256, 0, s>>>(x, n_heads, head_dim, rope_dim, freqs, pos0, /*inverse=*/false, n_heads * head_dim, pos_step);
}

// ================================================================== hyper-connections

// What a sublayer starts with: the raw mixes into its input, output and 4x4 mix (pre, post, comb), and its normalized input x, mixed from the stream's
// four copies with the input mix of the sublayer before (pre0). One launch for both, because both need every value of the stream h: read once, all loads of
// a thread together (step 406). The sums are written as fmaf: left to the compiler, the first two terms can be fused either way round, with other bits.
// The Sinkhorn runs on 16 lanes of wave 0 (lane = j * 4 + k: row j = source copy, column k = destination copy); its exchanges between lanes are DPP moves

template <int PER>  // stream elements per thread and copy: n = PER * 1024
__global__ void hc_split_pre_kernel(const float* h, int n, const float* mixes, const float* scale, const float* base, const float* pre0, const float* w,
                                    float norm_eps, float hc_eps, int iters, float* pre, float* post, float* comb, float* x) {
  constexpr int HC = 4;
  const int t = threadIdx.x, e = t & 15, b = blockIdx.x;  // token b
  h += (size_t)b * HC * n;
  x += (size_t)b * n;
  mixes += b * (2 + HC) * HC;
  pre0 += b * HC;
  pre += b * HC;
  post += b * HC;
  comb += b * HC * HC;
  float a[HC][PER], g[PER], p[HC], v[PER];
#pragma unroll
  for (int j = 0; j < HC; j++)
#pragma unroll
    for (int i = 0; i < PER; i++) a[j][i] = h[(size_t)j * n + i * 1024 + t];
#pragma unroll
  for (int i = 0; i < PER; i++) g[i] = w[i * 1024 + t];
#pragma unroll
  for (int j = 0; j < HC; j++) p[j] = pre0[j];
  // the split's own inputs: lanes 0-3 pre, 4-7 post; 16 lanes per matrix entry, of which lanes 16-63 compute copies and do not store
  float mp = 0, bp = 0, sp = 0, mc = 0, bc = 0, sc = 0;
  if (t < 64) mp = mixes[t & 7], bp = base[t & 7], sp = scale[(t >> 2) & 1], mc = mixes[2 * HC + e], bc = base[2 * HC + e], sc = scale[2];
  float sh = 0, sx = 0;
#pragma unroll
  for (int j = 0; j < HC; j++)
#pragma unroll
    for (int i = 0; i < PER; i++) sh = fmaf(a[j][i], a[j][i], sh);
#pragma unroll
  for (int i = 0; i < PER; i++) {
    v[i] = 0;
#pragma unroll
    for (int j = 0; j < HC; j++) v[i] += p[j] * a[j][i];
    sx = fmaf(v[i], v[i], sx);
  }
  const float r = rsqrtf(block_sum(sh) / (HC * n) + norm_eps), rx = rsqrtf(block_sum(sx) / n + norm_eps);
#pragma unroll
  for (int i = 0; i < PER; i++) x[i * 1024 + t] = v[i] * rx * g[i];
  if (t >= 64) return;
  const float gate = sigmoidf(mp * r * sp + bp);
  if (t < HC) pre[t] = gate + hc_eps;
  else if (t < 2 * HC) post[t - HC] = 2.0f * gate;
  float c = mc * r * sc + bc;
  auto row_sum = [&](float u) { u += lane_move<DPP_XOR1>(u); u += lane_move<DPP_XOR2>(u); return u; };
  auto col_sum = [&](float u) {
    u += lane_xor4(u);
    u += lane_move<DPP_ROR8>(u);
    return u;
  };
  float mx = fmaxf(c, lane_move<DPP_XOR1>(c));
  mx = fmaxf(mx, lane_move<DPP_XOR2>(mx));
  c = expf(c - mx);
  c = c / row_sum(c) + hc_eps;     // softmax over the destination, + eps
  c = c / (col_sum(c) + hc_eps);   // then normalize over the source
#pragma clang loop unroll(disable)
  for (int it = 1; it < iters; it++) {
    c = c / (row_sum(c) + hc_eps);
    c = c / (col_sum(c) + hc_eps);
  }
  if (t < 16) comb[e] = c;
}

void k_hc_split_pre(const float* h, int n, const float* mixes, const float* scale, const float* base, const float* pre0, const float* w, float norm_eps,
                    float hc_eps, int iters, float* pre, float* post, float* comb, float* x, hipStream_t s, int M) {
  if (n != 5 * 1024) throw std::runtime_error("k_hc_split_pre: no instance for n = " + std::to_string(n));
  hc_split_pre_kernel<5><<<M, 1024, 0, s>>>(h, n, mixes, scale, base, pre0, w, norm_eps, hc_eps, iters, pre, post, comb, x);
}

__global__ void hc_pre_kernel(const float* h, const float* pre, int pre_stride, const float* w, int n, float eps, float* x,
                              bool norm) {
  __shared__ float buf[8192];
  h += (size_t)blockIdx.x * 4 * n;  // token blockIdx.x
  pre += blockIdx.x * pre_stride;
  x += (size_t)blockIdx.x * n;
  float ss = 0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    float v = 0;
    for (int j = 0; j < 4; j++) v += pre[j] * h[(size_t)j * n + i];
    buf[i] = v;
    ss += v * v;
  }
  const float r = norm ? rsqrtf(block_sum(ss) / n + eps) : 1.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) x[i] = buf[i] * r * (w ? w[i] : 1.0f);
}

void k_hc_pre_norm(const float* h, const float* pre, const float* w, int n, float eps, float* x, hipStream_t s, int M) {
  hc_pre_kernel<<<M, 1024, 0, s>>>(h, pre, 4, w, n, eps, x, true);
}
void k_hc_pre(const float* h, const float* pre, int n, float* x, hipStream_t s, int M, int pre_stride) {
  hc_pre_kernel<<<M, 1024, 0, s>>>(h, pre, pre_stride, nullptr, n, 0.0f, x, false);
}

__global__ void hc_post_kernel(const float* x, const float* h, const float* post, const float* comb, int n, float* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;  // element, token
  if (i >= n) return;
  x += (size_t)t * n;
  h += (size_t)t * 4 * n;
  post += t * 4;
  comb += t * 16;
  out += (size_t)t * 4 * n;
  for (int k = 0; k < 4; k++) {
    float v = x[i] * post[k];
    for (int j = 0; j < 4; j++) v += comb[j * 4 + k] * h[(size_t)j * n + i];
    out[(size_t)k * n + i] = v;
  }
}

void k_hc_post(const float* x, const float* h, const float* post, const float* comb, int n, float* h_out, hipStream_t s,
               int M) {
  hc_post_kernel<<<dim3(cdiv(n, 256), M), 256, 0, s>>>(x, h, post, comb, n, h_out);
}

// ================================================================== attention

// Split-K decode attention ("flash-decoding"). Block (g, c) takes HPB heads and key chunk c
// (CHUNK keys of: the window ring slots, then the compressed rows the indexer picked); it
// writes its unnormalized partial output with the chunk's max and sum. The combine kernel
// merges the chunks and adds the per-head sink to the denominator (sparse_attn).
constexpr int ATT_HPB = 8, ATT_CHUNK = 32;

struct AttnToks {  // per token of a launch (by value): its compressed keys and their top-k list
  int K[kAttnMaxTok];
  const int* topk[kAttnMaxTok];
};

// Window key j (0..window-1) is the position ps = pos - ((pos - j) mod window): the order of the
// keys is the order of j, whatever the ring's size. A ring of ring_n >= window slots keeps position
// p at slot p mod ring_n (README step 66: window + a chunk, so a chunk's writes overwrite no
// position its tokens still need); ring_n == window is the classic ring (slot j holds ps).
__device__ inline const float* att_key(int j, const float* ring, int window, int ring_n, int pos, const float* comp,
                                       const int* topk, int head_dim, bool& valid) {
  if (j < window) {
    const int ps = pos - (((pos - j) % window) + window) % window;  // the position key j stands for
    valid = ps >= 0;
    const int slot = ((ps % ring_n) + ring_n) % ring_n;
    return ring + (size_t)slot * head_dim;
  }
  valid = true;
  return comp + (size_t)topk[j - window] * head_dim;
}

// head_dim == 512. Thread t of 256 makes the score of head t / 32 against key t % 32 of the
// chunk: the keys pass through shared memory in 64-dim tiles (coalesced float4 loads, a padded
// row stride so the 32 keys of a head read different banks), q is in shared memory once. No
// cross-lane sums in the score pass; the softmax per head is one 32-lane group's shuffles.
// P @ V: each thread owns two dims (float2 per key), 8 keys in flight.
// Up to kAttnMaxTok tokens of a chunk in one launch (README steps 68, 227): token blockIdx.z at position pos0 + z,
// q + z * n_head * D, its own key count and top-k; its blocks are exactly a one-token launch's
// (the same chunks of 32 keys, the same order), past its last chunk they exit.
__global__ void __launch_bounds__(256) attn_partial_kernel(const float* q, const float* ring, int window,
                                                           int ring_n, int pos0, const float* comp, AttnToks tk,
                                                           float scale, float* part_o, float* part_ml, int max_chunks) {
  constexpr int D = 512, DC = 64, VB = 8;
  const int z = blockIdx.z, pos = pos0 + z, nk = window + tk.K[z];
  const int* topk = tk.topk[z];
  if ((int)blockIdx.y * ATT_CHUNK >= nk) return;  // the whole block, before any barrier
  q += (size_t)z * gridDim.x * ATT_HPB * D;
  part_o += (size_t)z * max_chunks * gridDim.x * ATT_HPB * D;
  part_ml += (size_t)z * max_chunks * gridDim.x * ATT_HPB * 2;
  __shared__ float qs[ATT_HPB][D];
  __shared__ float kt[ATT_CHUNK][DC + 1];
  __shared__ float sc[ATT_HPB][ATT_CHUNK];
  __shared__ const float* kp[ATT_CHUNK];
  __shared__ bool kvalid[ATT_CHUNK];
  const int h0 = blockIdx.x * ATT_HPB, c = blockIdx.y, j0 = c * ATT_CHUNK;
  const int n = min(ATT_CHUNK, nk - j0);
  for (int i = threadIdx.x; i < ATT_HPB * D / 4; i += blockDim.x)
    ((float4*)&qs[0][0])[i] = ((const float4*)(q + (size_t)h0 * D))[i];
  if (threadIdx.x < ATT_CHUNK) {
    bool v = false;
    const float* p = ring;
    if ((int)threadIdx.x < n) p = att_key(j0 + threadIdx.x, ring, window, ring_n, pos, comp, topk, D, v);
    kp[threadIdx.x] = p;
    kvalid[threadIdx.x] = v;
  }
  __syncthreads();
  const int hh = threadIdx.x / ATT_CHUNK, jj = threadIdx.x % ATT_CHUNK;
  float dot = 0.0f;
  for (int d0 = 0; d0 < D; d0 += DC) {
    // the 32 x 64 key tile: 512 float4, two per thread
    for (int i = threadIdx.x; i < ATT_CHUNK * DC / 4; i += blockDim.x) {
      const int k = i / (DC / 4), d4 = i % (DC / 4);
      const float4 v = ((const float4*)(kp[k] + d0))[d4];
      kt[k][4 * d4 + 0] = v.x; kt[k][4 * d4 + 1] = v.y; kt[k][4 * d4 + 2] = v.z; kt[k][4 * d4 + 3] = v.w;
    }
    __syncthreads();
#pragma unroll 16
    for (int d = 0; d < DC; d++) dot += qs[hh][d0 + d] * kt[jj][d];
    __syncthreads();
  }
  // softmax pieces per head: the 32 threads of head hh are one aligned 32-lane group
  float v = jj < n && kvalid[jj] ? dot * scale : -INFINITY;
  float mx = v;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
  mx = fmaxf(mx, -1e30f);  // the reference kernel's finite floor
  const float e = expf(v - mx);
  float sum = e;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
  sc[hh][jj] = e;
  if (jj == 0) {
    part_ml[((size_t)c * gridDim.x * ATT_HPB + h0 + hh) * 2 + 0] = mx;
    part_ml[((size_t)c * gridDim.x * ATT_HPB + h0 + hh) * 2 + 1] = sum;
  }
  __syncthreads();
  const int d2 = threadIdx.x;  // dims 2 d2, 2 d2 + 1 (256 threads x 2 = 512)
  float2 acc[ATT_HPB];
#pragma unroll
  for (int h = 0; h < ATT_HPB; h++) acc[h] = make_float2(0.0f, 0.0f);
  for (int jb = 0; jb < n; jb += VB) {
    float2 kv[VB];
#pragma unroll
    for (int u = 0; u < VB; u++) kv[u] = ((const float2*)kp[min(jb + u, n - 1)])[d2];
#pragma unroll
    for (int u = 0; u < VB; u++) {
      if (jb + u >= n) break;
#pragma unroll
      for (int h = 0; h < ATT_HPB; h++) {
        const float p = sc[h][jb + u];
        acc[h].x += p * kv[u].x;
        acc[h].y += p * kv[u].y;
      }
    }
  }
#pragma unroll
  for (int h = 0; h < ATT_HPB; h++)
    ((float2*)(part_o + ((size_t)c * gridDim.x * ATT_HPB + h0 + h) * D))[d2] = acc[h];
}

// README step 227. The same partials, every bit, from another split of the work: a block takes all
// 64 heads against key chunk c. Thread t keeps key t % 32 against the 8 heads of group t / 32: it
// reads its key from memory four dims at a time and the 8 heads' q from shared memory as float4,
// so a multiply-add costs 0.28 loads where attn_partial_kernel's cost 2 (both operands from
// shared memory, the keys copied there first). Per (head, key) the same chain over the dims in
// order; the 32 keys of a head group are an aligned 32-lane group, so the softmax's shuffles are
// the same trees; P @ V in the same order per (head, dim), see below.
__global__ void __launch_bounds__(256) attn_partial64_kernel(const float* q, const float* ring, int window, int ring_n, int pos0,
                                                             const float* comp, AttnToks tk, float scale, float* part_o,
                                                             float* part_ml, int max_chunks) {
  constexpr int D = 512, DC = 64, VB = 8, NH = 64, HG = 8;
  const int z = blockIdx.y, pos = pos0 + z, nk = window + tk.K[z];
  const int* topk = tk.topk[z];
  if ((int)blockIdx.x * ATT_CHUNK >= nk) return;  // the whole block, before any barrier
  q += (size_t)z * NH * D;
  part_o += (size_t)z * max_chunks * NH * D;
  part_ml += (size_t)z * max_chunks * NH * 2;
  __shared__ float4 qs[NH][DC / 4];
  __shared__ float sc[NH][ATT_CHUNK];
  __shared__ const float* kp[ATT_CHUNK];
  __shared__ bool kvalid[ATT_CHUNK];
  const int c = blockIdx.x, j0 = c * ATT_CHUNK;
  const int n = min(ATT_CHUNK, nk - j0);
  if (threadIdx.x < ATT_CHUNK) {
    bool v = false;
    const float* p = ring;
    if ((int)threadIdx.x < n) p = att_key(j0 + threadIdx.x, ring, window, ring_n, pos, comp, topk, D, v);
    kp[threadIdx.x] = p;
    kvalid[threadIdx.x] = v;
  }
  const int hg = threadIdx.x / ATT_CHUNK, jj = threadIdx.x % ATT_CHUNK;
  float dot[HG];
#pragma unroll
  for (int i = 0; i < HG; i++) dot[i] = 0.0f;
  for (int d0 = 0; d0 < D; d0 += DC) {
    __syncthreads();  // (the first: kp is written; later: every thread is done with the last q tile)
    for (int i = threadIdx.x; i < NH * DC / 4; i += blockDim.x)
      qs[i / (DC / 4)][i % (DC / 4)] = ((const float4*)(q + (size_t)(i / (DC / 4)) * D + d0))[i % (DC / 4)];
    __syncthreads();
    const float4* key = (const float4*)(kp[jj] + d0);
    // multiply, then add: attn_partial_kernel's loop is not contracted to fma by this compiler, and the bits follow it
#pragma unroll 4
    for (int d4 = 0; d4 < DC / 4; d4++) {
#pragma clang fp contract(off)
      const float4 kv = key[d4];
#pragma unroll
      for (int i = 0; i < HG; i++) {
        const float4 qv = qs[hg * HG + i][d4];
dot[i] = dot[i] + qv.x * kv.x;
        dot[i] = dot[i] + qv.y * kv.y;
        dot[i] = dot[i] + qv.z * kv.z;
        dot[i] = dot[i] + qv.w * kv.w;
      }
    }
  }
  // softmax pieces per head: the 32 threads of a head group are one aligned 32-lane group
#pragma unroll
  for (int i = 0; i < HG; i++) {
    const float v = jj < n && kvalid[jj] ? dot[i] * scale : -INFINITY;
    float mx = v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
    mx = fmaxf(mx, -1e30f);  // the reference kernel's finite floor
    const float e = expf(v - mx);
    float sum = e;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    sc[hg * HG + i][jj] = e;
    if (jj == 0) {
      part_ml[((size_t)c * NH + hg * HG + i) * 2 + 0] = mx;
      part_ml[((size_t)c * NH + hg * HG + i) * 2 + 1] = sum;
    }
  }
  __syncthreads();
  // P @ V (README step 228): a thread owns PD = 4 dims (one float4 load per key) and takes PH = 16 heads per pass
  // over the chunk's keys; the two halves of the block take the passes in turn. Per (head, dim) the keys in
  // order, each step one fused multiply-add: what the compiler makes of attn_partial_kernel's loop, written
  // out here so that the bits do not hang on its choice.
  constexpr int PD = 4, PH = 16, NTD = D / PD, REP = 256 / NTD;
  const int dd = threadIdx.x % NTD;
  for (int g = threadIdx.x / NTD; g < NH / PH; g += REP) {
    float acc[PH][PD];
#pragma unroll
    for (int h = 0; h < PH; h++)
#pragma unroll
      for (int e = 0; e < PD; e++) acc[h][e] = 0.0f;
    for (int jb = 0; jb < n; jb += VB) {
      float4 kv[VB];
#pragma unroll
      for (int u = 0; u < VB; u++) kv[u] = ((const float4*)kp[min(jb + u, n - 1)])[dd];
#pragma unroll
      for (int u = 0; u < VB; u++) {
        if (jb + u >= n) break;
#pragma unroll
        for (int h = 0; h < PH; h++) {
          const float p = sc[g * PH + h][jb + u];
          acc[h][0] = fmaf(p, kv[u].x, acc[h][0]);
          acc[h][1] = fmaf(p, kv[u].y, acc[h][1]);
          acc[h][2] = fmaf(p, kv[u].z, acc[h][2]);
          acc[h][3] = fmaf(p, kv[u].w, acc[h][3]);
        }
      }
    }
#pragma unroll
    for (int h = 0; h < PH; h++)
      ((float4*)(part_o + ((size_t)c * NH + g * PH + h) * D))[dd] = make_float4(acc[h][0], acc[h][1], acc[h][2], acc[h][3]);
  }
}

// Step 360, a prompt's launches (16 tokens and more): the same outputs, every bit, without the
// partial outputs. The scores of every chunk first (the exponentials and each chunk's max and sum
// to scratch memory: 164 KB a token where the partial outputs are 2.6 MB, written and read), then
// P @ V with the chunks merged in the block. For window + K <= ATT_MAXK keys.
constexpr int ATT_MAXK = 640, ATT_MAXC = ATT_MAXK / ATT_CHUNK;
//
// The scores: attn_partial64_kernel's first half. A block takes CB chunks of a token (CB * 256
// threads; thread t: key t % (32 CB) of the block against the 8 heads of group t / (32 CB)), so
// the token's q passes through shared memory n_chunks / CB times.
// scg [M][64][ATT_MAXK]: the exponentials; mlg [M][64][ATT_MAXC][2]: a chunk's max and sum (part_ml's)
template <int CB>
__global__ void __launch_bounds__(CB * 256) attn_scores_kernel(const float* q, const float* ring, int window, int ring_n, int pos0,
                                                               const float* comp, AttnToks tk, float scale, float* scg, float* mlg) {
  constexpr int D = 512, DC = 64, NH = 64, HG = 8, KB = CB * ATT_CHUNK;
  const int z = blockIdx.y, pos = pos0 + z, nk = window + tk.K[z];
  const int* topk = tk.topk[z];
  if ((int)blockIdx.x * KB >= nk) return;
  q += (size_t)z * NH * D;
  scg += (size_t)z * NH * ATT_MAXK;
  mlg += (size_t)z * NH * ATT_MAXC * 2;
  __shared__ float4 qs[NH][DC / 4];
  const int hg = threadIdx.x / KB, j = blockIdx.x * KB + threadIdx.x % KB, c = j / ATT_CHUNK;
  bool valid = false;
  const float* kp = ring;
  if (j < nk) kp = att_key(j, ring, window, ring_n, pos, comp, topk, D, valid);
  float dot[HG];
#pragma unroll
  for (int i = 0; i < HG; i++) dot[i] = 0.0f;
  for (int d0 = 0; d0 < D; d0 += DC) {
    __syncthreads();
    for (int i = threadIdx.x; i < NH * DC / 4; i += blockDim.x)
      qs[i / (DC / 4)][i % (DC / 4)] = ((const float4*)(q + (size_t)(i / (DC / 4)) * D + d0))[i % (DC / 4)];
    __syncthreads();
    const float4* key = (const float4*)(kp + d0);
#pragma unroll 4
    for (int d4 = 0; d4 < DC / 4; d4++) {
#pragma clang fp contract(off)
      const float4 kv = key[d4];
#pragma unroll
      for (int i = 0; i < HG; i++) {
        const float4 qv = qs[hg * HG + i][d4];
        dot[i] = dot[i] + qv.x * kv.x;
        dot[i] = dot[i] + qv.y * kv.y;
        dot[i] = dot[i] + qv.z * kv.z;
        dot[i] = dot[i] + qv.w * kv.w;
      }
    }
  }
  if (c * ATT_CHUNK >= nk) return;  // (a whole 32-lane group)
#pragma unroll
  for (int i = 0; i < HG; i++) {
    const float v = valid ? dot[i] * scale : -INFINITY;
    float mx = v;
#pragma unroll
    for (int of = 16; of > 0; of >>= 1) mx = fmaxf(mx, __shfl_xor(mx, of, 32));
    mx = fmaxf(mx, -1e30f);
    const float e = expf(v - mx);
    float sum = e;
#pragma unroll
    for (int of = 16; of > 0; of >>= 1) sum += __shfl_xor(sum, of, 32);
    scg[(size_t)(hg * HG + i) * ATT_MAXK + j] = e;
    if (j % ATT_CHUNK == 0) {
      mlg[((size_t)(hg * HG + i) * ATT_MAXC + c) * 2 + 0] = mx;
      mlg[((size_t)(hg * HG + i) * ATT_MAXC + c) * 2 + 1] = sum;
    }
  }
}

// P @ V (attn_partial64_kernel's steps) and the merge (attn_combine_kernel's lines). A block takes a token and 2 PH heads: a thread owns 4 dims (128 threads
// cover the 512) and PH heads, the block's two halves a group of PH heads each. Per chunk the keys
// in order, one fused multiply-add a step; the chunk's sum joins the total with its factor.
template <int PH>
__global__ void __launch_bounds__(256) attn_pv_kernel(const float* ring, int window, int ring_n, int pos0, const float* comp,
                                                      AttnToks tk, const float* sinks, const float* scg, const float* mlg, float* o) {
  constexpr int D = 512, NH = 64, PD = 4, NTD = D / PD, HB = 2 * PH, VB = 4;
  const int z = blockIdx.y, pos = pos0 + z, nk = window + tk.K[z], h0 = blockIdx.x * HB;
  const int n_chunks = (nk + ATT_CHUNK - 1) / ATT_CHUNK;
  const int* topk = tk.topk[z];
  scg += ((size_t)z * NH + h0) * ATT_MAXK;
  mlg += ((size_t)z * NH + h0) * ATT_MAXC * 2;
  o += ((size_t)z * NH + h0) * D;
  __shared__ const float* kp[ATT_MAXK];
  __shared__ float fac[HB][ATT_MAXC];
  __shared__ float den_s[HB];
  const int tid = threadIdx.x;
  for (int j = tid; j < nk; j += blockDim.x) {
    bool v;
    kp[j] = att_key(j, ring, window, ring_n, pos, comp, topk, D, v);
  }
  if (tid < HB) {
    const float* ml = mlg + (size_t)tid * ATT_MAXC * 2;
    float M = -1e30f;
    for (int c = 0; c < n_chunks; c++) M = fmaxf(M, ml[c * 2]);
    float den = expf(sinks[h0 + tid] - M);
    for (int c = 0; c < n_chunks; c++) den += ml[c * 2 + 1] * expf(ml[c * 2] - M);
    for (int c = 0; c < n_chunks; c++) fac[tid][c] = expf(ml[c * 2] - M);
    den_s[tid] = den;
  }
  __syncthreads();
  const int dd = tid % NTD, g = tid / NTD;
  const float* sc = scg + (size_t)g * PH * ATT_MAXK;
  float total[PH][PD];
#pragma unroll
  for (int h = 0; h < PH; h++)
#pragma unroll
    for (int e = 0; e < PD; e++) total[h][e] = 0.0f;
  for (int c = 0; c < n_chunks; c++) {
    const int j0 = c * ATT_CHUNK, n = min(ATT_CHUNK, nk - j0);
    float acc[PH][PD];
#pragma unroll
    for (int h = 0; h < PH; h++)
#pragma unroll
      for (int e = 0; e < PD; e++) acc[h][e] = 0.0f;
    for (int jb = 0; jb < n; jb += VB) {
      float4 kv[VB];
#pragma unroll
      for (int u = 0; u < VB; u++) kv[u] = ((const float4*)kp[j0 + min(jb + u, n - 1)])[dd];
      float4 ps[PH];  // VB scores a head, asked for with the keys: one wait for both (step 408)
#pragma unroll
      for (int h = 0; h < PH; h++) ps[h] = *(const float4*)(sc + (size_t)h * ATT_MAXK + j0 + jb);
#pragma unroll
      for (int u = 0; u < VB; u++) {
        if (jb + u < n) {
#pragma unroll
          for (int h = 0; h < PH; h++) {
            const float p = u == 0 ? ps[h].x : u == 1 ? ps[h].y : u == 2 ? ps[h].z : ps[h].w;
            acc[h][0] = fmaf(p, kv[u].x, acc[h][0]);
            acc[h][1] = fmaf(p, kv[u].y, acc[h][1]);
            acc[h][2] = fmaf(p, kv[u].z, acc[h][2]);
            acc[h][3] = fmaf(p, kv[u].w, acc[h][3]);
          }
        }
      }
    }
#pragma unroll
    for (int h = 0; h < PH; h++)
#pragma unroll
      for (int e = 0; e < PD; e++) total[h][e] += acc[h][e] * fac[g * PH + h][c];
  }
#pragma unroll
  for (int h = 0; h < PH; h++)
    ((float4*)(o + (size_t)(g * PH + h) * D))[dd] = make_float4(total[h][0] / den_s[g * PH + h], total[h][1] / den_s[g * PH + h],
                                                              total[h][2] / den_s[g * PH + h], total[h][3] / den_s[g * PH + h]);
}

// The chunks merged: a block takes a head of a token, a thread 2 of its 512 dims. A chunk's max and sum go through shared memory, and VB chunks'
// partial outputs are asked for together (step 408: one after another they were most of this kernel's time)
constexpr int ATT_SPLIT_MAXC = 32;  // chunks a token
__global__ void __launch_bounds__(256) attn_combine_kernel(const float* part_o, const float* part_ml, int window, AttnToks tk, int max_chunks,
                                                           int n_head, int head_dim, const float* sinks, float* o) {
  constexpr int VB = 4;
  const int h = blockIdx.x, z = blockIdx.y, tid = threadIdx.x;
  const int n_chunks = (window + tk.K[z] + ATT_CHUNK - 1) / ATT_CHUNK;  // this token's, as a one-token launch
  part_o += ((size_t)z * max_chunks * n_head + h) * head_dim;
  part_ml += ((size_t)z * max_chunks * n_head + h) * 2;
  o += ((size_t)z * n_head + h) * head_dim;
  __shared__ float2 ml[ATT_SPLIT_MAXC];
  __shared__ float fac[ATT_SPLIT_MAXC];
  __shared__ float den_s;
  if (tid < n_chunks) ml[tid] = *(const float2*)(part_ml + (size_t)tid * n_head * 2);
  __syncthreads();
  float M = -1e30f;  // the reference kernel's finite floor
  for (int c = 0; c < n_chunks; c++) M = fmaxf(M, ml[c].x);
  if (tid < n_chunks) fac[tid] = expf(ml[tid].x - M);
  __syncthreads();
  if (tid == 0) {
    float den = expf(sinks[h] - M);
    for (int c = 0; c < n_chunks; c++) den = fmaf(ml[c].y, fac[c], den);
    den_s = den;
  }
  float2 acc = make_float2(0.0f, 0.0f);
  for (int cb = 0; cb < n_chunks; cb += VB) {
    float2 v[VB];
#pragma unroll
    for (int u = 0; u < VB; u++) v[u] = ((const float2*)(part_o + (size_t)min(cb + u, n_chunks - 1) * n_head * head_dim))[tid];
#pragma unroll
    for (int u = 0; u < VB; u++)
      if (cb + u < n_chunks) {
        acc.x = fmaf(v[u].x, fac[cb + u], acc.x);
        acc.y = fmaf(v[u].y, fac[cb + u], acc.y);
      }
  }
  __syncthreads();
  ((float2*)o)[tid] = make_float2(acc.x / den_s, acc.y / den_s);
}

void k_attn_decode_m(const float* q, int M, int n_head, int head_dim, const float* ring, int window, int pos0,
                     const float* comp, const int* K, const int* const* topk, const float* sinks, float scale, float* o,
                     float* scratch, hipStream_t s, int ring_n) {
  if (M < 1 || M > kAttnMaxTok) abort();
  if (head_dim != 512) abort();  // the partial kernel is written for the model's head_dim
  if (ring_n == 0) ring_n = window;
  AttnToks tk;
  int max_k = 0;
  for (int z = 0; z < kAttnMaxTok; z++) {
    tk.K[z] = z < M ? K[z] : 0;
    tk.topk[z] = z < M ? topk[z] : nullptr;
    max_k = std::max(max_k, tk.K[z]);
  }
  const int max_chunks = cdiv(window + max_k, ATT_CHUNK);
  if (max_chunks > ATT_SPLIT_MAXC) abort();
  float* part_o = scratch;                                                // [M][max_chunks][n_head][head_dim]
  float* part_ml = scratch + (size_t)M * max_chunks * n_head * head_dim;  // [M][max_chunks][n_head][2]
  // From 16 tokens per launch, a prompt's (step 360): the scores of all chunks, then P @ V with the merge; no partial
  // outputs (bench-attn-core: 2 chunks a block, a thread 8 heads). The same bits as the kernels below
  if (n_head == 64 && M >= 16 && window + max_k <= ATT_MAXK) {
    float* scg = scratch;                                  // [M][64][ATT_MAXK]
    float* mlg = scratch + (size_t)M * 64 * ATT_MAXK;      // [M][64][ATT_MAXC][2]
    attn_scores_kernel<2><<<dim3(cdiv(window + max_k, 2 * ATT_CHUNK), M), 512, 0, s>>>(q, ring, window, ring_n, pos0, comp, tk, scale, scg, mlg);
    attn_pv_kernel<8><<<dim3(64 / 16, M), 256, 0, s>>>(ring, window, ring_n, pos0, comp, tk, sinks, scg, mlg, o);
    return;
  }
  // README steps 227-228: attn_partial64_kernel from 16 tokens per launch with more keys than ATT_MAXK (bench-slices:
  // the faster one from there; at 8 and below, generation, attn_partial_kernel is). The same bits from both
  // (DS_ATTN_CHECK compares a launch with one-token launches)
  if (n_head == 64 && M >= 16)
    attn_partial64_kernel<<<dim3(max_chunks, M), 256, 0, s>>>(q, ring, window, ring_n, pos0, comp, tk, scale, part_o, part_ml, max_chunks);
  else
    attn_partial_kernel<<<dim3(n_head / ATT_HPB, max_chunks, M), 256, 0, s>>>(q, ring, window, ring_n, pos0, comp,
                                                                             tk, scale, part_o, part_ml, max_chunks);
  attn_combine_kernel<<<dim3(n_head, M), 256, 0, s>>>(part_o, part_ml, window, tk, max_chunks, n_head, head_dim, sinks, o);
}

void k_attn_decode(const float* q, int n_head, int head_dim, const float* ring, int window, int pos, const float* comp,
                   const int* topk, int K, const float* sinks, float scale, float* o, float* scratch, hipStream_t s, int ring_n) {
  k_attn_decode_m(q, 1, n_head, head_dim, ring, window, pos, comp, &K, &topk, sinks, scale, o, scratch, s, ring_n);
}


// ---- the window KV of one token: rms * w, rope on the tail, fp8 fake-quant, into its ring slot
// token blockIdx.y: kv + y * dim at position pos + y; ring_n > 0: its slot is ring + ((pos + y)
// mod ring_n) * dim (README step 67), else `slot` (one token)
__global__ void kv_finish_kernel(const float* kv, const float* w, int dim, int rope_dim, const float* freqs, int pos,
                                 float eps, float* slot, int ring_n) {
  if (ring_n > 0) {
    kv += (size_t)blockIdx.y * dim;
    pos += blockIdx.y;
    slot += (size_t)(pos % ring_n) * dim;
  }
  __shared__ float v[1024];
  float ss = 0;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) ss += kv[i] * kv[i];
  const float r = rsqrtf(block_sum(ss) / dim + eps);
  for (int i = threadIdx.x; i < dim; i += blockDim.x) v[i] = kv[i] * r * w[i];
  __syncthreads();
  const int half = rope_dim / 2, base = dim - rope_dim;
  if (threadIdx.x < half) {
    const int i = threadIdx.x;
    const float ang = (float)pos * freqs[i], c = cosf(ang), sn = sinf(ang);
    const float a = v[base + 2 * i], b = v[base + 2 * i + 1];
    v[base + 2 * i] = a * c - b * sn;
    v[base + 2 * i + 1] = a * sn + b * c;
  }
  __syncthreads();
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {  // 32 consecutive threads = one fp8 block
    const float x = v[i];
    float amax = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float sc = pow2_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    slot[i] = e4m3_round(fminf(fmaxf(x / sc, -448.0f), 448.0f)) * sc;
  }
}

void k_kv_finish(const float* kv, const float* w, int dim, int rope_dim, const float* freqs, int pos, float eps,
                 float* slot, hipStream_t s) {
  kv_finish_kernel<<<1, 512, 0, s>>>(kv, w, dim, rope_dim, freqs, pos, eps, slot, 0);
}
void k_kv_finish_m(const float* kv, int M, const float* w, int dim, int rope_dim, const float* freqs, int pos0, float eps,
                   float* ring, int ring_n, hipStream_t s) {
  kv_finish_kernel<<<dim3(1, M), 512, 0, s>>>(kv, w, dim, rope_dim, freqs, pos0, eps, ring, ring_n);
}

// ================================================================== indexer

// A block scores 64 keys: the tile of keys goes to shared memory (coalesced), q is stored
// transposed (qT[dim][head]) so that 32 lanes = 32 heads read consecutive words; lane h of a
// 32-lane group makes head h's dot product for one key, then the group sums relu(.) * w.
__global__ void index_scores_kernel(const float* q, int n_head, const float* keys, int n, const float* w,
                                    float wscale, float* score) {
  constexpr int TILE = 64, DIM = 128, HEADS = 32;
  __shared__ float qT[DIM][HEADS + 1];
  __shared__ float kt[TILE][DIM + 1];
  const int c0 = blockIdx.x * TILE;
  for (int i = threadIdx.x; i < HEADS * DIM; i += blockDim.x) {
    const int hh = i / DIM, d = i % DIM;
    qT[d][hh] = hh < n_head ? q[hh * DIM + d] : 0.0f;
  }
  for (int i = threadIdx.x; i < TILE * DIM; i += blockDim.x) {
    const int k = i / DIM, d = i % DIM;
    kt[k][d] = c0 + k < n ? keys[(size_t)(c0 + k) * DIM + d] : 0.0f;
  }
  __syncthreads();
  const int h = threadIdx.x & 31, grp = threadIdx.x >> 5, n_grp = blockDim.x >> 5;
  const float wh = h < n_head ? w[h] * wscale : 0.0f;
  for (int k = grp; k < TILE; k += n_grp) {
    float d = 0;
#pragma unroll 16
    for (int i = 0; i < DIM; i++) d += qT[i][h] * kt[k][i];
    float v = fmaxf(d, 0.0f) * wh;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    if (h == 0 && c0 + k < n) score[c0 + k] = v;
  }
}

void k_index_scores(const float* q, int n_head, int dim, const float* keys, int n, const float* w, float wscale,
                    float* score, hipStream_t s) {
  if (dim != 128 || n_head > 32) abort();  // written for the model's indexer shape
  index_scores_kernel<<<cdiv(n, 64), 256, 0, s>>>(q, n_head, keys, n, w, wscale, score);
}

// One score of the indexer: a query's 32 heads (qs, four dims a load; ws, the heads' weights) with a key held in registers.
// The order of its additions is index_scores_kernel's (the comment at index_scores_m_kernel).
// Step 396: a compute unit's shared memory gives 128 bytes a clock, and a lane that reads every value of the query for itself
// needs 256 for a multiply-add a clock. So four neighbouring lanes share: of 16 dims lane l reads 4 l .. 4 l + 3, and
// v_fmac_f32_dpp's quad_perm hands each to the other three. EVERY LANE OF A QUAD MUST BE ACTIVE at the call (no
// `if (this thread has a key)` around it): a masked lane hands on nothing, and the scores are wrong without an error.
constexpr int kIdxHeads = 32, kIdxDim = 128;
// d += q . k over 16 dims in order; q: this lane's 4 of them, k: all 16 of its key
#define FMAC_QUAD(l, c, k) "v_fmac_f32_dpp %0, %" #c ", %" #k " quad_perm:[" #l "," #l "," #l "," #l "] row_mask:0xf bank_mask:0xf\n"
__device__ __forceinline__ void fmac16_quad(float& d, float4 q, const float4* k) {
  asm volatile(FMAC_QUAD(0, 1, 5) FMAC_QUAD(0, 2, 6) FMAC_QUAD(0, 3, 7) FMAC_QUAD(0, 4, 8)
               FMAC_QUAD(1, 1, 9) FMAC_QUAD(1, 2, 10) FMAC_QUAD(1, 3, 11) FMAC_QUAD(1, 4, 12)
               FMAC_QUAD(2, 1, 13) FMAC_QUAD(2, 2, 14) FMAC_QUAD(2, 3, 15) FMAC_QUAD(2, 4, 16)
               FMAC_QUAD(3, 1, 17) FMAC_QUAD(3, 2, 18) FMAC_QUAD(3, 3, 19) FMAC_QUAD(3, 4, 20)
               : "+v"(d)
               : "v"(q.x), "v"(q.y), "v"(q.z), "v"(q.w), "v"(k[0].x), "v"(k[0].y), "v"(k[0].z), "v"(k[0].w), "v"(k[1].x), "v"(k[1].y),
                 "v"(k[1].z), "v"(k[1].w), "v"(k[2].x), "v"(k[2].y), "v"(k[2].z), "v"(k[2].w), "v"(k[3].x), "v"(k[3].y), "v"(k[3].z), "v"(k[3].w));
}
#undef FMAC_QUAD

__device__ __forceinline__ float index_score(const float4 (&qs)[kIdxHeads][kIdxDim / 4], const float (&ws)[kIdxHeads],
                                             const float4 (&kv)[kIdxDim / 4]) {
#pragma clang fp contract(off)
  constexpr int D4 = kIdxDim / 4, QB = 8, NP = kIdxHeads / QB;
  const int l = threadIdx.x & 3;
  float part[NP];
#pragma unroll 1
  for (int p = 0; p < NP; p++) {  // heads p, p + NP, ...: v[j] is head p + NP * j. Not unrolled: 4,096 instructions of 8 bytes would fill the instruction cache
    float d[QB];
#pragma unroll
    for (int j = 0; j < QB; j++) d[j] = 0.0f;
#pragma unroll
    for (int i = 0; i < D4; i += 4) {
      float4 qv[QB];
#pragma unroll
      for (int j = 0; j < QB; j++) qv[j] = qs[p + NP * j][i + l];
#pragma unroll
      for (int j = 0; j < QB; j++) fmac16_quad(d[j], qv[j], kv + i);
    }
    float v[QB / 2];
#pragma unroll
    for (int j = 0; j < QB / 2; j++)
      v[j] = __builtin_fmaf(fmaxf(d[j], 0.0f), ws[p + NP * j], fmaxf(d[j + QB / 2], 0.0f) * ws[p + NP * (j + QB / 2)]);
#pragma unroll
    for (int o = QB / 4; o > 0; o >>= 1)
#pragma unroll
      for (int j = 0; j < o; j++) v[j] = v[j] + v[j + o];
#pragma unroll
    for (int i = 0; i < NP; i++) part[i] = i == p ? v[0] : part[i];  // (part[p] = v[0], with part in registers)
  }
#pragma unroll
  for (int o = NP / 2; o > 0; o >>= 1)
#pragma unroll
    for (int p = 0; p < o; p++) part[p] = part[p] + part[p + o];
  return part[0];
}

// M queries in one launch (README step 221): the query at position pos0 + y scores its own
// n = (pos0 + y + 1) / ratio keys into score + y * stride, each score index_scores_kernel's bit
// for bit. Step 355: a block takes a tile of 256 keys against qpb queries, one after another. A
// thread has one key, read once into registers, and makes its dot products with 8 heads at a
// time, the heads' q from shared memory four dims a load, shared by four lanes (step 396): a load
// for 16 multiply-adds where index_scores_kernel has 2 for one. Per (query, head, key) the same chain of fused multiply-adds over
// the dims in order; then the heads' sum as that kernel's shuffles make it: head h < 16 joins
// head h + 16 (the compiler fuses that addition with h's product: written out here), the
// results join those 8 on, ... and the last addition joins the even and the odd heads.
__global__ void __launch_bounds__(256) index_scores_m_kernel(const float* q, int n_head, const float* keys, int pos0, int ratio,
                                                             int M, const float* w, float wscale, float* score, int stride, int qpb) {
#pragma clang fp contract(off)
  constexpr int DIM = kIdxDim, HEADS = kIdxHeads, D4 = DIM / 4;
  __shared__ float4 qs[HEADS][D4];
  __shared__ float ws[HEADS];
  const int tile0 = blockIdx.x * blockDim.x, key = tile0 + threadIdx.x;
  const int y_end = min(M, ((int)blockIdx.y + 1) * qpb);
  if (tile0 >= (pos0 + y_end) / ratio) return;  // past the keys of the block's last query: the whole block
  const float4* kp = (const float4*)(keys + (size_t)min(key, (pos0 + M) / ratio - 1) * DIM);
  float4 kv[D4];
#pragma unroll
  for (int i = 0; i < D4; i++) kv[i] = kp[i];
  constexpr int QT = HEADS * D4 / 256;  // of a query's reads, a thread's (the launch has 256 threads a block)
  // from the first query that has a key of the tile
  for (int y = max((int)blockIdx.y * qpb, (tile0 + 1) * ratio - pos0 - 1); y < y_end; y++) {
    const int n = (pos0 + y + 1) / ratio;
    float4 qt[QT];
#pragma unroll
    for (int j = 0; j < QT; j++) {
      const int i = threadIdx.x + 256 * j;
      qt[j] = i / D4 < n_head ? ((const float4*)(q + (size_t)y * n_head * DIM))[i] : make_float4(0, 0, 0, 0);
    }
    __syncthreads();  // every thread is done with the last query
#pragma unroll
    for (int j = 0; j < QT; j++) qs[(threadIdx.x + 256 * j) / D4][threadIdx.x % D4] = qt[j];
    if (threadIdx.x < HEADS) ws[threadIdx.x] = (int)threadIdx.x < n_head ? w[y * n_head + threadIdx.x] * wscale : 0.0f;
    __syncthreads();
    const float v = index_score(qs, ws, kv);  // in every thread, also one past the keys: its quad needs it
    if (key < n) score[(size_t)y * stride + key] = v;
  }
}

void k_index_scores_m(const float* q, int n_head, int dim, const float* keys, int pos0, int ratio, int M, const float* w,
                      float wscale, float* score, int stride, hipStream_t s) {
  if (dim != 128 || n_head > 32) abort();  // written for the model's indexer shape
  const int n_max = (pos0 + M) / ratio;
  if (n_max > stride) abort();
  if (n_max < 1) return;
  // queries a block: as many as leave about 128 blocks for the die (bench-index-scores: a tile's keys are
  // read once per block, and fewer blocks than that leave the die idle)
  const int tiles = cdiv(n_max, 256), qpb = std::max(1, std::min(M, tiles / 4));
  index_scores_m_kernel<<<dim3(tiles, cdiv(M, qpb)), 256, 0, s>>>(q, n_head, keys, pos0, ratio, M, w, wscale, score, stride, qpb);
}

// order-preserving key of a float: larger float -> larger unsigned (-inf lowest, +inf highest)
__device__ inline uint32_t topk_key(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// exclusive prefix sum over the block's threads (blockDim.x <= 1024, a multiple of 32); tmp:
// blockDim.x / 32 ints of shared memory; returns the sum of all threads in *total
__device__ inline int block_exclusive_scan(int v, int* tmp, int* total) {
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
  int x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up(x, o, 32);
    if (lane >= o) x += y;
  }
  if (lane == 31) tmp[wid] = x;
  __syncthreads();
  if (wid == 0) {
    int w = lane < nw ? tmp[lane] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up(w, o, 32);
      if (lane >= o) w += y;
    }
    if (lane < nw) tmp[lane] = w;  // inclusive per warp
  }
  __syncthreads();
  const int before = (wid ? tmp[wid - 1] : 0) + x - v;
  *total = tmp[nw - 1];
  __syncthreads();
  return before;
}

// k of score[0 .. n) by one block of threads (n >= k, a multiple of 32 threads): emit(place, i) for each, the places 0 .. k - 1
// ascending in i, ties at the k-th value to the lower i. The selection is a function of the scores alone
template <class F>
__device__ inline void topk_select(const float* score, int n, int k, F emit) {
  __shared__ int hist[256];
  __shared__ int tmp[32];
  __shared__ uint32_t s_prefix;
  __shared__ int s_krem;
  // radix select, 8 bits at a time from the top: the k-th largest key and how many of its ties to take
  uint32_t prefix = 0;
  int krem = k;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
    __syncthreads();
    const uint32_t hi_mask = shift == 24 ? 0u : ~0u << (shift + 8);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {  // neighbouring threads, neighbouring scores: 1.2 to 1.6 times faster than a stretch a thread (step 390)
      const uint32_t key = topk_key(score[i]);
      if ((key & hi_mask) == prefix) atomicAdd(&hist[(key >> shift) & 255], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int d = 255, above = 0;
      while (d > 0 && above + hist[d] < krem) above += hist[d--];  // (d > 0: k beyond the count must not leave the histogram)
      s_prefix = prefix | ((uint32_t)d << shift);
      s_krem = krem - above;
    }
    __syncthreads();
    prefix = s_prefix;
    krem = s_krem;
    __syncthreads();
  }
  const uint32_t T = prefix;  // the k-th largest key; take every larger key and the first krem equal ones
  // thread i owns positions [i * per, (i + 1) * per): the order of the picks
  const int per = (n + blockDim.x - 1) / blockDim.x, i0 = min(n, (int)threadIdx.x * per), i1 = min(n, i0 + per);
  int gt = 0, eq = 0;
  for (int i = i0; i < i1; i++) {
    const uint32_t key = topk_key(score[i]);
    gt += key > T;
    eq += key == T;
  }
  int total;
  const int eq_before = block_exclusive_scan(eq, tmp, &total);
  const int take_eq = max(0, min(eq, krem - eq_before));
  int out = block_exclusive_scan(gt + take_eq, tmp, &total);
  int eq_seen = 0;
  for (int i = i0; i < i1; i++) {
    const uint32_t key = topk_key(score[i]);
    if (key > T || (key == T && eq_seen++ < take_eq)) emit(out++, i);
  }
}

// one block of 1024 threads per selection.
// pos0 < 0: one selection of k from score[0 .. n). Else (README step 221) block y is the query at
// position pos0 + y: its n = (pos0 + y + 1) / ratio scores at score + y * stride, k of them
// (k < n) into idx + y * k. block > 1 (step 348): the row is a score per block of `block` positions,
// so n is that count rounded up
__global__ void __launch_bounds__(1024) topk_kernel(const float* score, int n, int k, int* idx, int pos0, int ratio, int stride,
                                                    int block) {
  if (pos0 >= 0) {
    n = ((pos0 + (int)blockIdx.x + 1) / ratio + block - 1) / block;
    score += (size_t)blockIdx.x * stride;
    idx += (size_t)blockIdx.x * k;
  }
  topk_select(score, n, k, [=](int at, int i) { idx[at] = i; });
}

// A long row in chunks (step 390): a pick of the row is one of its chunk's k, so k of each chunk, then k of those. The chunks and
// their picks ascend, so the order and the rule for ties are the whole row's
__global__ void __launch_bounds__(1024) topk_chunk_kernel(const float* score, int k, int pos0, int ratio, int stride, int chunks, int* pos,
                                                          float* val) {
  const int c = blockIdx.x, y = blockIdx.y, n = (pos0 + y + 1) / ratio;
  const int lo = (int)((int64_t)n * c / chunks), hi = (int)((int64_t)n * (c + 1) / chunks);
  score += (size_t)y * stride + lo;
  pos += ((size_t)y * chunks + c) * k;
  val += ((size_t)y * chunks + c) * k;
  topk_select(score, hi - lo, k, [=](int at, int i) { pos[at] = lo + i; val[at] = score[i]; });
}

__global__ void __launch_bounds__(1024) topk_merge_kernel(const int* pos, const float* val, int chunks, int k, int* idx) {
  pos += (size_t)blockIdx.x * chunks * k;
  val += (size_t)blockIdx.x * chunks * k;
  idx += (size_t)blockIdx.x * k;
  topk_select(val, chunks * k, k, [=](int at, int i) { idx[at] = pos[i]; });
}

void k_topk(const float* score, int n, int k, int* idx, hipStream_t s) { topk_kernel<<<1, 1024, 0, s>>>(score, n, k, idx, -1, 1, 0, 1); }
void k_topk_m(const float* score, int stride, int pos0, int ratio, int k, int M, int* idx, int* pos, float* val, hipStream_t s) {
  const int n = (pos0 + 1) / ratio;
  if (n <= k) abort();  // every query selects (the caller's rule)
  constexpr int split_from = 40000;  // results/indexer/topk-forms.txt: below it one block is as fast
  if (!pos || n < split_from || n / kTopkChunks <= k) {
    topk_kernel<<<M, 1024, 0, s>>>(score, 0, k, idx, pos0, ratio, stride, 1);
    return;
  }
  topk_chunk_kernel<<<dim3(kTopkChunks, M), 1024, 0, s>>>(score, k, pos0, ratio, stride, kTopkChunks, pos, val);
  topk_merge_kernel<<<M, 1024, 0, s>>>(pos, val, kTopkChunks, k, idx);
}

__global__ void block_max_kernel(const float* score, int n, int block, float* bscore, int nb) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= nb) return;
  float m = -INFINITY;
  for (int i = b * block; i < min(n, (b + 1) * block); i++) m = fmaxf(m, score[i]);
  // the block holding the newest position (n - 1) is only partly filled: pinned in
  bscore[b] = b == (n - 1) / block ? INFINITY : m;
}

__global__ void keep_blocks_kernel(const float* bscore, const int* bidx, int kb, uint8_t* keep) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < kb && bscore[bidx[j]] > -INFINITY) keep[bidx[j]] = 1;
}

void k_candidate_blocks(const float* score, int n, int block, int topk_blocks, float* bscore, int* bidx, uint8_t* keep,
                        hipStream_t s) {
  const int nb = cdiv(n, block), kb = std::min(topk_blocks, nb);
  block_max_kernel<<<cdiv(nb, 256), 256, 0, s>>>(score, n, block, bscore, nb);
  k_topk(bscore, nb, kb, bidx, s);
  if (hipMemsetAsync(keep, 0, nb, s) != hipSuccess) throw std::runtime_error("k_candidate_blocks: memset");
  keep_blocks_kernel<<<cdiv(kb, 256), 256, 0, s>>>(bscore, bidx, kb, keep);
}

// Step 348: the same for M queries at positions pos0 .. (block y: the query at pos0 + y with its
// (pos0 + y + 1) / ratio scores at score + y * stride), every row as the kernels above, bit for bit
__global__ void block_max_m_kernel(const float* score, int stride, int pos0, int ratio, int block, float* bscore, int bstride) {
  const int n = (pos0 + (int)blockIdx.y + 1) / ratio, nb = (n + block - 1) / block;
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= nb) return;
  score += (size_t)blockIdx.y * stride;
  float m = -INFINITY;
  for (int i = b * block; i < min(n, (b + 1) * block); i++) m = fmaxf(m, score[i]);
  bscore[(size_t)blockIdx.y * bstride + b] = b == (n - 1) / block ? INFINITY : m;
}

__global__ void keep_blocks_m_kernel(const float* bscore, int bstride, const int* bidx, int kb, uint8_t* keep, size_t keep_stride) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= kb) return;
  const int b = bidx[(size_t)blockIdx.y * kb + j];
  if (bscore[(size_t)blockIdx.y * bstride + b] > -INFINITY) keep[blockIdx.y * keep_stride + b] = 1;
}

void k_candidate_blocks_m(const float* score, int stride, int pos0, int ratio, int M, int block, int topk_blocks, float* bscore,
                          int* bidx, uint8_t* keep, size_t keep_stride, hipStream_t s) {
  const int nb_max = cdiv((pos0 + M) / ratio, block);
  if (cdiv((pos0 + 1) / ratio, block) <= topk_blocks) abort();  // every query has more blocks than it keeps (the caller's rule)
  block_max_m_kernel<<<dim3(cdiv(nb_max, 256), M), 256, 0, s>>>(score, stride, pos0, ratio, block, bscore, nb_max);
  topk_kernel<<<M, 1024, 0, s>>>(bscore, 0, topk_blocks, bidx, pos0, ratio, nb_max, block);
  if (hipMemsetAsync(keep, 0, (size_t)M * keep_stride, s) != hipSuccess) throw std::runtime_error("k_candidate_blocks_m: memset");
  keep_blocks_m_kernel<<<dim3(cdiv(topk_blocks, 256), M), 256, 0, s>>>(bscore, nb_max, bidx, topk_blocks, keep, keep_stride);
}

// Step 389: a later indexer's selections inside the source's candidate blocks, for M queries: only the
// candidates' keys are scored, topk_blocks * block a query whatever the context's length.
// First a query's kept blocks as a list, ascending; past their count: a block after its last key
__global__ void keep_list_kernel(const uint8_t* keep, size_t keep_stride, int pos0, int ratio, int block, int topk_blocks, int* blocks) {
  const int y = blockIdx.x, nb = ((pos0 + y + 1) / ratio + block - 1) / block;
  keep += y * keep_stride;
  blocks += (size_t)y * topk_blocks;
  __shared__ int tmp[32];
  const int per = (nb + blockDim.x - 1) / blockDim.x, i0 = min(nb, (int)threadIdx.x * per), i1 = min(nb, i0 + per);
  int mine = 0, total;
  for (int i = i0; i < i1; i++) mine += keep[i] != 0;
  int out = block_exclusive_scan(mine, tmp, &total);
  for (int i = i0; i < i1; i++)
    if (keep[i] && out < topk_blocks) blocks[out++] = i;
  for (int i = total + threadIdx.x; i < topk_blocks; i += blockDim.x) blocks[i] = nb;
}

// query y's score of the key at place c % block of its block c / block, into score[y * n_cand + c]; -inf past its last key.
// A thread has one key of one query: two queries' candidates differ
__global__ void __launch_bounds__(256) cand_scores_m_kernel(const float* q, int n_head, const float* keys, int pos0, int ratio, const float* w,
                                                            float wscale, const int* blocks, int topk_blocks, int block, float* score) {
#pragma clang fp contract(off)
  constexpr int DIM = kIdxDim, HEADS = kIdxHeads, D4 = DIM / 4;
  __shared__ float4 qs[HEADS][D4];
  __shared__ float ws[HEADS];
  const int y = blockIdx.y, n = (pos0 + y + 1) / ratio, c = blockIdx.x * blockDim.x + threadIdx.x;
  if (blockIdx.x * blockDim.x >= topk_blocks * block) return;  // the whole block
  const int key = c < topk_blocks * block ? blocks[(size_t)y * topk_blocks + c / block] * block + c % block : n;
  for (int i = threadIdx.x; i < HEADS * D4; i += blockDim.x)
    qs[i / D4][i % D4] = i / D4 < n_head ? ((const float4*)(q + (size_t)y * n_head * DIM))[i] : make_float4(0, 0, 0, 0);
  if (threadIdx.x < HEADS) ws[threadIdx.x] = (int)threadIdx.x < n_head ? w[y * n_head + threadIdx.x] * wscale : 0.0f;
  const float4* kp = (const float4*)(keys + (size_t)min(key, n - 1) * DIM);
  float4 kv[D4];
#pragma unroll
  for (int i = 0; i < D4; i++) kv[i] = kp[i];
  __syncthreads();
  const float v = index_score(qs, ws, kv);
  if (c < topk_blocks * block) score[(size_t)y * topk_blocks * block + c] = key < n ? v : -INFINITY;
}

// the selections' places among the candidates to positions, in place (the order stays: the blocks ascend)
__global__ void cand_place_m_kernel(const int* blocks, int topk_blocks, int block, int k, int* idx) {
  const int y = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= k) return;
  const int c = idx[(size_t)y * k + i];
  idx[(size_t)y * k + i] = blocks[(size_t)y * topk_blocks + c / block] * block + c % block;
}

void k_index_topk_in_candidates_m(const float* q, int n_head, int dim, const float* keys, int pos0, int ratio, int M, const float* w, float wscale,
                                  int block, int topk_blocks, const uint8_t* keep, size_t keep_stride, int k, int* idx, int* blocks,
                                  float* score, hipStream_t s) {
  if (dim != kIdxDim || n_head > kIdxHeads) abort();  // written for the model's indexer shape
  const int n_cand = topk_blocks * block;
  if (cdiv((pos0 + 1) / ratio, block) <= topk_blocks || k >= n_cand - block) abort();  // every query has more blocks than candidates (the caller's rule)
  keep_list_kernel<<<M, 1024, 0, s>>>(keep, keep_stride, pos0, ratio, block, topk_blocks, blocks);
  cand_scores_m_kernel<<<dim3(cdiv(n_cand, 128), M), 128, 0, s>>>(q, n_head, keys, pos0, ratio, w, wscale, blocks, topk_blocks, block, score);
  topk_kernel<<<M, 1024, 0, s>>>(score, 0, k, idx, n_cand * M - 1, M, n_cand, 1);  // (its rule for a row's count, (pos0 + y + 1) / ratio, gives n_cand in all M)
  cand_place_m_kernel<<<dim3(cdiv(k, 256), M), 256, 0, s>>>(blocks, topk_blocks, block, k, idx);
}

__global__ void mask_candidates_kernel(float* score, int n, int block, const uint8_t* keep) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && !keep[i / block]) score[i] = -INFINITY;
}

void k_mask_candidates(float* score, int n, int block, const uint8_t* keep, hipStream_t s) {
  mask_candidates_kernel<<<cdiv(n, 256), 256, 0, s>>>(score, n, block, keep);
}

// ================================================================== compressor

// group blockIdx.y: its ratio rows of kv and sc follow the group before (one group: y = 0)
__global__ void compress_pool_kernel(const float* kv, const float* sc, int ratio, int dim, float* out) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= dim) return;
  kv += (size_t)blockIdx.y * ratio * dim;
  sc += (size_t)blockIdx.y * ratio * dim;
  out += (size_t)blockIdx.y * dim;
  float mx = -INFINITY;
  for (int i = 0; i < ratio; i++) mx = fmaxf(mx, sc[(size_t)i * dim + d]);
  float num = 0, den = 0;
  for (int i = 0; i < ratio; i++) {
    const float p = expf(sc[(size_t)i * dim + d] - mx);
    num += kv[(size_t)i * dim + d] * p;
    den += p;
  }
  out[d] = num / den;
}

void k_compress_pool(const float* kv_state, const float* score_state, int ratio, int dim, float* pooled, hipStream_t s) {
  compress_pool_kernel<<<cdiv(dim, 256), 256, 0, s>>>(kv_state, score_state, ratio, dim, pooled);
}
void k_compress_pool_m(const float* kv, const float* score, int ratio, int dim, int G, float* pooled, hipStream_t s) {
  compress_pool_kernel<<<dim3(cdiv(dim, 256), G), 256, 0, s>>>(kv, score, ratio, dim, pooled);
}

// ================================================================== MoE

// one wave: every lane holds n/64 experts; K rounds of wave argmax (ties to the lower index).
// K and the per-lane count are compile-time so every array stays in registers. PER: candidates
// per lane, >= n / 64 (a larger PER only adds -inf candidates: the same picks, the same bits).
// One wave per token (blockIdx.x), all tokens in one launch.
// Its two outer loops stay loops: a wave runs this code once, and a launch mostly finds it out of the instruction
// cache (step 402), so unrolled (11 KB against 2.6 for K = 6, PER = 6) it took twice as long (step 403).
template <int K, int PER>
__global__ void router_kernel(const float* logits, const float* bias, int n, bool norm, float route_scale, int* ids,
                              float* w, int id_stride) {
  logits += (size_t)blockIdx.x * n;
  ids += (size_t)blockIdx.x * id_stride;
  w += (size_t)blockIdx.x * id_stride;
  const int lane = threadIdx.x;
  float sc[PER], sel[PER];
#pragma unroll
  for (int i = 0; i < PER; i++) {  // the logits and biases, loaded together
    const int e = lane + 64 * i;
    sc[i] = e < n ? logits[e] : 0.0f;
    sel[i] = e < n ? bias[e] : -INFINITY;
  }
  // the scores, one a round: the first comes out, the others move up, its result goes in at the end. So every index is a
  // constant, as registers need, and after PER rounds each is back in its place
#pragma clang loop unroll(disable)
  for (int i = 0; i < PER; i++) {
    const float x = sc[0], v = sqrtf(x > 20.0f ? x : log1pf(expf(x)));  // torch softplus (threshold 20)
    const float b = v + sel[0];
#pragma unroll
    for (int j = 0; j + 1 < PER; j++) sc[j] = sc[j + 1], sel[j] = sel[j + 1];
    sc[PER - 1] = v, sel[PER - 1] = b;
  }
  float total = 0.0f, my_w = 0.0f;
  int my_id = 0;
#pragma clang loop unroll(disable)
  for (int r = 0; r < K; r++) {
    float best = -INFINITY, bsc = 0.0f;
    int bi = n;
#pragma unroll
    for (int i = 0; i < PER; i++)
      if (sel[i] > best) { best = sel[i]; bi = lane + 64 * i; bsc = sc[i]; }
    // only the best travels between the lanes; its expert and score are read from the lane that has it (step 409)
    uint64_t own = __builtin_amdgcn_fcmpf(best, wave_max(best), 1);  // the lanes whose best equals the wave's: almost always one
    int l = __builtin_ctzll(own);
    for (own &= own - 1; own; own &= own - 1) {  // of equals the lower index
      const int o = __builtin_ctzll(own);
      if (lane_read(bi, o) < lane_read(bi, l)) l = o;
    }
    bi = lane_read(bi, l);
    bsc = lane_read(bsc, l);
#pragma unroll
    for (int i = 0; i < PER; i++)
      if (lane + 64 * i == bi) sel[i] = -INFINITY;  // the owner retires it
    if (lane == r) { my_id = bi; my_w = bsc; }       // lane r keeps pick r
    total += bsc;
  }
  if (lane < K) {
    float v = my_w;
    if (norm && K > 1) v /= total + 1e-20f;
    ids[lane] = my_id;
    w[lane] = v * route_scale;
  }
}

void k_router(const float* logits, const float* bias, int n_expert, int k, bool norm, float route_scale, int* ids,
              float* w, hipStream_t s, int M, int id_stride) {
  if (M < 1) return;
  if (n_expert > 1024) throw std::runtime_error("k_router: n_expert > 1024");
  const int need = (n_expert + 63) / 64;
  const int per = need <= 2 ? 2 : need <= 4 ? 4 : need <= 6 ? 6 : need <= 8 ? 8 : 16;
#define ROUTER(KK, PP) router_kernel<KK, PP><<<M, 64, 0, s>>>(logits, bias, n_expert, norm, route_scale, ids, w, id_stride)
#define ROUTER_K(KK)                \
  switch (per) {                    \
    case 2: ROUTER(KK, 2); break;   \
    case 4: ROUTER(KK, 4); break;   \
    case 6: ROUTER(KK, 6); break;   \
    case 8: ROUTER(KK, 8); break;   \
    default: ROUTER(KK, 16); break; \
  }
  switch (k) {
    case 3: ROUTER_K(3); break;  // DSpark draft
    case 6: ROUTER_K(6); break;
    case 8: ROUTER_K(8); break;
    default: throw std::runtime_error("k_router: no instance for k = " + std::to_string(k));
  }
#undef ROUTER_K
#undef ROUTER
}

__global__ void swiglu_kernel(const float* gate, const float* up, float lim, int n, float* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float g = fminf(gate[i], lim), u = fminf(fmaxf(up[i], -lim), lim);
  out[i] = g / (1.0f + expf(-g)) * u;
}

void k_swiglu(const float* gate, const float* up, float lim, int n, float* out, hipStream_t s) {
  swiglu_kernel<<<cdiv(n, 256), 256, 0, s>>>(gate, up, lim, n, out);
}

// ================================================================== engram

// one block per hc copy j: gate_j = sigmoid(signed sqrt(<h_j, w_j * key_j> / (rms h_j rms key_j sqrt n)))
// (block row y: token y of a chunk, its stream at h + y * hc * n and its keys and value at kv + y * (hc + 1) * n)
__global__ void engram_kernel(float* h, const float* kv, const float* gate_w, int hc, int n, float eps) {
  const int j = blockIdx.x;
  h += (size_t)blockIdx.y * hc * n;
  kv += (size_t)blockIdx.y * (hc + 1) * n;
  float* hj = h + (size_t)j * n;
  const float* key = kv + (size_t)j * n;
  const float* val = kv + (size_t)hc * n;
  const float* gw = gate_w + (size_t)j * n;
  float sh = 0, sk = 0, dot = 0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    sh += hj[i] * hj[i];
    sk += key[i] * key[i];
    dot += hj[i] * gw[i] * key[i];
  }
  sh = block_sum(sh);
  sk = block_sum(sk);
  dot = block_sum(dot);
  const float rstd = rsqrtf(sh / n + eps) * rsqrtf(sk / n + eps);
  const float d = dot * rstd * rsqrtf((float)n);
  const float g = sigmoidf(copysignf(sqrtf(fmaxf(fabsf(d), 1e-6f)), d));
  for (int i = threadIdx.x; i < n; i += blockDim.x) hj[i] += g * val[i];
}

void k_engram(float* h, const float* kv, const float* gate_w, int hc, int n, float eps, hipStream_t s, int M) {
  engram_kernel<<<dim3(hc, M), 1024, 0, s>>>(h, kv, gate_w, hc, n, eps);
}

// ================================================================== misc


// one thread per token. Its loads go out together (the ids and weights, then the table's entries) and the lists' counts
// are kept in a register, 8 bits a place: counted in the lists themselves, each pick waited for memory (step 403)
template <int K>
__global__ void moe_dispatch_kernel(const int* ids, const float* w, const int* table, int n_dies, MoeList* lists, int* where) {
  const int t = threadIdx.x;
  ids += t * kMoeIdStride;
  w += t * kMoeIdStride;
  lists += t * kMoeListStride;
  int id[K], code[K];
  float wt[K];
#pragma unroll
  for (int j = 0; j < K; j++) id[j] = ids[j], wt[j] = w[j];
#pragma unroll
  for (int j = 0; j < K; j++) code[j] = table ? table[id[j]] : kOnCpu;
  uint64_t counts = 0;
#pragma unroll
  for (int j = 0; j < K; j++) {
    const int p = on_die(code[j]) ? entry_die(code[j]) : n_dies, c = (int)(counts >> (8 * p)) & 255;
    lists[p].ids[c] = on_die(code[j]) ? entry_slot(code[j]) : id[j];
    lists[p].w[c] = wt[j];
    if (where) where[t * kMoeIdStride + j] = p << 8 | c;
    counts += (uint64_t)1 << (8 * p);
  }
  for (int d = 0; d <= n_dies; d++) lists[d].count = (int)(counts >> (8 * d)) & 255;
}

void k_moe_dispatch(const int* ids, const float* w, int k, const int* table, int n_dies, MoeList* lists, int M, hipStream_t s,
                    int* where) {
  if (k != kMoeMaxK) throw std::runtime_error("k_moe_dispatch: no instance for k = " + std::to_string(k));
  moe_dispatch_kernel<kMoeMaxK><<<1, M, 0, s>>>(ids, w, table, n_dies, lists, where);
}

// grid: (elements / 256, tokens); every block finds its token's k rows
__global__ void moe_combine_kernel(const float* shared, const float* rows, int cap, const MoeList* lists, const int* where,
                                   int k, float* out, int len) {
  const int t = blockIdx.y;
  __shared__ const float* src[kMoeMaxK];
  if (threadIdx.x < k) {
    const int j = threadIdx.x, code = where[t * kMoeIdStride + j], p = code >> 8;
    int base = 0;  // place p's rows of the tokens before t
    for (int u = 0; u < t; u++) base += lists[u * kMoeListStride + p].count;
    src[j] = rows + ((size_t)p * cap + base + (code & 0xFF)) * len;
  }
  __syncthreads();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < len) {
    float v = shared[(size_t)t * len + i];
    for (int j = 0; j < k; j++) v = __fadd_rn(v, src[j][i]);
    out[(size_t)t * len + i] = v;
  }
}

void k_moe_combine(const float* shared, const float* rows, int cap, const MoeList* lists, const int* where, int k,
                   int M, float* out, int len, hipStream_t s) {
  moe_combine_kernel<<<dim3((len + 255) / 256, M), 256, 0, s>>>(shared, rows, cap, lists, where, k, out, len);
}

struct Parts { const float* p[kMoeMaxDies + 1]; };

__global__ void add_parts_kernel(const float* a, Parts parts, int n, float* y, int len) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= len) return;
  float v = a[i];
  for (int j = 0; j < n; j++) if (parts.p[j]) v += parts.p[j][i];
  y[i] = v;
}

void k_add_parts(const float* a, const float* const* parts, int n, float* y, int len, hipStream_t s) {
  Parts p = {};
  for (int j = 0; j < n; j++) p.p[j] = parts[j];
  add_parts_kernel<<<cdiv(len, 256), 256, 0, s>>>(a, p, n, y, len);
}

__global__ void repeat_kernel(const float* x, int n, int copies, float* y) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  for (int j = 0; j < copies; j++) y[(size_t)j * n + i] = x[i];
}
void k_repeat(const float* x, int n, int copies, float* y, hipStream_t s) {
  repeat_kernel<<<cdiv(n, 256), 256, 0, s>>>(x, n, copies, y);
}

// ---- argmax (one block): lowest index among the maxima
__global__ void argmax_kernel(const float* x, int n, int* out) {
  x += (size_t)blockIdx.x * n;  // one row per workgroup (k_argmax_rows)
  out += blockIdx.x;
  __shared__ float bv[1024];
  __shared__ int bi[1024];
  float v = -INFINITY;
  int idx = n;
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    if (x[i] > v) { v = x[i]; idx = i; }  // strided scan: the first max of this thread's elements
  bv[threadIdx.x] = v;
  bi[threadIdx.x] = idx;
  __syncthreads();
  for (int o = blockDim.x / 2; o > 0; o >>= 1) {
    if (threadIdx.x < o) {
      const float ov = bv[threadIdx.x + o];
      const int oi = bi[threadIdx.x + o];
      if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) { bv[threadIdx.x] = ov; bi[threadIdx.x] = oi; }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) *out = bi[0];
}

void k_argmax(const float* x, int n, int* out, hipStream_t s) { argmax_kernel<<<1, 1024, 0, s>>>(x, n, out); }

void k_argmax_rows(const float* x, int n, int rows, int* out, hipStream_t s) {
  if (rows > 0) argmax_kernel<<<rows, 1024, 0, s>>>(x, n, out);
}

__global__ void pick_rows_kernel(const float* x, int n, int c0, RowPick* out) {
  x += (size_t)blockIdx.x * n;
  __shared__ RowPick b[1024];
  RowPick v{n, -INFINITY, n, -INFINITY, 0};
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float f = x[i];
    if (f > v.v) v.id2 = v.id, v.v2 = v.v, v.id = i, v.v = f;
    else if (f > v.v2) v.id2 = i, v.v2 = f;
    v.hash += row_hash_term(__float_as_uint(f), (uint32_t)(c0 + i));
  }
  b[threadIdx.x] = v;
  __syncthreads();
  const auto before = [](float va, int ia, float vb, int ib) { return va > vb || (va == vb && ia < ib); };
  for (int o = blockDim.x / 2; o > 0; o >>= 1) {  // as argmax_kernel
    if (threadIdx.x < o) {
      const RowPick w = b[threadIdx.x + o], u = b[threadIdx.x];
      const bool wf = before(w.v, w.id, u.v, u.id);
      const RowPick &first = wf ? w : u, &other = wf ? u : w;
      const bool second = before(first.v2, first.id2, other.v, other.id);  // the winner's own second one
      b[threadIdx.x] = {first.id, first.v, second ? first.id2 : other.id, second ? first.v2 : other.v, u.hash + w.hash};
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) out[blockIdx.x] = b[0];
}

void k_pick_rows(const float* x, int n, int rows, int c0, RowPick* out, hipStream_t s) {
  if (rows > 0) pick_rows_kernel<<<rows, 1024, 0, s>>>(x, n, c0, out);
}

__global__ void place_cols_kernel(const float* part, int n, float* y, int stride, int c0) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y;
  if (i < n) y[(size_t)m * stride + c0 + i] = part[(size_t)m * n + i];
}

void k_place_cols(const float* part, int n, int M, float* y, int stride, int c0, hipStream_t s) {
  place_cols_kernel<<<dim3(cdiv(n, 256), M), 256, 0, s>>>(part, n, y, stride, c0);
}

__global__ void gather_bf16_row_kernel(const uint16_t* table, const int* row, int dim, float* y) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < dim) y[k] = __uint_as_float((uint32_t)table[(size_t)*row * dim + k] << 16);
}

void k_gather_bf16_row(const uint16_t* table, const int* row, int dim, float* y, hipStream_t s) {
  gather_bf16_row_kernel<<<cdiv(dim, 256), 256, 0, s>>>(table, row, dim, y);
}

__global__ void gather_fp8_row_kernel(const uint8_t* tq, const float* ts, const int* row, int dim, uint8_t* q, float* s) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t r = *row;
  if (k < dim) q[k] = tq[r * dim + k];
  if (k < dim / 32) s[k] = ts[r * (dim / 32) + k];
}

void k_gather_fp8_row(const uint8_t* tq, const float* ts, const int* row, int dim, uint8_t* q, float* sc, hipStream_t s) {
  gather_fp8_row_kernel<<<cdiv(dim, 256), 256, 0, s>>>(tq, ts, row, dim, q, sc);
}

// ---------------------------------------------------------------- copies by the GPU's loads (step 84)

// the stores are made visible system-wide before the kernel ends (a host destination is read by
// the host or another die once the kernel's event completes)
__global__ void copy16_kernel(uint4* __restrict__ dst, const uint4* __restrict__ src, size_t n) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) dst[i] = src[i];
  __threadfence_system();
}


void k_copy16(void* dst, const void* src, size_t bytes, hipStream_t s) {
  if (bytes == 0) return;
  if (bytes % 16) throw std::runtime_error("k_copy16: bytes not a multiple of 16");
  const size_t n = bytes / 16;
  const int blocks = (int)std::min<size_t>(120, (n + 255) / 256);
  copy16_kernel<<<blocks, 256, 0, s>>>((uint4*)dst, (const uint4*)src, n);
}
