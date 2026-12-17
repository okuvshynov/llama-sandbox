// Standalone probe of the row-stride effect on the Vega II dies (gfx906).
// Reads K bytes from each of N matrix rows whose starts are ST bytes apart on the GPU,
// using the fp8 GEMV load pattern: 64 lanes per row, 16 bytes per lane and step, R rows
// per wave, W waves per block. No arithmetic beyond an XOR checksum.
//
//   ./rs_probe --n 8192 --k 4096 --stride 4096 --r 8
//
// --check 1 puts a test `row < N` around every load. That is not needed when N is a multiple
// of R (required without it), and it is not neutral: it changes the slow strides' times by up
// to 2.6 times, in either direction (README, "A branch around the loads").
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(x)                                                                                   \
  do {                                                                                             \
    hipError_t e_ = (x);                                                                           \
    if (e_ != hipSuccess) {                                                                        \
      fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_));                                      \
      exit(1);                                                                                     \
    }                                                                                              \
  } while (0)

// Fill only the bytes the kernel reads (K per row), so padding need not be touched.
__global__ void fill_kernel(uint8_t* w, int N, int K, int ST) {
  const size_t per_row = K / 16;
  const size_t total = (size_t)N * per_row;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += (size_t)gridDim.x * blockDim.x) {
    const size_t row = i / per_row;
    const size_t col = i - row * per_row;
    uint32_t x = (uint32_t)(i * 2654435761u + 12345u);
    uint4 v = make_uint4(x, x ^ 0x9e3779b9u, x * 3u, x ^ 0x85ebca6bu);
    *reinterpret_cast<uint4*>(w + row * (size_t)ST + col * 16) = v;
  }
}

template <int R, int W, bool C>
__global__ void __launch_bounds__(64 * W) loads_kernel(const uint8_t* __restrict__ w, int N, int K,
                                                       int ST, float* __restrict__ y) {
  const int lane = threadIdx.x & 63;
  const int row0 = (blockIdx.x * W + (threadIdx.x >> 6)) * R;
  if (row0 >= N) return;
  const uint8_t* wr = w + (size_t)row0 * ST;
  uint32_t acc[R];
#pragma unroll
  for (int i = 0; i < R; i++) acc[i] = 0;
  for (int k = lane * 16; k < K; k += 1024) {
#pragma unroll
    for (int i = 0; i < R; i++) {
      if (!C || row0 + i < N) {
        const uint4 v = *reinterpret_cast<const uint4*>(wr + (size_t)i * ST + k);
        acc[i] += v.x ^ v.y ^ v.z ^ v.w;
      }
    }
  }
#pragma unroll
  for (int i = 0; i < R; i++) {
    uint32_t v = acc[i];
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    if (lane == 0 && (!C || row0 + i < N)) y[row0 + i] = (float)v;
  }
}

struct Args {
  int n = 8192;
  int k = 4096;
  int stride = 0;  // 0 -> k
  int r = 8;
  int waves = 4;
  int offset = 0;
  int check = 0;
  int warmup = 20;
  int reps = 200;
};

template <int R, int W, bool C>
static double time_case(const Args& a, const uint8_t* w, float* y, hipStream_t s) {
  const int ST = a.stride ? a.stride : a.k;
  const int rows_per_block = R * W;
  const int grid = (a.n + rows_per_block - 1) / rows_per_block;
  for (int i = 0; i < a.warmup; i++)
    loads_kernel<R, W, C><<<grid, 64 * W, 0, s>>>(w, a.n, a.k, ST, y);
  CHECK(hipStreamSynchronize(s));
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < a.reps; i++)
    loads_kernel<R, W, C><<<grid, 64 * W, 0, s>>>(w, a.n, a.k, ST, y);
  CHECK(hipStreamSynchronize(s));
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() /
         a.reps;
}

static double run_case(const Args& a) {
  const int ST = a.stride ? a.stride : a.k;
  if (a.k % 16 || ST < a.k || a.offset % 64) {
    fprintf(stderr, "bad args: K must be a multiple of 16, stride >= K, offset a multiple of 64\n");
    exit(2);
  }
  if (!a.check && a.n % a.r) {
    fprintf(stderr, "bad args: without --check 1, N must be a multiple of R\n");
    exit(2);
  }
  const size_t bytes = (size_t)a.offset + (size_t)(a.n - 1) * ST + a.k;
  uint8_t* raw = nullptr;
  float* y = nullptr;
  CHECK(hipMalloc(&raw, bytes));
  CHECK(hipMalloc(&y, (size_t)a.n * sizeof(float)));
  uint8_t* w = raw + a.offset;
  const int fill_grid = 1024;
  fill_kernel<<<fill_grid, 256, 0, nullptr>>>(w, a.n, a.k, ST);
  CHECK(hipStreamSynchronize(nullptr));

  hipStream_t s;
  CHECK(hipStreamCreate(&s));
  double us = 0;
#define DISPATCH_W(Rv, Wv)                                                                         \
  if (a.r == Rv && a.waves == Wv)                                                                  \
    us = a.check ? time_case<Rv, Wv, true>(a, w, y, s) : time_case<Rv, Wv, false>(a, w, y, s);
#define DISPATCH_R(Wv)                                                                             \
  DISPATCH_W(1, Wv) DISPATCH_W(2, Wv) DISPATCH_W(4, Wv) DISPATCH_W(8, Wv)                          \
  DISPATCH_W(16, Wv)
  DISPATCH_R(1)
  DISPATCH_R(2)
  DISPATCH_R(4)
  DISPATCH_R(8)
  DISPATCH_R(16)
  DISPATCH_R(32)
#undef DISPATCH_R
#undef DISPATCH_W
  if (us == 0) {
    fprintf(stderr, "unsupported r/waves (r in 1,2,4,8,16; waves in 1,2,4,8,16,32)\n");
    exit(2);
  }
  const double gbs = (double)a.n * a.k / us / 1e3;
  printf("n=%d k=%d stride=%d pad=%d r=%d waves=%d offset=%d check=%d us=%.2f gbs=%.1f\n", a.n,
         a.k, ST, ST - a.k, a.r, a.waves, a.offset, a.check, us, gbs);
  CHECK(hipStreamDestroy(s));
  CHECK(hipFree(y));
  CHECK(hipFree(raw));
  return us;
}

int main(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; i++) {
    const std::string arg = argv[i];
    auto val = [&]() -> int {
      if (i + 1 >= argc) {
        fprintf(stderr, "missing value for %s\n", arg.c_str());
        exit(2);
      }
      return atoi(argv[++i]);
    };
    if (arg == "--n") a.n = val();
    else if (arg == "--k") a.k = val();
    else if (arg == "--stride") a.stride = val();
    else if (arg == "--r") a.r = val();
    else if (arg == "--waves") a.waves = val();
    else if (arg == "--offset") a.offset = val();
    else if (arg == "--check") a.check = val();
    else if (arg == "--warmup") a.warmup = val();
    else if (arg == "--reps") a.reps = val();
    else if (arg == "--help") {
      printf("usage: %s [--n N] [--k K] [--stride ST] [--r R] [--waves W] [--offset OFF] [--check 0|1] "
             "[--warmup N] [--reps N]\n",
             argv[0]);
      return 0;
    } else {
      fprintf(stderr, "unknown option %s\n", arg.c_str());
      return 2;
    }
  }
  run_case(a);
  return 0;
}
