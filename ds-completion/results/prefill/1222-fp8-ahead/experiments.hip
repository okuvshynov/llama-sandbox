// The many-input fp8 kernel for rows of 64 lanes (fp8_gemm_virt_kernel, step 226) with the shape of its
// blocks opened up, at the prompt's unit of 256 inputs. Step 226 swept lanes, rows and inputs per tile
// with a fixed tile of 1,024 codes and blocks of 4 waves: there 16 inputs take 34 KB of shared memory,
// one block fits a compute unit, and a pass over the weights serves only 8 inputs in the best shape.
// Here also:
//   KT  codes of K per input tile (256, 512, 1024): the shared memory a tile takes
//   NT  threads per block (256, 512, 1024): how many rows share one decoded tile
//   MB  blocks per CU the registers must allow
// The order of a row's additions is the engine's in every shape; every output is compared bit for bit
// with the engine's kernel (fp8_gemm). Random codes and scales; no model.
//
//   bench-fp8-tiles [sweep | group | all]
//     sweep: each shape on the matrices of 64-lane rows, us per call back to back
//     group: the engine's sequence of the output projection (quantize, A, quantize, B) over 4 layers'
//            matrices in turn, so that no call finds its weights in the cache
#include "fp8_gemv.hip"  // one translation unit: its helpers are not declared outside it

#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); exit(1); } } while (0)

template <int NT, int P, int R, int MT, int KT, int FG>
__device__ __forceinline__ void tiles_body(const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws, int N, int K, int ST,
                                           int rpg, int M, const uint8_t* __restrict__ xq, const float* __restrict__ xs,
                                           float* __restrict__ y) {
  constexpr int V = 64 / P, ROWS = NT / P * R, TV = KT / 16 / P;  // TV: a lane's steps per tile
  static_assert(TV >= 1 && 1024 % KT == 0);
  __shared__ uint4 xlo[MT][KT / 16], xhi[MT][KT / 16];
  __shared__ float st[MT][KT / 32];
  const int set = blockIdx.x * (NT / P) + threadIdx.x / P, l = threadIdx.x % P;
  const int row0 = set * R;
  const bool live = row0 < N;
  const int r0 = live ? row0 : N - R;
  const int g = (blockIdx.x * ROWS) / rpg;
  const int K_total = K * (N / rpg);
  const int m0 = blockIdx.y * MT, mc = min(MT, M - m0);
  const uint8_t* wr = w + (size_t)r0 * ST;
  const uint8_t* sr = ws + (size_t)(r0 / 32) * (K / 32);
  const uint8_t* xg = xq + (size_t)m0 * K_total + (size_t)g * K;
  const float* xsg = xs + (size_t)m0 * (K_total / 32) + (size_t)g * (K / 32);
  float acc[V][R][MT];
#pragma unroll
  for (int s = 0; s < V; s++)
#pragma unroll
    for (int i = 0; i < R; i++)
#pragma unroll
      for (int m = 0; m < MT; m++) acc[s][i][m] = 0.0f;

  for (int kk = 0; kk < K; kk += 1024) {
#pragma unroll
    for (int t = 0; t < 1024 / KT; t++) {
      const int k0 = kk + t * KT;
      __syncthreads();
      for (int i = threadIdx.x; i < MT * (KT / 16); i += NT) {
        const int m = i / (KT / 16), j = i % (KT / 16);
        uint32_t h[8] = {};
        if (m < mc) decode16(*(const uint4*)(xg + (size_t)m * K_total + k0 + j * 16), h);
        xlo[m][j] = make_uint4(h[0], h[1], h[2], h[3]);
        xhi[m][j] = make_uint4(h[4], h[5], h[6], h[7]);
      }
      for (int i = threadIdx.x; i < MT * (KT / 32); i += NT) {
        const int m = i / (KT / 32), j = i % (KT / 32);
        st[m][j] = m < mc ? xsg[(size_t)m * (K_total / 32) + k0 / 32 + j] : 0.0f;
      }
      __syncthreads();
#pragma unroll
      for (int u = 0; u < TV; u++) {
        const int s = t * TV + u, j = l + u * P, k = k0 + j * 16;
        const float wscale = __uint_as_float((uint32_t)sr[k / 32] << 23) * 65536.0f;
        uint32_t hw[R][8];
#pragma unroll
        for (int i = 0; i < R; i++) decode16(*(const uint4*)(wr + (size_t)i * ST + k), hw[i]);
#pragma unroll
        for (int m = 0; m < MT; m++) {
          const uint4 a = xlo[m][j], b = xhi[m][j];
          const uint32_t hx[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
          const float sc = wscale * st[m][j / 2];
#pragma unroll
          for (int i = 0; i < R; i++) {
            float p = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; e++) p = dot2(hw[i][e], hx[e], p);
            acc[s][i][m] += p * sc;
          }
          if (FG && (m + 1) % FG == 0) {  // the sums so far are finished before a later input is read
#pragma unroll
            for (int f = m + 1 - FG; f <= m; f++)
#pragma unroll
              for (int i = 0; i < R; i++) asm volatile("" : "+v"(acc[s][i][f]) : : "memory");
          }
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < R; i++)
#pragma unroll
    for (int m = 0; m < MT; m++) {
#pragma unroll
      for (int o = V / 2; o > 0; o >>= 1)
#pragma unroll
        for (int s = 0; s < o; s++) acc[s][i][m] += acc[s + o][i][m];
      float v = acc[0][i][m];
#pragma unroll
      for (int o = P / 2; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
      if (live && l == 0 && m < mc) y[(size_t)(m0 + m) * N + row0 + i] = v;
    }
}

#define ARGS const uint8_t *w, const uint8_t *ws, int N, int K, int ST, int rpg, int M, const uint8_t *xq, const float *xs, float *y
template <int NT, int P, int R, int MT, int KT, int MB, int FG>
__global__ void __launch_bounds__(NT, MB) tiles_kernel(ARGS) { tiles_body<NT, P, R, MT, KT, FG>(w, ws, N, K, ST, rpg, M, xq, xs, y); }
template <int NT, int P, int R, int MT, int KT, int FG>
__global__ void __launch_bounds__(NT) tiles0_kernel(ARGS) { tiles_body<NT, P, R, MT, KT, FG>(w, ws, N, K, ST, rpg, M, xq, xs, y); }

// The engine's kernel with one part switched off (wrong results: what each part costs), or changed:
//   NOW no weight loads (made-up words, still decoded)   NOL no shared-memory reads in the products
//   NOD no dot products (loads and decodes stay)         NOF the input tile decoded once, not per K tile
//   SOA (a real kernel) the tile's words laid out by lane: word e of the 32 lanes in a row, so that
//       a wave's 32-bit reads fall on different banks; AOS: 16 bytes of a lane together, as the engine
constexpr int NOW = 1, NOL = 2, NOD = 4, NOF = 8, SOA = 16;
template <int P, int R, int MT, int MODE>
__global__ void __launch_bounds__(256) parts_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                                                            int N, int K, int ST, int rpg, int M, const uint8_t* __restrict__ xq,
                                                            const float* __restrict__ xs, float* __restrict__ y) {
  constexpr int KT = 1024, V = 64 / P, ROWS = 4 * (64 / P) * R;
  __shared__ uint4 xlo[(MODE & SOA) ? 1 : MT][KT / 16], xhi[(MODE & SOA) ? 1 : MT][KT / 16];
  __shared__ uint32_t xw[(MODE & SOA) ? MT : 1][8][KT / 16];
  __shared__ float st[MT][KT / 32];
  const int lane = threadIdx.x & 63;
  const int set = (blockIdx.x * (blockDim.x >> 6) + (threadIdx.x >> 6)) * (64 / P) + lane / P;
  const int row0 = set * R;
  const int l = lane % P;
  const bool live = row0 < N;
  const int r0 = live ? row0 : N - R;
  const int g = (blockIdx.x * ROWS) / rpg;
  const int K_total = K * (N / rpg);
  const int m0 = blockIdx.y * MT, mc = min(MT, M - m0);
  const uint8_t* wr = w + (size_t)r0 * ST;
  const uint8_t* sr = ws + (size_t)(r0 / 32) * (K / 32);
  const uint8_t* xg = xq + (size_t)m0 * K_total + (size_t)g * K;
  const float* xsg = xs + (size_t)m0 * (K_total / 32) + (size_t)g * (K / 32);
  float acc[V][R][MT];
#pragma unroll
  for (int s = 0; s < V; s++)
#pragma unroll
    for (int i = 0; i < R; i++)
#pragma unroll
      for (int m = 0; m < MT; m++) acc[s][i][m] = 0.0f;

  for (int k0 = 0; k0 < K; k0 += KT) {
    __syncthreads();
    if (!(MODE & NOF) || k0 == 0)
    for (int i = threadIdx.x; i < MT * (KT / 16); i += blockDim.x) {
      const int m = i / (KT / 16), j = i % (KT / 16);
      uint32_t h[8] = {};
      if (m < mc) decode16(*(const uint4*)(xg + (size_t)m * K_total + k0 + j * 16), h);
      if constexpr ((MODE & SOA) != 0) {
#pragma unroll
        for (int e = 0; e < 8; e++) xw[m][e][j] = h[e];
      } else {
        xlo[m][j] = make_uint4(h[0], h[1], h[2], h[3]);
        xhi[m][j] = make_uint4(h[4], h[5], h[6], h[7]);
      }
    }
    for (int i = threadIdx.x; i < MT * (KT / 32); i += blockDim.x) {
      const int m = i / (KT / 32), j = i % (KT / 32);
      st[m][j] = m < mc ? xsg[(size_t)m * (K_total / 32) + k0 / 32 + j] : 0.0f;
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < V; s++) {
      const int j = l + s * P, k = k0 + j * 16;  // spec lane j's step of this tile
      const float wscale = __uint_as_float((uint32_t)sr[k / 32] << 23) * 65536.0f;
      uint32_t hw[R][8];
#pragma unroll
      for (int i = 0; i < R; i++) {
        if constexpr ((MODE & NOW) != 0) {
          uint4 v = make_uint4(k + i, k * 3 + i, k ^ i, k + 5 * i);
          asm volatile("" : "+v"(v.x), "+v"(v.y), "+v"(v.z), "+v"(v.w));
          decode16(v, hw[i]);
        } else decode16(*(const uint4*)(wr + (size_t)i * ST + k), hw[i]);
      }
#pragma unroll
      for (int m = 0; m < MT; m++) {
        uint32_t hx[8];
        if constexpr ((MODE & NOL) != 0) {
#pragma unroll
          for (int e = 0; e < 8; e++) hx[e] = hw[0][(e + m) & 7] ^ (uint32_t)m;
        } else if constexpr ((MODE & SOA) != 0) {
#pragma unroll
          for (int e = 0; e < 8; e++) hx[e] = xw[m][e][j];
        } else {
          const uint4 a = xlo[m][j], b = xhi[m][j];
          hx[0] = a.x; hx[1] = a.y; hx[2] = a.z; hx[3] = a.w; hx[4] = b.x; hx[5] = b.y; hx[6] = b.z; hx[7] = b.w;
        }
        const float sc = wscale * st[m][j / 2];
#pragma unroll
        for (int i = 0; i < R; i++) {
          float p = 0.0f;
#pragma unroll
          for (int e = 0; e < 8; e++) {
            if constexpr ((MODE & NOD) != 0) asm volatile("" : : "v"(hw[i][e]), "v"(hx[e]));
            else p = dot2(hw[i][e], hx[e], p);
          }
          acc[s][i][m] += p * sc;
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < R; i++)
#pragma unroll
    for (int m = 0; m < MT; m++) {
#pragma unroll
      for (int o = V / 2; o > 0; o >>= 1)  // the tree's levels 32 ... P lanes apart
#pragma unroll
        for (int s = 0; s < o; s++) acc[s][i][m] += acc[s + o][i][m];
      float v = acc[0][i][m];
#pragma unroll
      for (int o = P / 2; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
      if (live && l == 0 && m < mc) y[(size_t)(m0 + m) * N + row0 + i] = v;
    }
}

// Latency hidden by early loads. PW: a step's weights are requested one step ahead; PX: a tile's inputs
// one tile ahead (held in registers until the block is done with the tile before). FG as in tiles_body.
constexpr int PW = 1, PX = 2;
template <int NT, int P, int R, int MT, int KT, int FG, int FL>
__global__ void __launch_bounds__(NT) ahead_kernel(ARGS) {
  constexpr int V = 64 / P, ROWS = NT / P * R, TV = KT / 16 / P, TILES = 1024 / KT;
  constexpr int NX = MT * (KT / 16) / NT, NS = (MT * (KT / 32) + NT - 1) / NT;
  static_assert(NX >= 1 && NX * NT == MT * (KT / 16));
  __shared__ uint4 xlo[MT][KT / 16], xhi[MT][KT / 16];
  __shared__ float st[MT][KT / 32];
  const int tid = threadIdx.x, set = blockIdx.x * (NT / P) + tid / P, l = tid % P;
  const int row0 = set * R;
  const bool live = row0 < N;
  const int r0 = live ? row0 : N - R;
  const int g = (blockIdx.x * ROWS) / rpg;
  const int K_total = K * (N / rpg);
  const int m0 = blockIdx.y * MT, mc = min(MT, M - m0);
  const uint8_t* wr = w + (size_t)r0 * ST;
  const uint8_t* sr = ws + (size_t)(r0 / 32) * (K / 32);
  const uint8_t* xg = xq + (size_t)m0 * K_total + (size_t)g * K;
  const float* xsg = xs + (size_t)m0 * (K_total / 32) + (size_t)g * (K / 32);
  float acc[V][R][MT];
#pragma unroll
  for (int s = 0; s < V; s++)
#pragma unroll
    for (int i = 0; i < R; i++)
#pragma unroll
      for (int m = 0; m < MT; m++) acc[s][i][m] = 0.0f;
  uint4 xr[NX], wn[R];
  float sn[NS];
  uint32_t scn;
  auto load_x = [&](int k0) {
#pragma unroll
    for (int c = 0; c < NX; c++) {
      const int i = tid + c * NT, m = i / (KT / 16), j = i % (KT / 16);
      xr[c] = m < mc ? *(const uint4*)(xg + (size_t)m * K_total + k0 + j * 16) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int c = 0; c < NS; c++) {
      const int i = tid + c * NT, m = i / (KT / 32), j = i % (KT / 32);
      sn[c] = m < mc ? xsg[(size_t)m * (K_total / 32) + k0 / 32 + j] : 0.0f;
    }
  };
  auto load_w = [&](int k) {
#pragma unroll
    for (int i = 0; i < R; i++) wn[i] = *(const uint4*)(wr + (size_t)i * ST + k);
    scn = sr[k / 32];
  };
  if (FL & PX) load_x(0);
  if (FL & PW) load_w(l * 16);
  for (int kk = 0; kk < K; kk += 1024) {
#pragma unroll
    for (int t = 0; t < TILES; t++) {
      const int k0 = kk + t * KT;
      if (!(FL & PX)) load_x(k0);
      uint32_t hd[NX][8];
#pragma unroll
      for (int c = 0; c < NX; c++) decode16(xr[c], hd[c]);
      __syncthreads();
#pragma unroll
      for (int c = 0; c < NX; c++) {
        const int i = tid + c * NT, m = i / (KT / 16), j = i % (KT / 16);
        xlo[m][j] = make_uint4(hd[c][0], hd[c][1], hd[c][2], hd[c][3]);
        xhi[m][j] = make_uint4(hd[c][4], hd[c][5], hd[c][6], hd[c][7]);
      }
#pragma unroll
      for (int c = 0; c < NS; c++) {
        const int i = tid + c * NT;
        if (i < MT * (KT / 32)) st[i / (KT / 32)][i % (KT / 32)] = sn[c];
      }
      __syncthreads();
      if (FL & PX) {
        load_x(min(k0 + KT, K - KT));  // the last tile again at the end: a read nobody uses
        asm volatile("" : : : "memory");
      }
#pragma unroll
      for (int u = 0; u < TV; u++) {
        const int s = t * TV + u, j = l + u * P, k = k0 + j * 16;
        if (!(FL & PW)) load_w(k);
        const float wscale = __uint_as_float(scn << 23) * 65536.0f;
        uint32_t hw[R][8];
#pragma unroll
        for (int i = 0; i < R; i++) decode16(wn[i], hw[i]);
        if (FL & PW) {
          asm volatile("" : : "v"(hw[0][0]) : "memory");
          load_w(min(k + P * 16, K - 16));
          asm volatile("" : : : "memory");
        }
#pragma unroll
        for (int m = 0; m < MT; m++) {
          const uint4 a = xlo[m][j], b = xhi[m][j];
          const uint32_t hx[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
          const float sc = wscale * st[m][j / 2];
#pragma unroll
          for (int i = 0; i < R; i++) {
            float p = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; e++) p = dot2(hw[i][e], hx[e], p);
            acc[s][i][m] += p * sc;
          }
          if (FG && (m + 1) % FG == 0) {
#pragma unroll
            for (int f = m + 1 - FG; f <= m; f++)
#pragma unroll
              for (int i = 0; i < R; i++) asm volatile("" : "+v"(acc[s][i][f]) : : "memory");
          }
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < R; i++)
#pragma unroll
    for (int m = 0; m < MT; m++) {
#pragma unroll
      for (int o = V / 2; o > 0; o >>= 1)
#pragma unroll
        for (int s = 0; s < o; s++) acc[s][i][m] += acc[s + o][i][m];
      float v = acc[0][i][m];
#pragma unroll
      for (int o = P / 2; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
      if (live && l == 0 && m < mc) y[(size_t)(m0 + m) * N + row0 + i] = v;
    }
}

struct Mat { uint8_t *w, *s; int N, K, ST, rpg; };
typedef bool (*Fn)(const Mat&, Fp8Act, int, float*, hipStream_t);

template <int NT, int P, int R, int MT, int KT, int MB, int FG>
bool run(const Mat& a, Fp8Act x, int M, float* y, hipStream_t st) {
  constexpr int ROWS = NT / P * R;
  if (a.K % 1024 || a.rpg % ROWS) return false;
  const dim3 grid((a.N + ROWS - 1) / ROWS, (M + MT - 1) / MT);
  if constexpr (MB == 0) tiles0_kernel<NT, P, R, MT, KT, FG><<<grid, NT, 0, st>>>(a.w, a.s, a.N, a.K, a.ST, a.rpg, M, x.q, x.s, y);
  else tiles_kernel<NT, P, R, MT, KT, MB, FG><<<grid, NT, 0, st>>>(a.w, a.s, a.N, a.K, a.ST, a.rpg, M, x.q, x.s, y);
  return true;
}
static bool engine(const Mat& a, Fp8Act x, int M, float* y, hipStream_t st) {
  fp8_gemm(a.w, a.s, a.N, a.K, a.rpg, x, M, y, st, a.ST);
  return true;
}
struct Cfg { const char* name; Fn fn; };
template <int NT, int P, int R, int MT, int KT, int FG, int FL>
bool ahead(const Mat& a, Fp8Act x, int M, float* y, hipStream_t st) {
  constexpr int ROWS = NT / P * R;
  if (a.K % 1024 || a.rpg % ROWS) return false;
  ahead_kernel<NT, P, R, MT, KT, FG, FL><<<dim3((a.N + ROWS - 1) / ROWS, (M + MT - 1) / MT), NT, 0, st>>>(
      a.w, a.s, a.N, a.K, a.ST, a.rpg, M, x.q, x.s, y);
  return true;
}
#define A(NT, P, R, MT, KT, FG, FL) {#NT "/" #P "/" #R "/" #MT "/" #KT " f" #FG " " #FL, ahead<NT, P, R, MT, KT, FG, FL>}
static const Cfg cfgs[] = {
    {"engine", engine},
#if PART == 0
    A(512, 32, 2, 16, 512, 0, PW | PX), A(512, 32, 2, 16, 512, 1, PW | PX), A(512, 32, 2, 16, 512, 2, PW | PX), A(512, 32, 2, 16, 512, 4, PW | PX),
#elif PART == 1
    A(512, 32, 2, 16, 512, 1, PW), A(512, 32, 2, 16, 512, 1, PX), A(512, 32, 2, 16, 512, 1, 0), A(512, 32, 2, 16, 512, 8, PW | PX),
#elif PART == 2
    A(512, 32, 2, 16, 1024, 1, PW | PX), A(512, 32, 1, 16, 512, 1, PW | PX), A(512, 32, 2, 8, 1024, 1, PW | PX), A(512, 32, 2, 8, 1024, 0, PW | PX),
#elif PART == 3
    A(512, 16, 1, 16, 512, 1, PW | PX), A(512, 16, 1, 16, 512, 2, PW | PX), A(512, 32, 4, 8, 1024, 1, PW | PX), A(512, 32, 2, 32, 512, 1, PW | PX),
#elif PART == 4
    A(1024, 64, 2, 16, 1024, 1, PW | PX),
#else
    A(256, 32, 2, 8, 1024, 4, PW | PX), A(256, 32, 2, 8, 1024, 8, PW | PX), A(256, 32, 2, 8, 512, 0, PW | PX), A(256, 32, 2, 8, 512, 2, PW | PX),
#endif
};

static hipStream_t st;
static hipEvent_t e0, e1;
static double timed(int reps, const std::function<void()>& f) {
  f();
  CHECK(hipEventRecord(e0, st));
  for (int i = 0; i < reps; i++) f();
  CHECK(hipEventRecord(e1, st));
  CHECK(hipEventSynchronize(e1));
  float ms;
  CHECK(hipEventElapsedTime(&ms, e0, e1));
  return ms * 1000.0 / reps;
}

static std::mt19937 rng(7);
template <class T> T* upload(const std::vector<T>& v) {
  T* d;
  CHECK(hipMalloc(&d, v.size() * sizeof(T) + 64));
  CHECK(hipMemcpy(d, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
  return d;
}
static Mat matrix(int N, int K, int groups) {
  Mat a{nullptr, nullptr, N, K, fp8_row_stride(K), N / groups};
  std::vector<uint8_t> w((size_t)N * a.ST), s((size_t)(N / 32) * (K / 32));
  uint32_t h = rng();
  for (auto& c : w) {
    h = h * 1664525u + 1013904223u;
    c = h >> 24;
    if ((c & 0x7F) == 0x7F) c ^= 1;  // not the NaN codes
  }
  for (auto& c : s) c = 112 + rng() % 8;  // a power of two's exponent byte
  a.w = upload(w);
  a.s = upload(s);
  return a;
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  const std::string mode = argc > 1 ? argv[1] : "all";
  constexpr int M = 256;
  CHECK(hipStreamCreate(&st));
  CHECK(hipEventCreate(&e0));
  CHECK(hipEventCreate(&e1));
  std::normal_distribution<float> nd;
  std::vector<float> xh((size_t)M * 32768);
  for (auto& v : xh) v = nd(rng) * 0.5f;
  float* x = upload(xh);
  uint8_t* q;
  float *qs, *y;
  CHECK(hipMalloc(&q, (size_t)M * 32768));
  CHECK(hipMalloc(&qs, (size_t)M * 32768 / 32 * 4));
  CHECK(hipMalloc(&y, (size_t)M * 25600 * 4));
  const Fp8Act act{q, qs};

  if (mode != "group") {
    struct { const char* name; int N, K, groups; } shapes[] = {
        {"output A", 8192, 4096, 8}, {"output B", 5120, 8192, 1}, {"query A", 1280, 5120, 1},
        {"shared gate", 2304, 5120, 1}, {"key/value", 512, 5120, 1}, {"engram", 25600, 6144, 1}};
    printf("# us per call, 256 inputs, best of 3 passes (worst); threads/lanes/rows/inputs/K tile/blocks per CU\n%-24s", "");
    for (auto& s : shapes) printf(" %18s", s.name);
    printf("\n");
    std::vector<Mat> ms;
    std::vector<std::vector<float>> ref;
    for (auto& s : shapes) {
      ms.push_back(matrix(s.N, s.K, s.groups));
      fp8_quant_act(x, q, qs, M, s.K * s.groups, st);
      engine(ms.back(), act, M, y, st);
      ref.emplace_back((size_t)M * s.N);
      CHECK(hipStreamSynchronize(st));
      CHECK(hipMemcpy(ref.back().data(), y, ref.back().size() * 4, hipMemcpyDeviceToHost));
    }
    std::vector<float> got;
    for (const Cfg& c : cfgs) {
      printf("%-24s", c.name);
      for (size_t i = 0; i < ms.size(); i++) {
        fp8_quant_act(x, q, qs, M, ms[i].K * (ms[i].N / ms[i].rpg), st);
        CHECK(hipMemsetAsync(y, 0, ref[i].size() * 4, st));
        if (!c.fn(ms[i], act, M, y, st)) { printf(" %18s", "-"); continue; }
        CHECK(hipStreamSynchronize(st));
        got.resize(ref[i].size());
        CHECK(hipMemcpy(got.data(), y, got.size() * 4, hipMemcpyDeviceToHost));
        const bool same = !memcmp(got.data(), ref[i].data(), got.size() * 4);
        double lo = 1e30, hi = 0;
        const double once = timed(1, [&] { c.fn(ms[i], act, M, y, st); });
        static double base[8];
        if (&c == cfgs) base[i] = once;
        if (once > 1.6 * base[i]) lo = hi = once;  // far off: once is enough
        else for (int r = 0; r < 3; r++) {
          const double us = timed(i == 5 ? 3 : 10, [&] { c.fn(ms[i], act, M, y, st); });
          lo = std::min(lo, us);
          hi = std::max(hi, us);
        }
        printf(" %8.0f (%5.0f)%s", lo, hi, same ? "  " : " !");
      }
      printf("\n");
    }
  }
  if (mode != "sweep") {
    std::vector<Mat> A, B;
    for (int i = 0; i < 4; i++) A.push_back(matrix(8192, 4096, 8)), B.push_back(matrix(5120, 8192, 1));
    float* z;
    CHECK(hipMalloc(&z, (size_t)M * 8192 * 4));
    printf("# quantize, A, quantize, B over 4 layers in turn: us per layer, 3 passes\n");
    for (const Cfg& c : cfgs) {
      printf("%-24s", c.name);
      for (int r = 0; r < 3; r++)
        printf(" %8.0f", timed(8, [&] {
                 for (int i = 0; i < 4; i++) {
                   fp8_quant_act(x, q, qs, M, 32768, st);
                   c.fn(A[i], act, M, z, st);
                   fp8_quant_act(z, q, qs, M, 8192, st);
                   c.fn(B[i], act, M, y, st);
                 }
               }) / 4);
      printf("\n");
    }
  }
}
