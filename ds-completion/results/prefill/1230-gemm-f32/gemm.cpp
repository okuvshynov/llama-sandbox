// The prompt's f32 matrix products (the router's, the stream mixing's, the compressor's) for a unit of 256 tokens: k_gemv_f32_m, which takes 8 tokens a
// launch, against kernels that take the whole unit in one (issue 288)
//   /opt/rocm-6.3.4/bin/hipcc -O3 -std=c++17 --offload-arch=gfx906 -Isrc -DKERNELS='"DIR/before.hip"' -o DIR/gemm results/prefill/1230-gemm-f32/gemm.cpp && DIR/gemm [m]
// Every result is compared with k_gemv_f32_m's, bit for bit: the same K chunks, lanes, order in a lane, tree over the lanes, order of the chunks.
//   MT  tokens a wave does in one pass over its weights        R    rows a wave does
//   lds the group's waves share the inputs, read once a step into shared memory; else each wave reads them itself
//   seq a wave does all chunks of its rows, one after another, and writes the result; else a chunk is a wave's, and a second launch adds the chunks
#ifndef KERNELS
#define KERNELS "../../../src/kernels.hip"
#endif
#include KERNELS  // "now" is k_gemv_f32_m of this file: before step 404, git show 7c3c6b8:ds-completion/src/kernels.hip
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>
#define CHECK(x) do { if ((x) != hipSuccess) { fprintf(stderr, "HIP error, line %d\n", __LINE__); exit(1); } } while (0)

template <int MT, int R, int NT, bool LDS, bool SEQ>
__global__ void __launch_bounds__(NT) gemm_f32(const float* __restrict__ W, int N, int K, int ST, int chunk, int splits, int M, const float* __restrict__ x,
                                               float* __restrict__ out) {
  constexpr int STEP = 256, WAVES = NT / 64, EACH = MT * 64 / NT > 0 ? MT * 64 / NT : 1;  // EACH: a thread's part of a step's inputs
  __shared__ float4 xt[LDS ? MT : 1][64];
  const int tid = threadIdx.x, lane = tid & 63, row0 = ((int)blockIdx.x * WAVES + (tid >> 6)) * R;
  const int m0 = blockIdx.y * MT, s0 = SEQ ? 0 : blockIdx.z, s1 = SEQ ? splits : s0 + 1;
  const float *wr[R], *xm = x + (size_t)m0 * K;
#pragma unroll
  for (int r = 0; r < R; r++) wr[r] = W + (size_t)min(row0 + r, N - 1) * ST;
  float sum[R][MT];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int m = 0; m < MT; m++) sum[r][m] = 0.0f;
  for (int s = s0; s < s1; s++) {
    float acc[R][MT];
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
      for (int m = 0; m < MT; m++) acc[r][m] = 0.0f;
    const int k1 = min(K, (s + 1) * chunk);
    for (int k = s * chunk; k < k1; k += STEP) {
      if (LDS) {
        float4 in[EACH];
#pragma unroll
        for (int e = 0; e < EACH; e++) {
          const int i = tid + e * NT, m = i / 64;
          in[e] = m < MT ? *(const float4*)(xm + (size_t)min(m, M - 1 - m0) * K + k + (i & 63) * 4) : make_float4(0, 0, 0, 0);
        }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < EACH; e++)
          if (tid + e * NT < MT * 64) xt[(tid + e * NT) / 64][lane] = in[e];
        __syncthreads();
      }
      XV<float> wv[R];
#pragma unroll
      for (int r = 0; r < R; r++) wv[r] = load_x<float>(wr[r], k + lane * 4);
#pragma unroll
      for (int m = 0; m < MT; m++) {
        const float4 b = LDS ? xt[m][lane] : *(const float4*)(xm + (size_t)min(m, M - 1 - m0) * K + k + lane * 4);
#pragma unroll
        for (int r = 0; r < R; r++) {
          const float4 a = wv[r].a;
          acc[r][m] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
      }
    }
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
      for (int m = 0; m < MT; m++) sum[r][m] += warp_sum(acc[r][m]);
  }
  if (lane) return;
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int m = 0; m < MT; m++)
      if (row0 + r < N && m0 + m < M) out[(SEQ ? (size_t)(m0 + m) : (size_t)(m0 + m) * splits + s0) * N + row0 + r] = sum[r][m];
}

// the chunks as gemv_m() makes them
static void chunks(int N, int K, int& splits, int& chunk) {
  splits = 1;
  while (splits < kSplitMax && (int64_t)N * splits < 2048 && K / (splits * 2) >= 512) splits *= 2;
  chunk = cdiv(cdiv(K, splits), 256) * 256;
  splits = cdiv(K, chunk);
}

struct Case { const char* name; int N, K; };
using Call = std::function<void(const float* W, int N, int K, int ST, const float* x, int M, float* y, float* part, hipStream_t s)>;
struct Variant { std::string name; Call call; };

template <int MT, int R, int NT, bool LDS, bool SEQ>
Variant variant() {
  return {std::to_string(MT) + "\t" + std::to_string(R) + "\t" + std::to_string(NT / 64) + "\t" + (LDS ? "lds" : "-") + "\t" + (SEQ ? "seq" : "-"),
          [](const float* W, int N, int K, int ST, const float* x, int M, float* y, float* part, hipStream_t s) {
            int splits, chunk;
            chunks(N, K, splits, chunk);
            gemm_f32<MT, R, NT, LDS, SEQ><<<dim3(cdiv(N, NT / 64 * R), cdiv(M, MT), SEQ ? 1 : splits), NT, 0, s>>>(W, N, K, ST, chunk, splits, M, x, SEQ ? y : part);
            if (!SEQ) split_sum_m_kernel<<<dim3(cdiv(N, 256), M), 256, 0, s>>>(part, N, splits, y);
          }};
}
template <int MT, int R>
void add(std::vector<Variant>& v) {
  v.push_back(variant<MT, R, 256, false, false>()), v.push_back(variant<MT, R, 256, false, true>());
  v.push_back(variant<MT, R, 256, true, false>()), v.push_back(variant<MT, R, 256, true, true>());
  v.push_back(variant<MT, R, 512, true, false>()), v.push_back(variant<MT, R, 512, true, true>());
}

int main(int argc, char** argv) {
  CHECK(hipSetDevice(0));
  hipStream_t s;
  CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
  std::vector<Variant> vs = {{"8\t1\t4\t-\t-  (now)", [](const float* W, int N, int K, int ST, const float* x, int M, float* y, float* part, hipStream_t s) {
                                k_gemv_f32_m(W, N, K, x, M, y, part, s, ST); }}};
  add<4, 1>(vs), add<4, 2>(vs), add<4, 4>(vs), add<8, 1>(vs), add<8, 2>(vs), add<8, 4>(vs), add<16, 1>(vs), add<16, 2>(vs);
  // with an argument: only the chosen shape against the present call, by the number of tokens
  const bool by_m = argc > 1;
  if (by_m) vs.resize(1), vs.push_back(variant<8, 4, 256, true, false>());
  const int M = 256;
  if (by_m) printf("matrix\ttokens\tnow_us\tone_launch_us\n");
  else printf("matrix\tMT\tR\twaves\tinputs\tchunks\tus_per_unit\tresult\n");
  for (const Case& c : {Case{"router", 384, 5120}, Case{"mixing", 24, 20480}, Case{"compressor", 512, 5120}}) {
    const int ST = c.name[0] == 'm' ? c.K : f32_row_stride(c.K);  // as the engine has them
    std::mt19937 g(1);
    std::normal_distribution<float> nd(0, 1);
    std::vector<float> w((size_t)c.N * ST), x((size_t)M * c.K), y0((size_t)M * c.N), y1(y0.size());
    for (auto& a : w) a = nd(g) * 0.02f;
    for (auto& a : x) a = nd(g);
    float *W, *X, *Y, *P;
    CHECK(hipMalloc(&W, w.size() * 4)); CHECK(hipMalloc(&X, x.size() * 4)); CHECK(hipMalloc(&Y, y0.size() * 4));
    CHECK(hipMalloc(&P, (size_t)M * kSplitMax * c.N * 4));
    CHECK(hipMemcpy(W, w.data(), w.size() * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(X, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    auto time = [&](const Variant& v, int m) {
      std::vector<double> t;
      for (int rep = 0; rep < 5; rep++) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int n = 0; n < 20; n++) v.call(W, c.N, c.K, ST, X, m, Y, P, s);
        CHECK(hipStreamSynchronize(s));
        t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20);
      }
      std::sort(t.begin(), t.end());
      return t[2];
    };
    if (by_m)
      for (int m : {8, 9, 12, 16, 24, 32, 64, 128, 256}) printf("%s\t%d\t%.0f\t%.0f\n", c.name, m, time(vs[0], m), time(vs[1], m));
    for (size_t i = 0; i < vs.size() && !by_m; i++) {
      bool same = true;
      for (int m : {M, 226, 9}) {  // a whole unit, a prompt's last ones
        for (const Variant* v : {&vs[0], &vs[i]}) {
          CHECK(hipMemset(Y, 0, y0.size() * 4));
          v->call(W, c.N, c.K, ST, X, m, Y, P, s);
          CHECK(hipStreamSynchronize(s));
          CHECK(hipMemcpy((v == &vs[0] ? y0 : y1).data(), Y, y0.size() * 4, hipMemcpyDeviceToHost));
          if (i == 0) y1 = y0;
        }
        same = same && !memcmp(y0.data(), y1.data(), y0.size() * 4);
      }
      printf("%s\t%s\t%.0f\t%s\n", c.name, vs[i].name.c_str(), time(vs[i], M), same ? "same" : "OTHER BITS");
      fflush(stdout);
    }
    CHECK(hipFree(W)); CHECK(hipFree(X)); CHECK(hipFree(Y)); CHECK(hipFree(P));
  }
}
