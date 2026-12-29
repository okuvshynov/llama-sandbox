// The indexer's scoring alone at a long prompt's sizes (step 355): the engine's k_index_scores_m,
// step 221's kernel that it replaced (one block: a query by a tile of 64 keys, both operands of a
// multiply-add from shared memory) and other splits of the same work, each compared bit for bit
// with the one-query kernel's rows (k_index_scores), and beside them the selection that follows
// (k_candidate_blocks_m, k_topk_m). Random keys and queries; no model.
//
//   bin-hip/bench-index-scores [reps]
//
// A slice is 32 queries at positions pos0 .., query y against its (pos0 + y + 1) / ratio keys;
// a score is sum over 32 heads of relu(q[h] . key) * w[h], 128 dims a head.
#include "kernels.h"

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

// step 221's kernel (src/kernels.hip until step 355)
__global__ void scores_221_kernel(const float* q, int n_head, const float* keys, int pos0, int ratio, const float* w, float wscale,
                                  float* score, int stride) {
  constexpr int TILE = 64, DIM = 128, HEADS = 32;
  __shared__ float qT[DIM][HEADS + 1];
  __shared__ float kt[TILE][DIM + 1];
  const int n = (pos0 + (int)blockIdx.y + 1) / ratio;
  const int c0 = blockIdx.x * TILE;
  if (c0 >= n) return;
  q += (size_t)blockIdx.y * n_head * DIM;
  w += (size_t)blockIdx.y * n_head;
  score += (size_t)blockIdx.y * stride;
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

// A block takes its tile of keys against QPB queries of the slice, one after another. A thread
// has KB keys and makes their dot products with QB heads of the query at a time, the heads' q
// from shared memory four dims a load: (KB + QB) loads for 16 * KB * QB multiply-adds.
// KREG: the thread's keys stay in registers for the whole slice (read once); else they are read
// again for every group of heads. Per (query, head, key) the chain over the dims in order, then
// the heads' sum as the shuffles above make it: head h pairs with h + 16 (TFMA: that addition
// fused with head h's product, as the compiler does there), the results with those 8 on, ...
// the last addition joins the even and the odd heads. The engine's is <1, 8, true, true, true>.
template <int KB, int QB, bool FMA, bool KREG, bool TFMA>
__global__ void __launch_bounds__(256) scores_tile_kernel(const float* q, const float* keys, int pos0, int ratio, int M,
                                                          const float* w, float wscale, float* score, int stride, int QPB) {
#pragma clang fp contract(off)
  constexpr int DIM = 128, HEADS = 32, D4 = DIM / 4, NP = HEADS / QB;
  __shared__ float4 qs[HEADS][D4];
  __shared__ float ws[HEADS];
  const int n_max = (pos0 + M) / ratio;
  const int tile0 = blockIdx.x * blockDim.x * KB, key0 = tile0 + threadIdx.x * KB;
  const float4* kp[KB];
#pragma unroll
  for (int u = 0; u < KB; u++) kp[u] = (const float4*)(keys + (size_t)min(key0 + u, n_max - 1) * DIM);
  float4 kr[KREG ? KB : 1][D4];
  if (KREG) {
#pragma unroll
    for (int u = 0; u < KB; u++)
#pragma unroll
      for (int i = 0; i < D4; i++) kr[u][i] = kp[u][i];
  }
  for (int y = blockIdx.y * QPB; y < min(M, ((int)blockIdx.y + 1) * QPB); y++) {
    const int n = (pos0 + y + 1) / ratio;
    if (tile0 >= n) continue;  // (the whole block)
    __syncthreads();
    for (int i = threadIdx.x; i < HEADS * D4; i += blockDim.x) qs[i / D4][i % D4] = ((const float4*)(q + (size_t)y * HEADS * DIM))[i];
    if (threadIdx.x < HEADS) ws[threadIdx.x] = w[y * HEADS + threadIdx.x] * wscale;
    __syncthreads();
    float part[KB][NP];
#pragma unroll
    for (int p = 0; p < NP; p++) {  // heads p, p + NP, ...
      float d[KB][QB];
#pragma unroll
      for (int u = 0; u < KB; u++)
#pragma unroll
        for (int j = 0; j < QB; j++) d[u][j] = 0.0f;
#pragma unroll
      for (int i = 0; i < D4; i++) {
        float4 kv[KB];
#pragma unroll
        for (int u = 0; u < KB; u++) kv[u] = KREG ? kr[u][i] : kp[u][i];
#pragma unroll
        for (int j = 0; j < QB; j++) {
          const float4 qv = qs[p + NP * j][i];
#pragma unroll
          for (int u = 0; u < KB; u++) {
            if (FMA) {
              d[u][j] = __builtin_fmaf(qv.x, kv[u].x, d[u][j]);
              d[u][j] = __builtin_fmaf(qv.y, kv[u].y, d[u][j]);
              d[u][j] = __builtin_fmaf(qv.z, kv[u].z, d[u][j]);
              d[u][j] = __builtin_fmaf(qv.w, kv[u].w, d[u][j]);
            } else {
              d[u][j] = d[u][j] + qv.x * kv[u].x;
              d[u][j] = d[u][j] + qv.y * kv[u].y;
              d[u][j] = d[u][j] + qv.z * kv[u].z;
              d[u][j] = d[u][j] + qv.w * kv[u].w;
            }
          }
        }
      }
#pragma unroll
      for (int u = 0; u < KB; u++) {
        float v[QB];
#pragma unroll
        for (int j = 0; j < QB; j++) v[j] = fmaxf(d[u][j], 0.0f) * ws[p + NP * j];
        if (TFMA) {  // the first addition fused with the lower head's product
#pragma unroll
          for (int j = 0; j < QB / 2; j++) v[j] = __builtin_fmaf(fmaxf(d[u][j], 0.0f), ws[p + NP * j], v[j + QB / 2]);
        }
#pragma unroll
        for (int o = TFMA ? QB / 4 : QB / 2; o > 0; o >>= 1)
#pragma unroll
          for (int j = 0; j < o; j++) v[j] = v[j] + v[j + o];
        part[u][p] = v[0];
      }
    }
#pragma unroll
    for (int u = 0; u < KB; u++) {
#pragma unroll
      for (int o = NP / 2; o > 0; o >>= 1)
#pragma unroll
        for (int p = 0; p < o; p++) part[u][p] = part[u][p] + part[u][p + o];
      if (key0 + u < n) score[(size_t)y * stride + key0 + u] = part[u][0];
    }
  }
}

template <int KB, int QB, bool FMA, bool KREG, bool TFMA>
static void scores_tile(int qpb, int threads, const float* q, const float* keys, int pos0, int ratio, int M, const float* w, float wscale,
                        float* score, int stride, hipStream_t s) {
  const int n_max = (pos0 + M) / ratio;
  scores_tile_kernel<KB, QB, FMA, KREG, TFMA><<<dim3((n_max + threads * KB - 1) / (threads * KB), (M + qpb - 1) / qpb), threads, 0, s>>>(
      q, keys, pos0, ratio, M, w, wscale, score, stride, qpb);
}

int main(int argc, char** argv) {
  const int reps = argc > 1 ? atoi(argv[1]) : 5;
  constexpr int M = 32, IH = 32, ID = 128, TOPK = 512, BLOCK = 8, TOPK_BLOCKS = 2048, MAXN = 30720;
  hipStream_t s;
  CHECK(hipStreamCreate(&s));
  float *q, *keys, *w, *ref, *out, *bscore;
  int *idx, *bidx;
  uint8_t* keep;
  const size_t keep_row = MAXN / BLOCK + 1;
  CHECK(hipMalloc(&q, (size_t)M * IH * ID * 4));
  CHECK(hipMalloc(&keys, (size_t)MAXN * ID * 4));
  CHECK(hipMalloc(&w, (size_t)M * IH * 4));
  CHECK(hipMalloc(&ref, (size_t)M * MAXN * 4));
  CHECK(hipMalloc(&out, (size_t)M * MAXN * 4));
  CHECK(hipMalloc(&bscore, (size_t)M * keep_row * 4));
  CHECK(hipMalloc(&idx, (size_t)M * TOPK * 4));
  CHECK(hipMalloc(&bidx, (size_t)M * TOPK_BLOCKS * 4));
  CHECK(hipMalloc(&keep, (size_t)M * keep_row));
  fill_kernel<<<(M * IH * ID + 255) / 256, 256, 0, s>>>(q, (size_t)M * IH * ID, 3);
  fill_kernel<<<(MAXN * ID + 255) / 256, 256, 0, s>>>(keys, (size_t)MAXN * ID, 5);
  fill_kernel<<<(M * IH + 255) / 256, 256, 0, s>>>(w, (size_t)M * IH, 7);
  CHECK(hipStreamSynchronize(s));
  const float wscale = 1.0f / sqrtf((float)ID) / sqrtf((float)IH);

  auto time_ms = [&](const std::function<void()>& f) {  // the best of reps, after one that is not counted
    double best = 1e30;
    for (int r = 0; r <= reps; r++) {
      CHECK(hipStreamSynchronize(s));
      const auto t0 = std::chrono::steady_clock::now();
      f();
      CHECK(hipStreamSynchronize(s));
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      if (r) best = std::min(best, ms);
    }
    return best;
  };

  struct Shape { const char* what; int pos0, ratio; };
  const Shape shapes[] = {{"30,504 tokens' end, a key a token (layer 20)", 30472, 1},
                          {"the middle of it", 15232, 1},
                          {"30,504 tokens' end, a key per 4 tokens", 30472, 4},
                          {"6,106 tokens' end, a key per 4 tokens", 6074, 4}};
  for (const Shape& sh : shapes) {
    const int pos0 = sh.pos0, r = sh.ratio, stride = (pos0 + M) / r;
    double madds = 0;
    for (int y = 0; y < M; y++) madds += (double)((pos0 + y + 1) / r) * IH * ID;
    printf("\n%s: 32 queries from position %d, %d keys, %.2e multiply-adds\n", sh.what, pos0, stride, madds);
    CHECK(hipMemsetAsync(ref, 0, (size_t)M * MAXN * 4, s));
    for (int y = 0; y < M; y++)  // the rows to compare with: the one-query kernel's
      k_index_scores(q + (size_t)y * IH * ID, IH, ID, keys, (pos0 + y + 1) / r, w + (size_t)y * IH, wscale, ref + (size_t)y * stride, s);
    const double t_ref = time_ms([&] {
      scores_221_kernel<<<dim3((stride + 63) / 64, M), 256, 0, s>>>(q, IH, keys, pos0, r, w, wscale, out, stride);
    });
    printf("  %-58s %8.3f ms  %6.1f e9 multiply-adds/s\n", "step 221's kernel", t_ref, madds / t_ref / 1e6);
    std::vector<float> h_ref((size_t)M * stride), h_out(h_ref.size());
    CHECK(hipMemcpy(h_ref.data(), ref, h_ref.size() * 4, hipMemcpyDeviceToHost));

    auto variant = [&](const char* name, const std::function<void()>& f) {
      CHECK(hipMemsetAsync(out, 0, (size_t)M * MAXN * 4, s));
      const double t = time_ms(f);
      CHECK(hipMemcpy(h_out.data(), out, h_out.size() * 4, hipMemcpyDeviceToHost));
      size_t bad = 0, total = 0;
      for (int y = 0; y < M; y++) {
        const int n = (pos0 + y + 1) / r;
        total += n;
        for (int c = 0; c < n; c++) bad += memcmp(&h_ref[(size_t)y * stride + c], &h_out[(size_t)y * stride + c], 4) != 0;
      }
      char verdict[64];
      if (bad) snprintf(verdict, sizeof verdict, "%zu of %zu scores differ", bad, total);
      else snprintf(verdict, sizeof verdict, "the same bits");
      printf("  %-58s %8.3f ms  %6.1f e9 multiply-adds/s  x%.2f  %s\n", name, t, madds / t / 1e6, t_ref / t, verdict);
      fflush(stdout);
    };
#define V(QB, TFMA, QPB, TH)                                                                                                  \
  {                                                                                                                           \
    char nm[96];                                                                                                              \
    snprintf(nm, sizeof nm, "%d heads a pass%s, %d queries a block, %d threads", QB, TFMA ? "" : ", plain sum", QPB, TH);      \
    variant(nm, [&] { scores_tile<1, QB, true, true, TFMA>(QPB, TH, q, keys, pos0, r, M, w, wscale, out, stride, s); });      \
  }
    variant("k_index_scores_m (the engine's)", [&] { k_index_scores_m(q, IH, ID, keys, pos0, r, M, w, wscale, out, stride, s); });
    V(8, false, 32, 256)
    for (int qpb : {32, 8, 4, 2, 1}) {
      V(8, true, qpb, 256)
      V(16, true, qpb, 256)
      V(8, true, qpb, 128)
      V(8, true, qpb, 64)
    }

    // what follows the scores
    if (r == 1 && (pos0 + 1) / r / BLOCK > TOPK_BLOCKS) {
      const double t = time_ms([&] { k_candidate_blocks_m(ref, stride, pos0, r, M, BLOCK, TOPK_BLOCKS, bscore, bidx, keep, keep_row, s); });
      printf("  %-58s %8.3f ms\n", "k_candidate_blocks_m (2,048 blocks of 8)", t);
    }
    const double t = time_ms([&] { k_topk_m(ref, stride, pos0, r, TOPK, M, idx, nullptr, nullptr, s); });
    printf("  %-58s %8.3f ms\n", "k_topk_m (512 of each row)", t);
  }
  return 0;
}
