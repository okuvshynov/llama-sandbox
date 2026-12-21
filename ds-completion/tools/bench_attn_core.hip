// The attention core for a prompt unit of 256 tokens, 64 per launch as the engine issues it
// (window 128 + 512 compressed keys, 64 heads of 512 dims). The split kernels of steps 227-228 (a
// block per chunk of 32 keys writes its partial output to scratch memory, a second kernel merges
// the chunks) against: the engine (k_attn_decode_m, step 360: the scores of all chunks, then
// P @ V with the merge in the block), that pair with other block shapes, and kernels where a
// block takes a token and 8 heads through all of it (slower: every key is read by 8 blocks).
// Every output is compared bit for bit with the split kernels'. Random data; no model.
//
//   bin-hip/bench-attn-core [reps]
#include "kernels.hip"  // one translation unit: its kernels are not declared outside it

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); exit(1); } } while (0)

__global__ void fill_floats_kernel(float* x, size_t n, uint32_t seed) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint32_t h = (uint32_t)i * 2654435761u ^ seed;
  h ^= h >> 13; h *= 0x5bd1e995; h ^= h >> 15;
  x[i] = (h & 0xFFFF) / 32768.0f - 1.0f;
}

// ---- a token and HG heads per block, all its keys
//
// NT threads. Scores: thread t takes key j0 + t against the HG heads, NT keys a pass (the engine's
// chain: the dims in order, multiply then add); a chunk's 32 keys are an aligned 32-lane group as
// in the engine, so the softmax's shuffles are the same trees. The scores stay in shared memory.
// Then per head the chunks' factors and the denominator (attn_combine_kernel's lines). P @ V: a
// thread owns PD = 512 / NT dims of the HG heads; per chunk the keys in order, one fused
// multiply-add a step (attn_partial64_kernel's), and the chunk's sum joins the total with its
// factor, the chunks in order (attn_combine_kernel's).
// PV false: the scores and the softmax only (o is not written): what the weighted sum costs.
constexpr int WH_MAXK = ATT_MAXK, WH_MAXC = ATT_MAXC;
template <int NT, bool PV>
__global__ void __launch_bounds__(NT) attn_whole_kernel(const float* q, const float* ring, int window, int ring_n, int pos0,
                                                        const float* comp, AttnToks tk, const float* sinks, float scale,
                                                        float* o) {
  constexpr int D = 512, HG = 8, PD = D / NT, VB = 8;
  const int z = blockIdx.y, pos = pos0 + z, nk = window + tk.K[z], h0 = blockIdx.x * HG;
  const int n_chunks = (nk + ATT_CHUNK - 1) / ATT_CHUNK;
  const int* topk = tk.topk[z];
  q += ((size_t)z * gridDim.x * HG + h0) * D;
  o += ((size_t)z * gridDim.x * HG + h0) * D;
  __shared__ float4 qs[HG][D / 4];
  __shared__ float sc[HG][WH_MAXK];
  __shared__ const float* kp[WH_MAXK];
  __shared__ bool kvalid[WH_MAXK];
  __shared__ float ml[HG][WH_MAXC][2];
  __shared__ float fac[HG][WH_MAXC];
  __shared__ float den_s[HG];
  const int tid = threadIdx.x;
  for (int j = tid; j < n_chunks * ATT_CHUNK; j += NT) {
    bool v = false;
    const float* p = ring;
    if (j < nk) p = att_key(j, ring, window, ring_n, pos, comp, topk, D, v);
    kp[j] = p;
    kvalid[j] = v;
  }
  for (int i = tid; i < HG * D / 4; i += NT) qs[i / (D / 4)][i % (D / 4)] = ((const float4*)q)[i];
  __syncthreads();
  for (int j0 = 0; j0 < n_chunks * ATT_CHUNK; j0 += NT) {
    const int j = j0 + tid, c = j / ATT_CHUNK;
    if (c < n_chunks) {  // (the same for a 32-lane group)
      const float4* key = (const float4*)kp[j];
      float dot[HG];
#pragma unroll
      for (int i = 0; i < HG; i++) dot[i] = 0.0f;
#pragma unroll 4
      for (int d4 = 0; d4 < D / 4; d4++) {
#pragma clang fp contract(off)
        const float4 kv = key[d4];
#pragma unroll
        for (int i = 0; i < HG; i++) {
          const float4 qv = qs[i][d4];
          dot[i] = dot[i] + qv.x * kv.x;
          dot[i] = dot[i] + qv.y * kv.y;
          dot[i] = dot[i] + qv.z * kv.z;
          dot[i] = dot[i] + qv.w * kv.w;
        }
      }
#pragma unroll
      for (int i = 0; i < HG; i++) {
        const float v = kvalid[j] ? dot[i] * scale : -INFINITY;
        float mx = v;
#pragma unroll
        for (int of = 16; of > 0; of >>= 1) mx = fmaxf(mx, __shfl_xor(mx, of, 32));
        mx = fmaxf(mx, -1e30f);
        const float e = expf(v - mx);
        float sum = e;
#pragma unroll
        for (int of = 16; of > 0; of >>= 1) sum += __shfl_xor(sum, of, 32);
        sc[i][j] = e;
        if (j % ATT_CHUNK == 0) {
          ml[i][c][0] = mx;
          ml[i][c][1] = sum;
        }
      }
    }
  }
  __syncthreads();
  if (!PV) return;
  if (tid < HG) {
    float M = -1e30f;
    for (int c = 0; c < n_chunks; c++) M = fmaxf(M, ml[tid][c][0]);
    float den = expf(sinks[h0 + tid] - M);
    for (int c = 0; c < n_chunks; c++) den += ml[tid][c][1] * expf(ml[tid][c][0] - M);
    for (int c = 0; c < n_chunks; c++) fac[tid][c] = expf(ml[tid][c][0] - M);
    den_s[tid] = den;
  }
  __syncthreads();
  float total[HG][PD];
#pragma unroll
  for (int h = 0; h < HG; h++)
#pragma unroll
    for (int e = 0; e < PD; e++) total[h][e] = 0.0f;
  for (int c = 0; c < n_chunks; c++) {
    const int j0 = c * ATT_CHUNK, n = min(ATT_CHUNK, nk - j0);
    float acc[HG][PD];
#pragma unroll
    for (int h = 0; h < HG; h++)
#pragma unroll
      for (int e = 0; e < PD; e++) acc[h][e] = 0.0f;
    for (int jb = 0; jb < n; jb += VB) {
      float kv[VB][PD];
#pragma unroll
      for (int u = 0; u < VB; u++) {
        const float* kk = kp[j0 + min(jb + u, n - 1)] + tid * PD;
        if constexpr (PD == 4) {
          const float4 t = *(const float4*)kk;
          kv[u][0] = t.x; kv[u][1] = t.y; kv[u][2] = t.z; kv[u][3] = t.w;
        } else {
          const float2 t = *(const float2*)kk;
          kv[u][0] = t.x; kv[u][1] = t.y;
        }
      }
#pragma unroll
      for (int u = 0; u < VB; u++) {
        if (jb + u < n) {  // (a break here keeps the loop from being unrolled)
#pragma unroll
          for (int h = 0; h < HG; h++) {
            const float p = sc[h][j0 + jb + u];
#pragma unroll
            for (int e = 0; e < PD; e++) acc[h][e] = fmaf(p, kv[u][e], acc[h][e]);
          }
        }
      }
    }
#pragma unroll
    for (int h = 0; h < HG; h++)
#pragma unroll
      for (int e = 0; e < PD; e++) total[h][e] += acc[h][e] * fac[h][c];
  }
#pragma unroll
  for (int h = 0; h < HG; h++)
#pragma unroll
    for (int e = 0; e < PD; e++) o[(size_t)h * D + tid * PD + e] = total[h][e] / den_s[h];
}


int main(int argc, char** argv) {
  const int reps = argc > 1 ? atoi(argv[1]) : 20;
  constexpr int M = 256, NH = 64, HD = 512, WIN = 128, K = 512, RING = WIN + 512, NCOMP = 8000, PER = kAttnMaxTok;
  hipStream_t s;
  CHECK(hipStreamCreate(&s));
  auto dfloats = [&](size_t n, uint32_t seed) {
    float* p;
    CHECK(hipMalloc(&p, n * 4));
    fill_floats_kernel<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(p, n, seed);
    return p;
  };
  float* q = dfloats((size_t)M * NH * HD, 1);
  float* ring = dfloats((size_t)RING * HD, 2);
  float* comp = dfloats((size_t)NCOMP * HD, 3);
  float* sinks = dfloats(NH, 4);
  float* o_ref = dfloats((size_t)M * NH * HD, 5);
  float* o_new = dfloats((size_t)M * NH * HD, 6);
  const int max_chunks = (WIN + K) / ATT_CHUNK;
  float* scratch = dfloats((size_t)PER * max_chunks * NH * (HD + 2), 7);
  // every token its own 512 of the compressed rows, no order
  std::vector<int> h_topk((size_t)M * K);
  for (int t = 0; t < M; t++)
    for (int i = 0; i < K; i++) h_topk[(size_t)t * K + i] = (int)(((long)t * 131 + (long)i * 7919) % NCOMP);
  int* d_topk;
  CHECK(hipMalloc(&d_topk, h_topk.size() * 4));
  CHECK(hipMemcpy(d_topk, h_topk.data(), h_topk.size() * 4, hipMemcpyHostToDevice));
  std::vector<const int*> tks(M);
  for (int t = 0; t < M; t++) tks[t] = d_topk + (size_t)t * K;
  const float scale = 0.044f;
  CHECK(hipStreamSynchronize(s));

  auto toks = [&](const std::vector<int>& kk, int t0) {
    AttnToks tk;
    for (int z = 0; z < kAttnMaxTok; z++) {
      tk.K[z] = kk[t0 + z];
      tk.topk[z] = tks[t0 + z];
    }
    return tk;
  };
  using Run = std::function<void(const std::vector<int>& kk, int pos0, float* o)>;
  const Run engine = [&](const std::vector<int>& kk, int pos0, float* o) {
    for (int t0 = 0; t0 < M; t0 += PER)
      k_attn_decode_m(q + (size_t)t0 * NH * HD, PER, NH, HD, ring, WIN, pos0 + t0, comp, kk.data() + t0, tks.data() + t0, sinks, scale,
                      o + (size_t)t0 * NH * HD, scratch, s, RING);
  };
  const Run partial_only = [&](const std::vector<int>& kk, int pos0, float*) {  // (at full counts: max_chunks is the launch's)
    for (int t0 = 0; t0 < M; t0 += PER)
      attn_partial64_kernel<<<dim3(max_chunks, PER), 256, 0, s>>>(q + (size_t)t0 * NH * HD, ring, WIN, RING, pos0 + t0, comp, toks(kk, t0), scale,
                                                                  scratch, scratch + (size_t)PER * max_chunks * NH * HD, max_chunks);
  };
  const Run combine_only = [&](const std::vector<int>& kk, int, float* o) {
    for (int t0 = 0; t0 < M; t0 += PER)
      attn_combine_kernel<<<dim3(NH, PER), 256, 0, s>>>(scratch, scratch + (size_t)PER * max_chunks * NH * HD, WIN, toks(kk, t0), max_chunks, NH, HD,
                                                        sinks, o + (size_t)t0 * NH * HD);
  };
  const Run split = [&](const std::vector<int>& kk, int pos0, float* o) {  // the reference of the comparisons
    const float* part_ml = scratch + (size_t)PER * max_chunks * NH * HD;
    for (int t0 = 0; t0 < M; t0 += PER) {
      const AttnToks tk = toks(kk, t0);
      attn_partial64_kernel<<<dim3(max_chunks, PER), 256, 0, s>>>(q + (size_t)t0 * NH * HD, ring, WIN, RING, pos0 + t0, comp, tk, scale, scratch,
                                                                  scratch + (size_t)PER * max_chunks * NH * HD, max_chunks);
      attn_combine_kernel<<<dim3(NH, PER), 256, 0, s>>>(scratch, part_ml, WIN, tk, max_chunks, NH, HD, sinks, o + (size_t)t0 * NH * HD);
    }
  };
  auto whole = [&](int nt, bool pv) {
    return Run([&, nt, pv](const std::vector<int>& kk, int pos0, float* o) {
      for (int t0 = 0; t0 < M; t0 += PER) {
        const float* qq = q + (size_t)t0 * NH * HD;
        float* oo = o + (size_t)t0 * NH * HD;
        const AttnToks tk = toks(kk, t0);
        const dim3 grid(NH / 8, PER);
        if (nt == 256 && pv) attn_whole_kernel<256, true><<<grid, 256, 0, s>>>(qq, ring, WIN, RING, pos0 + t0, comp, tk, sinks, scale, oo);
        else if (nt == 256) attn_whole_kernel<256, false><<<grid, 256, 0, s>>>(qq, ring, WIN, RING, pos0 + t0, comp, tk, sinks, scale, oo);
        else if (pv) attn_whole_kernel<128, true><<<grid, 128, 0, s>>>(qq, ring, WIN, RING, pos0 + t0, comp, tk, sinks, scale, oo);
        else attn_whole_kernel<128, false><<<grid, 128, 0, s>>>(qq, ring, WIN, RING, pos0 + t0, comp, tk, sinks, scale, oo);
      }
    });
  };
  float* scg = dfloats((size_t)PER * NH * WH_MAXK, 8);
  float* mlg = dfloats((size_t)PER * NH * WH_MAXC * 2, 9);
  CHECK(hipStreamSynchronize(s));
  auto scores = [&](int cb) {
    return Run([&, cb](const std::vector<int>& kk, int pos0, float*) {
      for (int t0 = 0; t0 < M; t0 += PER) {
        const float* qq = q + (size_t)t0 * NH * HD;
        const AttnToks tk = toks(kk, t0);
        int mk = 0;
        for (int z = 0; z < PER; z++) mk = std::max(mk, tk.K[z]);
        const dim3 grid(cdiv(WIN + mk, cb * ATT_CHUNK), PER);
        if (cb == 1) attn_scores_kernel<1><<<grid, 256, 0, s>>>(qq, ring, WIN, RING, pos0 + t0, comp, tk, scale, scg, mlg);
        else if (cb == 2) attn_scores_kernel<2><<<grid, 512, 0, s>>>(qq, ring, WIN, RING, pos0 + t0, comp, tk, scale, scg, mlg);
        else attn_scores_kernel<4><<<grid, 1024, 0, s>>>(qq, ring, WIN, RING, pos0 + t0, comp, tk, scale, scg, mlg);
      }
    });
  };
  // cb 0: P @ V alone, on the scores of the last launch
  auto two = [&](int cb, int ph) {
    return Run([&, cb, ph](const std::vector<int>& kk, int pos0, float* o) {
      for (int t0 = 0; t0 < M; t0 += PER) {
        const float* qq = q + (size_t)t0 * NH * HD;
        float* oo = o + (size_t)t0 * NH * HD;
        const AttnToks tk = toks(kk, t0);
        int mk = 0;
        for (int z = 0; z < PER; z++) mk = std::max(mk, tk.K[z]);
        const dim3 grid(cdiv(WIN + mk, std::max(cb, 1) * ATT_CHUNK), PER);
        if (cb == 1) attn_scores_kernel<1><<<grid, 256, 0, s>>>(qq, ring, WIN, RING, pos0 + t0, comp, tk, scale, scg, mlg);
        else if (cb == 2) attn_scores_kernel<2><<<grid, 512, 0, s>>>(qq, ring, WIN, RING, pos0 + t0, comp, tk, scale, scg, mlg);
        else if (cb == 4) attn_scores_kernel<4><<<grid, 1024, 0, s>>>(qq, ring, WIN, RING, pos0 + t0, comp, tk, scale, scg, mlg);
        if (ph == 16) attn_pv_kernel<16><<<dim3(NH / 32, PER), 256, 0, s>>>(ring, WIN, RING, pos0 + t0, comp, tk, sinks, scg, mlg, oo);
        else if (ph == 8) attn_pv_kernel<8><<<dim3(NH / 16, PER), 256, 0, s>>>(ring, WIN, RING, pos0 + t0, comp, tk, sinks, scg, mlg, oo);
        else attn_pv_kernel<4><<<dim3(NH / 8, PER), 256, 0, s>>>(ring, WIN, RING, pos0 + t0, comp, tk, sinks, scg, mlg, oo);
      }
    });
  };
  const std::vector<int> k_full(M, K), k_none(M, 0);
  std::vector<int> k_mixed(M);
  for (int t = 0; t < M; t++) k_mixed[t] = (t * 37) % (K + 1);

  hipEvent_t e0, e1;
  CHECK(hipEventCreate(&e0));
  CHECK(hipEventCreate(&e1));
  auto time = [&](const char* name, const Run& f, const std::vector<int>& kk) {
    f(kk, 6000, o_new);  // warm
    CHECK(hipStreamSynchronize(s));
    CHECK(hipEventRecord(e0, s));
    for (int r = 0; r < reps; r++) f(kk, 6000, o_new);
    CHECK(hipEventRecord(e1, s));
    CHECK(hipEventSynchronize(e1));
    float ms;
    CHECK(hipEventElapsedTime(&ms, e0, e1));
    printf("%-72s %7.2f ms a unit of 256  %6.1f us a token\n", name, ms / reps, ms * 1000 / reps / M);
    fflush(stdout);
  };
  std::vector<float> a((size_t)M * NH * HD), b(a.size());
  auto same = [&](const char* name, const Run& f) {
    struct Case { const char* what; const std::vector<int>* kk; int pos0; };
    const Case cases[] = {{"640 keys", &k_full, 6000}, {"window only", &k_none, 6000}, {"mixed counts, positions from 40", &k_mixed, 40}};
    for (const Case& c : cases) {
      split(*c.kk, c.pos0, o_ref);
      f(*c.kk, c.pos0, o_new);
      CHECK(hipStreamSynchronize(s));
      CHECK(hipMemcpy(a.data(), o_ref, a.size() * 4, hipMemcpyDeviceToHost));
      CHECK(hipMemcpy(b.data(), o_new, b.size() * 4, hipMemcpyDeviceToHost));
      size_t diff = 0;
      for (size_t i = 0; i < a.size(); i++) diff += memcmp(&a[i], &b[i], 4) != 0;
      printf("  %-40s %-34s %zu of %zu outputs differ from the split kernels'\n", name, c.what, diff, a.size());
    }
    fflush(stdout);
  };
  for (int round = 0; round < 2; round++) {
    printf("# round %d\n", round);
    time("the engine: 640 keys", engine, k_full);
    time("the engine: window only (128 keys)", engine, k_none);
    time("the split kernels (steps 227-228): 640 keys", split, k_full);
    time("  window only", split, k_none);
    time("  the partial kernel alone, 640 keys", partial_only, k_full);
    time("  the combine kernel alone, 640 keys", combine_only, k_full);
    time("a token and 8 heads a block, 256 threads: 640 keys", whole(256, true), k_full);
    time("  window only", whole(256, true), k_none);
    time("  scores and softmax only, 640 keys", whole(256, false), k_full);
    time("a token and 8 heads a block, 128 threads: 640 keys", whole(128, true), k_full);
    time("  window only", whole(128, true), k_none);
    time("  scores and softmax only, 640 keys", whole(128, false), k_full);
    time("scores to scratch, a chunk a block (256 threads): 640 keys", scores(1), k_full);
    time("scores to scratch, 2 chunks a block (512 threads)", scores(2), k_full);
    time("scores to scratch, 4 chunks a block (1024 threads)", scores(4), k_full);
    time("P @ V and merge alone, a thread 16 heads (2 blocks a token)", two(0, 16), k_full);
    time("P @ V and merge alone, a thread 8 heads (4 blocks a token)", two(0, 8), k_full);
    time("P @ V and merge alone, a thread 4 heads (8 blocks a token)", two(0, 4), k_full);
    for (int cb : {1, 2, 4})
      for (int ph : {16, 8, 4}) {
        char name[96];
        snprintf(name, sizeof name, "both: %d chunk(s) a block, a thread %d heads: 640 keys", cb, ph);
        time(name, two(cb, ph), k_full);
        snprintf(name, sizeof name, "  window only");
        time(name, two(cb, ph), k_none);
      }
  }
  for (int cb : {1, 2, 4})
    for (int ph : {16, 8, 4}) {
      char name[96];
      snprintf(name, sizeof name, "%d chunk(s) a block, a thread %d heads", cb, ph);
      same(name, two(cb, ph));
    }
  same("the engine", engine);
  same("8 heads a block, 256 threads", whole(256, true));
  same("8 heads a block, 128 threads", whole(128, true));
  return 0;
}
