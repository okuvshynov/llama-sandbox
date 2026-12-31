// The router's top-k, variants of it, and the dispatch after it: warm, and as in the engine, with code and data out of the caches (issue 286)
//   /opt/rocm-6.3.4/bin/hipcc -O3 -std=c++17 --offload-arch=gfx906 -Isrc -DKERNELS='"DIR/before.hip"' -o DIR/router results/router/router.cpp && DIR/router
// us per launch: a chain of launches, less the same chain without the kernel. "warm": the kernel again and again. "cold": before each, 16 MB are read (the
// L2 is emptied) and 32 KB of other code run (the instruction cache is). The variants' results are compared with the present kernel's.
#ifndef KERNELS
#define KERNELS "../../src/kernels.hip"
#endif
#include KERNELS  // "now" is the kernel of this file: before step 403, git show 93630ec:ds-completion/src/kernels.hip
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>
#define CHECK(x) do { if ((x) != hipSuccess) { fprintf(stderr, "HIP error, line %d\n", __LINE__); exit(1); } } while (0)

__global__ void evict(int* out) {
  int a = threadIdx.x;
  asm volatile(".rept 64\n s_sleep 1\n .endr\n .rept 4096\n v_add3_u32 %0, %0, %0, %0\n .endr" : "+v"(a));
  if (a == 0x7fffffff) out[0] = a;
}
__global__ void read16(const int* d, int* out) {
  const int n = 16 << 20 >> 2, me = blockIdx.x * blockDim.x + threadIdx.x, all = gridDim.x * blockDim.x;
  int sum = 0;
  for (int i = me * 16; i < n; i += all * 16) sum += d[i];
  if (sum == 0x7fffffff) out[0] = sum;
}

// V 1: the K rounds are a loop. V 2: and the winner's score is read from its lane at the round's end, not carried through the exchange
template <int K, int PER, int V>
__global__ void router_v(const float* logits, const float* bias, int n, bool norm, float route_scale, int* ids, float* w, int id_stride) {
  logits += (size_t)blockIdx.x * n;
  ids += (size_t)blockIdx.x * id_stride;
  w += (size_t)blockIdx.x * id_stride;
  const int lane = threadIdx.x;
  float sc[PER], sel[PER];
#pragma unroll
  for (int i = 0; i < PER; i++) {
    const int e = lane + 64 * i;
    const float x = e < n ? logits[e] : 0.0f;
    sc[i] = sqrtf(x > 20.0f ? x : log1pf(expf(x)));
    sel[i] = e < n ? sc[i] + bias[e] : -INFINITY;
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
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) {
      const float ob = __shfl_xor(best, o, 64);
      const int oi = __shfl_xor(bi, o, 64);
      const bool other = ob > best || (ob == best && oi < bi);
      if (V == 1) { const float os = __shfl_xor(bsc, o, 64); if (other) bsc = os; }
      if (other) { best = ob; bi = oi; }
    }
    if (V == 2) bsc = __shfl(bsc, bi & 63, 64);
#pragma unroll
    for (int i = 0; i < PER; i++)
      if (lane + 64 * i == bi) sel[i] = -INFINITY;
    if (lane == r) { my_id = bi; my_w = bsc; }
    total += bsc;
  }
  if (lane < K) {
    float v = my_w;
    if (norm && K > 1) v /= total + 1e-20f;
    ids[lane] = my_id;
    w[lane] = v * route_scale;
  }
}

// V 1's rounds, and the softplus in a loop too: the values go round through the registers, so every index is a constant. FUSED: the dispatch at its end, a
// lane per pick: its table entry, its place, how many picks before it go there
template <int K, int PER, bool FUSED>
__global__ void router_small(const float* logits, const float* bias, int n, bool norm, float route_scale, int* ids, float* w, int id_stride, const int* table,
                             int n_dies, MoeList* lists, int* where) {
  logits += (size_t)blockIdx.x * n;
  ids += (size_t)blockIdx.x * id_stride;
  w += (size_t)blockIdx.x * id_stride;
  const int lane = threadIdx.x;
  float sc[PER], sel[PER];
#pragma unroll
  for (int i = 0; i < PER; i++) {
    const int e = lane + 64 * i;
    sc[i] = e < n ? logits[e] : 0.0f;
    sel[i] = e < n ? bias[e] : -INFINITY;
  }
#pragma clang loop unroll(disable)
  for (int i = 0; i < PER; i++) {
    const float x = sc[0], v = sqrtf(x > 20.0f ? x : log1pf(expf(x))), b = sel[0] + v;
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
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) {
      const float ob = __shfl_xor(best, o, 64), os = __shfl_xor(bsc, o, 64);
      const int oi = __shfl_xor(bi, o, 64);
      if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; bsc = os; }
    }
#pragma unroll
    for (int i = 0; i < PER; i++)
      if (lane + 64 * i == bi) sel[i] = -INFINITY;
    if (lane == r) { my_id = bi; my_w = bsc; }
    total += bsc;
  }
  float v = my_w;
  if (norm && K > 1) v /= total + 1e-20f;
  v *= route_scale;
  if (lane < K) ids[lane] = my_id, w[lane] = v;
  if (!FUSED) return;
  const int entry = lane < K && table ? table[my_id] : kOnCpu, place = on_die(entry) ? entry_die(entry) : n_dies;
  int before = 0, count = 0;
#pragma clang loop unroll(disable)
  for (int r = 0; r < K; r++) {
    const int o = __shfl(place, r, 64);
    before += r < lane && o == place;
    count += o == lane;
  }
  lists += (size_t)blockIdx.x * kMoeListStride;
  if (lane < K) {
    lists[place].ids[before] = on_die(entry) ? entry_slot(entry) : my_id;
    lists[place].w[before] = v;
    where[blockIdx.x * kMoeIdStride + lane] = place << 8 | before;
  }
  if (lane <= n_dies) lists[lane].count = count;
}

// the dispatch, its loads together (the ids and weights, then the table's entries) and its counts in a register, 8 bits a place
template <int K>
__global__ void dispatch_v(const int* ids, const float* w, const int* table, int n_dies, MoeList* lists, int* where) {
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

int main() {
  CHECK(hipSetDevice(0));
  hipStream_t s;
  CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
  const int n = 384, T = 4096, ST = kMoeIdStride;
  std::mt19937 g(7);
  std::normal_distribution<float> nd(0, 3);
  std::vector<float> lg(n * T), bias(n);
  for (auto& x : lg) x = nd(g);
  for (int t = 0; t < T; t += 3) for (int e = 0; e < n; e += 5) lg[t * n + e] = lg[t * n];  // ties
  for (auto& x : bias) x = (int)(nd(g) * 4) * 0.01f;
  float *L, *B, *W; int *I, *data, *out, *table, *where; MoeList* lists;
  CHECK(hipMalloc(&L, lg.size() * 4)); CHECK(hipMalloc(&B, n * 4)); CHECK(hipMalloc(&W, T * ST * 4)); CHECK(hipMalloc(&I, T * ST * 4));
  CHECK(hipMalloc(&data, 16 << 20)); CHECK(hipMalloc(&out, 64)); CHECK(hipMemset(data, 0, 16 << 20));
  CHECK(hipMalloc(&table, n * 4)); CHECK(hipMalloc(&where, T * 64)); CHECK(hipMalloc(&lists, 64 * kMoeListStride * sizeof(MoeList)));
  std::vector<int> tb(n);
  for (int e = 0; e < n; e++) tb[e] = e % 9 == 0 ? kOnCpu : table_entry(e % 4, e);
  CHECK(hipMemcpy(table, tb.data(), n * 4, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(L, lg.data(), lg.size() * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(B, bias.data(), n * 4, hipMemcpyHostToDevice));
  auto run = [&](int v, int M) {
    if (v == 0) router_kernel<6, 6><<<M, 64, 0, s>>>(L, B, n, true, 1.5f, I, W, ST);
    if (v == 1) router_v<6, 6, 1><<<M, 64, 0, s>>>(L, B, n, true, 1.5f, I, W, ST);
    if (v == 2) router_v<6, 6, 2><<<M, 64, 0, s>>>(L, B, n, true, 1.5f, I, W, ST);
    if (v == 3) k_moe_dispatch(I, W, 6, table, 4, lists, M, s, where);
    if (v == 5) router_small<6, 6, false><<<M, 64, 0, s>>>(L, B, n, true, 1.5f, I, W, ST, nullptr, 4, nullptr, nullptr);
    if (v == 6) router_small<6, 6, true><<<M, 64, 0, s>>>(L, B, n, true, 1.5f, I, W, ST, table, 4, lists, where);
    if (v == 4) dispatch_v<6><<<1, M, 0, s>>>(I, W, table, 4, lists, where);
  };
  std::vector<int> i0, i1(T * ST); std::vector<float> w0, w1(T * ST);
  for (int v : {0, 1, 2, 5}) {
    CHECK(hipMemset(I, 0, T * ST * 4)); CHECK(hipMemset(W, 0, T * ST * 4));
    run(v, T);
    CHECK(hipStreamSynchronize(s));
    CHECK(hipMemcpy(i1.data(), I, T * ST * 4, hipMemcpyDeviceToHost)); CHECK(hipMemcpy(w1.data(), W, T * ST * 4, hipMemcpyDeviceToHost));
    if (!v) i0 = i1, w0 = w1;
    else printf("variant %d: %s\n", v, i0 == i1 && !memcmp(w0.data(), w1.data(), w0.size() * 4) ? "the same ids and weights, 4096 tokens" : "OTHER RESULTS");
  }
  const size_t nl = 64 * kMoeListStride * sizeof(MoeList);
  std::vector<char> l0(nl), l1(nl), q0(64 * kMoeIdStride * 4), q1(q0.size());
  for (int v : {3, 4, 6}) {
    CHECK(hipMemset(lists, 0, nl)); CHECK(hipMemset(where, 0, q0.size()));
    if (v < 6) run(0, 64);
    run(v, 64);
    CHECK(hipStreamSynchronize(s));
    CHECK(hipMemcpy(v == 3 ? l0.data() : l1.data(), lists, nl, hipMemcpyDeviceToHost)); CHECK(hipMemcpy(v == 3 ? q0.data() : q1.data(), where, q0.size(), hipMemcpyDeviceToHost));
    if (v > 3) printf("lists, variant %d: %s\n", v, l0 == l1 && q0 == q1 ? "the same, 64 tokens" : "OTHER RESULTS");
  }
  const char* name[] = {"router now", "router, loop", "router, loop, score at the end", "dispatch now", "dispatch, loads together", "router, two loops", "router, two loops, with the dispatch"};
  printf("tokens\tkernel\twarm_us\tcold_us\n");
  for (int M : {1, 3, 6}) for (int v = 0; v < 7; v++) {
    std::vector<double> warm, cold;
    for (int rep = 0; rep < 9; rep++) {
      auto chain = [&](bool c, bool k) {
        const int N = c ? 200 : 500;
        const auto t = std::chrono::steady_clock::now();
        for (int i = 0; i < N; i++) {
          if (c) { read16<<<256, 256, 0, s>>>(data, out); evict<<<256, 256, 0, s>>>(out); }
          if (k) run(v, M);
        }
        CHECK(hipStreamSynchronize(s));
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / N;
      };
      chain(true, true);
      warm.push_back(chain(false, true)), cold.push_back(chain(true, true) - chain(true, false));
    }
    std::sort(warm.begin(), warm.end()), std::sort(cold.begin(), cold.end());
    printf("%d\t%s\t%.1f\t%.1f\n", M, name[v], warm[4], cold[4]);
  }
}
