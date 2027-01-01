// A die's routed experts (fp4_moe_canon_rows) for 1 to 256 tokens of 6 experts each (step 409): us a call and a hash of the rows. Random weights, no model
//   git show a81edf2:ds-completion/src/fp4_moe.hip > DIR/before.hip    (before step 409; for the present kernels -DKERNELS='"src/fp4_moe.hip"' -I.)
//   /opt/rocm-6.3.4/bin/hipcc -O3 -std=c++17 --offload-arch=gfx906 -Isrc -DKERNELS='"DIR/before.hip"' -o DIR/experts results/small-kernels/experts.cpp && DIR/experts
// Columns: tokens, (token, expert) pairs on the die, us (the best of 4 means), hash
#include KERNELS  // one translation unit: its kernels and helpers are not declared outside it

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <random>
#include <vector>

__global__ void fill_bytes_kernel(uint8_t* x, size_t n, uint32_t seed, int lo, int span) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint32_t h = (uint32_t)i * 2654435761u ^ (uint32_t)(i >> 32) * 40503u ^ seed;
  h ^= h >> 13; h *= 0x5bd1e995; h ^= h >> 15;
  x[i] = (uint8_t)(lo + (h >> 8) % (uint32_t)span);
}
__global__ void fill_floats_kernel(float* x, size_t n, uint32_t seed) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint32_t h = (uint32_t)i * 2654435761u ^ seed;
  h ^= h >> 13; h *= 0x5bd1e995; h ^= h >> 15;
  x[i] = (h & 0xFFFF) / 32768.0f - 1.0f;
}

// ---- an expert with a group of its tokens per block

constexpr int kTBMax = 8;
// group g: expert[g] (a slot of the matrices) with n[g] <= TB of its pairs; pair u of it is token
// tok[g * kTBMax + u], entry tj = token * k + j of the per-token layouts, output row `row`
struct Groups { const int *expert, *n, *tok, *tj, *row; };

template <int TB>
__global__ void __launch_bounds__(256) gate_up_tokens_kernel(GpuMatrix gate, GpuMatrix up, Groups g, CanonActDev x,
                                                             float* __restrict__ gu) {
  const int grp = blockIdx.z, n = g.n[grp], e = g.expert[grp];
  const GpuMatrix& m = blockIdx.y ? up : gate;
  const int N = m.N, nb = m.K / 32, lane = threadIdx.x & 63, l = lane % 16;
  const int row = ((blockIdx.x * 4 + (threadIdx.x >> 6)) * 4 + lane / 16) * kCanonR;
  const int r = row < N ? row : N - kCanonR;
  size_t off[TB];
#pragma unroll
  for (int u = 0; u < TB; u++) off[u] = u < n ? (size_t)g.tok[grp * kTBMax + u] * m.K : 0;
  float v[kCanonR][TB];
  canon_rows<kCanonR, TB>(m.codes + (size_t)e * m.codes_stride + (size_t)r * (m.K / 2),
                                 m.scales + (size_t)e * m.scales_stride + (size_t)r * nb, nb, x, off, n, l, v);
  if (row < N && l == 0)
#pragma unroll
    for (int u = 0; u < TB; u++)
      if (u < n) {
        float* y = gu + ((size_t)g.tj[grp * kTBMax + u] * 2 + blockIdx.y) * N + row;
        for (int i = 0; i < kCanonR; i++) y[i] = v[i][u];
      }
}

template <int TB>
__global__ void __launch_bounds__(256) down_tokens_kernel(GpuMatrix down, Groups g, CanonActDev a, float* __restrict__ rows) {
  const int grp = blockIdx.y, n = g.n[grp], e = g.expert[grp];
  const int N = down.N, F = down.K, nb = F / 32, lane = threadIdx.x & 63, l = lane % 16;
  const int row = ((blockIdx.x * 4 + (threadIdx.x >> 6)) * 4 + lane / 16) * kCanonR;
  const int r = row < N ? row : N - kCanonR;
  size_t off[TB];
#pragma unroll
  for (int u = 0; u < TB; u++) off[u] = u < n ? (size_t)g.tj[grp * kTBMax + u] * F : 0;
  float v[kCanonR][TB];
  canon_rows<kCanonR, TB>(down.codes + (size_t)e * down.codes_stride + (size_t)r * (F / 2),
                                 down.scales + (size_t)e * down.scales_stride + (size_t)r * nb, nb, a, off, n, l, v);
  if (row < N && l == 0)
#pragma unroll
    for (int u = 0; u < TB; u++)
      if (u < n) {
        float* y = rows + (size_t)g.row[grp * kTBMax + u] * N + row;
        for (int i = 0; i < kCanonR; i++) y[i] = v[i][u];
      }
}

template <class T>
static T* dalloc(size_t n) {
  void* p;
  CHECK(hipMalloc(&p, n * sizeof(T)));
  return (T*)p;
}
template <class T>
static T* dput(const std::vector<T>& v) {
  T* p = dalloc<T>(std::max<size_t>(v.size(), 1));
  if (!v.empty()) CHECK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
  return p;
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  
  constexpr int E = 5120, F = 2304, NE = 128, NX = 384, M = 256, K = 6, ST = 8;
  const float limit = 10.0f;
  hipStream_t s;
  CHECK(hipStreamCreate(&s));

  GpuExperts ex;
  auto matrix = [&](int N, int Kc, uint32_t seed) {
    GpuMatrix m;
    m.N = N;
    m.K = Kc;
    const size_t blocks = (size_t)N * Kc / 32;
    m.codes_stride = blocks * 16;
    m.scales_stride = blocks;
    m.codes = dalloc<uint8_t>(blocks * 16 * NE);
    m.scales = dalloc<uint8_t>(blocks * NE);
    fill_bytes_kernel<<<(unsigned)((blocks * 16 * NE + 255) / 256), 256, 0, s>>>(m.codes, blocks * 16 * NE, seed, 0, 256);
    fill_bytes_kernel<<<(unsigned)((blocks * NE + 255) / 256), 256, 0, s>>>(m.scales, blocks * NE, seed + 1, 116, 8);
    return m;
  };
  ex.gate = matrix(F, E, 11);
  ex.up = matrix(F, E, 21);
  ex.down = matrix(E, F, 31);
  float* x = dalloc<float>((size_t)M * E);
  fill_floats_kernel<<<(M * E + 255) / 256, 256, 0, s>>>(x, (size_t)M * E, 5);
  CHECK(hipStreamSynchronize(s));

  const size_t mk = (size_t)M * K;
  float* rows_ref = dalloc<float>(mk * E);
  void* scratch = dalloc<char>(fp4_moe_canon_rows_scratch_bytes(E, F, K, M));

  auto ms_of = [&](const std::function<void()>& f) {
    CHECK(hipStreamSynchronize(s));
    const auto t0 = std::chrono::steady_clock::now();
    f();
    CHECK(hipStreamSynchronize(s));
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };
  hipEvent_t e0, e1; CHECK(hipEventCreate(&e0)); CHECK(hipEventCreate(&e1));
  std::vector<float> h;
  for (int MM : {1, 2, 4, 6, 16, 64, 256}) for (int hold : {1, 3}) {  // the die holds every expert of 128, or a third of 384
    std::mt19937 rng(7 + MM * 10 + hold);
    const int nx = 128 * hold;
    std::vector<double> p(nx); for (int e = 0; e < nx; e++) p[e] = 1.0 / (e + 12);
    std::discrete_distribution<int> pick(p.begin(), p.end()); std::uniform_real_distribution<float> uw(0.05f, 0.6f);
    std::vector<int> ids((size_t)M * ST, 0), count((size_t)M * ST, 0); std::vector<float> w((size_t)M * ST, 0.0f);
    int pairs = 0;
    for (int t = 0; t < MM; t++) {
      std::vector<int> got; while ((int)got.size() < K) { const int e = pick(rng); if (std::find(got.begin(), got.end(), e) == got.end()) got.push_back(e); }
      int c = 0; for (int e : got) if (e % hold == 0) { ids[(size_t)t * ST + c] = e / hold; w[(size_t)t * ST + c] = uw(rng); c++; }
      count[(size_t)t * ST] = c; pairs += c;
    }
    const ExpertSel sel{dput(ids), dput(w), dput(count), ST};
    auto run = [&] { fp4_moe_canon_rows(ex, x, sel, K, MM, limit, rows_ref, scratch, s); };
    run(); CHECK(hipStreamSynchronize(s));
    h.resize((size_t)pairs * E); CHECK(hipMemcpy(h.data(), rows_ref, h.size() * 4, hipMemcpyDeviceToHost));
    uint64_t x64 = 1469598103934665603ull; for (float f : h) { uint32_t u; memcpy(&u, &f, 4); x64 = (x64 ^ u) * 1099511628211ull; }
    const int n = MM > 64 ? 8 : MM > 8 ? 30 : 150; float best = 1e9f;
    for (int r = 0; r < 4; r++) { CHECK(hipEventRecord(e0, s)); for (int i = 0; i < n; i++) run(); CHECK(hipEventRecord(e1, s)); CHECK(hipEventSynchronize(e1)); float ms; CHECK(hipEventElapsedTime(&ms, e0, e1)); best = std::min(best, ms * 1000 / n); }
    printf("%d\t%d\t%.2f\t%016lx\n", MM, pairs, best, x64);
  }
}
