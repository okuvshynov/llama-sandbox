// The small kernels of die 0 whose time does not grow with the tokens, and variants of them: bits, then us per launch warm and cold (issue 286)
//   git show 1222a0c:ds-completion/src/kernels.hip > DIR/before.hip    ("now": the kernels before step 406)
//   /opt/rocm-6.3.4/bin/hipcc -O3 -std=c++17 --offload-arch=gfx906 -Isrc -DKERNELS='"DIR/before.hip"' -o DIR/small results/small-kernels/small.cpp && DIR/small
// "warm", "cold": as in results/router/router.cpp (a chain of launches, less the same chain without the kernel; cold: the L2 and the instruction cache are emptied before each)
#ifndef KERNELS
#define KERNELS "../../src/kernels.hip"
#endif
#include KERNELS  // "now" is the kernel of this file
#include <chrono>
#include <cstdio>
#include <functional>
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

// B loads issued together, then used in the order of the loop they replace
template <int B> __device__ inline void load_n(const float* p, int i, int step, int n, float (&v)[B]) {
#pragma unroll
  for (int b = 0; b < B; b++) v[b] = p[min(i + b * step, n - 1)];
#pragma unroll
  for (int b = 0; b < B; b++) if (i + b * step >= n) v[b] = 0.0f;
}
template <int CTRL> __device__ inline float dpp(float v) {
  return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), CTRL, 0xf, 0xf, true));
}
// the compiler's division without the scaling for very large and very small operands: the same bits for operands in the normal range
__device__ inline float div_mid(float n, float d) {
  float r = __builtin_amdgcn_rcpf(d);
  r = fmaf(fmaf(-d, r, 1.0f), r, r);
  float q = n * r;
  q = fmaf(fmaf(-d, q, n), r, q);
  return fmaf(fmaf(-d, q, n), r, q);
}

// V: 1 the loads together, 2 and the exchanges between lanes by DPP, 3 and div_mid, 4 and the rounds end when one changes nothing
template <int V>
__global__ void split_v(const float* h, int n_flat, const float* mixes, const float* scale, const float* base, float norm_eps, float hc_eps, int iters,
                        float* pre, float* post, float* comb) {
  constexpr int HC = 4;
  h += (size_t)blockIdx.x * n_flat;
  mixes += blockIdx.x * (2 + HC) * HC;
  pre += blockIdx.x * HC;
  post += blockIdx.x * HC;
  comb += blockIdx.x * HC * HC;
  float ss = 0;
  for (int i = threadIdx.x; i < n_flat; i += 10 * blockDim.x) {
    float v[10];
    load_n(h, i, blockDim.x, n_flat, v);
#pragma unroll
    for (int b = 0; b < 10; b++) ss += v[b] * v[b];
  }
  const float r = rsqrtf(block_sum(ss) / n_flat + norm_eps);
  const int t = threadIdx.x;
  if (t >= 64) return;
  if (t < HC) pre[t] = sigmoidf(mixes[t] * r * scale[0] + base[t]) + hc_eps;
  else if (t < 2 * HC) post[t - HC] = 2.0f * sigmoidf(mixes[t] * r * scale[1] + base[t]);
  const int e = t & 15;
  float c = mixes[2 * HC + e] * r * scale[2] + base[2 * HC + e];
  const bool b4 = t & 4;
  auto x1 = [&](float v) { return V >= 2 ? dpp<0xB1>(v) : __shfl_xor(v, 1, 64); };
  auto x2 = [&](float v) { return V >= 2 ? dpp<0x4E>(v) : __shfl_xor(v, 2, 64); };
  auto x4 = [&](float v) { if (V < 2) return __shfl_xor(v, 4, 64); const float a = dpp<0x124>(v), b = dpp<0x12C>(v); return b4 ? a : b; };
  auto x8 = [&](float v) { return V >= 2 ? dpp<0x128>(v) : __shfl_xor(v, 8, 64); };
  auto row_sum = [&](float v) { v += x1(v); v += x2(v); return v; };
  auto col_sum = [&](float v) { v += x4(v); v += x8(v); return v; };
  auto div = [](float n, float d) { return V >= 3 ? div_mid(n, d) : n / d; };
  float mx = fmaxf(c, x1(c));
  mx = fmaxf(mx, x2(mx));
  c = expf(c - mx);
  c = c / row_sum(c) + hc_eps;
  c = div(c, col_sum(c) + hc_eps);
#pragma clang loop unroll(disable)
  for (int it = 1; it < iters; it++) {
    const float was = c;
    c = div(c, row_sum(c) + hc_eps);
    c = div(c, col_sum(c) + hc_eps);
    if (V >= 4 && __ballot(c != was) == 0) break;
  }
  if (t < 16) comb[e] = c;
}

// the element's loads together and the mixed values in registers, not in shared memory (n a multiple of 1024, up to 8 a thread)
template <int PER>
__global__ void pre_v(const float* h, const float* pre, int pre_stride, const float* w, int n, float eps, float* x, bool norm) {
  h += (size_t)blockIdx.x * 4 * n;
  pre += blockIdx.x * pre_stride;
  x += (size_t)blockIdx.x * n;
  const int t = threadIdx.x;
  float p[4], a[PER][4], g[PER], v[PER], ss = 0;
#pragma unroll
  for (int j = 0; j < 4; j++) p[j] = pre[j];
#pragma unroll
  for (int i = 0; i < PER; i++) {
#pragma unroll
    for (int j = 0; j < 4; j++) a[i][j] = h[(size_t)j * n + t + i * 1024];
    g[i] = w ? w[t + i * 1024] : 1.0f;
  }
#pragma unroll
  for (int i = 0; i < PER; i++) {
    v[i] = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) v[i] += p[j] * a[i][j];
    ss = fmaf(v[i], v[i], ss);  // written out: with ss = 0 known, the compiler may fuse the first two terms the other way round
  }
  const float r = norm ? rsqrtf(block_sum(ss) / n + eps) : 1.0f;
#pragma unroll
  for (int i = 0; i < PER; i++) x[t + i * 1024] = v[i] * r * g[i];
}

// hc_split and the hc_pre_norm after it in one launch: both read the whole stream, thread by thread the same elements. F4: the split's inputs are read
// before the sum, not after it. hpre: the mix of the sublayer before (4 a token); w: the norm's weights
template <bool F4>
__global__ void split_pre_v(const float* h, int n, const float* mixes, const float* scale, const float* base, const float* hpre, const float* w, float norm_eps,
                            float hc_eps, int iters, float* pre, float* post, float* comb, float* x) {
  constexpr int HC = 4, PER = 5;
  const int t = threadIdx.x, e = t & 15, b = blockIdx.x;
  h += (size_t)b * 4 * n, x += (size_t)b * n;
  mixes += b * 24, hpre += b * 4, pre += b * 4, post += b * 4, comb += b * 16;
  float a[4][PER], g[PER], p[4], v[PER], s0 = 0, s1 = 0, mp = 0, bp = 0, mc = 0, bc = 0, sp = 0, sc = 0;
#pragma unroll
  for (int j = 0; j < 4; j++)
#pragma unroll
    for (int i = 0; i < PER; i++) a[j][i] = h[(size_t)j * n + t + i * 1024];
#pragma unroll
  for (int i = 0; i < PER; i++) g[i] = w[t + i * 1024];
#pragma unroll
  for (int j = 0; j < 4; j++) p[j] = hpre[j];
  auto inputs = [&] { mp = mixes[t & 7], bp = base[t & 7], mc = mixes[8 + e], bc = base[8 + e], sp = scale[(t >> 2) & 1], sc = scale[2]; };
  if (F4 && t < 64) inputs();
#pragma unroll
  for (int j = 0; j < 4; j++)
#pragma unroll
    for (int i = 0; i < PER; i++) s0 = fmaf(a[j][i], a[j][i], s0);
#pragma unroll
  for (int i = 0; i < PER; i++) {
    v[i] = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) v[i] += p[j] * a[j][i];
    s1 = fmaf(v[i], v[i], s1);
  }
  const float r = rsqrtf(block_sum(s0) / (4 * n) + norm_eps), rx = rsqrtf(block_sum(s1) / n + norm_eps);
#pragma unroll
  for (int i = 0; i < PER; i++) x[t + i * 1024] = v[i] * rx * g[i];
  if (t >= 64) return;
  if (!F4) inputs();
  const float sg = sigmoidf(mp * r * sp + bp);
  if (t < HC) pre[t] = sg + hc_eps;
  else if (t < 2 * HC) post[t - HC] = 2.0f * sg;
  float c = mc * r * sc + bc;
  auto x4 = [&](float u) { const float y = dpp<0x124>(u), z = dpp<0x12C>(u); return t & 4 ? y : z; };
  auto row_sum = [&](float u) { u += dpp<0xB1>(u); u += dpp<0x4E>(u); return u; };
  auto col_sum = [&](float u) { u += x4(u); u += dpp<0x128>(u); return u; };
  float mx = fmaxf(c, dpp<0xB1>(c));
  mx = fmaxf(mx, dpp<0x4E>(mx));
  c = expf(c - mx);
  c = c / row_sum(c) + hc_eps;
  c = c / (col_sum(c) + hc_eps);
#pragma clang loop unroll(disable)
  for (int it = 1; it < iters; it++) {
    c = c / (row_sum(c) + hc_eps);
    c = c / (col_sum(c) + hc_eps);
  }
  if (t < 16) comb[e] = c;
}

template <int B>
__global__ void sum_v(const float* partial, int N, int splits, float* y) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y;
  if (n >= N) return;
  partial += (size_t)m * splits * N + n;
  float v = 0;
  for (int s = 0; s < splits; s += B) {
    float a[B];
#pragma unroll
    for (int b = 0; b < B; b++) a[b] = partial[(size_t)min(s + b, splits - 1) * N];
#pragma unroll
    for (int b = 0; b < B; b++) if (s + b < splits) v += a[b];
  }
  y[(size_t)m * N + n] = v;
}

template <int B>
__global__ void rms_v(const float* x, const float* w, float* y, int n, float eps) {
  const float* xr = x + (size_t)blockIdx.x * n;
  float* yr = y + (size_t)blockIdx.x * n;
  float ss = 0;
  for (int i = threadIdx.x; i < n; i += B * blockDim.x) {
    float v[B];
    load_n(xr, i, blockDim.x, n, v);
#pragma unroll
    for (int b = 0; b < B; b++) ss += v[b] * v[b];
  }
  const float r = rsqrtf(block_sum(ss) / n + eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * (w ? w[i] : 1.0f);
}
__global__ void nothing() {}

int main(int argc, char** argv) {  // an argument: the bits only, that many times
  CHECK(hipSetDevice(0));
  hipStream_t s;
  CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
  const int E = 5120, F = 4 * E, T = 512, SP = 27;
  std::mt19937 g(7);
  std::normal_distribution<float> nd(0, 1);
  auto up = [&](size_t n, auto f) { std::vector<float> v(n); for (size_t i = 0; i < n; i++) v[i] = f(i); float* p; CHECK(hipMalloc(&p, n * 4)); CHECK(hipMemcpy(p, v.data(), n * 4, hipMemcpyHostToDevice)); return p; };
  // a token's mixes of its own spread, 0.01 to 30: nearly even matrices and nearly permutations
  const float *h = up((size_t)T * F, [&](size_t i) { return nd(g) * (1 + i / F % 7); }), *mix = up(T * 24, [&](size_t i) { return nd(g) * 4 * 0.01f * powf(3000, (float)(i / 24 % 97) / 96); });
  const float *scale = up(3, [&](size_t) { return 1.0f; }), *base = up(24, [&](size_t) { return nd(g); }), *w = up(E, [&](size_t) { return nd(g); });
  const float *pre = up(T * 4, [&](size_t) { return fabsf(nd(g)); }), *part = up((size_t)T * SP * 512, [&](size_t) { return nd(g); });
  float* out; int *data, *sink;
  const size_t on = (size_t)T * (E + 24);
  float* scratch;
  CHECK(hipMalloc(&scratch, 64 << 20));
  CHECK(hipMalloc(&out, on * 4)); CHECK(hipMalloc(&data, 16 << 20)); CHECK(hipMalloc(&sink, 64)); CHECK(hipMemset(data, 0, 16 << 20));
  float *o2 = out + T * 4, *o3 = out + T * 8;
  struct K { const char* name; std::function<void(int)> run; bool now; };
#define SPLIT(k) [&](int M) { k<<<M, 1024, 0, s>>>(h, F, mix, scale, base, 1e-20f, 1e-6f, 20, out, o2, o3); }
#define PRE(k) [&](int M) { k<<<M, 1024, 0, s>>>(h, pre, 4, w, E, 1e-20f, out, true); }
#define SUM(k, N) [&](int M) { k<<<dim3(cdiv(N, 256), M), 256, 0, s>>>(part, N, SP, out); }
#define RMS(k, n) [&](int M) { k<<<M, 256, 0, s>>>(h, w, out, n, 1e-20f); }
  const std::vector<K> ks = {{"an empty kernel", [&](int M) { nothing<<<M, 256, 0, s>>>(); }, true},
    {"hc_split now", SPLIT(hc_split_kernel), true}, {" loads together", SPLIT(split_v<1>), false}, {" and DPP", SPLIT(split_v<2>), false},
    {" and the short division", SPLIT(split_v<3>), false}, {" and the early end", SPLIT(split_v<4>), false},
    {" the same, 1 round", [&](int M) { split_v<3><<<M, 1024, 0, s>>>(h, F, mix, scale, base, 1e-20f, 1e-6f, 1, out, o2, o3); }, true},
    {" 20 rounds, a tenth read", [&](int M) { split_v<3><<<M, 1024, 0, s>>>(h, F / 10, mix, scale, base, 1e-20f, 1e-6f, 20, out, o2, o3); }, true},
    {" 1 round, a tenth read", [&](int M) { split_v<3><<<M, 1024, 0, s>>>(h, F / 10, mix, scale, base, 1e-20f, 1e-6f, 1, out, o2, o3); }, true},
    {" now, 1 round", [&](int M) { hc_split_kernel<<<M, 1024, 0, s>>>(h, F, mix, scale, base, 1e-20f, 1e-6f, 1, out, o2, o3); }, true},
    {"hc_pre now", PRE(hc_pre_kernel), true}, {" loads together", PRE(pre_v<5>), false},
    {"split, then pre, now", [&](int M) { hc_split_kernel<<<M, 1024, 0, s>>>(h, F, mix, scale, base, 1e-20f, 1e-6f, 20, out, o2, o3);
      hc_pre_kernel<<<M, 1024, 0, s>>>(h, pre, 4, w, E, 1e-20f, out + T * 24, true); }, true},
    {" one kernel", [&](int M) { split_pre_v<false><<<M, 1024, 0, s>>>(h, E, mix, scale, base, pre, w, 1e-20f, 1e-6f, 20, out, o2, o3, out + T * 24); }, false},
    {" its inputs read first", [&](int M) { split_pre_v<true><<<M, 1024, 0, s>>>(h, E, mix, scale, base, pre, w, 1e-20f, 1e-6f, 20, out, o2, o3, out + T * 24); }, false},
    {"product 24 x 20480", [&](int M) { k_gemv_f32_m(h, 24, F, h + 24 * F, M, out, scratch, s); }, true},
    {"product 384 x 5120", [&](int M) { k_gemv_f32_m(h, 384, E, h + 384 * E, M, out, scratch, s); }, true},
    {"product 512 x 5120", [&](int M) { k_gemv_f32_m(h, 512, E, h + 512 * E, M, out, scratch, s); }, true},
    {"split_sum_m 24 now", SUM(split_sum_m_kernel, 24), true}, {" 4 together", SUM(sum_v<4>, 24), false}, {" 8 together", SUM(sum_v<8>, 24), false},
    {"rms_norm 1024 now", RMS(rms_norm_kernel, 1024), true}, {" 4 together", RMS(rms_v<4>, 1024), false},
    {"rms_norm 5120 now", RMS(rms_norm_kernel, 5120), true}, {" 4 together", RMS(rms_v<4>, 5120), false}, {" 10 together", RMS(rms_v<10>, 5120), false}};
  std::vector<int> want(on), got(on);
  for (int rep = argc > 1 ? atoi(argv[1]) : 1; rep > 0; rep--) for (const K& k : ks) {
    CHECK(hipMemset(out, 0, on * 4));
#ifndef NO_WAIT
    CHECK(hipDeviceSynchronize());  // hipMemset may return before it is done, and the kernel is on another stream: its output could be zeroed
#endif
    k.run(k.name[0] == 'p' ? 64 : T);
    CHECK(hipStreamSynchronize(s));
    CHECK(hipMemcpy(k.now ? want.data() : got.data(), out, on * 4, hipMemcpyDeviceToHost));
    size_t bad = 0, zero = 0;
    uint64_t f = 1469598103934665603ull;
    for (int q : want) f = (f ^ (uint32_t)q) * 1099511628211ull;
    if (k.now) printf("%-26s %016llx\n", k.name, (unsigned long long)f);
    if (!k.now) { for (size_t i = 0; i < on; i++) bad += want[i] != got[i], zero += want[i] != got[i] && !got[i]; printf("%-26s %s (%zu, %zu of them zeros)\n", k.name, bad ? "OTHER BITS" : "the same bits", bad, zero); }
  }
  if (argc > 1) return 0;
  printf("tokens\twarm_us\tcold_us\tkernel\n");
  for (int M : {2, 6, 256}) for (const K& k : ks) {
    if (k.name[1] == '1' || k.name[1] == '2') continue;
    std::vector<double> warm, cold;
    for (int rep = 0; rep < 7; rep++) {
      auto chain = [&](bool c, bool on) {
        const int N = (c ? 150 : 400) / (M > 8 ? 4 : 1);
        const auto t = std::chrono::steady_clock::now();
        for (int i = 0; i < N; i++) {
          if (c) { read16<<<256, 256, 0, s>>>(data, sink); evict<<<256, 256, 0, s>>>(sink); }
          if (on) k.run(M);
        }
        CHECK(hipStreamSynchronize(s));
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / N;
      };
      chain(true, true);
      warm.push_back(chain(false, true)), cold.push_back(chain(true, true) - chain(true, false));
    }
    std::sort(warm.begin(), warm.end()), std::sort(cold.begin(), cold.end());
    printf("%d\t%.1f\t%.1f\t%s\n", M, warm[3], cold[3], k.name);
  }
}
