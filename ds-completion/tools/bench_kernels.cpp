// bench-kernels: each runtime kernel (kernels.h) alone at its decode-time size, back to back on
// one stream (events around N reps), to see which are slow before they meet each other in a
// timeline. Plus the floors: an empty kernel, and a 20 KB device->pinned-host copy.
#include "fp8_gemv.h"
#include "kernels.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <functional>
#include <vector>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); exit(1); } } while (0)

__global__ void empty_kernel() {}

template <class T>
static T* dmalloc(size_t n) {
  void* p;
  CHECK(hipMalloc(&p, n * sizeof(T)));
  CHECK(hipMemset(p, 0, n * sizeof(T)));
  return (T*)p;
}

// deterministic pseudo-random fill (no host copy of the 1.3 GB head shape)
__global__ void fill_kernel(float* x, size_t n, uint32_t seed) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint32_t h = (uint32_t)i * 2654435761u ^ seed;
  h ^= h >> 13; h *= 0x5bd1e995; h ^= h >> 15;
  x[i] = ((h & 0xFFFF) / 32768.0f - 1.0f) * 0.25f;
}
__global__ void fill_bf16_kernel(uint16_t* x, size_t n, uint32_t seed) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint32_t h = (uint32_t)i * 2654435761u ^ seed;
  h ^= h >> 13; h *= 0x5bd1e995; h ^= h >> 15;
  const float v = ((h & 0xFFFF) / 32768.0f - 1.0f) * 0.05f;
  x[i] = (uint16_t)(__float_as_uint(v) >> 16);
}

// --bitwise: the M-input kernels against their single-input versions, bit for bit
static int bitwise_tests(hipStream_t s) {
  struct Case { const char* name; int N, K; bool bf16; };
  const Case cases[] = {{"head bf16 129280 x 5120", 129280, 5120, true}, {"hc_fn f32 24 x 20480", 24, 20480, false},
                        {"router f32 384 x 5120", 384, 5120, false}, {"idx_proj bf16 32 x 5120", 32, 5120, true},
                        {"compressor f32 512 x 5120", 512, 5120, false}, {"idx_k f32 128 x 512", 128, 512, false}};
  int bad = 0;
  for (const Case& c : cases) {
    const int top = c.bf16 ? 8 : 256;  // f32: above 8 inputs another kernel, a prompt's (step 404)
    void* w;
    float *x, *y1, *yM, *part;
    CHECK(hipMalloc(&w, (size_t)c.N * c.K * (c.bf16 ? 2 : 4)));
    CHECK(hipMalloc(&x, (size_t)top * c.K * 4));
    CHECK(hipMalloc(&y1, (size_t)c.N * 4));
    CHECK(hipMalloc(&yM, (size_t)top * c.N * 4));
    CHECK(hipMalloc(&part, (size_t)kSplitMax * c.N * top * 4));
    const size_t nw = (size_t)c.N * c.K;
    if (c.bf16) fill_bf16_kernel<<<(unsigned)((nw + 255) / 256), 256, 0, s>>>((uint16_t*)w, nw, 7);
    else fill_kernel<<<(unsigned)((nw + 255) / 256), 256, 0, s>>>((float*)w, nw, 7);
    fill_kernel<<<(top * c.K + 255) / 256, 256, 0, s>>>(x, (size_t)top * c.K, 11);
    std::vector<float> h1(c.N), hM((size_t)top * c.N);
    for (int M : {2, 3, 4, 5, 6, 7, 8, 9, 100, 256}) {
      if (M > top) continue;
      if (c.bf16) k_gemv_bf16_m((const uint16_t*)w, c.N, c.K, x, M, yM, part, s);
      else k_gemv_f32_m((const float*)w, c.N, c.K, x, M, yM, part, s);
      CHECK(hipMemcpyAsync(hM.data(), yM, (size_t)M * c.N * 4, hipMemcpyDeviceToHost, s));
      long diff = 0;
      for (int m = 0; m < M; m++) {
        if (c.bf16) k_gemv_bf16((const uint16_t*)w, c.N, c.K, x + (size_t)m * c.K, y1, part, s);
        else k_gemv_f32((const float*)w, c.N, c.K, x + (size_t)m * c.K, y1, part, s);
        CHECK(hipMemcpyAsync(h1.data(), y1, c.N * 4, hipMemcpyDeviceToHost, s));
        CHECK(hipStreamSynchronize(s));
        diff += memcmp(h1.data(), hM.data() + (size_t)m * c.N, c.N * 4) != 0;
      }
      hipEvent_t a0, a1;
      CHECK(hipEventCreate(&a0));
      CHECK(hipEventCreate(&a1));
      CHECK(hipEventRecord(a0, s));
      for (int r = 0; r < 20; r++) {
        if (c.bf16) k_gemv_bf16_m((const uint16_t*)w, c.N, c.K, x, M, yM, part, s);
        else k_gemv_f32_m((const float*)w, c.N, c.K, x, M, yM, part, s);
      }
      CHECK(hipEventRecord(a1, s));
      CHECK(hipEventSynchronize(a1));
      float ms;
      CHECK(hipEventElapsedTime(&ms, a0, a1));
      printf("%-28s M=%d: %s  %.0f us\n", c.name, M, diff ? "DIFFERS from single-input" : "bit-identical", ms * 1000 / 20);
      bad += diff != 0;
    }
    for (void* p : {w, (void*)x, (void*)y1, (void*)yM, (void*)part}) CHECK(hipFree(p));
  }
  return bad;
}

// --stride: the f32 / bf16 GEMVs with the matrix's rows K elements apart against rows padded on the
// GPU (README step 102; the fp8 kernels' finding of step 101 tried here). us per call, and the
// outputs compared bit for bit with the unpadded matrix's.
__global__ void pad_rows_kernel(const uint8_t* src, uint8_t* dst, int N, size_t row, size_t stride) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)N * stride) return;
  const size_t r = i / stride, c = i - r * stride;
  dst[i] = c < row ? src[r * row + c] : 0;
}

static int stride_tests(hipStream_t s) {
  struct Case { const char* name; int N, K; bool bf16; };
  const Case cases[] = {{"router f32 384 x 5120", 384, 5120, false},     {"compressor f32 512 x 5120", 512, 5120, false},
                        {"hc_fn f32 24 x 20480", 24, 20480, false},      {"idx_proj bf16 32 x 5120", 32, 5120, true},
                        {"head bf16 129280 x 5120", 129280, 5120, true}, {"markov bf16 129280 x 256", 129280, 256, true},
                        {"f32 448 x 5120", 448, 5120, false}, {"f32 508 x 5120", 508, 5120, false}, {"f32 516 x 5120", 516, 5120, false},
                        {"f32 576 x 5120", 576, 5120, false}, {"f32 1024 x 5120", 1024, 5120, false}, {"f32 2048 x 5120", 2048, 5120, false}};
  const int pads[] = {0, 64, 256, 1088}, Ms[] = {0, 1, 3, 6};  // pad in bytes; M = 0: the single-input kernel
  int bad = 0;
  hipEvent_t a0, a1;
  CHECK(hipEventCreate(&a0));
  CHECK(hipEventCreate(&a1));
  printf("%-28s %-10s %10s %10s %10s %10s\n", "us per call", "row pad", "1 (single)", "M = 1", "3", "6");
  for (const Case& c : cases) {
    const int el = c.bf16 ? 2 : 4;
    const size_t nw = (size_t)c.N * c.K;
    void* w0;
    float *x, *y, *part;
    CHECK(hipMalloc(&w0, nw * el));
    CHECK(hipMalloc(&x, (size_t)8 * c.K * 4));
    CHECK(hipMalloc(&y, (size_t)8 * c.N * 4));
    CHECK(hipMalloc(&part, (size_t)kSplitMax * c.N * 8 * 4));
    if (c.bf16) fill_bf16_kernel<<<(unsigned)((nw + 255) / 256), 256, 0, s>>>((uint16_t*)w0, nw, 7);
    else fill_kernel<<<(unsigned)((nw + 255) / 256), 256, 0, s>>>((float*)w0, nw, 7);
    fill_kernel<<<(8 * c.K + 255) / 256, 256, 0, s>>>(x, (size_t)8 * c.K, 11);
    std::vector<std::vector<float>> ref(4);
    for (int pad : pads) {
      const int ST = c.K + pad / el;
      void* w;
      CHECK(hipMalloc(&w, (size_t)c.N * ST * el));
      pad_rows_kernel<<<(unsigned)(((size_t)c.N * ST * el + 255) / 256), 256, 0, s>>>((const uint8_t*)w0, (uint8_t*)w, c.N, (size_t)c.K * el, (size_t)ST * el);
      printf("%-28s K + %-6d", c.name, pad);
      for (int mi = 0; mi < 4; mi++) {
        const int M = Ms[mi];
        auto call = [&] {
          if (c.bf16 && !M) k_gemv_bf16((const uint16_t*)w, c.N, c.K, x, y, part, s, ST);
          else if (c.bf16) k_gemv_bf16_m((const uint16_t*)w, c.N, c.K, x, M, y, part, s, ST);
          else if (!M) k_gemv_f32((const float*)w, c.N, c.K, x, y, part, s, ST);
          else k_gemv_f32_m((const float*)w, c.N, c.K, x, M, y, part, s, ST);
        };
        const int reps = c.N > 100000 ? 50 : 500;
        for (int i = 0; i < 10; i++) call();
        CHECK(hipEventRecord(a0, s));
        for (int i = 0; i < reps; i++) call();
        CHECK(hipEventRecord(a1, s));
        CHECK(hipEventSynchronize(a1));
        float ms;
        CHECK(hipEventElapsedTime(&ms, a0, a1));
        std::vector<float> out((size_t)std::max(M, 1) * c.N);
        CHECK(hipMemcpy(out.data(), y, out.size() * 4, hipMemcpyDeviceToHost));
        if (!pad) ref[mi] = out;
        const bool same = !memcmp(out.data(), ref[mi].data(), out.size() * 4);
        bad += !same;
        printf(" %9.1f%s", ms * 1000 / reps, same ? " " : "!");
      }
      printf("\n");
      CHECK(hipFree(w));
    }
    for (void* p : {w0, (void*)x, (void*)y, (void*)part}) CHECK(hipFree(p));
  }
  printf("# %s\n", bad ? "DIFFERENT outputs (!)" : "every padded case bit-identical to the unpadded matrix");
  return bad;
}

int main(int argc, char** argv) {
  hipStream_t s;
  CHECK(hipStreamCreate(&s));
  if (argc > 1 && !strcmp(argv[1], "--bitwise")) return bitwise_tests(s) ? 1 : 0;
  if (argc > 1 && !strcmp(argv[1], "--stride")) return stride_tests(s) ? 1 : 0;
  hipEvent_t e0, e1;
  CHECK(hipEventCreate(&e0));
  CHECK(hipEventCreate(&e1));
  auto time = [&](const char* name, int reps, const std::function<void()>& f) {
    for (int i = 0; i < 5; i++) f();
    CHECK(hipEventRecord(e0, s));
    for (int i = 0; i < reps; i++) f();
    CHECK(hipEventRecord(e1, s));
    CHECK(hipEventSynchronize(e1));
    float ms;
    CHECK(hipEventElapsedTime(&ms, e0, e1));
    printf("%-44s %8.1f us\n", name, ms * 1000 / reps);
  };
  const int E = 5120, HD = 512, NH = 64, W = 128, K = 512;
  float* h = dmalloc<float>(4 * E);
  float* h2 = dmalloc<float>(4 * E);
  float* x = dmalloc<float>(32768);
  float* y = dmalloc<float>(32768);
  float* wf = dmalloc<float>((size_t)384 * E);
  float* hcfn = dmalloc<float>((size_t)24 * 4 * E);
  float* part = dmalloc<float>((size_t)kSplitMax * 32768);
  float* small = dmalloc<float>(1024);
  float* ring = dmalloc<float>((size_t)W * HD);
  float* comp = dmalloc<float>((size_t)4096 * HD);
  int* topk = dmalloc<int>(K);
  float* sinks = dmalloc<float>(NH);
  float* scratch = dmalloc<float>((size_t)20 * NH * (HD + 2));
  float* freqs = dmalloc<float>(32);
  uint8_t* q8 = dmalloc<uint8_t>(32768);
  float* s8 = dmalloc<float>(1024);
  int* ids = dmalloc<int>(8);
  float* hostbuf;
  CHECK(hipHostMalloc((void**)&hostbuf, 20 * 1024 + 64, 0));
  std::vector<int> tk(K);
  for (int i = 0; i < K; i++) tk[i] = i * 3;
  CHECK(hipMemcpy(topk, tk.data(), K * 4, hipMemcpyHostToDevice));

  const int R = 200;
  time("empty kernel", R, [&] { empty_kernel<<<1, 64, 0, s>>>(); });
  time("D2H 20 KB to pinned", R, [&] { CHECK(hipMemcpyAsync(hostbuf, x, 20 * 1024 + 64, hipMemcpyDeviceToHost, s)); });
  time("H2D 20 KB from pinned", R, [&] { CHECK(hipMemcpyAsync(x, hostbuf, 20 * 1024, hipMemcpyHostToDevice, s)); });
  time("D2D 2 KB", R, [&] { CHECK(hipMemcpyAsync(y, x, 2048, hipMemcpyDeviceToDevice, s)); });
  time("fp8_quant_act 5120", R, [&] { fp8_quant_act(x, q8, s8, 1, 5120, s); });
  time("fp8_quant_act 32768", R, [&] { fp8_quant_act(x, q8, s8, 1, 32768, s); });
  time("rms_norm 1280", R, [&] { k_rms_norm(x, small, y, 1280, 1, 1e-20f, s); });
  time("rope 64 heads", R, [&] { k_rope(y, 64, 512, 64, freqs, 100, Rope::Apply, s); });
  time("kv_finish 512", R, [&] { k_kv_finish(x, small, 512, 64, freqs, 100, 1e-20f, ring, s); });
  time("gemv_f32 hc_fn 24 x 20480", R, [&] { k_gemv_f32(hcfn, 24, 4 * E, h, small, part, s); });
  time("hc_split", R, [&] { k_hc_split(h, 4 * E, small, small, small, 1e-20f, 1e-6f, 20, small, small + 4, small + 8, s); });
  time("hc_pre_norm 5120", R, [&] { k_hc_pre_norm(h, small, small, E, 1e-20f, x, s); });
  time("hc_post 5120", R, [&] { k_hc_post(x, h, small, small, E, h2, s); });
  time("gemv_f32 router 384 x 5120", R, [&] { k_gemv_f32(wf, 384, E, x, small, part, s); });
  time("router top-6 of 384", R, [&] { k_router(small, small, 384, 6, true, 1.5f, ids, small + 512, s); });
  {  // a 6-token verify step: one launch per token (before README step 53) vs all in one
    float* lg = dmalloc<float>(6 * 384);
    float* rw6 = dmalloc<float>(6 * 8);
    int* id6 = dmalloc<int>(6 * 8);
    time("router top-6 of 384, 6 tokens, 6 launches", R, [&] {
      for (int t = 0; t < 6; t++) k_router(lg + t * 384, small, 384, 6, true, 1.5f, id6 + t * 8, rw6 + t * 8, s);
    });
    time("router top-6 of 384, 6 tokens, 1 launch", R, [&] { k_router(lg, small, 384, 6, true, 1.5f, id6, rw6, s, 6, 8); });
  }
  time("swiglu 2304", R, [&] { k_swiglu(x, y, 10.0f, 2304, h2, s); });
  time("attn_decode 64 heads, 128 + 0 keys", R, [&] { k_attn_decode(y, NH, HD, ring, W, 200, comp, topk, 0, sinks, 0.044f, h2, scratch, s); });
  time("attn_decode 64 heads, 128 + 512 keys", R, [&] { k_attn_decode(y, NH, HD, ring, W, 2000, comp, topk, K, sinks, 0.044f, h2, scratch, s); });
  time("index_scores 32 x 128, 1100 keys", R, [&] { k_index_scores(y, 32, 128, comp, 1100, small, 1.0f, part, s); });
  time("topk 512 of 1100", R, [&] { k_topk(part, 1100, 512, topk, s); });

  // launch overhead: a chain of dependent launches on a stream vs the same chain captured once
  // as a HIP graph and replayed. Per launch, after subtracting nothing: the gap is what matters.
  auto chain_vs_graph = [&](const char* name, int n, const std::function<void()>& one) {
    auto chain = [&] { for (int i = 0; i < n; i++) one(); };
    hipGraph_t g;
    hipGraphExec_t ge;
    CHECK(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
    chain();
    CHECK(hipStreamEndCapture(s, &g));
    CHECK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    float ms_s, ms_g;
    for (int pass = 0; pass < 2; pass++) {
      for (int i = 0; i < 3; i++) pass ? (void)hipGraphLaunch(ge, s) : chain();
      CHECK(hipEventRecord(e0, s));
      for (int r = 0; r < 20; r++) { if (pass) CHECK(hipGraphLaunch(ge, s)); else chain(); }
      CHECK(hipEventRecord(e1, s));
      CHECK(hipEventSynchronize(e1));
      CHECK(hipEventElapsedTime(pass ? &ms_g : &ms_s, e0, e1));
    }
    printf("%-44s stream %6.2f us/launch, graph %6.2f us/launch (%d launches)\n", name, ms_s * 1000 / 20 / n,
           ms_g * 1000 / 20 / n, n);
    CHECK(hipGraphExecDestroy(ge));
    CHECK(hipGraphDestroy(g));
  };
  chain_vs_graph("chain: empty kernel", 2000, [&] { empty_kernel<<<1, 64, 0, s>>>(); });
  chain_vs_graph("chain: hc_pre_norm 5120", 500, [&] { k_hc_pre_norm(h, small, small, E, 1e-20f, x, s); });
  chain_vs_graph("chain: hc split+pre_norm+post (3 kernels)", 300, [&] {
    k_hc_split(h, 4 * E, small, small, small, 1e-20f, 1e-6f, 20, small, small + 4, small + 8, s);
    k_hc_pre_norm(h, small, small, E, 1e-20f, x, s);
    k_hc_post(x, h, small, small, E, h2, s);
  });
  chain_vs_graph("chain: fp8_quant_act 5120 + rms_norm 1280", 500, [&] {
    fp8_quant_act(x, q8, s8, 1, 5120, s);
    k_rms_norm(x, small, y, 1280, 1, 1e-20f, s);
  });
  return 0;
}
