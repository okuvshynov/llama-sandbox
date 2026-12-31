// A verify step's f32 matrix products (1 to 6 tokens): k_gemv_f32_m's kernel for up to 8 tokens against step 404's shape, compiled for each number of tokens
//   /opt/rocm-6.3.4/bin/hipcc -O3 -std=c++17 --offload-arch=gfx906 -Isrc -o DIR/verify results/verify-gemm/verify.cpp && DIR/verify
// Columns as in results/prefill/1230-gemm-f32/gemm.cpp, whose kernel this is: R rows a wave, the group's waves, inputs through shared memory (lds) or not,
// a row's chunks by one wave without the second launch (seq) or not. us: the median of 9 rounds over all variants, 40 calls each.
// Every result is compared with k_gemv_f32_m's, bit for bit.
#define main gemm_main
#include "../prefill/1230-gemm-f32/gemm.cpp"
#undef main

template <int MT, int R>
void shapes(std::vector<Variant>& v) {
  v.push_back(variant<MT, R, 256, false, false>()), v.push_back(variant<MT, R, 256, false, true>());
  v.push_back(variant<MT, R, 256, true, false>()), v.push_back(variant<MT, R, 256, true, true>());
  v.push_back(variant<MT, R, 512, true, false>()), v.push_back(variant<MT, R, 512, true, true>());
}
template <int MT>
void run(const Case& c, const float* W, int ST, const float* X, float* Y, float* P, hipStream_t s) {
  std::vector<Variant> vs = {{std::to_string(MT) + "\tnow\t-\t-\t-", [](const float* W, int N, int K, int ST, const float* x, int M, float* y, float* part, hipStream_t s) {
                                k_gemv_f32_m(W, N, K, x, M, y, part, s, ST); }}};
  shapes<MT, 1>(vs), shapes<MT, 2>(vs), shapes<MT, 4>(vs);
  std::vector<std::vector<double>> t(vs.size());
  std::vector<float> y0(MT * c.N), y1(MT * c.N);
  std::vector<bool> same(vs.size());
  for (size_t i = 0; i < vs.size(); i++) {
    CHECK(hipMemset(Y, 0, y0.size() * 4));
    vs[i].call(W, c.N, c.K, ST, X, MT, Y, P, s);
    CHECK(hipStreamSynchronize(s));
    CHECK(hipMemcpy((i ? y1 : y0).data(), Y, y0.size() * 4, hipMemcpyDeviceToHost));
    same[i] = !i || !memcmp(y0.data(), y1.data(), y0.size() * 4);
  }
  for (int round = 0; round < 9; round++)
    for (size_t i = 0; i < vs.size(); i++) {
      const auto t0 = std::chrono::steady_clock::now();
      for (int n = 0; n < 40; n++) vs[i].call(W, c.N, c.K, ST, X, MT, Y, P, s);
      CHECK(hipStreamSynchronize(s));
      t[i].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 40);
    }
  for (size_t i = 0; i < vs.size(); i++) {
    std::sort(t[i].begin(), t[i].end());
    printf("%s\t%s\t%.1f\t%s\n", c.name, vs[i].name.c_str(), t[i][4], same[i] ? "same" : "OTHER BITS");
  }
  fflush(stdout);
}

int main() {
  CHECK(hipSetDevice(0));
  hipStream_t s;
  CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
  printf("matrix\ttokens\tR\twaves\tinputs\tchunks\tus\tresult\n");
  for (const Case& c : {Case{"router", 384, 5120}, Case{"mixing", 24, 20480}, Case{"compressor", 512, 5120}, Case{"idx_k", 128, 512}}) {
    const int ST = c.name[0] == 'm' || c.name[0] == 'i' ? c.K : f32_row_stride(c.K);  // as the engine has them
    std::mt19937 g(1);
    std::normal_distribution<float> nd(0, 1);
    std::vector<float> w((size_t)c.N * ST), x((size_t)8 * c.K);
    for (auto& a : w) a = nd(g) * 0.02f;
    for (auto& a : x) a = nd(g);
    float *W, *X, *Y, *P;
    CHECK(hipMalloc(&W, w.size() * 4)); CHECK(hipMalloc(&X, x.size() * 4)); CHECK(hipMalloc(&Y, (size_t)8 * c.N * 4));
    CHECK(hipMalloc(&P, (size_t)8 * kSplitMax * c.N * 4));
    CHECK(hipMemcpy(W, w.data(), w.size() * 4, hipMemcpyHostToDevice)); CHECK(hipMemcpy(X, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    run<2>(c, W, ST, X, Y, P, s), run<3>(c, W, ST, X, Y, P, s), run<4>(c, W, ST, X, Y, P, s), run<5>(c, W, ST, X, Y, P, s), run<6>(c, W, ST, X, Y, P, s);
    CHECK(hipFree(W)); CHECK(hipFree(X)); CHECK(hipFree(Y)); CHECK(hipFree(P));
  }
}
