// test-row-picks: what the token record reads of a greedy step's logits (apps/token_record.h): k_pick_rows, whole rows and rows in
// parts (as the split head has them), against the host's scan and row_hash. No model; needs the GPUs' home die.
//
//   test-row-picks          exit code 1 if a check fails; at the end the times of a step's rows
#include "kernels.h"
#include "row_hash.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); exit(1); } } while (0)

static int failed = 0;
static void check(bool ok, const char* what) {
  printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) failed++;
}

int main() {
  constexpr int V = 129280, M = 6;
  hipStream_t s;
  CHECK(hipStreamCreate(&s));
  float* d;
  RowPick* out;
  CHECK(hipMalloc(&d, (size_t)V * M * 4));
  CHECK(hipMalloc(&out, M * sizeof(RowPick)));
  std::mt19937 rng(3);
  std::normal_distribution<float> norm(0, 3);
  bool picks = true, hashes = true, parts = true;
  std::vector<float> x((size_t)V * M);
  auto run = [&](const float* from, int n, int rows, int c0) {
    std::vector<RowPick> h(rows);
    CHECK(hipMemcpyAsync(d, from, (size_t)n * rows * 4, hipMemcpyHostToDevice, s));
    k_pick_rows(d, n, rows, c0, out, s);
    CHECK(hipMemcpyAsync(h.data(), out, rows * sizeof(RowPick), hipMemcpyDeviceToHost, s));
    CHECK(hipStreamSynchronize(s));
    return h;
  };
  for (int c = 0; c < 24; c++) {
    const int n = c % 4 == 3 ? 1000 + 77 * c : V;  // (also fewer values than threads)
    for (float& v : x) v = c % 2 ? norm(rng) : std::round(norm(rng));  // rounded: many ties, the greatest among them
    const std::vector<RowPick> h = run(x.data(), n, M, 0);
    for (int m = 0; m < M; m++) {
      const float* r = x.data() + (size_t)m * n;
      std::vector<int> id(n);
      for (int i = 0; i < n; i++) id[i] = i;
      std::partial_sort(id.begin(), id.begin() + 2, id.end(), [&](int a, int b) { return r[a] != r[b] ? r[a] > r[b] : a < b; });
      picks = picks && h[m].id == id[0] && h[m].id2 == id[1] && h[m].v == r[id[0]] && h[m].v2 == r[id[1]];
      hashes = hashes && h[m].hash == row_hash(r, n);
    }
    uint64_t sum = 0;  // one row in parts, as the split head has them
    const int each = n / 4 / 32 * 32;
    for (int p = 0; p < 4; p++) sum += run(x.data() + p * each, p < 3 ? each : n - 3 * each, 1, p * each)[0].hash;
    parts = parts && sum == row_hash(x.data(), n);
  }
  check(picks, "the greatest and the second of a row, the lowest id on a tie: the host's sort");
  check(hashes, "a row's hash: the host's");
  check(parts, "the hashes of a row's four parts add up to the row's");
  bool seen = true;
  const uint64_t h0 = row_hash(x.data(), V);
  for (int c = 0; c < 2000; c++) {  // one bit of one value
    const int i = (int)(rng() % V);
    uint32_t b;
    memcpy(&b, &x[i], 4);
    const uint32_t f = b ^ (1u << (rng() % 32));
    memcpy(&x[i], &f, 4);
    seen = seen && row_hash(x.data(), V) != h0;
    memcpy(&x[i], &b, 4);
  }
  check(seen && row_hash(x.data(), V) == h0, "2,000 single bits turned: another hash each time");

  using C = std::chrono::steady_clock;
  int* ids;
  CHECK(hipMalloc(&ids, M * 4));
  auto best = [&](auto f) {
    double b = 1e9;
    for (int r = 0; r < 200; r++) {
      const auto t = C::now();
      f();
      b = std::min(b, std::chrono::duration<double, std::milli>(C::now() - t).count());
    }
    return b;
  };
  const double a = best([&] { k_argmax_rows(d, V, 3, ids, s); CHECK(hipStreamSynchronize(s)); });
  const double p = best([&] { k_pick_rows(d, V, 3, 0, out, s); CHECK(hipStreamSynchronize(s)); });
  volatile uint64_t keep = 0;
  const double h = best([&] { for (int m = 0; m < 3; m++) keep = keep + row_hash(x.data() + (size_t)m * V, V); });
  printf("#     3 rows of %d: the greatest alone %.3f ms, with the second and the hash %.3f; the hash on the host %.3f (this build's: without AVX-512)\n", V, a, p, h);
  printf(failed ? "%d checks failed\n" : "all checks passed\n", failed);
  return failed ? 1 : 0;
}
