// Step 385: forward_batch (src/cpu_moe.cpp) with call shapes that change as the engine's do; no model needed.
//   L=~/projects/llama.cpp; g++ -std=c++17 -O3 -g -march=native -fopenmp -Isrc -I$L/ggml/include -o /tmp/shapes results/cpu-decode/shapes.cpp
//     src/cpu_moe.cpp src/canon_dot.cpp src/fakequant.cpp $L/build/ggml/src/libggml{,-cpu,-base}.a -lpthread -ldl      from ds-completion/
//   [T=16] /tmp/shapes CALLS GAP_US      1200 1000: about 3 s; T: the threads
// A line: a hash of every fifth call's output (two builds must agree), then the mean call and its phases. Random weights of 48 experts; 2-6
// tokens and 1-9 experts a call, 3.6 pairs on average (step 377's profile: 3.5-5.0). Between two calls the host idles and
// goes over 4 MB of other memory, so the scratch is not in its caches, as in the engine.
// Step 386: a call's experts are 7 apart (they were neighbours in memory, so a prefetch beyond one's end was of use to the next).
#include "cpu_moe.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <random>
#include <thread>
int main(int, char** v) {
  const int calls = atoi(v[1]), gap = atoi(v[2]), E = 5120, F = 2304, NE = 48;
  const size_t gr = E / 32 * 17, dr = F / 32 * 17;
  auto mk = [&](size_t n, unsigned s) { uint8_t* p = (uint8_t*)aligned_alloc(4096, (n + 8191) / 4096 * 4096);
#pragma omp parallel for num_threads(16)
    for (int k = 0; k < 64; k++) { std::mt19937 r(s + k); size_t a = n / 17 * k / 64 * 17, b = n / 17 * (k + 1) / 64 * 17; for (size_t i = a; i < b; i++) p[i] = i % 17 ? (uint8_t)r() : (uint8_t)(118 + r() % 8); }
    return p; };
  ggml_tensor g{}, u{}, d{};
  g.data = mk(NE * F * gr, 1); u.data = mk(NE * F * gr, 100); d.data = mk(NE * E * dr, 200);
  g.nb[1] = u.nb[1] = gr; g.nb[2] = u.nb[2] = F * gr; d.nb[1] = dr; d.nb[2] = E * dr;
  std::mt19937 r(7); std::normal_distribution<float> nd;
  std::vector<float> x(6 * E), out(36 * E), w(6, .3f); for (auto& f : x) f = nd(r);
  CpuMoeKernel k(E, F, 6, getenv("T") ? atoi(getenv("T")) : 16);
  CpuExperts L{&g, &u, &d, 10.f};
  uint64_t h = 1469598103934665603ull; std::vector<char> other(4 << 20); volatile long sink = 0;
  double wall = 0; std::vector<double> t;
  for (int i = -50; i < calls; i++) {
    if (i == 0) k.bstats = {};
    const int T = 2 + r() % 5; int n = std::min<int>(1 + std::geometric_distribution<int>(.33)(r), 9);  // tokens, distinct experts: step 377's shape
    int ids[6][6]; CpuMoeKernel::CpuRoute q[6]; for (int a = 0; a < T; a++) q[a] = {ids[a], w.data(), 0};
    int e0 = r() % NE;
    for (int e = 0; e < n; e++) for (int m = 0, reps = r() % 5 ? 1 : 2; m < reps; m++) for (int tr = 0; tr < 9; tr++) { auto& qq = q[r() % T]; int id = (e0 + e * 7) % NE; bool has = qq.count == 6; for (int z = 0; z < qq.count; z++) has |= qq.ids[z] == id; if (!has) { const_cast<int*>(qq.ids)[qq.count++] = id; break; } }
    // the host's other work between two calls: its caches do not keep the kernel's scratch
    auto until = Clock::now() + std::chrono::microseconds(gap); long s = 0; for (size_t z = 0; z < other.size(); z += 64) s += other[z]++; sink = sink + s;
    std::this_thread::sleep_until(until);
    auto a = Clock::now(); k.forward_batch(L, x.data(), T, q, out.data()); double ms = std::chrono::duration<double, std::milli>(Clock::now() - a).count();
    if (i >= 0) { wall += ms; t.push_back(ms); }
    int P = 0; for (int a2 = 0; a2 < T; a2++) P += q[a2].count;
    if (i % 5 == 0) for (int z = 0; z < P * E; z++) { uint32_t b; memcpy(&b, &out[z], 4); h = (h ^ b) * 1099511628211ull; }
  }
  auto& b = k.bstats; double N = b.calls * 1e-3;
  printf("%016lx call %.1f us = prep %.1f inputs %.1f gate_up %.1f act %.1f down %.1f; pairs %.2f experts %.2f\n", h, wall / N, b.prep / N, b.inputs / N, b.gate_up / N, b.act / N, b.down / N, b.pairs / (double)b.calls, b.experts / (double)b.calls);
}
