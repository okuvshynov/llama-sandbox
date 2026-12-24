// bench_staging: does the speed of a prompt's loads belong to the pinned buffers they pass through?
//
//   bench_staging -m <model.gguf> [--sets 30] [--loads 100] [--kind hip|huge|both]     (built by build.sh)
//
// The prompt's loader without a cache (src/expert_loader.cpp, the path that is not direct): a thread per
// die copies a matrix (6.3 MB) from the page cache into one of its two pinned buffers, queues the copy
// to the die and the unpacking. Here dies 1 to 3 do it at once, with the same experts every time, through
// many different sets of buffers. All sets stay allocated, so that each has pages of its own. Every set
// runs twice, each time in another order: a speed that belongs to the set comes back, the machine's noise does not.
//   hip   hipHostMalloc, as the engine
//   huge  2 MB pages (mmap, MADV_HUGEPAGE, written once), registered with hipHostRegister
// A line per set: ms per load (mean of the dies), of it in the CPU's copy; both passes. The end: each
// kind's spread and the correlation of the two passes over the sets.
#include "expert_loader.h"
#include "expert_pool.h"
#include "model.h"
#include "mxfp4.h"

#include <sys/mman.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); exit(1); } } while (0)

struct Set {
  bool huge;
  LoadStage st[3];
  double load[2], copy[2];
};
struct Ms { double load, copy; };

static Ms run(const Model& m, std::vector<ExpertPool>& pools, Set& s, int loads, const std::vector<std::vector<std::pair<int, int>>>& what) {
  double wall[3], cp[3];
  std::vector<std::thread> th;
  for (int d = 0; d < 3; d++)
    th.emplace_back([&, d] {
      LoadStage& st = s.st[d];
      ExpertPool& p = pools[d];
      CHECK(hipSetDevice(p.dev));
      hipEvent_t fin;
      CHECK(hipEventCreateWithFlags(&fin, hipEventDisableTiming | hipEventBlockingSync));
      double c = 0;
      const auto t0 = Clock::now();
      for (int i = 0; i < loads; i++) {
        const Layer& l = m.layers[what[d][i].first];
        const size_t base = (size_t)(i % p.n_slots) * p.slot_bytes;
        for (auto [t, mat] : {std::make_pair(l.gate_exps, &p.view.gate), std::make_pair(l.up_exps, &p.view.up), std::make_pair(l.down_exps, &p.view.down)}) {
          const size_t n_blocks = (size_t)mat->N * mat->K / kMxfp4Block, bytes = n_blocks * kMxfp4BlockBytes;
          const int b = st.next;
          st.next ^= 1;
          CHECK(hipEventSynchronize(st.free[b]));
          const auto a = Clock::now();
          memcpy(st.host[b], (const uint8_t*)t->data + (size_t)what[d][i].second * t->nb[2], bytes);
          c += ms_since(a);
          CHECK(hipMemcpyAsync(st.dstage[b], st.host[b], bytes, hipMemcpyHostToDevice, st.s));
          fp4_unpack(st.dstage[b], n_blocks, mat->codes + base, mat->scales + base, st.s);
          CHECK(hipEventRecord(st.free[b], st.s));
        }
        CHECK(hipEventRecord(fin, st.s));
        CHECK(hipEventSynchronize(fin));
      }
      wall[d] = ms_since(t0) / loads;
      cp[d] = c / loads;
      CHECK(hipEventDestroy(fin));
    });
  for (auto& t : th) t.join();
  return {(wall[0] + wall[1] + wall[2]) / 3, (cp[0] + cp[1] + cp[2]) / 3};
}

int main(int argc, char** argv) {
  std::string path, kind = "both";
  int n_sets = 30, loads = 100;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i];
    if (a == "-m") path = argv[i + 1];
    else if (a == "--sets") n_sets = atoi(argv[i + 1]);
    else if (a == "--loads") loads = atoi(argv[i + 1]);
    else if (a == "--kind") kind = argv[i + 1];
  }
  setvbuf(stdout, nullptr, _IOLBF, 0);
  Model m;
  m.load(path);
  const int E = m.hp.n_embd, F = m.hp.n_ff_exp;
  const size_t bytes = mxfp4_bytes((size_t)F * E);
  std::vector<ExpertPool> pools;
  for (int d = 1; d <= 3; d++) pools.push_back(pool_create(d, 64, E, F));
  std::mt19937 rng(7);
  std::vector<std::vector<std::pair<int, int>>> what(3);
  for (auto& w : what)
    for (int i = 0; i < loads; i++) w.push_back({(int)(rng() % m.hp.n_layer), (int)(rng() % m.hp.n_expert)});
  std::vector<Set> sets(n_sets);
  for (int i = 0; i < n_sets; i++) {
    Set& s = sets[i];
    s.huge = kind == "huge" || (kind == "both" && i % 2);
    for (int d = 0; d < 3; d++) {
      s.st[d] = load_stage_create(d + 1, bytes, 0);
      if (!s.huge) continue;
      const size_t two = 2 << 20, len = (bytes + two - 1) / two * two;
      for (auto& h : s.st[d].host) {  // (the hipHostMalloc'd one stays: this program ends soon)
        uint8_t* p = (uint8_t*)mmap(nullptr, len + two, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) { perror("mmap"); return 1; }
        p = (uint8_t*)(((uintptr_t)p + two - 1) / two * two);
        madvise(p, len, MADV_HUGEPAGE);
        memset(p, 1, len);
        CHECK(hipHostRegister(p, len, hipHostRegisterDefault));
        h = p;
      }
    }
  }
  (void)run(m, pools, sets[0], loads, what);  // warm-up
  std::vector<int> order(n_sets);
  for (int i = 0; i < n_sets; i++) order[i] = i;
  for (int pass = 0; pass < 2; pass++) {
    std::shuffle(order.begin(), order.end(), rng);
    for (int i : order) {
      const Ms r = run(m, pools, sets[i], loads, what);
      sets[i].load[pass] = r.load, sets[i].copy[pass] = r.copy;
    }
  }
  printf("# set kind | ms per load, both passes | of it the CPU's copy, both passes\n");
  for (int i = 0; i < n_sets; i++)
    printf("%3d %-4s | %.3f %.3f | %.3f %.3f\n", i, sets[i].huge ? "huge" : "hip", sets[i].load[0], sets[i].load[1], sets[i].copy[0], sets[i].copy[1]);
  for (bool huge : {false, true}) {
    auto stat = [&](const char* name, double (Set::*v)[2]) {
      double a = 0, b = 0, aa = 0, bb = 0, ab = 0, lo = 1e9, hi = 0;
      int n = 0;
      for (const Set& s : sets)
        if (s.huge == huge) a += (s.*v)[0], b += (s.*v)[1], n++;
      if (n < 3) return;
      a /= n, b /= n;
      for (const Set& s : sets)
        if (s.huge == huge) {
          const double x = (s.*v)[0] - a, y = (s.*v)[1] - b, mean = ((s.*v)[0] + (s.*v)[1]) / 2;
          aa += x * x, bb += y * y, ab += x * y, lo = std::min(lo, mean), hi = std::max(hi, mean);
        }
      printf("# %s, %s: mean %.3f ms, sets %.3f-%.3f, correlation of the passes %.2f (%d sets)\n", huge ? "huge" : "hip", name, (a + b) / 2, lo, hi, ab / std::sqrt(aa * bb), n);
    };
    stat("a load", &Set::load);
    stat("the CPU's copy", &Set::copy);
  }
  return 0;
}
