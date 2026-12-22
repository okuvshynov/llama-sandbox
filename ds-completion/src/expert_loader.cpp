#include "expert_loader.h"

#include "clock.h"
#include "fatal.h"
#include "mxfp4.h"

#include <pthread.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#define CHECK(x)                                                                                   \
  do {                                                                                             \
    hipError_t e_ = (x);                                                                           \
    if (e_ != hipSuccess) throw std::runtime_error(std::string(#x) + ": " + hipGetErrorString(e_)); \
  } while (0)

// the end address of every registered piece, sorted (register_expert_tensors; read-only once
// the loader's direct path is on)
static std::vector<uintptr_t> g_piece_ends;
// every registered piece's start, for unregister_expert_tensors
static std::vector<uintptr_t> g_piece_starts;

LoadStage load_stage_create(int dev, size_t bytes, int priority) {
  LoadStage st;
  st.dev = dev;
  CHECK(hipSetDevice(dev));
  CHECK(hipStreamCreateWithPriority(&st.s, hipStreamNonBlocking, priority));
  for (int b = 0; b < 2; b++) {
    CHECK(hipHostMalloc(&st.host[b], bytes, 0));
    CHECK(hipMalloc(&st.dstage[b], bytes));
    // blocking: the loader thread sleeps while it waits (a spinning wait costs the CPU expert
    // kernel ~5%)
    CHECK(hipEventCreateWithFlags(&st.free[b], hipEventDisableTiming | hipEventBlockingSync));
    CHECK(hipEventRecord(st.free[b], st.s));
  }
  return st;
}

void load_stage_free(LoadStage& st) {
  if (st.dev < 0) return;
  (void)hipSetDevice(st.dev);
  (void)hipStreamSynchronize(st.s);
  for (int b = 0; b < 2; b++) {
    (void)hipHostFree(st.host[b]);
    (void)hipFree(st.dstage[b]);
    (void)hipEventDestroy(st.free[b]);
  }
  (void)hipStreamDestroy(st.s);
  st.dev = -1;
}

void load_expert(LoadStage& st, ExpertPool& p, int slot, const Layer& l, int e, bool direct) {
  if (slot < 0 || slot >= p.n_slots) throw std::runtime_error("load_expert: bad slot");
  const size_t base = (size_t)slot * p.slot_bytes;
  for (auto [t, mat] : {std::make_pair(l.gate_exps, &p.view.gate), std::make_pair(l.up_exps, &p.view.up),
                        std::make_pair(l.down_exps, &p.view.down)}) {
    const size_t n_blocks = (size_t)mat->N * mat->K / kMxfp4Block, bytes = n_blocks * kMxfp4BlockBytes;
    const uint8_t* src = (const uint8_t*)t->data + (size_t)e * t->nb[2];
    const int b = st.next;
    st.next ^= 1;
    CHECK(hipEventSynchronize(st.free[b]));  // at most 2 matrices in flight
    if (!direct) {
      memcpy(st.host[b], src, bytes);
      src = st.host[b];
    }
    if (direct) {  // one copy per registered piece the matrix touches (a copy may not span two)
      const uintptr_t a0 = (uintptr_t)src, a1 = a0 + bytes;
      uintptr_t a = a0;
      for (auto it = std::upper_bound(g_piece_ends.begin(), g_piece_ends.end(), a0); a < a1; ++it) {
        const uintptr_t e = it == g_piece_ends.end() ? a1 : std::min(*it, a1);
        CHECK(hipMemcpyAsync(st.dstage[b] + (a - a0), (const void*)a, e - a, hipMemcpyHostToDevice, st.s));
        a = e;
      }
    } else {
      CHECK(hipMemcpyAsync(st.dstage[b], src, bytes, hipMemcpyHostToDevice, st.s));
    }
    fp4_unpack(st.dstage[b], n_blocks, mat->codes + base, mat->scales + base, st.s);
    CHECK(hipEventRecord(st.free[b], st.s));
  }
}

using Range = std::pair<uintptr_t, uintptr_t>;  // addresses [first, second)
constexpr uintptr_t kPage = 4096;
static uintptr_t page_floor(uintptr_t a) { return a & ~(kPage - 1); }
static uintptr_t page_ceil(uintptr_t a) { return page_floor(a + kPage - 1); }

size_t register_expert_tensors(const Model& m, const std::atomic<bool>* stop) {
  // the expert tensors' pages, and those ranges merged where they touch or overlap
  std::vector<Range> tensors;
  for (const Layer& l : m.layers)
    if (l.loaded && l.gate_exps)
      for (const ggml_tensor* t : {l.gate_exps, l.up_exps, l.down_exps})
        tensors.push_back({page_floor((uintptr_t)t->data), page_ceil((uintptr_t)t->data + ggml_nbytes(t))});
  std::sort(tensors.begin(), tensors.end());
  std::vector<Range> merged;
  for (const Range& x : tensors)
    if (!merged.empty() && x.first <= merged.back().second) merged.back().second = std::max(merged.back().second, x.second);
    else merged.push_back(x);
  // in pieces (README step 43): one hipHostRegister call holds the process's memory-map lock for
  // its whole duration (~2.7 GB/s), and any mmap / munmap meanwhile (malloc of a large block, the
  // HIP runtime) waits for it, and the page faults queued behind that writer: a 48 GB range
  // stalled the runtime's host thread for many seconds at a time. 64 MB pieces hold it ~25 ms,
  // and a short pause lets a waiting writer in.
  constexpr size_t kPiece = 64ull << 20;
  constexpr auto kPause = std::chrono::microseconds(500);  // after each piece: see at the sleep below
  std::vector<Range> done;
  size_t n = 0;
  auto give_up = [&]() -> size_t {  // nothing stays registered
    for (const Range& piece : done) (void)hipHostUnregister((void*)piece.first);
    return 0;
  };
  for (auto& [a, b] : merged)
    for (uintptr_t p = a; p < b; p += kPiece) {
      const uintptr_t e = std::min(b, p + kPiece);
      if (stop && stop->load()) return give_up();  // the process is ending: not another ~100 s for memory nobody will read
      if (hipHostRegister((void*)p, e - p, hipHostRegisterReadOnly | hipHostRegisterPortable) != hipSuccess) {
        (void)hipGetLastError();
        return give_up();
      }
      done.push_back({p, e});
      n += e - p;
      // The memory-map lock is free between two pieces: without a pause this thread would take
      // it again at once, and a thread waiting to mmap, munmap or fault a page in (the runtime's
      // host thread, in the middle of a token) could wait through piece after piece.
      std::this_thread::sleep_for(kPause);
    }
  std::vector<uintptr_t> ends;
  for (auto& [p, e] : done) ends.push_back(e), g_piece_starts.push_back(p);
  std::sort(ends.begin(), ends.end());
  g_piece_ends = std::move(ends);  // before the caller turns direct loads on
  return n;
}

size_t unregister_expert_tensors() {
  size_t n = 0;
  for (uintptr_t p : g_piece_starts)
    if (hipHostUnregister((void*)p) == hipSuccess) n++;
    else (void)hipGetLastError();
  g_piece_starts.clear();
  g_piece_ends.clear();
  return n;
}

ExpertLog* g_expert_log = nullptr;

ExpertLoader::ExpertLoader(const Model& m_, std::vector<ExpertPool*> pools_, bool direct) : m(m_), pools(std::move(pools_)) {
  for (int L = 0; L < (int)m.layers.size(); L++)
    if (m.layers[L].loaded && m.layers[L].gate_exps) layers.push_back(L);
  queues.resize(pools.size());
  if (direct)
    reg_thread = std::thread([this] {
      pthread_setname_np(pthread_self(), "load-register");
      const auto t0 = Clock::now();
      const size_t n = register_expert_tensors(m, &stop);
      const double s = s_since(t0);
      if (n) {
        fprintf(stderr, "# expert loader: %.1f GB of expert tensors registered in %.1f s (direct loads from now)\n", n / 1e9, s);
        registered = true;
        // what the memory table could not show: it was printed before the page tables were written
        std::string line;
        for (const ExpertPool* p : pools) {
          size_t kf, df;
          if (!gpu_free_bytes(p->dev, &kf, &df)) continue;
          char b[96];
          snprintf(b, sizeof b, "%s GPU %d: %.2f (%.2f)", line.empty() ? "" : ",", p->dev, kf / 1e9, df / 1e9);
          line += b;
        }
        if (!line.empty())
          fprintf(stderr, "# GPU memory free after the registration, GB, by the kernel's count (by the driver's):%s. "
                          "The difference is mostly the registration's page tables\n", line.c_str());
      } else if (stop) {
        fprintf(stderr, "# expert loader: the registration of the expert tensors stopped after %.1f s (the run ended first)\n", s);
      } else {
        fprintf(stderr, "# expert loader: registering the expert tensors failed; pinned loads\n");
      }
    });
}

bool ExpertLoader::wait_direct() {
  if (reg_thread.joinable()) reg_thread.join();
  return registered;
}

void ExpertLoader::submit(const Request& req) {
  Request r = req;
  r.submitted = Clock::now();
  if (workers.empty())
    for (int d = 0; d < (int)pools.size(); d++) workers.emplace_back([this, d] { work(d); });
  {
    std::lock_guard<std::mutex> lk(mu);
    auto& q = queues[r.die];
    if (!r.urgent) q.push_back(r);
    else q.insert(std::find_if(q.begin(), q.end(), [](const Request& x) { return !x.urgent; }), r);
  }
  cv.notify_all();
}

void ExpertLoader::work(int d) {
  try {
    work_loop(d);
  } catch (const std::exception& e) {  // (a thread's exception would end the process without a word)
    fprintf(stderr, "\nfatal: expert loader, die %d: %s\n", d, e.what());
    std::abort();
  }
}

void ExpertLoader::work_loop(int d) {
  {
    char name[16];
    snprintf(name, sizeof name, "load-die%d", d);  // a fatal-signal handler prints the thread's name
    pthread_setname_np(pthread_self(), name);
  }
  ExpertPool& p = *pools[d];
  int lo, hi;
  CHECK(hipSetDevice(p.dev));
  CHECK(hipDeviceGetStreamPriorityRange(&lo, &hi));
  const size_t bytes = mxfp4_bytes((size_t)p.view.gate.N * p.view.gate.K);
  LoadStage st = load_stage_create(p.dev, bytes, lo);
  hipEvent_t fin;  // a served request's completion (blocking: the thread sleeps)
  CHECK(hipEventCreateWithFlags(&fin, hipEventDisableTiming | hipEventBlockingSync));
  while (!stop) {
    Request r;
    {
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [&] { return stop || !queues[d].empty(); });
      if (stop) break;
      r = queues[d].front();
      queues[d].pop_front();
    }
    const auto ta = Clock::now();
    if (d < kFatalDies) g_fatal_loads_started[d]++;
    load_expert(st, p, r.slot, m.layers[r.layer], r.expert, registered);
    CHECK(hipEventRecord(fin, st.s));
    CHECK(hipEventSynchronize(fin));
    if (d < kFatalDies) g_fatal_loads_done[d]++;
    if (g_expert_log) g_expert_log->ev("done", d, r.slot, r.layer, r.expert);
    std::lock_guard<std::mutex> lk(mu);
    done.push_back(r);
    if (trace_on) spans.push_back({d, r.layer, r.expert, ta, Clock::now(), r.group, r.submitted});
  }
  // one thread at a time (README step 96): on stop every die's thread gets here at once
  std::lock_guard<std::mutex> lk(free_mu);
  (void)hipStreamSynchronize(st.s);
  (void)hipEventDestroy(fin);
  load_stage_free(st);
}

std::vector<ExpertLoader::LoadSpan> ExpertLoader::take_trace() {
  std::lock_guard<std::mutex> lk(mu);
  std::vector<LoadSpan> r;
  r.swap(spans);
  return r;
}

std::vector<ExpertLoader::Request> ExpertLoader::take_done() {
  std::lock_guard<std::mutex> lk(mu);
  std::vector<Request> r;
  r.swap(done);
  return r;
}

ExpertLoader::~ExpertLoader() {
  fatal_phase("loader: stopping its threads");
  {
    std::lock_guard<std::mutex> lk(mu);  // with the workers' wait: a stop set outside it can be missed (a hang)
    stop = true;
  }
  cv.notify_all();
  for (auto& t : workers) t.join();
  if (reg_thread.joinable()) reg_thread.join();
  if (registered) {
    // before the model's mapping goes (README step 96): it stayed registered through the exit
    fatal_phase("loader: unregistering the expert tensors");
    const auto t0 = Clock::now();
    const size_t n = unregister_expert_tensors();
    fprintf(stderr, "# expert loader: %zu pieces unregistered in %.1f s\n", n, s_since(t0));
    registered = false;
  }
  fatal_phase("loader: stopped");
}
