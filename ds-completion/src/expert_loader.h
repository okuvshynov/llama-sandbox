// Background expert loads into expert pool slots: the adaptive cache's load path (PLAN.md
// "Adaptive expert cache", phases 2-3; README step 30).
//
// A load copies one expert's gate, up and down (3 x 6.27 MB of ggml mxfp4 blocks) from the
// model's mmap to a die and unpacks it into a slot (fp4_unpack), on a low-priority stream.
// Two paths:
//   direct  the expert tensors are registered with HIP (read-only), so the copy engine reads the
//           page cache itself: ~1 ms of CPU per load (API calls), no memory traffic on the CPU
//   pinned  a host memcpy into pinned staging first (pool_load's path): ~2.2 ms of CPU and
//           2 x 18.8 MB of memory traffic per load, which slows the CPU expert kernel ~7% at
//           100 loads/s against ~1% direct
// Registering the 289 GB of expert tensors takes ~100-125 s (2.2-2.9 GB/s, all of it in the
// driver: more threads, larger pieces or other flags do not change it, README step 189), so it
// runs on a background thread; the cache starts no load until it is done, and a process that
// ends before that stops it (it does not wait for it).
//
// At most 2 matrices are in flight per loader: copies queued on a die delay its other copies
// (the per-layer staging) whatever the stream's priority.
#pragma once

#include "clock.h"
#include "expert_log.h"
#include "expert_pool.h"
#include "model.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

// One loader's staging: pinned host and device buffers (two each, used in turn) and a stream.
struct LoadStage {
  int dev = -1;
  hipStream_t s = nullptr;
  uint8_t* host[2] = {nullptr, nullptr};
  uint8_t* dstage[2] = {nullptr, nullptr};
  hipEvent_t free[2] = {nullptr, nullptr};  // the copy and unpack out of buffer b are done
  int next = 0;
};
// priority: hipDeviceGetStreamPriorityRange's least (numerically greatest) for background loads
LoadStage load_stage_create(int dev, size_t matrix_bytes, int priority);
void load_stage_free(LoadStage& st);
// Queue the load of expert e of layer l into `slot` of `pool` (current device = st.dev); returns
// once the host side is done (the GPU side completes in order on st.s). direct: l's expert
// tensors are registered (register_expert_tensors).
void load_expert(LoadStage& st, ExpertPool& pool, int slot, const Layer& l, int e, bool direct);

// Registers every loaded layer's expert tensors with HIP (read-only; neighbouring tensors'
// page-aligned ranges merged), in 64 MB pieces so no call holds the memory-map lock for long; a
// copy from the registered memory must not span two pieces (load_expert splits it). Returns the
// bytes registered, 0 on failure. stop: checked before every piece; once it is set, what was
// registered is unregistered again and the result is 0 (the process is ending).
size_t register_expert_tensors(const Model& m, const std::atomic<bool>* stop = nullptr);
// undoes it (every piece); the number of pieces unregistered
size_t unregister_expert_tensors();

// One loader thread per die, each with its own LoadStage, fed by a queue.
class ExpertLoader {
 public:
  struct Request {
    int die;  // index into pools
    int slot, layer, expert;
    // served before the requests that are not (README step 231: a prompt's loads before the
    // cache's swaps, one queue and one stream per die)
    bool urgent = false;
    int group = -1;                    // --trace: the loads of one layer of a prompt (Runtime::LoadGroup)
    Clock::time_point submitted = {};  // set by submit()
  };
  // direct: register the expert tensors on a background thread and use the direct path once
  // they are (pinned until then); false: always pinned
  ExpertLoader(const Model& m, std::vector<ExpertPool*> pools, bool direct);
  ~ExpertLoader();
  void submit(const Request& r);
  // blocks until registering is over (true: direct loads from now on)
  bool wait_direct();
  // requests whose copy and unpack have finished since the last call (served from the queue)
  std::vector<Request> take_done();
  bool direct_ready() const { return registered.load(); }
  // --trace (README step 86): each served load, its die and host times from taking it to its
  // copies and unpack completing (collected only once trace_on is set); a die's are in order
  struct LoadSpan { int die, layer, expert; Clock::time_point a, b; int group; Clock::time_point submitted; };
  std::atomic<bool> trace_on{false};
  std::vector<LoadSpan> take_trace();

 private:
  const Model& m;
  std::vector<ExpertPool*> pools;
  std::vector<int> layers;  // layers with experts
  std::vector<std::thread> workers;
  std::thread reg_thread;
  std::mutex mu;
  std::mutex free_mu;  // the threads free their GPU objects one at a time
  std::condition_variable cv;
  std::vector<std::deque<Request>> queues;
  std::vector<Request> done;  // finished, not yet taken (guarded by mu)
  std::vector<LoadSpan> spans;  // (guarded by mu)
  std::atomic<bool> stop{false}, registered{false};
  void work(int die);       // a worker thread: work_loop, ending the process with a message if it throws
  void work_loop(int die);
};
