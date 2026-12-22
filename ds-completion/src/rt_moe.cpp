// A layer's experts (README steps 14-17, 21, 31, 97): moe_launch queues the GPU's part (the
// router, the dispatch of each token's experts to the dies and the CPU, the staging copy to the
// host, the dies' experts, the shared expert); moe_finish does the host's part (the CPU's
// experts, the copies back) and the sum. Called from the layer's block (rt.cpp: block_pre,
// block_post), which may run another unit's attention between the two.
#include "rt.h"

#include "cpu_moe.h"
#include "kernels.h"

#include <algorithm>
#include <set>
#include <string>

#include "rt_internal.h"

// the GPU part: router, dispatch, staging to the host, the dies' experts, the shared expert
void Runtime::moe_launch(int L, int M) {
  const LayerW& w = W[L];
  const int E = hp.n_embd, F = hp.n_ff_exp, KE = hp.n_expert_used;
  const float* xin = d_moe.x;  // [M][E]
  mark("ffn.router");
  k_gemv_f32_m(w.gate_inp, hp.n_expert, E, xin, M, router_logits, partial, s, f32_row_stride(E));
  k_router(router_logits, w.gate_bias, hp.n_expert, KE, hp.expert_weights_norm, hp.expert_weights_scale, rids, rw, s, M,
           kMoeIdStride);
  if (route_log)  // ids and weights next to each other per token and layer: [ids 8 | weights 8]
    for (int t = 0; t < M; t++) {
      int* dst = d_route + ((size_t)t * hp.n_layer + L) * 16;
      CHECK(hipMemcpyAsync(dst, rids + (size_t)t * kMoeIdStride, KE * sizeof(int), hipMemcpyDeviceToDevice, s));
      CHECK(hipMemcpyAsync(dst + 8, rw + (size_t)t * kMoeIdStride, KE * sizeof(float), hipMemcpyDeviceToDevice, s));
    }
  // split every token's experts by where they live, and stage the lists + x to the host in one
  // copy (the CPU and the other dies read it there)
  const int n_dies = (int)dies.size();
  if (cur_half >= 0) trace_half_unit[cur_half] = trace_units++;
  mark("ffn.dispatch");
  // a short forward (decode, verify): see below. Its lists go next to x (README step 97), so one
  // copy stages both; moe_finish moves the pointers back
  early_gather = s_gather && cur_half < 0 && M <= kEarlyGatherMaxM;  // (no placement: no dies, no gather stream)
  if (early_gather) {
    d_moe.lists = (MoeList*)((char*)d_moe.lists + short_lists_off());
    h_moe.lists = (MoeList*)((char*)h_moe.lists + short_lists_off());
  }
  k_moe_dispatch(rids, rw, KE, d_table ? d_table + (size_t)L * hp.n_expert : nullptr, n_dies, d_moe.lists, M, s, canon_where);
  if (n_dies) CHECK(hipEventRecord(ev_dispatched, s));
  const size_t lists_bytes = (size_t)M * kMoeListStride * sizeof(MoeList);  // this forward's tokens only
  // the staged block of a short forward: the lists' kEarlyGatherMaxM slots and x, contiguous
  const size_t short_bytes = moe_lists_bytes - short_lists_off() + (size_t)M * E * 4;
  if (early_gather) {
    CHECK(hipMemcpyAsync(h_moe.lists, d_moe.lists, short_bytes, hipMemcpyDeviceToHost, s));
  } else {
    CHECK(hipMemcpyAsync(h_moe.lists, d_moe.lists, lists_bytes, hipMemcpyDeviceToHost, s));
    CHECK(hipMemcpyAsync(h_moe.x, d_moe.x, (size_t)M * E * 4, hipMemcpyDeviceToHost, s));
  }
  CHECK(hipEventRecord(ev_staged, s));
  if (!trace_path.empty()) CHECK(hipEventRecord(tr_stg(), s));
  constexpr int LS = kMoeListStride * (int)(sizeof(MoeList) / 4);  // a token's lists, in ints
  auto sel = [&](const MoeList* lists, int die) {  // die `die`'s list of every token
    return ExpertSel{lists[die].ids, lists[die].w, &lists[die].count, LS};
  };
  // a short forward (decode, verify): the copies back to the home die are issued here, while the
  // host is ahead of the GPU, a bound of rows each (canon: every pair could be on one die) instead
  // of the counts the host learns after staging; HIP calls there would delay the CPU's experts.
  // canon: early_rows_per_tok rows per token (step 97), and only the copy to the host is issued
  // here: the one into the home die waits for the counts (dies_copy_back, step 307)
  const size_t n_early = (size_t)early_rows(M);
  for (int i = 0; i < n_dies; i++) {
    Die& d = dies[i];
    if (!d.st) {  // the home die: its lists on the second stream, next to the shared expert
      CHECK(hipStreamWaitEvent(s_local, ev_dispatched, 0));
      hipEvent_t tr_a = nullptr;
      if (!trace_path.empty()) CHECK(hipEventRecord(tr_a = trace_ev(i), s_local));
      // (step 359) a prompt's layer with none of its pairs here (the loads took them, step 219): every
      // count is 0 and no row would be read; the kernels still quantized x and the activations of
      // M * k entries and started a block per entry and group of rows, next to die 0's own work
      if (opt.canon && ll.home_idle)
        ;
      else if (opt.canon)
        fp4_moe_canon_rows(d.pool.view, xin, sel(d_moe.lists, i), KE, M, hp.swiglu_clamp[L], place_rows(i), d.scratch, s_local);
      else
        fp4_moe_chunk(d.pool.view, xin, sel(d_moe.lists, i), KE, M, hp.swiglu_clamp[L], d.y_home, d.scratch, s_local);
      CHECK(hipEventRecord(ev_local, s_local));
      if (tr_a) {
        hipEvent_t tr_b = trace_ev(i);
        CHECK(hipEventRecord(tr_b, s_local));
        die_trace[i].spans.push_back({L, tr_a, tr_b, "", cur_half, DieTrace::experts, i, -1, 0});
      }
      continue;
    }
    // another die: starts when the block is in host memory, no host involvement
    const MoeList* dl = (const MoeList*)(d.d_in + (early_gather ? short_lists_off() : 0));  // as on the home die
    const float* dx = (const float*)(d.d_in + moe_lists_bytes);
    // (by value: a deferred launch runs when the buffers are the other half's)
    auto issue = [this, i, L, M, KE, E, sel, dl, dx, n_early, lists_bytes, short_bytes, d_in = d.d_in, d_y = d.d_y, h_y = d.h_y,
                  h_lists = h_moe.lists, h_x = h_moe.x, staged = ev_staged, early = early_gather, half = cur_half, unit = trace_unit()] {
      Die& d = dies[i];
      use(d);
      const double issued = trace_path.empty() ? 0 : trace_us();
      CHECK(hipStreamWaitEvent(d.st, staged, 0));
      hipEvent_t tr_a = nullptr;
      if (!trace_path.empty()) CHECK(hipEventRecord(tr_a = trace_ev(i), d.st));
      if (early) {
        CHECK(hipMemcpyAsync((void*)dl, h_lists, short_bytes, hipMemcpyHostToDevice, d.st));
      } else {
        CHECK(hipMemcpyAsync(d_in, h_lists, lists_bytes, hipMemcpyHostToDevice, d.st));
        CHECK(hipMemcpyAsync(d_in + moe_lists_bytes, h_x, (size_t)M * E * 4, hipMemcpyHostToDevice, d.st));
      }
      if (opt.canon) {  // the copy back waits for the counts (moe_finish), unless early
        fp4_moe_canon_rows(d.pool.view, dx, sel(dl, i), KE, M, hp.swiglu_clamp[L], d_y, d.scratch, d.st);
        if (early) {
          CHECK(hipMemcpyAsync(h_y, d_y, n_early * E * 4, hipMemcpyDeviceToHost, d.st));
          CHECK(hipEventRecord(d.done, d.st));
        }
      } else {
        fp4_moe_chunk(d.pool.view, dx, sel(dl, i), KE, M, hp.swiglu_clamp[L], d_y, d.scratch, d.st);
        CHECK(hipMemcpyAsync(h_y, d_y, (size_t)M * E * 4, hipMemcpyDeviceToHost, d.st));
        CHECK(hipEventRecord(d.done, d.st));
      }
      if (tr_a) {  // copy in and the kernel (fast: and the copy back)
        hipEvent_t tr_b = trace_ev(i);
        CHECK(hipEventRecord(tr_b, d.st));
        die_trace[i].spans.push_back({L, tr_a, tr_b, "", half, DieTrace::experts, i, unit, issued});
      }
      use_home();
    };
    // canon, a prompt's units: behind the copy back of the unit before, if that is still owed (Die, rt.h)
    if (opt.canon && !early_gather) d.launch_after_copy_back(issue);
    else issue();
    use_home();
    // without --canon a row per token, whatever the lists say: issued here. With --canon the rows
    // are the die's pairs, known from the lists: dies_copy_back issues the copies, by the counts
    if (early_gather && !opt.canon) {
      CHECK(hipStreamWaitEvent(s_gather, d.done, 0));
      // on the copy engine: these run during the CPU's experts (README step 84 tried kernels here)
      CHECK(hipMemcpyAsync(d.y_home, d.h_y, n_early * E * 4, hipMemcpyHostToDevice, s_gather));
    }
  }
  if (early_gather && !opt.canon) CHECK(hipEventRecord(ev_gathered, s_gather));
  mark("ffn.shared");
  quant(xin, E, A, M);
  gemv8(w.gate_sh, A, gate, 0, M);
  gemv8(w.up_sh, A, up, 0, M);
  k_swiglu(gate, up, hp.swiglu_clamp_sh[L], M * F, act, s);
  quant(act, F, B, M);
  gemv8(w.down_sh, B, ysh, 0, M);
}

// the host part: the CPU's experts, the dies' results back, the sum
void Runtime::moe_finish(int L, float* out, int M, Taps* taps) {
  const int E = hp.n_embd, KE = hp.n_expert_used, n_dies = (int)dies.size();
  // the host: the lists (counts for the statistics) and the CPU's misses
  auto t0 = Clock::now();
  CHECK(hipEventSynchronize(ev_staged));
  last.wait_ms += ms_since(t0);
  trace_host("wait for the staged block", t0, Clock::now(), 1);
  if (!trace_path.empty() && !marks.empty()) {  // die 0's clock vs the host's (above)
    CHECK(hipEventSynchronize(tr_stg()));
    const double now = trace_us();
    float el;
    CHECK(hipEventElapsedTime(&el, marks[0].second, tr_stg()));
    step_anchor_us = std::min(step_anchor_us, now - el * 1000.0);
  }
  if (!trace_path.empty()) trace_dies_experts(L, M);  // a trace: what each die ran, on its span
  // the place's rows of this chunk (canon): the counts are known now
  std::vector<int> n_rows(n_dies + 1, 0);
  for (int t = 0; t < M; t++) {
    const MoeList* lt = h_moe.lists + (size_t)t * kMoeListStride;
    for (int i = 0; i <= n_dies; i++) n_rows[i] += lt[i].count;
    for (int i = 0; i < n_dies; i++) {
      last.gpu_experts += lt[i].count;
      total_gpu_experts += lt[i].count;
    }
    last.cpu_experts += lt[n_dies].count;
    total_cpu_experts += lt[n_dies].count;
    if (in_prefill) {
      for (int i = 0; i < n_dies; i++) prompt_gpu_experts += lt[i].count;
      prompt_cpu_experts += lt[n_dies].count;
    }
  }
  if (cache && cache_observe) cache->observe(L, h_moe.lists, M, n_dies);
  const std::vector<char> more = dies_copy_back(M, n_rows);  // the copies to the host that waited for the counts
  // the host: the CPU's misses
  std::vector<char> has_cpu(M, 0);
  const size_t mk0 = marks.size();  // profile: the next mark is this layer's wait for the CPU
  const auto t_cpu0 = Clock::now();
  const int cpu_pairs = cpu_experts(L, M, has_cpu);
  const bool any_cpu = cpu_pairs > 0;
  // the CPU's rows to die 0 at once (README step 84: the profile's bookkeeping below used to run
  // first, in traced runs only, and counted as CPU time); in a trace their copy is its own group
  const auto t_cpu1 = Clock::now();
  if (any_cpu) {
    mark("ffn.cpu_rows_copy");
    // a short forward's: by die 0's own loads from the pinned buffer, not the copy engine, where it
    // queued behind the cache's background loads (a quarter of them waited 0.1-2 ms; README step
    // 84); a prompt chunk's (megabytes) stay on the copy engine
    void* dst = opt.canon ? (void*)place_rows(n_dies) : (void*)yr;
    const size_t bytes = (opt.canon ? (size_t)cpu_pairs : (size_t)M) * E * 4;
    if (M <= kEarlyGatherMaxM) k_copy16(dst, h_yr, bytes, s);
    else CHECK(hipMemcpyAsync(dst, h_yr, bytes, hipMemcpyHostToDevice, s));
  }
  const auto t_copied = Clock::now();
  // generation: the profile's histograms; a trace: the CPU's span, in a prompt chunk too (step 212)
  if (profile && (!in_prefill || !trace_path.empty())) report_cpu_experts(L, M, any_cpu, mk0, t_cpu0, t_cpu1, t_copied);
  // the dies' results, waited for in the stream
  if (n_dies) mark("ffn.wait_for_gpu_experts");
  dies_gather(M, n_rows, more);
  mark("ffn.add");
  if (opt.canon) {
    k_moe_combine(ysh, canon_rows, kChunk * KE, d_moe.lists, canon_where, KE, M, out, E, s);
    if (rows_side) CHECK(hipEventRecord(ev_combined, s));  // (step 350) the rows are read: the next unit's may come
  } else {
    for (int t = 0; t < M; t++) {  // fixed order: dies, then the CPU (if this token had misses)
      const float* parts[kMoeMaxDies + 1] = {};
      for (int i = 0; i < n_dies; i++) parts[i] = dies[i].y_home + (size_t)t * E;
      if (has_cpu[t]) parts[n_dies] = yr + (size_t)t * E;
      k_add_parts(ysh + (size_t)t * E, parts, n_dies + 1, out + (size_t)t * E, E, s);
    }
  }
  if (taps) {
    tap(taps, "router_w", rw, {KE, 1});  // (synchronizes the stream)
    Tap ti;
    ti.ne = {KE, 1};
    ti.i.resize(KE);
    CHECK(hipMemcpy(ti.i.data(), rids, KE * sizeof(int), hipMemcpyDeviceToHost));
    (*taps)["router_i"] = ti;
  }
  if (early_gather) {  // the lists' pointers back (moe_launch)
    d_moe.lists = (MoeList*)((char*)d_moe.lists - short_lists_off());
    h_moe.lists = (MoeList*)((char*)h_moe.lists - short_lists_off());
  }
}

// ------------------------------------------------------------------ the CPU's experts
// The experts of this forward that no die holds (the lists' last place), from the staged block
// into h_yr. --canon: a row per (token, expert) pair, compact in the lists' order; without it a
// row per token, the weighted sum. A chunk goes at once: each expert's rows are read once for all
// its tokens, with the same bits as token by token. has_cpu[t]: token t had any. Returns the
// number of pairs; 0: nothing ran
int Runtime::cpu_experts(int L, int M, std::vector<char>& has_cpu) {
  const int n_dies = (int)dies.size();
  std::vector<CpuMoeKernel::CpuRoute> routes(M > 1 ? M : 0);
  int pairs = 0;
  for (int t = 0; t < M; t++) {
    const MoeList& lc = h_moe.lists[(size_t)t * kMoeListStride + n_dies];
    if (M > 1) routes[t] = {lc.ids, lc.w, lc.count};
    has_cpu[t] = lc.count > 0;
    pairs += lc.count;
  }
  if (pairs == 0) return 0;
  mark("ffn.wait_for_cpu_experts");
  const auto t1c = Clock::now();
  const Layer& hl = m.layers[L];  // host tensors: the experts live in the mmap
  const CpuExperts ce{hl.gate_exps, hl.up_exps, hl.down_exps, hp.swiglu_clamp[L]};
  const MoeList& l0 = h_moe.lists[n_dies];  // a single token's
  if (M > 1) cpu_moe->forward_batch(ce, h_moe.x, M, routes.data(), opt.canon, h_yr);
  else if (opt.canon) cpu_moe->forward_canon_rows(ce, h_moe.x, l0.ids, l0.w, l0.count, h_yr);
  else cpu_moe->forward(ce, h_moe.x, l0.ids, l0.w, l0.count, h_yr);
  last.cpu_moe_ms += ms_since(t1c);
  return pairs;
}

// ------------------------------------------------------------------ the dies' rows, back to the home die
// An expert die's results reach the home die through host memory: a copy to the host on the die's
// stream, then one into the home die. Who issues which, by the kind of forward:
//   a short forward (early_gather: decode, verify) without --canon: moe_launch issued both, the
//     second on the gather stream (a row per token).
//   a short forward with --canon: moe_launch issued the first, a bound of rows
//     (early_rows_per_tok per token, step 97); dies_copy_back has the second issued when the
//     counts are known (step 307), and a die with more rows than the bound gets the rest here.
//   a prompt chunk without --canon: moe_launch issued the copy to the host (one row per token);
//     dies_gather issues the one into the home die.
//   a prompt chunk with --canon: both here, as the number of rows is known only from the lists.
// The home die's own experts wrote in place (ev_local).

// after the lists are on the host (n_rows: each die's rows of this forward): the copies to the host
// that moe_launch could not issue. Returns the dies of a short forward that had more rows
std::vector<char> Runtime::dies_copy_back(int M, const std::vector<int>& n_rows) {
  const int E = hp.n_embd, n_dies = (int)dies.size();
  const int n_early = early_rows(M);
  std::vector<char> more(n_dies, 0);
  if (opt.canon && early_gather)
    for (int i = 0; i < n_dies; i++) {
      Die& d = dies[i];
      if (!d.st || n_rows[i] <= n_early) continue;
      more[i] = 1;
      n_gather_more++;
      use(d);
      CHECK(hipMemcpyAsync(d.h_y + (size_t)n_early * E, d.d_y + (size_t)n_early * E, (size_t)(n_rows[i] - n_early) * E * 4,
                           hipMemcpyDeviceToHost, d.st));
      CHECK(hipEventRecord(d.done_more, d.st));
      use_home();
    }
  if (early_gather)
    for (const Die& d : dies) n_gather_dies += d.st != nullptr;
  // a short forward with --canon: each die's early rows into the home die, on the gather stream.
  // The copies run one after another there, each when its die is done, so the die with the
  // fewest rows goes first (it is done first, as a rule: a die's time grows with its pairs) and
  // the one with the most waits for nobody. Only the rows the die has; a die with none is left
  // out. The gather thread issues them (rt.h, GatherJob)
  if (opt.canon && early_gather) {
    std::vector<int> order;
    for (int i = 0; i < n_dies; i++)
      if (dies[i].st && n_rows[i]) order.push_back(i);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return n_rows[a] != n_rows[b] ? n_rows[a] < n_rows[b] : a < b; });
    {
      std::lock_guard<std::mutex> lk(gather_mu);
      gather_job.n = 0;
      for (const int i : order) {
        const int k = gather_job.n++;
        gather_job.dst[k] = place_rows(i);
        gather_job.src[k] = dies[i].h_y;
        gather_job.bytes[k] = (size_t)std::min(n_rows[i], n_early) * E * 4;
        gather_job.done[k] = dies[i].done;
      }
      gather_issued.store(false);
      gather_has = true;
      if (!gather_thr.joinable()) gather_thr = std::thread([this] { gather_loop(); });
    }
    gather_cv.notify_one();
  }
  if (opt.canon && !early_gather)
    for (int i = 0; i < n_dies; i++) {
      Die& d = dies[i];
      if (!d.st) continue;
      use(d);
      const bool tr = !trace_path.empty() && n_rows[i];
      const double issued = tr ? trace_us() : 0;
      if (rows_side) CHECK(hipStreamWaitEvent(d.st, d.taken, 0));  // (step 350) the unit before has left h_y
      hipEvent_t tr_a = nullptr;
      if (tr) CHECK(hipEventRecord(tr_a = trace_ev(i), d.st));
      if (n_rows[i]) CHECK(hipMemcpyAsync(d.h_y, d.d_y, (size_t)n_rows[i] * E * 4, hipMemcpyDeviceToHost, d.st));
      if (tr) {
        hipEvent_t tr_b = trace_ev(i);
        CHECK(hipEventRecord(tr_b, d.st));
        die_trace[i].spans.push_back({cur_layer, tr_a, tr_b, "", cur_half, DieTrace::rows_out, i, trace_unit(), issued});
      }
      CHECK(hipEventRecord(d.done, d.st));
      use_home();
      d.copy_back_issued();  // (runs the next unit's experts, if moe_launch held them)
    }
  return more;
}

// the gather thread (rt.h): issues each job's copies on the gather stream, then the event
void Runtime::gather_loop() {
  use_home();
  for (;;) {
    GatherJob j;
    {
      std::unique_lock<std::mutex> lk(gather_mu);
      gather_cv.wait(lk, [&] { return gather_has || gather_stop; });
      if (gather_stop) return;
      j = gather_job;
      gather_has = false;
    }
    try {
      for (int k = 0; k < j.n; k++) {
        CHECK(hipStreamWaitEvent(s_gather, j.done[k], 0));
        CHECK(hipMemcpyAsync(j.dst[k], j.src[k], j.bytes[k], hipMemcpyHostToDevice, s_gather));
      }
      CHECK(hipEventRecord(ev_gathered, s_gather));
    } catch (...) {
      gather_error = std::current_exception();  // the main thread throws it (dies_gather)
    }
    gather_issued.store(true);
  }
}

// queues on the main stream: wait for each die's rows and copy into the home die what is not there
void Runtime::dies_gather(int M, const std::vector<int>& n_rows, const std::vector<char>& more) {
  const int E = hp.n_embd, n_dies = (int)dies.size();
  const int n_early = early_rows(M);
  bool local = false;
  for (const Die& d : dies) local |= !d.st;
  if (local) CHECK(hipStreamWaitEvent(s, ev_local, 0));
  if (early_gather) {
    // --canon: the gather thread records ev_gathered; it had the whole of the CPU's experts for it
    while (!gather_issued.load()) __builtin_ia32_pause();
    if (gather_error) std::rethrow_exception(std::exchange(gather_error, nullptr));
    CHECK(hipStreamWaitEvent(s, ev_gathered, 0));
  }
  for (int i = 0; i < n_dies; i++)
    if (more[i]) {
      CHECK(hipStreamWaitEvent(s, dies[i].done_more, 0));
      CHECK(hipMemcpyAsync(place_rows(i) + (size_t)n_early * E, dies[i].h_y + (size_t)n_early * E,
                           (size_t)(n_rows[i] - n_early) * E * 4, hipMemcpyHostToDevice, s));
    }
  // step 350: a chunk's rows with --canon on the gather stream, each die's when it is done and
  // the die with the fewest rows first; the main stream waits for the last. The rows of the
  // unit before must have been read first: the buffer is the same
  const bool side = rows_side && opt.canon && !early_gather && s_gather;
  if (side) {
    while (!gather_issued.load()) __builtin_ia32_pause();  // (a short forward's job is on the stream)
    std::vector<int> order;
    for (int i = 0; i < n_dies; i++)
      if (dies[i].st) order.push_back(i);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return n_rows[a] != n_rows[b] ? n_rows[a] < n_rows[b] : a < b; });
    CHECK(hipStreamWaitEvent(s_gather, ev_combined, 0));
    for (const int i : order) {
      const bool tr = !trace_path.empty() && n_rows[i];
      const double issued = tr ? trace_us() : 0;
      CHECK(hipStreamWaitEvent(s_gather, dies[i].done, 0));
      hipEvent_t tr_a = nullptr;
      if (tr) CHECK(hipEventRecord(tr_a = trace_ev(gather_trace), s_gather));
      if (n_rows[i]) CHECK(hipMemcpyAsync(place_rows(i), dies[i].h_y, (size_t)n_rows[i] * E * 4, hipMemcpyHostToDevice, s_gather));
      if (tr) {
        hipEvent_t tr_b = trace_ev(gather_trace);
        CHECK(hipEventRecord(tr_b, s_gather));
        gather_trace.spans.push_back({cur_layer, tr_a, tr_b, "", cur_half, DieTrace::rows_in, i, trace_unit(), issued});
      }
      CHECK(hipEventRecord(dies[i].taken, s_gather));
    }
    CHECK(hipEventRecord(ev_rows_home, s_gather));
    CHECK(hipStreamWaitEvent(s, ev_rows_home, 0));
  }
  for (int i = 0; i < n_dies && !early_gather && !side; i++)
    if (dies[i].st) {
      CHECK(hipStreamWaitEvent(s, dies[i].done, 0));
      if (opt.canon) {
        if (n_rows[i]) CHECK(hipMemcpyAsync(place_rows(i), dies[i].h_y, (size_t)n_rows[i] * E * 4, hipMemcpyHostToDevice, s));
      } else {
        CHECK(hipMemcpyAsync(dies[i].y_home, dies[i].h_y, (size_t)M * E * 4, hipMemcpyHostToDevice, s));
      }
    }
}

// ------------------------------------------------------------------ what a run reports
// Called from moe_finish with --trace or --profile only; nothing here changes what is computed.

// a trace: each die's experts this layer (slots: one per expert), for its span (a prompt chunk's
// two halves interleave: the latest span of this layer and half)
void Runtime::trace_dies_experts(int L, int M) {
  const int n_dies = (int)dies.size();
  for (int i = 0; i < n_dies; i++) {
    std::vector<DieTrace::Span>& sps = die_trace[i].spans;
    size_t si = sps.size();
    while (si > 0 && (sps[si - 1].kind != DieTrace::experts || sps[si - 1].L != L || sps[si - 1].half != cur_half)) si--;
    if (si == 0) continue;
    std::set<int> slots;
    int pairs = 0;
    for (int t = 0; t < M; t++) {
      const MoeList& l = h_moe.lists[(size_t)t * kMoeListStride + i];
      for (int j = 0; j < l.count; j++) slots.insert(l.ids[j]);
      pairs += l.count;
    }
    sps[si - 1].args = "\"distinct experts\":" + std::to_string(slots.size()) + ",\"pairs\":" + std::to_string(pairs) +
                       ",\"tokens\":" + std::to_string(M);
  }
}

// the CPU's experts of one layer. Generation: a record for the profile's histograms and, with the
// cache, how well the prefetch would have predicted them. A trace: the CPU's span and its phases.
// mk0: the mark of this layer's wait for the CPU; t_cpu0 .. t_cpu1: the CPU's experts; t_copied:
// their rows' copy to the home die is issued
void Runtime::report_cpu_experts(int L, int M, bool any_cpu, size_t mk0, Clock::time_point t_cpu0, Clock::time_point t_cpu1,
                                 Clock::time_point t_copied) {
  const int n_dies = (int)dies.size();
  std::set<int> distinct;
  int pairs = 0;
  for (int t = 0; t < M; t++) {
    const MoeList& lc = h_moe.lists[(size_t)t * kMoeListStride + n_dies];
    for (int j = 0; j < lc.count; j++) distinct.insert(lc.ids[j]);
    pairs += lc.count;
  }
  if (!in_prefill) {
    miss_recs.push_back({M, (int)distinct.size(), pairs, any_cpu ? std::chrono::duration<double, std::milli>(t_cpu1 - t_cpu0).count() : 0.0,
                         any_cpu ? (int)mk0 : -1});
    if (cache) {  // the prefetch prediction (README step 52)
      if (prev_top.empty()) prev_top.assign(hp.n_layer, -1);
      const std::vector<int> f3 = cache->top_nonresident(L, 3);
      PredCell& pc = pred_hist[M == 1 ? 0 : M <= 3 ? 1 : M <= 6 ? 2 : 3];
      pc.layers++;
      if (distinct.empty()) {
        pc.wasted++;
      } else {
        pc.with_cpu++;
        pc.freq1 += !f3.empty() && distinct.count(f3[0]);
        bool any3 = false;
        for (int e : f3) any3 |= distinct.count(e) > 0;
        pc.freq3 += any3;
        pc.prev1 += prev_top[L] >= 0 && distinct.count(prev_top[L]);
      }
      std::map<int, int> uses;  // this forward's most used CPU expert of the layer, for the next
      for (int t = 0; t < M; t++) {
        const MoeList& lc = h_moe.lists[(size_t)t * kMoeListStride + n_dies];
        for (int j = 0; j < lc.count; j++) uses[lc.ids[j]]++;
      }
      int best = -1, bn = 0;
      for (auto& [e, n] : uses)
        if (n > bn) best = e, bn = n;
      prev_top[L] = best;
    }
  }
  if (any_cpu && !trace_path.empty()) {
    trace_host(("CPU experts L" + std::to_string(L) + half_tag()).c_str(), t_cpu0, t_cpu1, 1,
               "\"distinct experts\":" + std::to_string(distinct.size()) + ",\"pairs\":" + std::to_string(pairs) +
               ",\"tokens\":" + std::to_string(M));
    // its phases (README step 84; the last call of the layer: with M == 1 there is one), nested
    // (only if this layer's call set them: the fast one-token kernel does not, and step 212 found
    // a trace without --canon repeating the last chunk's phases on every generated token)
    const CpuMoeKernel::CallTimes& c = cpu_moe->last_call;
    if (c.t[0] >= t_cpu0 && c.t[4] <= t_cpu1) {
      char sp[64];
      trace_host("cpu.inputs", c.t[0], c.t[1], 1);
      snprintf(sp, sizeof sp, "\"thread spread us\":%.1f", c.gu_spread_us);
      trace_host("cpu.gate_up", c.t[1], c.t[2], 1, sp);
      trace_host("cpu.act", c.t[2], c.t[3], 1);
      snprintf(sp, sizeof sp, "\"thread spread us\":%.1f", c.d_spread_us);
      trace_host("cpu.down", c.t[3], c.t[4], 1, sp);
    }
    trace_host("issue the CPU rows' copy", t_cpu1, t_copied, 1);
    trace_host("profile bookkeeping", t_copied, Clock::now(), 1);
  }
}
