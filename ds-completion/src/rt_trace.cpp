// The runtime's observability: the startup memory ledger, --profile's groups and the CPU's misses
// folded into them, and --trace (README step 51). The forward itself is in rt.cpp; it calls
// mark() at each group's start and the trace_* hooks around a step.
#include "rt.h"

#include "mxfp4.h"

#include "rt_internal.h"

#include <cstring>

static constexpr int kTraceGather = 5;  // the gather stream's row in a trace (1-3: host, die 0, steps; 10+, 20+: the dies)

void Runtime::mem_mark(const char* phase) {
  std::vector<size_t> used;
  int cur;
  CHECK(hipGetDevice(&cur));
  if (mem_total.empty()) mem_total.assign(mem_devs.size(), 0);
  for (size_t i = 0; i < mem_devs.size(); i++) {
    size_t fr, tot;
    CHECK(hipSetDevice(mem_devs[i]));
    CHECK(hipMemGetInfo(&fr, &tot));
    used.push_back(tot - fr);
    mem_total[i] = tot;
  }
  CHECK(hipSetDevice(cur));
  mem_snaps.push_back({phase, used});
}

// one line per phase: GB per device (and, for the expert dies, what it would hold in expert slots)
void Runtime::mem_report() const {
  if (mem_snaps.empty()) return;
  const double slot = 3.0 * (double)mxfp4_bytes((size_t)hp.n_embd * hp.n_ff_exp);  // an expert slot: gate + up + down in mxfp4
  fprintf(stderr, "# GPU memory (GB; the driver's used memory after each startup phase; expert slot = %.1f MB):\n", slot / 1e6);
  fprintf(stderr, "#   %-62s", "phase");
  for (int d : mem_devs) fprintf(stderr, "  GPU %d", d);
  fprintf(stderr, "\n");
  for (size_t p = 0; p < mem_snaps.size(); p++) {
    fprintf(stderr, "#   %-62s", mem_snaps[p].first.c_str());
    for (size_t i = 0; i < mem_devs.size(); i++) {
      const double b = (double)mem_snaps[p].second[i] - (p ? (double)mem_snaps[p - 1].second[i] : 0.0);
      fprintf(stderr, " %6.2f", b / 1e9);
    }
    fprintf(stderr, "\n");
  }
  fprintf(stderr, "#   %-62s", "free");
  for (size_t i = 0; i < mem_devs.size(); i++) fprintf(stderr, " %6.2f", (double)(mem_total[i] - mem_snaps.back().second[i]) / 1e9);
  fprintf(stderr, "\n#   %-62s", "total");
  for (size_t i = 0; i < mem_devs.size(); i++) fprintf(stderr, " %6.2f", (double)mem_total[i] / 1e9);
  fprintf(stderr, "\n");
  // The same "free" as the kernel counts it. The driver's count above leaves out the page tables
  // that registering the expert tensors writes into every die (README step 201: 0.3 to 0.6 GB
  // each; step 320). Read now: lower still once a registration that is not over ends (the
  // loader prints the numbers again then).
  std::vector<size_t> kf(mem_devs.size());
  int cur;
  CHECK(hipGetDevice(&cur));
  bool ok = true;
  for (size_t i = 0; i < mem_devs.size() && ok; i++) {
    size_t df;
    ok = gpu_free_bytes(mem_devs[i], &kf[i], &df);
  }
  CHECK(hipSetDevice(cur));
  if (!ok) return;
  fprintf(stderr, "#   %-62s", "free by the kernel's count (less: the page tables, step 201)");
  for (size_t f : kf) fprintf(stderr, " %6.2f", (double)f / 1e9);
  fprintf(stderr, "\n");
}

// profile: each layer's GPU wait for the CPU (its "ffn.wait_for_cpu_experts" interval) next to
// what the CPU had to do there, folded into the histogram (call once the step's marks are done)
void Runtime::fold_misses() {
  for (const MissRec& r : miss_recs) {
    float w = 0;
    if (r.mark >= 0 && r.mark + 1 < (int)marks.size()) CHECK(hipEventElapsedTime(&w, marks[r.mark].second, marks[r.mark + 1].second));
    const int mb = r.M == 1 ? 0 : r.M <= 3 ? 1 : r.M <= 6 ? 2 : 3;
    const int db = r.distinct <= 4 ? r.distinct : r.distinct <= 7 ? 5 : 6;
    MissCell& c = miss_hist[mb][db];
    c.n++;
    c.pairs += r.pairs;
    c.cpu_ms += r.cpu_ms;
    c.wait_ms += w;
  }
  miss_recs.clear();
}

void Runtime::set_trace(const std::string& path) {
  trace_path = path;
  profile = true;
  trace_epoch = Clock::now();
  if (cache && cache->loader_ptr()) cache->loader_ptr()->trace_on = true;  // README step 86
  CHECK(hipEventCreate(&tr_staged));
  CHECK(hipEventCreate(&home_base));
  for (hipEvent_t& e : tr_staged_half) CHECK(hipEventCreate(&e));
  die_trace.resize(dies.size());
  for (size_t i = 0; i < dies.size(); i++) {
    DieTrace& t = die_trace[i];
    t.st = dies[i].st ? dies[i].st : s_local;
    CHECK(hipSetDevice(dies[i].dev));
    CHECK(hipEventCreate(&t.base));
  }
  CHECK(hipSetDevice(opt.gpu));
  if (split_head) trace_split_head();
}

void Runtime::trace_host(const char* name, Clock::time_point a, Clock::time_point b, int tid, const std::string& args) {
  if (trace_path.empty()) return;
  trace_evs.push_back({name, tid, trace_us(a), std::chrono::duration<double, std::micro>(b - a).count(), args});
}

hipEvent_t Runtime::trace_ev(DieTrace& t) {
  if (t.used == t.pool.size()) {
    hipEvent_t e;
    CHECK(hipEventCreate(&e));
    t.pool.push_back(e);
  }
  return t.pool[t.used++];
}

hipEvent_t Runtime::trace_begin(int die) {
  if (trace_path.empty()) return nullptr;
  DieTrace& t = die == kGather ? gather_trace : die_trace[die];
  hipEvent_t e = trace_ev(t);
  CHECK(hipEventRecord(e, die == kGather ? s_gather : t.st));
  return e;
}

void Runtime::trace_end(int die, hipEvent_t a, const std::string& name) {
  if (!a) return;
  const hipEvent_t b = trace_begin(die);
  DieTrace::Span sp{-1, a, b, ""};
  sp.kind = DieTrace::other, sp.die = die, sp.name = name;
  (die == kGather ? gather_trace : die_trace[die]).spans.push_back(sp);
}

// the home die's own part is the main stream's group "head"
void Runtime::trace_split_head() {
  split_head->on_span = [this, open = std::map<std::pair<int, bool>, hipEvent_t>()](int dev, bool gathering, bool begin) mutable {
    int die = kGather;
    for (size_t i = 0; i < dies.size() && !gathering; i++)
      if (dies[i].dev == dev) die = (int)i;
    hipEvent_t& a = open[{dev, gathering}];
    if (begin) a = trace_begin(die);
    else trace_end(die, a, std::string(trace_drafting ? "draft.head" : "head") + (gathering ? ": rows of GPU " + std::to_string(dev) : ""));
  };
}

// every span recorded since the last call. The home die's streams are placed by one of its events
// whose time on the host's clock is known, the other dies' by their own (trace_step_begin)
void Runtime::trace_spans(hipEvent_t home_ev, double home_us, std::vector<TraceBlock>* blocks) {
  auto add = [&](DieTrace& t, hipEvent_t base, double base_us, int tid) {  // (current device = the stream's)
    for (const DieTrace::Span& sp : t.spans) {
      float a, d;
      CHECK(hipEventSynchronize(sp.b));
      CHECK(hipEventElapsedTime(&a, base, sp.a));
      CHECK(hipEventElapsedTime(&d, sp.a, sp.b));
      std::string name = sp.kind == DieTrace::experts    ? "experts"
                         : sp.kind == DieTrace::rows_out ? "rows to the host"
                         : sp.kind == DieTrace::rows_in  ? "rows of GPU " + std::to_string(dies[sp.die].dev)
                                                         : sp.name;
      if (sp.L >= 0) name += " L" + std::to_string(sp.L) + (sp.half < 0 ? "" : sp.half ? " B" : " A");
      if (blocks && sp.unit >= 0) blocks->push_back({trace_evs.size(), sp.unit, sp.die, sp.kind, sp.issued_us});
      trace_evs.push_back({name, tid, base_us + a * 1000.0, d * 1000.0, sp.args});
    }
    t.spans.clear();
  };
  for (size_t i = 0; i < die_trace.size(); i++) {
    CHECK(hipSetDevice(dies[i].dev));
    if (dies[i].st) add(die_trace[i], die_trace[i].base, die_trace[i].base_us, 10 + (int)i);
    else add(die_trace[i], home_ev, home_us, 10 + (int)i);
  }
  CHECK(hipSetDevice(opt.gpu));
  add(gather_trace, home_ev, home_us, kTraceGather);
}

void Runtime::trace_home(const char* name) {
  if (trace_path.empty()) return;
  home_marks.emplace_back(name, trace_ev(home_trace));
  CHECK(hipEventRecord(home_marks.back().second, s));
}

void Runtime::trace_home_done() {
  if (home_marks.empty()) return;
  const double end = trace_us();  // the last mark's time: the host was waiting for it
  double at = 0;
  for (size_t i = 0; i < home_marks.size(); i++) {
    float ms;
    CHECK(hipEventElapsedTime(&ms, home_marks[i].second, home_marks.back().second));
    const double t = end - ms * 1000.0;
    if (i) trace_evs.push_back({home_marks[i - 1].first, 2, at, t - at, ""});
    at = t;
  }
  home_marks.clear();
  home_trace.used = 0;
}

// at a step's start: a reference event on every die's expert stream. The other devices' streams
// are idle then, so the host waits for the event and reads its clock (exact to the wake-up); the
// home die's second stream shares die 0's clock and is placed from die 0's anchor at the end.
void Runtime::trace_step_begin() {
  if (trace_path.empty()) return;
  step_anchor_us = 1e300;
  trace_units = 0;
  gather_trace.used = 0;
  gather_trace.spans.clear();
  for (size_t i = 0; i < die_trace.size(); i++) {
    DieTrace& t = die_trace[i];
    t.used = 0;
    t.spans.clear();
    CHECK(hipSetDevice(dies[i].dev));
    CHECK(hipEventRecord(t.base, t.st));
  }
  for (size_t i = 0; i < die_trace.size(); i++) {
    if (!dies[i].st) continue;
    CHECK(hipEventSynchronize(die_trace[i].base));
    die_trace[i].base_us = trace_us();
  }
  CHECK(hipSetDevice(opt.gpu));
  home_base_us = -1;
  if (in_prefill) {  // (generation has the staged blocks for it, and no wait of the host is added there)
    CHECK(hipEventRecord(home_base, s));
    CHECK(hipEventSynchronize(home_base));
    home_base_us = trace_us();
  }
}

// at a step's end (its events have completed): die 0's groups per layer, the dies' expert spans
void Runtime::trace_step_end() {
  if (trace_path.empty() || marks.empty()) return;
  // each group ends where the next begins, so a layer's span (its groups in a row; the prompt's
  // two halves interleave, giving two per layer) contains them exactly and Perfetto nests them
  if (home_base_us >= 0) {
    float a;
    CHECK(hipEventElapsedTime(&a, home_base, marks[0].second));
    step_anchor_us = std::min(step_anchor_us, home_base_us + a * 1000.0);
  }
  const double t0 = step_anchor_us < 1e299 ? step_anchor_us : step_t0_us;
  std::vector<double> at(marks.size());
  for (size_t i = 0; i < marks.size(); i++) {
    float a;
    CHECK(hipEventElapsedTime(&a, marks[0].second, marks[i].second));
    at[i] = t0 + a * 1000.0;
  }
  if (step_anchor_us < 1e299 && !in_prefill)  // generation (anchored clocks): the issue-to-start lags
    for (size_t i = 0; i + 1 < marks.size(); i++) {
      const double dur = at[i + 1] - at[i], lag = at[i + 1] - mark_host[i + 1];
      gen_gpu_us += dur;
      const int b = lag < 0 ? 0 : lag < 30 ? 1 : lag < 100 ? 2 : lag < 300 ? 3 : lag < 1000 ? 4 : 5;
      lag_hist[b]++;
      if (lag < 30) {
        hb_total_us += dur;
        hb_by_next[marks[i + 1].first] += dur;
      }
    }
  std::vector<size_t> mark_ev(marks.size(), 0);  // each group's block in trace_evs
  for (size_t i = 0; i + 1 < marks.size(); i++) {
    const int L = mark_layer[i], P = mark_part[i];
    // a prompt chunk's half (README step 212): its front and its back of a layer are a span each
    const std::string half = P < 0 ? "" : P / 2 ? " B" : " A";
    if (L >= 0 && (i == 0 || mark_layer[i - 1] != L || mark_part[i - 1] != P)) {
      size_t j = i;
      while (j + 1 < marks.size() && mark_layer[j] == L && mark_part[j] == P) j++;
      trace_evs.push_back({"layer " + std::to_string(L) + (P < 0 ? "" : half + (P % 2 ? " back" : " front")), 2, at[i], at[j] - at[i], ""});
    }
    std::string name = marks[i].first;
    if (L >= 0) name += " L" + std::to_string(L) + half;
    mark_ev[i] = trace_evs.size();
    trace_evs.push_back({name, 2, at[i], at[i + 1] - at[i], ""});
  }
  std::vector<TraceBlock> blocks;
  trace_spans(marks[0].second, t0, &blocks);
  if (!blocks.empty()) trace_deps(blocks, mark_ev);
}

// The dependencies of a prompt's units, as the streams' waits in rt_moe.cpp state them:
//   die 0's dispatch (its last work: the lists and x into host memory) -> a die's experts
//   the rows of the unit before, taken from a die's host buffer        -> the die's rows to the host
//   a die's rows to the host                                           -> those rows into die 0
//   die 0's sum of the unit before (the rows' buffer is one)           -> the first rows into die 0
//   the last rows into die 0                                           -> die 0's sum ("ffn.add")
// Each is an arrow. A block also waits for two things that are not arrows: the block before it on
// its stream (a stream runs in order, whether or not the data is needed) and the host putting it
// there. The block's args say how long before its start each of them was ready, and "held by" is
// the one that was ready last: what the block started after, where an arrow alone only says what
// it needs. Times of two dies are on one scale to some tens of microseconds, so an input can seem
// ready a little after the start.
void Runtime::trace_deps(const std::vector<TraceBlock>& blocks, const std::vector<size_t>& mark_ev) {
  auto end_of = [&](size_t ev) { return trace_evs[ev].ts + trace_evs[ev].dur; };
  auto input = [&](const char* name, size_t from) { return TraceInput{name, end_of(from), (long)from, name}; };
  auto no_arrow = [](const char* name, double ready) { return TraceInput{name, ready, -1, nullptr}; };
  // the units' blocks: die 0's by its marks, the dies' and the gather stream's
  std::map<int, size_t> dispatch, sum;           // [unit] a mark
  std::map<std::pair<int, int>, size_t> out, in;  // [unit, die] a block of trace_evs
  std::map<int, size_t> last_in;                 // [unit]
  for (size_t i = 0; i + 1 < marks.size(); i++) {
    if (mark_unit[i] < 0) continue;
    if (!strcmp(marks[i].first, "ffn.dispatch")) dispatch[mark_unit[i]] = i;
    if (!strcmp(marks[i].first, "ffn.add")) sum[mark_unit[i]] = i;
  }
  for (const TraceBlock& b : blocks) {
    if (b.kind == DieTrace::rows_out) out[{b.unit, b.die}] = b.ev;
    if (b.kind == DieTrace::rows_in) in[{b.unit, b.die}] = b.ev, last_in[b.unit] = b.ev;  // (in the stream's order)
  }
  const TraceBlock* prev = nullptr;
  for (const TraceBlock& b : blocks) {  // stream by stream, in order
    std::vector<TraceInput> need;
    if (b.kind == DieTrace::experts) {
      if (auto it = dispatch.find(b.unit); it != dispatch.end()) need.push_back(input("staged by die 0", mark_ev[it->second]));
    } else if (b.kind == DieTrace::rows_out) {
      if (auto it = in.find({b.unit - 1, b.die}); it != in.end()) need.push_back(input("host buffer free", it->second));
    } else {
      if (auto it = out.find({b.unit, b.die}); it != out.end()) need.push_back(input("the die's rows", it->second));
      const bool first = !prev || trace_evs[prev->ev].tid != trace_evs[b.ev].tid || prev->unit != b.unit;
      if (auto it = sum.find(b.unit - 1); first && it != sum.end()) need.push_back(input("die 0's rows buffer free", mark_ev[it->second]));
    }
    if (prev && trace_evs[prev->ev].tid == trace_evs[b.ev].tid) need.push_back(no_arrow("own stream", end_of(prev->ev)));
    need.push_back(no_arrow("issued by the host", b.issued_us));
    trace_inputs(b.ev, need);
    prev = &b;
  }
  for (const auto& [unit, i] : sum) {
    auto it = last_in.find(unit);
    if (it == last_in.end() || i == 0) continue;
    // (the group before the sum is die 0's wait: its stream was free when that began)
    const bool waits = !strcmp(marks[i - 1].first, "ffn.wait_for_gpu_experts");
    trace_inputs(mark_ev[i], {input("the last rows", it->second),
                              no_arrow("own stream", waits ? trace_evs[mark_ev[i - 1]].ts : trace_evs[mark_ev[i]].ts),
                              no_arrow("issued by the host", mark_host[i])});
  }
}

// a block's inputs: their arrows, and in its args when each was ready and which was the last
void Runtime::trace_inputs(size_t to, const std::vector<TraceInput>& in) {
  const double start = trace_evs[to].ts;
  const TraceInput* last = &in[0];
  std::string ready;
  char num[32];
  for (const TraceInput& i : in) {
    if (i.ready > last->ready) last = &i;
    snprintf(num, sizeof num, "\":%.1f", start - i.ready);
    ready += (ready.empty() ? "\"" : ",\"") + i.name + num;
    if (i.from >= 0) trace_flows.push_back({i.arrow, (size_t)i.from, to, i.ready});
  }
  std::string& args = trace_evs[to].args;
  args += std::string(args.empty() ? "" : ",") + "\"held by\":\"" + last->name + "\",\"ready us before the start\":{" + ready + "}";
}

// The loads into the trace, and what depends on what among a prompt's:
//   the host's submission of a layer's loads -> each die's first of them
//   each die's last of them                  -> the layer ("prompt layer L")
// A layer waits for all of its loads, about 285: a die serves its own in order, so its last one
// stands for them. The other input of a die's first load is its queue (the load before it), of a
// layer the layer before it; neither is an arrow.
void Runtime::trace_loads(const std::vector<ExpertLoader::LoadSpan>& loads) {
  std::map<std::pair<int, int>, size_t> last;  // [group, die] its last load
  std::vector<long> prev(dies.size(), -1);     // [die] the load before
  auto end_of = [&](long ev) { return trace_evs[ev].ts + trace_evs[ev].dur; };
  for (const ExpertLoader::LoadSpan& l : loads) {
    const size_t ev = trace_evs.size();
    trace_host(("load L" + std::to_string(l.layer) + " e" + std::to_string(l.expert)).c_str(), l.a, l.b, 20 + l.die);
    if (l.group >= 0 && !last.count({l.group, l.die})) {
      std::vector<TraceInput> need = {{"submitted by the host", trace_us(l.submitted), trace_load_groups[l.group].submit, "submitted"}};
      if (prev[l.die] >= 0) need.push_back({"own queue", end_of(prev[l.die]), -1, nullptr});
      trace_inputs(ev, need);
    }
    if (l.group >= 0) last[{l.group, l.die}] = ev;
    prev[l.die] = (long)ev;
  }
  for (size_t g = 0; g < trace_load_groups.size(); g++) {
    const LoadGroup& lg = trace_load_groups[g];
    if (lg.user < 0) continue;  // (a prompt stopped before the layer ran)
    std::vector<TraceInput> need;
    for (int i = 0; i < (int)dies.size(); i++)
      if (auto it = last.find({(int)g, i}); it != last.end())
        need.push_back({"the loads on GPU " + std::to_string(dies[i].dev), end_of((long)it->second), (long)it->second, "loaded"});
    if (lg.before >= 0) need.push_back({"the layer before", end_of(lg.before), -1, nullptr});
    if (!need.empty()) trace_inputs(lg.user, need);
  }
}

void Runtime::trace_write() {
  if (trace_path.empty()) return;
  FILE* f = fopen(trace_path.c_str(), "w");
  if (!f) {
    fprintf(stderr, "# trace: cannot write %s\n", trace_path.c_str());
    return;
  }
  fprintf(f, "{\"traceEvents\":[\n");
  auto meta = [&](int tid, const std::string& name, bool first = false) {
    fprintf(f, "%s{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":%d,\"args\":{\"name\":\"%s\"}}", first ? "" : ",\n", tid, name.c_str());
  };
  meta(1, "host thread", true);
  meta(3, "steps (host)");
  meta(2, "GPU " + std::to_string(opt.gpu) + " main stream (dense part)");
  if (!gather_trace.pool.empty()) meta(kTraceGather, "GPU " + std::to_string(opt.gpu) + " rows from the other dies (gather stream)");
  for (size_t i = 0; i < dies.size(); i++)
    meta(10 + (int)i, "GPU " + std::to_string(dies[i].dev) + (!dies[i].st ? " experts (second stream)" : split_head ? " experts, its part of the head" : " experts"));
  if (cache && cache->loader_ptr()) {  // README step 86: the cache's background loads, per die
    for (size_t i = 0; i < dies.size(); i++) meta(20 + (int)i, "GPU " + std::to_string(dies[i].dev) + " cache loads (host view)");
    trace_loads(cache->loader_ptr()->take_trace());
  }
  if (prompt_loads.loader) {  // README step 216: the prompt's loads, per die (with a cache they are the cache loader's, above: step 231)
    for (size_t i = 0; i < dies.size(); i++) meta(20 + (int)i, "GPU " + std::to_string(dies[i].dev) + " prompt loads (host view)");
    trace_loads(prompt_loads.loader->take_trace());
  }
  // start and end rounded to 0.1 us each, so a span that ends where its parent ends still nests
  for (const TraceEv& e : trace_evs) {
    const double a = std::round(e.ts * 10) / 10, b = std::round((e.ts + e.dur) * 10) / 10;
    fprintf(f, ",\n{\"name\":\"%s\",\"ph\":\"X\",\"pid\":1,\"tid\":%d,\"ts\":%.1f,\"dur\":%.1f%s%s%s}", e.name.c_str(), e.tid, a,
            b - a, e.args.empty() ? "" : ",\"args\":{", e.args.c_str(), e.args.empty() ? "" : "}");
  }
  // the arrows (flow events): each end inside its block, 0.1 us from the edge, so that the viewer
  // finds the block; the start never after the end (two dies' clocks). An arrow that would leave
  // its first block for that is left out and counted: the clocks are wrong then, not by a little
  size_t left_out = 0;
  for (size_t i = 0; i < trace_flows.size(); i++) {
    const TraceFlow& w = trace_flows[i];
    const TraceEv &from = trace_evs[w.from], &to = trace_evs[w.to];
    const double b = std::round(to.ts * 10) / 10 + 0.1;
    const double a = std::min(b, std::round(w.leaves * 10) / 10 - 0.1);
    if (a < from.ts) {
      left_out++;
      continue;
    }
    fprintf(f, ",\n{\"name\":\"%s\",\"cat\":\"dep\",\"ph\":\"s\",\"id\":%zu,\"pid\":1,\"tid\":%d,\"ts\":%.1f}", w.name, i + 1, from.tid, a);
    fprintf(f, ",\n{\"name\":\"%s\",\"cat\":\"dep\",\"ph\":\"f\",\"bp\":\"e\",\"id\":%zu,\"pid\":1,\"tid\":%d,\"ts\":%.1f}", w.name, i + 1, to.tid, b);
  }
  fprintf(f, "\n]}\n");
  const bool bad = ferror(f);
  if (fclose(f) || bad) {  // (a full disk)
    fprintf(stderr, "# trace: writing %s failed: it is not whole\n", trace_path.c_str());
    return;
  }
  fprintf(stderr, "# trace: %zu events and %zu arrows in %s (open in ui.perfetto.dev)\n", trace_evs.size(), trace_flows.size() - left_out, trace_path.c_str());
  if (left_out) fprintf(stderr, "# trace: %zu arrows left out: they would end before their block began (the dies' clocks disagree)\n", left_out);
  if (gen_gpu_us > 0) {  // README step 65
    fprintf(stderr, "# GPU 0 issue-to-start lag per group (generation): <0 %ld, 0-30 us %ld, 30-100 %ld, 100-300 %ld, 300-1000 %ld, >1 ms %ld\n",
            lag_hist[0], lag_hist[1], lag_hist[2], lag_hist[3], lag_hist[4], lag_hist[5]);
    fprintf(stderr, "# host-bound estimate: %.1f of %.1f ms on GPU 0's stream (%.1f%%) in groups whose next group started within 30 us of being issued; by that group:",
            hb_total_us / 1e3, gen_gpu_us / 1e3, 100 * hb_total_us / gen_gpu_us);
    std::vector<std::pair<double, std::string>> v;
    v.reserve(hb_by_next.size());
    for (auto& [k, x] : hb_by_next) v.push_back({x, k});
    std::sort(v.rbegin(), v.rend());
    for (size_t i = 0; i < v.size() && i < 8; i++) fprintf(stderr, " %s %.1f", v[i].second.c_str(), v[i].first / 1e3);
    fprintf(stderr, " ms\n");
  }
}

void Runtime::mark(const char* group) {
  if (!profile) return;
  if (marks.size() == ev_pool.size()) {
    hipEvent_t e;
    CHECK(hipEventCreate(&e));
    ev_pool.push_back(e);
  }
  hipEvent_t e = ev_pool[marks.size()];
  if (marks.empty()) step_t0_us = trace_us();
  CHECK(hipEventRecord(e, s));
  marks.emplace_back(group, e);
  if (mark_layer.size() < marks.size()) mark_layer.resize(marks.size());
  mark_layer[marks.size() - 1] = cur_layer;
  if (mark_part.size() < marks.size()) mark_part.resize(marks.size());
  mark_part[marks.size() - 1] = cur_half < 0 ? -1 : cur_half * 2 + cur_part;
  if (mark_unit.size() < marks.size()) mark_unit.resize(marks.size());
  mark_unit[marks.size() - 1] = trace_unit();
  if (!trace_path.empty()) {
    if (mark_host.size() < marks.size()) mark_host.resize(marks.size());
    mark_host[marks.size() - 1] = trace_us();
  }
}

// after a decode step's end_step(), with or without the head: the profile's groups, the misses
// folded into them, the step's spans into the trace
void Runtime::step_stats() {
  if (profile) {
    last_groups.clear();
    for (size_t i = 0; i + 1 < marks.size(); i++) {
      float ms;
      CHECK(hipEventElapsedTime(&ms, marks[i].second, marks[i + 1].second));
      last_groups[marks[i].first] += ms;
    }
    fold_misses();
  }
  trace_step_end();
}
