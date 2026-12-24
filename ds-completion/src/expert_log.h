// The experts' moves as a text log (--log-experts FILE; docs/experts.md, "The log"): a line per
// event, tab-separated: ms since the log was opened, the event, die, slot, layer, expert, why.
//   place   startup: the placement put the pair into the slot (and into the table)
//   out     the pair leaves the table (why: lend, swap, layer-done; adopt: its slot becomes a
//           borrowed one; moved: the home die's pair runs from a borrowed slot for its layer,
//           its own slot keeps it)
//   load    a load of the pair into the slot is queued (why: prompt, back, swap)
//   done    the load's copy and unpack are finished (the loader's thread, its own time)
//   in      the pair enters the table at the slot (why: prompt, back, swap, home; adopt: a
//           prompt's pair that is there already stays, the slot is the cache's from now on)
//   mark    a point in the run: why says which, layer and expert carry its numbers
// Written by the runtime's thread and the loaders' threads; nothing is written, and no time is
// taken, without the option.
#pragma once

#include "clock.h"

#include <cstdio>
#include <mutex>

struct ExpertLog {
  FILE* f = nullptr;
  std::mutex mu;
  Clock::time_point t0 = Clock::now();
  void ev(const char* what, int die, int slot, int layer, int expert, const char* why = "") {
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    std::lock_guard<std::mutex> lk(mu);
    fprintf(f, "%.3f\t%s\t%d\t%d\t%d\t%d\t%s\n", ms, what, die, slot, layer, expert, why);
  }
  void mark(const char* why, int a = -1, int b = -1) { ev("mark", -1, -1, a, b, why); }
};
// the process's log, or null (set by Runtime from RtOptions::expert_log before the pools are filled)
extern ExpertLog* g_expert_log;
