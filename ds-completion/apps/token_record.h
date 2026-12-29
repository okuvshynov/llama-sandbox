// The token record: for every token of a reply the hash of the logits it was chosen from and how near the choice was to
// another token. On by default (--no-token-record: off); a line per reply on stderr, and with --token-log FILE a line per token.
//
// What it is for: a reply shows a wrong computation only when it changes a token. The logits of a position have the same
// bits on every run, wherever the experts ran and however many drafts a step verified, so two runs' hashes show the first
// position where they differ, also when the token did not change. tests/token_diff.py compares.
//
// The file (tab-separated; it has the reply's token ids, so whoever has the tokenizer can read the reply):
//   R  request  prompt tokens  kept  hash of the prompt's ids  temp  top_p  seed  the most tokens  time of day
//   T  index  position  id  hash of the logits  margin  the other id  step  drafts verified  row  experts' uses on the CPU  ms
//   E  tokens  hash of all their hashes
// T, one per token, the end of sequence too: margin and the other id are SampleMargin's (sampler.h); step 0 is the prompt's last
// token, then a verify step or a token of the plain loop; row: which token of the step's chunk the logits followed; ms since the reply began.
#pragma once

#include "clock.h"
#include "sampler.h"

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <limits>
#include <stdexcept>
#include <string>

class TokenRecord {
 public:
  bool on = true;
  void open(const std::string& path) {
    f = fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("cannot write " + path);
  }
  ~TokenRecord() {
    if (f) fclose(f);
  }

  void begin(size_t prompt, size_t kept, uint64_t prompt_hash, const SamplerOptions& o, int most) {
    if (!on) return;
    n = 0, all = 0xcbf29ce484222325ull, least = {std::numeric_limits<double>::infinity(), -1}, least_n = -1;
    t0 = Clock::now();
    sampled = o.temp > 0;
    request++;
    if (!f) return;
    char at[32];
    const time_t now = time(nullptr);
    tm local;
    strftime(at, sizeof at, "%FT%T", localtime_r(&now, &local));
    fprintf(f, "R\t%ld\t%zu\t%zu\t%016" PRIx64 "\t%g\t%g\t%" PRIu64 "\t%d\t%s\n", request, prompt, kept, prompt_hash, o.temp, o.top_p, o.seed, most, at);
    fflush(f);
  }
  struct Step { long step; int drafts; int cpu_experts; };
  void token(uint64_t pos, int32_t id, uint64_t hash, const SampleMargin& near, const Step& s, int row) {
    if (!on) return;
    for (int b = 0; b < 64; b += 8) all = (all ^ ((hash >> b) & 0xff)) * 0x100000001b3ull;  // fnv-1a of the hashes, in order
    if (near.margin < least.margin) least = near, least_n = n, least_pos = pos, least_id = id;
    if (f) fprintf(f, "T\t%ld\t%" PRIu64 "\t%d\t%016" PRIx64 "\t%.6g\t%d\t%ld\t%d\t%d\t%d\t%.1f\n", n, pos, id, hash, near.margin, near.other, s.step, s.drafts, row,
                   s.cpu_experts, ms_since(t0));
    n++;
  }
  void step_done() {  // a process that dies leaves the steps before
    if (on && f) fflush(f);
  }
  void end() {
    if (!on || !n) return;
    if (f) fprintf(f, "E\t%ld\t%016" PRIx64 "\n", n, all), fflush(f);
    fprintf(stderr, "# logits: %ld tokens' hashes, together %016" PRIx64, n, all);
    if (least_n >= 0)
      fprintf(stderr, "; the nearest choice: token %ld (position %" PRIu64 "), id %d by %.3g%s before id %d", least_n, least_pos, least_id, least.margin,
              sampled ? " of the probability" : " of a logit", least.other);
    fprintf(stderr, "\n");
  }

 private:
  FILE* f = nullptr;
  bool sampled = false;
  long request = 0, n = 0, least_n = -1;
  uint64_t all = 0, least_pos = 0;
  int32_t least_id = -1;
  SampleMargin least{};
  Clock::time_point t0;
};
