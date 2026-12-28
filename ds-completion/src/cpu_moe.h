// The routed experts of one layer on the CPU, in the canonical numerics (canon_dot.h):
// y_j = down_j(fq8(w_j * swiglu_clamp(gate_j(fq8 x), up_j(fq8 x)))) for every routed expert j, the
// same bits as fp4_moe_canon_rows on a GPU.
//
// Weights are read in place from the GGUF mmap (mxfp4: per 32 values one e8m0 scale byte and
// 16 bytes, low nibbles = values 0..15, high nibbles = 16..31). A block's sum is exact, so this is
// the reference's fp8_gemm/fp4_gemm up to the order of the fp32 additions. (ggml's CPU kernel
// instead re-quantizes the activations to int8, ~1e-2 off.)
#pragma once

#include "canon_dot.h"
#include "clock.h"
#include "ggml.h"

#include <cstdint>
#include <chrono>
#include <vector>

struct CpuExperts {
  // one layer's [K, N, n_expert] mxfp4 tensors (ggml layout: ne0 = K = input dim)
  const ggml_tensor *gate, *up, *down;
  float limit;  // swiglu clamp
};

class CpuMoeKernel {
 public:
  CpuMoeKernel(int n_embd, int n_ff, int k_max, int n_threads);
  // x [n_embd] (f32, not yet quantized), ids/w [k], in the canonical numerics (canon_dot.h):
  // every expert's output row [k][E] (bit-identical to fp4_moe_canon_rows' on a GPU), or their sum
  // in expert order
  void forward_canon_rows(const CpuExperts& L, const float* x, const int* ids, const float* w, int k, float* rows);
  void forward_canon(const CpuExperts& L, const float* x, const int* ids, const float* w, int k, float* y);
  // A prompt chunk's experts at once: token t's routed experts are routes[t] (x: [T][n_embd]).
  // Grouped by expert, so every expert's rows are read once for all its tokens; per (token,
  // expert) the arithmetic is forward_canon_rows', so the results are bit-identical. out: every
  // pair's row [in token order, then list order][E].
  struct CpuRoute { const int* ids; const float* w; int count; };
  void forward_batch(const CpuExperts& L, const float* x, int T, const CpuRoute* routes, float* out);
  // forward_batch's gate/up and down phases (README steps 56, 82; the same bits either way):
  // dynamic in pairs of 32-row tasks (the runtime), or static (each thread a contiguous range of
  // rows; bench-cpu-moe --decode). Static is fastest back to back but the slowest after the
  // runtime's idle wait for the GPU (it waits for the core that idled longest), and 2.2-2.6x
  // slower on prompt chunks.
  enum Sched { kDynamic, kStatic };
  Sched batch_sched = kDynamic;
  // forward_batch's time by phase (wall clock, ms, summed over calls; the master thread's view at
  // each loop's barrier) and its work: calls, pairs, experts, and experts by tokens (1, 2-3,
  // 4-7, 8-15, 16+)
  struct BatchStats {
    double prep = 0, inputs = 0, gate_up = 0, act = 0, down = 0;
    long calls = 0, pairs = 0, experts = 0, by_tokens[5] = {};
  } bstats;
  // the last call's phases (README step 84, for traces; forward_batch and forward_canon_rows): its
  // start and the ends of its input digits, gate + up, activation and down phases; per weight
  // phase the spread between the first and the last thread to finish its tasks, in us
  struct CallTimes {
    Clock::time_point t[5];
    double gu_spread_us = 0, d_spread_us = 0;
  } last_call;
  // control for the benchmark: the same tasks and rows, only reading the bytes
  uint64_t touch(const CpuExperts& L, const int* ids, int k);

 private:
  int E, F, n_threads;
  std::vector<Clock::time_point> t_end_gu, t_end_d;  // per thread (last_call)
  void fill_spreads(int nthr);
  std::vector<float> gate_out, up_out, act_q, down_out;  // scratch
  CanonAct x_c;
  std::vector<CanonAct> act_c;
  // forward_batch's scratch: as large as the largest call so far
  struct Pair { int tok, j; };            // a token's j-th expert
  struct Group { int e, first, n; };      // an expert and its pairs in b_order
  std::vector<Pair> b_pairs;
  std::vector<uint64_t> b_order;          // expert << 32 | pair, sorted
  std::vector<Group> b_groups;
  std::vector<const CanonAct*> b_gu_in, b_d_in;
  std::vector<float*> b_gate_to, b_up_to, b_down_to;
  std::vector<float> b_gate, b_up;
  std::vector<CanonAct> b_xc, b_ac;
};
