// The output head with its rows split over the dies (--split-head; README steps 375, 376): each die holds a
// range of the matrix's rows and computes those tokens' logits. A row is computed alone, so every logit has the
// bits it has with the whole matrix on the home die. The activations go to the other dies through host memory.
//
// One call at a time: a call's work has to be done (its streams waited for) before the next.
#pragma once

#include "kernels.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

class SplitHead {
 public:
  // w: the matrix in host memory, bf16 [n_vocab][n_embd]. dies: (device, stream) of each, the home die first and
  // at least one more. gather: a second stream of the home die. max_m: the most rows of activations in a call.
  // The current device is the home die, here and in every call.
  SplitHead(const uint16_t* w, int n_vocab, int n_embd, int max_m, const std::vector<std::pair<int, hipStream_t>>& dies, hipStream_t gather);
  ~SplitHead();
  SplitHead(const SplitHead&) = delete;
  SplitHead& operator=(const SplitHead&) = delete;

  // x [M][n_embd] -> y [M][n_vocab], both on the home die; y is whole for what follows on the home die's stream.
  // partial: the home die's scratch for its rows, M * n_vocab floats are enough
  void logits(const float* x, int M, float* y, float* partial);
  // each row's greatest logit (the lowest id on a tie, as k_argmax_rows), the second one and the row's hash without the
  // logits coming home: greedy issues the work, greedy_picks waits for every die and returns the whole rows' ones
  void greedy(const float* x, int M, float* partial);
  std::vector<RowPick> greedy_picks(int M);

  // for a trace; called where a part's work begins and ends on its stream, whose device is current.
  // dev: the die whose rows they are, never the home die; gathering: their way into y, on `gather`
  std::function<void(int dev, bool gathering, bool begin)> on_span;

 private:
  struct Part {
    int dev = 0, r0 = 0, n = 0;  // its rows: r0 .. r0 + n - 1
    hipStream_t st = nullptr;
    uint16_t* w = nullptr;
    float* y = nullptr;        // [max_m][n]
    RowPick *best = nullptr, *h_best = nullptr;
    // the other dies' only
    float *x = nullptr, *partial = nullptr;
    float *h_y = nullptr, *y_home = nullptr;  // its logits on their way home, and there
    hipEvent_t done = nullptr;                // they are in h_y
  };
  int V, E, home;
  std::vector<Part> parts;  // [0]: the home die's
  hipStream_t gather;
  float* h_x = nullptr;
  hipEvent_t staged = nullptr, gathered = nullptr;
  void compute(const float* x, int M, float* partial);  // every die's rows into its y
};
