// Which rows of the Engram table a position reads (README step 171; the hash was in forward.cpp
// until then), and EngramReader, which reads them from the table as floats. The GPU runtime
// (src/rt.cpp, src/rt_prefill.cpp) uses both; the CPU reference path used the hash until README
// step 194. The rows' bytes are decoded by mxfp8_to_float (model.h).
#pragma once

#include "model.h"

#include <cstdint>
#include <vector>

// The engram table rows (absolute, n_cols of them) for the token at position q of `hist`
// (all tokens so far, including q), for engram slot e.
std::vector<int32_t> engram_rows(const Hparams& hp, const std::vector<int32_t>& hist, int e, int q);

// A token's rows of one slot from the model's table, as floats. The bytes come by pread from the
// page cache: through the mapping, nearly every row was a minor page fault (~7 us each, ~200 per
// 5-token fetch; README step 73). The mapping is read when the table's file is not known or a
// pread comes back short.
class EngramReader {
 public:
  explicit EngramReader(const Model& m);
  // the token at position q of hist (as engram_rows), slot e: dst [hp.engram_cols()][hp.engram_dim]
  void token(const std::vector<int32_t>& hist, int e, int q, float* dst);

 private:
  const Model& m;
  size_t tab_off = 0, row_bytes;  // (not the tensor's nb[1]: model.h)
  int tab_fd;
  std::vector<char> row;
};
