#include "engram.h"

#include <unistd.h>

#include <stdexcept>

std::vector<int32_t> engram_rows(const Hparams& hp, const std::vector<int32_t>& hist, int e, int q) {
  // engram.py NgramHashState.forward: hash the 2..n-grams ending at position q
  const int n_gram = hp.engram_ngram, n_head = hp.engram_heads, n_cols = hp.engram_cols();
  const uint64_t pad = (uint64_t)hp.engram_token_map[hp.engram_pad];
  const uint64_t* mult = hp.engram_mult.data() + (size_t)e * n_gram;
  const uint64_t* primes = hp.engram_primes.data() + (size_t)e * n_cols;
  const uint64_t* offs = hp.engram_offsets.data() + (size_t)e * n_cols;
  uint64_t tok[kEngramMaxNgram];  // (Model::load refuses an n-gram size outside 1 .. kEngramMaxNgram)
  if (n_gram < 1 || n_gram > kEngramMaxNgram) throw std::logic_error("engram_rows: the n-gram size");
  for (int s = 0; s < n_gram; s++)  // once a look-back hits the start, every longer one is padded
    tok[s] = q - s < 0 ? pad : (uint64_t)hp.engram_token_map[hist[q - s]];
  std::vector<int32_t> ids(n_cols);
  uint64_t rolling = tok[0] * mult[0];
  for (int o = 1; o < n_gram; o++) {
    rolling ^= tok[o] * mult[o];
    for (int h = 0; h < n_head; h++) {
      const int col = (o - 1) * n_head + h;
      ids[col] = (int32_t)(rolling % primes[col] + offs[col]);
    }
  }
  return ids;
}

EngramReader::EngramReader(const Model& m) : m(m), row_bytes(mxfp8_row_bytes(m.hp.engram_dim)), row(row_bytes) {
  tab_fd = m.file_of(m.engram_table->data, tab_off);
}

void EngramReader::token(const std::vector<int32_t>& hist, int e, int q, float* dst) {
  const int n_cols = m.hp.engram_cols(), D = m.hp.engram_dim;
  const ggml_tensor* tab = m.engram_table;  // host mmap, mxfp8
  const std::vector<int32_t> rows = engram_rows(m.hp, hist, e, q);
  for (int c = 0; c < n_cols; c++) {
    const char* src = (const char*)tab->data + (size_t)rows[c] * row_bytes;
    if (tab_fd >= 0 && pread(tab_fd, row.data(), row_bytes, (off_t)(tab_off + (size_t)rows[c] * row_bytes)) == (ssize_t)row_bytes)
      src = row.data();
    mxfp8_to_float(src, dst + (size_t)c * D, D);
  }
}
