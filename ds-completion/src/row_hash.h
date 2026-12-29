// A hash of a row of logits, the same from the host and from a GPU kernel, and from any split of the row:
//   the sum over i of (bits(x[i]) ^ a(i)) * c(i) mod 2^64, a and c 32-bit functions of the index i.
// Parts of a row computed on different dies are added (--split-head). One changed value always changes the sum:
// c(i) is odd, and the product is of two 32-bit numbers, so it does not wrap. For the token record (token_record.h).
#pragma once

#include <cstdint>
#include <cstring>
#ifdef __AVX512F__
#include <immintrin.h>
#endif

#ifdef __HIP__
#define ROW_HASH_FN __host__ __device__ inline
#else
#define ROW_HASH_FN inline
#endif

ROW_HASH_FN uint64_t row_hash_term(uint32_t bits, uint32_t i) {
  return (uint64_t)(bits ^ (i * 0x9E3779B1u)) * (uint64_t)((i * 0x85EBCA77u + 0xC2B2AE3Du) | 1u);
}

inline uint64_t row_hash(const float* x, int n) {
  uint64_t h = 0;
  int i = 0;
#ifdef __AVX512F__
  __m512i sum = _mm512_setzero_si512(), id = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);  // (32-bit values in 64-bit lanes)
  const __m512i ka = _mm512_set1_epi64(0x9E3779B1u), kc = _mm512_set1_epi64(0x85EBCA77u), k0 = _mm512_set1_epi64(0xC2B2AE3Du), one = _mm512_set1_epi64(1),
                step = _mm512_set1_epi64(8);
  for (; i + 8 <= n; i += 8) {
    const __m512i b = _mm512_cvtepu32_epi64(_mm256_loadu_si256((const __m256i*)(x + i)));
    const __m512i a = _mm512_xor_si512(b, _mm512_mul_epu32(id, ka));
    const __m512i c = _mm512_or_si512(_mm512_add_epi64(_mm512_mul_epu32(id, kc), k0), one);
    sum = _mm512_add_epi64(sum, _mm512_mul_epu32(a, c));  // (of each lane it reads the low 32 bits, as the 32-bit functions want)
    id = _mm512_add_epi64(id, step);
  }
  h = (uint64_t)_mm512_reduce_add_epi64(sum);
#endif
  for (; i < n; i++) {
    uint32_t b;
    memcpy(&b, x + i, 4);
    h += row_hash_term(b, (uint32_t)i);
  }
  return h;
}
