// MXFP4 as ggml stores it (block_mxfp4), the format of the routed experts' weights in the GGUF:
// blocks of 32 values in 17 bytes.
//
//   byte 0        the block's scale, e8m0: the values are multiplied by 2^(e - 127)
//   bytes 1..16   the values' codes, e2m1, 4 bits each: byte 1 + j has value j in its low
//                 nibble and value j + 16 in its high nibble
//
// A code's bit 3 is the sign; bits 0-2 give 0, 0.5, 1, 1.5, 2, 3, 4, 6.
//
// The kernels that read this layout: src/cpu_moe.cpp and src/canon_dot.cpp on the CPU;
// fp4_unpack (src/fp4_moe.hip) turns it into the dies' own layout (codes and scales apart).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

constexpr int kMxfp4Block = 32;       // values per block
constexpr int kMxfp4BlockBytes = 17;  // the scale byte and 16 bytes of codes

// the bytes of `values` weights (a multiple of 32): an expert's matrix of N rows x K is mxfp4_bytes(N * K)
constexpr size_t mxfp4_bytes(size_t values) { return values / kMxfp4Block * kMxfp4BlockBytes; }

// 2 x the value of an e2m1 code (twice, so that it is an integer)
constexpr int kE2m1Twice[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// an e8m0 byte's scale, 2^(e - 127) (e = 0 gives 0: 2^-127 is not a normal float; no weight uses it)
inline float e8m0_scale(uint8_t e) {
  const uint32_t b = (uint32_t)e << 23;
  float f;
  memcpy(&f, &b, 4);
  return f;
}
