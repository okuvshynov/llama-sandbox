// Routed experts on the GPU: experts resident in HBM (a layer's, or a pool's), the routed ones of
// a chunk's tokens computed in the canonical numerics (canon_dot.h: fp4 weights x fp8 activations,
// exact block sums), with the expert ids read on the device (no host round trip).
//
// Layout on the device (GpuExperts): every expert's matrix as e2m1 codes [N][K/2] (16 bytes per
// 32-block: byte j = element j | element j+16 << 4, ggml's order) and e8m0 scales [N][K/32].
#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

struct GpuMatrix {          // one expert tensor (gate, up or down) for a set of experts
  uint8_t* codes;           // expert i at codes + i * codes_stride: [N][K / 2]
  uint8_t* scales;          // expert i at scales + i * scales_stride: [N][K / 32]
  int N, K;
  size_t codes_stride, scales_stride;  // bytes between experts: a layer's tensor packs them
                                       // densely, an expert pool (expert_pool.h) by slot
};

struct GpuExperts { GpuMatrix gate, up, down; };

// host -> device: repack a layer's ggml mxfp4 tensor ([K, N, n_expert]) into a GpuMatrix
// (allocates). `src` is the host (mmap) data.
GpuMatrix fp4_upload(const void* src, int K, int N, int n_expert, hipStream_t s);
void fp4_free(GpuMatrix& m);
// ggml block_mxfp4 (17 bytes: scale, 16 code bytes) already on the device -> codes + scales
void fp4_unpack(const uint8_t* blocks, size_t n_blocks, uint8_t* codes, uint8_t* scales, hipStream_t s);

// Which experts each token of a chunk uses: token t reads ids/w (k entries) and count at
// + t * stride elements; count may be null (then all k).
struct ExpertSel {
  const int* ids;
  const float* w;
  const int* count;
  int stride;
};
// y_j = down_j(fq8(w_j * swiglu_clamp(gate_j(fq8 x), up_j(fq8 x)))) for every routed expert j (ids
// index the GpuMatrix experts: expert ids for a layer's tensors, slots for a pool), its output
// bit-identical to CpuMoeKernel::forward_canon_rows, wherever it runs.
// Rows: M tokens (x [M][E]), token t's entries j < count_t (sel) -> rows[base_t + j] [E], where
// base_t = the counts of the tokens before t (compact; at most M * k rows). Each row is the same
// for any M and any chunk it is part of. scratch: fp4_moe_canon_rows_scratch_bytes(E, F, k, M).
size_t fp4_moe_canon_rows_scratch_bytes(int E, int F, int k, int M);
void fp4_moe_canon_rows(const GpuExperts& ex, const float* x, ExpertSel sel, int k, int M, float limit, float* rows,
                        void* scratch, hipStream_t s);
