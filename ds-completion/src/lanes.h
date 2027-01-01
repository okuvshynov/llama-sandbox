#pragma once
// Exchanges between the lanes of a wave (step 406, 407). __shfl goes through the shared memory's unit; a DPP move is an instruction of the lane's own.
#include <hip/hip_runtime.h>

// A value from another lane of the same 16, as a DPP move. Every lane of the 16 must be active
template <int CTRL> __device__ inline float lane_move(float v) {
  return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), CTRL, 0xf, 0xf, true));
}
constexpr int DPP_XOR1 = 0xB1, DPP_XOR2 = 0x4E, DPP_ROR4 = 0x124, DPP_ROR8 = 0x128, DPP_ROR12 = 0x12C;  // quad_perm [1,0,3,2], [2,3,0,1]; row_ror
__device__ inline float lane_xor4(float v) {  // from lane ^ 4: 4 lanes up or 4 down
  const float up = lane_move<DPP_ROR12>(v), down = lane_move<DPP_ROR4>(v);
  return threadIdx.x & 4 ? down : up;
}

// the sum over P lanes (a power of two, 2 to 64; whole groups of P and whole waves active), which every lane gets. The pairs' order, P / 2 lanes apart first,
// 1 last, is part of the bits
template <int P> __device__ inline float lane_sum(float v) {
  static_assert(P >= 2 && P <= 64 && (P & (P - 1)) == 0);
  if constexpr (P >= 64) v += __shfl_xor(v, 32, 64);
  if constexpr (P >= 32) v += __shfl_xor(v, 16, 64);
  if constexpr (P >= 16) v += lane_move<DPP_ROR8>(v);
  if constexpr (P >= 8) v += lane_xor4(v);
  if constexpr (P >= 4) v += lane_move<DPP_XOR2>(v);
  v += lane_move<DPP_XOR1>(v);
  return v;
}
