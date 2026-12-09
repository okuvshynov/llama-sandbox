// Shared by the runtime's source files (rt.cpp, rt_trace.cpp, rt_attn.cpp, rt_moe.cpp, rt_prefill.cpp, rt_prefill_load.cpp, rt_setup.cpp): not part of its interface.
#pragma once

#include "clock.h"

#include <hip/hip_runtime.h>

#include <stdexcept>
#include <string>

#define CHECK(x)                                                                                   \
  do {                                                                                             \
    hipError_t e_ = (x);                                                                           \
    if (e_ != hipSuccess) throw std::runtime_error(std::string(#x) + ": " + hipGetErrorString(e_)); \
  } while (0)

// device memory for n values, zeroed
template <class T>
static T* dalloc(size_t n) {
  void* p;
  if (const hipError_t e = hipMalloc(&p, n * sizeof(T)); e != hipSuccess)  // with the size: which buffer it was
    throw std::runtime_error("device memory: " + std::to_string(n * sizeof(T)) + " bytes: " + hipGetErrorString(e));
  CHECK(hipMemset(p, 0, n * sizeof(T)));
  // the zero fill is not ordered with any stream: a buffer allocated mid-run and written at once
  // (verify's backups, the mark's copies) could be zeroed after its first copy (README step 109)
  CHECK(hipDeviceSynchronize());
  return (T*)p;
}
