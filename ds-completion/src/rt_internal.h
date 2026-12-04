// Shared by the runtime's source files (rt.cpp, rt_trace.cpp, rt_prefill_load.cpp): not part of its interface.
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

