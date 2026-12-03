// The clock the program times itself with, and the time since a point on it.
#pragma once

#include <chrono>

using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
inline double s_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
