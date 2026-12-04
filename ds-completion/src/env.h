// The diagnostic switches of the environment (DS_*). What each one does is said where it is
// read; docs/switches.md has every one in a table. A new one gets its row there.
#pragma once

#include <cstdlib>

// the variable is set, to any value
inline bool env_has(const char* name) { return getenv(name) != nullptr; }

// the variable's value as a number (atoi: 0 for a text that is none); `unset` when it is not set
inline int env_int(const char* name, int unset) {
  const char* v = getenv(name);
  return v ? atoi(v) : unset;
}
