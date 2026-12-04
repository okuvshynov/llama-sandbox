#!/usr/bin/env bash
# clang-tidy over the engine's C++ with the checks of .clang-tidy (docs/steps.md, step 265).
#
#   scripts/tidy.sh [file.cpp ...]      default: src/*.cpp apps/*.cpp
#
# Prints every finding once (a header's findings come from each file that includes it), then
# their number by check. Exit code: 0 with no finding, 1 with some, 2 if a file did not parse.
#   CLANG_TIDY  the program (default: ROCm 5.7.1's LLVM 17 build, else the one on PATH)
#   LLAMA_CPP   the llama.cpp checkout, for ggml.h and llama.h (default ~/projects/llama.cpp)
#   ROCM        for the HIP headers (default /opt/rocm-6.3.4)
#   JOBS        files at a time (default 8)
# Not covered: src/*.hip (the GPU kernels; hipcc compiles them as another language), tests/, tools/.
set -u
cd "$(dirname "$0")/.."
TIDY=${CLANG_TIDY:-/opt/rocm-5.7.1/llvm/bin/clang-tidy}
[ -x "$TIDY" ] || TIDY=$(command -v clang-tidy) || { echo "no clang-tidy: set CLANG_TIDY" >&2; exit 2; }
LLAMA_CPP=${LLAMA_CPP:-$HOME/projects/llama.cpp}
ROCM=${ROCM:-/opt/rocm-6.3.4}
# the Makefile's flags: CXXFLAGS without the optimization, and RT_FLAGS (every file parses with the
# HIP headers; the ones that do not include them are not changed by that)
FLAGS=(-std=c++17 -fopenmp -Wall -Wextra -Wno-unused-parameter -I"$LLAMA_CPP/ggml/include" -I"$LLAMA_CPP/include" -Isrc
       -D__HIP_PLATFORM_AMD__ -I"$ROCM/include")
[ $# -gt 0 ] && FILES=("$@") || FILES=(src/*.cpp apps/*.cpp)
OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT
echo "# $("$TIDY" --version | grep -o 'version.*'), ${#FILES[@]} files" >&2
export TIDY OUT
printf '%s\n' "${FILES[@]}" | xargs -P "${JOBS:-8}" -I{} sh -c '
  echo "# {}" >&2
  "$TIDY" --quiet "{}" -- "$@" > "$OUT/$(echo "{}" | tr / _).txt" 2>&1' sh "${FLAGS[@]}"
cat "$OUT"/*.txt | sed "s|$PWD/||" > "$OUT/all"
if grep -q ' error: ' "$OUT/all"; then
  grep -A3 ' error: ' "$OUT/all" | head -40
  echo "a file did not parse (above)" >&2
  exit 2
fi
grep ' warning: ' "$OUT/all" | sort -u > "$OUT/found"
cat "$OUT/found"
n=$(wc -l < "$OUT/found")
echo "# $n findings"
[ "$n" -gt 0 ] && grep -o '\[[A-Za-z0-9.,-]*\]$' "$OUT/found" | sort | uniq -c | sort -rn | sed 's/^/# /'
[ "$n" -eq 0 ]
