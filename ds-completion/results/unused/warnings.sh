#!/bin/bash
# results/unused/warnings.sh: step 326, what the compiler's "unused" warnings that the build does not switch on
# say, and clang-tidy's misc-unused-* checks. Report only.
#   results/unused/warnings.sh > results/unused/warnings.txt     (from the ds-completion directory; ~2 min)
# clang 17 (ROCm 5.7.1's), syntax only, the files of src/, apps/, tests/, tools/; findings in the tree's own
# files only (not llama.cpp's or ROCm's headers), each once.
set -u
cd "$(dirname "$0")/../.."
LLVM=${LLVM:-/opt/rocm-5.7.1/llvm/bin}
LLAMA_CPP=${LLAMA_CPP:-$HOME/projects/llama.cpp}
ROCM=${ROCM:-/opt/rocm-6.3.4}
FLAGS=(-std=c++17 -fopenmp -I"$LLAMA_CPP/ggml/include" -I"$LLAMA_CPP/include" -Isrc -Iapps -D__HIP_PLATFORM_AMD__ -I"$ROCM/include")
WARN=(-Wunused -Wunused-parameter -Wunused-macros -Wunused-template -Wunused-member-function -Wunused-exception-parameter
      -Wunneeded-internal-declaration -Wunneeded-member-function -Wunreachable-code -Wunused-but-set-variable -Wunused-but-set-parameter)
is_hip() { case $1 in *.hip) return 0;; esac
           grep -q "HIPCC.*[ /]$(basename "$1")" Makefile || grep -q "obj/$(basename "$1" .cpp).o: src/$(basename "$1")" Makefile; }
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
FILES=(src/*.cpp src/*.hip apps/*.cpp tests/*.cpp tools/*.cpp tools/*.hip)
own() { sed "s|$PWD/||" | grep '^\(src\|apps\|tests\|tools\)/[^ ]*: warning: ' | sort -u; }

echo "## 1. clang ${WARN[*]}"
for f in "${FILES[@]}"; do
  X=(); is_hip "$f" && X=(-xhip)
  "$LLVM/clang++" "${X[@]}" "${FLAGS[@]}" "${WARN[@]}" -fsyntax-only "$f" 2>&1
done | own | tee "$W/a"
echo "# $(wc -l < "$W/a") findings: $(grep -o '\[-W[a-z-]*\]' "$W/a" | sort | uniq -c | sort -rn | awk '{printf "%s %s, ", $1, $2}')"

echo
echo "## 2. clang-tidy misc-unused-parameters, misc-unused-using-decls, misc-unused-alias-decls (not *.hip)"
for f in src/*.cpp apps/*.cpp tests/*.cpp tools/*.cpp; do
  is_hip "$f" && X=(-xhip) || X=()
  "$LLVM/clang-tidy" --quiet --checks='-*,misc-unused-parameters,misc-unused-using-decls,misc-unused-alias-decls' \
     --header-filter='(^|/)(src|apps|tests|tools)/' "$f" -- "${X[@]}" "${FLAGS[@]}" 2>&1
done | own | tee "$W/b"
echo "# $(wc -l < "$W/b") findings"
