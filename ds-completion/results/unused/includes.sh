#!/bin/bash
# results/unused/includes.sh: step 326, includes that nothing in the file uses. Report only: no file is changed.
#   results/unused/includes.sh > results/unused/includes.txt      (from the ds-completion directory; ~3 min)
# 1. clang-include-cleaner (LLVM 17, ROCm 5.7.1's) on every C++ file of src/, apps/, tests/, tools/: the
#    includes of which the file uses no symbol.
# 2. Each such include checked by compiling without it, in a copy of the tree: the file itself, and for a
#    header every file of the tree (a header may include something for the files that include it).
#    Compilers as the Makefile's: hipcc for *.hip and the *.cpp it compiles, g++ for the rest.
set -u
cd "$(dirname "$0")/../.."
LLVM=${LLVM:-/opt/rocm-5.7.1/llvm/bin}
LLAMA_CPP=${LLAMA_CPP:-$HOME/projects/llama.cpp}
ROCM=${ROCM:-/opt/rocm-6.3.4}
INC=(-I"$LLAMA_CPP/ggml/include" -I"$LLAMA_CPP/include" -Isrc -Iapps)
FLAGS=(-std=c++17 -fopenmp -Wall -Wextra -Wno-unused-parameter "${INC[@]}" -D__HIP_PLATFORM_AMD__ -I"$ROCM/include")
FILES=(src/*.cpp src/*.h src/*.hip apps/*.cpp apps/*.h tests/*.cpp tools/*.cpp tools/*.hip)
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT

# hipcc's files: *.hip, and the *.cpp with kernels in them or that the Makefile gives to hipcc
is_hip() { case $1 in *.hip) return 0;; esac
           grep -q "HIPCC.*[ /]$(basename "$1")" Makefile || grep -q "obj/$(basename "$1" .cpp).o: src/$(basename "$1")" Makefile; }
# compile one file of the tree under $1, syntax only; prints nothing, returns the compiler's code
check() { local root=$1 f=$2
  ( cd "$root" || exit 9
    case $f in *.h) return 0;; esac
    if is_hip "$f"; then "$ROCM/bin/hipcc" -std=c++17 -fopenmp --offload-arch=gfx906 "${INC[@]}" -fsyntax-only -xhip "$f"
    else g++ "${FLAGS[@]}" -fsyntax-only "$f"; fi ) > /dev/null 2>&1; }

echo "## 1. clang-include-cleaner: includes of which the file uses no symbol"
for f in "${FILES[@]}"; do
  X=(); case $f in *.h) X=(-xc++);; esac; is_hip "$f" && X=(-xhip)
  "$LLVM/clang-include-cleaner" --print=changes "$f" -- "${X[@]}" "${FLAGS[@]}" > "$W/out" 2> "$W/err"
  grep -q ' error: ' "$W/err" && echo "$f: DID NOT PARSE: $(grep -m1 ' error: ' "$W/err")"
  grep '^- ' "$W/out" | sed "s|^- |$f |; s| @Line:| |"
  grep -c '^+ ' "$W/out" | sed "s|^|$f |" >> "$W/missing"
done | tee "$W/found"
echo "# $(grep -vc 'DID NOT PARSE' "$W/found") includes in $(grep -v 'DID NOT PARSE' "$W/found" | cut -d' ' -f1 | sort -u | wc -l) of ${#FILES[@]} files"
echo "# (the other direction, not asked here: $(awk '{s+=$2} END{print s}' "$W/missing") symbols' headers that a file uses and does not include itself)"

echo
echo "## 2. each compiled without it (a copy of the tree; a header's: every file)"
mkdir "$W/base" && cp -r Makefile src apps tests tools "$W/base/"
for f in "${FILES[@]}"; do check "$W/base" "$f" || echo "# the unchanged $f does not compile here: its lines below mean nothing"; done
grep -v 'DID NOT PARSE' "$W/found" | while read -r f inc line; do
  rm -rf "$W/t" && cp -r "$W/base" "$W/t"
  sed -n "${line}p" "$W/t/$f" | grep -qF "#include" || { echo "$f:$line $inc: line $line is not an include"; continue; }
  sed -i "${line}s|.*|// removed|" "$W/t/$f"
  case $f in *.h) L=("${FILES[@]}");; *) L=("$f");; esac
  bad=(); for g in "${L[@]}"; do check "$W/t" "$g" || bad+=("$g"); done
  if [ ${#bad[@]} -eq 0 ]; then echo "$f:$line $inc   compiles without it (${#L[@]} files checked)"
  else echo "$f:$line $inc   NEEDED by ${bad[*]}"; fi
done
