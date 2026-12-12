#!/bin/bash
# results/unused/functions.sh: step 326, functions and data that no program uses. Report only: the tree's
# own bin/ and bin-hip/ are not touched.
#   results/unused/functions.sh > results/unused/functions.txt     (from the ds-completion directory; ~10 min)
# Every program of the Makefile (HIP=1: product, tests, tools) is built into a scratch directory with each
# function and object in a section of its own (-ffunction-sections -fdata-sections) and linked with
# --gc-sections --print-gc-sections: the linker names what nothing reachable from main() refers to.
# Listed: a symbol defined in src/, apps/, tests/ or tools/ that the linker removed from every program that
# had it and that is in no program's symbol table. Not seen this way: the GPU kernels (device code: kernels.sh),
# static functions the compiler already warns about, and what is unused but referenced by other unused code
# only in part (a chain shows whole).
set -u
cd "$(dirname "$0")/../.."
ROCM=${ROCM:-/opt/rocm-6.3.4}
W=${1:-$(mktemp -d)}
GC="-ffunction-sections -fdata-sections -Wl,--gc-sections -Wl,--print-gc-sections"
TARGETS=$(grep -o '^\$(BIN)/[a-z0-9-]*:' Makefile | sed 's|.*/||; s|:||' | grep -v llama-logits)
for t in $TARGETS; do
  [ -n "${REUSE:-}" ] && continue        # REUSE=1 with a directory: the build of an earlier run
  echo "# $t" >&2
  make HIP=1 BIN="$W/bin" "$W/bin/$t" CXX="g++ $GC" HIPCC="$ROCM/bin/hipcc $GC" > "$W/$t.log" 2>&1 || echo "# $t: did not build ($W/$t.log)"
done
# removed sections: .text.<symbol>, .data.<symbol>, .bss.<symbol>, .rodata.<symbol>
cat "$W"/*.log | grep "removing unused section" | grep -v '\.a(' | grep -o "removing unused section '[^']*'" | sed "s/.*'\(.*\)'/\1/" \
  | sed -n 's/^\.\(text\|data\|bss\|rodata\|data\.rel\.ro\|text\.unlikely\|text\.startup\|tbss\|tdata\)\.\(local\.\)\?//p' | sed 's/\.\(cold\|constprop\|isra\|part\)\.[0-9]*$//' | sort -u > "$W/removed"
for t in $TARGETS; do [ -x "$W/bin/$t" ] && nm --defined-only "$W/bin/$t" | awk '{print $3}'; done | sed 's/\.\(cold\|constprop\|isra\|part\)\.[0-9]*$//' | sort -u > "$W/kept"
comm -23 "$W/removed" "$W/kept" > "$W/gone"
# left out: what is not a function or object of the tree (string sections, the HIP compilation units' ids,
# exception tables), and inline functions' own sections (name[name]: emitted per file, dropped when all calls
# were inlined)
c++filt < "$W/gone" | grep -v '\[clone \.str\|^__hip_cuid\|^cst[0-9]*$\|^str1\|DW\.ref\|\]$\|^std::\|^void std::\|^__gnu\|^operator\|^typeinfo\|^vtable\|^guard variable\|^_GLOBAL' | sort -u > "$W/own"
echo "## removed by the linker from every program that had it: $(wc -l < "$W/gone") sections, $(wc -l < "$W/own") of them functions and objects of the tree"
echo "## each with the lines of src/ apps/ tests/ tools/ that name it outside comments, its declaration and definition included:"
echo "## 3 and more (2 for a function with no declaration): it is called, and the linker removed the copy left after inlining at -O3"
while read -r sym; do
  name=$(echo "$sym" | sed 's/\[abi:[a-z0-9]*\]//; s/(.*//; s/.*:://')
  n=$(sed 's|//.*||' src/*.cpp src/*.h src/*.hip apps/* tests/*.cpp tools/* | grep -c "\b$name\b")
  printf '%4d  %s\n' "$n" "$(echo "$sym" | cut -c1-110)"
done < "$W/own"
