#!/bin/bash
# results/unused/kernels.sh: step 326, GPU kernels and device functions that nothing launches or calls.
#   results/unused/kernels.sh > results/unused/kernels.txt       (from the ds-completion directory; seconds)
# By name: every __global__ and __device__ function of src/*.hip, and how often its name stands anywhere in
# src/, apps/, tests/, tools/ outside its own definition line and outside comments. 0: nothing uses it.
# Used only by tests/ or tools/ is said too. A name search: a kernel launched through a macro that pastes
# its name would show as unused (none does today).
set -u
cd "$(dirname "$0")/../.."
strip() { sed 's|//.*||' "$@"; }     # line comments off
for f in src/*.hip; do
  grep -n '__global__\|__device__' "$f" | grep -o '[A-Za-z_0-9]* *(' | sed 's/ *($//' | grep -v '^__launch_bounds__$\|^$' | sort -u | while read -r k; do
    all=$(strip src/*.hip src/*.cpp src/*.h apps/* tests/*.cpp tools/* | grep -c "\b$k\b")
    eng=$(strip src/*.hip src/*.cpp src/*.h apps/* | grep -c "\b$k\b")
    def=$(strip src/*.hip | grep "__global__\|__device__" | grep -c "\b$k *(")
    echo "$f $k uses_in_engine=$((eng - def)) uses_in_tests_and_tools=$((all - eng))"
  done
done | awk '{split($3,a,"="); split($4,b,"="); if (a[2] <= 0) print (b[2] > 0 ? "ONLY TESTS/TOOLS  " : "UNUSED            ") $0; n++} END{print "# " n " kernels and device functions looked at"}'
