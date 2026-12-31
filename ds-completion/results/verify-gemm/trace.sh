#!/bin/bash
# The f32 matrix products of a reply's verify steps in the engine, by kernel trace: results/verify-gemm/trace.sh DIR PROGRAM...  from ds-completion/
#   a run of cpp-matrix, 96 tokens, per program (the fastest settings), its trace in DIR/<program's name>/; then results/verify-gemm/trace.py DIR/*/k_kernel_trace.csv
set -e
OUT=$(realpath "$1"); shift
. scripts/fastest.sh
PROMPT=$(sed -n 's/^cpp-matrix|chat|300|//p' results/spec-heldout/prompts.txt)
for p in "$@"; do
  n=$(basename "$p"); mkdir -p "$OUT/$n"
  /opt/rocm-6.3.4/bin/rocprofv3 --kernel-trace -d "$OUT/$n" -o k --output-format csv -- "$p" "${FASTEST[@]:1}" -p "$PROMPT" --chat -n 96 > "$OUT/$n.out" 2> "$OUT/$n.err"
  echo "$n $(grep -h 't/s' "$OUT/$n.err")"
done
