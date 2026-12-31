#!/bin/bash
# Step 402 (issue 309): the engine's reply with the fastest settings under rocprofv3, plain and with again.so preloaded, from ds-completion/:
#   results/icache/run.sh DIR      DIR/plain, DIR/again: the traces (tens of MB, not stored) and the replies, which must be the same
set -e
OUT=$(realpath "$1"); mkdir -p "$OUT"; ROCM=/opt/rocm-6.3.4/bin
make HIP=1 bin-hip/ds-completion > /dev/null
$ROCM/hipcc -O3 --offload-arch=gfx906 -shared -fPIC -o "$OUT/again.so" results/icache/again.cpp -ldl
. scripts/fastest.sh
PROMPT=$(sed -n 's/^cpp-matrix|chat|300|//p' results/spec-heldout/prompts.txt)
for w in plain again; do
  so=; [ $w = again ] && so=$OUT/again.so
  $ROCM/rocprofv3 --kernel-trace -d "$OUT/$w" -o k --output-format csv -- bash -c "LD_PRELOAD=\$LD_PRELOAD:$so"' exec "$@"' - "${FASTEST[@]}" -p "$PROMPT" --chat -n 96 > "$OUT/$w.out" 2> "$OUT/$w.err"
  grep -h 't/s' "$OUT/$w.err"
done
cmp "$OUT/plain.out" "$OUT/again.out" && echo "the replies are the same"
