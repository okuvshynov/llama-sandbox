#!/usr/bin/env bash
set -u
cd /home/oleksandr/projects/llama-sandbox/ds-completion
R=1214
L=~/llms/DeepSeek-V4.1-Flash-$R
M=$L/UD-Q8_K_XL/DeepSeek-V4.1-Flash-$R-UD-Q8_K_XL-00001-of-00009.gguf
F8=$L/ds-$R-fp8/dense-fp8.gguf
D=$L/dspark/dspark-DeepSeek-V4.1-Flash-$R-BF16.gguf
FASTEST=(--placement placements/study30.txt --dspark "$D" --spec \
  --cache-loads 800 --cache-period 8 --cache-wait --split-head --prefill-load)

PROMPTS="cpp-matrix py-lru summary-json"
CONFIGS="baseline sum-192 freq-48"

for config in $CONFIGS; do
  keep=
  case $config in
    sum-192) keep="--dspark-keep results/dspark-reap/keep-sets/sum-192.txt" ;;
    freq-48) keep="--dspark-keep results/dspark-reap/keep-sets/freq-48.txt" ;;
  esac
  for name in $PROMPTS; do
    line=$(grep "^$name|" results/spec-heldout/prompts.txt)
    IFS='|' read -r n m nt P <<< "$line"
    echo "=== $config $name ==="
    ./bin-hip/ds-completion -m "$M" --rt "$F8" "${FASTEST[@]}" $keep \
      -p "$P" --$m -n "$nt" -t 16 2>&1 | grep -E "generation:|speculative:"
  done
done
