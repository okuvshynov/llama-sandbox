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

for config in baseline sum-192; do
  keep=
  [ "$config" = "sum-192" ] && keep="--dspark-keep results/dspark-reap/keep-sets/sum-192.txt"
  echo "=== $config ==="
  while IFS='|' read -r name m nt P; do
    [ -z "$name" ] && continue
    result=$(./bin-hip/ds-completion -m "$M" --rt "$F8" "${FASTEST[@]}" $keep \
      -p "$P" --$m -n "$nt" -t 16 2>&1 | grep -E "generation:|speculative:")
    tps=$(echo "$result" | grep "generation:" | sed 's/.*= \([0-9.]*\) t\/s/\1/')
    acc=$(echo "$result" | grep "speculative:" | sed 's/.*\([0-9.]*\) drafts accepted.*/\1/')
    echo "$config $name: ${tps} t/s, ${acc} acc/step"
  done < results/spec-heldout/prompts.txt
done
