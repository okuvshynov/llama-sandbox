#!/usr/bin/env bash
# Oracle evaluation: run each held-out prompt with its oracle keep file
# (only the experts actually chosen for that prompt) vs baseline.
# Fastest settings. Measures acceptance (should be identical) and speed.
set -u
cd /home/oleksandr/projects/llama-sandbox/ds-completion
R=${DS_RELEASE:-1214}
L=~/llms/DeepSeek-V4.1-Flash-$R
M=$L/UD-Q8_K_XL/DeepSeek-V4.1-Flash-$R-UD-Q8_K_XL-00001-of-00009.gguf
F8=$L/ds-$R-fp8/dense-fp8.gguf
D=$L/dspark/dspark-DeepSeek-V4.1-Flash-$R-BF16.gguf
FASTEST=(--placement placements/study30.txt --dspark "$D" --spec \
  --cache-loads 800 --cache-period 8 --cache-wait --split-head --prefill-load)
OUT=/home/oleksandr/projects/llama-sandbox/ds-completion/results/dspark-reap/oracle/eval
mkdir -p "$OUT"

for config in baseline oracle; do
  echo "=== $config ==="
  while IFS='|' read -r name m nt P; do
    [ -z "$name" ] && continue
    keep=
    [ "$config" = "oracle" ] && keep="--dspark-keep /home/oleksandr/projects/llama-sandbox/ds-completion/results/dspark-reap/oracle/keep/$name.txt"
    result=$(./bin-hip/ds-completion -m "$M" --rt "$F8" "${FASTEST[@]}" $keep \
      -p "$P" --$m -n "$nt" -t 16 2>&1 | grep -E "generation:|speculative:|dspark-keep")
    tps=$(echo "$result" | grep "generation:" | sed 's/.*= \([0-9.]*\) t\/s/\1/')
    acc=$(echo "$result" | grep "speculative:" | sed 's/.*speculative: [0-9]* verify steps, \([0-9.]*\) drafts.*/\1/')
    kept=$(echo "$result" | grep "dspark-keep" | sed 's/.*: \([0-9]*\) of.*/\1/')
    echo "$config $name: ${tps} t/s, ${acc} acc/step${kept:+, $kept kept}"
  done < /home/oleksandr/projects/llama-sandbox/ds-completion/results/spec-heldout/prompts.txt
done
