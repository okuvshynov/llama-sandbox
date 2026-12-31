#!/usr/bin/env bash
# Oracle draft allocation: run each held-out prompt with DS_DRAFT_SALIENCY_LOG
# to capture which draft experts were actually chosen. Then extract unique
# (layer, expert) pairs to build per-prompt oracle keep files.
set -u
cd /home/oleksandr/projects/llama-sandbox/ds-completion
R=${DS_RELEASE:-1214}
L=~/llms/DeepSeek-V4.1-Flash-$R
M=$L/UD-Q8_K_XL/DeepSeek-V4.1-Flash-$R-UD-Q8_K_XL-00001-of-00009.gguf
F8=$L/ds-$R-fp8/dense-fp8.gguf
D=$L/dspark/dspark-DeepSeek-V4.1-Flash-$R-BF16.gguf
OUT=/home/oleksandr/projects/llama-sandbox/ds-completion/results/dspark-reap/oracle
mkdir -p "$OUT/saliency"

while IFS='|' read -r name m nt P; do
  [ -z "$name" ] && continue
  [ -s "$OUT/saliency/$name.log" ] && { echo "skip $name"; continue; }
  echo "== $name $(date +%T)"
  DS_DRAFT_SALIENCY_LOG="$OUT/saliency/$name.log.tmp" ./bin-hip/ds-completion \
    -m "$M" --rt "$F8" --dspark "$D" \
    --spec --spec-n 5 \
    -p "$P" --$m -n "$nt" -t 16 \
    > "$OUT/saliency/$name.txt" 2> "$OUT/saliency/$name.err" < /dev/null \
    && mv "$OUT/saliency/$name.log.tmp" "$OUT/saliency/$name.log"
  lines=$(wc -l < "$OUT/saliency/$name.log" 2>/dev/null || echo 0)
  echo "   $lines lines"
done < /home/oleksandr/projects/llama-sandbox/ds-completion/results/spec-heldout/prompts.txt
echo "done $(date +%T)"
