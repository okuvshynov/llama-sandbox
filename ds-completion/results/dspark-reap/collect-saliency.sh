#!/usr/bin/env bash
# DSpark saliency study: every prompt of prompts/routing-study.tsv through the runtime with
# the draft loaded and DS_DRAFT_SALIENCY_LOG, into results/dspark-reap/saliency/<name>.log.
# Prompts already logged are skipped, so an interrupted run can be resumed.
#
#   results/dspark-reap/collect-saliency.sh [-n 256]
set -u
cd "$(dirname "$0")/../.."
N=256
[ "${1:-}" = "-n" ] && N=$2
R=${DS_RELEASE:-1214}
L=~/llms/DeepSeek-V4.1-Flash-$R
M=$L/UD-Q8_K_XL/DeepSeek-V4.1-Flash-$R-UD-Q8_K_XL-00001-of-00009.gguf
F8=$L/ds-$R-fp8/dense-fp8.gguf
D=$L/dspark/dspark-DeepSeek-V4.1-Flash-$R-BF16.gguf
OUT=results/dspark-reap/saliency
mkdir -p "$OUT"
grep -v '^#' prompts/routing-study.tsv | while IFS=$'\t' read -r name category mode prompt; do
  [ -z "$name" ] && continue
  [ -s "$OUT/$name.log" ] && { echo "skip $name"; continue; }
  if [[ "$prompt" == @* ]]; then
    file=${prompt%% *}; file=${file#@}
    bytes=; [[ "$file" == *:* ]] && { bytes=${file##*:}; file=${file%:*}; }
    prompt="$(printf '%b' "${prompt#* }")$(if [ -n "$bytes" ]; then head -c "$bytes" "$file"; else cat "$file"; fi)"
  fi
  echo "== $name ($category, $mode) $(date +%T)"
  DS_DRAFT_SALIENCY_LOG="$OUT/$name.log.tmp" ./bin-hip/ds-completion \
    -m "$M" --rt "$F8" --dspark "$D" \
    --spec --spec-n 5 \
    -p "$prompt" --"$mode" -n "$N" -t 16 \
    > "$OUT/$name.txt" 2> "$OUT/$name.err" < /dev/null \
    && mv "$OUT/$name.log.tmp" "$OUT/$name.log"
  grep -h "generation\|speculative" "$OUT/$name.err" | sed 's/.*# /   /'
done
echo "done $(date +%T)"
