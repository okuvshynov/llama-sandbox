#!/usr/bin/env bash
# Prompt processing against generation, today's state (README step 211): the two numerics
# (fast = no --canon), two prompt lengths, the plain loop on a fixed placement and the fastest
# settings. One process per run, --record for each; the stderr of every run is kept.
#   results/prefill/1201/run.sh > run.log 2>&1   (from ds-completion/; ~18 min; run.txt is that log
#   under a header added by hand)
set -u
cd "$(dirname "$0")/../../.."
M=~/llms/UD-Q8_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00001-of-00009.gguf
F8=~/llms/ds-1017-fp8/dense-fp8.gguf
D=~/llms/dspark/dspark-DeepSeek-V4.1-Flash-1017-BF16.gguf
OUT=results/prefill/1201/runs
mkdir -p "$OUT"
for b in 6000 20000; do head -c $b prompts/ds-completion-readme-ddf9b43.md > "$OUT/p$b.txt"; done
PLAIN="--placement placements/study30.txt"
FULL="$PLAIN --cache-loads 800 --cache-period 8 --cache-wait --dspark $D --spec"
run() {  # name prompt-bytes args...
  local name=$1 b=$2; shift 2
  echo "running $name p$b ($(date +%H:%M:%S))"
  bin-hip/ds-completion -m "$M" --rt "$F8" -f "$OUT/p$b.txt" -n 128 "$@" \
    --record "$OUT/$name-p$b.json" --record-label "config=${name%-[0-9p]*},prompt=p$b" \
    > "$OUT/$name-p$b.out" 2> "$OUT/$name-p$b.err" < /dev/null
  echo "  exit $?  $(grep -o 'prompt: .*' "$OUT/$name-p$b.err" | tail -1)"
}
for rep in 1 2; do
  for b in 6000 20000; do
    run plain-fast-$rep  $b $PLAIN
    run plain-canon-$rep $b $PLAIN --canon
  done
  run full-fast-$rep  6000 $FULL
  run full-canon-$rep 6000 $FULL --canon
done
run plain-fast-prof  6000 $PLAIN --profile
run plain-canon-prof 6000 $PLAIN --canon --profile
run plain-fast-prof  20000 $PLAIN --profile
run plain-canon-prof 20000 $PLAIN --canon --profile
echo done
