#!/usr/bin/env bash
# The two long prompts of step 211 on DeepSeek-V4.1-Flash-1214 (step 335): the plain loop with
# --canon on the static placement, twice each, as results/prefill/1201/run.sh ran plain-canon.
# Their outputs are what tests/cases_check.py (p6000, chunk by chunk with its experts loaded) and
# tests/speed_check.py (--prefill-load) must print.
#   results/1214/prefill.sh > data/1214/prefill.txt 2>&1   (from ds-completion/)
set -u
cd "$(dirname "$0")/../.."
. scripts/model-files.sh
echo "# model: $M"
OUT=data/1214/prefill
mkdir -p $OUT
for rep in 1 2; do
  for b in 6000 20000; do
    name=plain-canon-$rep-p$b
    echo "running $name ($(date +%T))"
    bin-hip/ds-completion -m "$M" --rt "$F8" -f results/prefill/1201/runs/p$b.txt -n 128 --placement placements/study30.txt --canon \
      --record $OUT/$name.json --record-label "config=plain-canon,prompt=p$b" > $OUT/$name.out 2> $OUT/$name.err < /dev/null
    echo "  exit $?  $(grep -o 'prompt: .*' $OUT/$name.err | tail -1)"
  done
done
echo "done $(date +%T)"
