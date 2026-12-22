#!/usr/bin/env bash
# Step 363: old and new kernel (DS_FP8_AHEAD=0, 1) with every prompt starting on a cool die 0. engine.sh ran them
# back to back, always old first, so the new one started hotter; a die near 100 C lowers its clock.
# The engine starts when die 0's junction is at 50 C or less, and is stopped at 95 C (step 295's rule).
#   results/prefill/1222-fp8-ahead/cool.sh   RUNS: numerics-prompt-build ...
set -u
cd "$(dirname "$0")/../../.."
. scripts/model-files.sh
T=$(ls -d /sys/class/drm/card0/device/hwmon/hwmon* | head -1)/temp2_input
declare -A P=([6k]=results/prefill/1201/runs/p20000.txt [30k]=prompts/ds-completion-readme-ddf9b43.md)
for k in ${RUNS:-fast-6k-new fast-6k-old canon-30k-new canon-30k-old fast-6k-old fast-6k-new canon-6k-new canon-6k-old}; do
  IFS=- read -r num p b <<< "$k"
  w=0; while [ $(($(<"$T") / 1000)) -gt 50 ] && [ $w -lt 300 ]; do sleep 2; w=$((w + 2)); done
  t0=$(($(<"$T") / 1000)); flag=""; [ "$num" = canon ] && flag=--canon
  E=$(mktemp)
  DS_FP8_AHEAD=$([ "$b" = new ] && echo 1 || echo 0) bin-hip/ds-completion -m "$M" --rt "$F8" --placement placements/study30.txt \
    $flag --prefill-load -f "${P[$p]}" -n 1 > "$E.out" 2> "$E" & e=$!
  hi=0; stopped=""
  while kill -0 $e 2>/dev/null; do
    t=$(($(<"$T") / 1000)); [ $t -gt $hi ] && hi=$t
    [ $t -ge 95 ] && { stopped=" STOPPED at $t C"; kill $e; }
    sleep 0.3
  done
  wait $e; echo "$k: start $t0 C (after $w s), highest $hi C$stopped | $(grep -oE 'prompt: [0-9]+ tokens in [0-9.]+ s' "$E") | $(md5sum < "$E.out" | cut -c1-8)"
  rm -f "$E" "$E.out"
done
