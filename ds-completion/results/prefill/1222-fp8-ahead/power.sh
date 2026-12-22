#!/usr/bin/env bash
# Step 363: the clock, the power and the junction temperature of the four dies during the 30,504-token
# prompt, five times a second, with step 226's kernel ("old") and step 363's ("new"), with --canon and
# without ("fast"). power.py reads the logs.   results/prefill/1222-fp8-ahead/power.sh OUTDIR
set -u
cd "$(dirname "$0")/../../.."
. scripts/model-files.sh
OUT=$1; mkdir -p "$OUT"
H=(); for c in 0 1 2 3; do H+=("$(ls -d /sys/class/drm/card$c/device/hwmon/hwmon* | head -1)"); done
sensors() {  # time, then per die: MHz W C
  while :; do
    local l; l=$(date +%s.%N)
    for h in "${H[@]}"; do l+=" $(($(<"$h/freq1_input") / 1000000)) $(($(<"$h/power1_input") / 1000000)) $(($(<"$h/temp2_input") / 1000))"; done
    echo "$l"; sleep 0.2
  done
}
for k in ${RUNS:-canon-old canon-new fast-old fast-new}; do
  sensors > "$OUT/$k.sensors" & s=$!
  flag=""; [ "${k%-*}" = canon ] && flag=--canon
  DS_FP8_AHEAD=$([ "${k#*-}" = new ] && echo 1 || echo 0) bin-hip/ds-completion -m "$M" --rt "$F8" --placement placements/study30.txt \
    $flag --prefill-load -f prompts/ds-completion-readme-ddf9b43.md -n 1 > "$OUT/$k.out" 2> "$OUT/$k.err"
  echo "$k exit $? end $(date +%s.%N) $(grep -oE 'prompt: [0-9]+ tokens in [0-9.]+ s' "$OUT/$k.err")"
  kill $s; wait $s 2>/dev/null
done
