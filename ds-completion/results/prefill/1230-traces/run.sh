#!/bin/bash
# Step 400: where a prompt's time goes today. Three prompts (1,989, 6,106 and 30,504 tokens), each traced once with the plain
# settings (--prefill-load, the placement) and once with the fastest (scripts/fastest.sh); a process a run, one at a time.
# From ds-completion/: results/prefill/1230-traces/run.sh TRACE_DIR [TABLES_DIR]   (~9 min; the tables go to TABLES_DIR, by default here)
set -e
here=${2:-results/prefill/1230-traces}; T=$1; mkdir -p $here $T
. scripts/fastest.sh
plain=() skip=0
for a in "${FASTEST[@]}"; do  # the same model files and placement, without the cache, the draft and the split head
  if [ $skip = 1 ]; then skip=0; continue; fi
  case $a in --dspark|--cache-loads|--cache-period) skip=1;; --spec|--cache-wait|--split-head) ;; *) plain+=("$a");; esac
done
state() { echo "# $(date '+%F %T') sclk $(cat /sys/class/drm/card*/device/pp_dpm_sclk | grep '\*' | cut -d: -f1 | tr '\n' ' ') junction C $(cat /sys/class/drm/card*/device/hwmon/hwmon*/temp2_input | sed 's/000$//' | tr '\n' ' ')"; }
for n in 1989:results/prefill/1201/runs/p6000.txt 6106:results/prefill/1201/runs/p20000.txt 30504:prompts/ds-completion-readme-ddf9b43.md; do
  for v in plain fastest; do
    [ $v = plain ] && cmd=("${plain[@]}") || cmd=("${FASTEST[@]}")
    o=$here/$v-${n%%:*}.txt
    { echo "# step 400: scripts/trace_prefill.py on a trace of: ${cmd[*]} -f ${n#*:} -n 16 --trace FILE"
      echo "# commit $(git rev-parse --short HEAD)"; state; } > $o
    echo "$v ${n%%:*} $(date +%T)"
    "${cmd[@]}" -f ${n#*:} -n 16 --trace $T/$v-${n%%:*}.json > $T/$v-${n%%:*}.out 2> $T/$v-${n%%:*}.err
    state >> $o
    grep -E '^# (prompt|expert cache, in prompts|routed experts on)' $T/$v-${n%%:*}.err >> $o
    python3 scripts/trace_prefill.py $T/$v-${n%%:*}.json >> $o
    tail -n 200 $T/$v-${n%%:*}.err | grep -m1 '^# prompt:'
  done
done
