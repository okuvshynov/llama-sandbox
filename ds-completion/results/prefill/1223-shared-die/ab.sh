#!/bin/bash
# Step 372 (from step 369's): the prompt with --prefill-load (no draft, no cache), two builds in turn.
#   results/prefill/1223-engram-ahead/ab.sh BASE_BIN_DIR REPS "p20000 p30k" OUT_DIR > ab.txt      (from ds-completion/)
# FASTEST=1: the settings of scripts/fastest.sh (draft, cache) in place of the plain ones.
# TRACES=1: with --trace, each run's file in OUT_DIR.
# Prints per run the prompt's seconds and the md5 of the reply's bytes.
. scripts/model-files.sh
settings="--placement placements/study30.txt --prefill-load"
[ -n "$FASTEST" ] && settings="--placement placements/study30.txt --dspark $D --spec --cache-loads 800 --cache-period 8 --cache-wait --prefill-load"
base=$1; reps=$2; names=$3; out=$4; mkdir -p "$out"
declare -A file=([p6000]=results/prefill/1201/runs/p6000.txt [p20000]=results/prefill/1201/runs/p20000.txt [p30k]=prompts/ds-completion-readme-ddf9b43.md)
echo "# ab.sh $*; new: $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src || echo +); sclk $(grep -h '\*' /sys/class/drm/card[0-3]/device/pp_dpm_sclk | cut -d: -f1 | tr '\n' ' '); $(date '+%Y-%m-%d %H:%M')"
for ((r = 1; r <= reps; r++)); do for p in $names; do for b in base new; do
  bin=bin-hip; [ $b = base ] && bin=$base
  TRACE=; [ -n "$TRACES" ] && TRACE="--trace $out/$b-$p-$r.trace.json"
  # a long prompt starts with every die under 60 C (junction)
  [ $p = p30k ] && while [ "$(cat /sys/class/drm/card[0-3]/device/hwmon/hwmon*/temp2_input | sort -n | tail -1)" -ge 60000 ]; do sleep 3; done
  $bin/ds-completion -m "$M" --rt "$F8" $settings -f "${file[$p]}" -n 12 $TRACE \
    > "$out/$b-$p-$r.out" 2> "$out/$b-$p-$r.err" || echo "FAILED $b $p $r"
  echo "$b $p $r: $(grep -o 'prompt: .* t/s; ' "$out/$b-$p-$r.err") waited for loads $(grep -o 'waited [0-9]* ms' "$out/$b-$p-$r.err" | cut -d' ' -f2) ms, hottest $(( $(cat /sys/class/drm/card[0-3]/device/hwmon/hwmon*/temp2_input | sort -n | tail -1) / 1000 )) C after, reply $(md5sum < "$out/$b-$p-$r.out" | cut -c1-8)"
done; done; done
