#!/usr/bin/env bash
# The 8 held-out prompts with the adaptive draft-length rule, logged per step (--spec-log), on the
# current build: fastest settings (spec + cache, sclk 6) and the static placement without the
# cache. Used by results/draft-prior/replay.py (issue #204: the draft-length rule's prior).
#   results/draft-prior/measure.sh
set -u
cd "$(dirname "$0")/../.."
. scripts/model-files.sh
OUT=results/draft-prior/logs
{
  echo "# results/draft-prior/measure.sh, commit $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src apps Makefile placements || echo '+changes'), sclk $(for c in 0 1 2 3; do grep '\*' /sys/class/drm/card$c/device/pp_dpm_sclk | awk '{print $1}' | tr -d ':'; done | paste -sd,), $(date -Is)"
} | tee "$OUT/summary.txt"
while IFS='|' read -r name m nt P; do
  [ -z "$name" ] && continue
  for mode in fast static; do
    extra=()
    [ "$mode" = fast ] && extra+=(--cache-loads 800 --cache-period 8 --cache-wait)
    ./bin-hip/ds-completion -m "$M" -p "$P" --$m -n "$nt" --rt "$F8" --placement placements/study30.txt \
      --dspark "$D" --spec --canon "${extra[@]}" --spec-log "$OUT/$mode/$name.log" \
      > "$OUT/$mode/$name.out" 2> "$OUT/$mode/$name.err" < /dev/null
    rc=$?
    tps=$(grep -o 'generation: .* = [0-9.]* t/s' "$OUT/$mode/$name.err" | sed 's/.*= \([0-9.]*\) t\/s/\1/')
    tps_step=$(grep -o '[0-9.]* tokens per step' "$OUT/$mode/$name.err" | awk '{print $1}')
    acc=$(grep -o '[0-9.]* drafts accepted per step' "$OUT/$mode/$name.err" | awk '{print $1}')
    fit=$(grep -o 'verify cost fit .* ms' "$OUT/$mode/$name.err")
    echo "$mode $name: ${tps:-?} t/s, ${tps_step:-?} tokens per step, ${acc:-?} accepted, $fit, exit $rc" | tee -a "$OUT/summary.txt"
  done
done < results/spec-heldout/prompts.txt
