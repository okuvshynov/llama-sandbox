#!/usr/bin/env bash
# REAP saliency vs frequency pruning (dspark-reap study): what does the draft lose when its
# router may choose only part of its 384 experts, comparing two selection criteria?
#
#   freq-N: top-N by routing frequency (step 124 criterion)
#   sal-N:  top-N by saliency = mean(gate_value * act_norm) (REAP criterion)
#
# Both rankings computed from the 30 routing-study prompts (results/dspark-reap/saliency/).
# Evaluated on the 8 held-out prompts (results/spec-heldout/prompts.txt) — no training on
# validation data.
#
# Fixed draft length (--spec-n 5: every draft verified, so acceptance measures the draft
# alone). All experts stay loaded: only the router is masked (DS_DRAFT_KEEP).
#
#   results/dspark-reap/evaluate.sh
set -u
cd "$(dirname "$0")/../.."
R=${DS_RELEASE:-1214}
L=~/llms/DeepSeek-V4.1-Flash-$R
M=$L/UD-Q8_K_XL/DeepSeek-V4.1-Flash-$R-UD-Q8_K_XL-00001-of-00009.gguf
F8=$L/ds-$R-fp8/dense-fp8.gguf
D=$L/dspark/dspark-DeepSeek-V4.1-Flash-$R-BF16.gguf
KEEP_DIR=results/dspark-reap/keep-sets
OUT=results/dspark-reap/eval
CONFIGS=${CONFIGS:-"all freq-242 sal-242 freq-192 sal-192 freq-144 sal-144 freq-96 sal-96 freq-48 sal-48"}
LEVEL=$(/usr/bin/grep '\*' /sys/class/drm/card0/device/pp_dpm_sclk | awk '{print $1}' | tr -d ':')
MODE=$(cat /sys/class/drm/card0/device/power_dpm_force_performance_level)
mkdir -p "$OUT"
{
  echo "# results/dspark-reap/evaluate.sh, commit $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- . || echo '+changes'), sclk $([ "$MODE" = manual ] && echo "$LEVEL" || echo "$MODE"), $(date -Is)"
  echo "# config name: verify steps, drafts accepted, accepted/step, tokens/step | gen t/s"
} | tee "$OUT/summary.txt"
for c in $CONFIGS; do
  mkdir -p "$OUT/$c"
  while IFS='|' read -r name m nt P; do
    [ -z "$name" ] && continue
    [ -s "$OUT/$c/$name.json" ] && { echo "skip $c $name"; continue; }
    echo "running $c $name ..."
    keep=
    [ "$c" != "all" ] && keep=$KEEP_DIR/$c.txt
    o=$OUT/$c/$name
    env ${keep:+DS_DRAFT_KEEP=$keep} ./bin-hip/ds-completion \
      -m "$M" --rt "$F8" --dspark "$D" \
      --spec --spec-n 5 \
      -p "$P" --$m -n "$nt" -t 16 \
      --record "$o.json" > "$o.out" 2> "$o.err" < /dev/null
    rc=$?
    python3 - "$o.json" "$c" "$name" "$rc" <<'PY' | tee -a "$OUT/summary.txt"
import json, sys
path, c, name, rc = sys.argv[1:5]
try:
    r = json.load(open(path))
except Exception:
    print(f"{c} {name}: no record (exit {rc})"); sys.exit()
s = r["spec"]
steps = s["steps"]
acc = s["accepted"]
tps = r["counters"]["gen_tps"]
tok_per_step = (acc + steps) / steps if steps else 0
print(f"{c} {name}: {steps} {acc} {acc/steps:.3f} {tok_per_step:.3f} | {tps:.2f}"
      + ("" if rc == "0" else f", exit {rc}"))
PY
  done < results/spec-heldout/prompts.txt
done
echo "done $(date +%T)"
