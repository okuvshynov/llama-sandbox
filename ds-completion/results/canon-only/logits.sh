#!/bin/bash
# Step 365: are the canonical numerics (--canon) as close to the official reference as the fast
# ones, and do they not depend on where the experts run? ds-test --e2e on the golden sets of
# scripts/check.py: the fast mode, --canon (both: every expert on the CPU, as the check runs), and
# --canon with the production placement (at 20,000 tokens also --prefill-load). Then the bytes,
# and ref/compare_logits.py against the reference. The fast mode at 20,000 tokens is not run: the
# file FAST20K is a kept one whose hash is the stored one. ~20 minutes, most of it the 20,000
# tokens on the CPU. ONLY=canon: only that kind of run (the others' files stay).
# From ds-completion/:  [ONLY=canon] results/canon-only/logits.sh
cd "$(dirname "$0")/../.." || exit 1
. scripts/model-files.sh
O=data/canon-only; T=results/canon-only/logits; PL="--placement placements/study30.txt"
FAST20K=${FAST20K:-data/check/complete-20261215-164217/12-logits-the-runtime-readme20k-s.f32}
PY=~/venvs/ds-ref/bin/python
HEAD="# results/canon-only/logits.sh; commit $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src tests || echo +changes); sclk $(for c in 0 1 2 3; do grep '\*' /sys/class/drm/card$c/device/pp_dpm_sclk | cut -d: -f1; done | paste -sd,); $(date '+%Y-%m-%d %H:%M')"
run() {  # set, name, options
  local g=$1 n=$2; shift 2
  [ -n "$ONLY" ] && [ "$ONLY" != "$n" ] && return
  echo "$(date +%T) $g $n"
  bin-hip/ds-test -m "$M" -g tests/data/e2e/$g --runtime "$F8" "$@" --e2e $O/$g-$n.f32 > $O/$g-$n.txt 2>&1 || echo "  FAILED: $O/$g-$n.txt"
}
compare() {  # set, name
  [ -n "$ONLY" ] && [ "$ONLY" != "$2" ] && return
  { echo "$HEAD"; echo "# $1, $2 against the reference (ref/compare_logits.py)"; $PY ref/compare_logits.py data/ref-1214/$1.pt $O/$1-$2.f32; } > $T/$1-$2.txt 2>&1
}
for g in hello-fp32 readme200 readme1100; do
  run $g fast; run $g canon --canon; run $g canon-placed --canon $PL
done
for g in hello-fp32 readme200 readme1100; do for n in fast canon canon-placed; do compare $g $n; done; done
g=readme20k-s
cp "$FAST20K" $O/$g-fast.f32
run $g canon-placed --canon $PL --prefill-load
run $g canon --canon
for n in fast canon canon-placed; do compare $g $n; done
{ echo "$HEAD"; echo "# sha256 of the logits files"; (cd $O && sha256sum *.f32); } > $T/sha256.txt
echo "$(date +%T) done"
