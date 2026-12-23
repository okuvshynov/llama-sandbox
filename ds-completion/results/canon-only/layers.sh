#!/bin/bash
# Step 365: the error of the routed experts' block in each layer, in the fast numerics and with
# --canon: ds-test's per-layer table, where every layer gets the reference's own input, so errors
# do not add up from layer to layer (the logits of logits.sh magnify any difference). Every expert
# on the CPU. Then per set: the median and the worst relative error of the block's output over the
# steps and layers, and in how many rows --canon is the closer one. ~3 minutes; needs the whole
# golden sets (data/golden-1214, not in git). NORUN=1: only the table, from the last runs' files.
# From ds-completion/:  results/canon-only/layers.sh
cd "$(dirname "$0")/../.." || exit 1
. scripts/model-files.sh
O=data/canon-only; T=results/canon-only
[ -n "$NORUN" ] || for g in hello-fp32 readme200 readme1100; do
  for n in fast canon; do
    echo "$(date +%T) $g $n"
    bin-hip/ds-test -m "$M" -g data/golden-1214/$g --runtime "$F8" $([ $n = canon ] && echo --canon) > $O/layers-$g-$n.txt 2> $O/layers-$g-$n.err || { echo "  FAILED"; exit 1; }
  done
done
{ echo "# results/canon-only/layers.sh; commit $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src tests || echo +changes); sclk $(for c in 0 1 2 3; do grep '\*' /sys/class/drm/card$c/device/pp_dpm_sclk | cut -d: -f1; done | paste -sd,); $(date '+%Y-%m-%d %H:%M')"
python3 - <<'P'
import statistics as st
def rows(f):
    out, cols = {}, None
    for l in open(f):
        w = l.split()
        if w[:2] == ['step', 'L']: cols = w; continue
        if cols and len(w) == len(cols) and w[0].isdigit(): out[(int(w[0]), int(w[1]))] = dict(zip(cols, w))
    return out
print('# relative error against the reference, per step and layer: median / worst; rows where --canon is closer / the same (3 digits);')
print('# the largest error that --canon adds in a row and takes away; the routed experts: rows with the same agreement')
print(f'{"set":12s} {"rows":>5s} {"tensor":8s} {"fast":>19s} {"--canon":>19s} {"closer":>7s} {"same":>5s} {"added":>9s} {"taken":>9s} experts')
for g in ('hello-fp32', 'readme200', 'readme1100'):
    a, b = (rows(f'data/canon-only/layers-{g}-{n}.txt') for n in ('fast', 'canon'))
    assert a.keys() == b.keys() and a, g
    for t in ('ffn_in', 'ffn_out', 'h_out'):
        k = [i for i in a if a[i][t] != '-']
        x, y = [float(a[i][t]) for i in k], [float(b[i][t]) for i in k]
        print(f'{g:12s} {len(k):5d} {t:8s} {st.median(x):9.2e} {max(x):9.2e} {st.median(y):9.2e} {max(y):9.2e} {sum(q < p for p, q in zip(x, y)):7d} {sum(q == p for p, q in zip(x, y)):5d} {max(q - p for p, q in zip(x, y)):9.1e} {max(p - q for p, q in zip(x, y)):9.1e} {sum(a[i]["experts"] == b[i]["experts"] for i in k):7d}')
P
} > $T/layers.txt
cat $T/layers.txt; echo "$(date +%T) done"
