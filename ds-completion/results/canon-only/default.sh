#!/bin/bash
# Step 366: what a command without --canon gets when the canonical numerics become the default:
# BEFORE=1 with the build before the change (fast = no option, canon = --canon), then without it
# after the change (none = no option, which must give canon's bytes; canon again). A 16-token
# question with 200 generated tokens and a prompt of 2,200 bytes (chunk by chunk: under the 700
# tokens of --prefill-load), each twice. ~1-2 minutes per half. From ds-completion/:
#   [BEFORE=1] results/canon-only/default.sh
cd "$(dirname "$0")/../.." || exit 1
. scripts/model-files.sh
O=data/canon-only/default; mkdir -p $O; T=results/canon-only/default
head -c 2200 tests/data/long-prompt.txt > $O/prompt.txt
if [ -n "$BEFORE" ]; then W=before; K="fast canon"; else W=after; K="none canon"; fi
for i in 1 2; do for k in $K; do
  F=$([ $k = canon ] && echo --canon)
  for p in question prompt; do
    [ $p = question ] && A=(--chat -p 'Explain how a hash map works, with a short example.' -n 200) || A=(-f $O/prompt.txt -n 60)
    N=$O/$W-$k-$p-$i
    bin-hip/ds-completion -m "$M" --rt "$F8" --placement placements/study30.txt $F "${A[@]}" --record $N.json > $N.out 2> $N.err || echo "FAILED $N"
  done
done; done
{ echo "# results/canon-only/default.sh ($W); commit $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src apps || echo +changes in the tree); sclk $(for c in 0 1 2 3; do grep '\*' /sys/class/drm/card$c/device/pp_dpm_sclk | cut -d: -f1; done | paste -sd,); $(date '+%Y-%m-%d %H:%M')"
python3 - $W $K <<'P'
import hashlib, json, sys
w, ks = sys.argv[1], sys.argv[2:]
print(f'{"run":28s} {"prompt tokens":>13s} {"prompt t/s":>10s} {"gen t/s":>8s}  output (sha256)')
for p in ('question', 'prompt'):
    for k in ks:
        for i in (1, 2):
            n = f'data/canon-only/default/{w}-{k}-{p}-{i}'
            d = json.load(open(n + '.json')); c = d['counters']
            print(f'{k + " " + p + " " + str(i):28s} {d["prompt"]["tokens"]:13d} {c["prompt_tps"]:10.1f} {c["gen_tps"]:8.1f}  {hashlib.sha256(open(n + ".out", "rb").read()).hexdigest()[:16]}')
P
} | tee $T/$W.txt
