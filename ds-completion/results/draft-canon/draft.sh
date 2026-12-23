#!/bin/bash
# Step 367: the draft's experts on the canonical kernel (fp4_moe_canon_rows) against the fast one
# (fp4_moe_chunk): the time of a draft and how many of its guesses are accepted. Two builds in turn
# on the eight held-out prompts, on the static placement without the cache (nothing depends on
# the loads' timing) and with 5 guesses verified in every step (--spec-n 5: the rule that chooses
# their number goes by measured times). So the accepted guesses repeat exactly and one run says
# them; the times get two. ~12 minutes. From ds-completion/:
#   BASE=<the old build's ds-completion> results/draft-canon/draft.sh
cd "$(dirname "$0")/../.." || exit 1
. scripts/model-files.sh
O=data/draft-canon/runs; mkdir -p $O; T=results/draft-canon
BASE=${BASE:-data/draft-canon/base/bin-hip/ds-completion}
for i in 1 2; do
  while IFS='|' read -r name mode n text; do
    case $name in ''|\#*) continue;; esac
    for k in base canon; do
      [ $k = base ] && B=$BASE || B=bin-hip/ds-completion
      echo "$(date +%T) $name $k $i"
      $B -m "$M" --rt "$F8" --placement placements/study30.txt --dspark "$D" --spec --spec-n 5 --$mode -p "$text" -n $n \
        --record $O/$k-$name-$i.json > $O/$k-$name-$i.out 2> $O/$k-$name-$i.err < /dev/null || echo "FAILED $k $name $i"
    done
  done < results/spec-heldout/prompts.txt
done
{ echo "# results/draft-canon/draft.sh; commit $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- src || echo +changes); sclk $(for c in 0 1 2 3; do grep '\*' /sys/class/drm/card$c/device/pp_dpm_sclk | cut -d: -f1; done | paste -sd,); $(date '+%Y-%m-%d %H:%M')"
python3 - <<'P'
import glob, json, os, statistics as st
O = 'data/draft-canon/runs/'
names = sorted({os.path.basename(f)[5:-7] for f in glob.glob(O + 'base-*-1.json')})
r = lambda k, n, i: json.load(open(f'{O}{k}-{n}-{i}.json'))
out = lambda k, n, i: open(f'{O}{k}-{n}-{i}.out', 'rb').read()
print('# steps: of the speculative loop; accepted: guesses per step (of 5); draft: ms per step, two runs; t/s: generation, two runs')
print(f'{"prompt":13s} {"steps base":>10s} {"canon":>6s} {"accepted base":>13s} {"canon":>6s} {"draft ms base":>15s} {"canon":>12s} {"t/s base":>13s} {"canon":>12s}  outputs')
S = {'base': [0, 0], 'canon': [0, 0]}; D = {'base': [], 'canon': []}; V = {'base': [], 'canon': []}
for n in names:
    c = {}
    for k in S:
        a = [r(k, n, i) for i in (1, 2)]; s = [x['spec'] for x in a]
        assert s[0]['steps'] == s[1]['steps'] and s[0]['accepted'] == s[1]['accepted'], (n, k)
        S[k][0] += s[0]['steps']; S[k][1] += s[0]['accepted']
        d = [x['draft_ms'] / x['steps'] for x in s]; v = [x['counters']['gen_tps'] for x in a]
        D[k] += d; V[k] += v
        c[k] = (s[0]['steps'], s[0]['accepted'] / s[0]['steps'], ' '.join(f'{x:.2f}' for x in d), ' '.join(f'{x:.2f}' for x in v))
    same = len({out(k, n, i) for k in S for i in (1, 2)}) == 1
    b, x = c['base'], c['canon']
    print(f'{n:13s} {b[0]:10d} {x[0]:6d} {b[1]:13.3f} {x[1]:6.3f} {b[2]:>15s} {x[2]:>12s} {b[3]:>13s} {x[3]:>12s}  {"the same bytes" if same else "DIFFER"}')
print(f'{"all":13s} {S["base"][0]:10d} {S["canon"][0]:6d} {S["base"][1]/S["base"][0]:13.3f} {S["canon"][1]/S["canon"][0]:6.3f} {st.mean(D["base"]):15.2f} {st.mean(D["canon"]):12.2f} {st.mean(V["base"]):13.2f} {st.mean(V["canon"]):12.2f}')
P
} | tee $T/draft.txt
