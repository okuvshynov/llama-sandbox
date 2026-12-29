#!/usr/bin/env python3
"""What scoring only the candidates would save in a profiled session, from the benchmark's times (step 389).

  python3 results/indexer/session_estimate.py results/indexer/cands.txt OUT      OUT: of tests/session_check.py --out OUT -- --profile

Four layers (24, 28, 32, 36) a verify step, by its tokens and the context; a prompt's tokens in those layers in slices of 32 (its last
384 + 128 (43 - L) with loads, step 347). Between the benchmark's sizes the times are taken as linear. The engine's list of a token's blocks is not in it.
"""
import json
import re
import sys

T = {}  # (tokens, keys) -> ms saved in one layer
for l in open(sys.argv[1]):
    f = l.replace('|', ' ').split()
    if len(f) > 9 and f[0].isdigit():
        T[int(f[1]), int(f[0])] = float(f[5]) - float(f[9])
NS = sorted({n for _, n in T})
MS = sorted({m for m, _ in T})


def saved(m, n):
    if n <= 16384:
        return 0.0
    def at(mm):
        if n <= NS[0]:
            return T[mm, NS[0]] * (n - 16384) / (NS[0] - 16384)
        i = next((i for i in range(1, len(NS)) if n <= NS[i]), len(NS) - 1)
        a, b = NS[i - 1], NS[i]
        return T[mm, a] + (T[mm, b] - T[mm, a]) * (n - a) / (b - a)
    lo, hi = max(x for x in MS if x <= m), min(x for x in MS if x >= m)
    return at(lo) if lo == hi else at(lo) + (at(hi) - at(lo)) * (m - lo) / (hi - lo)


OUT = sys.argv[2]
rows = [json.loads(l) for l in open(OUT + '/replay.jsonl')]
raw = open(OUT + '/engine.txt', 'rb').read()
gen = prompt = tg = tp = ig = 0.0
for i, r in enumerate(rows):
    t = raw[r['from']:rows[i + 1]['from'] if i + 1 < len(rows) else len(raw)].decode('utf8', 'replace')
    steps = [int(x) for x in re.findall(r'^# verify (\d+) tokens', t, re.M)]
    ig += sum(float(x) for l in t.splitlines() if l.startswith('# verify') for x in re.findall(r'attn\.indexer ([\d.]+)', l)) / 1e3
    gen += sum(4 * saved(m, r['prompt_tokens'] + r['generated'] * k / len(steps)) for k, m in enumerate(steps)) / 1e3
    tg += r['gen_s']
    new = r['prompt_tokens'] - r['kept']
    if new == r['prompt_tokens'] and i:
        continue  # a prompt run anew after a wrong reply: not the session's
    tp += r['prompt_s']
    for L in (24, 28, 32, 36):
        n = min(new, 384 + 128 * (43 - L)) if 'prompt loads:' in t else new
        prompt += n / 32 * saved(32, r['prompt_tokens'] - n / 2) / 1e3
print(f'generation {tg:.0f} s, the indexer {ig:.0f}: {gen:.0f} s less, {100 * gen / tg:.1f}%')
print(f'prompts {tp:.0f} s: {prompt:.0f} s less, {100 * prompt / tp:.1f}%')
print(f'together {gen + prompt:.0f} of {tg + tp:.0f} s, {100 * (gen + prompt) / (tg + tp):.1f}%')
