#!/usr/bin/env python3
"""Saliency vs frequency ranking of DSpark draft experts (REAP-style pruning study).

Reads the saliency logs produced by DS_DRAFT_SALIENCY_LOG (results/dspark-reap/saliency/*.log),
computes two rankings of the (layer, expert) pairs:

  frequency: how often each pair was chosen (the step 124 criterion)
  saliency:  mean(gate_value * act_norm) over the pair's routing decisions (REAP)

Compares the two rankings (overlap at top-N) and writes DS_DRAFT_KEEP files for both.

  results/dspark-reap/saliency_rank.py [--n 242 192 144 96 48] [--out DIR]

Output: <out>/freq-<n>.txt and <out>/sal-<n>.txt (DS_DRAFT_KEEP format),
plus a comparison printed to stdout.
"""
import argparse
import os
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, nargs='+', default=[242, 192, 144, 96, 48])
ap.add_argument('--out', default='results/dspark-reap/keep-sets')
ap.add_argument('--logs', default='results/dspark-reap/saliency')
ap.add_argument('--layers', type=int, default=3)
ap.add_argument('--min', type=int, default=3)
a = ap.parse_args()

# per (layer, expert): [count, sum(gate*norm)]
stats = defaultdict(lambda: [0, 0.0])
for fname in sorted(os.listdir(a.logs)):
    if not fname.endswith('.log'):
        continue
    for line in open(os.path.join(a.logs, fname)):
        if line.startswith('#') or not line.strip():
            continue
        layer, _pos, eid, gw, an = line.split()
        key = (int(layer), int(eid))
        stats[key][0] += 1
        stats[key][1] += float(gw) * float(an)

n_logs = len([f for f in os.listdir(a.logs) if f.endswith('.log')])
total_choices = sum(v[0] for v in stats.values())
print(f'# {len(stats)} distinct (layer, expert) pairs from {n_logs} logs, {total_choices} choices')

# frequency ranking: by count, ties by (layer, expert)
freq_ranked = sorted(stats, key=lambda p: (-stats[p][0], p))
# saliency ranking: by mean(gate*norm), ties by (layer, expert)
sal_ranked = sorted(stats, key=lambda p: (-stats[p][1] / stats[p][0], p))

def keep_set(ranked, n):
    """top-N with each layer keeping at least --min of its own (same rule as draft_keep.py)"""
    keep = []
    for L in range(a.layers):
        keep += [p for p in ranked if p[0] == L][:a.min]
    for p in ranked:
        if len(keep) >= n:
            break
        if p not in keep:
            keep.append(p)
    return set(keep)

os.makedirs(a.out, exist_ok=True)

print(f'\n{"N":>5} {"overlap":>8} {"freq%":>7} {"sal%":>7}  note')
print(f'{"-"*5} {"-"*8} {"-"*7} {"-"*7}')
for n in a.n:
    fk = keep_set(freq_ranked, n)
    sk = keep_set(sal_ranked, n)
    overlap = len(fk & sk)
    # coverage: what % of all choices do the kept pairs hold
    f_cov = 100 * sum(stats[p][0] for p in fk) / total_choices
    s_cov = 100 * sum(stats[p][0] for p in sk) / total_choices
    # mean saliency of kept pairs (normalized by count)
    f_sal = sum(stats[p][1] for p in fk) / max(1, sum(stats[p][0] for p in fk))
    s_sal = sum(stats[p][1] for p in sk) / max(1, sum(stats[p][0] for p in sk))
    print(f'{n:>5} {overlap:>8} {f_cov:>6.1f}% {s_cov:>6.1f}%  '
          f'mean_sal: freq={f_sal:.1f} sal={s_sal:.1f}')

    for name, ks, ranked in [('freq', fk, freq_ranked), ('sal', sk, sal_ranked)]:
        path = os.path.join(a.out, f'{name}-{n}.txt')
        per = [sum(1 for p in ks if p[0] == L) for L in range(a.layers)]
        cov = 100 * sum(stats[p][0] for p in ks) / total_choices
        with open(path, 'w') as f:
            f.write(f'# ds-completion draft keep v1: {len(ks)} pairs by {name} ranking from '
                    f'{n_logs} saliency logs; per layer {per}; hold {cov:.1f}% of choices\n')
            for L, e in sorted(ks):
                f.write(f'{L} {e}\n')

# top-20 comparison: which pairs are in saliency top-20 but not frequency top-20 (and vice versa)
print('\n# Top-20 divergence (saliency picks that frequency misses, and vice versa):')
f20 = set(freq_ranked[:20])
s20 = set(sal_ranked[:20])
print(f'  saliency-only top-20: {sorted(s20 - f20)}')
print(f'  frequency-only top-20: {sorted(f20 - s20)}')

# per-layer top-10 saliency vs frequency
print('\n# Per-layer top-10:')
for L in range(a.layers):
    fL = [p for p in freq_ranked if p[0] == L][:10]
    sL = [p for p in sal_ranked if p[0] == L][:10]
    f_ids = [p[1] for p in fL]
    s_ids = [p[1] for p in sL]
    print(f'  L{L} freq: {f_ids}')
    print(f'  L{L} sal:  {s_ids}')
    print(f'  L{L} overlap: {len(set(f_ids) & set(s_ids))}/10')

print(f'\n# Keep files written to {a.out}/')
