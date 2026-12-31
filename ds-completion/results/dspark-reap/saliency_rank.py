#!/usr/bin/env python3
"""Saliency vs frequency ranking of DSpark draft experts (REAP-style pruning study).

Reads the saliency logs produced by DS_DRAFT_SALIENCY_LOG (results/dspark-reap/saliency/*.log),
computes rankings of the (layer, expert) pairs:

  frequency: how often each pair was chosen (the step 124 criterion)
  mean_sal:  mean(gate_value * act_norm) over the pair's routing decisions (REAP)
  sum_sal:   sum(gate_value * act_norm) — frequency-weighted saliency

The sum method naturally weights by usage frequency: an expert needs both high
per-use saliency AND frequent choices to rank high. This avoids the noisy tail
where rare experts with 1-2 observations top the mean-based ranking.

  results/dspark-reap/saliency_rank.py [--n 242 192 144 96 48] [--out DIR] [--method all|mean|sum]

Output: <out>/<method>-<n>.txt (DS_DRAFT_KEEP format), plus comparison to stdout.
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
ap.add_argument('--method', choices=['all', 'mean', 'sum'], default='all')
ap.add_argument('--min-count', type=int, default=0, help='minimum samples for inclusion')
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

# Apply minimum count filter
if a.min_count > 0:
    stats = defaultdict(lambda: [0, 0.0], {p: v for p, v in stats.items() if v[0] >= a.min_count})
    print(f'# After min-count>={a.min_count} filter: {len(stats)} pairs')

# Rankings
freq_ranked = sorted(stats, key=lambda p: (-stats[p][0], p))
mean_ranked = sorted(stats, key=lambda p: (-stats[p][1] / max(1, stats[p][0]), p))
sum_ranked = sorted(stats, key=lambda p: (-stats[p][1], p))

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

methods = {}
if a.method in ('all', 'mean'):
    methods['sal'] = mean_ranked       # keep 'sal' prefix for backward compat
    methods['mean'] = mean_ranked
    methods['sum'] = sum_ranked
elif a.method == 'sum':
    methods['sum'] = sum_ranked

# Always include freq for comparison
all_methods = {'freq': freq_ranked}
all_methods.update(methods)

print(f'\n{"N":>5} {"method":>10} {"ov_freq":>8} {"cov%":>7} {"min_cnt":>8}')
print(f'{"-"*5} {"-"*10} {"-"*8} {"-"*7} {"-"*8}')
for n in a.n:
    fk = keep_set(freq_ranked, n)
    for name, ranked in all_methods.items():
        ks = keep_set(ranked, n)
        overlap = len(fk & ks) if name != 'freq' else len(fk)
        cov = 100 * sum(stats[p][0] for p in ks) / total_choices
        mc = min(stats[p][0] for p in ks) if ks else 0
        print(f'{n:>5} {name:>10} {overlap:>8} {cov:>6.1f}% {mc:>8}')
        
        # Write keep file
        path = os.path.join(a.out, f'{name}-{n}.txt')
        per = [sum(1 for p in ks if p[0] == L) for L in range(a.layers)]
        with open(path, 'w') as f:
            f.write(f'# ds-completion draft keep v1: {len(ks)} pairs by {name} ranking from '
                    f'{n_logs} saliency logs; per layer {per}; hold {cov:.1f}% of choices\n')
            for L, e in sorted(ks):
                f.write(f'{L} {e}\n')
    print()

# Per-layer top-10 comparison
print('# Per-layer top-10:')
for L in range(a.layers):
    for name, ranked in all_methods.items():
        ids = [p[1] for p in ranked if p[0] == L][:10]
        print(f'  L{L} {name:>6}: {ids}')
    print()

print(f'# Keep files written to {a.out}/')
