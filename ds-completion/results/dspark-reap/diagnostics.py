#!/usr/bin/env python3
"""Diagnostics for the dspark-reap study: is the saliency ranking reliable?

Three checks, all from the existing saliency logs (no GPU needed):

1. Split-half reliability: split the 30 prompts into two halves, compute saliency
   (and frequency) rankings on each half independently, measure Spearman rank
   correlation. High rho -> the ranking is stable, the data suffices.
   Low rho -> the ranking is noise, more data needed.

2. Per-expert sample counts: how many routing decisions back each expert in the
   saliency top-N. Experts with few samples have unreliable saliency estimates.

3. Frequency as control: same split-half for the frequency ranking. If frequency
   is stable but saliency is not, the problem is the saliency metric (noisy
   act_norm), not the data volume.

  results/dspark-reap/diagnostics.py [--halves 20]
"""
import argparse
import os
import random
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument('--halves', type=int, default=20, help='number of random split-half trials')
ap.add_argument('--logs', default='results/dspark-reap/saliency')
ap.add_argument('--seed', type=int, default=42)
a = ap.parse_args()

# Load all logs: per prompt, per (layer, expert): [count, sum(gate*norm)]
prompts = {}  # name -> {(layer, expert): [count, sum_sal]}
for fname in sorted(os.listdir(a.logs)):
    if not fname.endswith('.log'):
        continue
    name = fname[:-4]
    stats = defaultdict(lambda: [0, 0.0])
    for line in open(os.path.join(a.logs, fname)):
        if line.startswith('#') or not line.strip():
            continue
        layer, _pos, eid, gw, an = line.split()
        key = (int(layer), int(eid))
        stats[key][0] += 1
        stats[key][1] += float(gw) * float(an)
    prompts[name] = stats

names = sorted(prompts)
all_pairs = sorted(set().union(*[set(p) for p in prompts.values()]))
print(f'# {len(names)} prompts, {len(all_pairs)} distinct (layer, expert) pairs')

def aggregate(prompt_subset):
    """Aggregate stats over a subset of prompts -> {(layer,expert): [count, sum_sal]}"""
    agg = defaultdict(lambda: [0, 0.0])
    for name in prompt_subset:
        for pair, (cnt, sal) in prompts[name].items():
            agg[pair][0] += cnt
            agg[pair][1] += sal
    return agg

def rank_saliency(agg):
    """Rank pairs by mean saliency (sum/count), descending. Returns dict pair->rank."""
    ranked = sorted(agg, key=lambda p: (-agg[p][1] / max(1, agg[p][0]), p))
    return {p: i for i, p in enumerate(ranked)}

def rank_frequency(agg):
    """Rank pairs by choice count, descending. Returns dict pair->rank."""
    ranked = sorted(agg, key=lambda p: (-agg[p][0], p))
    return {p: i for i, p in enumerate(ranked)}

def spearman(rank_a, rank_b, pairs):
    """Spearman rank correlation over the given pairs (present in both rankings)."""
    common = [p for p in pairs if p in rank_a and p in rank_b]
    n = len(common)
    if n < 2:
        return float('nan'), 0
    # rank within the common subset
    ra = sorted(common, key=lambda p: rank_a[p])
    rb = sorted(common, key=lambda p: rank_b[p])
    pos_a = {p: i for i, p in enumerate(ra)}
    pos_b = {p: i for i, p in enumerate(rb)}
    d2 = sum((pos_a[p] - pos_b[p]) ** 2 for p in common)
    rho = 1 - 6 * d2 / (n * (n * n - 1))
    return rho, n

# --- Diagnostic 1 & 3: split-half reliability ---
random.seed(a.seed)
print(f'\n# Split-half reliability ({a.halves} random trials, {len(names)} prompts):')
print(f'{"metric":>12} {"mean rho":>9} {"min rho":>8} {"max rho":>8} {"pairs":>6}')
sal_rhos, freq_rhos = [], []
for trial in range(a.halves):
    shuffled = names[:]
    random.shuffle(shuffled)
    half = len(shuffled) // 2
    agg_a = aggregate(shuffled[:half])
    agg_b = aggregate(shuffled[half:])
    # Use pairs that appear in BOTH halves (enough data on both sides)
    common_pairs = sorted(set(agg_a) & set(agg_b))
    sa, sb = rank_saliency(agg_a), rank_saliency(agg_b)
    fa, fb = rank_frequency(agg_a), rank_frequency(agg_b)
    rho_s, n_s = spearman(sa, sb, common_pairs)
    rho_f, n_f = spearman(fa, fb, common_pairs)
    sal_rhos.append(rho_s)
    freq_rhos.append(rho_f)

def stats(rhos):
    rhos = [r for r in rhos if r == r]  # drop NaN
    return sum(rhos) / len(rhos), min(rhos), max(rhos)

ms, mins, maxs = stats(sal_rhos)
mf, minf, maxf = stats(freq_rhos)
print(f'{"saliency":>12} {ms:>9.3f} {mins:>8.3f} {maxs:>8.3f}')
print(f'{"frequency":>12} {mf:>9.3f} {minf:>8.3f} {maxf:>8.3f}')

# --- Diagnostic 2: per-expert sample counts in the full-data saliency top-N ---
full_agg = aggregate(names)
sal_rank = rank_saliency(full_agg)
freq_rank = rank_frequency(full_agg)

print(f'\n# Per-expert sample counts in saliency top-N (full data):')
print(f'{"N":>5} {"min cnt":>8} {"med cnt":>8} {"<10":>5} {"<30":>5}')
for n in [242, 192, 144, 96, 48]:
    top = sorted(full_agg, key=lambda p: sal_rank[p])[:n]
    counts = sorted(full_agg[p][0] for p in top)
    med = counts[len(counts) // 2]
    lt10 = sum(1 for c in counts if c < 10)
    lt30 = sum(1 for c in counts if c < 30)
    print(f'{n:>5} {counts[0]:>8} {med:>8} {lt10:>5} {lt30:>5}')

# Same for frequency top-N (control)
print(f'\n# Per-expert sample counts in frequency top-N (control):')
print(f'{"N":>5} {"min cnt":>8} {"med cnt":>8} {"<10":>5} {"<30":>5}')
for n in [242, 192, 144, 96, 48]:
    top = sorted(full_agg, key=lambda p: freq_rank[p])[:n]
    counts = sorted(full_agg[p][0] for p in top)
    med = counts[len(counts) // 2]
    lt10 = sum(1 for c in counts if c < 10)
    lt30 = sum(1 for c in counts if c < 30)
    print(f'{n:>5} {counts[0]:>8} {med:>8} {lt10:>5} {lt30:>5}')

# --- Saliency distribution: how skewed is mean saliency across experts? ---
print(f'\n# Saliency distribution (mean gate*norm per pair, full data):')
sals = sorted((full_agg[p][1] / max(1, full_agg[p][0]), p) for p in full_agg)
n_pairs = len(sals)
for q in [0.0, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0]:
    idx = min(n_pairs - 1, int(q * n_pairs))
    print(f'  p{int(q*100):>3}: {sals[idx][0]:>10.2f}  (pair {sals[idx][1]})')
