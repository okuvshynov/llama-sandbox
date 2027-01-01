#!/usr/bin/env python3
"""Cross-turn draft expert drift analysis for the dspark-reap session study.

Parses a v2 saliency log (layer pos block_pos expert_id gate_value act_norm)
from a multi-turn session, segments routing decisions into turns by gaps in
pos, and simulates keep-set adaptation strategies:

  static     keep set from turn 1 only, applied to all later turns
  cumulative keep set from all past turns (1..N), applied to turn N+1
  window-K   keep set from the last K turns, applied to turn N+1
  decay-α    exponential decay weighting of past turns
  oracle     per-turn unique experts (upper bound, prior knowledge)

For each strategy and each turn, reports:
  coverage   fraction of the turn's routing decisions whose (layer, expert)
             pair is in the keep set
  keep_size  number of (layer, expert) pairs in the keep set
  freed_GB   GPU memory freed vs loading all 384 experts (18.8 MB per pair)

Usage:
  python3 analyze-drift.py saliency.log [--out DIR]
"""
import argparse
import collections
import json
import math
import os
import sys

EXPERTS_PER_LAYER = 128
N_LAYERS = 3
TOTAL_PAIRS = EXPERTS_PER_LAYER * N_LAYERS  # 384
MB_PER_EXPERT = 18.8


def parse_log(path):
    """-> list of (layer, pos, block_pos, expert_id, gate_value, act_norm)"""
    rows = []
    with open(path) as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) != 6:
                continue
            layer, pos, bp, eid = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
            gate, norm = float(parts[4]), float(parts[5])
            rows.append((layer, pos, bp, eid, gate, norm))
    return rows


def segment_turns(rows, gap_threshold=32):
    """Segment rows into turns by gaps in pos.

    Within a turn, pos advances by 1 per draft call (each call covers a block
    of spec-n positions). Between turns, a new user message extends the context,
    causing a jump in pos. A gap > gap_threshold starts a new turn.

    -> list of turns, each a list of rows
    """
    if not rows:
        return []
    turns = []
    current = [rows[0]]
    for prev, row in zip(rows, rows[1:]):
        if row[1] - prev[1] > gap_threshold:
            turns.append(current)
            current = []
        current.append(row)
    turns.append(current)
    return turns


def turn_expert_counts(turn_rows):
    """-> {(layer, expert_id): count} for one turn"""
    counts = collections.Counter()
    for layer, pos, bp, eid, gate, norm in turn_rows:
        counts[(layer, eid)] += 1
    return counts


def turn_expert_saliency(turn_rows):
    """-> {(layer, expert_id): sum(gate*norm)} for one turn"""
    sal = collections.defaultdict(float)
    for layer, pos, bp, eid, gate, norm in turn_rows:
        sal[(layer, eid)] += gate * norm
    return sal


def build_keep_set(counts_list, top_n, weight_fn=None):
    """Build a keep set of top_n (layer, expert) pairs from a list of per-turn count dicts.

    weight_fn(turn_index_from_end) -> weight for recency weighting.
    Returns a set of (layer, expert_id) pairs.
    """
    combined = collections.Counter()
    n = len(counts_list)
    for i, counts in enumerate(counts_list):
        w = weight_fn(n - 1 - i) if weight_fn else 1.0
        for pair, cnt in counts.items():
            combined[pair] += cnt * w
    return set(pair for pair, _ in combined.most_common(top_n))


def coverage(keep_set, turn_counts):
    """Fraction of routing decisions in turn_counts whose pair is in keep_set."""
    total = sum(turn_counts.values())
    if total == 0:
        return 1.0
    covered = sum(cnt for pair, cnt in turn_counts.items() if pair in keep_set)
    return covered / total


def pair_coverage(keep_set, turn_counts):
    """Fraction of distinct pairs in turn_counts that are in keep_set."""
    if not turn_counts:
        return 1.0
    covered = sum(1 for pair in turn_counts if pair in keep_set)
    return covered / len(turn_counts)


def simulate(turns, top_n_values, window_values, decay_values):
    """Run all strategies across all turns and all parameter values.

    -> {strategy: {param: [{turn, coverage, pair_coverage, keep_size, freed_GB}, ...]}}
    """
    turn_counts = [turn_expert_counts(t) for t in turns]
    n_turns = len(turns)
    results = collections.defaultdict(lambda: collections.defaultdict(list))

    for ti in range(1, n_turns):
        past = turn_counts[:ti]
        future = turn_counts[ti]

        # oracle: this turn's own top-N pairs by frequency (upper bound)
        for top_n in top_n_values:
            s = build_keep_set([future], top_n=top_n)
            results['oracle'][top_n].append({
                'turn': ti + 1,
                'coverage': coverage(s, future),
                'pair_coverage': pair_coverage(s, future),
                'keep_size': len(s),
                'freed_GB': (TOTAL_PAIRS - len(s)) * MB_PER_EXPERT / 1000,
            })

        # static: turn 1 only
        for top_n in top_n_values:
            s = build_keep_set([turn_counts[0]], top_n=top_n)
            results['static'][top_n].append({
                'turn': ti + 1,
                'coverage': coverage(s, future),
                'pair_coverage': pair_coverage(s, future),
                'keep_size': len(s),
                'freed_GB': (TOTAL_PAIRS - len(s)) * MB_PER_EXPERT / 1000,
            })

        # cumulative: all past turns
        for top_n in top_n_values:
            s = build_keep_set(past, top_n=top_n)
            results['cumulative'][top_n].append({
                'turn': ti + 1,
                'coverage': coverage(s, future),
                'pair_coverage': pair_coverage(s, future),
                'keep_size': len(s),
                'freed_GB': (TOTAL_PAIRS - len(s)) * MB_PER_EXPERT / 1000,
            })

        # window-K: last K turns
        for K in window_values:
            window = past[-K:]
            for top_n in top_n_values:
                s = build_keep_set(window, top_n=top_n)
                results[f'window-{K}'][top_n].append({
                    'turn': ti + 1,
                    'coverage': coverage(s, future),
                    'pair_coverage': pair_coverage(s, future),
                    'keep_size': len(s),
                    'freed_GB': (TOTAL_PAIRS - len(s)) * MB_PER_EXPERT / 1000,
                })

        # decay-α: exponential recency weighting
        for alpha in decay_values:
            wfn = lambda d, a=alpha: math.exp(-a * d)
            for top_n in top_n_values:
                s = build_keep_set(past, top_n=top_n, weight_fn=wfn)
                results[f'decay-{alpha}'][top_n].append({
                    'turn': ti + 1,
                    'coverage': coverage(s, future),
                    'pair_coverage': pair_coverage(s, future),
                    'keep_size': len(s),
                    'freed_GB': (TOTAL_PAIRS - len(s)) * MB_PER_EXPERT / 1000,
                })

    return results, turn_counts


def print_summary(turns, turn_counts, results, top_n_values):
    n_turns = len(turns)
    print(f'\n{"="*80}')
    print(f'SESSION: {n_turns} turns')
    print(f'{"="*80}')

    # Per-turn stats
    print(f'\n{"Per-turn expert usage:":^80}')
    print(f'{"turn":>4} {"decisions":>10} {"unique":>7} {"L0":>4} {"L1":>4} {"L2":>4}')
    for i, tc in enumerate(turn_counts):
        per_layer = [sum(1 for (l, e) in tc if l == layer) for layer in range(N_LAYERS)]
        total_dec = sum(tc.values())
        print(f'{i+1:>4} {total_dec:>10} {len(tc):>7} {per_layer[0]:>4} {per_layer[1]:>4} {per_layer[2]:>4}')

    # Cross-turn overlap (Jaccard between consecutive turns)
    print(f'\n{"Consecutive-turn Jaccard overlap (unique pairs):":^80}')
    print(f'{"turns":>10} {"jaccard":>8} {"|A∩B|":>6} {"|A∪B|":>6}')
    for i in range(n_turns - 1):
        a, b = set(turn_counts[i].keys()), set(turn_counts[i + 1].keys())
        inter = len(a & b)
        union = len(a | b)
        j = inter / union if union > 0 else 0
        print(f'{i+1:>4}->{i+2:<4} {j:>8.3f} {inter:>6} {union:>6}')

    # Strategy comparison at each top-N
    for top_n in top_n_values:
        print(f'\n{"="*80}')
        print(f'TOP-N = {top_n}  (frees {(TOTAL_PAIRS - top_n) * MB_PER_EXPERT / 1000:.1f} GB)')
        print(f'{"="*80}')
        strategies = ['oracle', 'static', 'cumulative'] + \
                      [k for k in results if k.startswith('window-') or k.startswith('decay-')]
        print(f'{"strategy":>14} {"mean_cov":>9} {"min_cov":>8} {"mean_pair":>9} {"mean_size":>9}')
        for strat in sorted(strategies):
            if top_n not in results[strat]:
                continue
            rows = results[strat][top_n]
            if not rows:
                continue
            mc = sum(r['coverage'] for r in rows) / len(rows)
            minc = min(r['coverage'] for r in rows)
            mp = sum(r['pair_coverage'] for r in rows) / len(rows)
            ms = sum(r['keep_size'] for r in rows) / len(rows)
            print(f'{strat:>14} {mc:>9.3f} {minc:>8.3f} {mp:>9.3f} {ms:>9.0f}')

    # Detail: cumulative strategy per-turn at a few top-N values
    print(f'\n{"="*80}')
    print(f'Cumulative strategy, per-turn detail')
    print(f'{"="*80}')
    for top_n in [48, 96, 144, 192]:
        if top_n not in results['cumulative']:
            continue
        rows = results['cumulative'][top_n]
        print(f'\n  top_n={top_n}:')
        print(f'  {"turn":>4} {"cov":>6} {"pair_cov":>9} {"size":>5} {"freed_GB":>8}')
        for r in rows:
            print(f'  {r["turn"]:>4} {r["coverage"]:>6.3f} {r["pair_coverage"]:>9.3f} '
                  f'{r["keep_size"]:>5} {r["freed_GB"]:>8.1f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('log', help='v2 saliency log file')
    ap.add_argument('--out', default=None, help='output directory for JSON results')
    ap.add_argument('--gap', type=int, default=32, help='pos gap threshold for turn segmentation')
    args = ap.parse_args()

    rows = parse_log(args.log)
    print(f'# parsed {len(rows)} routing decisions from {args.log}', flush=True)

    turns = segment_turns(rows, gap_threshold=args.gap)
    print(f'# segmented into {len(turns)} turns (gap threshold {args.gap})', flush=True)

    top_n_values = [48, 96, 144, 192, 242]
    window_values = [1, 2, 3, 5]
    decay_values = [0.1, 0.3, 0.5, 1.0]

    results, turn_counts = simulate(turns, top_n_values, window_values, decay_values)
    print_summary(turns, turn_counts, results, top_n_values)

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        out = {
            'n_turns': len(turns),
            'n_decisions': len(rows),
            'turn_sizes': [sum(tc.values()) for tc in turn_counts],
            'turn_unique': [len(tc) for tc in turn_counts],
            'results': {s: {str(k): v for k, v in params.items()}
                        for s, params in results.items()},
        }
        path = os.path.join(args.out, 'drift-analysis.json')
        with open(path, 'w') as f:
            json.dump(out, f, indent=2)
        print(f'\n# JSON results: {path}')


if __name__ == '__main__':
    main()
