#!/usr/bin/env python3
"""Step 364: would the layers above 20 end sooner if fewer of their experts were loaded, the CPU taking the rest?
A model, not a run:  ~/venvs/ds-ref/bin/python results/prefill/1222-upper-loads/upper_loads.py ROUTE  (from ds-completion/)

ROUTE: a --log-routing file of the 6,106-token prompt (results/prefill/1201/runs/p20000.txt); its last tokens stand for
those of the 30,504-token prompt too. layers.tsv: the traced layers.
The model: a layer starts when the one before has ended and its loads are in; the loads of layer L start when layer
L - 2 has ended (its slots) and those of L - 1 are in, and take LOAD seconds a layer. A pair on the CPU costs
CPU_PAIR. The experts not on a die are the placement's beyond the dies' slots, less the 768 slots the prompt borrows.
"""
import os
import sys

import numpy as np

sys.path.insert(0, 'scripts')
from route_stats import read_log  # noqa: E402

CPU_PAIR = 0.143e-3        # s per (token, expert) with --canon, half-chunks of 256 (step 211)
ON_DIES, LENT = 6496, 768  # experts on a die with the plain settings; the slots the prompt borrows
LOAD = {'plain-30k': 0.305, 'plain-6k': 0.305, 'huge-30k': 0.212}  # s per layer: the period of the layers that wait, traced
MARGIN = {'plain-30k': 0, 'plain-6k': 0, 'huge-30k': 256}          # Runtime::prompt_margin
LAYERS = range(22, 40)

ids = (lambda d: d[d['prompt'] == 1]['ids'])(read_log(sys.argv[1])[0])
T = len(ids)
rank = [tuple(map(int, line.split()[:2])) for line in open('placements/study30.txt') if line.strip() and line[0] != '#']
place = {p: i for i, p in enumerate(rank)}
there, there_now = set(rank[:ON_DIES]), set(rank[:ON_DIES - LENT])


def uses(L, margin):
    """tokens layer L runs (in whole units of 256), and the uses of each expert by them"""
    first = max(0, T - margin - 128 * (40 - L)) // 256 * 256
    return T - first, np.bincount(ids[first:, L].ravel(), minlength=384)


def missing(L):
    return sorted((e for e in range(384) if (L, e) not in there_now), key=lambda e: place.get((L, e), 1e9))


def last_end(start, run, load, no_loads_from=40, alone=None):
    """the end of layer 39; load(L): seconds of layer L's loads; alone[L]: a layer that loads nothing"""
    end = {20: start[20] + run[20], 21: start[21] + run[21]}
    loaded = start[21]
    for L in LAYERS:
        if L < no_loads_from:
            loaded = max(end[L - 2], loaded) + load(L)
            end[L] = max(end[L - 1], loaded) + run[L]
        else:
            end[L] = end[L - 1] + alone[L]
    return end[39]


off = np.mean([[(L, int(e)) not in there for e in ids[t, L]] for t in range(0, T, 7) for L in range(40)])
print(f'# {T} tokens; uses not on a die, the whole prompt: {off:.3f} (step 211 measured 0.340)')
rows = [r.split() for r in open(os.path.join(os.path.dirname(__file__), 'layers.tsv')) if r[0] != '#'][1:]
for name in LOAD:
    start, run = ([float(r[c]) for r in rows if r[0] == name] for c in (2, 3))
    m, s = MARGIN[name], LOAD[name]
    today = last_end(start, run, lambda L: s)
    wait = sum(max(0, start[L] - start[L - 1] - run[L - 1]) for L in LAYERS)
    print(f'\n== {name}: the last layer ends at {start[39] + run[39]:.2f} s traced, {today:.2f} in the model; the host waits {wait:.2f} s after layer 21')
    print('layer tokens  experts used  not on a die, used   CPU s   traced run s')
    lap, sep, cum, unused = {}, {}, {}, []
    for L in range(21, 40):
        n, c = uses(L, m)
        miss = missing(L)
        cpu = c[miss].sum() * CPU_PAIR
        lap[L], sep[L] = max(1.11 * cpu, run[L]), cpu + run[L]  # beside die 0 as on the chunk path (step 211); after it
        cum[L] = np.concatenate([[0], np.cumsum(c[miss])])
        if L > 21:
            unused.append((c[miss] == 0).mean())
        print(f'{L:5d} {n:6d} {(c > 0).sum():13d} {(c[miss] > 0).sum():19d} {cpu:7.3f} {run[L]:14.3f}')
    print(f'of the missing experts of layers 22-39, never used: {100 * np.mean(unused):.0f}%')
    print('no loads from layer K on, s saved (CPU beside die 0 .. after it):')
    print('  ' + '  '.join(f'{K}: {today - last_end(start, run, lambda L: s, K, lap):.2f}..{today - last_end(start, run, lambda L: s, K, sep):.2f}' for K in range(30, 40)))

    def mix(a, b):
        """the share a of layer 22's missing experts loaded, by the placement's order, falling to b at layer 39"""
        share = {L: a + (b - a) * (L - 22) / 17 for L in LAYERS}
        longer = list(run)
        for L in LAYERS:
            longer[L] += (cum[L][-1] - cum[L][int((len(cum[L]) - 1) * share[L])]) * CPU_PAIR
        return today - last_end(start, longer, lambda L: s * share[L])

    print('the same share loaded in each, the rest on the CPU after die 0, s saved:  ' + '  '.join(f'{x}%: {mix(x / 100, x / 100):+.2f}' for x in range(90, 20, -10)))
    best = max((mix(a / 10, b / 10), a * 10, b * 10) for a in range(3, 11) for b in range(11))
    print(f'the share falling with the layer: best {best[0]:.2f} s, {best[1]}% at layer 22 to {best[2]}% at 39')
