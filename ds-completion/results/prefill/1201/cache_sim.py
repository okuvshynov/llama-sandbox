#!/usr/bin/env python3
"""What an expert cache that adapts at prompt-chunk boundaries could move off the CPU (README step 211).

  python3 results/prefill/1201/cache_sim.py ROUTE_LOG [--placement placements/study30.txt] [--resident 6097] [--fixed 802]

ROUTE_LOG: --log-routing of a prompt (rt.cpp, "Routing log format"). Model: the top --resident
experts of the placement are on GPUs at the start, the top --fixed of them never leave (die 0;
which experts die 0 really holds is not read here: an approximation). After each chunk of C
tokens, up to N experts not on a GPU replace residents, most used in the prompt so far first,
least used resident out first, a swap only if the newcomer was used more. Printed: the share of
(token, expert) pairs left to the CPU and the loads made.
"""
import argparse, array, struct
ap = argparse.ArgumentParser()
ap.add_argument('log'); ap.add_argument('--placement', default='placements/study30.txt')
ap.add_argument('--resident', type=int, default=6097); ap.add_argument('--fixed', type=int, default=802)
a = ap.parse_args()
raw = open(a.log, 'rb').read()
assert raw[:4] == b'DSRT'
ver, nl, k = struct.unpack('<3i', raw[4:16])
rec = 16 + nl * k * 2 + nl * k * 4
NE = 384
key = []  # per prompt token: its pair keys (layer * 384 + expert)
for t in range((len(raw) - 16) // rec):
    o = 16 + t * rec
    if struct.unpack_from('<4i', raw, o)[2] != 1: continue
    ids = array.array('h'); ids.frombytes(raw[o + 16:o + 16 + nl * k * 2])
    key.append([(j // k) * NE + e for j, e in enumerate(ids) if e >= 0])
n = len(key); total = sum(map(len, key))
rank = [tuple(map(int, l.split()[:2])) for l in open(a.placement) if l.strip() and not l.startswith('#')]
order = [L * NE + e for L, e in rank]
res0 = set(order[:a.resident]); fixed = set(order[:a.fixed])
print(f'# {a.log}: {n} prompt tokens, {nl} layers, {k} experts per token; {a.resident} experts on GPUs, {a.fixed} fixed')
print(f'# static placement: {100 * sum(x not in res0 for t in key for x in t) / total:.1f}% of pairs on the CPU')
print('# chunk  loads/boundary |  CPU share of pairs: whole prompt, by chunk (first 6, last) | loads made | distinct experts used')
for C in (512, 256, 128):
    for N in (0, 250, 500, 1000, 2000, 10**6):
        res = set(res0); cnt = {}; loads = 0; shares = []; cpu = 0
        for c0 in range(0, n, C):
            kk = [x for t in key[c0:c0 + C] for x in t]
            miss = sum(x not in res for x in kk); cpu += miss; shares.append(miss / len(kk))
            for x in kk: cnt[x] = cnt.get(x, 0) + 1
            if N:
                new = sorted((x for x in cnt if x not in res), key=lambda x: -cnt[x])[:N]
                vic = sorted((x for x in res if x not in fixed), key=lambda x: cnt.get(x, 0))
                m = 0
                while m < len(new) and m < len(vic) and cnt[new[m]] > cnt.get(vic[m], 0): m += 1
                res.difference_update(vic[:m]); res.update(new[:m]); loads += m
        s = ' '.join(f'{100 * x:4.1f}' for x in shares[:6]) + f' .. {100 * shares[-1]:4.1f}'
        print(f'  {C:4d}  {("all" if N == 10**6 else N):>5} | {100 * cpu / total:5.1f}% | {s} | {loads:6d} | {len(cnt)}')
