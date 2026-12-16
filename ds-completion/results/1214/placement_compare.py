#!/usr/bin/env python3
"""Two placements against routing logs (step 337): how much of the first N pairs they share, and
the share of the logs' chosen experts (generated tokens) that the first N pairs of each serve.

    ~/venvs/ds-ref/bin/python results/1214/placement_compare.py A.txt B.txt LOG.bin... [--n 6070]

N: the pairs the engine places (6,070 on the four dies; step 325). A ranking made from the same
logs is in-sample for them.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'scripts'))
import numpy as np
import route_stats


def ranking(path):
    return [(int(l.split()[0]), int(l.split()[1])) for l in open(path) if l.strip() and not l.startswith('#')]


def main():
    args = sys.argv[1:]
    n = 6070
    if '--n' in args:
        i = args.index('--n')
        n = int(args[i + 1])
        del args[i:i + 2]
    A, B, logs = ranking(args[0]), ranking(args[1]), args[2:]
    sa, sb = set(A[:n]), set(B[:n])
    print(f'# A = {args[0]}, B = {args[1]}; the first {n} pairs of each')
    print(f'shared pairs: {len(sa & sb)} of {n} ({100 * len(sa & sb) / n:.1f}%)')
    per = {}
    for l in range(40):
        per[l] = (sum(1 for x in sa if x[0] == l), sum(1 for x in sb if x[0] == l), sum(1 for x in sa & sb if x[0] == l))
    print('per layer (A, B, shared): ' + ' '.join(f'{l}:{v[0]}/{v[1]}/{v[2]}' for l, v in per.items()))
    tot = ha = hb = 0
    print(f'{"log":24} {"tokens":>6} {"A":>6} {"B":>6}')
    for p in logs:
        pairs = pairs_of(p)
        t = len(pairs)
        x = sum(1 for k in pairs if k in sa)
        y = sum(1 for k in pairs if k in sb)
        tot += t; ha += x; hb += y
        print(f'{os.path.basename(p):24} {t // 240:6d} {100 * x / t:5.1f}% {100 * y / t:5.1f}%')
    print(f'{"all":24} {tot // 240:6d} {100 * ha / tot:5.1f}% {100 * hb / tot:5.1f}%')


def pairs_of(path):
    """every (layer, expert) chosen for a generated token of the log"""
    d, nl, k = route_stats.read_log(path)
    ids = d[d['prompt'] == 0]['ids']
    return [(l, int(e)) for t in ids for l in range(nl) for e in t[l]]


if __name__ == '__main__':
    main()
