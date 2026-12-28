#!/usr/bin/env python3
"""Step 384: would an expert split between a die and the CPU wait less for the CPU than whole experts, at the same die memory?
A simulation on five replies' routing, not an engine run.

  ~/venvs/ds-ref/bin/python results/expert-split/split.py > FILE      from ds-completion/; needs what
    results/cache-start/sim.py needs (its Prompt reads the logs: data/cache-start/, data/long4/, data/reply-start/)

The model. The dies have room for 6,070 whole experts. `gone` of the least used of them are given up and their room holds a part
of more experts. Per step and layer the wait is 0.238 ms per distinct missed expert less 0.104 (step 382's), a part in
proportion to its bytes: a CPU's expert costs the same per byte in gate, up and down (step 381). The cache is idealised, the same for all rows:
every 8 tokens the experts most used in the last 256 are in place at once, die 0's too. "own": the set counted on the
reply itself, no swaps (a bound).
The ways to split:
  neurons     a share of gate's and up's rows and of down's columns on a die, the rest on the CPU, side by side
  gate/up     gate and up on a die, then down on the CPU: 0.10 ms for the die's part with its copies, 0.04 for the hand-off (both
              assumed); the CPU does its whole misses meanwhile. "xN": down N times faster, as if prefetched by then
  down        gate and up on the CPU, then down on a die: 0.06 ms for the way back (assumed)
"""
import importlib.util
import multiprocessing as mp

spec = importlib.util.spec_from_file_location('cache_start_sim', 'results/cache-start/sim.py')
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)
np, NP, NL, NX = sim.np, sim.NP, sim.NL, sim.NX
MISS, OFF, K = sim.MISS_MS, sim.LAYER_MS, 6070


def cost(kind, n0, n1):
    """a step's wait, ms, by layer: n0 experts whole on the CPU, n1 in part"""
    how, v = kind
    if how == 'neurons':  # v: the die's share
        t = MISS * n0 + MISS * (1 - v) * n1
    elif how == 'gate/up':  # v: (the die's part, the hand-off, down's speed)
        t = np.where(n1 > 0, np.maximum(MISS * n0, v[0]) + v[1] + MISS / 3 / v[2] * n1, MISS * n0)
    else:  # down; v: the way back
        t = MISS * n0 + MISS * 2 / 3 * n1 + np.where(n1 > 0, v, 0)
    return np.maximum(0, t - OFF).sum()


def variants():
    out = [('whole experts', ('neurons', 1.), K, 0)]
    for gone in (300, 1000, 2000, 4000, K):
        for f in (1 / 2, 2 / 3):
            out.append(('neurons, %.2f on a die' % f, ('neurons', f), K - gone, int(gone / f)))
        for name, v in (('', (.10, .04, 1.)), (', x1.2', (.10, .04, 1.2)), (', x2', (.10, .04, 2.))):
            out.append(('gate/up on a die' + name, ('gate/up', v), K - gone, int(gone * 1.5)))
        out.append(('down on a die', ('down', .06), K - gone, min(gone * 3, NP - K + gone)))
    return out


def one(i):
    """per variant: [ms, whole misses, parts] per step; for the cache and for the reply's own set"""
    p, res = sim.Prompt(i), []
    for own in (False, True):
        steps, H, since, order = [], list(p.P[-256:]), 99, None
        for st in p.steps:
            if since >= 8:
                since = 0
                w = np.array(H[-256:])
                c = sim.counts(p.G if own else w).astype(float)
                if not own:
                    last = np.zeros(NP)
                    for j, r in enumerate(w):
                        last[r] = j
                    c += last / 1e4 + sim.STUDY / 1e4
                rank = np.empty(NP, int)
                rank[np.argsort(-c, kind='stable')] = np.arange(NP)
            u = np.unique(st)
            steps.append((u // NX, rank[u]))
            H.extend(st)
            since += len(st)
        rows = []
        for _, kind, a, b in variants():
            t = np.zeros(3)
            for L, r in steps:
                n0 = np.bincount(L[r >= a + b], minlength=NL)
                n1 = np.bincount(L[(r >= a) & (r < a + b)], minlength=NL)
                t += cost(kind, n0, n1), n0.sum(), n1.sum()
            rows.append(t / len(p.steps))
        res.append(rows)
    return np.array(res), len(p.steps), sum(len(s) for s in p.steps)


def main():
    with mp.Pool(5) as pool:
        got = pool.map(one, range(5))
    r = np.mean([g[0] for g in got], axis=0)
    print('# five replies, %.2f tokens a step; per step, the mean of the replies' % (sum(g[2] for g in got) / sum(g[1] for g in got)))
    for k, name in enumerate(('the cache of the last 256 tokens', "the reply's own best set, no swaps (a bound)")):
        print('\n%s\n%-28s %6s %6s %9s %7s %12s %6s' % (name, '', 'whole', 'parts', 'wait, ms', '', 'CPU: whole', 'parts'))
        for (n, _, a, b), t in zip(variants(), r[k]):
            print('%-28s %6d %6d %9.2f %+7.2f %12.1f %6.1f' % (n, a, b, t[0], t[0] - r[k][0][0], t[1], t[2]))


if __name__ == '__main__':
    main()
