#!/usr/bin/env python3
"""Step 382 (issue 256, idea 1): would a reply after a long prompt be faster from another set of experts on the dies?
A replay with the loads' time in it, not an engine run.

  ~/venvs/ds-ref/bin/python results/cache-start/sim.py      from ds-completion/; needs
    data/cache-start/moves.{log,json}  results/cache-start/record.py: where today's engine has every expert
    data/long4/route.bin, data/reply-start/route.bin   the same prompts' and replies' routing (--log-routing, step 373);
                                       the reply's tokens are checked against today's

The model. A forward finds an expert on a die or on the CPU. A step takes front(M) for its M tokens and, per layer
with a miss, 0.238 ms per distinct missed expert less 0.104 (step 373's replay, with step 374's faster kernel); front's
constant is fitted to the five measured replies. The cache is the engine's (expert_cache.cpp): counts over the last
256 tokens, a rebalance every 8, a newcomer has 2 uses and more than its victim, 800 loads a second. A victim leaves at once; a
load takes 1.55 ms on die 1 and 2.75 on dies 2 and 3, one at a time per die, and is seen by the next step. Die 0's set is fixed.
"""
import collections
import json
import os
import sys

os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np  # noqa: E402
sys.path.insert(0, 'scripts')
from route_stats import read_log  # noqa: E402

NP, NL, NX = 15360, 40, 384
LOAD_MS = {1: 1.55, 2: 2.75, 3: 2.75}
MISS_MS, LAYER_MS = 0.238, 0.104
O = 'data/cache-start/'
NAMES = ['code', 'chinese', 'barriers', 'licence', 'readme-30k']
FRONT = [0, 33.8, 34.8, 43.0, 47.1, 50.8, 54.3]  # a step's time without misses, by its tokens; plus Prompt.base
STUDY = np.zeros(NP)
_r = [int(a) * NX + int(b) for a, b, *_ in (l.split() for l in open('placements/study30.txt') if l[0] != '#')]
STUDY[_r] = np.linspace(1, 0.001, len(_r))


def counts(k):
    return np.bincount(k.ravel(), minlength=NP)


class Prompt:
    base = 0.0

    def __init__(self, i):
        self.name = NAMES[i]
        path, j = ('data/reply-start/route.bin', 0) if i == 4 else ('data/long4/route.bin', i)
        d = read_log(path, committed_only=False)[0]
        pr = d['prompt']
        b = np.r_[np.flatnonzero(np.r_[True, pr[1:] != pr[:-1]]), len(d)]
        a, m, z = b[2 * j], b[2 * j + 1], b[2 * j + 2]
        K = (np.arange(NL)[None, :, None] * NX + d['ids'][a:z]).reshape(z - a, -1)
        self.P, self.G = K[:m - a], K[m - a:]
        gs = d['step'][m:z]
        cut = np.r_[np.flatnonzero(np.r_[True, gs[1:] != gs[:-1]]), len(gs)]
        self.steps = [self.G[x:y] for x, y in zip(cut[:-1], cut[1:])]
        self.pos = d['pos'][m:z]
        self.last = {int(p): r for r, p in enumerate(self.pos)}  # a position's last record is the accepted token's
        got = json.load(open(O + 'moves.json'))[self.name]
        self.gen_ms = float(got['end']['gen_s']) * 1e3
        toks = [int(d['token'][m + self.last[p]]) for p in sorted(self.last)]
        n = min(len(toks), len(got['ids'])) - 1  # (the last position may hold a rejected draft: nothing ran after it)
        self.same = toks[:n] == got['ids'][:n]
        self.moves(i)

    def moves(self, i):
        """the dies at the reply's first step, what is being loaded then, and the dies at every later forward"""
        own, pend, seen, st = {}, {}, -1, None
        die = np.full(NP, -1)
        self.real = {}
        for l in open(O + 'moves.log'):
            t, ev, x, s, L, e, why = l.rstrip('\n').split('\t')
            if ev == 'mark':
                if why == 'prompt-end':
                    if seen == i:
                        break
                    seen += 1
                elif why == 'forward' and seen == i:
                    if st is None:
                        st = die.copy(), dict(pend)
                    for t_ in range(int(L)):
                        self.real[int(e) + t_] = die.copy()
                continue
            if ev == 'pool':
                continue
            q, k = (int(x), int(s)), int(L) * NX + int(e)
            if ev in ('place', 'in'):
                own[q] = k
                die[k] = q[0]
                pend.pop(q, None)
            elif ev == 'out':
                own.pop(q, None)
                die[k] = -1
            elif ev == 'load':
                pend[q] = (k, why)
        self.die, p0 = st
        self.pend = [(k, q[0]) for q, (k, w) in p0.items()]
        self.kinds = collections.Counter(w for k, w in p0.values())
        self.slots = int((self.die >= 0).sum()) + len(self.pend)
        self.in_place = self.die.copy()
        for k, x in self.pend:
            self.in_place[k] = x

    def front(self, M):
        return FRONT[min(M, 6)] + Prompt.base

    def sim(self, die=None, pend=None, cap=800., minc=2, burst=None, keep_tabs=False, load=1.):
        """burst: (min count, how many): swaps in one go before the first step, whatever the rate allows"""
        W, period = 256, 8
        load_ms = {x: max(1e-6, load * t) for x, t in LOAD_MS.items()}
        die = (self.die if die is None else die).copy()
        loading = np.zeros(NP, bool)
        q = {1: [], 2: [], 3: []}
        for k, x in (self.pend if pend is None else pend):
            loading[k] = True
            q[x].append(k)
        c = counts(self.P[-W:]).astype(float)
        H = collections.deque(self.P[-W:])
        lastu = np.full(NP, -1.)
        for i, r in enumerate(self.P[-W:]):
            lastu[r] = i
        tick, bucket, since, nload, plan = float(W), 0., 0, 0, [[], []]
        busy = dict.fromkeys(q, 0.)
        out, tabs = [], []

        def ranked(least):
            s = c + lastu / 1e7
            cand = np.flatnonzero((die < 0) & ~loading & (c >= least))
            cand = cand[np.argsort(-s[cand], kind='stable')]
            res = np.flatnonzero(die > 0)
            res = res[np.argsort(s[res], kind='stable')]
            n = min(len(cand), len(res))
            good = c[cand[:n]] > c[res[:n]]
            n = n if good.all() else int(np.argmin(good))
            return [list(cand[:n]), list(res[:n])]

        def swap(k, v):
            x = die[v]
            die[v] = -1
            loading[k] = True
            q[x].append(k)
        if burst:
            for k, v in list(zip(*ranked(burst[0])))[:burst[1]]:
                swap(k, v)
                nload += 1
        for ks in self.steps:
            M, u = len(ks), np.unique(ks)
            m = u[die[u] < 0]
            n = np.bincount(m // NX, minlength=NL)
            wait = np.maximum(0, MISS_MS * n - LAYER_MS)[n > 0].sum()
            dt = self.front(M) + wait
            out.append((M, (die[ks] < 0).sum(), wait, dt))
            if keep_tabs:
                tabs.append(die.copy())
            for x in q:
                left = dt + busy[x]
                n = min(int(left // load_ms[x]), len(q[x]))
                for k in q[x][:n]:
                    die[k] = x
                    loading[k] = False
                q[x] = q[x][n:]
                busy[x] = left - n * load_ms[x] if q[x] else 0.
            for r in ks:
                c[r] += 1
                lastu[r] = tick
                H.append(r)
                tick += 1
            while len(H) > W:
                c[H.popleft()] -= 1
            since += M
            if since >= period:
                since = 0
                plan = ranked(minc)
            bucket = min(bucket + cap * dt / 1e3, max(1, cap * .2))
            while plan[0] and bucket >= 1:
                k, v = plan[0].pop(0), plan[1].pop(0)
                if loading[k] or die[k] >= 0 or die[v] < 1:
                    continue
                swap(k, v)
                bucket -= 1
                nload += 1
        o = np.array(out)
        return (o, nload, tabs) if keep_tabs else (o, nload)

    def best(self, score, home=False):
        """the best set by a score in the same number of slots; die 0's kept unless home"""
        d = self.in_place.copy()
        n0 = int((d == 0).sum())
        n = int((d > 0).sum()) + (n0 if home else 0)
        d[(d >= 0) if home else (d > 0)] = -1
        o = np.argsort(-score, kind='stable')
        o = o[d[o] < 0][:n]
        if home:
            d[o[:n0]] = 0
            o = o[n0:]
        d[o] = np.arange(len(o)) % 3 + 1
        return d

    def hit(self, d):
        return 100 * (d[self.G] >= 0).mean()


def first(o, n=75):
    return o[:np.searchsorted(np.cumsum(o[:, 0]), n) + 1, 3].sum()


def fifths(m):
    return ' '.join('%4.1f' % (100 * x.mean() / 240) for x in np.array_split(m, 5))


def cases(p):
    last = counts(p.P[-256:]).astype(float)
    tie = STUDY * .5
    here = (p.in_place >= 0) * .25
    r = collections.OrderedDict()
    r['today'] = p.sim()
    r["today's loads all in place at once"] = p.sim(p.in_place, [])
    r['last 256 tokens\' best, dies 1-3, in place'] = p.sim(p.best(last + tie + here), [])
    r['  the same, die 0 too'] = p.sim(p.best(last + tie + here, True), [])
    r['whole prompt\'s best, dies 1-3, in place'] = p.sim(p.best(counts(p.P) + tie), [])
    for w in (64, 128, 512, 1024, 2048):
        r["last %d tokens' best, dies 1-3, in place" % w] = p.sim(p.best(counts(p.P[-w:]) + tie + here), [])
    for f in (.03, .1, .3):
        r["last 256 + %.2f x the whole prompt's, in place" % f] = p.sim(p.best(last + f * counts(p.P) * 256 / len(p.P) + tie), [])
    r['no swaps in the reply'] = p.sim(cap=0)
    for n in (384, 768, 10**6):
        r['burst, 2 uses, %s swaps' % (n if n < 10**6 else 'all')] = p.sim(burst=(2, n))
    for n in (384, 768, 10**6):
        r['burst, 1 use, %s swaps' % (n if n < 10**6 else 'all')] = p.sim(burst=(1, n))
    r['burst, 1 use, all; 1 use after it too'] = p.sim(burst=(1, 10**6), minc=1)
    r['burst, 1 use, all; loads take no time'] = p.sim(p.in_place, [], burst=(1, 10**6), load=0.)
    r['no burst; loads take no time'] = p.sim(p.in_place, [], load=0.)
    own = p.best(counts(p.G).astype(float) + last / 1e3)
    r["the reply's own best, dies 1-3 (a bound)"] = p.sim(own, [])
    r['  and no swaps'] = p.sim(own, [], cap=0)
    r["  the same, die 0 too, no swaps"] = p.sim(p.best(counts(p.G).astype(float) + last / 1e3, True), [], cap=0)
    return r


def one(i):
    return Prompt(i)


def run(a):
    p, Prompt.base = a
    return cases(p)


def main():
    import multiprocessing as mp
    with mp.Pool(5) as pool:
        ps = pool.map(one, range(5))
    for _ in range(12):  # front's constant: the five replies' modelled time is the measured (tokens' steps as logged)
        err = sum(p.sim()[0][:, 3].sum() - p.gen_ms for p in ps) / sum(len(p.steps) for p in ps)
        Prompt.base -= err
    print('# a step without misses: %s ms by tokens' % ' '.join('%.1f' % (f + Prompt.base) for f in FRONT[1:]))
    print("\n1. The model against today's engine")
    for p in ps:
        o, n, tabs = p.sim(keep_tabs=True)
        of = np.repeat(np.arange(len(p.steps)), [len(s) for s in p.steps])
        seq = [x for x in sorted(p.last) if x in p.real]
        a = np.array([(p.real[x][p.G[p.last[x]]] < 0).sum() for x in seq])
        b = np.array([(tabs[of[p.last[x]]][p.G[p.last[x]]] < 0).sum() for x in seq])
        print('%-11s same reply %s | %d slots, being loaded at the start %s | reply %.2f s, modelled %.2f | CPU %% by fifth: engine %.1f [%s] model %.1f [%s]' % (
            p.name, p.same, p.slots, dict(p.kinds), p.gen_ms / 1e3, o[:, 3].sum() / 1e3, 100 * a.mean() / 240, fifths(a), 100 * b.mean() / 240, fifths(b)))
    print("\n2. The set at the reply's start: % of the reply's uses it would serve if nothing moved")
    print('%-11s %8s %8s %8s %8s %8s | the last 256 tokens\' pairs: distinct, used 2+; not on a die (loads done): all, used 2+' % ('', 'study30', 'today', 'last256', '+die 0', 'own'))
    for p in ps:
        last = counts(p.P[-256:])
        s30 = np.full(NP, -1)
        s30[np.argsort(-STUDY, kind='stable')[:p.slots]] = 1
        sc = last + STUDY * .5 + (p.in_place >= 0) * .25
        off = p.in_place < 0
        print('%-11s %8.1f %8.1f %8.1f %8.1f %8.1f | %5d %5d; %5d %5d' % (p.name, p.hit(s30), p.hit(p.in_place), p.hit(p.best(sc)), p.hit(p.best(sc, True)), p.hit(p.best(counts(p.G).astype(float))),
              (last > 0).sum(), (last > 1).sum(), (off & (last > 0)).sum(), (off & (last > 1)).sum()))
    with mp.Pool(5) as pool:
        rs = pool.map(run, [(p, Prompt.base) for p in ps])
    print('\n3. The reply of 300 tokens from another start: speed against today, %: the whole reply / its first 75 tokens; CPU % and loads: means')
    print('%-44s %s %15s   %5s %6s' % ('', ' '.join('%13s' % p.name for p in ps), 'all', 'CPU %', 'loads'))
    t = [r['today'] for r in rs]
    for k in rs[0]:
        f = lambda f_, i: 100 * (f_(t[i][0]) / f_(rs[i][k][0]) - 1)  # noqa: E731
        whole = lambda o: o[:, 3].sum()  # noqa: E731
        tot = lambda f_: 100 * (sum(f_(x[0]) for x in t) / sum(f_(r[k][0]) for r in rs) - 1)  # noqa: E731
        print('%-44s %s %+7.1f /%+6.1f   %5.1f %6.0f' % (k, ' '.join('%+6.1f/%+6.1f' % (f(whole, i), f(first, i)) for i in range(5)), tot(whole), tot(first),
              np.mean([100 * r[k][0][:, 1].sum() / (240 * r[k][0][:, 0].sum()) for r in rs]), np.mean([r[k][1] for r in rs])))


if __name__ == '__main__':
    main()
