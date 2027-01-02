#!/usr/bin/env python3
"""Step 420: step 418's replay (sim.py beside it: its data, its costs) with what can be built simply: the cache's window of 256 tokens
picked evenly of the last N generated ones. How long a history, and may the picked tokens leave oldest first?

  ~/venvs/ds-ref/bin/python results/cache-turns/sim_pick.py > results/cache-turns/sim_pick.txt      from ds-completion/, ~10 s
"""
import collections
import json
import multiprocessing as mp
import os
import sys

os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np  # noqa: E402
sys.path.insert(0, 'scripts')
from route_stats import read_log  # noqa: E402

NP, NL, NX, W = 15360, 40, 384, 256
LOAD_MS = {1: 1.55, 2: 2.75, 3: 2.75}
MISS_MS, LAYER_MS = 0.238, 0.104
O = 'data/turns/'
M = O + 'moves-failed-20270101-222523/'  # request 6 had a wrong reply there (issue 284)
# the follow-ups whose last reply and prompt were the logged ones and ran with loads: not 6 (wrong), 7 and 8 (they came after 6 and
# its repeat), 9 (140 new tokens, no loads)
USED = [2, 3, 4, 5, 10, 11, 12]
FRONT = [0, 33.8, 34.8, 43.0, 47.1, 50.8, 54.3]
STUDY = np.zeros(NP)
_r = [int(a) * NX + int(b) for a, b, *_ in (l.split() for l in open('placements/study30.txt') if l[0] != '#')]
STUDY[_r] = np.linspace(1, 0.001, len(_r))


def counts(k):
    return np.bincount(np.asarray(k).ravel(), minlength=NP).astype(float)


def read_moves():
    """per prompt: the dies and the swaps in flight at its end, the borrowed slots and what the engine loaded into them; per position the dies"""
    die, pend, turns, real = np.full(NP, -1, np.int8), {}, [], []
    for l in open(M + 'moves.log'):
        t, ev, x, s, L, e, why = l.rstrip('\n').split('\t')
        if ev == 'mark':
            if why == 'prompt-end':
                turns.append({'T': int(L), 'die': die.copy(), 'swaps': [(k, q[0]) for q, (k, w) in pend.items() if w == 'swap'], 'back': []})
                real.append({})
            elif why == 'forward' and turns:
                for i in range(int(L)):
                    real[-1][int(e) + i] = die.copy()
            continue
        if ev == 'pool':
            continue
        q, k = (int(x), int(s)), int(L) * NX + int(e)
        if ev in ('place', 'in'):
            die[k] = q[0]
            pend.pop(q, None)
        elif ev == 'out':
            die[k] = -1
        elif ev == 'load':
            pend[q] = (k, why)
            if why == 'back':
                turns[-1]['back'].append((k, q[0]))
    return turns, real


class Reply:
    base = 0.0

    def __init__(self, i, d, b, turn, real, row):
        self.i, self.row, self.real = i, row, real
        a, m, z = b[2 * i], b[2 * i + 1], b[2 * i + 2]
        K = lambda x, y: (np.arange(NL)[None, :, None] * NX + d['ids'][x:y]).reshape(y - x, -1)  # noqa: E731
        self.n_prompt = m - a
        self.P = K(max(a, m - 1 - 2048), m - 1)  # the last token runs alone, as the reply's first step
        self.G = K(m - 1, z)
        gs = d['step'][m - 1:z]
        cut = np.r_[np.flatnonzero(np.r_[True, gs[1:] != gs[:-1]]), len(gs)]
        self.steps = [self.G[x:y] for x, y in zip(cut[:-1], cut[1:])]
        self.last = {int(p): r for r, p in enumerate(d['pos'][m - 1:z])}
        self.past = [K(b[2 * j + 1], b[2 * j + 2]) for j in range(i)]  # the replies before
        self.C = self.past[-1][-W:] if i else None
        self.gen_ms = row['gen_s'] * 1e3
        self.die, self.swaps, self.back = turn['die'], turn['swaps'], turn['back']
        self.lent = [x for k, x in self.back]

    def front(self, M):
        return FRONT[min(M, 6)] + self.base

    def refill(self, c, lastu):
        loading = np.zeros(NP, bool)
        loading[[k for k, x in self.swaps]] = True
        cand = np.flatnonzero((self.die < 0) & ~loading)
        cand = cand[np.argsort(-(c[cand] + lastu[cand] / 1e7), kind='stable')]
        return list(zip(cand[:len(self.lent)].tolist(), self.lent))

    def sim(self, tail=1., last=0., refill=None, at_once=None, cap=800., tabs=None, past=None, pick=None):
        """tail, last: the weights of the prompt's last 256 tokens and of the last reply's; refill: other weights for the
        borrowed slots alone; past: uses of more tokens in place of the last reply's 256, scaled to as many, leaving evenly; at_once: a set of dies that is there, with no load in flight"""
        lastu = np.full(NP, -1e4)
        for j, r in enumerate(self.C):
            lastu[r] = j - W
        for j, r in enumerate(self.P[-W:]):
            lastu[r] = j
        cP, cC = counts(self.P[-W:]), counts(self.C)
        if past is not None:
            cC = counts(past) * W / len(past)
        c, fade = tail * cP + last * cC, W
        if pick is not None:  # the window: 256 tokens picked evenly of the last `n` generated ones, in an order that leaves evenly
            g = np.concatenate(self.past)[-pick[0]:]
            n = min(W, len(g))
            idx = np.arange(n) * len(g) // n
            if pick[1]:
                idx = idx[np.argsort(np.arange(n) * 97 % 256, kind='stable')]
            rows = g[idx]
            cP, cC, tail, last = counts(rows), cC * 0, 1., 0.
            c = cP.copy()
            H = collections.deque((r, 1.) for r in rows)
            HC = collections.deque()
        else:
            H = collections.deque((r, tail) for r in self.P[-W:])
            HC = collections.deque((r, last) for r in self.C)
        loading, q = np.zeros(NP, bool), {1: [], 2: [], 3: []}
        die = (self.die if at_once is None else at_once).copy()
        if at_once is None:
            w = refill or (tail, last)
            for k, x in self.refill(w[0] * cP + w[1] * cC, lastu) + self.swaps:
                loading[k] = True
                q[x].append(k)
        tick, since, nload, plan = float(W), 0, 0, [[], []]
        busy, out = dict.fromkeys(q, 0.), []

        def ranked():
            s = c + lastu / 1e7
            cand = np.flatnonzero((die < 0) & ~loading & (c >= 2))
            cand = cand[np.argsort(-s[cand], kind='stable')]
            res = np.flatnonzero(die > 0)
            res = res[np.argsort(s[res], kind='stable')]
            n = min(len(cand), len(res))
            good = c[cand[:n]] > c[res[:n]]
            n = n if good.all() else int(np.argmin(good))
            return [list(cand[:n]), list(res[:n])]

        def start(bucket):
            n = 0
            while plan[0] and bucket >= 1:
                k, v = plan[0].pop(0), plan[1].pop(0)
                if loading[k] or die[k] >= 0 or die[v] < 1:
                    continue
                q[int(die[v])].append(k)
                die[v] = -1
                loading[k] = True
                bucket -= 1
                n += 1
            return bucket, n
        bucket = min(160., cap * .2)
        if cap:
            plan = ranked()
            bucket, nload = start(bucket)
        for ks in self.steps:
            M, u = len(ks), np.unique(ks)
            n = np.bincount(u[die[u] < 0] // NX, minlength=NL)
            wait = np.maximum(0, MISS_MS * n - LAYER_MS)[n > 0].sum()
            dt = self.front(M) + wait
            out.append((M, (die[ks] < 0).sum(), wait, dt))
            if tabs is not None:
                tabs.append(die.copy())
            for x in q:
                left = dt + busy[x]
                n = min(int(left // LOAD_MS[x]), len(q[x]))
                for k in q[x][:n]:
                    die[k] = x
                    loading[k] = False
                q[x] = q[x][n:]
                busy[x] = left - n * LOAD_MS[x] if q[x] else 0.
            for r in ks:
                c[r] += 1
                lastu[r] = tick
                H.append((r, 1.))
                tick += 1
                if past is not None and fade:
                    fade -= 1
                    c -= last * cC / W
                    if not fade:
                        c = np.round(c)  # whole numbers again
                elif past is None and HC:
                    r_, w_ = HC.popleft()
                    c[r_] -= w_
            while len(H) > W:
                r_, w_ = H.popleft()
                c[r_] -= w_
            since += M
            if cap and since >= 8:
                since = 0
                plan = ranked()
            bucket = min(bucket + cap * dt / 1e3, max(1, cap * .2))
            bucket, n = start(bucket)
            nload += n
        return np.array(out), nload

    def today(self):
        """the dies when today's refill and the swaps in flight are done"""
        d = self.die.copy()
        for k, x in self.back + self.swaps:
            d[k] = x
        return d

    def best(self, score):
        d = self.today()
        n = int((d > 0).sum())
        d[d > 0] = -1
        o = np.argsort(-score, kind='stable')
        o = o[d[o] < 0][:n]
        d[o] = np.arange(len(o)) % 3 + 1
        return d

    def hit(self, d, n=None):
        return 100 * (d[self.G[:n]] >= 0).mean()

    def scores(self):
        t, c = counts(self.P[-W:]), counts(self.C)
        tie = STUDY * .5 + (self.today() >= 0) * .25
        return collections.OrderedDict([
            ("the prompt's last 256", t + tie), ("the last reply's last 256", c + tie), ('both', t + c + tie),
            ('all of the last reply', counts(self.past[-1]) + tie), ('all replies before', counts(np.concatenate(self.past)) + tie),
            ("all replies before + the prompt's 256", counts(np.concatenate(self.past)) * W / sum(map(len, self.past)) + t + tie)])

    def cases(self):
        r = collections.OrderedDict()
        r['today: the prompt only'] = self.sim()
        r['all of the last reply, scaled'] = self.sim(0., 1., past=self.past[-1])
        for n in (256, 384, 512, 768, 1024, 2048, 10**6):
            for even in (1, 0):
                r['256 of the last %d generated, %s' % (n, 'leaving evenly' if even else 'oldest first')] = self.sim(pick=(n, even))
        return r


def fit(p):
    for _ in range(12):
        p.base -= (p.sim()[0][:, 3].sum() - p.gen_ms) / len(p.steps)
    return p


def whole(o):
    return o[:, 3].sum()


def first(o, n=75):
    return o[:np.searchsorted(np.cumsum(o[:, 0]), n) + 1, 3].sum()


def check(p):
    tabs = []
    p.sim(tabs=tabs)
    of = np.repeat(np.arange(len(p.steps)), [len(s) for s in p.steps])
    seq = [x for x in sorted(p.last) if x in p.real]
    a = np.array([(p.real[x][p.G[p.last[x]]] < 0).sum() for x in seq])
    b = np.array([(tabs[of[p.last[x]]][p.G[p.last[x]]] < 0).sum() for x in seq])
    lastu = np.full(NP, -1e4)
    for j, r in enumerate(p.P[-W:]):
        lastu[r] = j
    mine = {k for k, x in p.refill(counts(p.P[-W:]), lastu)}
    return len(mine & {k for k, x in p.back}), a, b


def main():
    d = read_log(O + 'route.bin', committed_only=False)[0]
    pr = d['prompt']
    b = np.r_[np.flatnonzero(np.r_[True, pr[1:] != pr[:-1]]), len(d)]
    rows = [json.loads(l) for l in open(M + 'replay.jsonl')]
    turns, real = read_moves()
    # the prompts with loads are in the log in order; each used one is found by its number of tokens (all but the last one)
    at, j = {}, 0
    for i, r in enumerate(rows):
        if r['request'] not in USED:
            continue
        while turns[j]['T'] != r['prompt_tokens'] - r['kept'] - 1:
            j += 1
        at[i] = j
        assert r['same'] and d['pos'][b[2 * i]] == r['kept'] and b[2 * i + 1] - b[2 * i] == r['prompt_tokens'] - r['kept'], i
        j += 1
    with mp.Pool(len(USED)) as pool:
        ps = pool.map(fit, [Reply(i, d, b, turns[j], real[j], rows[i]) for i, j in at.items()])
        ck = pool.map(check, ps)
        rs = pool.map(Reply.cases, ps)
    print('1. The replies, and the model against the engine')
    print('request  new tokens  reply  context | refill: of the engine\'s, the same | a step without misses, ms | CPU %: engine, model; by fifth')
    fifths = lambda m: ' '.join('%4.1f' % (100 * x.mean() / 240) for x in np.array_split(m, 5))  # noqa: E731
    for p, (same, x, y) in zip(ps, ck):
        print('%7d %11d %6d %8d | %4d of %d | %5.1f | %4.1f [%s]  %4.1f [%s]' % (p.row['request'], p.n_prompt, p.row['generated'], p.row['prompt_tokens'], same, len(p.back),
              FRONT[1] + p.base, 100 * x.mean() / 240, fifths(x), 100 * y.mean() / 240, fifths(y)))
    print("\n2. A set for dies 1-3 by what: % of the reply's uses it would serve if nothing moved (die 0's as it is); the whole reply / its first 75 tokens")
    print('%-40s %s    mean' % ('', ' '.join('%9d' % p.row['request'] for p in ps)))
    sets = [dict(p.scores()) for p in ps]
    table = [('today\'s, its loads done', [p.today() for p in ps])] + [(k, [p.best(s[k]) for p, s in zip(ps, sets)]) for k in sets[0]] + [("the reply's own", [p.best(counts(p.G)) for p in ps])]
    for k, ds in table:
        v = np.array([(p.hit(x), p.hit(x, 75)) for p, x in zip(ps, ds)])
        print('%-40s %s  %4.1f/%4.1f' % (k, ' '.join('%4.1f/%4.1f' % tuple(x) for x in v), *v.mean(0)))
    print('\n3. Speed against today, %: the whole reply / its first 75 tokens; mean over the replies +- its standard error; all: by the sum of the times')
    print('%-60s %s %21s %12s  %5s %6s' % ('', ' '.join('%11d' % p.row['request'] for p in ps), 'mean', 'all', 'CPU %', 'loads'))
    t = [r['today: the prompt only'] for r in rs]
    for k in rs[0]:
        v = np.array([[100 * (f(a[0]) / f(r[k][0]) - 1) for f in (whole, first)] for a, r in zip(t, rs)])
        al = [100 * (sum(f(a[0]) for a in t) / sum(f(r[k][0]) for r in rs) - 1) for f in (whole, first)]
        se = v.std(0, ddof=1) / len(v) ** .5
        print('%-60s %s  %+5.1f+-%.1f/%+5.1f+-%.1f %+5.1f/%+5.1f  %5.1f %6.0f' % (k, ' '.join('%+5.1f/%+5.1f' % tuple(x) for x in v), v[:, 0].mean(), se[0], v[:, 1].mean(), se[1], *al,
              np.mean([100 * r[k][0][:, 1].sum() / (240 * r[k][0][:, 0].sum()) for r in rs]), np.mean([r[k][1] for r in rs])))


if __name__ == '__main__':
    main()
