#!/usr/bin/env python3
"""The GPUs' side of a long conversation, from a replay.py --mode rocprof run: gpu.py OUT

Per measured window (windows.tsv): each die's busy share and launches, the home die's idle gaps by length, and the time of each kernel
per token (a reply) or per second of the prompt, by the length of the context. A traced run is slower than a plain one: the gaps hold
the profiler's own host cost too. The trace is read line by line (several GB).
"""
import bisect
import collections
import csv
import glob
import re
import sys

OUT = sys.argv[1]
win = [w for w in csv.DictReader(open(OUT + '/windows.tsv'), delimiter='\t') if w['phase'] != 'build']
win.sort(key=lambda w: int(w['from_ns']))
lo, hi = [int(w['from_ns']) for w in win], [int(w['to_ns']) for w in win]
kern = [collections.defaultdict(lambda: [0, 0]) for _ in win]   # (die, kernel) -> ns, launches
spans = [collections.defaultdict(list) for _ in win]            # die -> intervals
path = glob.glob(OUT + '/roc/**/*kernel_trace.csv', recursive=True)[0]
short = {}


def name(k):
    if k not in short:
        s = re.sub(r'\((?!anonymous).*', '', k.replace('(anonymous namespace)::', ''))
        short[k] = re.sub(r'^void ', '', s)[:52]
    return short[k]


n = 0
with open(path) as f:
    r = csv.reader(f)
    head = {c: i for i, c in enumerate(next(r))}
    A, K, S, E = (head[c] for c in ('Agent_Id', 'Kernel_Name', 'Start_Timestamp', 'End_Timestamp'))
    for row in r:
        n += 1
        s = int(row[S])
        i = bisect.bisect_right(lo, s) - 1
        if i < 0 or s >= hi[i]:
            continue
        e = int(row[E])
        c = kern[i][(row[A], name(row[K]))]
        c[0] += e - s
        c[1] += 1
        spans[i][row[A]].append((s, e))
print(f'{n} launches in the trace')
dies = sorted({a for w in spans for a in w}, key=int)
GAPS = [(0, 20), (20, 100), (100, 1000), (1000, 10000), (10000, 10**9)]
busy = {}
for phase in ('prompt', 'reply'):
    idx = [i for i, w in enumerate(win) if w['phase'] == phase]
    print(f'\n{phase}: busy share of each die (agent {", ".join(dies)}); the home die: launches, idle ms by the length of the gap, per token' + (' (reply)' if phase == 'reply' else ', in % of the window'))
    print('%8s %8s %7s %8s | ' % ('request', 'context', 'tokens', 'ms/tok') + ' '.join('%6s' % ('die' + str(d)) for d in range(len(dies))) + ' | %9s ' % 'launches' + ' '.join('%9s' % f'<{b}us' if b < 10**9 else '%9s' % 'longer' for _, b in GAPS))
    for i in idx:
        ms, tok = (hi[i] - lo[i]) / 1e6, int(win[i]['tokens'])
        share, g = [], [0.0] * len(GAPS)
        for a in dies:
            iv = sorted(spans[i][a])
            t, end = 0, lo[i]
            for s, e in iv:
                if s > end and a == dies[0]:
                    d = (s - end) / 1e3
                    g[next(j for j, (x, y) in enumerate(GAPS) if x <= d < y)] += d / 1e3
                if e > end:
                    t += e - max(s, end)
                    end = e
            share.append(t / 1e6 / ms)
        busy[i] = share[0] * ms
        unit = 1 / tok if phase == 'reply' else 100 / ms
        print('%8s %8s %7d %8.2f | ' % (win[i]['request'], win[i]['context'], tok, ms / tok) + ' '.join('%5.1f%%' % (100 * x) for x in share) + ' | %9.0f ' % (len(spans[i][dies[0]]) / tok) + ' '.join('%9.2f' % (x * unit) for x in g))
    for label, pick in (('home die', lambda a: a == dies[0]), ('the other dies together', lambda a: a != dies[0])):
        tot = [collections.Counter() for _ in win]
        for i in idx:
            for (a, k), (t, c) in kern[i].items():
                if pick(a):
                    tot[i][k] += t / 1e6 / (int(win[i]['tokens']) if phase == 'reply' else (hi[i] - lo[i]) / 1e9)
        al = collections.Counter()
        for i in idx:
            al.update(tot[i])
        print(f'\n{phase}, {label}: ms per ' + ('token' if phase == 'reply' else 'second') + ' by kernel and context')
        print('%-54s' % 'kernel' + ''.join('%8s' % (win[i]['context'][:-3] + 'k') for i in idx) + '   longest/shortest')
        for k, _ in al.most_common(24):
            v = [tot[i][k] for i in idx]
            print('%-54s' % k + ''.join('%8.3f' % x for x in v) + ('%9.1fx' % (v[-1] / v[0]) if v[0] > 0 else ''))
        print('%-54s' % 'all' + ''.join('%8.3f' % sum(tot[i].values()) for i in idx))
