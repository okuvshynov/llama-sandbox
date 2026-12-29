#!/usr/bin/env python3
"""Where die 0 is idle in a long conversation's measured windows (a replay.py --mode rocprof run): gaps.py OUT

Prompts: the gaps over 5 ms, by the kernel before and the one after, with where in the prompt they fall and how busy the other dies are
meanwhile. Replies: all gaps over 100 us, the same way. ms per second of the window, over all windows and at the longest context.
"""
import bisect
import collections
import csv
import glob
import re
import sys

OUT = sys.argv[1]
win = sorted((w for w in csv.DictReader(open(OUT + '/windows.tsv'), delimiter='\t') if w['phase'] != 'build'), key=lambda w: int(w['from_ns']))
lo, hi = [int(w['from_ns']) for w in win], [int(w['to_ns']) for w in win]
nm = lambda k: re.sub(r'^void ', '', re.sub(r'\((?!anonymous).*', '', k.replace('(anonymous namespace)::', '')))[:34]
iv = [collections.defaultdict(list) for _ in win]
with open(glob.glob(OUT + '/roc/**/*kernel_trace.csv', recursive=True)[0]) as f:
    r = csv.reader(f)
    head = {c: i for i, c in enumerate(next(r))}
    A, K, S, E = (head[c] for c in ('Agent_Id', 'Kernel_Name', 'Start_Timestamp', 'End_Timestamp'))
    for row in r:
        s = int(row[S])
        i = bisect.bisect_right(lo, s) - 1
        if i >= 0 and s < hi[i]:
            iv[i][row[A]].append((s, int(row[E]), row[K]))


def union(v):
    out = []
    for s, e, *_ in sorted(v):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def covered(u, starts, a, b):
    t, i = 0, max(0, bisect.bisect_right(starts, a) - 1)
    while i < len(u) and u[i][0] < b:
        t += max(0, min(b, u[i][1]) - max(a, u[i][0]))
        i += 1
    return t


for phase, least in (('prompt', 5e6), ('reply', 1e5)):
    print(f'\n{phase}: die 0 idle, gaps over {least / 1e6:g} ms: ms per second of the window; others: the share of the gap in which some other die runs a kernel')
    first = collections.Counter()
    table = collections.defaultdict(lambda: [0, 0, 0, [0] * len(win)])
    idx = [i for i, w in enumerate(win) if w['phase'] == phase]
    for i in idx:
        W = (hi[i] - lo[i]) / 1e9
        others = union([x for a, v in iv[i].items() if a != '1' for x in v])
        st = [u[0] for u in others]
        end, last = lo[i], '(request sent)' if phase == 'prompt' else '(before)'
        for s, e, k in sorted(iv[i]['1']) + [(hi[i], hi[i], '(first token)' if phase == 'prompt' else '(end)')]:
            if s - end > least:
                t = table[(nm(last) if last[0] != '(' else last, nm(k) if k[0] != '(' else k)]
                t[0] += (s - end) / 1e6
                t[1] += 1
                t[2] += covered(others, st, end, s) / 1e6
                t[3][i] += (s - end) / 1e6 / W
            if e > end:
                end, last = e, k
    print('%-36s%-36s%7s%9s%8s |' % ('after', 'before', 'gaps', 'mean ms', 'others') + ''.join('%7s' % (win[i]['context'][:-3] + 'k') for i in idx))
    for (a, b), (ms, n, o, v) in sorted(table.items(), key=lambda x: -x[1][0])[:14]:
        print('%-36s%-36s%7d%9.2f%7.0f%% |' % (a, b, n, ms / n, 100 * o / ms) + ''.join('%7.1f' % v[i] for i in idx))
    print('%-96s |' % 'all' + ''.join('%7.1f' % sum(t[3][i] for t in table.values()) for i in idx))
