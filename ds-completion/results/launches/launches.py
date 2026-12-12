#!/usr/bin/env python3
"""What the home die's launches cost in generation, from a rocprofv3 kernel trace (step 324; docs/rocprof.md).

  results/launches/launches.py DIR/k_kernel_trace.csv TOKENS

The window is from the first to the last output-head launch (as results/rocprof/busy.py).
Home die (Agent_Id 1): launches by device time, each kernel's count, mean and minimum, and the
gaps in front of launches by length; then the chains of short launches that follow each other
(each under 20 us of device time, under 20 us apart): what one fused kernel per chain would replace.
The run was traced: a launch costs about twice what it does untraced (chain.cpp measures that).
"""
import csv, re, sys, collections
rows = []
for r in csv.DictReader(open(sys.argv[1])):
    rows.append((int(r['Start_Timestamp']), int(r['End_Timestamp']), r['Agent_Id'], r['Queue_Id'], re.sub(r'\(.*', '', r['Kernel_Name'])))
T = int(sys.argv[2])
heads = sorted(s for s, e, a, q, k in rows if 'gemv_partial_kernel<unsigned short' in k)
t0, t1 = heads[0], heads[-1]
win = (t1 - t0) / 1e6
print(f'window {win:.1f} ms, {T} tokens: {win / T:.2f} ms per token ({1000 * T / win:.1f} t/s traced)')
for a in sorted({r[2] for r in rows}):
    g = sorted((s, e) for s, e, aa, q, k in rows if aa == a and t0 <= s < t1)
    if not g:
        continue
    busy, cs, ce = 0, *g[0]
    for s, e in g[1:]:
        if s > ce:
            busy += ce - cs; cs, ce = s, e
        else:
            ce = max(ce, e)
    busy += ce - cs
    print(f'die {a}: {len(g) / T:7.1f} launches per token, a kernel running {busy / 1e6 / T:6.2f} ms per token ({100 * busy / 1e6 / win:.1f}%), sum of durations {sum(e - s for s, e in g) / 1e6 / T:6.2f}')
home = sorted(r for r in rows if r[2] == '1' and t0 <= r[0] < t1)
print('\nhome die, launches by device time (us):   per token   ms per token   share of its kernel time')
tot = sum(e - s for s, e, *_ in home)
edges = [0, 2, 5, 10, 20, 50, 100, 1000, 10**9]
for lo, hi in zip(edges, edges[1:]):
    d = [e - s for s, e, *_ in home if lo * 1000 <= e - s < hi * 1000]
    print(f'   {lo:5d} to {hi if hi < 10**9 else "more":>5}   {len(d) / T:8.1f}   {sum(d) / 1e6 / T:8.3f}   {100 * sum(d) / tot:5.1f}%')
print('\nhome die by kernel:                               per token   mean us   min us   median us   ms per token')
by = collections.defaultdict(list)
for s, e, a, q, k in home:
    by[k[:44]].append(e - s)
for k, d in sorted(by.items(), key=lambda kv: -sum(kv[1])):
    d.sort()
    print(f'   {k:46s} {len(d) / T:8.1f} {sum(d) / len(d) / 1e3:9.1f} {d[0] / 1e3:8.1f} {d[len(d) // 2] / 1e3:9.1f} {sum(d) / 1e6 / T:10.3f}')
# gaps in front of a launch on the home die (any queue): the die idle
print('\nhome die idle in front of a launch (us):   per token   ms per token')
gaps, ce = [], home[0][1]
for s, e, *_ in home[1:]:
    if s > ce:
        gaps.append(s - ce)
    ce = max(ce, e)
for lo, hi in zip([0, 2, 5, 20, 100, 1000], [2, 5, 20, 100, 1000, 10**9]):
    d = [x for x in gaps if lo * 1000 <= x < hi * 1000]
    print(f'   {lo:5d} to {hi if hi < 10**9 else "more":>5}   {len(d) / T:8.1f}   {sum(d) / 1e6 / T:8.3f}')
# start-to-start of back-to-back launches of the same queue with no idle between: what a short kernel really takes
print('\nhome die, launches under 5 us of device time: start to next start on the die (us), when the next follows within 20 us')
st = [(s, e) for s, e, *_ in home]
d = sorted((st[i + 1][0] - st[i][0]) / 1e3 for i in range(len(st) - 1) if st[i][1] - st[i][0] < 5000 and st[i + 1][0] - st[i][1] < 20000)
if d:
    print(f'   {len(d) / T:.1f} per token; median {d[len(d) // 2]:.1f}, mean {sum(d) / len(d):.1f}, 90th percentile {d[int(len(d) * .9)]:.1f}; sum {sum(d) / 1e3 / T:.3f} ms per token')
# chains: two or more launches in a row, each under 20 us, with less than 20 us between them
runs, cur = [], []
for r in home:
    short = r[1] - r[0] < 20000
    if short and (not cur or r[0] - cur[-1][1] < 20000):
        cur.append(r)
    else:
        if len(cur) > 1:
            runs.append(cur)
        cur = [r] if short else []
if len(cur) > 1:
    runs.append(cur)
n = sum(len(c) for c in runs)
print(f'\nhome die, chains of 2 and more short launches: {len(runs) / T:.1f} per token, {n / T:.1f} launches per token in them (mean length {n / len(runs):.1f}); '
      f'launches fewer if each chain were one: {(n - len(runs)) / T:.1f} per token; their device time {sum(r[1] - r[0] for c in runs for r in c) / 1e6 / T:.3f} ms per token')
name = lambda k: re.sub(r'<.*', '', k).replace('void ', '').replace('_kernel', '')
for k, v in collections.Counter(' > '.join(name(r[4]) for r in c) for c in runs).most_common(12):
    print(f'   {v / T:6.1f} per token  {k[:200]}')
