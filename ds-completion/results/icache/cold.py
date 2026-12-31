#!/usr/bin/env python3
"""Which of a token's launches start with their code out of the instruction cache, and what that costs (issue 309).

  results/icache/cold.py PLAIN/k_kernel_trace.csv AGAIN/k_kernel_trace.csv again.txt CODE_SIZES TOKENS

A model on the plain trace: die 0's launches in the order they started, a 32 KB cache of whole kernels, the least recently used out first. The cold ones times the
cost from again.txt (again.py's table; the larger of L2 and HBM). And a check that needs no model, for the kernels of 25 us and more in the other trace: how
much longer the engine's own launch took than its repeat right after it.
"""
import collections
import csv
import re
import statistics as st
import sys

name = lambda k: re.sub(r'^void ', '', re.sub(r'\(.*', '', k))
middle = lambda x: st.mean(sorted(x)[len(x) // 4:len(x) - len(x) // 4])


def trace(p):
    r = [(int(r['Start_Timestamp']), int(r['End_Timestamp']), int(r['Dispatch_Id']), r['Queue_Id'], name(r['Kernel_Name'])) for r in csv.DictReader(open(p)) if r['Agent_Id'] == '1']
    first = min(x[0] for x in r if x[4].startswith(('gemv_head_m_kernel', 'gemv_partial_kernel<unsigned short')))
    return sorted(x for x in r if x[0] >= first)


plain, again, table, sizes, tokens = *sys.argv[1:5], int(sys.argv[5])
size = {l.split(' ', 1)[1].strip(): int(l.split()[0]) for l in open(sizes)}
cost = {}
for l in open(table):
    f = l.rstrip('\n').split('\t')
    if len(f) == 12 and f[0] != 'kernel':
        cost[f[0]] = max(0, float(f[8]), float(f[9]))
rows = trace(plain)
cache, cold, n = collections.OrderedDict(), collections.Counter(), collections.Counter()
for r in rows:
    k = r[4]
    n[k] += 1
    if k in cache:
        cache.move_to_end(k)
        continue
    cold[k] += 1
    cache[k] = size.get(k, 1024)
    while sum(cache.values()) > 32768 and len(cache) > 1:
        cache.popitem(last=False)
own = collections.defaultdict(list)
byq = collections.defaultdict(list)
for r in sorted(trace(again), key=lambda r: r[2]):
    byq[r[3]].append(r)
for q in byq.values():
    for i, r in enumerate(q):
        if r[4].startswith('again_code'):
            j = i - 3 - q[i - 1][4].startswith('again_read16')
            if j >= 0 and q[j][4] == q[j + 1][4]:
                own[q[j][4]].append((q[j][1] - q[j][0] - q[j + 1][1] + q[j + 1][0]) / 1000)
dur = collections.Counter()
for r in rows:
    dur[r[4]] += (r[1] - r[0]) / 1000
total = sum(cold[k] * cost.get(k, 0) for k in n) / tokens / 1000
print(f'# {tokens} tokens, {(rows[-1][1] - rows[0][0]) / 1e6 / tokens:.1f} ms each (traced): {sum(n.values()) / tokens:.0f} launches a token on die 0, {sum(cold.values()) / tokens:.0f} of them cold by the model; these cost {total:.2f} ms a token')
print('kernel\tlaunches/token\tcold\tus_per_cold\tus/token\town_minus_repeat_us')
for k in sorted(n, key=lambda k: -cold[k] * cost.get(k, 0))[:24]:
    o = f'{middle(own[k]):.1f}' if dur[k] / n[k] >= 25 and len(own[k]) > 20 else ''
    print(f'{k}\t{n[k] / tokens:.1f}\t{100 * cold[k] / n[k]:.0f}%\t{cost.get(k, 0):.1f}\t{cold[k] * cost.get(k, 0) / tokens:.1f}\t{o}')
