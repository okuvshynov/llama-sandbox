#!/usr/bin/env python3
"""What a cold instruction cache costs the engine's kernels, per launch and per token (issue 309).

  results/icache/again.py DIR/k_kernel_trace.csv TOKENS [CODE_SIZES]      the trace of a run with again.so (its head: K K K [read16] fill|evict K)

On die 0, from the reply's first output head on. Per kernel, by launches: how much longer the last K takes than the K before it (the same arguments; code and data cached),
after "fill" (its code still in the instruction cache), after "evict" (out of it, in the L2), and both after 16 MB were read (then out of it means in HBM). Means of the middle half. A difference times the engine's own launches per token is
what it costs if every launch starts like that: an upper limit. CODE_SIZES: lines "bytes name".
"""
import collections
import csv
import re
import statistics as st
import sys

name = lambda k: re.sub(r'^void ', '', re.sub(r'\(.*', '', k))
rows = [(int(r['Dispatch_Id']), r['Queue_Id'], name(r['Kernel_Name']), int(r['Start_Timestamp']), int(r['End_Timestamp'])) for r in csv.DictReader(open(sys.argv[1])) if r['Agent_Id'] == '1']
middle = lambda x: st.mean(sorted(x)[len(x) // 4:len(x) - len(x) // 4])
tokens = int(sys.argv[2])
size = {}
if len(sys.argv) > 3:
    size = {l.split(' ', 1)[1].strip(): int(l.split()[0]) for l in open(sys.argv[3])}
heads = [r[3] for r in rows if r[2].startswith(('gemv_head_m_kernel', 'gemv_partial_kernel<unsigned short'))]
if heads:
    rows = [r for r in rows if r[3] >= min(heads)]
by_queue = collections.defaultdict(list)
for r in sorted(rows):
    by_queue[r[1]].append(r)
test, own = collections.defaultdict(lambda: ([], [], [], [])), collections.defaultdict(list)
odd = 0
for q in by_queue.values():
    mine = set()
    for i, r in enumerate(q):
        if r[2].startswith('again_code') and i + 1 < len(q):
            read = q[i - 1][2].startswith('again_read16')
            before = [i - 1 - read, i - 2 - read]
            mine.update([i, i + 1, *before] + [i - 1] * read)
            k = q[i + 1]
            if any(j < 0 or q[j][2] != k[2] for j in before):
                odd += 1
                continue
            p = q[before[0]]
            test[k[2]][2 * read + r[2].startswith('again_code<32')].append((k[4] - k[3] - p[4] + p[3]) / 1000)
    for i, r in enumerate(q):
        if i not in mine:
            own[r[2]].append((r[4] - r[3]) / 1000)
print(f'# {tokens} tokens; {sum(map(len, own.values())) / tokens:.0f} of the engine\'s own launches a token on die 0; {odd} repeats not as expected')
print('kernel\tKB\tlaunches/token\town_us\tcached\tfrom_L2\tcached,read\tfrom_HBM\tL2_cost_us\tHBM_cost_us\tL2_us/token\tHBM_us/token')
total = [0, 0, 0]
for k, v in sorted(own.items(), key=lambda x: -len(x[1])):
    n = len(v) / tokens
    t = test.get(k)
    if not t or min(map(len, t)) < 5:
        total[2] += n
        continue
    m = [middle(x) for x in t]
    a, b = m[1] - m[0], m[3] - m[2]
    total[0] += a * n
    total[1] += b * n
    print(f'{k}\t{size.get(k, 0) / 1024:.1f}\t{n:.1f}\t{st.median(v):.1f}\t' + '\t'.join(f'{x:.2f}' for x in m) + f'\t{a:.2f}\t{b:.2f}\t{a * n:.1f}\t{b * n:.1f}')
print(f'# all: {total[0] / 1000:.2f} ms a token if every launch fetched its code from the L2, {total[1] / 1000:.2f} from HBM; {total[2]:.0f} launches a token not measured')
