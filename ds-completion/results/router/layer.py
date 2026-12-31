#!/usr/bin/env python3
"""A layer's router on die 0 in a reply, from a kernel trace: results/router/layer.py DIR/k_kernel_trace.csv -> the median us of its four kernels, by the step's tokens"""
import collections
import csv
import re
import statistics as st
import sys

name = lambda k: re.sub(r'^void ', '', re.sub(r'\(.*', '', k))
q = collections.defaultdict(list)
for r in csv.DictReader(open(sys.argv[1])):
    if r['Agent_Id'] == '1':
        q[r['Queue_Id']].append((int(r['Dispatch_Id']), name(r['Kernel_Name']), int(r['Start_Timestamp']) / 1e3, int(r['End_Timestamp']) / 1e3, int(r['Grid_Size_X']) // 64))
print('tokens\tlayers\tproduct\tits sum\ttop 6\tdispatch\tall')
for v in q.values():
    v.sort()
    head = min([x[2] for x in v if x[1].startswith('gemv_head')], default=0)
    by = collections.defaultdict(list)
    for i, x in enumerate(v):
        if x[1] == 'router_kernel<6, 6>' and 2 <= i < len(v) - 1 and x[2] > head:
            by[x[4]].append([v[j][3] - v[j][2] for j in range(i - 2, i + 2)] + [v[i + 1][3] - v[i - 2][2]])
    for m, a in sorted(by.items()):
        print(m, len(a), *(f'{st.median(c):.1f}' for c in zip(*a)), sep='\t')
