#!/usr/bin/env python3
"""The f32 matrix products of 2 to 8 tokens on die 0, from kernel traces: results/verify-gemm/trace.py CSV... -> per trace, matrix and number of tokens
the products, the median us from the first launch's start to the last one's end (a matrix may take two launches), and their sum in ms"""
import collections
import csv
import re
import statistics as st
import sys

for path in sys.argv[1:]:
    v = [r for r in csv.DictReader(open(path)) if r['Agent_Id'] == '1' and '_kernel' in r['Kernel_Name']]
    v.sort(key=lambda r: (int(r['Queue_Id']), int(r['Dispatch_Id'])))
    by = collections.defaultdict(list)
    i = 0
    while i < len(v):
        m = re.search(r'gemv_partial_m_kernel<float, 4, (\d), 1>|gemm_f32_partial_kernel<(\d), 2>', v[i]['Kernel_Name'])
        if not m:
            i += 1
            continue
        j, rows = i, 0
        while v[j]['Kernel_Name'] == v[i]['Kernel_Name'] and v[j]['Queue_Id'] == v[i]['Queue_Id']:
            rows += int(v[j]['Grid_Size_X']) // 64 * (2 if m[2] else 1)
            j += 1
            if rows in (384, 512, 128, 24) and not (rows == 384 and v[j]['Kernel_Name'] == v[i]['Kernel_Name']):
                break
        name = {24: 'mixing', 384: 'router', 512: 'compressor'}.get(rows, f'{rows} rows')
        by[name, int(m[1] or m[2])].append((int(v[j - 1]['End_Timestamp']) - int(v[i]['Start_Timestamp'])) / 1e3)
        i = j
    print(path.split('/')[-2])
    for (name, tokens), a in sorted(by.items()):
        print(name, tokens, len(a), f'{st.median(a):.1f}', f'{sum(a) / 1e3:.2f}', sep='\t')
    for name in sorted({k[0] for k in by}):
        print(name, 'all', sum(len(a) for k, a in by.items() if k[0] == name), '', f'{sum(sum(a) for k, a in by.items() if k[0] == name) / 1e3:.2f}', sep='\t')
