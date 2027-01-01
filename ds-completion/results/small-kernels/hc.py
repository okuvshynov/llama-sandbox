#!/usr/bin/env python3
"""The start of a sublayer on die 0 in a reply, from kernel traces: results/small-kernels/hc.py DIR/k_kernel_trace.csv... -> per trace and number of tokens the
sublayers, the median us from the start of hc_split to the end of hc_pre (or of the one kernel for both, step 406), and the sum in ms"""
import collections
import csv
import statistics as st
import sys

for path in sys.argv[1:]:
    q = collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r['Agent_Id'] == '1':
            q[r['Queue_Id']].append((int(r['Dispatch_Id']), r['Kernel_Name'], int(r['Start_Timestamp']) / 1e3, int(r['End_Timestamp']) / 1e3, int(r['Grid_Size_X']) // 1024))
    head = min(x[2] for v in q.values() for x in v if 'gemv_head' in x[1])  # the prompt's end
    by = collections.defaultdict(list)
    for v in q.values():
        v.sort()
        for i, x in enumerate(v):
            if x[2] > head and 'hc_split' in x[1]:
                last = x if 'hc_split_pre' in x[1] else v[i + 1]
                assert 'hc_split_pre' in last[1] or 'hc_pre' in last[1]
                by[x[4]].append(last[3] - x[2])
    print(path.split('/')[-2], 'tokens\tsublayers\tmedian_us\tsum_ms', sep='\n')
    for m, a in sorted(by.items()):
        print(m, len(a), f'{st.median(a):.1f}', f'{sum(a) / 1e3:.2f}', sep='\t')
    print('all', sum(map(len, by.values())), '', f'{sum(map(sum, by.values())) / 1e3:.2f}', sep='\t')
