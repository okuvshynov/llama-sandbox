#!/usr/bin/env python3
"""Step 407 in the engine, two kernel traces of the same reply: results/small-kernels/sums.py BEFORE.csv AFTER.csv -> per group of die 0's kernels the launches and the
sum in ms after the prompt. The two runs must have verified the same numbers of tokens, or the launches say by how much they differ"""
import collections
import csv
import sys

GROUPS = [('the chunks\' sum (split_sum)', 'split_sum'), ('fp8 products', 'fp8_gem'), ('f32 and bf16 products', 'gem'), ('everything else', '')]
out = []
for path in sys.argv[1:3]:
    R = [r for r in csv.DictReader(open(path)) if r['Agent_Id'] == '1']
    head = min(int(r['Start_Timestamp']) for r in R if 'gemv_head' in r['Kernel_Name'])  # the prompt's end
    by = collections.defaultdict(lambda: [0, 0.0])
    for r in R:
        if int(r['Start_Timestamp']) > head:
            g = next(name for name, key in GROUPS if key in r['Kernel_Name'])
            by[g][0] += 1
            by[g][1] += (int(r['End_Timestamp']) - int(r['Start_Timestamp'])) / 1e6
    out.append(by)
print('kernels\tlaunches\tms\tlaunches\tms')
for name, _ in GROUPS:
    print(name, *(f'{b[name][0]}\t{b[name][1]:.1f}' for b in out), sep='\t')
