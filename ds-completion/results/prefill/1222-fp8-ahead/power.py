#!/usr/bin/env python3
"""power.sh's logs: per run, die 0 (and the others' mean) in each tenth of the prompt: MHz, W, junction C.
   power.py OUTDIR   (OUTDIR/runs.txt: what power.sh printed)"""
import re, sys
d = sys.argv[1]
for line in open(d + '/runs.txt'):
    m = re.match(r'(\S+) exit 0 end (\S+) prompt: \d+ tokens in (\S+) s', line)
    if not m: continue
    k, end, secs = m[1], float(m[2]), float(m[3])
    rows = [[float(x) for x in l.split()] for l in open(f'{d}/{k}.sensors') if len(l.split()) == 13]
    # the prompt ends when die 0's power drops for good: the last sample above 120 W
    busy = [r for r in rows if r[2] > 120]
    t1 = busy[-1][0]; t0 = t1 - secs
    print(f'{k}: {secs} s; tenths of the prompt, die 0: MHz / W / C | dies 1-3, mean: MHz / W')
    for i in range(10):
        s = [r for r in rows if t0 + secs * i / 10 <= r[0] < t0 + secs * (i + 1) / 10]
        a = lambda j: sum(r[j] for r in s) / len(s)
        print(f'  {i}  {a(1):5.0f} {a(2):4.0f} {a(3):4.0f} | {(a(4) + a(7) + a(10)) / 3:5.0f} {(a(5) + a(8) + a(11)) / 3:4.0f}')
