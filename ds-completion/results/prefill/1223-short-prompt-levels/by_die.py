#!/usr/bin/env python3
"""by_die.py DIR: from levels.py's traces (--extra "--trace STEM.json"), a line per run: the prompt's
seconds and, for each die, the median and the 10th / 90th percentile of a load's time in ms, by the
quarter of the prompt's loads (does a run keep its level?). A load: the CPU's copy of 3 matrices of 6.3 MB
into the pinned buffers, the bus, the unpacking (the loader thread's view)."""
import glob, json, re, sys
q = lambda v, p: sorted(v)[int(p * (len(v) - 1))]
print('# run: prompt s | die 1, 2, 3: median (p10-p90) ms; medians of the four quarters')
for f in sorted(glob.glob(sys.argv[1] + '/*.json'), key=lambda f: int(re.search(r'-(\d+)\.json', f)[1])):
    s = re.search(r'# prompt: \d+ tokens in ([\d.]+) s', open(f[:-5] + '.err').read())[1]
    d = json.load(open(f)); ev = d['traceEvents'] if isinstance(d, dict) else d
    r = []
    for tid in (21, 22, 23):
        v = [e['dur'] / 1000 for e in sorted((e for e in ev if e.get('ph') == 'X' and e.get('tid') == tid), key=lambda e: e['ts'])]
        n = len(v)
        r.append(f'{q(v, .5):.3f} ({q(v, .1):.2f}-{q(v, .9):.2f}); ' + ' '.join(f'{q(v[i * n // 4:(i + 1) * n // 4], .5):.2f}' for i in range(4)))
    print(f.split('/')[-1][:-5], s, '|', ' | '.join(r))
