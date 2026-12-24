#!/usr/bin/env python3
"""A prompt layer's units in a --trace file (step 372): the median time of a unit on die 0, how long before
the sum the last rows were home (and the wait if they were not), and each die's experts.
  units.py TRACE.json ...      layers 3-19 but the kv sources and the engram layers; the first and last two units of a layer left out"""
import json, re, sys
from collections import defaultdict
from statistics import median
SKIP = {2, 8, 14, 20}
for path in sys.argv[1:]:
    ev = json.load(open(path)); ev = ev['traceEvents'] if isinstance(ev, dict) else ev
    name = {(e['pid'], e['tid']): e['args']['name'] for e in ev if e.get('ph') == 'M' and e['name'] == 'thread_name'}
    rows = defaultdict(list)
    for e in ev:
        if e.get('ph') == 'X': rows[name.get((e['pid'], e['tid']), '?')].append(e)
    main = next(v for k, v in rows.items() if k.startswith('GPU 0 main'))
    gather = next(v for k, v in rows.items() if 'gather' in k)
    out = defaultdict(list)
    for L in range(3, 20):
        if L in SKIP: continue
        adds = sorted((e for e in main if re.match(rf'ffn.add L{L} ', e['name'])), key=lambda e: e['ts'])[2:-2]
        if len(adds) < 3: continue
        out['unit'] += [(b['ts'] - a['ts']) / 1e3 for a, b in zip(adds, adds[1:])]
        got = sorted((e for e in gather if re.search(rf' L{L} ', e['name'])), key=lambda e: e['ts'])
        for a in adds:
            before = [e['ts'] + e['dur'] for e in got if e['ts'] + e['dur'] <= a['ts'] + 50]
            if before: out['rows home before the sum'].append((a['ts'] - max(before)) / 1e3)
        out['wait for rows'] += [e['dur'] / 1e3 for e in main if re.match(rf'ffn.wait_for_gpu_experts L{L} ', e['name'])]
        for k, v in rows.items():
            if re.match(r'GPU [1-3] experts', k):
                out[k] += [e['dur'] / 1e3 for e in v if re.match(rf'experts L{L} ', e['name'])]
                out[k + ': rows out'] += [e['dur'] / 1e3 for e in v if re.match(rf'rows to the host L{L} ', e['name'])]
    print(path)
    for k, v in out.items(): print(f'  {k:28s} median {median(v):7.2f} ms   ({len(v)})')
