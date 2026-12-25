#!/usr/bin/env python3
"""The other dies' work in a prompt's units, from a trace: ms of experts (with their part of the shared expert), a line per unit,
a column per die. For bench-shared-die out.   experts.py TRACE.json LAYER > experts.txt"""
import collections, json, re, sys
ev = json.load(open(sys.argv[1]))
ev = ev['traceEvents'] if isinstance(ev, dict) else ev
rows = collections.defaultdict(list)
for e in ev:
    m = re.fullmatch(r'experts L(\d+) [AB]', e.get('name', '')) if e.get('ph') == 'X' else None
    if m and int(m.group(1)) == int(sys.argv[2]) and e['tid'] in (11, 12, 13):
        rows[e['tid']].append((e['ts'], e['dur'] / 1000))
cols = [[d for _, d in sorted(rows[t])] for t in (11, 12, 13)]
print(f'# results/prefill/1225-attn-out/experts.py, layer {sys.argv[2]} of a 30,507-token prompt (data/reply-start/moves.trace.json, step 373, 2026-12-24, sclk 6)')
for r in zip(*cols):
    print(' '.join('%.2f' % v for v in r))
