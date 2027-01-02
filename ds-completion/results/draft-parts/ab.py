#!/usr/bin/env python3
"""Two builds of the engine, draft against draft (step 414): three held-out prompts, all five drafts
verified every step (--spec-n 5), so both take the same steps. Compared: each step's drafted ids and
confidence values (exactly, as printed), the replies, and the draft's parts from the traces.

  results/draft-parts/ab.py OLD_BINARY NEW_BINARY <out dir>      about a minute a build, one after the other
"""
import json, os, re, statistics as st, sys
from collections import defaultdict
sys.path.insert(0, 'tests')
import engine

out = sys.argv[3]
os.makedirs(out, exist_ok=True)
seen = {}
for name, binary in (('old', sys.argv[1]), ('new', sys.argv[2])):
    ids, conf, trace = (f'{out}/{name}.{x}' for x in ('ids', 'conf', 'trace.json'))
    for f in (ids, conf):
        if os.path.exists(f):
            os.remove(f)
    os.environ['DS_DRAFT_TOKEN_LOG'] = ids
    engine.CONFIGS[name] = [binary] + engine.CONFIGS['full'][1:] + ['--spec-n', '5', '--spec-log', conf, '--trace', trace]
    e = engine.Engine(name, f'{out}/{name}.err')
    h = engine.heldout()
    replies = [e.request(f'gen n={h[p][1]} keep=0', engine.render(h[p][0], h[p][2])).ids for p in ('tcp-udp', 'cpp-matrix', 'geometry')]
    assert e.close() == 0
    rows = lambda f: [l.split() for l in open(f) if not l.startswith('#')]
    drop = lambda r: r[:2] + r[4:]  # without verify_ms and draft_ms
    ev = [x for x in json.load(open(trace))['traceEvents'] if x.get('ph') == 'X']
    per = defaultdict(list)
    for x in ev:
        if x['name'] in ('draft (GPU)', 'draft.markov', 'draft.copy') or (x['name'] == 'draft' and x['tid'] == 3):
            per[x['name'] if x['name'] != 'draft' else 'draft at the host'].append(x['dur'] / 1000)
    mem = re.search(r'#\s+draft \(DSpark\)\s+([\d.]+)', open(f'{out}/{name}.err').read()).group(1)
    seen[name] = dict(replies=replies, ids=[drop(r) for r in rows(ids)], conf=[drop(r) for r in rows(conf)], ms=per, mem=mem)
    print(f'{name}: {len(seen[name]["ids"])} steps', flush=True)
a, b = seen['old'], seen['new']
for k in ('replies', 'ids', 'conf'):
    n = sum(x != y for x, y in zip(a[k], b[k])) + abs(len(a[k]) - len(b[k]))
    print(f'{k}: {len(a[k])} compared, {n} differ')
for k in a['ms']:
    print(f'{k:20s} {st.median(a["ms"][k]):.3f} -> {st.median(b["ms"][k]):.3f} ms (medians of {len(a["ms"][k])} and {len(b["ms"][k])})')
print(f'memory of the draft without its experts: {a["mem"]} -> {b["mem"]} GB')
