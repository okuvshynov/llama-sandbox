#!/usr/bin/env python3
"""The traced runs behind results/draft-parts/parts.txt (step 413): the 8 held-out prompts, greedy, on the
fastest settings with --trace, one engine for all of them (--requests); a second engine with
DS_MARKOV_BF16=1, the Markov head before step 412, for three of them. Each reply must be the
reference's. 1-2 min an engine, one after the other (each needs all the GPUs).

  results/draft-parts/trace.py <out dir>      then   results/draft-parts/parts.py <out dir> > results/draft-parts/parts.txt
"""
import os, sys, time
sys.path.insert(0, 'tests')
import engine

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
refs = dict((r[0], r[4]) for r in (l.rstrip('\n').split('\t') for l in open(engine.REF + '/heldout-output.tsv')) if len(r) >= 5)
bad = 0
for name in ('fp8', 'bf16'):
    os.environ.pop('DS_MARKOV_BF16', None)
    if name == 'bf16':
        os.environ['DS_MARKOV_BF16'] = '1'
    engine.CONFIGS[name] = engine.CONFIGS['full'] + ['--trace', f'{out}/{name}.trace.json']
    t0 = time.monotonic()
    e = engine.Engine(name, f'{out}/{name}.err')
    print(f'{name}: ready {e.ready} after {e.load_s:.0f} s', flush=True)
    for p, (mode, n, text) in engine.heldout().items():
        if name == 'bf16' and p not in ('tcp-udp', 'cpp-matrix', 'geometry'):
            continue
        r = e.request(f'gen n={n} keep=0', engine.render(mode, text))
        same = r is not None and engine.fnv1a64_ids(r.ids) == refs[p]
        bad += not same
        print(f'  {p:14s}{len(r.ids) if r else 0:5d} tokens  {"same as the reference" if same else "DIFFERS " + e.said}', flush=True)
    rc = e.close()
    bad += rc != 0
    print(f'{name}: exit {rc}, {time.monotonic() - t0:.0f} s', flush=True)
print('finished,', 'all replies the same as the reference' if not bad else f'{bad} BAD', flush=True)
sys.exit(bad > 0)
