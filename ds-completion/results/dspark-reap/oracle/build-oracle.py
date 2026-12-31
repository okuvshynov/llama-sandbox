#!/usr/bin/env python3
"""Build oracle keep files from saliency logs: unique (layer, expert) pairs
that were actually chosen during the draft for each prompt.

  results/dspark-reap/oracle/build-oracle.py

Reads results/dspark-reap/oracle/saliency/<name>.log, writes
results/dspark-reap/oracle/keep/<name>.txt (DS_DRAFT_KEEP format).
"""
import os
from collections import defaultdict

LOG_DIR = '/home/oleksandr/projects/llama-sandbox/ds-completion/results/dspark-reap/oracle/saliency'
OUT_DIR = '/home/oleksandr/projects/llama-sandbox/ds-completion/results/dspark-reap/oracle/keep'
os.makedirs(OUT_DIR, exist_ok=True)

for fname in sorted(os.listdir(LOG_DIR)):
    if not fname.endswith('.log'):
        continue
    name = fname[:-4]
    pairs = set()
    total_choices = 0
    for line in open(os.path.join(LOG_DIR, fname)):
        if line.startswith('#') or not line.strip():
            continue
        layer, _pos, eid, _gw, _an = line.split()
        pairs.add((int(layer), int(eid)))
        total_choices += 1
    per_layer = defaultdict(int)
    for l, e in pairs:
        per_layer[l] += 1
    path = os.path.join(OUT_DIR, f'{name}.txt')
    with open(path, 'w') as f:
        f.write(f'# oracle keep for {name}: {len(pairs)} unique pairs from '
                f'{total_choices} routing decisions; per layer {dict(per_layer)}\n')
        for l, e in sorted(pairs):
            f.write(f'{l} {e}\n')
    print(f'{name}: {len(pairs)} unique pairs ({total_choices} decisions), '
          f'per layer {dict(per_layer)}')
