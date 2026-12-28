#!/usr/bin/env python3
"""Step 386: builds or switches of the CPU's row kernel in turn on results/cpu-decode/shapes.cpp.

  python3 results/cpu-decode/prefetch-distance.py ROUNDS CALLS "BINARY [NAME=VALUE ...]; BINARY ...; ..."
Binaries: shapes.cpp built against a kernel (its head says how). The first is the one the others are compared with. The order is another one each
round; medians of the rounds, us a call. The switches (prefetch-distance.patch): PG, PD the distance in bytes for gate and up, for down; EXACT each
line once; CAP nothing beyond the task's rows; BURST, BD the first bytes of a task at its start (BD: down's); HINT 0, 1, 2 T0, T1, NTA; BC a masked broadcast.
"""
import os
import random
import statistics as st
import subprocess
import sys

rounds, calls, variants = int(sys.argv[1]), sys.argv[2], [v.strip() for v in sys.argv[3].split(';')]
got, hashes = {v: [] for v in variants}, set()
for r in range(rounds):
    order = variants[:]
    random.Random(r).shuffle(order)
    for v in order:
        binary, *switches = v.split()
        t = subprocess.run([binary, calls, '1000'], env=dict(os.environ, **dict(x.split('=') for x in switches)), capture_output=True, text=True, check=True).stdout.split()
        hashes.add(t[0])
        got[v].append([float(t[t.index(k) + 1].rstrip(';')) for k in ('call', 'gate_up', 'down')])
med = {v: [st.median(x[k] for x in got[v]) for k in range(3)] for v in variants}
for v in variants:
    print('%-46s' % ' '.join([os.path.basename(v.split()[0])] + v.split()[1:]) + ' '.join('%s %6.1f (%+5.1f%%)' % (n, a, 100 * (a / b - 1)) for n, a, b in zip(('call', 'gate_up', 'down'), med[v], med[variants[0]]))
          + '   calls: ' + ' '.join('%.0f' % x[0] for x in got[v]))
print('the same output' if len(hashes) == 1 else 'DIFFERENT OUTPUTS')
