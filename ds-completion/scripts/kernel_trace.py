#!/usr/bin/env python3
"""Per die and stream, the kernels of a rocprofv3 --kernel-trace run of a prompt (README step 220).

  rocprofv3 --kernel-trace --stats -d DIR -o k --output-format csv -- bin-hip/ds-completion ... --prefill-load -n 1
  scripts/kernel_trace.py DIR/k_kernel_trace.csv TOKENS [-all] [--sizes] [--idle]

The window is from the first to the last canon expert kernel on any die (so: a --canon run).
Per die (Agent_Id; 1 is the home die) and stream (Queue_Id): launches, device time, and for the
home die (-all: every die) each kernel's launches, average and total. --sizes: the home die's
largest kernels by launch grid. docs/rocprof.md has the profiler's options.
--idle (README step 223): the home die's main stream (queue 1) from the first hc_split_pre to the last
moe_combine kernel: per kernel and block count its device time and the stream's idle time in front
of its launches, with how many of those gaps are over 200 us (a wait or a copy on the stream, not
a launch). A copy from or to host memory is not a kernel: it shows as idle time.
"""
import csv, re, sys
from collections import defaultdict
rows = []
for r in csv.DictReader(open(sys.argv[1])):
    rows.append((int(r['Agent_Id']), int(r['Queue_Id']), re.sub(r'\(.*', '', r['Kernel_Name']), int(r['Start_Timestamp']), int(r['End_Timestamp']), int(r['Grid_Size_X'])))
T = int(sys.argv[2])
# the prompt: from the first to the last canon expert kernel on any die
ex = [r for r in rows if 'canon' in r[2]]
t0, t1 = min(r[3] for r in ex), max(r[4] for r in ex)
print(f'window {(t1-t0)/1e9:.2f} s, {T} tokens')
for ag in sorted({r[0] for r in rows}):
    qs = defaultdict(list)
    for r in rows:
        if r[0] == ag and t0 - 2e9 <= r[3] <= t1: qs[r[1]].append(r)
    for q, rs in sorted(qs.items(), key=lambda kv: -len(kv[1])):
        rs.sort(key=lambda r: r[3])
        busy = sum(r[4] - r[3] for r in rs)
        # union of intervals (kernels on one queue may overlap in the record)
        un, end = 0, 0
        for r in rs:
            s, e = max(r[3], end), r[4]
            if e > s: un += e - s; end = e
        print(f'\nagent {ag} queue {q}: {len(rs)} launches ({len(rs)/T:.1f} per token), device time {busy/1e9:.2f} s ({busy/1e6/T:.3f} ms per token), union {un/1e9:.2f} s')
        if ag != 1 and '-all' not in sys.argv: continue
        by = defaultdict(lambda: [0, 0])
        for r in rs:
            by[r[2]][0] += 1; by[r[2]][1] += r[4] - r[3]
        for k, (n, d) in sorted(by.items(), key=lambda kv: -kv[1][1])[:40]:
            print(f'  {k[:46]:46s} {n:8d} launches {n/T:7.2f}/tok  avg {d/n/1e3:8.1f} us  total {d/1e9:6.2f} s  {d/1e6/T:.3f} ms/tok')
if '--sizes' in sys.argv:
    by = defaultdict(lambda: [0, 0])
    for r in csv.DictReader(open(sys.argv[1])):
        if r['Agent_Id'] != '1': continue
        k = (re.sub(r'\(.*', '', r['Kernel_Name'])[-40:], r['Grid_Size_X'], r['Grid_Size_Y'])
        by[k][0] += 1; by[k][1] += int(r['End_Timestamp']) - int(r['Start_Timestamp'])
    print('\nthe home die by kernel and grid (x, y):')
    for k, (n, d) in sorted(by.items(), key=lambda kv: -kv[1][1])[:30]:
        print(f'  {k[0]:40s} {k[1]:>7s} x {k[2]:>3s} {n:7d} launches  avg {d/n/1e3:8.1f} us  total {d/1e9:6.2f} s')
if '--idle' in sys.argv:
    q = []
    for r in csv.DictReader(open(sys.argv[1])):
        if r['Agent_Id'] == '1' and r['Queue_Id'] == '1':
            q.append((int(r['Start_Timestamp']), int(r['End_Timestamp']), re.sub(r'\(.*', '', r['Kernel_Name'])[-38:], int(r['Grid_Size_X']) // int(r['Workgroup_Size_X'])))
    q.sort()
    q = q[next(i for i, r in enumerate(q) if 'hc_split_pre' in r[2]):]
    q = q[:max(i for i, r in enumerate(q) if 'moe_combine' in r[2]) + 1]
    by = defaultdict(lambda: [0, 0, 0, 0, 0])
    end = q[0][0]
    for s0, e0, n, gx in q:
        g = max(0, s0 - end)
        v = by[(n, gx)]
        v[0] += 1; v[1] += e0 - s0; v[2] += g
        if g > 200e3: v[3] += 1; v[4] += g
        end = max(end, e0)
    dev, idle = sum(v[1] for v in by.values()), sum(v[2] for v in by.values())
    print(f"\nthe home die's main stream, {(q[-1][1] - q[0][0]) / 1e9:.2f} s: {len(q) / T:.1f} launches per token, device {dev / 1e6 / T:.3f} ms per token, idle {idle / 1e6 / T:.3f} ms per token")
    print('  kernel (blocks in x)                          launches/tok  device ms/tok  avg us | idle before: ms/tok  gaps over 200 us: count  avg us  ms/tok')
    for k, (n, d, g, nb, gb) in sorted(by.items(), key=lambda kv: -(kv[1][1] + kv[1][2]))[:24]:
        print(f'  {k[0]:38s} x{k[1]:<6d} {n / T:7.2f} {d / 1e6 / T:12.3f} {d / n / 1e3:9.1f} | {g / 1e6 / T:10.3f} {nb:18d} {gb / max(nb, 1) / 1e3:8.0f} {gb / 1e6 / T:7.3f}')
