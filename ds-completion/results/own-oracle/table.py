#!/usr/bin/env python3
"""results/own-oracle/table.py: step 325's tables from the records and the profiled runs' logs.

Usage: results/own-oracle/table.py [runs dir]      (default: runs/ beside this file)
Reads <mode>-<cfg>-<prompt>.json (mode plain or profile) and profile-<cfg>-<prompt>.err.txt (or .err).
"""
import json, os, re, sys

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs')
P = ['tcp-udp', 'py-lru', 'cpp-matrix', 'sql-report', 'geometry', 'zh-travel', 'ja-email', 'summary-json']
C = ['s30', 's30c', 'own', 'ownc']
STEP = re.compile(r'# verify (\d+) tokens: ([0-9.]+) ms \(cpu experts ([0-9.]+); experts gpu (\d+) cpu (\d+)')


def rec(mode, c, p):
    return json.load(open(f'{D}/{mode}-{c}-{p}.json'))


def steps(c, p):
    f = f'{D}/profile-{c}-{p}.err.txt'
    if not os.path.exists(f):
        f = f[:-4]
    return [(int(a), float(b), float(x), int(g), int(u)) for a, b, x, g, u in STEP.findall(open(f).read())]


def fifths(st):
    n, out = len(st), []
    for i in range(5):
        seg = st[i * n // 5:(i + 1) * n // 5]
        g, u = sum(s[3] for s in seg), sum(s[4] for s in seg)
        out.append(100 * u / (g + u))
    return out


def mean(v):
    return sum(v) / len(v)


head = f'{"":14s}' + ''.join(f'{c:>16s}' for c in C)
print('s30: placements/study30.txt, static; s30c: study30 and the adaptive cache (the default);')
print('own: the prompt\'s own ranking, static; ownc: the own ranking and the cache\n')

print('generation, t/s: the plain run (the profiled run)')
print(head + '   tokens')
col = {c: ([], []) for c in C}
for p in P:
    row = ''
    for c in C:
        a, b = rec('plain', c, p)['counters']['gen_tps'], rec('profile', c, p)['counters']['gen_tps']
        col[c][0].append(a); col[c][1].append(b)
        row += f'{a:8.2f} ({b:5.2f})'
    print(f'{p:14s}{row}   {rec("plain", "s30", p)["counters"]["gen_tokens"]}')
print(f'{"mean":14s}' + ''.join(f'{mean(col[c][0]):8.2f} ({mean(col[c][1]):5.2f})' for c in C))
base = mean(col['s30c'][0])
print(f'{"mean / s30c":14s}' + ''.join(f'{mean(col[c][0]) / base:16.3f}' for c in C))

print('\nrouted experts on GPUs over the whole run (prompt and generation), %, plain runs')
print(head)
col = {c: [] for c in C}
for p in P:
    row = ''
    for c in C:
        e = rec('plain', c, p)['experts']
        h = 100 * e['gpu_uses'] / (e['gpu_uses'] + e['cpu_uses'])
        col[c].append(h); row += f'{h:16.1f}'
    print(f'{p:14s}{row}')
print(f'{"mean":14s}' + ''.join(f'{mean(col[c]):16.1f}' for c in C))

print('\nthe cache\'s loads published in the run, plain runs')
print(f'{"":14s}{"s30c":>16s}{"ownc":>16s}')
for p in P:
    print(f'{p:14s}' + ''.join(f'{rec("plain", c, p)["experts"]["cache"]["loads_published"]:16d}' for c in ('s30c', 'ownc')))

print('\nrouted experts on the CPU, % of those of the verify steps, by fifths of the steps (profiled runs)')
print('mean of the 8 prompts')
for c in C:
    f = [fifths(steps(c, p)) for p in P]
    print(f'  {c:6s}' + ''.join(f'{mean([x[i] for x in f]):8.1f}' for i in range(5)))
for c in C:
    print(c + f'{"":43s}steps   verify ms per step   of it the CPU\'s experts')
    for p in P:
        st = steps(c, p)
        print(f'  {p:14s}' + ''.join(f'{x:8.1f}' for x in fifths(st))
              + f'{len(st):8d}{mean([s[1] for s in st]):14.1f}{mean([s[2] for s in st]):20.1f}')
