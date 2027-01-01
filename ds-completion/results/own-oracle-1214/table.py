#!/usr/bin/env python3
"""results/own-oracle-1214/table.py <out dir>: the tables from run.sh's records and its profiled runs' logs.
A prompt or configuration without its runs is left out and named."""
import json, os, re, sys

D = sys.argv[1] + '/runs'
P = ['tcp-udp', 'py-lru', 'cpp-matrix', 'sql-report', 'geometry', 'zh-travel', 'ja-email', 'summary-json']
C = ['s30', 's30c', 'own', 'ownc']
STEP = re.compile(r'# verify (\d+) tokens: ([0-9.]+) ms \(cpu experts ([0-9.]+); experts gpu (\d+) cpu (\d+)')
GROUP = re.compile(r' (ffn\.wait_for_cpu_experts) ([0-9.]+)')
mean = lambda v: sum(v) / len(v)


def rec(mode, c, p):
    f = f'{D}/{mode}-{c}-{p}.json'
    return json.load(open(f)) if os.path.exists(f) and os.path.getsize(f) else None


def steps(c, p):
    """per verify step: tokens, ms, experts on the dies, on the CPU, die 0's wait for the CPU's"""
    out = []
    for l in open(f'{D}/profile-{c}-{p}.err.txt'):
        if m := STEP.match(l):
            w = GROUP.search(l)
            out.append((int(m[1]), float(m[2]), int(m[4]), int(m[5]), float(w[2]) if w else 0.0))
    return out


def part(st, a, b):
    seg = st[int(a * len(st)):int(b * len(st))]
    return 100 * sum(s[3] for s in seg) / sum(s[2] + s[3] for s in seg)


have = [p for p in P if all(rec('plain', c, p) for c in C)]
print('s30: placements/study30.txt; s30c: with the adaptive cache (the default); own: the prompt\'s own ranking; ownc: with the cache')
if have != P: print('WITHOUT', [p for p in P if p not in have])
print(f'\ngeneration, t/s, unprofiled\n{"":14}' + ''.join(f'{c:>9}' for c in C) + '  own/s30c ownc/own  tokens')
T = {c: [rec('plain', c, p)['counters']['gen_tps'] for p in have] for c in C}
for i, p in enumerate(have):
    print(f'{p:14}' + ''.join(f'{T[c][i]:9.2f}' for c in C) + f'{T["own"][i] / T["s30c"][i]:10.3f}{T["ownc"][i] / T["own"][i]:9.3f}{rec("plain", "s30", p)["counters"]["gen_tokens"]:8}')
M = {c: mean(T[c]) for c in C}
print(f'{"mean":14}' + ''.join(f'{M[c]:9.2f}' for c in C) + f'{M["own"] / M["s30c"]:10.3f}{M["ownc"] / M["own"]:9.3f}')
prof = [p for p in P if all(rec('profile', c, p) for c in ('s30c', 'own'))]
if prof != P: print('\nno profile of', [p for p in P if p not in prof])
if prof:
    a, b = (mean([rec('profile', c, p)['counters']['gen_tps'] for p in prof]) for c in ('s30c', 'own'))
    print(f'the profiled runs, a second sample: s30c {a:.2f}, own {b:.2f}, {b / a:.3f}')
    print('\nexperts that ran on the CPU, % of the verify steps\' (token, expert) pairs, profiled runs, by fifths of the steps; 2nd half')
    for c in ('s30c', 'own'):
        S = {p: steps(c, p) for p in prof}
        for p in prof:
            print(f'{c:5}{p:14}' + ''.join(f'{part(S[p], i / 5, (i + 1) / 5):7.1f}' for i in range(5)) + f'   |{part(S[p], .5, 1):6.1f}   {len(S[p]):4} steps, ms per verify {mean([s[1] for s in S[p]]):5.1f}, of it waiting for the CPU {mean([s[4] for s in S[p]]):5.1f}')
        print(f'{c:5}{"mean":14}' + ''.join(f'{mean([part(S[p], i / 5, (i + 1) / 5) for p in prof]):7.1f}' for i in range(5)) + f'   |{mean([part(S[p], .5, 1) for p in prof]):6.1f}')
if prof:
    print('\nwhere a verify goes, ms per generated token, the mean over the prompts, profiled runs')
    print(f'{"":5}{"wait CPU":>10}{"wait dies":>11}{"die 0":>8}{"sum":>8}')
    for c in ('s30c', 'own'):
        w = {'ffn.wait_for_cpu_experts': 0.0, 'ffn.wait_for_gpu_experts': 0.0, 'else': 0.0}
        for p in prof:
            n = rec('profile', c, p)['counters']['gen_tokens'] * len(prof)
            for l in open(f'{D}/profile-{c}-{p}.err.txt'):
                if STEP.match(l):
                    for k, x in re.findall(r' ([a-z_.]+) ([0-9.]+)', l.split('GPU timeline:')[1]): w[k if k in w else 'else'] += float(x) / n
        print(f'{c:5}{w["ffn.wait_for_cpu_experts"]:10.2f}{w["ffn.wait_for_gpu_experts"]:11.2f}{w["else"]:8.2f}{sum(w.values()):8.2f}')
print('\nthe cache\'s loads published in the run')
for c in ('s30c', 'ownc'):
    print(f'{c:5}' + ', '.join(f'{p} {rec("plain", c, p)["experts"]["cache"]["loads_published"]}' for p in have))
