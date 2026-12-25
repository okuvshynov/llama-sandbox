#!/usr/bin/env python3
"""results/timing/step.py: the tables of docs/timing.md, "Generation", from stored runs.

Usage: results/timing/step.py [runs dir [what the runs are, for the header]] > results/timing/step.txt
       (default: results/own-oracle/runs, step 325's runs of the default settings, "s30c";
       a directory of results/timing/run.sh otherwise, with its commit, sclk level and date)

Reads plain-s30c-<prompt>.json (records of unprofiled runs: the steps, the draft's and the
verify's time) and profile-s30c-<prompt>.err.txt (a line per verify step with die 0's spans).
"""
import json, os, re, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'own-oracle', 'runs')
P = ['cpp-matrix', 'geometry', 'ja-email', 'py-lru', 'sql-report', 'summary-json', 'tcp-udp', 'zh-travel']
STEP = re.compile(r'# verify (\d+) tokens: ([0-9.]+) ms \(cpu experts ([0-9.]+); experts gpu (\d+) cpu (\d+)\); GPU timeline: (.*)')
ATTN = ['attn.core', 'attn.out', 'attn.q', 'attn.indexer', 'attn.compressor', 'attn.kv']
WAIT_CPU, WAIT_GPU = 'ffn.wait_for_cpu_experts', 'ffn.wait_for_gpu_experts'


def rec(p):
    return json.load(open(f'{D}/plain-s30c-{p}.json'))


def steps(p):
    out = []
    for n, ms, cpu, g, u, spans in STEP.findall(open(f'{D}/profile-s30c-{p}.err.txt').read()):
        w = spans.split()
        out.append((int(n), float(ms), int(g), int(u), {w[i]: float(w[i + 1]) for i in range(0, len(w), 2)}))
    return out


print('# results/timing/step.py: where a generation step goes today, for docs/timing.md')
if len(sys.argv) > 2:   # other runs than the stored ones: the caller says which (the commit, the sclk level, the date)
    print(f'# from {sys.argv[2]}')
else:
    print('# from results/own-oracle/runs (step 325: commit d98b987, sclk 6, 2026-12-11/12, the model on the hugetlb pool),')
print('# configuration s30c: --dspark --spec --placement placements/study30.txt --cache-loads 800 --cache-period 8 --cache-wait --prefill-load --split-head')
if len(sys.argv) <= 2:
    print('# no run of its own: computed 2026-12-12 at commit 3dd08eb')
print()
print('1. A step, from the records of the unprofiled runs (300 tokens; ms per step)')
print()
print(f'{"prompt":14} {"steps":>5} {"tokens/step":>11} {"draft":>6} {"verify":>7} {"step":>6} {"t/s":>6}   verify steps by tokens verified (1..6)')
R = {}
for p in P:
    r = rec(p)
    s, c = r['spec'], r['counters']
    n = s['steps']  # (plain_steps, the steps without a draft, are among them)
    R[p] = dict(k=c['gen_tokens'] / n, draft=s['draft_ms'] / n, verify=s['verify_ms'] / n, step=1000 * c['gen_s'] / n, tps=c['gen_tps'])
    q = R[p]
    print(f'{p:14} {n:5d} {q["k"]:11.2f} {q["draft"]:6.1f} {q["verify"]:7.1f} {q["step"]:6.1f} {q["tps"]:6.2f}   {s["verified"]}')
print(f'{"mean":14} {"":5} {"":11} {"":6} {"":7} {"":6} {statistics.mean(R[p]["tps"] for p in P):6.2f}')
print()
print('("step" is the generation time over the steps: the draft, the verify and ~0.4 ms outside both.)')
print()
print('2. What a millisecond is worth: the same tokens per step with another draft time')
print()
for p in ['cpp-matrix', 'tcp-udp']:
    q = R[p]
    print(f'{p}: 1 ms of a {q["step"]:.1f} ms step is {100 / q["step"]:.1f}% ({q["tps"] / q["step"]:.2f} t/s)')
    for label, d in [('draft 1 ms', 1.0), (f'today ({q["draft"]:.1f} ms)', q['draft']), ('draft twice as long', 2 * q['draft'])]:
        st = q['step'] - q['draft'] + d
        t = 1000 * q['k'] / st
        pct = '' if d == q['draft'] else f'  ({100 * (t / q["tps"] - 1):+.0f}%)'
        print(f'  {label:22} step {st:6.1f} ms  {t:6.1f} t/s{pct}')
print()
print('3. Where a verify step goes: the profiled runs (--profile adds ~5%), the second half of each')
print('   run\'s verify steps, medians by the number of tokens verified; ms')
print()
for p in ['cpp-matrix', 'tcp-udp']:
    st = steps(p)
    st = st[len(st) // 2:]
    print(f'{p} ({len(st)} steps in the second half)')
    print(f'  {"tokens":>6} {"steps":>5} {"verify":>7} {"attention":>9} {"other dense":>11} {"wait CPU":>8} {"wait dies":>9} {"CPU share of pairs":>18}')
    for n in sorted({s[0] for s in st}):
        g = [s for s in st if s[0] == n]
        if len(g) < 3:
            continue
        med = lambda f: statistics.median(f(s) for s in g)
        attn = med(lambda s: sum(s[4].get(k, 0) for k in ATTN))
        other = med(lambda s: sum(v for k, v in s[4].items() if k not in ATTN and k not in (WAIT_CPU, WAIT_GPU)))
        share = sum(s[3] for s in g) / sum(s[2] + s[3] for s in g)
        print(f'  {n:6d} {len(g):5d} {med(lambda s: s[1]):7.1f} {attn:9.1f} {other:11.1f} {med(lambda s: s[4].get(WAIT_CPU, 0)):8.1f} {med(lambda s: s[4].get(WAIT_GPU, 0)):9.1f} {100 * share:17.1f}%')
    n = max({s[0] for s in st}, key=lambda n: sum(1 for s in st if s[0] == n))
    g = [s for s in st if s[0] == n]
    names = sorted({k for s in g for k in s[4]})
    print(f'  the commonest size, {n} tokens, span by span (medians): ' + ', '.join(f'{k} {statistics.median(s[4].get(k, 0) for s in g):.1f}' for k in names))
    print()
