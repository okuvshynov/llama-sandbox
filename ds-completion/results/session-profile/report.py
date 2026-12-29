#!/usr/bin/env python3
"""Where a replayed session's time went inside the engine: the tables of `tests/session_check.py --out OUT -- --profile`.

  python3 results/session-profile/report.py OUT > results/session-profile/<name>.txt

Holds counts and times only, nothing of the conversation. "GPU timeline": GPU 0's time between marks, --profile's groups; a step's rest is
the draft, the host's work around the forward and the profile's own.
"""
import collections
import json
import re
import statistics as st
import sys

OUT = sys.argv[1]
rows = [json.loads(l) for l in open(OUT + '/replay.jsonl')]
raw = open(OUT + '/engine.txt', 'rb').read()
STEP = re.compile(r'^# verify (\d+) tokens: ([\d.]+) ms \(cpu experts ([\d.]+); experts gpu (\d+) cpu (\d+)\); GPU timeline:(.*)$', re.M)
PROMPT = re.compile(r'^# prompt profile: (.*?), ([\d.]+) ms \(cpu experts (\d+), waiting for the GPU (\d+); expert-tokens gpu (\d+) cpu (\d+)\); GPU timeline:(.*)$', re.M)
GROUP = re.compile(r'([a-z][\w.]*) ([\d.]+)')
PARTS = [('CPU experts', ['ffn.wait_for_cpu_experts', 'ffn.cpu_rows_copy']), ('other dies', ['ffn.wait_for_gpu_experts']), ('attn core', ['attn.core']),
         ('attn indexer', ['attn.indexer']), ('attn rest', ['attn.out', 'attn.q', 'attn.kv', 'attn.compressor']),
         ('ffn, hc, head', ['ffn.shared', 'ffn.router', 'ffn.dispatch', 'ffn.add', 'hc', 'head', 'engram'])]
steps, prompts, draft = [], [], {}
for i, r in enumerate(rows):
    text = raw[r['from']:rows[i + 1]['from'] if i + 1 < len(rows) else len(raw)].decode('utf-8', 'replace')
    ctx = r['prompt_tokens']
    mine = STEP.findall(text)
    for k, (n, ms, cpu, g, c, spans) in enumerate(mine):
        steps.append({'req': r['request'], 'ctx': ctx + r['generated'] * k / max(1, len(mine)), 'k': k, 'n': int(n), 'ms': float(ms), 'gpu': int(g), 'cpu': int(c), 'g': {a: float(b) for a, b in GROUP.findall(spans)}})
    m = re.search(r'draft ([\d.]+) ms per step', text)
    draft[r['request']] = float(m[1]) if m else 0
    p = {a: 0.0 for a, _ in PARTS}
    for _, ms, cpu, wait, g, c, spans in PROMPT.findall(text):
        for a, b in GROUP.findall(spans):
            p[a] = p.get(a, 0) + float(b)
    m = re.search(r'the host waited (\d+) ms for them', text)
    prompts.append({'req': r['request'], 'new': r['prompt_tokens'] - r['kept'], 'ctx': ctx, 's': r['prompt_s'], 'load': 'prompt loads:' in text, 'g': p, 'loads_ms': int(m[1]) if m else 0})


def part(g, names):
    return sum(g.get(n, 0) for n in names)


def known(g):
    return sum(part(g, n) for _, n in PARTS)


total = sum(r['prompt_s'] + r['gen_s'] for r in rows)
print(f'{len(rows)} requests, {sum(r["same"] for r in rows)} replies the logged ones; prompts {sum(r["prompt_s"] for r in rows):.0f} s, generation {sum(r["gen_s"] for r in rows):.0f} s'
      f'; {len(steps)} verify steps, {sum(r["generated"] for r in rows)} tokens')

print('\n1. Generation, all of it: seconds by part of the step')
gen = sum(r['gen_s'] for r in rows)
acc = [(a, sum(part(s['g'], n) for s in steps) / 1e3) for a, n in PARTS]
d = sum(draft[s['req']] for s in steps) / 1e3
acc += [('draft', d), ('rest', gen - d - sum(v for _, v in acc))]
for a, v in acc:
    print(f'  {a:14s} {v:7.1f} s  {100 * v / gen:5.1f}%')
other = collections.Counter()
for s in steps:
    for a, b in s['g'].items():
        if not any(a in n for _, n in PARTS):
            other[a] += b / 1e3
print('  (groups not in a part:', dict(other), ')')

EDGES = [0, 30e3, 60e3, 100e3, 130e3, 160e3, 190e3, 220e3, 240e3, 270e3]
for n in (2, 3, 6):
    print(f'\n2. A verify step of {n} tokens by the length of the context: medians, ms')
    print(f'  {"context":>15s} {"steps":>5s} {"verify":>7s}' + ''.join(f'{a:>14s}' for a, _ in PARTS) + f'{"pairs on CPU":>14s}')
    for lo, hi in zip(EDGES, EDGES[1:]):
        ss = [s for s in steps if s['n'] == n and lo <= s['ctx'] < hi]
        if len(ss) >= 5:
            print(f'  {lo / 1e3:6.0f} -{hi / 1e3:4.0f} k {len(ss):6d} {st.median(s["ms"] for s in ss):7.1f}' + ''.join(f'{st.median(part(s["g"], g) for s in ss):14.1f}' for _, g in PARTS)
                  + f'{100 * sum(s["cpu"] for s in ss) / sum(s["cpu"] + s["gpu"] for s in ss):13.1f}%')

print('\n3. The steps of a reply by their place in it: the mean of the parts, ms (all step sizes)')
for lo, hi in ((0, 10), (10, 30), (30, 100), (100, 300), (300, 1000), (1000, 10**9)):
    ss = [s for s in steps if lo <= s['k'] < hi]
    if ss:
        print(f'  steps {lo:4d}-{min(hi, 9999):4d} {len(ss):6d}  tokens {st.mean(s["n"] for s in ss):4.2f}  verify {st.mean(s["ms"] for s in ss):6.1f}' + ''.join(f'  {a} {st.mean(part(s["g"], g) for s in ss):5.1f}' for a, g in PARTS)
              + f'  on CPU {100 * sum(s["cpu"] for s in ss) / sum(s["cpu"] + s["gpu"] for s in ss):4.1f}%')

print('\n4. The prompts by the number of new tokens: s')
names = ['attn.core', 'attn.indexer', 'attn.out', 'attn.q', 'ffn.wait_for_gpu_experts', 'ffn.wait_for_cpu_experts']
for lo, hi in ((0, 700), (700, 3000), (3000, 6000), (6000, 10000), (10000, 10**6)):
    ps = [p for p in prompts if lo <= p['new'] < hi]
    if ps:
        s = sum(p['s'] for p in ps)
        print(f'  {lo:6d}-{hi if hi < 10**6 else "":<6} {len(ps):3d} prompts {sum(p["new"] for p in ps):7d} tokens {s:6.1f} s {sum(p["new"] for p in ps) / s:6.1f} t/s  mean {s / len(ps):5.1f} s  of it'
              + ''.join(f'  {n} {sum(p["g"].get(n, 0) for p in ps) / 1e3:5.1f}' for n in names))
print('\n5. Every prompt: request, context, new tokens, s, GPU 0\'s groups over 0.3 s')
for p in prompts:
    print(f'  {p["req"]:3d} {p["ctx"]:7d} {p["new"]:6d} {p["s"]:6.1f}  ' + ('loads ' if p['load'] else 'chunks') + '  ' + ', '.join(f'{a} {b / 1e3:.1f}' for a, b in sorted(p['g'].items(), key=lambda x: -x[1]) if b > 300))
print('\n6. Every reply: request, context, tokens, s, t/s, steps, tokens per step, ms per step')
for r in rows:
    ss = [s for s in steps if s['req'] == r['request']]
    print(f'  {r["request"]:3d} {r["prompt_tokens"]:7d} {r["generated"]:6d} {r["gen_s"]:6.1f} {r["generated"] / r["gen_s"]:5.1f} {len(ss):5d} {r["generated"] / max(1, len(ss)):5.2f} {1e3 * r["gen_s"] / max(1, len(ss)):6.1f}')
