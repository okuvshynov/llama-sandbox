#!/usr/bin/env python3
"""The draft's time by part, from the traces of results/draft-parts/trace.py (step 413).

  results/draft-parts/parts.py <trace dir> <the .err of an untraced engine> > results/draft-parts/parts.txt

Per draft the spans draft.* of die 0 are summed over the 3 layers; the table has the median over all
drafts of the run, and the quartiles. The spans on die 0's main stream add up to the draft on the
GPU. Beside them, not added: the routed experts on die 0's second stream (they run next to the
shared expert, whose span "ffn.shared" holds the wait for them and the sum), and the seed after a
verify (commit.draft_seed). Bytes: results/draft-parts/size.py.
"""
import json, re, statistics as st, subprocess, sys
from bisect import bisect_left
from collections import defaultdict

S, ERR = sys.argv[1], sys.argv[2]
NAMES = {'embed': 'input block (embedding)', 'hc': 'hyper-connections', 'attn.proj': 'attention: q, kv', 'attn.core': 'attention: core',
         'attn.out': 'attention: output', 'ffn.routed': 'router', 'ffn.shared': 'experts (shared + wait + sum)',
         'head': 'output head', 'markov': 'Markov head', 'copy': 'copies to the host'}


def q(v):
    v = sorted(v)
    return v[len(v) // 4], st.median(v), v[3 * len(v) // 4]


def read(path):
    d = json.load(open(path))
    ev = [e for e in (d['traceEvents'] if isinstance(d, dict) else d) if e.get('ph') == 'X']
    drafts = sorted((e for e in ev if e['name'] == 'draft (GPU)'), key=lambda e: e['ts'])
    at = [d['ts'] for d in drafts]
    parts = [defaultdict(float) for _ in drafts]
    seeds, others = [], defaultdict(int)
    for e in ev:
        n = e['name']
        if n == 'commit.draft_seed':
            seeds.append(e['dur'] / 1000)
        if not n.startswith('draft.'):
            continue
        i = bisect_left(at, e['ts'] + 0.5) - 1
        # a span belongs to the draft it lies in
        if i < 0 or e['ts'] > at[i] + drafts[i]['dur'] + 1:
            others[n] += 1
            continue
        key = re.sub(r' L\d+$', '', n[6:])
        parts[i][(key, e['tid'])] += e['dur'] / 1000
    host = [e['dur'] / 1000 for e in ev if e['name'] == 'draft' and e['tid'] == 3]
    return [d['dur'] / 1000 for d in drafts], parts, seeds, host, others


runs = {n: read(f'{S}/{n}.trace.json') for n in ('fp8', 'bf16')}
plain = [float(m) for m in re.findall(r'# speculative: .*draft ([\d.]+) ms per step', open(ERR).read())][:8]
commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
print(f"# results/draft-parts/parts.py on the traces of results/draft-parts/trace.py (step 413); ms per draft; commit {commit}, sclk 6, 2027-01-01")
print(f"# untraced, the 8 held-out prompts ({ERR}): {' '.join(map(str, plain))}: mean {st.mean(plain):.2f}")
for n, (gpu, parts, seeds, host, others) in runs.items():
    a, m, b = q(gpu)
    print(f"\n{n} Markov head: {len(gpu)} drafts; on the GPU {m:.2f} ({a:.2f}-{b:.2f}), at the host {st.median(host):.2f} (median, quartiles)")
    main = {k for p in parts for k in p if k[1] == 2 and k[0] in NAMES}
    other = {k for p in parts for k in p} - main
    tot = sum(st.median([p[k] for p in parts]) for k in main)
    for k in sorted(main, key=lambda k: -st.median([p[k] for p in parts])):
        a, m, b = q([p[k] for p in parts])
        print(f"  {NAMES[k[0]]:34s}{m:7.3f}  ({a:.3f}-{b:.3f}) {100 * m / tot:5.1f}%")
    print(f"  {'the sum of the medians':34s}{tot:7.3f}")
    print("  beside them (other streams and dies):")
    for k in sorted(other, key=lambda k: (k[0], k[1])):
        v = [p[k] for p in parts if k in p]
        a, m, b = q(v)
        print(f"    {k[0]:32s}{m:7.3f}  ({a:.3f}-{b:.3f})  track {k[1]}")
    if seeds:
        a, m, b = q(seeds)
        print(f"  the seed after a verify           {m:7.3f}  ({a:.3f}-{b:.3f})  {len(seeds)} times, not in the draft")
    if others:
        print("  spans outside any draft:", dict(others))
