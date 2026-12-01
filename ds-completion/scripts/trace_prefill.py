#!/usr/bin/env python3
"""Where a prompt chunk's time goes, from a --trace file (README step 212).

A prompt chunk runs as two halves, A and B (README step 38): per layer the host issues A's
front and B's front (die 0: attention, router, the shared expert; the other dies: their
experts), then computes A's CPU experts while die 0 runs B's front, issues A's back and the
next layer's front, computes B's CPU experts, and so on. Per chunk (the "prompt chunk" spans
of the host's row) this prints, in seconds and as a share of the chunk:

  host     the CPU's experts (the "CPU experts" spans, with their weight phases), issuing the
           fronts, the rest of the backs (waiting for the staged block, issuing), the engram
           fetch, and what no span covers
  die 0    its groups summed over layers and halves, and its two waits (for the CPU's experts,
           for the other dies)
  dies     each die's expert spans (copy in, kernel; fast numerics: and the copy back): busy
           time, pairs, and us per pair
  CPU      pairs, ms per pair, pairs per distinct expert
and, over all the chunks, ms per prompt token. With --layers, the first chunk's layers: per
layer and half the CPU's time and die 0's wait for it.

  scripts/trace_prefill.py TRACE.json[.gz] [--layers] [--chunk N]
"""
import argparse, gzip, json, re
from collections import defaultdict

HOST, GPU0, STEPS = 1, 2, 3
ap = argparse.ArgumentParser()
ap.add_argument('trace')
ap.add_argument('--layers', action='store_true', help='per layer and half of one chunk')
ap.add_argument('--chunk', type=int, default=0, help='the chunk --layers prints (default 0)')
a = ap.parse_args()
op = gzip.open if a.trace.endswith('.gz') else open
doc = json.load(op(a.trace, 'rt'))
names = {e['tid']: e['args']['name'] for e in doc['traceEvents'] if e['ph'] == 'M'}
ev = sorted((e for e in doc['traceEvents'] if e['ph'] == 'X'), key=lambda e: e['ts'])
chunks = [e for e in ev if e['tid'] == STEPS and e['name'].startswith('prompt chunk')]
if not chunks:
    raise SystemExit('no "prompt chunk" spans: a trace of a build before README step 212, or no prompt of 3 tokens or more')
strip = lambda n: re.sub(r' L\d+( [AB])?$', '', n)  # "attn.core L5 A" -> "attn.core"
half = lambda n: (re.search(r' L\d+ ([AB])', n) or [None, '-'])[1]
layer = lambda n: int(re.search(r' L(\d+)', n)[1])
s = lambda us: us / 1e6

tot = defaultdict(float)
tokens = 0
print(f'# {a.trace}: {len(chunks)} prompt chunks')
for ci, c in enumerate(chunks):
    t0, t1 = c['ts'], c['ts'] + c['dur']
    n = int(re.search(r'(\d+) tokens', c['name'])[1])
    tokens += n
    inn = [e for e in ev if t0 <= e['ts'] < t1 and e is not c]
    by = defaultdict(float)
    for e in inn:
        by[(e['tid'], strip(e['name']))] += e['dur']
    w = c['dur']
    pc = lambda us: f'{s(us):7.2f} s {100 * us / w:5.1f}%'
    cpu = by[(HOST, 'CPU experts')]
    front = sum(e['dur'] for e in inn if e['tid'] == STEPS and e['name'].startswith('front'))
    back = sum(e['dur'] for e in inn if e['tid'] == STEPS and e['name'].startswith('back'))
    eng = by[(HOST, 'engram fetch')]
    print(f'\nchunk {ci}: {c["name"].split(": ")[1]}, {s(w):.2f} s = {n / s(w):.1f} t/s')
    print(f'  host   CPU experts {pc(cpu)}  (gate/up {s(by[(HOST, "cpu.gate_up")]):.2f}, down {s(by[(HOST, "cpu.down")]):.2f}, inputs and activation {s(by[(HOST, "cpu.inputs")] + by[(HOST, "cpu.act")]):.2f})')
    print(f'         issuing fronts {pc(front)}   the backs without the CPU experts {pc(back - cpu)}   engram fetch {pc(eng)}   outside these {pc(w - front - back)}')
    g0 = {k[1]: v for k, v in by.items() if k[0] == GPU0 and not k[1].startswith('layer ')}
    wc, wg = g0.pop('ffn.wait_for_cpu_experts', 0), g0.pop('ffn.wait_for_gpu_experts', 0)
    work = sum(g0.values())
    print(f'  die 0  its own work {pc(work)}   waiting for the CPU experts {pc(wc)}   for the other dies {pc(wg)}   idle or outside the groups {pc(w - work - wc - wg)}')
    print('         ' + '  '.join(f'{k} {s(v):.2f}' for k, v in sorted(g0.items(), key=lambda kv: -kv[1])))
    for tid in sorted(t for t in names if 10 <= t < 20):
        sp = [e for e in inn if e['tid'] == tid]
        busy = sum(e['dur'] for e in sp)
        pairs = sum(e.get('args', {}).get('pairs', 0) for e in sp)
        print(f'  {names[tid]:32s} busy {pc(busy)}   {pairs:6d} pairs' + (f'  {busy / pairs:5.1f} us per pair' if pairs else ''))
        tot[names[tid]] += busy
        tot['gpu pairs'] += pairs
    cs = [e for e in inn if e['tid'] == HOST and e['name'].startswith('CPU experts')]
    cp = sum(e['args']['pairs'] for e in cs)
    cd = sum(e['args']['distinct experts'] for e in cs)
    if cp:
        print(f'  CPU    {cp} pairs, {cpu / cp / 1e3:.3f} ms per pair, {cp / cd:.1f} pairs per distinct expert (per layer and half)')
    for k, v in (('wall', w), ('CPU experts', cpu), ('issuing fronts', front), ('backs without the CPU experts', back - cpu),
                 ("die 0's own work", work), ('die 0 waiting for the CPU experts', wc), ('die 0 waiting for the other dies', wg)):
        tot[k] += v
    tot['cpu pairs'] += cp
    for k, v in g0.items():
        tot['die 0: ' + k] += v
    if a.layers and ci == a.chunk:
        print('  per layer and half: CPU experts ms (pairs, distinct) | die 0: front ms, wait for the CPU ms, back after the wait ms')
        row = defaultdict(lambda: defaultdict(float))
        for e in inn:
            if not re.search(r' L\d+ [AB]', e['name']) and not re.match(r'layer \d+ [AB]', e['name']):
                continue
            if e['tid'] == HOST and e['name'].startswith('CPU experts'):
                r = row[(layer(e['name']), half(e['name']))]
                r['cpu'], r['pairs'], r['distinct'] = e['dur'], e['args']['pairs'], e['args']['distinct experts']
            elif e['tid'] == GPU0:
                m = re.match(r'layer (\d+) ([AB]) (front|back)', e['name'])
                if m:
                    row[(int(m[1]), m[2])][m[3]] += e['dur']
                elif e['name'].startswith('ffn.wait_for_cpu_experts'):
                    row[(layer(e['name']), half(e['name']))]['wait'] += e['dur']
        for (L, h), r in sorted(row.items()):
            print(f'    L{L:<2d} {h}  {r["cpu"] / 1e3:6.1f} ({int(r["pairs"]):4d}, {int(r["distinct"]):3d}) | {r["front"] / 1e3:6.1f} {r["wait"] / 1e3:6.1f} {(r["back"] - r["wait"]) / 1e3:6.1f}')

print(f'\nall {len(chunks)} chunks, {tokens} tokens: ms per prompt token')
for k in ('wall', 'CPU experts', 'issuing fronts', 'backs without the CPU experts', "die 0's own work", 'die 0 waiting for the CPU experts',
          'die 0 waiting for the other dies'):
    print(f'  {k:36s} {tot[k] / 1e3 / tokens:6.2f}')
print('  die 0 by group: ' + '  '.join(f'{k[7:]} {v / 1e3 / tokens:.2f}' for k, v in sorted(tot.items(), key=lambda kv: -kv[1]) if k.startswith('die 0: ')))
for k in sorted(k for k in tot if k.startswith('GPU ')):
    print(f'  {k:36s} {tot[k] / 1e3 / tokens:6.2f}  ({100 * tot[k] / tot["wall"]:.1f}% of the wall time)')
print(f'  pairs on the CPU: {int(tot["cpu pairs"])} of {int(tot["cpu pairs"] + tot["gpu pairs"])} ({100 * tot["cpu pairs"] / (tot["cpu pairs"] + tot["gpu pairs"]):.1f}%)')
