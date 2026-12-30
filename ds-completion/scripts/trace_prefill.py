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

A prompt processed layer by layer (--prefill-layers, --prefill-load; README steps 215-216) has
"prompt layer" spans instead: each is read as a chunk is, one line per layer unless --each,
then the totals. The one-line form has a "tokens" column: how many tokens the layer ran in
full, with "+N" where a kv source also ran N earlier tokens through its compressor alone
(issue 199). The per-layer t/s uses that full count; a kv source's t/s counts only its full
tokens while its time includes the compressor's, so it reads lower than the next layer's.
Traces stored before issue 199 name the prompt's length in every layer, and their upper
layers' t/s is too high by the same factor. With --prefill-load: the host's wait for each
layer's loads, and per die the loads (the loader thread's view: from taking a request to its
copies and unpack done), mean and median, and the loads that took more than 10 times the median:
how many, the longest, and which layers ran when they began. One to three a die at the prompt's start are
usual. Many, or a mean far over the median: look at what shares a copy engine or a hardware
queue with the loads (step 372, docs/frozen/copy-engine.md).

With --prefill-load, while the host waited for a layer's loads: each die's time without one.
Last: which of its inputs each kind of block started after (its "held by", from
Runtime::trace_deps and trace_loads), in how many blocks, and by how much the others were ready
before it. (A load has this only when it is a die's first for a layer; the units' with --canon.)

  scripts/trace_prefill.py TRACE.json[.gz] [--layers] [--chunk N] [--each]
"""
import argparse, gzip, json, re
from collections import defaultdict

HOST, GPU0, STEPS = 1, 2, 3
STUCK = 10  # a load of more than this many medians is reported
ap = argparse.ArgumentParser()
ap.add_argument('trace')
ap.add_argument('--layers', action='store_true', help='per layer and half of one chunk')
ap.add_argument('--chunk', type=int, default=0, help='the chunk --layers prints (default 0)')
ap.add_argument('--each', action='store_true', help='layer by layer: the full block per layer, not one line')
a = ap.parse_args()
op = gzip.open if a.trace.endswith('.gz') else open
doc = json.load(op(a.trace, 'rt'))
names = {e['tid']: e['args']['name'] for e in doc['traceEvents'] if e['ph'] == 'M'}
ev = sorted((e for e in doc['traceEvents'] if e['ph'] == 'X'), key=lambda e: e['ts'])
chunks = [e for e in ev if e['tid'] == STEPS and e['name'].startswith('prompt chunk')]
by_layer = not chunks
if by_layer:
    chunks = [e for e in ev if e['tid'] == STEPS and e['name'].startswith('prompt layer')]
if not chunks:
    raise SystemExit('no "prompt chunk" spans: a trace of a build before README step 212, or no prompt of 3 tokens or more')
strip = lambda n: re.sub(r' L\d+( [AB])?( unit \d+.*)?$', '', n)  # "attn.core L5 A" -> "attn.core"
half = lambda n: (re.search(r' L\d+ ([AB])', n) or [None, '-'])[1]
layer = lambda n: int(re.search(r' L(\d+)', n)[1])
s = lambda us: us / 1e6

tot = defaultdict(float)
tokens = 0
print(f'# {a.trace}: {len(chunks)} prompt {"layers" if by_layer else "chunks"}')
quiet = by_layer and not a.each
if quiet:
    print('layer    tokens   wall s    t/s | host: fronts  backs | die 0: own work  wait CPU  wait dies | the dies: busy s (us per pair) ... | wait for loads')
_print = print
def print(*x, **k):  # (the per-chunk blocks: not in the one-line-per-layer form)
    if not quiet or k.pop('always', False): _print(*x, **k)
waits = [e for e in ev if e['tid'] == STEPS and e['name'].startswith('waiting for the loads')]
load_wait = {int(re.search(r'layer (\d+)', e['name'])[1]): e['dur'] for e in waits}
for ci, c in enumerate(chunks):
    t0, t1 = c['ts'], c['ts'] + c['dur']
    n = int(re.search(r'(\d+) tokens', c['name'])[1])
    # issue 199: a "prompt layer" span says how many tokens the layer ran in full (n), and may
    # name a compressor-only count ("(+C compressor)") and carry the prompt's length in args.
    # Older traces have only the prompt's length in the name and no args.
    m_comp = re.search(r'\(\+(\d+) compressor\)', c['name'])
    n_comp = int(m_comp[1]) if m_comp else 0
    n_prompt = c.get('args', {}).get('prompt tokens', n)
    tokens += 0 if by_layer and ci else n_prompt  # (layer by layer: the same tokens in every span)
    line = []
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
        sp = [e for e in inn if e['tid'] == tid and e['name'].startswith('experts')]  # (not the rows' copies to the host)
        busy = sum(e['dur'] for e in sp)
        pairs = sum(e.get('args', {}).get('pairs', 0) for e in sp)
        print(f'  {names[tid]:32s} busy {pc(busy)}   {pairs:6d} pairs' + (f'  {busy / pairs:5.1f} us per pair' if pairs else ''))
        tot[names[tid]] += busy
        line.append(f'{s(busy):5.2f} ({busy / pairs:4.1f})' if pairs else f'{s(busy):5.2f} (   -)')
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
    if quiet:
        tok = f'{n}+{n_comp}' if n_comp else f'{n}'
        _print(f'{ci:5d} {tok:>11s} {s(w):8.3f} {n / s(w):6.0f} | {s(front):12.3f} {s(back):6.3f} | {s(work):15.3f} {s(wc):9.3f} {s(wg):10.3f} | ' + '  '.join(line) + f' | {s(load_wait.get(ci, 0)):.3f}')
    if a.layers and ci == a.chunk and not by_layer:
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

print = _print
print(f'\nall {len(chunks)} {"layers" if by_layer else "chunks"}, {tokens} tokens: ms per prompt token')
for k in ('wall', 'CPU experts', 'issuing fronts', 'backs without the CPU experts', "die 0's own work", 'die 0 waiting for the CPU experts',
          'die 0 waiting for the other dies'):
    print(f'  {k:36s} {tot[k] / 1e3 / tokens:6.2f}')
print('  die 0 by group: ' + '  '.join(f'{k[7:]} {v / 1e3 / tokens:.2f}' for k, v in sorted(tot.items(), key=lambda kv: -kv[1]) if k.startswith('die 0: ')))
for k in sorted(k for k in tot if k.startswith('GPU ')):
    print(f'  {k:36s} {tot[k] / 1e3 / tokens:6.2f}  ({100 * tot[k] / tot["wall"]:.1f}% of the wall time)')
if by_layer:
    span = chunks[-1]['ts'] + chunks[-1]['dur'] - chunks[0]['ts']
    print(f'  the layers\' spans cover {s(tot["wall"]):.2f} s of {s(span):.2f} s from the first layer\'s start to the last one\'s end')
if load_wait:
    print(f'  the host waiting for loads between layers: {s(sum(load_wait.values())):.2f} s ({sum(load_wait.values()) / 1e3 / tokens:.2f} ms per token)')
    for tid in sorted(t for t in names if 20 <= t < 30):
        ld = [e for e in ev if e['tid'] == tid and e['name'].startswith('load ')]
        if ld:
            busy, sp = sum(e['dur'] for e in ld), ld[-1]['ts'] + ld[-1]['dur'] - ld[0]['ts']
            idle = 0.0  # in the host's waits, this die's time without a load
            for w in waits:
                a0, a1 = w['ts'], w['ts'] + w['dur']
                idle += w['dur'] - sum(max(0.0, min(a1, e['ts'] + e['dur']) - max(a0, e['ts'])) for e in ld)
            med = sorted(e['dur'] for e in ld)[len(ld) // 2]
            print(f'  {names[tid]:36s} {len(ld)} loads, {s(busy):.2f} s in loads over {s(sp):.2f} s ({busy / len(ld) / 1e3:.2f} ms per load, median {med / 1e3:.2f}); idle in {s(idle):.2f} s of the host\'s wait')
            stuck = [e for e in ld if e['dur'] > STUCK * med]
            if stuck:
                at = sorted({max((ci for ci, c in enumerate(chunks) if c['ts'] <= e['ts']), default=0) for e in stuck})
                print(f'  {"":36s} {len(stuck)} of them over {STUCK} times the median, the longest {max(e["dur"] for e in stuck) / 1e3:.1f} ms; '
                      + (f'in layer{"s" * (len(at) > 1)} {", ".join(map(str, at))}' if len(at) < 5 else f'in {len(at)} layers, {at[0]} to {at[-1]}'))
held = defaultdict(lambda: defaultdict(int))  # kind of block -> input -> blocks it was the last input of
early = defaultdict(lambda: defaultdict(list))  # kind of block -> input -> us it was ready before the block's start
for e in ev:
    d = e.get('args', {})
    if 'held by' in d:
        kind = re.sub(r' L?\d+.*$', '', e['name']) if e['tid'] == STEPS or e['tid'] >= 20 else strip(e['name'])  # "prompt layer", "load"
        held[kind][d['held by']] += 1
        for k, v in d['ready us before the start'].items():
            early[kind][k].append(v)
if held:
    print('  what a block started after: its last input, in % of the blocks (median ms each input was ready before the start)')
    for kind, by in held.items():
        print(f'    {kind:18s} ' + '   '.join(f'{k} {100 * by[k] / sum(by.values()):.0f}% ({sorted(v)[len(v) // 2] / 1e3:.2f})'
                                              for k, v in sorted(early[kind].items(), key=lambda kv: -by[kv[0]])))
if tot["cpu pairs"] + tot["gpu pairs"]:
  print(f'  pairs on the CPU: {int(tot["cpu pairs"])} of {int(tot["cpu pairs"] + tot["gpu pairs"])} ({100 * tot["cpu pairs"] / (tot["cpu pairs"] + tot["gpu pairs"]):.1f}%)')
