#!/usr/bin/env python3
"""The draft's routed experts in 3 and 2 bits: how many drafts are still accepted (step 417).

  results/draft-experts-bits/study.py run PATCHED_ENGINE <dir>     about 5 min, all the GPUs
  results/draft-experts-bits/study.py read <dir> > results/draft-experts-bits/study.txt

PATCHED_ENGINE is ds-completion with experts-bits.patch: with DS_DRAFT_STUDY=FILE the draft's experts
are in the home die's pool three times (4, 3 and 2 bits, the fewer levels written as mxfp4 values, so
the kernel, its traffic and the slots are the same), and every draft is made by each variant at every
token of the 8 held-out replies (the plain loop, the draft in shadow mode). From step 416's study.py.
"t/s against 4 bits": the model of step 415 with a step begun at every token: a draft 5.3 ms,
verifying n drafts 36 + 6 n ms, the engine's rule by the confidences. Slots are not in it.
"""
import json, math, os, struct, sys
sys.path.insert(0, 'tests')
import engine

B = 5
VARIANTS = ['as it is (4 bits)', '3 bits', '2 bits', 'gate in 2 bits', 'up in 2 bits', 'down in 2 bits', 'layer 0 in 2 bits', 'layer 1 in 2 bits', 'layer 2 in 2 bits', 'no routed experts']


def run(binary, out):
    os.makedirs(out, exist_ok=True)
    os.environ['DS_DRAFT_STUDY'] = f'{out}/drafts.bin'
    engine.CONFIGS['shadow'] = [os.path.abspath(binary)] + engine.CONFIGS['plain'][1:] + ['--dspark', engine.D, '--split-head', '--reserve-gb', '0.3']  # room for three sets on die 0
    refs = dict((r[0], r[4]) for r in (l.rstrip('\n').split('\t') for l in open(engine.REF + '/heldout-output.tsv')) if len(r) >= 5)
    e = engine.Engine('shadow', f'{out}/engine.err')
    replies = {}
    for p, (mode, n, text) in engine.heldout().items():
        r = e.request(f'gen n={n} keep=0', engine.render(mode, text))
        assert r and engine.fnv1a64_ids(r.ids) == refs[p], (p, e.said)
        replies[p] = r.ids
        print(p, len(r.ids), 'tokens, the same as the reference', flush=True)
    assert e.close() == 0
    json.dump(replies, open(f'{out}/replies.json', 'w'))


def walk(spans, k, p, draft=5.3):
    verify = lambda n: 36.0 + 6.0 * n
    res = []
    for a, b in spans:
        tok = ms = 0
        for start in range(5):
            g = a + start
            while g < b:
                best, n, ex, r = 0, 0, 1.0, 1.0
                for m in range(B + 1):
                    if m:
                        r *= p[g][m - 1]
                        ex += r
                    if ex / (draft + verify(m)) > best:
                        best, n = ex / (draft + verify(m)), m
                got = min(k[g], n) + 1
                ms += draft + verify(n)
                tok += got
                g += got
        res.append(1000 * tok / ms)
    return sum(res) / len(res)


def paired(k, p, k0, p0, draft=5.3):
    """the model's t/s against the engine's, %, with a step begun at every token instead of a walk (a walk takes
    another path for every variant, which alone moves it by 1-2%); +- two standard errors over blocks of 25 tokens"""
    def steps(k, p, draft):
        out = []
        for kk, pp in zip(k, p):
            best, n, ex, r = 0, 0, 1.0, 1.0
            for m in range(B + 1):
                if m:
                    r *= pp[m - 1]
                    ex += r
                if ex / (draft + 36.0 + 6.0 * m) > best:
                    best, n = ex / (draft + 36.0 + 6.0 * m), m
            out.append((min(kk, n) + 1, draft + 36.0 + 6.0 * n))
        return out
    a, b = steps(k, p, draft), steps(k0, p0, 5.3)
    rate = lambda s: sum(x for x, _ in s) / sum(y for _, y in s)
    blocks = range(0, len(a), 25)
    full = 100 * (rate(a) / rate(b) - 1)
    out = [100 * (rate(a[:i] + a[i + 25:]) / rate(b[:i] + b[i + 25:]) - 1) for i in blocks]  # leave a block out
    m = sum(out) / len(out)
    return full, 2 * math.sqrt((len(out) - 1) / len(out) * sum((x - m) ** 2 for x in out))


def read(out):
    f = struct.Struct('<2i6i5f')
    rec = [f.unpack(x) for x in iter(lambda fh=open(f'{out}/drafts.bin', 'rb'): fh.read(f.size), b'')]
    nv = len(VARIANTS)
    steps = [sorted(rec[i:i + nv], key=lambda r: r[1]) for i in range(0, len(rec), nv)]
    assert all([r[1] for r in s] == list(range(nv)) and len({(r[0], r[2]) for r in s}) == 1 for s in steps)
    acc, conf, spans, names, i = [[] for _ in VARIANTS], [[] for _ in VARIANTS], [], [], 0
    same = [0] * nv
    for p, g in json.load(open(f'{out}/replies.json')).items():
        a = len(acc[0])
        for j in range(len(g)):
            if i == len(steps) or steps[i][0][2] != g[j]:
                assert j >= len(g) - 1, (p, j)
                break
            if j + B < len(g):
                for v, r in enumerate(steps[i]):
                    k = 0
                    while k < B and r[3 + k] == g[j + 1 + k]:
                        k += 1
                    acc[v].append(k)
                    conf[v].append([1 / (1 + math.exp(-c)) for c in r[8:]])
                    same[v] += r[3:8] == steps[i][0][3:8]
            i += 1
        spans.append((a, len(acc[0])))
        names.append(p)
    assert i == len(steps)
    n = len(acc[0])
    print(f'# results/draft-experts-bits/study.py (step 417, 2027-01-01): {n} drafts a variant, the 8 held-out prompts, release 1214, sclk 6')
    for l in open(f'{out}/engine.err'):
        if l.startswith('# study: layer'):
            print('#  ' + l[8:].rstrip())
    print(f"{'the experts':26s}{'accepted':>9s}{'  against 4 bits':>19s}{'same drafts':>13s}{'  right at position, if all before were':>42s}{'walk':>7s}{'t/s against 4 bits':>20s}")
    for v, name in enumerate(VARIANTS):
        d = [x - y for x, y in zip(acc[v], acc[0])]
        m = sum(d) / n
        se = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1) / n)
        pos = ' '.join(f'{sum(x > i for x in acc[v]) / sum(x >= i for x in acc[v]):.3f}' for i in range(B))
        rel = '%+.1f%% +-%.1f' % paired(acc[v], conf[v], acc[0], conf[0])
        print(f'{name:26s}{sum(acc[v]) / n:9.3f}{m:+10.3f} +-{2 * se:.3f}{100 * same[v] / n:12.1f}%{pos:>42s}{walk(spans, acc[v], conf[v]):7.1f}{rel:>20s}')
    print('accepted per prompt, 4 -> 3 -> 2 bits: ' + ', '.join(
        f'{p} ' + ' -> '.join(f'{sum(acc[v][a:b]) / (b - a):.2f}' for v in (0, 1, 2)) for p, (a, b) in zip(names, spans)))
    print('with the draft shorter, t/s against 4 bits at 5.3 ms:')
    for ms in (0.3, 0.5, 0.67):  # 0.67: half of the experts' 1.34 ms (step 413)
        print(f'  by {ms} ms: ' + ', '.join(f'{VARIANTS[v]} %+.1f%% +-%.1f' % paired(acc[v], conf[v], acc[0], conf[0], 5.3 - ms) for v in (0, 1, 2)))

run(*sys.argv[2:4]) if sys.argv[1] == 'run' else read(sys.argv[2])
