#!/usr/bin/env python3
"""What the draft's Markov head and confidence head are worth (step 415), offline, from the dump of
results/draft-quality/dump.py. No GPU; needs torch; ~6 GB of memory.

  ~/venvs/ds-ref/bin/python results/draft-quality/quality.py <dump dir> <dspark GGUF> > results/draft-quality/quality.txt

Every variant drafts again, greedy and left to right, from the same head logits at each token of the
replies. "accepted": the mean length of the right prefix of 5, over all tokens. "t/s": a walk through
each reply at the cost of docs/timing.md (a draft 5.3 ms, verifying n drafts 36 + 6 n ms), averaged
over five starting places; how many drafts are verified is chosen as the engine does, by the most
expected tokens per ms. It is a model, for comparing variants, not a measured speed.
"""
import json, math, struct, sys
import numpy as np, torch

torch.set_num_threads(16)
S, GGUF = sys.argv[1:3]
B, V, E, R = 5, 129280, 5120, 256

# ---- the weights
F = open(GGUF, 'rb')
rd = lambda f: struct.unpack('<' + f, F.read(struct.calcsize('<' + f)))[0]
string = lambda: F.read(rd('Q')).decode('utf-8', 'replace')
SC = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
def value(t):
    if t == 8: return string()
    if t == 9:
        et, n = rd('I'), rd('Q')
        return [value(et) for _ in range(n)]
    return rd(SC[t])
F.read(4); rd('I'); nt, nkv = rd('Q'), rd('Q'); kv = {}
for _ in range(nkv):
    k = string(); kv[k] = value(rd('I'))
T = {}
for _ in range(nt):
    name = string(); ne = [rd('Q') for _ in range(rd('I'))]; T[name] = (ne, rd('I'), rd('Q'))
al = kv.get('general.alignment', 32); data0 = (F.tell() + al - 1) // al * al
def tensor(name):
    ne, typ, off = T[name]; n = int(np.prod(ne)); F.seek(data0 + off)
    if typ == 30:
        a = (np.frombuffer(F.read(n * 2), np.uint16).astype(np.uint32) << 16).view(np.float32)
    else:
        a = np.frombuffer(F.read(n * 4), np.float32)
    return torch.from_numpy(a.reshape(ne[::-1]).copy())
w1, w2, cp = tensor('markov_w1.weight'), tensor('markov_w2.weight'), tensor('conf_proj.weight').flatten()

# ---- the roundings (src/fakequant.h)
def pow2_ceil(v): return torch.where(v > 0, torch.exp2(torch.ceil(torch.log2(v.clamp_min(1e-38)))), torch.ones_like(v))
def e4m3(v):
    e = torch.floor(torch.log2(v.abs().clamp_min(2.0 ** -6))).clamp_min(-6)
    step = torch.exp2(e - 3)
    return (torch.round(v / step) * step).clamp(-448, 448)
def e2m1(v):
    e = torch.floor(torch.log2(v.abs().clamp_min(1.0))).clamp(0, 2)
    step = torch.exp2(e - 1)
    return (torch.round(v / step) * step).clamp(-6, 6)
def fp8_rows(x):  # act_quant: a scale per 32 values of a row
    b = x.reshape(x.shape[0], -1, 32); s = pow2_ceil(b.abs().amax(-1, keepdim=True) / 448)
    return (e4m3(b / s) * s).reshape(x.shape)
def fp8_blocks(x):  # a scale per 32 x 32
    b = x.reshape(x.shape[0] // 32, 32, -1, 32); s = pow2_ceil(b.abs().amax((1, 3), keepdim=True) / 448)
    return (e4m3(b / s) * s).reshape(x.shape)
def fp4_rows(x):  # mxfp4: a scale per 32 values of a row
    b = x.reshape(x.shape[0], -1, 32); s = pow2_ceil(b.abs().amax(-1, keepdim=True) / 6)
    return (e2m1(b / s) * s).reshape(x.shape)

# ---- the dump
rec = np.dtype([('pos', '<i4'), ('ids', '<i4', B + 1), ('conf', '<f4', B), ('xf', '<f4', (B, E)), ('raw', '<f4', (B, V))])
mm = np.memmap(f'{S}/drafts.bin', rec, 'r')
rep = json.load(open(f'{S}/replies.json'))
keep, truth, spans, i = [], [], {}, 0
for p, r in rep.items():
    g = r['ids']; a = len(keep); j = 0
    while i < len(mm) and j < len(g) and mm[i]['ids'][0] == g[j]:
        if j + B < len(g):
            keep.append(i); truth.append(g[j + 1:j + 1 + B])
        i += 1; j += 1
    assert j >= len(g) - 1, (p, j, len(g))
    spans[p] = (a, len(keep))
assert i == len(mm), (i, len(mm))
N = len(keep); truth = torch.tensor(truth); ids = torch.from_numpy(np.stack([mm[k]['ids'] for k in keep]).astype(np.int64))
conf_e = torch.from_numpy(np.stack([mm[k]['conf'] for k in keep])); xf = torch.from_numpy(np.stack([mm[k]['xf'] for k in keep]))
raw = torch.empty(B, N, V)
for n, k in enumerate(keep): raw[:, n] = torch.from_numpy(np.array(mm[k]['raw']))
xc = xf @ cp[:E]

def chain(a, b, scale=1.0):
    """the 5 tokens by the head's logits + scale * a[previous] b^T, the confidence, the top token's probability"""
    prev, out, cf, pr = ids[:, 0], [], [], []
    for i in range(B):
        lg = raw[i] if a is None else raw[i] + scale * (a[prev] @ b.T)
        cf.append(xc[:, i] + w1[prev] @ cp[E:])
        top = lg.argmax(-1); out.append(top)
        pr.append(torch.exp(lg.gather(1, top[:, None])[:, 0] - torch.logsumexp(lg, -1)))
        prev = top
    return torch.stack(out, 1), torch.sigmoid(torch.stack(cf, 1)), torch.stack(pr, 1)

def accepted(d): return (d == truth).long().cumprod(1).sum(1)
DRAFT = 5.3
verify = lambda n: 36.0 + 6.0 * n
def walk(k, p, rule='rule', draft=DRAFT):
    """simulated t/s, the mean over the prompts"""
    k = k.tolist(); p = p.tolist(); res = []
    for a, b in spans.values():
        tok = ms = 0
        for start in range(5):
            g = a + start
            while g < b:
                if rule == 'rule':
                    best, n, ex, run = 0, 0, 1.0, 1.0
                    for m in range(B + 1):
                        if m: run *= p[g][m - 1]; ex += run
                        if ex / (draft + verify(m)) > best: best, n = ex / (draft + verify(m)), m
                elif rule == 'hindsight': n = k[g]
                else: n = rule
                got = min(k[g], n) + 1
                ms += (draft if rule != 'none' else 0) + verify(n); tok += got; g += got
        res.append(1000 * tok / ms)
    return sum(res) / len(res)
def auc(p, y):
    o = torch.argsort(p); r = torch.empty_like(p, dtype=torch.double); r[o] = torch.arange(1, len(p) + 1, dtype=torch.double)
    n1 = y.sum().item(); n0 = len(y) - n1
    return (r[y.bool()].sum().item() - n1 * (n1 + 1) / 2) / (n1 * n0)

print(f'# results/draft-quality/quality.py (step 415, 2027-01-01): {N} drafts, the 8 held-out prompts, release 1214')
a8, b8 = fp8_rows(w1), fp8_blocks(w2)
d8, c8, p8 = chain(a8, b8)
print(f'# control: the engine\'s drafts again: {(d8 == ids[:, 1:]).all(1).sum().item()} of {N} drafts the same; confidence differs by at most {(c8 - torch.sigmoid(conf_e)).abs()[(d8 == ids[:, 1:]).all(1)].max():.1e}')

print('\n== the Markov head')
mu = w2.mean(0, keepdim=True); c2 = w2 - mu  # a constant per previous token changes no choice
q1, r1 = torch.linalg.qr(w1.double()); q2, r2 = torch.linalg.qr(c2.double())
u, sv, vt = torch.linalg.svd(r1 @ r2.T)
s1, s2 = (q1 @ u * sv.sqrt()).float(), (q2 @ vt.T * sv.sqrt()).float()
en = (sv ** 2).cumsum(0) / (sv ** 2).sum()
print('share of the product\'s squares in the first k singular directions: ' + ', '.join(f'{k}: {en[k-1]:.3f}' for k in (1, 8, 32, 64, 128, 192)))
cn = (w1 ** 2).sum(0) * (c2 ** 2).sum(0)
print(f'as stored, the columns\' weight (norm x norm): first 128 {cn[:128].sum() / cn.sum():.3f} of all, largest over smallest {cn.max() / cn.min():.1f}')
variants = [('fp8, the engine\'s', a8, b8, 1), ('bf16', w1, w2, 1), ('none', None, None, 1), ('bias x 0.5', w1, w2, .5), ('bias x 1.5', w1, w2, 1.5),
            ('fp4 table, fp8 row', a8, fp4_rows(w2), 1), ('first 128 as stored', w1[:, :128], w2[:, :128], 1)]
variants += [(f'ordered, first {k}', s1[:, :k], s2[:, :k], 1) for k in (192, 128, 64, 32, 8)] + [('ordered, first 128, fp8', fp8_rows(s1[:, :128]), fp8_blocks(s2[:, :128]), 1)]
base = accepted(d8).double()
print(f"{'variant':26s}{'accepted':>9s}{'  +- vs engine':>20s}{'  per position, right if all before it were':>46s}{'  t/s':>8s}")
for name, a, b, sc in variants:
    d, c, p = chain(a, b, sc); k = accepted(d); df = k.double() - base
    pp = ' '.join(f'{((k > i).sum() / (k >= i).sum()).item():.3f}' for i in range(B))
    print(f"{name:26s}{k.double().mean():9.3f}{df.mean():+11.3f} +-{2 * df.std() / math.sqrt(N):.3f}{pp:>46s}{walk(k, c):8.1f}", flush=True)
    if name == 'none': d0, k0, c0 = d, k, c
print('per prompt, accepted without -> with: ' + ', '.join(f'{p} {k0[a:b].double().mean():.2f} -> {base[a:b].mean():.2f}' for p, (a, b) in spans.items()))
r0 = raw.argmax(-1).T  # the head's own choice at each place, and the biased one, where all drafts before were right
for i in range(B):
    at = accepted(d8) >= i; x, y, t = r0[at, i], d8[at, i], truth[at, i]; ch = x != y
    print(f'  position {i + 1}: {at.sum()} reached; the bias changes {ch.float().mean():.3f}: wrong to right {((y == t) & ch).sum()}, right to wrong {((x == t) & ch).sum()}, wrong to wrong {(ch & (x != t) & (y != t)).sum()}')

print('\n== the confidence head')
k8 = accepted(d8); reach = torch.stack([k8 >= i for i in range(B)], 1); y = (d8 == truth)[reach].double()
def scores(name, p):
    q = p[reach].double().clamp(1e-6, 1 - 1e-6)
    ll = -(y * q.log() + (1 - y) * (1 - q).log()).mean().item()
    print(f'{name:38s} AUC {auc(q, y):.3f}  log loss {ll:.3f}  mean {q.mean():.3f} (right {y.mean():.3f})  t/s {walk(k8, p):.1f}')
scores('confidence head', c8); scores('the top token\'s probability', p8); 
scores('both, geometric mean', (c8 * p8).sqrt())
scores('a constant per position', torch.stack([(k8 > i).double().sum() / (k8 >= i).double().sum() for i in range(B)]).expand(N, B))
print('calibration of the confidence head: bin, drafts, mean confidence, right')
q = c8[reach]
for lo, hi in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, .9), (.9, .97), (.97, 1.01)):
    m = (q >= lo) & (q < hi)
    if m.any(): print(f'  {lo:.2f}-{min(hi, 1):.2f} {m.sum():5d}  {q[m].mean():.3f}  {y[m].mean():.3f}')
print('how many to verify, t/s: ' + ', '.join(f'always {n}: {walk(k8, c8, n):.1f}' for n in range(1, 6)) + f'; no draft at all: {1000 / verify(0):.1f}; the rule: {walk(k8, c8):.1f}; hindsight: {walk(k8, c8, "hindsight"):.1f}')
