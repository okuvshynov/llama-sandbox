#!/usr/bin/env python3
"""The draft's weights by part (step 413): bytes in its GGUF, on die 0 as src/dspark.cpp lays them
out, and read per draft. Reads the file's header only (no model in memory, no GPU).

  results/draft-parts/size.py <dspark GGUF> > results/draft-parts/size.txt

On the die: fp8 is a byte a value, a row padded by 64 bytes when its length is a multiple of 4096
(fp8_row_stride), and a scale byte per 32x32 block; an expert is a slot of the pool
(pool_slot_bytes: codes of 4 bits, a scale byte per 32 values, each aligned to 256).
Read per draft: a dense matrix once for the block's 5 positions, markov_w2 once per position,
markov_w1 5 rows; the experts as if all 3 x 5 choices of a layer were distinct (the most it can
be). fc and the window's K/V are read by the seed after a verify, once for all kept tokens.
"""
import struct, sys
from collections import OrderedDict

F = open(sys.argv[1], 'rb')
rd = lambda f: struct.unpack('<' + f, F.read(struct.calcsize('<' + f)))[0]
string = lambda: F.read(rd('Q')).decode('utf-8', 'replace')
SCALAR = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}


def value(t):
    if t == 8:
        return string()
    if t == 9:
        et, n = rd('I'), rd('Q')
        return [value(et) for _ in range(n)]
    return rd(SCALAR[t])


assert F.read(4) == b'GGUF'
rd('I')
n_t, n_kv = rd('Q'), rd('Q')
kv = {}
for _ in range(n_kv):
    k = string()
    kv[k] = value(rd('I'))
T = OrderedDict()
for _ in range(n_t):
    name = string()
    ne = [rd('Q') for _ in range(rd('I'))]
    T[name] = (ne, rd('I'), rd('Q'))

B, TOP = kv.get('dflash.block_size', 5), kv.get('dflash.expert_used_count', 3)
F32, BF16 = 0, 30
align = lambda n: (n + 255) // 256 * 256


def part(name):
    for key, p in (('_exps.', 'routed experts'), ('_shexp.', 'shared expert'), ('markov_w1', 'markov_w1'), ('markov_w2', 'markov_w2'),
                   ('attn_q_a.', 'attention: q'), ('attn_q_b.', 'attention: q'), ('attn_kv.', 'attention: kv'), ('attn_output_', 'attention: output'),
                   ('hc_', 'hyper-connections'), ('gate_inp', 'router'), ('exp_probs', 'router')):
        if key in name:
            return p
    return 'fc (the seed)' if name.startswith('fc.') else 'norms, sinks, confidence'


rows = OrderedDict((p, [0, 0, 0, '']) for p in ('routed experts', 'attention: q', 'attention: kv', 'attention: output', 'shared expert',
                                                'hyper-connections', 'router', 'markov_w2', 'markov_w1', 'fc (the seed)', 'norms, sinks, confidence'))
for name, (ne, typ, _) in T.items():
    n = 1
    for v in ne:
        n *= v
    r, p = rows[part(name)], part(name)
    if typ == F32:
        file = die = read = n * 4
        fmt = 'f32'
    elif typ == BF16 and p == 'markov_w1':
        file = die = n * 2
        read, fmt = B * ne[0] * 2, 'bf16'
    elif typ == BF16:
        K, N = ne[0], ne[1]
        file = n * 2
        die = N * (K + 64 if K % 4096 == 0 else K) + (N // 32) * (K // 32)
        read = (N * K + (N // 32) * (K // 32)) * (B if p == 'markov_w2' else 1)
        fmt = 'fp8'
    else:  # mxfp4, [K][N][experts]
        assert p == 'routed experts', (name, typ)
        file = n // 32 * 17
        one = ne[0] * ne[1]
        die = ne[2] * (align(one // 2) + align(one // 32))
        read, fmt = B * TOP * (one // 2 + one // 32), 'mxfp4'
    r[0] += file
    r[1] += die
    r[2] += read
    r[3] = fmt
head = 129280 * 5120 * 2

print(f"# results/draft-parts/size.py {sys.argv[1].split('/')[-1]} (step 413, 2027-01-01; from the file's header, no run): the draft's weights, MB (10^6); {kv.get('dflash.block_count')} layers, block {B}, top {TOP}")
print(f"{'part':28s}{'format':>8s}{'in the file':>13s}{'on die 0':>11s}{'share':>8s}{'read a draft':>14s}")
tot = [sum(r[i] for r in rows.values()) for i in range(3)]
for p, r in rows.items():
    print(f"{p:28s}{r[3]:>8s}{r[0]/1e6:13.1f}{r[1]/1e6:11.1f}{100*r[1]/tot[1]:7.1f}%{r[2]/1e6:14.1f}")
print(f"{'all':28s}{'':8s}{tot[0]/1e6:13.1f}{tot[1]/1e6:11.1f}{100:7.1f}%{tot[2]/1e6:14.1f}")
d = tot[1] - rows['routed experts'][1]
print(f"{'without the experts':28s}{'':8s}{(tot[0]-rows['routed experts'][0])/1e6:13.1f}{d/1e6:11.1f}{100*d/tot[1]:7.1f}%{(tot[2]-rows['routed experts'][2])/1e6:14.1f}")
print(f"the output head is the main model's: bf16, {head/1e6:.1f} MB, read once a draft, a quarter on each die (--split-head)")
