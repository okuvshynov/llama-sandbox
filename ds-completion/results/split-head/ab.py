#!/usr/bin/env python3
"""The output head whole on die 0 against --split-head (step 376): the held-out prompts, one engine per run.

  python3 results/split-head/ab.py [order] > results/split-head/ab.txt      (order: whole,split,split,whole)

Each run starts the fastest settings' engine once and sends it the same requests in the same order: a warm-up,
the eight held-out prompts greedy, then two of them sampled (the head's other way: the logits to the host).
Every reply's ids must be the same in all runs. Prints generation t/s by prompt and run.
"""
import os, statistics as st, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + '/tests')
import engine as eng  # noqa: E402

os.chdir(ROOT)
order = (sys.argv[1] if len(sys.argv) > 1 else 'whole,split,split,whole').split(',')
eng.CONFIGS['whole'] = [a for a in eng.CONFIGS['full'] if a != '--split-head']  # (in 'full' since step 377)
eng.CONFIGS['split'] = eng.CONFIGS['whole'] + ['--split-head']
commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
sclk = open('/sys/class/drm/card0/device/pp_dpm_sclk').read().split('*')[0].split('\n')[-1].strip()
print(f'# results/split-head/ab.py {",".join(order)}; commit {commit} and the change of step 376; sclk {sclk}; {time.strftime("%Y-%m-%d %H:%M")}', flush=True)
H = eng.heldout()
reqs = [(n, f'gen n={k}', eng.render(m, t)) for n, (m, k, t) in H.items()]
reqs += [(n + '/sampled', f'gen n={H[n][1]} temp=1 top_p=0.95 seed=1', eng.render(H[n][0], H[n][2])) for n in ('cpp-matrix', 'tcp-udp')]
ids, tps, bad = {}, {}, 0
os.makedirs('data/split-head', exist_ok=True)
for i, c in enumerate(order):
    e = eng.Engine(c, f'data/split-head/{i}-{c}.err')
    print(f'run {i} {c}: ready {e.ready} in {e.load_s:.0f} s', flush=True)
    e.request('gen n=60', eng.render('chat', 'Name five rivers.'))
    for name, head, text in reqs:
        r = e.request(head, text)
        if r is None:
            sys.exit(f'{name}: no reply: {e.said}')
        if i == 0 and name == reqs[0][0]:
            print('  the fields of an end line:', r.end, flush=True)
        same = ids.setdefault(name, r.ids) == r.ids
        bad += not same
        t = len(r.ids) / float(r.end['gen_s'])
        tps.setdefault(name, {}).setdefault(c, []).append(t)
        print(f'  {name:20s} {len(r.ids):4d} tokens {t:6.2f} t/s {"same" if same else "DIFFERENT IDS"}', flush=True)
    print('  exit code', e.close(), flush=True)
print(f'\n{"prompt":20s} {"whole":>16s} {"split":>16s}')
gain = []
for n, by in tps.items():
    w, s = by.get('whole', [0]), by.get('split', [0])
    if min(w + s) > 0:
        gain.append(st.mean(s) / st.mean(w) - 1)
        print(f'{n:20s} {" ".join("%.2f" % v for v in w):>16s} {" ".join("%.2f" % v for v in s):>16s}  {100 * gain[-1]:+5.1f}%')
if gain:
    g = gain[:8]
    print(f'held-out, greedy: mean {100 * st.mean(g):+.1f}% (from {100 * min(g):+.1f} to {100 * max(g):+.1f})')
print('replies:', 'the same ids in every run' if not bad else f'{bad} DIFFER')
sys.exit(bad > 0)
