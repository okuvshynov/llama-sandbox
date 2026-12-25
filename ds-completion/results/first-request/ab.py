#!/usr/bin/env python3
"""A long prompt after a short request, and generation, by build (step 380).

  python3 results/first-request/ab.py prompt|generation NAME=BINARY,... [rounds] > results/first-request/<what>.txt

One engine per run, the settings of scripts/fastest.sh, the builds in turn (a b, then b a, ..).
prompt: a short request first, then two long prompts (n = 20): the seconds of each.
generation: a warm-up, then the eight held-out prompts greedy: t/s.
The ids must be the same in every run.
"""
import os, statistics as st, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + '/tests')
import engine as eng  # noqa: E402

os.chdir(ROOT)
what, bins, rounds = sys.argv[1], dict(b.split('=', 1) for b in sys.argv[2].split(',')), int(sys.argv[3]) if len(sys.argv) > 3 else 1
sclk = open('/sys/class/drm/card0/device/pp_dpm_sclk').read().split('*')[0].split('\n')[-1].strip()
print(f'# results/first-request/ab.py {what} {",".join(bins)}; sclk {sclk}; {time.strftime("%Y-%m-%d %H:%M")}', flush=True)
H = eng.heldout()
short = lambda n: (n, f'gen n={H[n][1]}', eng.render(H[n][0], H[n][2]))
long = lambda n, f: (n, 'gen n=20', eng.render('chat', open(f, encoding='utf-8').read()))
if what == 'prompt':
    reqs = [short('tcp-udp'), long('ds-v41-readme', 'prompts/ds-v41-readme.md'), long('ds-completion-readme', 'prompts/ds-completion-readme-ddf9b43.md')]
else:
    reqs = [('warm-up', 'gen n=60', eng.render('chat', 'Name five rivers.'))] + [short(n) for n in H]
ids, got, n_tok, bad = {}, {}, {}, 0
for r in range(rounds):
    for b in list(bins)[::1 if r % 2 == 0 else -1]:
        eng.CONFIGS['x'] = [bins[b]] + eng.CONFIGS['full'][1:] + ['--prefill-load']
        e = eng.Engine('x')
        for name, head, text in reqs:
            a = e.request(head, text)
            if a is None:
                sys.exit(f'{b} {name}: no reply: {e.said}')
            n_tok[name] = a.prompt['tokens']
            bad += ids.setdefault(name, a.ids) != a.ids
            v = float(a.end['prompt_s']) if what == 'prompt' else len(a.ids) / float(a.end['gen_s'])
            got.setdefault(name, {}).setdefault(b, []).append(v)
        print(f'round {r} {b}: {" ".join("%.2f" % got[n][b][-1] for n, _, _ in reqs)}; exit {e.close()}', flush=True)
print(f'\n{"prompt, tokens":27s}' + ''.join(f'{b:>22s}' for b in bins) + ('   seconds of the prompt' if what == 'prompt' else '   t/s'))
first = list(bins)[0]
for name, by in got.items():
    print(f'{name:21s}{n_tok[name]:>6s}' + ''.join(f'{" ".join("%.2f" % v for v in by[b]):>22s}' for b in bins)
          + ''.join(f'  {100 * (st.mean(by[b]) / st.mean(by[first]) - 1):+.1f}%' for b in list(bins)[1:]))
if what != 'prompt':
    print('mean of the eight: ' + ', '.join(f'{b} {st.mean(st.mean(by[b]) for n, by in got.items() if n != "warm-up"):.2f} t/s' for b in bins))
print('replies:', 'the same ids in every run' if not bad else f'{bad} DIFFER')
sys.exit(bad > 0)
