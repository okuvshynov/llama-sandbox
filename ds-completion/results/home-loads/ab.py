#!/usr/bin/env python3
"""Step 86's rule (the cache loads nothing into die 0) on and off, on one engine: results/home-loads/ab.py > results/home-loads/ab.txt (~4 min).
Needs a build with rule-switch.patch: the rule is off while the file DS_HOME_ADAPT names exists. Passes over the 8 held-out prompts, on off off on,
so each prompt starts from the cache as the same prompt before it left it."""
import os, re, statistics as st, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + '/tests')
import engine  # noqa: E402
os.chdir(ROOT)
FLAG = os.path.abspath('data/home-adapt.flag')
os.environ['DS_HOME_ADAPT'] = FLAG
if os.path.exists(FLAG): os.remove(FLAG)
clock = lambda: ','.join(l.split(':')[0] for c in range(4) for l in open(f'/sys/class/drm/card{c}/device/pp_dpm_sclk') if '*' in l)
engine.CONFIGS['fastest'] = engine.CONFIGS['full'] + ['--prefill-load']
commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
print(f'# results/home-loads/ab.py; commit {commit} + rule-switch.patch; sclk {clock()}; {time.strftime("%Y-%m-%d %H:%M")}; release {engine.RELEASE}', flush=True)
e = engine.Engine('fastest', 'data/home-loads.err')
print(f'# ready after {e.load_s:.1f} s', flush=True)
P = engine.heldout()
ids, rows = {}, {'on': [], 'off': []}
def ask(name):
    mode, n, text = P[name]; at = e.own_lines_end()
    r = e.request(f'gen n={n} keep=0', engine.render(mode, text))
    if r is None: sys.exit(f'{name}: no reply: {e.said}')
    time.sleep(0.1); own = e.own_lines(at); s = float(r.end['gen_s'])
    if ids.setdefault(name, r.ids) != r.ids: print(f'{name}: DIFFERENT IDS', flush=True)
    m = re.search(r'(\d+) verify steps.*draft ([\d.]+) ms', own); g = re.findall(r'generation ([\d.]+)%', own); steps = int(m[1])
    return dict(tps=len(r.ids) / s, step=1000 * s / steps, draft=float(m[2]), gpu=float(g[-1]) if g else float('nan'))
def loads():
    m = re.findall(r'# by die: ([\d ]+)', e.own_lines()); return [int(x) for x in m[-1].split()] if m else [0] * 4
for name in list(P)[-2:]: ask(name)
for rule in ('on', 'off', 'off', 'on'):
    if rule == 'off': open(FLAG, 'w').close()
    elif os.path.exists(FLAG): os.remove(FLAG)
    a = loads(); got = {n: ask(n) for n in P}; b = loads()
    rows[rule].append(got)
    mean = lambda k: st.mean(g[k] for g in got.values())
    print(f'rule {rule:3s} {mean("tps"):6.2f} t/s  step {mean("step"):6.2f} ms  draft {mean("draft"):5.2f} ms  on GPUs {mean("gpu"):5.1f}%  loads by die {[y - x for x, y in zip(a, b)]}  | ' + ' '.join(f'{n}={g["tps"]:.1f}' for n, g in got.items()), flush=True)
if os.path.exists(FLAG): os.remove(FLAG)
f = lambda r, k, n=None: st.mean(g[k] for p in rows[r] for m, g in p.items() if n in (None, m))
print('off against on: ' + ', '.join(f'{k} {100 * (f("off", k) / f("on", k) - 1):+.1f}%' for k in ('tps', 'step', 'draft')) + '; by prompt ' + ' '.join(f'{n} {100 * (f("off", "tps", n) / f("on", "tps", n) - 1):+.1f}' for n in P))
print(f'# sclk at the end: {clock()}; exit {e.close()}')
