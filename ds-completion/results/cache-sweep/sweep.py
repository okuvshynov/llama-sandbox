#!/usr/bin/env python3
"""The cache's loads per second and tokens between rebalances, measured again (issues 206 and 256).

  python3 results/cache-sweep/sweep.py [ROUNDS] [RATE/PERIOD ...]    from ds-completion/; default 3 rounds of SETTINGS
  python3 results/cache-sweep/sweep.py --table FILE ...          the tables from the outputs of one or more runs

One engine per setting and round, the settings of scripts/fastest.sh but for the two: a warm-up, the eight held-out prompts, a
5,938-token prompt with 300 tokens of reply. The order changes with the round. Today's setting (the first) runs twice a round: the
difference of its two runs is what this measurement cannot see. The replies must be the same ids everywhere. The requests begin
when the dies are below 55 C; at 95 the run stops. GPU %: the generated tokens' expert uses on the dies, the whole run.
"""
import glob
import os
import re
import statistics as st
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + '/tests')
import engine as eng  # noqa: E402

os.chdir(ROOT)
SETTINGS = ['800/8', '400/8', '1600/8', '800/1', '800/4', '800/16', '1600/4']
LONG = 'barriers'
CARDS = [f'/sys/class/drm/card{i}/device' for i in range(4)]


def hottest():
    return max(int(open(f).read()) for c in CARDS for f in glob.glob(c + '/hwmon/hwmon*/temp2_input')) // 1000


def one(label, rnd, reqs, want):
    rate, period = label.rstrip('b').split('/')
    c = list(eng.CONFIGS['full'])
    c[c.index('--cache-loads') + 1], c[c.index('--cache-period') + 1] = rate, period
    eng.CONFIGS['r'] = c + ['--prefill-load']
    e = eng.Engine('r', f'data/cache-sweep/{rnd}-{label.replace("/", "-")}.err')
    if not e.ready:
        sys.exit(f'{label}: the engine did not start: {e.own_lines()[-400:]}')
    while hottest() >= 55:  # (most of the cooling is the engine's start)
        time.sleep(1)
    hot = [0]

    def watch():
        while e.alive():
            hot[0] = max(hot[0], hottest())
            if hot[0] >= 95:
                print('STOPPED: a die at 95 C', flush=True)
                e.p.kill()
            time.sleep(0.5)
    threading.Thread(target=watch, daemon=True).start()
    e.request('gen n=60 keep=0', eng.render('chat', 'Name five rivers.'))
    out, gpu = [], []
    for name, head, text in reqs:
        at = e.own_lines_end()
        r = e.request(head, text)
        if r is None:
            sys.exit(f'{label} {name}: no reply: {e.said}')
        if want.setdefault(name, r.ids) != r.ids:
            print(f'{label} {name}: DIFFERENT IDS', flush=True)
        out.append((name, len(r.ids) / float(r.end['gen_s']), float(r.end['prompt_s'])))
        time.sleep(0.1)
        m = re.findall(r'generation ([\d.]+)% \(', e.own_lines(at))
        gpu.append(float(m[-1]) if m else float('nan'))
    rc = e.close()
    loads = re.search(r'# expert cache: \d+ rebalances, \d+ swaps planned, (\d+) loads started', e.own_lines())
    print(f'round {rnd} {label:7s} ' + ' '.join(f'{n}={v:.2f}' for n, v, _ in out) + f' prompt_s={out[-1][2]:.2f} gpu={gpu[-1]:.1f} loads={loads[1] if loads else "?"} max={hot[0]}C exit={rc}', flush=True)


def table(paths):
    runs = {}
    for i, l in ((i, l) for i, p in enumerate(paths) for l in open(p)):
        m = re.match(r'round (\d+) (\S+) +(.*)', l)
        if m:  # (a file's rounds: 10, 11, ... for the second file)
            runs.setdefault(m[2], {})[10 * i + int(m[1])] = {k: float(v.rstrip('C')) for k, v in (x.split('=') for x in m[3].split())}
    base = next(iter(runs)).rstrip('b')
    held = [k for k in runs[base][min(runs[base])] if k not in (LONG, 'prompt_s', 'gpu', 'loads', 'max', 'exit')]
    mean = lambda r: st.mean(r[k] for k in held)  # noqa: E731
    ref = lambda n, f: (f(runs[base][n]) + f(runs[base + 'b'][n])) / 2  # noqa: E731
    rounds = [n for n in sorted(runs[base]) if n in runs.get(base + 'b', {})]
    print(f'against the mean of the two {base} runs of the same round, %; rounds {rounds}')
    print(f'{"setting":8s} {"t/s":>6s} {"mean":>6s}  {"by round":24s} {"long reply":>10s} {"by round":24s} {"long prompt s":>13s} {"GPU %":>6s} {"loads":>6s}')
    for s in runs:
        ns = [n for n in rounds if n in runs[s]]
        if not ns:
            continue
        d = [100 * (mean(runs[s][n]) / ref(n, mean) - 1) for n in ns]
        e = [100 * (runs[s][n][LONG] / ref(n, lambda r: r[LONG]) - 1) for n in ns]
        g = lambda k: st.mean(runs[s][n][k] for n in ns)  # noqa: E731
        print(f'{s:8s} {st.mean(mean(runs[s][n]) for n in ns):6.2f} {st.mean(d):+6.2f}  {" ".join("%+5.2f" % x for x in d):24s} {st.mean(e):+10.2f} {" ".join("%+5.2f" % x for x in e):24s} {g("prompt_s"):13.2f} {g("gpu"):6.1f} {g("loads"):6.0f}')
    print('\nby prompt, % (mean of the rounds)\n' + ' ' * 8 + ' '.join(f'{k[:10]:>10s}' for k in held + [LONG]))
    for s in runs:
        ns = [n for n in rounds if n in runs[s]]
        if ns:
            print(f'{s:8s}' + ' '.join('%+10.1f' % st.mean(100 * (runs[s][n][k] / ref(n, lambda r, k=k: r[k]) - 1) for n in ns) for k in held + [LONG]))


def main():
    a = sys.argv[1:]
    if a and a[0] == '--table':
        return table(a[1:])
    rounds = int(a[0]) if a else 3
    settings = a[1:] or SETTINGS
    commit = subprocess.run(['git', 'describe', '--always', '--dirty=+'], capture_output=True, text=True).stdout.strip()
    sclk = ','.join(re.search(r'(\d): \S+ \*', open(c + '/pp_dpm_sclk').read())[1] for c in CARDS)
    print(f'# results/cache-sweep/sweep.py {rounds} {" ".join(settings)}; commit {commit}; sclk {sclk}; {time.strftime("%Y-%m-%d %H:%M")}; the model: {eng.M.replace(eng.HOME, "~")}', flush=True)
    reqs = [(n, f'gen n={k} keep=0', eng.render(mode, text)) for n, (mode, k, text) in eng.heldout().items()]
    doc = open(eng.HOME + '/projects/linux-6.10.5/Documentation/memory-barriers.txt', encoding='utf-8').read()[:24000]
    reqs.append((LONG, 'gen n=300 keep=0', eng.render('chat', doc + '\n\nExplain the main ideas of this document to someone who has never written concurrent code.')))
    want = {}
    for n in range(rounds):
        order = [settings[0]] + settings[1:] + [settings[0] + 'b']
        k = n * 3 % len(order)
        order = order[k:] + order[:k]
        for s in order if n % 2 == 0 else order[::-1]:
            one(s, n, reqs, want)


if __name__ == '__main__':
    main()
