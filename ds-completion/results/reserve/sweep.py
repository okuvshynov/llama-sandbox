#!/usr/bin/env python3
"""--reserve-gb: speed and replies with more or less GPU memory left free (step 379).

  python3 results/reserve/sweep.py [GB,GB,...] > results/reserve/sweep.txt      (default 0.75,0.3,4.75,9.34,0.75)

One engine per value, the settings of scripts/fastest.sh: a warm-up, four held-out prompts, a 30,507-token prompt with 300
tokens of reply. The replies must be the same ids at every value. A card has 34.34 GB: 9.34 leaves what a card of 24 GiB (25.77)
has at 0.75. "least free": the kernel's count, page tables included, read every 0.2 s while the requests run.
"""
import glob, os, re, statistics as st, subprocess, sys, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + '/tests')
import engine as eng  # noqa: E402

os.chdir(ROOT)
values = (sys.argv[1] if len(sys.argv) > 1 else '0.75,0.3,4.75,9.34,0.75').split(',')
CARDS = [f'/sys/class/drm/card{i}/device' for i in range(4)]
num = lambda p: int(open(p).read())
commit = subprocess.run(['git', 'describe', '--always', '--dirty=+'], capture_output=True, text=True).stdout.strip()
sclk = ','.join(re.search(r'(\d): \S+ \*', open(c + '/pp_dpm_sclk').read()).group(1) for c in CARDS)
print(f'# results/reserve/sweep.py {",".join(values)}; commit {commit}; sclk {sclk}; {time.strftime("%Y-%m-%d %H:%M")}; the model: {eng.M.replace(eng.HOME, "~")}', flush=True)
H = eng.heldout()
reqs = [(n, f'gen n={H[n][1]}', eng.render(H[n][0], H[n][2])) for n in ('cpp-matrix', 'tcp-udp', 'ja-email', 'sql-report')]
reqs.append(('p30k', 'gen n=300', eng.render('chat', open('prompts/ds-completion-readme-ddf9b43.md', encoding='utf-8').read())))
ids, rows, bad = {}, [], 0
os.makedirs('data/reserve', exist_ok=True)
for i, v in enumerate(values):
    eng.CONFIGS['r'] = eng.CONFIGS['full'] + ['--prefill-load', '--reserve-gb', v]
    e = eng.Engine('r', f'data/reserve/{i}-{v}.err')
    if not e.ready:
        sys.exit(f'{v}: the engine did not start: {e.own_lines()[-400:]}')
    least, hot, on = [1e18] * 4, [0] * 4, True

    def watch():
        while on:
            for d, c in enumerate(CARDS):
                least[d] = min(least[d], num(c + '/mem_info_vram_total') - num(c + '/mem_info_vram_used'))
                hot[d] = max(hot[d], num(glob.glob(c + '/hwmon/hwmon*/temp2_input')[0]) // 1000)
            time.sleep(0.2)
    w = threading.Thread(target=watch)
    w.start()
    e.request('gen n=60', eng.render('chat', 'Name five rivers.'))
    out = {}
    for name, head, text in reqs:
        r = e.request(head, text)
        if r is None:
            on = False
            sys.exit(f'{v} {name}: no reply: {e.said}')
        same = ids.setdefault(name, r.ids) == r.ids
        bad += not same
        out[name] = len(r.ids) / float(r.end['gen_s'])
        if i == 0 and name == 'p30k':
            print('  fields:', r.prompt, r.end, flush=True)
        if name == 'p30k':
            out['prompt_s'] = float(r.end['prompt_s'])
        if not same:
            print(f'  {v} {name}: DIFFERENT IDS', flush=True)
    on = False
    w.join()
    placed = re.search(r'# runtime: (\d+) experts .*?on GPUs \((.*?)\)', e.own_lines())
    print(f'{v:>5s} GB: {placed.group(1)} experts ({placed.group(2)}); held-out mean {st.mean(out[n] for n, _, _ in reqs[:4]):.2f} t/s ('
          + ' '.join(f'{out[n]:.2f}' for n, _, _ in reqs[:4]) + f'); p30k: prompt {out["prompt_s"]:.2f} s, reply {out["p30k"]:.2f} t/s; least free '
          + ' '.join(f'{b / 1e9:.2f}' for b in least) + f' GB; at most {max(hot)} C; exit {e.close()}', flush=True)
print('replies:', 'the same ids at every value' if not bad else f'{bad} DIFFER')
sys.exit(bad > 0)
