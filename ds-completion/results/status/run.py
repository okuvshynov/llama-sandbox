#!/usr/bin/env python3
"""The rows of README.md's status that scripts/check.py speed does not measure: generation without the cache, the plain
loop, a prompt in chunks of 512. Two engines, one after the other, one run each: results/status/run.py > results/status/run.txt (~4 min).
From the directory ds-completion; the model in the page cache, the GPUs free."""
import os, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'tests'))
import engine  # noqa: E402

os.chdir(ROOT)
engine.CONFIGS['static'] = engine.CONFIGS['plain'] + ['--dspark', engine.D, '--spec', '--split-head']
clocks = [l.split(':')[0] for c in range(4) for l in open(f'/sys/class/drm/card{c}/device/pp_dpm_sclk') if '*' in l]
commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
print(f'# results/status/run.py; commit {commit}; sclk {",".join(clocks)}; {time.strftime("%Y-%m-%d %H:%M")}; release {engine.RELEASE}', flush=True)
long = open('prompts/ds-completion-readme-ddf9b43.md', 'rb').read()


def ask(e, name, text, n):
    r = e.request(f'gen n={n}', text)
    if r is None:
        sys.exit(f'{name}: no reply: {e.said}')
    run = int(r.end['prompt_tokens']) - int(r.prompt['kept'])
    tps = int(r.end['gen_tokens']) / float(r.end['gen_s'])
    print(f'{name:22s} {run:6d} prompt tokens {run / float(r.end["prompt_s"]):7.1f} t/s   {r.end["gen_tokens"]:>4s} tokens {tps:6.2f} t/s', flush=True)
    return tps


for config in ('static', 'plain'):
    e = engine.Engine(config, f'data/status-{config}.err')
    print(f'\n# {e.command()}\n# ready after {e.load_s:.1f} s', flush=True)
    ask(e, '(warm-up)', engine.render('chat', 'Name three rivers.'), 40)
    got = [ask(e, k, engine.render(mode, text), n if config == 'static' else 60) for k, (mode, n, text) in engine.heldout().items()]
    print(f'mean of the held-out prompts {sum(got) / len(got):.1f} t/s ({min(got):.1f}-{max(got):.1f})')
    for size in (1800, 6000):
        ask(e, f'{size} bytes, in chunks', long[:size].decode('utf-8', 'ignore'), 60)
    e.close()
