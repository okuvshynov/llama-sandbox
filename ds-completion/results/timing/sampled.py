#!/usr/bin/env python3
"""Sampled against greedy generation, and three prompts as a server gets them, on one engine with the fastest settings (docs/timing.md, "Sampling" and "A request
through the server"): results/timing/sampled.py > results/timing/sampled.txt (~3 min). The engine's own lines, with the memory table: data/timing-sampled.err.
The 8 held-out prompts greedy, then the same sampled, so each starts from the cache as the prompt before it left it."""
import os, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'tests'))
import engine  # noqa: E402

os.chdir(ROOT)
clock = lambda: ','.join(l.split(':')[0] for c in range(4) for l in open(f'/sys/class/drm/card{c}/device/pp_dpm_sclk') if '*' in l)
commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
engine.CONFIGS['fastest'] = engine.CONFIGS['full'] + ['--prefill-load']
print(f'# results/timing/sampled.py; commit {commit}; sclk {clock()}; {time.strftime("%Y-%m-%d %H:%M")}; release {engine.RELEASE}', flush=True)
e = engine.Engine('fastest', 'data/timing-sampled.err')
print(f'# {e.command()}\n# ready after {e.load_s:.1f} s', flush=True)


def ask(name, how, text, n):
    at = e.own_lines_end()
    r = e.request(f'gen n={n} {how}'.strip(), text)
    if r is None:
        sys.exit(f'{name}: no reply: {e.said}')
    ran, tokens = int(r.end['prompt_tokens']) - int(r.prompt['kept']), int(r.end['gen_tokens'])
    tps = tokens / float(r.end['gen_s'])
    spec = [l for l in e.own_lines(at).splitlines() if 'spec' in l or 'draft' in l][:1]
    print(f'{name:14s} {how or "greedy":22s} prompt {ran:5d} in {float(r.end["prompt_s"]):6.2f} s   {tokens:4d} tokens {tps:6.2f} t/s   {" ".join(spec)[:150]}', flush=True)
    return tps


ask('(warm-up)', '', engine.render('chat', 'Name three rivers.'), 60)
means = {}
for how in ('', 'temp=1 top_p=0.95 seed=1'):
    got = [ask(k, how, engine.render(mode, text), n) for k, (mode, n, text) in engine.heldout().items()]
    means[how] = sum(got) / len(got)
g, s = means.values()
print(f'mean: greedy {g:.2f}, sampled {s:.2f} t/s ({100 * (s / g - 1):+.1f}%)', flush=True)
doc = open('prompts/ds-completion-readme-ddf9b43.md', 'rb').read()
for at, size in ((20000, 3900), (40000, 9500), (60000, 1700)):  # other texts, so that nothing is kept from the one before
    ask(f'{size} bytes', '', engine.render('chat', doc[at:at + size].decode('utf-8', 'ignore')), 60)
print(f'# sclk at the end: {clock()}')
e.close()
