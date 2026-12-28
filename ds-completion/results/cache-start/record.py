#!/usr/bin/env python3
"""Step 382: where the experts are when a reply starts after a long prompt: five prompts, 300 tokens each, the
fastest settings, every move of an expert logged. The prompts are step 373's. One engine; it rests until the dies
are below 60 C before each prompt and stops at 95.

  python3 results/cache-start/record.py      from ds-completion/; writes data/cache-start/moves.{log,err,json}
"""
import glob
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
sys.path.insert(0, 'tests')
import engine

O = 'data/cache-start/'
spec = importlib.util.spec_from_file_location('keep_ab', 'results/prefill/1224-keep-in-place/ab.py')
ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ab)


def hottest():
    return max(int(open(f).read()) for f in glob.glob('/sys/class/drm/card[0-3]/device/hwmon/hwmon*/temp2_input')) // 1000


def guard(eng):
    while eng.alive():
        if hottest() >= 95:
            print('STOPPED: a die at 95 C', flush=True)
            eng.p.kill()
        time.sleep(1)


def main():
    os.makedirs(O, exist_ok=True)
    engine.CONFIGS['x'] = engine.CONFIGS['full'] + ['--prefill-load', '--log-experts', O + 'moves.log']
    sclk = [l.split()[1] for f in sorted(glob.glob('/sys/class/drm/card[0-3]/device/pp_dpm_sclk')) for l in open(f) if '*' in l]
    commit = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], text=True).strip()
    print(f"# results/cache-start/record.py, commit {commit}, sclk {' '.join(sclk)}, {time.strftime('%Y-%m-%d %H:%M')}", flush=True)
    eng = engine.Engine('x', O + 'moves.err')
    print(f'# ready in {eng.load_s:.0f} s', flush=True)
    threading.Thread(target=guard, args=(eng,), daemon=True).start()
    out = {}
    for name, text in ab.PROMPTS.items():
        while hottest() >= 60:
            time.sleep(2)
        r = eng.request('gen n=300 keep=0', engine.render('chat', text))
        if r is None:
            sys.exit('no reply: ' + eng.said)
        out[name] = {'ids': r.ids, 'end': r.end}
        print(f"{name:11s} prompt {r.end['prompt_tokens']} tokens {r.end['prompt_s']} s, reply {r.end['gen_tokens']} tokens {r.end['gen_s']} s, {hottest()} C", flush=True)
    print('# exit', eng.close(), flush=True)
    with open(O + 'moves.json', 'w') as f:
        json.dump(out, f)


if __name__ == '__main__':
    main()
