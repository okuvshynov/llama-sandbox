#!/usr/bin/env python3
"""Step 373: five long prompts and 300 tokens of reply each, with a prompt's experts kept in place and without
(DS_CACHE_NO_ADOPT=1), a fresh engine each time, alternating. Prints a line per reply; the reply's ids must be equal.

  python3 results/prefill/1224-keep-in-place/ab.py [rounds]      from ds-completion/; reads ~/projects/{llama.cpp,linux-6.10.5}
"""
import glob
import hashlib
import os
import re
import sys
import time
sys.path.insert(0, 'tests')
import engine

J = engine.HOME + '/projects/'


def rd(path, n):
    with open(path, encoding='utf-8') as f:
        return f.read()[:n]


PROMPTS = {
    'code': 'Review this C++ code. List the bugs and risks you see, then write a unit test for one of them.\n\n' + rd(J + 'llama.cpp/src/llama-sampler.cpp', 20000),
    'chinese': '请用中文总结下面的文档，并给新手列出最重要的步骤。\n\n' + rd(J + 'linux-6.10.5/Documentation/translations/zh_CN/admin-guide/reporting-issues.rst', 10000),
    'barriers': rd(J + 'linux-6.10.5/Documentation/memory-barriers.txt', 24000) + '\n\nExplain the main ideas of this document to someone who has never written concurrent code.',
    'licence': rd('/usr/share/common-licenses/GPL-3', 30000) + '\n\nWhat must a small company do if it ships a product that contains software under this licence?',
    'readme-30k': rd('prompts/ds-completion-readme-ddf9b43.md', None),
}


def request(eng, text, n):
    """-> the prompt's seconds, those of 300 tokens and of the first 75 (from the first token on), the ids"""
    body = text.encode()
    eng.p.stdin.write(f'gen n={n} keep=0 bytes={len(body)}\n'.encode() + body)
    eng.p.stdin.flush()
    ids, at = [], []
    while True:
        w = eng.p.stdout.readline().decode().split()
        if not w or w[0] == 'error':
            sys.exit('no reply: ' + ' '.join(w))
        if w[0] == 'tok':
            ids.append(int(w[1]))
            at.append(time.monotonic())
        elif w[0] == 'end':
            end = dict(f.split('=') for f in w[1:])
            return end, at[74] - at[0], ids


def main():
    engine.CONFIGS['x'] = engine.CONFIGS['full'] + ['--prefill-load']
    want = {}
    for r in range(int(sys.argv[1]) if len(sys.argv) > 1 else 2):
        for arm in (('without', 'with') if r % 2 == 0 else ('with', 'without')):
            os.environ.pop('DS_CACHE_NO_ADOPT', None)
            if arm == 'without':
                os.environ['DS_CACHE_NO_ADOPT'] = '1'
            eng = engine.Engine('x', f'data/keep-{arm}-{r}.err')
            for name, text in PROMPTS.items():
                start = eng.own_lines_end()
                end, t75, ids = request(eng, engine.render('chat', text), 300)
                h = hashlib.sha256(str(ids).encode()).hexdigest()[:8]
                own = eng.own_lines(start)
                wait = re.search(r'the host waited (\d+) ms', own)[1]
                kept = re.search(r'; (\d+) loaded experts kept', own)[1]
                hot = max(int(rd(f, 9)) for f in glob.glob('/sys/class/drm/card[0-3]/device/hwmon/hwmon*/temp2_input')) // 1000
                print(f"{r} {arm:8s} {name:11s} prompt {end['prompt_tokens']:>5s} tok {float(end['prompt_s']):6.2f} s  loads waited {wait:>5s} ms  kept {kept:>5s}  "
                      f"reply {end['gen_tokens']} tok {float(end['gen_s']):5.2f} s  first 75 {t75:5.2f} s  ids {h}{'' if want.setdefault(name, h) == h else ' DIFFER'}  {hot} C", flush=True)
            eng.close()


if __name__ == '__main__':
    main()
