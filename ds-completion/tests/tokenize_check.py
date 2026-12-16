#!/usr/bin/env python3
"""tests/tokenize_check.py: the engine's token ids for a prompt are the reference's (step 338).

    python3 tests/tokenize_check.py [--cases FILE]        exit code 1 if a case differs

The cases (tests/data/tokenize/cases.jsonl, written by ref/tokenize_cases.py): a prompt's text
and its ids by the reference in two readings: with the spans that are the template's special
tokens (the 1214 release's tokenize_prompt: a special token's spelling in a user's text is
text), and without (every spelling is its token). bin/ds-tokenize gives the engine's ids for
both, by the functions ds-completion uses (src/prompt_tokens.cpp). Needs the model's first
file (the vocabulary), no GPU; a second.
"""
import json
import os
import subprocess
import sys

import engine


def main():
    os.chdir(engine.ROOT)
    path = sys.argv[sys.argv.index('--cases') + 1] if '--cases' in sys.argv else 'tests/data/tokenize/cases.jsonl'
    cases = []
    for l in open(path, encoding='utf-8'):
        c = json.loads(l)
        cases.append(dict(c, kind='spans'))
        cases.append(dict(c, kind='all', ids=c['ids_all']))
    req = b''
    for c in cases:
        text = c['text'].encode()
        if c['kind'] == 'all':
            req += b'bytes=%d\n' % len(text) + text
        else:
            spans = ' '.join(f'{s}-{e}' for s, e in c['spans']).encode()
            req += b'bytes=%d spans=%d\n' % (len(text), len(spans)) + text + spans
    r = subprocess.run(['bin/ds-tokenize', '-m', engine.M], input=req, stdout=subprocess.PIPE)
    lines = r.stdout.decode().split('\n')[:-1]
    if r.returncode != 0 or len(lines) != len(cases):
        print(f'FAIL  bin/ds-tokenize: exit code {r.returncode}, {len(lines)} answers for {len(cases)} cases')
        return 1
    bad = {'spans': [], 'all': []}
    n = {'spans': 0, 'all': 0}
    for c, l in zip(cases, lines):
        kind = c['kind']
        n[kind] += 1
        if l.startswith('error') or [int(x) for x in l.split()] != c['ids']:
            bad[kind].append((c, l))
    for kind, what in (('spans', 'with the template\'s spans (a special token\'s spelling elsewhere is text)'), ('all', 'without spans (every spelling is its token)')):
        print(('FAIL  ' if bad[kind] else 'ok    ') + f'{n[kind] - len(bad[kind])} of {n[kind]} prompts {what}: the reference\'s ids')
        for c, l in bad[kind][:5]:
            ours = l if l.startswith('error') else [int(x) for x in l.split()]
            k = next((i for i, (a, b) in enumerate(zip(ours, c['ids'])) if a != b), min(len(ours), len(c['ids']))) if isinstance(ours, list) else 0
            print(f'      {c["name"]}: {c["text"]!r}\n        ours      {ours if isinstance(ours, str) else ours[max(0, k - 3):k + 6]} (from id {max(0, k - 3)})\n        reference {c["ids"][max(0, k - 3):k + 6]}')
    failed = bool(bad['spans'] or bad['all'])
    print('FAILED' if failed else 'all checks passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
