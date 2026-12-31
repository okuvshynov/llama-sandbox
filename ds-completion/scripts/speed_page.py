#!/usr/bin/env python3
"""The page of results/speed/history.tsv, backfill.tsv, fixed-prompt.tsv and session.tsv: prompt and generation speed by commit (README step 225),
one prompt on the workstation with huge pages, and a long session's.

  scripts/speed_page.py [--out FILE]      default data/speed-page/index.html (data/ is not in git)

Reads the table tests/speed_check.py appends to (scripts/check.py speed) and the one of what was
measured before it (results/speed/backfill.py), and writes one HTML
file with the data in it: a point per commit that has a line in the table, in the commits'
order, with the commit's subject as what changed. Of several runs of a commit and prompt the
last one counts. The file is what is published as the artifact (docs/testing.md, "The speed
table and its page"); this script only writes it.
"""
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLES = ['results/speed/backfill.tsv', 'results/speed/history.tsv']  # what was measured before the check's table, and the table
# the commit that made release 1214 of the model the default one (step 335): a commit measured with it in its history ran 1214, one without it 1017
RELEASE_1214 = '7dc2111'
PREFILL = [('p20000', '6,106 tokens'), ('p6000', '1,989 tokens'), ('p30k', '30,504 tokens')]  # the series of the first chart, in their order (a new one last: a series keeps its colour)


def git(*args):
    return subprocess.run(['git'] + list(args), capture_output=True, text=True).stdout.strip()


def sessions():
    """the runs of the long session (tests/session_check.py), in the table's order: tokens per second by the context's length"""
    lines = [l.rstrip('\n').split('\t') for l in open('results/speed/session.tsv') if l.strip() and not l.startswith('#')]
    runs = {}
    for f in lines[1:]:
        r = dict(zip(lines[0], f + [''] * (len(lines[0]) - len(f))))
        run = runs.setdefault((r['commit'], r['date']), {'commit': r['commit'], 'date': r['date'][:10], 'options': r['options'], 'bands': []})
        title = git('log', '-1', '--format=%s%n%b', r['commit'].rstrip('+')).split('\n')[:2]  # a merge's body starts with the pull request's title
        step = re.search(r'\bstep (\d+)', title[-1] if title[0].startswith('Merge') else title[0])
        run['step'] = r['step'] or (step.group(1) if step else '')
        run['bands'].append({'context': r['context'], 'requests': int(r['requests']), 'new': int(r['new_tokens']), 'prompts_s': float(r['prompts_s']),
                             'tokens': int(r['tokens']), 'replies_s': float(r['replies_s'])})
    return list(runs.values())


def fixed():
    """one prompt run by hand on the workstation with huge pages (issue 188): a point per pull request, the mean of its runs and their range"""
    lines = [l.rstrip('\n').split('\t') for l in open('results/speed/fixed-prompt.tsv') if l.strip() and not l.startswith('#')]
    points = {}
    for r in (dict(zip(lines[0], f)) for f in lines[1:]):
        p = points.setdefault(r['pr'], {'pr': r['pr'], 'commit': r['commit'], 'date': r['date'], 'reserve': r['reserve_gb'], 'prompt': [], 'gen': []})
        p['prompt'].append(float(r['prefill_tps']))
        p['gen'].append(float(r['decode_tps']))
    for p in points.values():
        p['summary'] = re.sub(r'^ds-completion: ', '', git('log', '-1', '--format=%b', p['commit']).split('\n')[0])  # a merge's body starts with the pull request's title
    return list(points.values())


def main():
    os.chdir(ROOT)
    args = sys.argv[1:]
    out = args[args.index('--out') + 1] if '--out' in args else 'data/speed-page/index.html'
    rows = []
    for table in TABLES:
        lines = [l.rstrip('\n').split('\t') for l in open(table) if l.strip() and not l.startswith('#')]
        rows += [dict(zip(lines[0], f + [''] * (len(lines[0]) - len(f)))) for f in lines[1:]]
    points = {}
    for r in sorted(rows, key=lambda r: r['date']):  # a later run of the same commit and prompt replaces an earlier one
        p = points.setdefault(r['commit'], {'commit': r['commit'], 'prefill': {}, 'heldout': {}, 'long': {}, 'flags': {}, 'date': {}, 'sclk': {}})  # (long: in the data, not drawn yet)
        num = lambda s: float(s) if s else None
        p[r['set']][r['prompt']] = {'tokens': int(r['prompt_tokens']), 'prefill': num(r['prefill_tps']), 'decode': num(r['decode_tps'])}
        p['flags'][r['set']] = r['flags']
        p['date'][r['set']] = r['date'][:10]
        p['sclk'][r['set']] = r['sclk'].split(',')[0]
        p['step'] = r.get('step') or p.get('step')
    for c, p in points.items():
        sha = c.rstrip('+')
        subject = git('log', '-1', '--format=%s', sha)
        step = re.search(r'\(step (\d+)\)|^ds-completion: step (\d+)', subject)
        p['step'] = ((step.group(1) or step.group(2)) if step else p['step'] or sha) + ('+' if c.endswith('+') else '')
        p['summary'] = re.sub(r'^ds-completion: (step \d+(, |: ))?| \(step \d+\)$', '', subject) + (' (and changes not in a commit)' if c.endswith('+') else '')
        p['order'] = (int(git('rev-list', '--count', sha) or 0), c.endswith('+'))
        p['release'] = '1214' if subprocess.run(['git', 'merge-base', '--is-ancestor', RELEASE_1214, sha]).returncode == 0 else '1017'
        d = [v['decode'] for v in p['heldout'].values() if v['decode']]
        p['mean'] = round(sum(d) / len(d), 2) if d else None
    data = {'points': sorted(points.values(), key=lambda p: p['order']), 'prefill': PREFILL,
            'heldout': sorted({n for p in points.values() for n in p['heldout']}), 'fixed': fixed(), 'sessions': sessions()}
    for p in data['points']:
        del p['order']
    os.makedirs(os.path.dirname(out), exist_ok=True)
    page = open(os.path.join(ROOT, 'scripts/speed_page.html')).read()
    assert page.count('/*DATA*/null') == 1
    open(out, 'w').write(page.replace('/*DATA*/null', json.dumps(data, ensure_ascii=False).replace('</', '<\\/')))
    n_pre, n_dec = sum(1 for p in data['points'] if p['prefill']), sum(1 for p in data['points'] if p['heldout'])
    print(f'{out} written: {len(data["points"])} commits ({n_pre} with the prompt\'s speed, {n_dec} with generation\'s); to be published as the artifact (docs/testing.md)')


if __name__ == '__main__':
    main()
