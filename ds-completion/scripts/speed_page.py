#!/usr/bin/env python3
"""The page of results/speed/history.tsv, backfill.tsv, fixed-prompt.tsv and session.tsv: prompt and generation speed by commit (README step 225),
one prompt on the workstation with huge pages, and a long session's.

  scripts/speed_page.py [--out FILE]      default data/speed-page/index.html (data/ is not in git)
  scripts/speed_page.py --compact         single-screen charts-only version, data/speed-page/compact.html

Reads the table tests/speed_check.py appends to (scripts/check.py speed) and the one of what was
measured before it (results/speed/backfill.py), and writes one HTML
file with the data in it: a point per commit that has a line in the table, in the commits'
order, with the commit's subject as what changed. Of several runs of a commit and prompt the
last one counts. The file is what is published as the artifact (docs/testing.md, "The speed
table and its page"); this script only writes it.

--compact writes a single-screen version: four charts on one shared X axis (commit order),
no table, no notes. Each chart shows only the commits where that measurement exists.
The fixed-prompt chart has two Y axes (prompt left, generation right); the session chart is
a stacked area (prompts + generation = total seconds).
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
    """the runs of the long session (tests/session_check.py), in the table's order: tokens per second by the context's length.
    A later run of the same commit replaces an earlier one (the last one counts), as the speed table does:
    repeated runs to measure variance do not stack up as data points."""
    lines = [l.rstrip('\n').split('\t') for l in open('results/speed/session.tsv') if l.strip() and not l.startswith('#')]
    runs = {}
    for f in lines[1:]:
        r = dict(zip(lines[0], f + [''] * (len(lines[0]) - len(f))))
        key = r['commit']
        if key not in runs or runs[key]['_ts'] != r['date']:
            # a new run of this commit (a different timestamp): replace the earlier one whole
            runs[key] = {'commit': r['commit'], 'date': r['date'][:10], '_ts': r['date'], 'options': r['options'], 'bands': []}
        run = runs[key]
        title = git('log', '-1', '--format=%s%n%b', r['commit'].rstrip('+')).split('\n')[:2]  # a merge's body starts with the pull request's title
        step = re.search(r'\bstep (\d+)', title[-1] if title[0].startswith('Merge') else title[0])
        run['step'] = r['step'] or (step.group(1) if step else '')
        run['bands'].append({'context': r['context'], 'requests': int(r['requests']), 'new': int(r['new_tokens']), 'prompts_s': float(r['prompts_s']),
                             'tokens': int(r['tokens']), 'replies_s': float(r['replies_s'])})
    for run in runs.values():
        del run['_ts']
    return list(runs.values())


def fixed():
    """one prompt run by hand on the workstation with huge pages (issue 188): a point per pull request, the mean of its runs and their range"""
    lines = [l.rstrip('\n').split('\t') for l in open('results/speed/fixed-prompt.tsv') if l.strip() and not l.startswith('#')]
    points = {}
    for r in (dict(zip(lines[0], f)) for f in lines[1:]):
        p = points.setdefault(r['pr'], {'pr': r['pr'], 'commit': r['commit'], 'date': r['date'], 'reserve': r['reserve_gb'],
                                         'prompt_tokens': int(r['prompt_tokens']), 'gen_tokens': int(r['gen_tokens']),
                                         'prompt': [], 'gen': []})
        p['prompt'].append(float(r['prefill_tps']))
        p['gen'].append(float(r['decode_tps']))
    for p in points.values():
        p['summary'] = re.sub(r'^ds-completion: ', '', git('log', '-1', '--format=%b', p['commit']).split('\n')[0])  # a merge's body starts with the pull request's title
    return list(points.values())


def order_of(commit):
    """the commit's position in the history: git rev-list count"""
    return int(git('rev-list', '--count', commit.rstrip('+')) or 0)


def compact_data(pts, fx, ss):
    """the single-screen version: four charts on one shared X axis (commit order).
    Each series is a list of [order, value] pairs, only where the measurement exists.
    The fixed-prompt chart marks each series with 'axis': 'left' or 'right' for dual Y axes;
    the session chart has 'type': 'stacked' for a stacked area chart."""
    all_orders = [p['order'][0] for p in pts]
    for f in fx:
        f['order'] = order_of(f['commit'])
        all_orders.append(f['order'])
    for s in ss:
        s['order'] = order_of(s['commit'])
        all_orders.append(s['order'])
    release_at = next((p['order'][0] for p in pts if p['release'] == '1214'), None)
    mean = lambda a: sum(a) / len(a)
    def band_all(s):
        return next(b for b in s['bands'] if b['context'] == 'all')
    n_heldout = len({n for p in pts for n in p['heldout']})
    fixed_tokens = fx[0]['prompt_tokens'] if fx else 0
    fixed_gen_tokens = fx[0]['gen_tokens'] if fx else 0
    sess_all = band_all(ss[-1]) if ss else {}
    sess_turns = sess_all.get('requests', 0)
    sess_prompt_tokens = sess_all.get('new', 0)
    sess_gen_tokens = sess_all.get('tokens', 0)
    sess_tokens = sess_prompt_tokens + sess_gen_tokens
    return {
        'xMin': min(all_orders), 'xMax': max(all_orders), 'releaseAt': release_at,
        'steps': [[p['order'][0], str(p['step'])] for p in pts],
        'charts': [
            {'id': 'prefill', 'title': 'Prompt processing, t/s', 'unit': 't/s',
             'series': [{'name': label, 'color': f'--s{i + 1}',
                         'points': [[p['order'][0], p['prefill'][name]['prefill']] for p in pts
                                    if name in p['prefill'] and p['prefill'][name]['prefill'] is not None]}
                        for i, (name, label) in enumerate(PREFILL)]},
            {'id': 'generation', 'title': f'Generation, mean of {n_heldout} prompts, t/s', 'unit': 't/s',
             'series': [{'name': 'mean', 'color': '--s1',
                         'points': [[p['order'][0], p['mean']] for p in pts if p['mean'] is not None]}]},
            {'id': 'fixed', 'title': f'Fixed prompt ({fixed_tokens:,} tokens), huge pages, t/s', 'unit': 't/s',
             'series': [
                 {'name': 'prompt (left)', 'color': '--s3', 'axis': 'left', 'points': [[f['order'], mean(f['prompt'])] for f in fx]},
                 {'name': 'generation (right)', 'color': '--s1', 'axis': 'right', 'points': [[f['order'], mean(f['gen'])] for f in fx]}]},
            {'id': 'session', 'type': 'stacked', 'title': f'Long session ({sess_turns} turns, {sess_tokens:,} tokens = {sess_prompt_tokens:,} prompt + {sess_gen_tokens:,} gen), seconds', 'unit': 's',
             'series': [
                 {'name': 'prompts', 'color': '--s2', 'points': [[s['order'], band_all(s)['prompts_s']] for s in ss]},
                 {'name': 'generation', 'color': '--s1', 'points': [[s['order'], band_all(s)['replies_s']] for s in ss]}]},
        ],
    }


def main():
    os.chdir(ROOT)
    args = sys.argv[1:]
    compact = '--compact' in args
    if compact:
        args.remove('--compact')
    out = args[args.index('--out') + 1] if '--out' in args else (
        'data/speed-page/compact.html' if compact else 'data/speed-page/index.html')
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
    pts = sorted(points.values(), key=lambda p: p['order'])
    fx, ss = fixed(), sessions()
    if compact:
        data = compact_data(pts, fx, ss)
        template = 'scripts/speed_page_compact.html'
    else:
        data = {'points': pts, 'prefill': PREFILL,
                'heldout': sorted({n for p in pts for n in p['heldout']}), 'fixed': fx, 'sessions': ss}
        for p in data['points']:
            del p['order']
        template = 'scripts/speed_page.html'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    page = open(os.path.join(ROOT, template)).read()
    assert page.count('/*DATA*/null') == 1
    open(out, 'w').write(page.replace('/*DATA*/null', json.dumps(data, ensure_ascii=False).replace('</', '<\\/')))
    n_pre, n_dec = sum(1 for p in pts if p['prefill']), sum(1 for p in pts if p['heldout'])
    print(f'{out} written: {len(pts)} commits ({n_pre} with the prompt\'s speed, {n_dec} with generation\'s)')


if __name__ == '__main__':
    main()
