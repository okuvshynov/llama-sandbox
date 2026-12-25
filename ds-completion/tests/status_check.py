#!/usr/bin/env python3
"""tests/status_check.py: the documents' speeds are the stored ones.

1. The speeds in README.md's status are the speed check's baselines. The status is the one
   place the documents give today's speeds (the others link to it); the baselines are what
   `scripts/check.py speed` compares a run with.
2. docs/timing.md's table of a step, prompt by prompt, is results/timing/step.txt's, and the
   runs behind step.txt are within 2% of the baseline on the mean.

So `speed --store` cannot move a baseline and leave the status or the timing page behind.

Usage: tests/status_check.py        (from ds-completion/; no model, no GPU)
"""
import os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def baseline(name):
    rows = [l.split() for l in open(os.path.join(ROOT, 'tests/data/speed', name)) if l.strip() and not l.startswith('#')]
    return {k: float(v) for k, v in rows}


def main():
    status = open(os.path.join(ROOT, 'README.md')).read()
    status = status[status.index('## Status'):status.index('## The product and the tools')]
    status = ' '.join(status.split())  # one line: a number may stand on either side of a line break
    gen, pre = baseline('baseline.tsv'), baseline('prefill.tsv')
    mean = sum(gen.values()) / len(gen)
    want = [
        ('the held-out mean and range', r'\*\*generation\*\*, the fastest settings \| \*\*([0-9.]+)\*\* mean \(([0-9]+)-([0-9]+)\)',
         (f'{mean:.1f}', f'{min(gen.values()):.0f}', f'{max(gen.values()):.0f}'), 'tests/data/speed/baseline.tsv'),
        ('the prompt with --prefill-load at 1,989, 6,106 and 30,504 tokens', r'\*\*([0-9]+)\*\* at 1,989 tokens, \*\*([0-9]+)\*\* at 6,106, \*\*([0-9]+)\*\* at 30,504',
         (f'{pre["p6000"]:.0f}', f'{pre["p20000"]:.0f}', f'{pre.get("p30k", 0):.0f}'), 'tests/data/speed/prefill.tsv'),
    ]
    failed = 0
    for what, pattern, expected, source in want:
        m = re.search(pattern, status)
        if not m:
            print(f'FAILED: README.md\'s status has no text for {what} (pattern: {pattern})')
            failed += 1
        elif m.groups() != expected:
            print(f'FAILED: {what}: README.md\'s status says {" / ".join(m.groups())}, {source} gives {" / ".join(expected)}')
            failed += 1
        else:
            print(f'ok: {what}: {" / ".join(expected)} ({source})')
    if failed:
        print('The status in README.md is the one place for these numbers: change it there.')

    # docs/timing.md's tables of a step are results/timing/step.txt's, and those runs are of today's speed
    names = list(gen)
    step = {}
    for l in open(os.path.join(ROOT, 'results/timing/step.txt')):
        w = l.split()
        if len(w) >= 7 and w[0] in names and w[0] not in step:
            step[w[0]] = (w[2], w[3], w[4], w[5], f'{float(w[6]):.1f}')  # tokens per step, draft, verify, step, t/s
    timing = open(os.path.join(ROOT, 'docs/timing.md')).read()
    stale = 0
    for name in names:
        m = re.search(r'^\|[^|\n]*\(' + re.escape(name) + r'\)[^|\n]*\| ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \|$', timing, re.M)
        if name not in step or not m or m.groups() != step[name]:
            print(f'FAILED: docs/timing.md\'s row of {name} is {" / ".join(m.groups()) if m else "missing"}, results/timing/step.txt gives {" / ".join(step.get(name, ("nothing",)))}')
            stale += 1
    if not stale:
        print('ok: docs/timing.md\'s table of a step, prompt by prompt, is results/timing/step.txt\'s')
    if len(step) == len(names):
        runs = sum(float(v[4]) for v in step.values()) / len(step)
        if abs(runs / mean - 1) > 0.02:
            print(f'FAILED: the runs behind docs/timing.md gave {runs:.1f} t/s on the mean, the baseline is {mean:.1f}: more than 2% apart. '
                  'Run results/timing/run.sh and results/timing/step.py again and bring docs/timing.md\'s tables to step.txt')
            stale += 1
        else:
            print(f'ok: the runs behind docs/timing.md ({runs:.1f} t/s on the mean) are within 2% of the baseline ({mean:.1f})')
    return 1 if failed or stale else 0


if __name__ == '__main__':
    sys.exit(main())
