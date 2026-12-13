#!/usr/bin/env python3
"""tests/status_check.py: the speeds in README.md's status are the speed check's baselines.

The status is the one place the documents give today's speeds (the others link to it); the
baselines are what `scripts/check.py speed` compares a run with. This check fails when the two
differ, so `speed --store` cannot move a baseline and leave the status behind.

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
        ('the held-out mean and range', r'\*\*Speed:\*\* ([0-9.]+) t/s mean \(([0-9]+)-([0-9]+)\)',
         (f'{mean:.1f}', f'{min(gen.values()):.0f}', f'{max(gen.values()):.0f}'), 'tests/data/speed/baseline.tsv'),
        ('the prompt with --prefill-load at 1,989 and 6,106 tokens', r'([0-9]+) t/s with `--canon` at 1,989 tokens and ([0-9]+) at 6,106',
         (f'{pre["p6000"]:.0f}', f'{pre["p20000"]:.0f}'), 'tests/data/speed/prefill.tsv'),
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
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
