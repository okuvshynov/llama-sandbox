#!/usr/bin/env python3
"""Tokenizing as a share of a session's time, before and after step 395: share.py REPLAY

REPLAY: replay.jsonl of a whole run of tests/session_check.py. For each request of the logged
session bin/ds-tokenize (no GPU) reads the whole text, and the text after the context the engine holds (the prompt before and its reply), the
median of 3, with writing and reading the ids. The vocabulary is loaded before the first. The engine's seconds do not have the tokenizing, so
the total is the three added.
"""
import json
import os
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../tests'))
import engine  # noqa: E402
import session_check as sc  # noqa: E402

os.chdir(engine.ROOT)
T = {r['request']: (r['prompt_tokens'], r['prompt_tokens'] - r['kept'], r['prompt_s'], r['gen_s']) for r in map(json.loads, open(sys.argv[1]))}
p = subprocess.Popen(['bin/ds-tokenize', '-m', engine.M], stdin=subprocess.PIPE, stdout=subprocess.PIPE)


def ask(text, spans, held=None):
    s, h = spans.encode(), b'' if held is None else ' '.join(held).encode()
    q = b'bytes=%d spans=%d' % (len(text), len(s)) + (b'' if held is None else b' after=%d edge=1' % len(h)) + b'\n' + text + s + h
    t = time.monotonic()
    p.stdin.write(q)
    p.stdin.flush()
    a = p.stdout.readline().decode().strip()
    return a, time.monotonic() - t


ask(b'x', '')
rows, before = [], None
for w, prompt, spans, reply in sc.requests():
    text = prompt.encode()
    whole = [ask(text, spans) for _ in range(3)]
    ids = whole[0][0].split()
    t0 = statistics.median(t for _, t in whole)
    t1 = t0
    if before is not None:
        at = len(before)
        inside = ' '.join(x for x in spans.split() if int(x.split('-')[1]) <= at)
        held = ask(before, inside)[0].split()
        after = [ask(text, spans, held) for _ in range(3)]
        if not text.startswith(before) or after[0][0] == 'no':
            sys.exit(f'request {w["request"]}: does not go on at an edge')
        t1 = statistics.median(t for _, t in after)
    before = text + reply.encode()
    if w['request'] in T:
        rows.append((w['request'], *T[w['request']], t0, t1))
print(f'{len(rows)} requests')
print('%-34s %4s %9s %9s | %8s %7s %8s | %8s %7s %8s' % ('context', 'n', 'prompts s', 'replies s', 'before s', '% all', '% prompt', 'after s', '% all', '% prompt'))


def line(name, r):
    P, G, a, b = (sum(x[i] for x in r) for i in (3, 4, 5, 6))
    print('%-34s %4d %9.1f %9.1f | %8.2f %6.2f%% %7.2f%% | %8.2f %6.2f%% %7.2f%%' % (name, len(r), P, G, a, 100 * a / (P + G + a), 100 * a / (P + a), b, 100 * b / (P + G + b), 100 * b / (P + b)))


for lo, hi in ((0, 60), (60, 120), (120, 190), (190, 230), (230, 999)):
    r = [x for x in rows if lo * 1000 <= x[1] < hi * 1000]
    if r:
        line(f'{lo}k-{hi}k' if hi < 999 else f'{lo}k-', r)
line('all', rows)
line('of them: under 700 new tokens', [x for x in rows if x[2] < 700])
print('\nthe requests where tokenizing was the largest part of the wait for the first token')
for x in sorted(rows, key=lambda x: -x[5] / (x[3] + x[5]))[:6]:
    print('request %2d: context %6d, %5d new, prompt %5.1f s; tokenizing %.2f -> %.2f s: %4.1f%% -> %4.1f%% of the wait' % (x[0], x[1], x[2], x[3], x[5], x[6], 100 * x[5] / (x[3] + x[5]), 100 * x[6] / (x[3] + x[6])))
