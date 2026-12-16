#!/usr/bin/env python3
"""Where an attempt's time went, turn by turn (scripts/attempt.sh, docs/attempts.md).

    scripts/attempt_times.py data/attempts/<attempt> [--row]

Two records are joined. pi's events (events.jsonl) have each reply's tokens and how long its
request took as pi saw it, and each tool call's time. The server's counters, read twice a
second while pi worked (requests.jsonl, scripts/attempt_metrics.py), have each request's own
numbers: the prompt's tokens that ran and that the context already had, the seconds of the
prompt and of the generation. A request is a turn's when it generated the tokens pi counted for
that reply, in order.

A row: the turn, the prompt's tokens (run + kept), those that ran, the prompt's seconds, the
reply's tokens and seconds, the tools' seconds. "LOST" marks a turn whose prompt had fewer of
its tokens in the context than the prompt before it had in all: the context was not continued
(step 343 was one cause). A turn without its request shows the tokens pi counted as new.

Then the totals, and three things checked, each said when it does not hold: every turn has its
request; no line of the counters is several requests; the parts add up to the wall time.
--row: one tab-separated line of the totals instead, for a table of attempts.
"""
import json
import os
import sys


def main():
    args = [a for a in sys.argv[1:] if a != '--row']
    if len(args) != 1:
        sys.exit(__doc__)
    d = args[0].rstrip('/')
    ev = [json.loads(l) for l in open(d + '/events.jsonl', encoding='utf-8') if l.strip()]
    turns = []
    for e in ev:
        if e['type'] == 'message_end' and e['message']['role'] == 'assistant':
            m = e['message']
            turns.append({'out': m['usage']['output'], 'in': m['usage']['input'], 'pi_s': m.get('durationMs', 0) / 1000, 'tools': 0, 'tool_s': 0.0, 'req': None})
        elif e['type'] == 'tool_execution_end' and turns:
            turns[-1]['tools'] += 1
            turns[-1]['tool_s'] += e.get('durationMs', 0) / 1000
    path = d + '/requests.jsonl'
    lines = [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()] if os.path.exists(path) else []
    reqs = [r for r in lines if 'requests' in r]
    notes = []
    if not os.path.exists(path):
        notes.append('no requests.jsonl: the counters were not read during this attempt')
    if any('error' in r for r in lines):
        notes.append(f'{sum("error" in r for r in lines)} reads of the counters failed (the network): a request that ended meanwhile is in the next line')
    several = [r for r in reqs if r['requests'] != 1]
    if several:
        notes.append(f'{len(several)} lines of the counters are several requests: someone else used the server, or reads failed')
    k = 0  # each turn takes the next request that generated its reply's tokens
    for t in turns:
        j = next((j for j in range(k, len(reqs)) if reqs[j]['requests'] == 1 and int(reqs[j]['generated']) == t['out']), None)
        if j is not None:
            t['req'], k = reqs[j], j + 1
    missing = sum(t['req'] is None for t in turns)
    if missing:
        notes.append(f'{missing} of {len(turns)} turns have no request in the counters: their rows have pi\'s time only')
    info = open(d + '/info.txt', encoding='utf-8').read()
    wall = next((float(l.split('after')[1].split()[0]) for l in info.split('\n') if l.startswith('pi ended')), 0.0)
    tot = {k: 0.0 for k in ('run', 'kept', 'prompt_s', 'generated', 'generation_s', 'wait_s', 'tool_s', 'pi_only_s', 'lost_s')}
    rows, lost, prev = [], 0, None
    for i, t in enumerate(turns):
        r = t['req']
        tot['tool_s'] += t['tool_s']
        if r is None:
            tot['pi_only_s'] += t['pi_s']
            rows.append(f'{i + 1:4d} {t["in"]:8d} {"":>7s} {"":>8s} {t["out"]:6d} {"":>8s} {t["tool_s"]:6.0f}   (pi: {t["pi_s"]:.0f} s for the request)')
            prev = None
            continue
        for key in ('run', 'kept', 'prompt_s', 'generated', 'generation_s', 'wait_s'):
            tot[key] += r[key]
        # a prompt that goes on from the context has at least the last prompt's tokens in it
        is_lost = prev is not None and r['kept'] < prev
        lost += is_lost
        tot['lost_s'] += r['prompt_s'] if is_lost else 0
        rows.append(f'{i + 1:4d} {int(r["run"] + r["kept"]):8d} {int(r["run"]):7d} {r["prompt_s"]:8.1f} {t["out"]:6d} {r["generation_s"]:8.1f} {t["tool_s"]:6.0f}'
                    + ('   LOST: the context was not continued' if is_lost else ''))
        prev = r['run'] + r['kept']
    parts = tot['prompt_s'] + tot['generation_s'] + tot['wait_s'] + tot['tool_s'] + tot['pi_only_s']
    if wall and abs(parts - wall) > max(30, 0.03 * wall):
        notes.append(f'the parts add up to {parts:.0f} s of the {wall:.0f} s: {wall - parts:+.0f} s are not accounted for')
    if '--row' in sys.argv:
        print('\t'.join(str(x) for x in (os.path.basename(d), len(turns), f'{wall:.0f}', f'{tot["prompt_s"]:.0f}', int(tot['run']), int(tot['kept']), f'{tot["generation_s"]:.0f}',
                                          int(tot['generated']), f'{tot["tool_s"]:.0f}', f'{tot["wait_s"]:.0f}', lost, f'{tot["lost_s"]:.0f}', missing)))
        return 0
    print(f'# {d}: {len(turns)} turns, {wall:.0f} s')
    print('turn   prompt     ran prompt_s  reply reply_s tool_s')
    print('\n'.join(rows))
    pct = lambda x: f'{100 * x / wall:.0f}%' if wall else '-'
    rate = lambda n, s: f'{n / s:.0f} tokens/s' if s else '-'
    print(f'the prompt      {tot["prompt_s"]:7.0f} s  {pct(tot["prompt_s"]):>4s}   {int(tot["run"])} tokens ran ({rate(tot["run"], tot["prompt_s"])}), {int(tot["kept"])} were in the context')
    print(f'the replies     {tot["generation_s"]:7.0f} s  {pct(tot["generation_s"]):>4s}   {int(tot["generated"])} tokens ({rate(tot["generated"], tot["generation_s"])})')
    print(f'the tools       {tot["tool_s"]:7.0f} s  {pct(tot["tool_s"]):>4s}   {sum(t["tools"] for t in turns)} calls')
    print(f'the queue       {tot["wait_s"]:7.0f} s  {pct(tot["wait_s"]):>4s}')
    if tot['pi_only_s']:
        print(f'not split       {tot["pi_only_s"]:7.0f} s  {pct(tot["pi_only_s"]):>4s}   requests without counters (prompt and reply together)')
    if lost:
        print(f'{lost} turn{"s" if lost > 1 else ""} did not continue the context: {tot["lost_s"]:.0f} s of the prompt\'s time')
    for n in notes:
        print('NOTE  ' + n)
    return 0


if __name__ == '__main__':
    sys.exit(main())
