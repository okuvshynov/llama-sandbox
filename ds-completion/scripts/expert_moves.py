#!/usr/bin/env python3
"""The page of an experts' log (ds-completion --log-experts FILE; docs/experts.md, "The log").

  scripts/expert_moves.py LOG [--out FILE] [--title TEXT]     default data/expert-moves/index.html

Writes one HTML file with the log's events in it (scripts/expert_moves.html is the page, this
script puts the data in): the loads over time by kind, and each die's slots at the moment the
slider is on. The file opens from disk; it is also what can be published as an artifact.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WHAT = {'place': 0, 'out': 1, 'load': 2, 'done': 3, 'in': 4}
WHY = {'': 0, 'prompt': 1, 'swap': 2, 'back': 3, 'lend': 4, 'layer-done': 5, 'moved': 6, 'home': 7, 'adopt': 8}


def main():
    args = sys.argv[1:]
    if not args or args[0].startswith('-'):
        sys.exit(__doc__)
    out = args[args.index('--out') + 1] if '--out' in args else os.path.join(ROOT, 'data/expert-moves/index.html')
    title = args[args.index('--title') + 1] if '--title' in args else os.path.basename(args[0])
    pools, events, marks = [], [], []
    for n, line in enumerate(open(args[0]), 1):
        f = line.rstrip('\n').split('\t')
        if len(f) != 7:
            sys.exit(f'{args[0]}:{n}: 7 tab-separated fields expected, {len(f)} found')
        ms, what, die, slot, layer, expert, why = float(f[0]), f[1], int(f[2]), int(f[3]), int(f[4]), int(f[5]), f[6]
        if what == 'pool':  # die, its slots, the device, the draft's slots among them
            pools.append({'die': die, 'slots': slot, 'dev': layer, 'draft': expert, 'home': why == 'home'})
        elif what == 'mark':
            marks.append([round(ms, 1), why, layer, expert])
        elif what in WHAT and why in WHY:
            events.append([round(ms, 1), WHAT[what], die, slot, layer, expert, WHY[why]])
        else:
            sys.exit(f'{args[0]}:{n}: unknown event {what!r} {why!r}')
    if not pools or not events:
        sys.exit(f'{args[0]}: no pools or no events: not an experts\' log')
    events.sort(key=lambda e: e[0])  # (the loaders' threads write their own times: nearly in order)
    data = json.dumps({'title': title, 'pools': pools, 'events': events, 'marks': marks}, separators=(',', ':'))
    page = open(os.path.join(ROOT, 'scripts/expert_moves.html')).read()
    if page.count('/*DATA*/null') != 1:
        sys.exit('scripts/expert_moves.html: the place of the data is not there once')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, 'w').write(page.replace('/*DATA*/null', data))
    print(f'{out} written: {len(events)} events, {len(marks)} marks, {len(pools)} dies')


if __name__ == '__main__':
    main()
