#!/usr/bin/env python3
"""An experts' log (ds-completion --log-experts FILE) against the rules of docs/experts.md.

  tests/expert_log_check.py LOG

Replays the log and fails at the first line that breaks one of these:
  - a pair enters the table only at a slot whose bytes are that pair's (the placement's, or a
    finished load's), and is in the table at one slot at most;
  - a load is queued into a slot only when no pair is in the table there;
  - a load finishes only where one was queued.
By hand: it needs a log. docs/testing.md has the row.
"""
import sys


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    ev = []
    for n, line in enumerate(open(sys.argv[1]), 1):
        f = line.rstrip('\n').split('\t')
        if len(f) != 7 or not line.endswith('\n'):  # (a run that ended early leaves a cut line)
            print(f'{sys.argv[1]}:{n}: not a whole line, the rest is left out')
            break
        if f[1] in ('mark', 'pool'):
            continue
        ev.append((float(f[0]), n, f[1], (int(f[2]), int(f[3])), (int(f[4]), int(f[5])), f[6]))
    ev.sort()  # (the loaders' threads write their own times)
    held, pending, at, table = {}, {}, {}, {}  # slot -> its bytes' pair; slot -> the pair being loaded; pair -> slot; slot -> pair
    counts = {}

    def fail(n, why):
        sys.exit(f'FAIL {sys.argv[1]}:{n}: {why}')

    for _, n, what, slot, pair, why in ev:
        counts[what, why] = counts.get((what, why), 0) + 1
        if what == 'place':
            held[slot] = pair
        if what in ('place', 'in'):
            if held.get(slot) != pair:
                fail(n, f'{pair} enters the table at {slot}, whose bytes are {held.get(slot)}')
            if slot in pending:
                fail(n, f'{pair} enters the table at {slot} while a load into it is not finished')
            if why == 'adopt':
                if at.get(pair) != slot:
                    fail(n, f'{pair} is adopted at {slot} and is not in the table there')
                continue
            if pair in at:
                fail(n, f'{pair} enters the table at {slot} and is in it at {at[pair]}')
            if slot in table:
                fail(n, f'{pair} enters the table at {slot}, where {table[slot]} is')
            at[pair], table[slot] = slot, pair
        elif what == 'out':
            if at.get(pair) != slot:
                fail(n, f'{pair} leaves the table at {slot} and is not there (it is at {at.get(pair)})')
            del at[pair], table[slot]
        elif what == 'load':
            if slot in table:
                fail(n, f'a load of {pair} into {slot} while {table[slot]} is in the table there')
            if slot in pending:
                fail(n, f'a load of {pair} into {slot} while the load of {pending[slot]} is not finished')
            held.pop(slot, None)
            pending[slot] = pair
        elif what == 'done':
            if pending.get(slot) != pair:
                fail(n, f'the load of {pair} into {slot} finishes, and {pending.get(slot)} was queued')
            del pending[slot]
            held[slot] = pair
        else:
            fail(n, f'unknown event {what}')
    print(f'ok: {len(ev)} events; {len(at)} pairs in the table at the end, {len(pending)} loads not finished')
    for (what, why), c in sorted(counts.items()):
        print(f'  {c:7d}  {what} {why}')


if __name__ == '__main__':
    main()
