#!/usr/bin/env python3
"""The experts' moves around long prompts, one of them cancelled (issue #221): every slot of the GPUs in use, no expert in two.

  tests/moves_check.py [OUT_DIR]      (default: data/moves-check)

One engine with the fastest settings and --log-experts takes a long prompt that is cancelled
(SIGUSR1) after 6 s; seven times a short one and the long one cancelled after 1.5 s, since loads that a
reply leaves under way end while the prompt's first layers run, at another point each time; and the
long one to its end with a reply. Then the log is
replayed against the table's rules (tests/expert_log_check.py: among them, that a pair is in the
table at one slot at most), and at its end every slot must hold a pair of the table or have a load
queued. About 105 s, 50 of them the start.
"""
import os
import signal
import subprocess
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine


def slots_without_expert(log):
    """-> the number of slots, and those that at the log's end hold no pair of the table and have no load queued"""
    slots, used = set(), set()
    with open(log) as f:
        for line in f:
            f7 = line.rstrip('\n').split('\t')
            if len(f7) != 7 or f7[1] in ('mark', 'pool'):
                continue
            slot = (f7[2], f7[3])
            slots.add(slot)
            if f7[1] == 'out':
                used.discard(slot)
            else:
                used.add(slot)
    return len(slots), slots - used


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(engine.ROOT, 'data/moves-check')
    os.makedirs(out, exist_ok=True)
    log = os.path.join(out, 'moves.log')
    # many loads under way when a prompt begins: 4,000 a second, not 800, and a new plan every 2 tokens
    engine.CONFIGS['moves'] = engine.CONFIGS['full'] + ['--cache-loads', '4000', '--cache-period', '2', '--prefill-load', '--log-experts', log]
    with open(os.path.join(engine.ROOT, 'results/prefill/1201/runs/p20000.txt'), encoding='utf-8') as f:
        long_text = f.read()
    shorts = [engine.render(mode, text) for mode, _, text in engine.heldout().values()]
    eng = engine.Engine('moves', os.path.join(out, 'engine.err'))
    bad = 0
    long_one = ('a long prompt', long_text, 60, 0)
    todo = [('a long prompt, cancelled', long_text, 40, 6)]
    for text in shorts[:-1]:  # another text each time: a repeated one leaves the cache nothing to load
        todo += [('a short one', text, 24, 0), ('a long prompt, cancelled', long_text, 40, 1.5)]
    for name, text, n, cancel in todo + [('a short one', shorts[-1], 24, 0), long_one]:
        if cancel:
            threading.Timer(cancel, lambda: eng.p.send_signal(signal.SIGUSR1)).start()
        r = eng.request(f'gen n={n} keep=0', text)
        if r is None:
            sys.exit(f'FAIL {name}: no reply ({eng.said}); {out}/engine.err')
        ok = (r.end['stop'] == 'cancel') == bool(cancel)
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {r.prompt['tokens']} tokens, stop={r.end['stop']}", flush=True)
    rc = eng.close()
    bad += rc != 0
    if subprocess.run([sys.executable, os.path.join(engine.ROOT, 'tests/expert_log_check.py'), log]).returncode:
        bad += 1
    n_slots, empty = slots_without_expert(log)
    print(f"{'FAIL' if empty else 'ok  '} {n_slots} slots, {len(empty)} without an expert or a load", flush=True)
    sys.exit(1 if bad or empty else 0)


if __name__ == '__main__':
    main()
