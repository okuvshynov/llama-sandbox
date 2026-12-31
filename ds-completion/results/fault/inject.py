#!/usr/bin/env python3
"""One bit turned in the engine's GPU memory during a reply: do the token record and the session check's verdict find it? (step 401, issue 284)

  python3 results/fault/inject.py OUT ['FAULT' ...]        the engine: bin-fault/ds-completion (README.txt says how it is built)

Per fault, on one engine: request 1 of tests/session_check.py's session from an empty context, the fault at its reply's token 40; request 2, which goes
on from that context; request 1 again from an empty context: what the session check does after a wrong reply. Its functions judge. Then the fault is undone.
A FAULT is a line of src/rt_fault.cpp without the position: 'expert L N BIT' and so on; 'none': a control. OUT/rows.tsv has no text of the session.
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../tests'))
import engine as eng  # noqa: E402
import session_check as sc  # noqa: E402
import token_diff  # noqa: E402

TOKEN = 40
FAULTS = ['none', 'expert 10 0 31', 'expert 10 100 31', 'scale 10 0 0', 'window 10 5 22', 'window 10 5 0', 'comp 2 100 22', 'comp 20 100 22', 'stream 5 7 22', 'stream 5 7 0']


def main():
    out = os.path.abspath(sys.argv[1])
    faults = sys.argv[2:] or FAULTS
    os.makedirs(out, exist_ok=True)
    os.chdir(eng.ROOT)
    order, log = out + '/fault', out + '/tokens.tsv'
    os.environ['DS_FAULT'] = order
    eng.CONFIGS['fault'] = ['bin-fault/ds-completion'] + eng.CONFIGS['full'][1:] + ['--prefill-load', '--max-ctx', '262144', '--token-log', log]
    want = sc.stored_tokens()
    reqs = sc.requests()[:2]
    e = eng.Engine('fault', out + '/engine.txt')
    rows = open(out + '/rows.tsv', 'w')

    def command(line):
        with open(order + '.new', 'w') as f:
            f.write(line + '\n')
        os.rename(order + '.new', order)

    def run(k, keep):
        """request k -> (its first token with other logits or None, how many such tokens while the texts are the same, the reply is the logged one, kept)"""
        w, prompt, spans, _ = reqs[k]
        a = e.request(f'gen n={w["n"]} temp={w["temp"]!r} top_p={w["top_p"]!r} seed={w["seed"]} keep={keep}', prompt, spans)
        if a is None:
            sys.exit(f'no reply: {e.said}')
        _, key, now = token_diff.read(log)[-1]
        d = token_diff.first_difference(want[key], now)
        n = 0
        for x, y in zip(want[key], now):
            n += x.hash != y.hash
            if x.id != y.id:
                break
        return d and d[0], n, sc.sha(a.text.decode('utf-8', 'replace')) == w['reply'], int(a.end['kept'])

    said = lambda at: [l[2:] for l in e.own_lines(at).splitlines() if l.startswith('# fault')]
    show = lambda r: 'right' if r[0] is None else f'other logits from token {r[0]} on ({r[1]} tokens; {"the logged reply" if r[2] else "ANOTHER REPLY"})'
    for fault in faults:
        t, at = time.time(), e.own_lines_end()
        if fault != 'none':
            command(f'{reqs[0][0]["prompt_tokens"] + TOKEN} {fault}')
        one, two, again = run(0, 0), run(1, 1), run(0, 0)
        verdict = 'no difference' if one[0] is None else sc.meaning(again[0] is None, {'kept': two[3], 'same': two[0] is None and two[2]})
        rows.write('\t'.join(map(str, [fault, *one[:3], *two, *again[:3], verdict])) + '\n')
        rows.flush()
        print(f'{fault}   ({time.time() - t:.0f} s)', *said(at), f'request 1: {show(one)}', f'request 2, {two[3]} tokens kept: {show(two)}', f'request 1 again: {show(again)}',
              f'so: {verdict}', sep='\n    ', flush=True)
        if fault != 'none':
            at = e.own_lines_end()
            command('0 undo')
            e.request('gen n=4', eng.render('chat', 'Hi'))
            print('   ', *said(at), flush=True)
    print('the engine\'s exit code', e.close())


if __name__ == '__main__':
    main()
