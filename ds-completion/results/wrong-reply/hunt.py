#!/usr/bin/env python3
"""Issue 284: does the wrong reply come again? Requests 1-6 of the logged session, as in the run that had it
(tests/session_check.py --last 12 -- --log-experts FILE, 2027-01-01), in a new engine each round.

  results/wrong-reply/hunt.py DIR [ROUNDS]      from ds-completion/; ~3.5 min a round, all the GPUs

A round's requests follow each other without a rest, as then; before a round the dies cool below 50 C. Every token's logits are
compared with the correct run's (tests/session_check.py). temps.tsv: each second, per die the junction and memory temperature and the clock level.
A die at 99 C: the request is cancelled and the hunt ends (past 100 C the clock falls, until a reboot if it lasts).
At a wrong reply, on that engine: a short request that goes on from the context it left, the same from an empty context (other
logits: that context was wrong), and the wrong request again from an empty one. Then the hunt ends. DIR is private: not in git.
"""
import glob
import json
import os
import signal
import sys
import threading
import time

sys.path.insert(0, 'tests')
import engine as eng  # noqa: E402
import session_check as sc  # noqa: E402
import token_diff  # noqa: E402

CARDS = range(4)
now = {'t': [0] * 4, 'hot': False}


def sensor(c, n):
    return int(open(glob.glob(f'/sys/class/drm/card{c}/device/hwmon/hwmon*/temp{n}_input')[0]).read()) // 1000


def watch(path, state):
    with open(path, 'a') as f:
        while not state['end']:
            j, m = [sensor(c, 2) for c in CARDS], [sensor(c, 3) for c in CARDS]
            now['t'] = j
            f.write('\t'.join([f'{time.time():.1f}', state['what'], *map(str, j), *map(str, m), sc.sclk()]) + '\n')
            f.flush()
            if max(j) >= 99 and state['eng'] and not now['hot']:
                now['hot'] = True
                state['eng'].p.send_signal(signal.SIGUSR1)
            time.sleep(1)


def main():
    out, rounds = os.path.abspath(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 10
    os.makedirs(out, exist_ok=True)
    reqs, want = [r for r in sc.requests() if r[0]['request'] <= 6], sc.stored_tokens()
    state = {'end': False, 'what': 'start', 'eng': None}
    threading.Thread(target=watch, args=(out + '/temps.tsv', state), daemon=True).start()
    say = lambda *a: print(time.strftime('%T'), *a, flush=True)  # noqa: E731
    for k in range(1, rounds + 1):
        state['what'] = f'rest {k}'
        time.sleep(2)
        while max(now['t']) >= 50:
            time.sleep(1)
        d = f'{out}/round-{k:02d}'
        os.makedirs(d, exist_ok=True)
        log = d + '/tokens.tsv'
        eng.CONFIGS['hunt'] = eng.CONFIGS['full'] + ['--prefill-load', '--max-ctx', '262144', '--token-log', log, '--log-experts', d + '/moves.log']
        state['what'] = f'load {k}'
        e = eng.Engine('hunt', d + '/engine.txt')
        if not e.ready:
            say('FAILED: the engine did not start', d)
            return 1
        state['eng'] = e
        say(f'round {k}: ready in {e.load_s:.0f} s')
        ask = lambda w, prompt, spans, more='', n=None: e.request(f'gen n={n or w["n"]} temp={w["temp"]!r} top_p={w["top_p"]!r} seed={w["seed"]}{more}', prompt, spans)  # noqa: E731
        tokens, peak = 0, 0
        for w, prompt, spans, _ in reqs:
            state['what'] = f'round {k} request {w["request"]}'
            t0 = time.time()
            a = ask(w, prompt, spans)
            peak = max([peak] + [max(map(int, l.split('\t')[2:6])) for l in open(out + '/temps.tsv') if float(l.split('\t')[0]) >= t0])
            if now['hot'] or a is None:
                say(f'ENDED: request {w["request"]}: ' + ('a die at 99 C, cancelled' if now['hot'] else 'no reply: ' + e.said), now['t'], sc.sclk())
                e.close()
                return 1
            other = sc.difference(want, log)
            if other is None and len(a.ids) == w['generated']:
                tokens += len(a.ids)
                continue
            say(f'WRONG: round {k} request {w["request"]}: {len(a.ids)} tokens, logged {w["generated"]}; {other}\n  dies {now["t"]} C, sclk {sc.sclk()}')
            text = a.text.decode('utf-8', 'replace')
            json.dump({'ids': a.ids, 'text': text}, open(d + f'/reply-{w["request"]}.json', 'w'))
            on = ask(w, prompt + text + '\nSo', spans, n=40)
            empty = ask(w, prompt + text + '\nSo', spans, ' keep=0', n=40)
            if on and empty:
                (_, k1, t1), (_, k2, t2) = token_diff.read(log)[-2:]
                x = token_diff.first_difference(t1, t2)
                say(f'  on from its context ({on.end["kept"]} kept) against an empty one:', 'not the same prompt tokens, says nothing' if k1 != k2 else
                    'the same logits: the context is right now' if x is None else f'other {x[1]} from token {x[0]}: THE CONTEXT IS WRONG')
            ask(w, prompt, spans, ' keep=0')
            say('  the request again from an empty context:', sc.difference(want, log) or 'right')
            e.close()
            return 2
        state['eng'] = None
        rc = e.close()
        say(f'round {k}: 6 of 6 right, {tokens} tokens; hottest {peak} C; sclk {sc.sclk()}; exit code {rc}')
        if sc.sclk() != sc.CLOCK:
            say('ENDED: the clocks fell')
            return 1
    say(f'{rounds} rounds, no wrong reply')
    state['end'] = True
    return 0


if __name__ == '__main__':
    sys.exit(main())
