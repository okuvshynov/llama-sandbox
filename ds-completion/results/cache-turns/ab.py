#!/usr/bin/env python3
"""Step 420: a conversation's replies with the cache's window from the replies before, in the engine: requests 1 to 12 of the
logged session, an engine a run, the policies in turn.

  results/cache-turns/ab.py DIR POLICY [POLICY ...]      from ds-completion/; e.g. data/turns-ab 0 1 2 2 1 0; ~7 min a run
  results/cache-turns/ab.py read DIR

POLICY: 0: the prompt's last 256 tokens, as before (DS_CACHE_PROMPT); 2: the replies before, from the prompt's start, as it is now.
The runs of ab.txt were made by the engine of policies.patch, which also had 1: the replies before, from the prompt's end (DS_CACHE_REPLIES).
Every token's logits are compared with the correct run's. Before each request the dies cool below 62 C; at 99 C the request is
cancelled and the run ends. DIR is private (not in git): <n>-<policy>.jsonl has the seconds, .err the engine's lines.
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

LAST = 12


def hottest():
    return max(int(open(f).read()) for f in glob.glob('/sys/class/drm/card[0-3]/device/hwmon/hwmon*/temp2_input')) // 1000


def run(out, n, policy, reqs, want):
    os.environ['DS_CACHE_REPLIES'] = policy  # policies.patch's
    os.environ.pop('DS_CACHE_PROMPT', None)
    if policy == '0':
        os.environ['DS_CACHE_PROMPT'] = '1'
    base = f'{out}/{n}-{policy}'
    while hottest() >= 50:
        time.sleep(1)
    eng.CONFIGS['ab'] = eng.CONFIGS['full'] + ['--prefill-load', '--max-ctx', '262144', '--token-log', base + '.tokens.tsv']
    if os.path.exists(base + '.tokens.tsv'):
        os.remove(base + '.tokens.tsv')
    e = eng.Engine('ab', base + '.err')
    hot, peak = [], [0]

    def guard():
        while e.alive():
            peak[0] = max(peak[0], hottest())
            if hottest() >= 99 and not hot:
                hot.append(1)
                e.p.send_signal(signal.SIGUSR1)
            time.sleep(.5)
    threading.Thread(target=guard, daemon=True).start()
    wrong = 0
    with open(base + '.jsonl', 'w') as f:
        for w, prompt, spans, _ in reqs:
            while hottest() >= 62:
                time.sleep(.5)
            a = e.request(f'gen n={w["n"]} temp={w["temp"]!r} top_p={w["top_p"]!r} seed={w["seed"]}', prompt, spans)
            if a is None or hot:
                print('ENDED:', e.said, 'hot' if hot else '', flush=True)
                break
            other = sc.difference(want, base + '.tokens.tsv')
            if other or len(a.ids) != w['generated']:
                wrong += 1
                print(f'WRONG: request {w["request"]}: {len(a.ids)} tokens for {w["generated"]}; {other}', flush=True)
            f.write(json.dumps({'request': w['request'], 'kept': int(a.end['kept']), 'prompt': int(a.end['prompt_tokens']), 'tokens': len(a.ids),
                                'prompt_s': float(a.end['prompt_s']), 'gen_s': float(a.end['gen_s'])}) + '\n')
            f.flush()
    rc = e.close()
    print(f'{time.strftime("%T")} run {n}, policy {policy}: {wrong} wrong of {len(reqs)}; hottest {peak[0]} C; sclk {sc.sclk()}; exit code {rc}', flush=True)
    return not wrong and not hot and sc.sclk() == sc.CLOCK


def read(out):
    runs = {}
    for p in sorted(glob.glob(out + '/*.jsonl'), key=lambda p: int(os.path.basename(p).split('-')[0])):
        runs.setdefault(p[:-6].rsplit('-', 1)[1], []).append({r['request']: r for r in map(json.loads, open(p))})
    base = runs['0']
    ids = sorted(base[0])
    for what, name in (('gen_s', 'replies'), ('prompt_s', 'prompts')):
        print(f'{name}, s: the mean of a policy\'s runs; % faster than policy 0; the spread of its runs, %')
        print('request  new tokens  reply ' + ''.join(f'| policy {p} ({len(r)} runs)     ' for p, r in runs.items()))
        gain = {p: [] for p in runs}
        for i in ids:
            m = {p: [r[i][what] for r in rs] for p, rs in runs.items()}
            b = sum(m['0']) / len(m['0'])
            line = f'{i:7d} {base[0][i]["prompt"] - base[0][i]["kept"]:11d} {base[0][i]["tokens"]:6d} '
            for p, v in m.items():
                a = sum(v) / len(v)
                gain[p].append(100 * (b / a - 1))
                line += f'| {a:7.2f} {gain[p][-1]:+6.1f} {100 * (max(v) - min(v)) / a:5.1f}   '
            print(line)
        for p, rs in runs.items():
            g = gain[p][1:]  # without the first request: no reply before it
            mean = sum(g) / len(g)
            se = (sum((x - mean) ** 2 for x in g) / (len(g) - 1) / len(g)) ** .5
            tot = [sum(r[i][what] for i in ids[1:]) for r in rs]
            print(f'policy {p}: requests 2-{ids[-1]}: {mean:+.1f} +- {se:.1f}% in the mean; together {" ".join("%.2f" % x for x in tot)} s')


def main():
    if sys.argv[1] == 'read':
        return read(sys.argv[2])
    out = os.path.abspath(sys.argv[1])
    os.makedirs(out, exist_ok=True)
    reqs, want = [r for r in sc.requests() if r[0]['request'] <= LAST], sc.stored_tokens()
    n0 = len(glob.glob(out + '/*.jsonl'))
    for n, policy in enumerate(sys.argv[2:], n0 + 1):
        if not run(out, n, policy, reqs, want):
            return 1


if __name__ == '__main__':
    sys.exit(main())
