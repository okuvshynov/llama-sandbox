#!/usr/bin/env python3
"""tests/session_check.py: a real coding session of 41 requests again, every reply against the logged one, to 257,000 tokens of context.

  tests/session_check.py [--last N] [--rounds R] [--no-record] [--out DIR] [-- MORE ENGINE OPTIONS]      ~45 min
  tests/session_check.py --pack DIR        makes the session's file and what is expected from a start's directory of scripts/serve.sh

What no other check has: a context that grows through every length to 257,000 tokens on one engine, follow-up prompts of 73 to 16,000
tokens, sampled replies of up to 11,335 tokens, the settings of scripts/fastest.sh. One token computed otherwise shows as another reply.

The session is a person's conversation, and this repository is public. So its text is not here but in SESSION (below; DS_SESSION for another
place), and tests/data/session/<name>.json has only hashes, counts and settings. Without the file the check cannot run and has not passed.
Each prompt is sent as it was logged, so after a wrong reply the next request finds another context and starts on an empty one: it
takes minutes longer, and its own reply still has to be the logged one.

The seconds are recorded, without a verdict: a line per stretch of the context into results/speed/session.tsv (a whole run without more options, at the full clock).
--last N: the first N requests only. --rounds R: all of it R times on one engine, for a fault that comes and goes. DIR (default
data/session-check/, not in git: it is private) gets engine.txt, the engine's stderr; replay.jsonl, a line per request, and from
which byte of engine.txt its lines are; tokens.tsv, the token record (apps/token_record.h), which tests/token_diff.py compares
with another run's; reply-*.json, the ids and text of a wrong reply.
With `-- --profile` DIR is what results/session-profile/report.py reads.
"""
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time

import engine as eng

NAME = '20261227-freehand'
SESSION = os.environ.get('DS_SESSION', os.path.expanduser(f'~/ds-sessions/{NAME}.json.gz'))
EXPECTED = f'tests/data/session/{NAME}.json'
TABLE = 'results/speed/session.tsv'
CLOCK = '6,6,6,6'  # the level of every measurement (scripts/set_vega_freq.sh)
BANDS = [0, 60000, 130000, 190000, 230000, 10**9]  # the context's length at a request's prompt


def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()


def pack(d):
    """the logged requests, each prompt as what it adds to the one before and its reply"""
    out, want, before = [], [], ''
    for r in (json.loads(l) for l in open(d + '/requests.jsonl')):
        if r['outcome'] != 'ok':
            continue
        m = json.load(open(f'{d}/dump/{r["id"]}.json'))
        on = m['prompt'].startswith(before)
        out.append({'on': on, 'text': m['prompt'][len(before):] if on else m['prompt'], 'spans': m['spans'], 'reply': m['reply']})
        want.append({'request': r['request'], 'n': r['max_tokens'], 'temp': r['temperature'], 'top_p': r['top_p'], 'seed': r['seed'],
                     'prompt_tokens': r['prompt_tokens'], 'kept': r['kept'], 'generated': r['generated_tokens'], 'reply': sha(m['reply'])})
        before = m['prompt'] + m['reply']
    data = gzip.compress(json.dumps(out, ensure_ascii=False).encode(), mtime=0)
    os.makedirs(os.path.dirname(SESSION), exist_ok=True)
    with open(SESSION, 'wb') as f:
        f.write(data)
    os.chmod(SESSION, 0o600)
    with open(EXPECTED, 'w') as f:
        f.write('{"sha256": "%s", "requests": [\n%s\n]}\n' % (sha(data), ',\n'.join(json.dumps(w) for w in want)))
    print(f'{SESSION}: {len(data)} bytes, {len(out)} requests; {EXPECTED} written')


def sclk():
    """the four dies' clock levels now, "6,6,6,6": a die that got too hot falls to 1 and stays there until a reboot (step 378)"""
    out = []
    for c in range(4):
        with open(f'/sys/class/drm/card{c}/device/pp_dpm_sclk') as f:
            out.append(next((l.split(':')[0].strip() for l in f if '*' in l), '?'))
    return ','.join(out)


def requests():
    """-> [(what is expected, prompt, spans, the logged reply)]"""
    want, data = json.load(open(EXPECTED)), open(SESSION, 'rb').read()
    if sha(data) != want['sha256']:
        sys.exit(f'FAILED: {SESSION} is not the session of {EXPECTED} (its sha256)')
    out, before = [], ''
    for w, r in zip(want['requests'], json.loads(gzip.decompress(data)), strict=True):
        prompt = (before if r['on'] else '') + r['text']
        out.append((w, prompt, r['spans'], r['reply']))
        before = prompt + r['reply']
    return out


def main():
    args, more = sys.argv[1:], []
    if '--' in args:
        args, more = args[:args.index('--')], args[args.index('--') + 1:]
    val = lambda name, default: args[args.index(name) + 1] if name in args else default
    if '--pack' in args:
        return pack(os.path.abspath(val('--pack', '')))
    last, rounds, out = int(val('--last', 10**9)), int(val('--rounds', 1)), os.path.abspath(val('--out', 'data/session-check'))
    os.chdir(eng.ROOT)
    if not os.path.exists(SESSION):
        print(f'FAILED: no session: {SESSION} is not there (this file\'s head says what it is)')
        return 1
    reqs = [r for r in requests() if r[0]['request'] <= last]
    os.makedirs(out, exist_ok=True)
    eng.CONFIGS['session'] = eng.CONFIGS['full'] + ['--prefill-load', '--max-ctx', '262144'] + ([] if '--no-token-record' in more else ['--token-log', out + '/tokens.tsv']) + more
    e = eng.Engine('session', out + '/engine.txt')
    print('#', e.command(), flush=True)
    rows, bad, clock = [], [], sclk()
    slow = '' if clock == CLOCK else f'the clock levels were {clock} at the start, not {CLOCK}'
    if slow:
        print(f'# {slow}: the replies count, the seconds do not', flush=True)
    with open(out + '/replay.jsonl', 'w') as log:
        for k in range(rounds):
            for w, prompt, spans, reply in reqs:
                at = e.own_lines_end()
                a = e.request(f'gen n={w["n"]} temp={w["temp"]!r} top_p={w["top_p"]!r} seed={w["seed"]}', prompt, spans)
                if a is None:
                    print(f'FAILED: request {w["request"]}: no reply: {e.said}')
                    return 1
                text = a.text.decode('utf-8', 'replace')
                same = sha(text) == w['reply'] and len(a.ids) == w['generated']
                row = {'round': k, 'request': w['request'], 'same': same, 'from': at, 'prompt_tokens': int(a.end['prompt_tokens']), 'kept': int(a.end['kept']),
                       'generated': len(a.ids), 'prompt_s': float(a.end['prompt_s']), 'gen_s': float(a.end['gen_s'])}
                rows.append(row)
                if not slow and sclk() != CLOCK:
                    slow = f'the clock levels fell to {sclk()} by request {w["request"]} of round {k}'
                    print(f'# {slow}: the replies count, the seconds do not', flush=True)
                log.write(json.dumps(row) + '\n')
                log.flush()
                said = ''
                if not same:
                    n = len(os.path.commonprefix([text, reply]))
                    bad.append(row)
                    kept = f'{out}/reply-{w["request"]}-round{k}.json'
                    json.dump({'ids': a.ids, 'text': text, 'logged': reply}, open(kept, 'w'))
                    said = f'   ANOTHER REPLY: {len(a.ids)} tokens, logged {w["generated"]}; the texts part at character {n} of {len(reply)}; {kept}'
                elif row['kept'] != w['kept']:
                    said = f'   ({row["kept"]} tokens kept, logged {w["kept"]})'
                print(f'{time.strftime("%T")} {"ok  " if same else "FAIL"} request {w["request"]:2d}: prompt {row["prompt_tokens"]:6d} ({row["prompt_tokens"] - row["kept"]:5d} run) {row["prompt_s"]:6.1f} s, '
                      f'reply {row["generated"]:5d} {row["gen_s"]:6.1f} s = {row["generated"] / row["gen_s"]:5.1f} t/s{said}', flush=True)
    rc = e.close()
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    commit += '+' if subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', 'src', 'apps', 'tools', 'Makefile', 'placements']).returncode else ''
    print('context         requests   new tokens  prompts, s   tokens  replies, s    t/s')
    lines = []
    for lo, hi in list(zip(BANDS, BANDS[1:])) + [(0, 10**9)]:
        rs = [r for r in rows if lo <= r['prompt_tokens'] < hi]
        if rs:
            new, ps, gen, gs = (sum(f(r) for r in rs) for f in (lambda r: r['prompt_tokens'] - r['kept'], lambda r: r['prompt_s'], lambda r: r['generated'], lambda r: r['gen_s']))
            name = 'all' if (lo, hi) == (0, 10**9) else f'{lo // 1000}k-' + (f'{hi // 1000}k' if hi < 10**9 else '')
            print(f'{name:16s}{len(rs):8d} {new:12d} {ps:11.1f} {gen:8d} {gs:11.1f} {gen / gs:6.2f}')
            lines.append('\t'.join([commit, time.strftime('%Y-%m-%dT%H:%M'), name, str(len(rs)), str(new), f'{ps:.1f}', str(gen), f'{gs:.1f}']))
    if slow:
        print(f'# no lines for {TABLE}: {slow}')
    elif not bad and rounds == 1 and len(rows) == len(requests()) and not more and '--no-record' not in args:
        with open(TABLE, 'a') as f:
            f.write(''.join(l + '\n' for l in lines))
        print(f'# {TABLE}: {len(lines)} lines added')
    print(f'{len(rows) - len(bad)} of {len(rows)} replies are the logged ones; the engine\'s exit code {rc}')
    if bad:
        first = bad[0]['request']
        print(f'FAILED. Again, only up to the first one: tests/session_check.py --last {first} --out data/session-check-again\n'
              '  the same wrong reply: the computation changed; the logged one: a fault that comes and goes (--rounds; the kernel log)\n'
              f'The first token whose logits differ: tests/token_diff.py {out}/tokens.tsv data/session-check-again/tokens.tsv')
    return 1 if bad or rc else 0


if __name__ == '__main__':
    sys.exit(main())
