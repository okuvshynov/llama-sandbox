#!/usr/bin/env python3
"""tests/session_check.py: a real coding session of 41 requests again, every reply against the logged one, to 257,000 tokens of context.

  tests/session_check.py [--last N] [--rounds R] [--no-record] [--store-tokens] [--out DIR] [-- MORE ENGINE OPTIONS]      ~45 min
  tests/session_check.py --pack DIR        makes the session's file and what is expected from a start's directory of scripts/serve.sh

What no other check has: a context that grows through every length to 257,000 tokens on one engine, follow-up prompts of 73 to 16,000
tokens, sampled replies of up to 11,335 tokens, the settings of scripts/fastest.sh. Every token's logits have to be those of a correct run
(their hashes, apps/token_record.h), so a wrong computation shows also when it changes no token.

The session is a person's conversation, and this repository is public. So its text is not here but in SESSION (below; DS_SESSION for another
place), and tests/data/session/<name>.json has only hashes, counts and settings. Without the file the check cannot run and has not passed.
The correct run's token record lies beside it (TOKENS: <name>.tokens.tsv; its sha256 is in tests/data/session too). --store-tokens makes it of a
whole run whose replies are the logged ones: after a change that is meant to move the logits, or where there is none.
Each prompt is sent as it was logged, so after a wrong reply the next request finds another context and starts on an empty one: it
takes minutes longer, and its own reply still has to be the logged one.

After the first difference the next request goes on from the context that the wrong one left, and then the wrong one runs again from an empty
context: wrong weights, a wrong context and a fault that is over look different there, and only while that engine lives (issue 284). A failed run's DIR is renamed to DIR-failed-<time>: keep it.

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
import shutil
import subprocess
import sys
import time

import engine as eng
import token_diff

NAME = '20261227-freehand'
SESSION = os.environ.get('DS_SESSION', os.path.expanduser(f'~/ds-sessions/{NAME}.json.gz'))
TOKENS = SESSION.removesuffix('.json.gz') + '.tokens.tsv'  # a correct run's token record: as private as the session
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
    print(f'{SESSION}: {len(data)} bytes, {len(out)} requests; {EXPECTED} written; next: a whole run with --store-tokens')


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


def stored_tokens():
    """-> {token_diff's key of a request: its tokens in the correct run}"""
    want = json.load(open(EXPECTED)).get('tokens_sha256')
    if not os.path.exists(TOKENS):
        sys.exit(f'FAILED: {TOKENS} is not there, the logits of a correct run (--store-tokens makes it; -- --no-token-record: the replies alone)')
    if sha(open(TOKENS, 'rb').read()) != want:
        sys.exit(f'FAILED: {TOKENS} is not the token record of {EXPECTED} (its sha256); --store-tokens makes a new one')
    return {key: tokens for _, key, tokens in token_diff.read(TOKENS)}


def store_tokens(path):
    shutil.copyfile(path, TOKENS)
    os.chmod(TOKENS, 0o600)
    head, rest = open(EXPECTED).read().split('"requests"', 1)
    head = '{"sha256": "%s", "tokens_sha256": "%s", ' % (json.loads(head.rstrip(' ,') + '}')['sha256'], sha(open(path, 'rb').read()))
    with open(EXPECTED, 'w') as f:
        f.write(head + '"requests"' + rest)
    print(f'{TOKENS} written, and its sha256 to {EXPECTED}')


def difference(want, log):
    """the last reply of the token record `log` against the correct run's -> None (the same logits) or a text"""
    _, key, now = token_diff.read(log)[-1]
    was = want.get(key)
    if was is None:
        return 'the correct run has no reply to these prompt tokens: the prompt was read as other tokens'
    d = token_diff.first_difference(was, now)
    if d is None:
        return None
    i, what = d
    return f'other {what} from token {i} on (position {now[i].position})\n      stored  {token_diff.show(was[i])}\n      now     {token_diff.show(now[i])}'


def meaning(again_right, next_row):
    """after a wrong reply: was it right again from an empty context on the same engine; next_row: the request after it, or None -> what that says"""
    if not again_right:
        return 'it is there on an empty context too: weights in memory, a die, or the code'
    if next_row is None or not next_row['kept']:
        return 'the fault is over, or it was in the context, which is gone (no request went on from it)'
    return 'the fault is over, and the context it left was right' if next_row['same'] else 'the context it left was wrong, the weights are not'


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
    recorded, store = '--no-token-record' not in more, '--store-tokens' in args
    if store and (not recorded or len(reqs) != len(requests()) or rounds != 1 or more):
        sys.exit('--store-tokens: of a whole run without other options')
    want_tokens = stored_tokens() if recorded and not store else None
    os.makedirs(out, exist_ok=True)
    eng.CONFIGS['session'] = eng.CONFIGS['full'] + ['--prefill-load', '--max-ctx', '262144'] + (['--token-log', out + '/tokens.tsv'] if recorded else []) + more
    e = eng.Engine('session', out + '/engine.txt')
    print('#', e.command(), flush=True)
    rows, bad, clock = [], [], sclk()
    tokens_right, first_wrong, first_wrong_again = 0, None, False

    def again(row, next_row, w, prompt, spans, wrong):
        """the first wrong request once more, on this engine and from an empty context"""
        a = e.request(f'gen n={w["n"]} temp={w["temp"]!r} top_p={w["top_p"]!r} seed={w["seed"]} keep=0', prompt, spans)
        said = 'no reply: ' + e.said if a is None else wrong(a)
        print(f'      request {row["request"]} again on this engine, from an empty context: {"right" if said is None else said}\n      so: {meaning(said is None, next_row)}', flush=True)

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
                right = lambda a, w=w: sha(a.text.decode('utf-8', 'replace')) == w['reply'] and len(a.ids) == w['generated']
                other = difference(want_tokens, out + '/tokens.tsv') if want_tokens is not None else None
                same = right(a) and other is None
                row = {'round': k, 'request': w['request'], 'same': same, 'from': at, 'prompt_tokens': int(a.end['prompt_tokens']), 'kept': int(a.end['kept']),
                       'generated': len(a.ids), 'prompt_s': float(a.end['prompt_s']), 'gen_s': float(a.end['gen_s'])}
                rows.append(row)
                if not slow and sclk() != CLOCK:
                    slow = f'the clock levels fell to {sclk()} by request {w["request"]} of round {k}'
                    print(f'# {slow}: the replies count, the seconds do not', flush=True)
                log.write(json.dumps(row) + '\n')
                log.flush()
                said = ''
                if right(a) and other:
                    bad.append(row)
                    said = '   the logged reply, but '
                elif not same:
                    n = len(os.path.commonprefix([text, reply]))
                    bad.append(row)
                    kept = f'{out}/reply-{w["request"]}-round{k}.json'
                    json.dump({'ids': a.ids, 'text': text, 'logged': reply}, open(kept, 'w'))
                    said = f'   ANOTHER REPLY: {len(a.ids)} tokens, logged {w["generated"]}; the texts part at character {n} of {len(reply)}; {kept}'
                elif row['kept'] != w['kept']:
                    said = f'   ({row["kept"]} tokens kept, logged {w["kept"]})'
                print(f'{time.strftime("%T")} {"ok  " if same else "FAIL"} request {w["request"]:2d}: prompt {row["prompt_tokens"]:6d} ({row["prompt_tokens"] - row["kept"]:5d} run) {row["prompt_s"]:6.1f} s, '
                      f'reply {row["generated"]:5d} {row["gen_s"]:6.1f} s = {row["generated"] / row["gen_s"]:5.1f} t/s{said}{("" if right(a) else chr(10) + "      ") + other if other else ""}', flush=True)
                if same and want_tokens is not None:
                    tokens_right += len(a.ids)
                if first_wrong and not first_wrong_again:
                    again(first_wrong[0], row, *first_wrong[1:])
                    first_wrong_again = True
                if len(bad) == 1 and bad[0] is row:
                    first_wrong = (row, w, prompt, spans, lambda b, right=right: difference(want_tokens, out + '/tokens.tsv') if want_tokens is not None else None if right(b) else 'another reply')
    if first_wrong and not first_wrong_again:
        again(first_wrong[0], None, *first_wrong[1:])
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
    print(f'{len(rows) - len(bad)} of {len(rows)} replies are the logged ones' + (f', their {tokens_right} tokens with the logits of the correct run' if want_tokens is not None else
          ' (only the replies were compared, not the logits)') + f'; the engine\'s exit code {rc}')
    if bad:
        kept = f'{out}-failed-{time.strftime("%Y%m%d-%H%M%S")}'
        os.rename(out, kept)
        print(f'FAILED. Keep {kept}: the tokens, the engine\'s lines, the wrong replies. The kernel\'s lines of that time: journalctl _TRANSPORT=kernel --since ...\n'
              f'Again on a new engine, up to the first one: tests/session_check.py --last {bad[0]["request"]}\n'
              '  wrong in the same way: the computation changed (docs/testing.md, section 5); right: a fault that comes and goes')
    elif store and not rc:
        store_tokens(out + '/tokens.tsv')
    return 1 if bad or rc else 0


if __name__ == '__main__':
    sys.exit(main())
