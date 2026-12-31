#!/usr/bin/env python3
"""A logged request again: did the engine compute the reply wrongly, or is it the model's own? (issue 284; docs/testing.md, section 5)

  scripts/rerun_request.py DIR REQUEST [--plain] [--out OUT]      exit code 0: the same logits, 1: others, 2: could not be compared

DIR: a start's directory of scripts/serve.sh (requests.jsonl, dump/, tokens.tsv). REQUEST: the number in the server's line, or the message id.
The request is run alone on a new engine with the fastest settings (--plain: no speculation, no cache: other code, the same bits), its whole
prompt from an empty context: the output does not depend on what the engine kept. Then the hashes of every token's logits are compared
(apps/token_record.h). If they differ, it runs once more, so that there are three to compare:

  the new run is as logged              the engine computes this reply every time: the model's own, or a fault that is always there (--plain; the reference)
  the new runs agree, the log differs   a fault that came and went, at the token and step named; the kernel's lines around that time are printed
  the new runs differ                   a fault that is there now: do not go on using the engine

Before anything else, keep DIR: it is the only record. OUT (default DIR/again-REQUEST) gets the new runs' tokens.tsv and engine.txt; they are as private as DIR.
A log without tokens.tsv (before step 392, or TOKEN_RECORD=0) is compared by its text. The commit should be the logged one if the numerics changed since.
"""
import argparse
import datetime
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tests'))
import engine as eng  # noqa: E402
import token_diff  # noqa: E402


def verdict(logged, runs):
    """the replies' tokens (token_diff.T): logged, and one or two new runs -> (exit code, what it means, the pair to show or None)"""
    differs = lambda a, b: token_diff.first_difference(a, b) is not None
    if not differs(logged, runs[0]):
        return 0, 'the same logits as logged: the engine computes this reply every time', None
    if len(runs) > 1 and differs(runs[0], runs[1]):
        return 1, 'the two new runs differ from each other: a fault that is there now', (runs[0], runs[1])
    return 1, 'the new runs agree and the log differs: a fault that came and went', (logged, runs[0])


def self_test():
    row = lambda i, h, id=5: token_diff.T(i, 100 + i, id, h, .1, 6, i, 0, 0, 0, 1.0)
    right, wrong, other = [row(0, 'a'), row(1, 'b')], [row(0, 'a'), row(1, 'x')], [row(0, 'z'), row(1, 'b')]
    assert verdict(right, [right])[0] == 0 and verdict(right[:1], [right])[0] == 0  # (a cancelled reply is a beginning)
    code, text, pair = verdict(wrong, [right, right])
    assert code == 1 and 'came and went' in text and pair == (wrong, right)
    code, text, pair = verdict(right, [wrong, other])
    assert code == 1 and 'there now' in text and pair == (wrong, other)
    print('ok    rerun_request.py: the three verdicts')


def kernel_lines(at, before=30, after=5):
    """the kernel's lines on the hardware from `before` minutes before the time to `after` after it; None: cannot be read"""
    t = datetime.datetime.fromisoformat(at)
    fmt = lambda m: (t + datetime.timedelta(minutes=m)).strftime('%Y-%m-%d %H:%M:%S')
    r = subprocess.run(['journalctl', '_TRANSPORT=kernel', '-q', '--no-pager', '--since', fmt(-before), '--until', fmt(after)], capture_output=True, text=True)
    if r.returncode:
        return None
    # (not -k: that is this boot alone. The two left out come at every start of the engine)
    return [l for l in r.stdout.splitlines() if not any(w in l for w in ('Failed to map peer', 'memclk dpm not enabled')) and any(w in l.lower() for w in ('mce', 'machine check', 'hardware error', 'edac', 'amdgpu', 'pcieport'))]


def main():
    if sys.argv[1:] == ['--self-test']:
        return self_test()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dir')
    ap.add_argument('request')
    ap.add_argument('--plain', action='store_true')
    ap.add_argument('--out')
    a = ap.parse_args()
    d = os.path.abspath(a.dir)
    rec = next((r for r in map(json.loads, open(d + '/requests.jsonl')) if a.request in (str(r['request']), r['id'])), None)
    if not rec or rec.get('prompt_tokens') is None:
        sys.exit(f'{d}/requests.jsonl: ' + ('no request ' + a.request if not rec else f'request {a.request} did not reach the engine: {rec["error"]}'))
    dump = json.load(open(f'{d}/dump/{rec["id"]}.json'))
    out = os.path.abspath(a.out or f'{d}/again-{rec["request"]}' + ('-plain' if a.plain else ''))
    os.makedirs(out, exist_ok=True)
    log = out + '/tokens.tsv'
    print(f'request {rec["request"]} of {rec["time"]}, commit {rec["commit"]}: {rec["prompt_tokens"]} prompt tokens, {rec["generated_tokens"]} generated, {rec["outcome"]}; kept: {rec["how"]} {rec["kept"]}', flush=True)

    eng.CONFIGS['again'] = eng.CONFIGS['plain-load' if a.plain else 'full'] + ([] if a.plain else ['--prefill-load']) + ['--max-ctx', '262144', '--token-log', log]
    e = eng.Engine('again', out + '/engine.txt')
    if not e.ready:
        sys.exit(f'the engine did not start: {out}/engine.txt')
    texts = []

    def run():
        r = e.request(f'gen n={rec["max_tokens"]} temp={rec["temperature"]!r} top_p={rec["top_p"]!r} seed={rec["seed"]} keep=0', dump['prompt'], dump['spans'])
        if r is None:
            sys.exit(f'no reply: {e.said}')
        texts.append(r.text.decode('utf-8', 'replace'))
        where, key, tokens = token_diff.read(log)[-1]
        print(f'run {len(texts)}: {r.end["prompt_tokens"]} prompt tokens in {float(r.end["prompt_s"]):.1f} s, {len(r.ids)} generated in {float(r.end["gen_s"]):.1f} s', flush=True)
        return key, tokens

    key, first = run()
    runs, was = [first], d + '/tokens.tsv'
    logged = [t for _, k, t in token_diff.read(was) if k == key] if os.path.exists(was) else []
    if not logged:  # only the text
        e.close()
        same = texts[0].startswith(dump['reply'] or '') if rec['outcome'] == 'cancelled' else texts[0] == dump['reply']
        print(('no tokens.tsv in the log' if not os.path.exists(was) else 'tokens.tsv has no reply to these prompt tokens and settings') + ': the texts alone: ' + ('the same' if same else
              f'they part at character {len(os.path.commonprefix([texts[0], dump["reply"] or ""]))}'))
        return 0 if same else 1 if dump['reply'] is not None else 2
    if token_diff.first_difference(logged[-1], first) is not None:
        runs.append(run()[1])
    e.close()
    code, text, pair = verdict(logged[-1], runs)
    print(f'{len(logged[-1])} tokens logged: {text}')
    if pair:
        i, what = token_diff.first_difference(*pair)
        print(f'the first other {what} at token {i} (position {pair[0][i].position})')
        for name, t in zip(('logged' if pair[0] is logged[-1] else 'run 1 ', 'again ' if pair[0] is logged[-1] else 'run 2 '), pair):
            print(f'  {name}  {token_diff.show(t[i])}')
        lines = kernel_lines(rec['time'])
        print('the kernel\'s lines on the hardware, 30 minutes before to 5 after: ' + ('cannot be read (journalctl)' if lines is None else 'none' if not lines else ''))
        for l in (lines or [])[-20:]:
            print('  ' + l)
    return code


if __name__ == '__main__':
    sys.exit(main())
