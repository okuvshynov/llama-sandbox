#!/usr/bin/env python3
"""tests/token_diff.py: the first token at which two runs of one request computed something else, by their token records.

  tests/token_diff.py LOG [LOG ...]      exit code 1 if two runs of a request differ
  tests/token_diff.py --self-test

LOG: --token-log's file (apps/token_record.h; scripts/serve.sh and tests/session_check.py write tokens.tsv). Replies are of one request if
the prompt's hash, the temperature, top-p and the seed are the same; in one file or in several. Each is compared with the request's first
one, token by token as long as the text before is the same: the hash of the logits first, then the token. A hash that differs with the
same token is a wrong computation that the reply does not show.
"""
import collections
import sys

T = collections.namedtuple('T', 'index position id hash margin other step drafts row cpu ms')


def read(path):
    """-> [(where, key, [T])], a reply each"""
    out, cur = [], None
    for line in open(path):
        f = line.rstrip('\n').split('\t')
        if not line.endswith('\n'):  # (a process that died)
            break
        if f[0] == 'R':
            cur = []
            out.append((f'{path} request {f[1]} ({f[9]}, {f[2]} prompt tokens, {f[3]} kept)', (f[2], f[4], f[5], f[6], f[7]), cur))
        elif f[0] == 'T':
            cur.append(T(int(f[1]), int(f[2]), int(f[3]), f[4], float(f[5]), int(f[6]), int(f[7]), int(f[8]), int(f[9]), int(f[10]), float(f[11])))
    return out


def first_difference(a, b):
    """-> (index, 'logits' or 'token'), or None. After a token that differs the texts are not the same: no more is compared"""
    for i, (x, y) in enumerate(zip(a, b)):
        if x.hash != y.hash:
            return i, 'logits'
        if x.id != y.id:
            return i, 'token'
    return None


def show(t):
    return (f'id {t.id}, logits {t.hash}, margin {t.margin:g} before id {t.other}; step {t.step} of {t.drafts} drafts, row {t.row}, '
            f'{t.cpu} uses on the CPU, {t.ms:.0f} ms into the reply')


def compare(replies):
    """prints; -> (compared replies, compared tokens, replies that differ)"""
    first, n, tokens, bad = {}, 0, 0, 0
    for where, key, ts in replies:
        if key not in first:
            first[key] = (where, ts)
            continue
        where0, ts0 = first[key]
        n += 1
        d = first_difference(ts0, ts)
        tokens += min(len(ts0), len(ts)) if d is None else d[0] + 1
        if d is None:
            continue
        bad += 1
        i, what = d
        same = 0
        while same < min(len(ts0), len(ts)) and ts0[same].id == ts[same].id:
            same += 1
        text = 'the replies are the same as far as both go' if same == min(len(ts0), len(ts)) else f'the first other token is token {same}'
        print(f'DIFFERENT {what} at token {i} (position {ts[i].position}); {text}\n  {where0}\n    {show(ts0[i])}\n  {where}\n    {show(ts[i])}')
    return n, tokens, bad


def self_test():
    row = lambda i, h, id=5: T(i, 100 + i, id, h, .1, 6, i, 0, 0, 0, 1.0)
    a = [row(0, 'a'), row(1, 'b'), row(2, 'c')]
    assert first_difference(a, list(a)) is None and first_difference(a, a[:2]) is None
    assert first_difference(a, [a[0], row(1, 'x'), a[2]]) == (1, 'logits')
    assert first_difference(a, [a[0], row(1, 'b', 9), row(2, 'y', 9)]) == (1, 'token')
    print('ok    token_diff.py: the first difference is found')


def main():
    if len(sys.argv) < 2 or sys.argv[1].startswith('--') and sys.argv[1] != '--self-test':
        sys.exit(__doc__)
    if sys.argv[1] == '--self-test':
        return self_test()
    replies = [r for p in sys.argv[1:] for r in read(p)]
    n, tokens, bad = compare(replies)
    print(f'{len(replies)} replies, {n} compared with an earlier one of the same request, {tokens} tokens: ' + (f'{bad} differ' if bad else 'the same logits' if n else 'nothing to compare'))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
