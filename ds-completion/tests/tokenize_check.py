#!/usr/bin/env python3
"""tests/tokenize_check.py: the engine's token ids for a prompt are the reference's (step 338).

    python3 tests/tokenize_check.py [--cases FILE]        exit code 1 if a case differs

The cases (tests/data/tokenize/cases.jsonl, written by ref/tokenize_cases.py): a prompt's text
and its ids by the reference in two readings: with the spans that are the template's special
tokens (the 1214 release's tokenize_prompt: a special token's spelling in a user's text is
text), and without (every spelling is its token). bin/ds-tokenize gives the engine's ids for
both, by the functions ds-completion uses (src/prompt_tokens.cpp). Needs the model's first
file (the vocabulary), no GPU; a second.
"""
import concurrent.futures
import json
import os
import subprocess
import sys

import engine


def ask(reqs, edge=False):
    """requests (text, spans, ids of a context or None; edge: tokenize_after()'s at_edge) -> bin/ds-tokenize's answers: ids, 'no' or an error's line"""
    data = []
    for text, spans, held in reqs:
        s = ' '.join(f'{a}-{b}' for a, b in spans).encode()
        h = ' '.join(map(str, held)).encode() if held is not None else b''
        data.append(b'bytes=%d spans=%d' % (len(text), len(s)) + (b' after=%d' % len(h) if held is not None else b'') + (b' edge=1' if edge else b'') + b'\n' + text + s + h)
    k = 4 if len(data) > 4000 else 1  # (four at once: a tokenizer's call has a cost of its own per span)
    n = -(-len(data) // k)
    with concurrent.futures.ThreadPoolExecutor(k) as ex:
        outs = ex.map(lambda i: subprocess.run(['bin/ds-tokenize', '-m', engine.M], input=b''.join(data[i:i + n]), stdout=subprocess.PIPE).stdout, range(0, len(data), n))
        out = [l for o in outs for l in o.decode().split('\n')[:-1]]
    return [l if l == 'no' or l.startswith('error') else [int(x) for x in l.split()] for l in out]


def after(cases):
    """Step 343, tokenize_after(): a context that holds a prompt's start in tokens of its own, and the
    prompt's whole text. Each case's text is cut at three places outside its spans; the context is the
    engine's own reading of the part before the cut, which is not always how the whole text starts
    (a cut inside a word). Expected: those tokens, then the reading of the part after the cut. -> failed"""
    cuts = []
    for c in cases:
        text = c['text'].encode()
        for q in (1, 2, 3):
            at = len(text) * q // 4
            while at < len(text) and (text[at] & 0xC0) == 0x80:  # not inside a character
                at += 1
            at = next((e for s, e in c['spans'] if s < at < e), at)  # not inside a span
            if 0 < at < len(text):
                cuts.append((c, text, at))
    parts = ask([r for c, text, at in cuts for r in ((text[:at], [s for s in c['spans'] if s[1] <= at], None),
                                                    (text[at:], [(s - at, e - at) for s, e in c['spans'] if s >= at], None))])
    if len(parts) != 2 * len(cuts) or any(isinstance(p, str) for p in parts):
        print(f'FAIL  the texts before and after a cut: {len(parts)} answers for {2 * len(cuts)}, {sum(isinstance(p, str) for p in parts)} not ids')
        return True
    pre, post = parts[0::2], parts[1::2]
    got = ask([(text, c['spans'], held) for (c, text, at), held in zip(cuts, pre)])
    other = sum(c['ids'][:len(held)] != held for (c, text, at), held in zip(cuts, pre))
    bad = [(c['name'], at) for (c, text, at), held, more, g in zip(cuts, pre, post, got) if g != held + more]
    print(('FAIL  ' if bad or not other else 'ok    ') + f'{len(cuts) - len(bad)} of {len(cuts)} prompts given after a context that holds their start: the context\'s tokens, '
          f'then the rest\'s ({other} of the contexts are not how the tokenizer starts the whole text)' + (f': {bad[:5]}' if bad else ''))
    # controls: a context whose last token is not the text's (a special token, the sequence's first, where the
    # text has no span: another piece of text could be a reading of the same place), and one of all the text
    bos = next(c['ids'][0] for c in cases if c['spans'] and c['spans'][0][0] == 0)
    wrong = ask([(text, c['spans'], held[:-1] + [bos]) for (c, text, at), held in zip(cuts, pre) if held[-1] != bos] + [(cuts[0][1], cuts[0][0]['spans'], cuts[0][0]['ids'])])
    not_no = sum(w != 'no' for w in wrong)
    print(('FAIL  ' if not_no else 'ok    ') + f'{len(wrong) - not_no} of {len(wrong)} contexts that are not the text\'s start, or are all of it: refused')
    return bool(bad) or not other or bool(not_no)


def at_edges(cases):
    """Step 395, tokenize_after() with at_edge: a context that is the start of the tokenizer's reading of the
    whole text and ends where a span starts or ends. Expected at every such place but the text's end: the
    reading of the whole text. A context that ends anywhere else: refused, also when it is the text's start.
    Asked in one go; the ids' places come from the readings of the parts between the spans. -> failed"""
    pieces, places = [], []
    for c in cases:
        text, at = c['text'].encode(), 0
        for s, e in c['spans'] + [[len(c['text'].encode())] * 2]:
            pieces += [(text[at:s], [], None)] if s > at else []
            places.append((c, at, s, e))
            at = e
    n_ids = iter([len(p) for p in ask(pieces)])
    edges, inside, k, last = [], [], 0, None
    for c, at, s, e in places:
        k, last = (k if c is last else 0), c
        ids, text = c['ids'], c['text'].encode()
        if s > at:
            n = next(n_ids)
            inside += [(text, c['spans'], ids[:k + 1])] if n > 1 else []
            k += n
            edges += [(c, k)] if e > s else []
        if e > s:
            k += 1
            edges += [(c, k)] if e < len(text) else []
    got = ask([(c['text'].encode(), c['spans'], c['ids'][:k]) for c, k in edges], edge=True)
    bad = [(c['name'], k) for (c, k), g in zip(edges, got) if g != c['ids']]
    not_no = sum(g != 'no' for g in ask(inside, edge=True))
    print(('FAIL  ' if bad or not edges else 'ok    ') + f'{len(edges) - len(bad)} of {len(edges)} contexts that end at a special token\'s edge: with only the rest tokenized, the ids of the whole text' + (f': {bad[:5]}' if bad else ''))
    print(('FAIL  ' if not_no or not inside else 'ok    ') + f'{len(inside) - not_no} of {len(inside)} contexts that end inside text: left to the whole text\'s reading')
    return bool(bad) or not edges or bool(not_no) or not inside


def main():
    os.chdir(engine.ROOT)
    path = sys.argv[sys.argv.index('--cases') + 1] if '--cases' in sys.argv else 'tests/data/tokenize/cases.jsonl'
    cases = []
    for l in open(path, encoding='utf-8'):
        c = json.loads(l)
        cases.append(dict(c, kind='spans'))
        cases.append(dict(c, kind='all', ids=c['ids_all']))
    req = b''
    for c in cases:
        text = c['text'].encode()
        if c['kind'] == 'all':
            req += b'bytes=%d\n' % len(text) + text
        else:
            spans = ' '.join(f'{s}-{e}' for s, e in c['spans']).encode()
            req += b'bytes=%d spans=%d\n' % (len(text), len(spans)) + text + spans
    r = subprocess.run(['bin/ds-tokenize', '-m', engine.M], input=req, stdout=subprocess.PIPE)
    lines = r.stdout.decode().split('\n')[:-1]
    if r.returncode != 0 or len(lines) != len(cases):
        print(f'FAIL  bin/ds-tokenize: exit code {r.returncode}, {len(lines)} answers for {len(cases)} cases')
        return 1
    bad = {'spans': [], 'all': []}
    n = {'spans': 0, 'all': 0}
    for c, l in zip(cases, lines):
        kind = c['kind']
        n[kind] += 1
        if l.startswith('error') or [int(x) for x in l.split()] != c['ids']:
            bad[kind].append((c, l))
    for kind, what in (('spans', 'with the template\'s spans (a special token\'s spelling elsewhere is text)'), ('all', 'without spans (every spelling is its token)')):
        print(('FAIL  ' if bad[kind] else 'ok    ') + f'{n[kind] - len(bad[kind])} of {n[kind]} prompts {what}: the reference\'s ids')
        for c, l in bad[kind][:5]:
            ours = l if l.startswith('error') else [int(x) for x in l.split()]
            k = next((i for i, (a, b) in enumerate(zip(ours, c['ids'])) if a != b), min(len(ours), len(c['ids']))) if isinstance(ours, list) else 0
            print(f'      {c["name"]}: {c["text"]!r}\n        ours      {ours if isinstance(ours, str) else ours[max(0, k - 3):k + 6]} (from id {max(0, k - 3)})\n        reference {c["ids"][max(0, k - 3):k + 6]}')
    failed = bool(bad['spans'] or bad['all']) or after(cases[::2]) or at_edges(cases[::2])
    print('FAILED' if failed else 'all checks passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
