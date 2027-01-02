#!/usr/bin/env python3
"""The draft at every generated token of the 8 held-out prompts, for results/draft-quality/quality.py (step 415).

  results/draft-quality/dump.py PATCHED_ENGINE <out dir>      about 2 min; 6 GB

PATCHED_ENGINE is ds-completion with results/draft-quality/draft-dump.patch: with DS_DRAFT_DUMP=FILE
each draft writes its position, the anchor and its tokens, the confidences, the block's final states
and the head's logits before the Markov bias. The plain loop with the draft in shadow mode: nothing
is skipped, so every token of a reply has a draft from the true context. Replies must be the reference's.
"""
import json, os, sys
sys.path.insert(0, 'tests')
import engine

binary, out = sys.argv[1:3]
os.environ['DS_DRAFT_DUMP'] = f'{out}/drafts.bin'
engine.CONFIGS['shadow'] = [binary] + engine.CONFIGS['plain'][1:] + ['--dspark', engine.D]
refs = dict((r[0], r[4]) for r in (l.rstrip('\n').split('\t') for l in open(engine.REF + '/heldout-output.tsv')) if len(r) >= 5)
e = engine.Engine('shadow', f'{out}/engine.err')
replies = {}
for p, (mode, n, text) in engine.heldout().items():
    r = e.request(f'gen n={n} keep=0', engine.render(mode, text))
    assert engine.fnv1a64_ids(r.ids) == refs[p], p
    replies[p] = {'ids': r.ids, 'prompt_tokens': int(r.end['prompt_tokens'])}
    print(p, len(r.ids), 'tokens, the reference\'s', flush=True)
assert e.close() == 0
json.dump(replies, open(f'{out}/replies.json', 'w'))
