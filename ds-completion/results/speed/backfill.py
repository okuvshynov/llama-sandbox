#!/usr/bin/env python3
"""Speeds measured before scripts/check.py speed kept a table, in the form of history.tsv: writes backfill.tsv.

  python3 results/speed/backfill.py        from ds-completion/; nothing is run, the numbers are read from files in git

history.tsv starts at step 211 (long prompts) and 209 (generation). What was measured before, on the
same prompts, lies in the results of the steps. scripts/speed_page.py reads both tables.

- Generation (heldout): the points of results/heldout-history/ (step 72: the older commits rebuilt and rerun
  at sclk 6), and three later runs with records. Step 67's point is left out: its state is not a commit.
- Prompts (prefill): the plain loop on the study30 placement with the placement-invariant sums (--canon), as in
  history.tsv; runs with the other sums, with --profile or with the draft are left out. The
  prompts are the same bytes throughout: the first 6,000 and 20,000 bytes, and the whole, of
  prompts/ds-completion-readme-ddf9b43.md. The runs of steps 36-41 were at sclk 2, not 6.

A commit here is the one that holds the measured change (the runs were often made just before
it was committed). Of several repeats the last counts, as in history.tsv. Every number of PREFILL is
looked up in its source file, so a wrong one stops the script.
"""
import glob
import json
import os
import re

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
OUT = 'results/speed/backfill.tsv'
TOKENS = {'p6000': 1989, 'p20000': 6106, 'p30k': 30504}
TUNED = '--dspark --spec --canon --cache-loads 800 --cache-period 8 --cache-wait'
CHUNKS, LAYERS, LOAD = '--canon', '--canon --prefill-layers', '--canon --prefill-load'
R = 'results/prefill/'

# step, commit, date, sclk, flags, prompt, t/s, the source, the text there that has the number
PREFILL = [
    ('36', '73b6891', '2026-10-30', 2, CHUNKS, 'p6000', 17.39, R + 'gate.txt', '(baseline 17.39 t/s)'),
    ('37', '9c07848', '2026-10-30', 2, CHUNKS, 'p6000', 26.34, R + 'gate.txt', 'chunk 512 same (26.34 t/s)'),
    ('38', '230f77c', '2026-10-30', 2, CHUNKS, 'p6000', 39.98, R + 'overlap.txt', '--canon overlap 39.98 t/s'),
    ('39', 'f7a78a8', '2026-10-30', 2, CHUNKS, 'p6000', 40.46, R + 'gemm-e2e.txt', 'p6000: --canon 40.46 t/s'),
    ('41', '0ff9097', '2026-10-30', 2, CHUNKS, 'p6000', 48.76, R + 'canon-e2e.txt', 'p6000: --canon 48.76 t/s'),
    ('45', '0d234ea', '2026-11-01', 6, CHUNKS, 'p6000', 56.71, R + 'o3.txt', 'p6000 --canon: 56.71 t/s'),
    ('52', '97844c8', '2026-11-02', 6, CHUNKS, 'p6000', 58.56, R + 'router-batched-ab.txt', 'OLD 58.56 (1989 tokens)'),
    ('52', '97844c8', '2026-11-02', 6, CHUNKS, 'p20000', 66.86, R + 'router-batched-ab.txt', 'OLD 66.86 (6106 tokens)'),
    ('53', 'da19a4f', '2026-11-02', 6, CHUNKS, 'p6000', 59.46, R + 'router-batched-ab.txt', 'NEW 59.46 (1989 tokens)'),
    ('53', 'da19a4f', '2026-11-02', 6, CHUNKS, 'p20000', 68.19, R + 'router-batched-ab.txt', 'NEW 68.19 (6106 tokens)'),
    ('68', 'd7bbabd', '2026-11-03', 6, CHUNKS, 'p6000', 62.96, 'results/attn-batch/stage3.txt', 'p6000: canon 512 vs token-by-token baseline same (62.96 t/s)'),
    ('68', 'd7bbabd', '2026-11-03', 6, CHUNKS, 'p20000', 73.20, 'results/attn-batch/stage3.txt', 'p20000 --canon: prompt: 6106 tokens in 83.42 s = 73.20 t/s'),
    ('71', '52959ce', '2026-11-03', 6, CHUNKS, 'p6000', 63.65, 'results/decode-next/handoff.txt', 'baseline same (63.65 t/s)'),
    ('71', '52959ce', '2026-11-03', 6, CHUNKS, 'p20000', 73.63, 'results/decode-next/handoff.txt', 'p20000 --canon: prompt: 6106 tokens in 82.92 s = 73.63 t/s'),
    ('73', '8138b22', '2026-11-03', 6, CHUNKS, 'p6000', 63.67, 'results/decode-next/engram.txt', 'baseline same (63.67 t/s)'),
    ('73', '8138b22', '2026-11-03', 6, CHUNKS, 'p20000', 73.69, 'results/decode-next/engram.txt', 'p20000 --canon: prompt: 6106 tokens in 82.86 s = 73.69 t/s'),
    ('74', 'c4bd99b', '2026-11-03', 6, CHUNKS, 'p6000', 63.48, 'results/decode-next/indexer.txt', 'baseline same (63.48 t/s)'),
    ('74', 'c4bd99b', '2026-11-03', 6, CHUNKS, 'p20000', 73.81, 'results/decode-next/indexer.txt', 'p20000 --canon: prompt: 6106 tokens in 82.73 s = 73.81 t/s'),
    # the whole document: in history.tsv since step 357; the other two prompts of these commits are there already
    ('215', '05b2831', '2026-12-01', 6, LAYERS, 'p30k', 74.66, R + '1201-layers/run.txt', 'layer by layer 408.59 s = 74.66 t/s'),
    ('216', 'a7b35a1', '2026-12-01', 6, LOAD, 'p30k', 90.53, R + '1201-load/run.txt', '--prefill-load 336.95 s = 90.53 t/s'),
    ('219', '8187954', '2026-12-01', 6, LOAD, 'p30k', 117.75, R + '1201-home/run.txt', '--prefill-load 259.06 s = 117.75 t/s'),
    ('221', 'f6efdcd', '2026-12-01', 6, LOAD, 'p30k', 128.30, R + '1201-indexer/runs/long.err', '30504 tokens in 237.75 s = 128.30 t/s'),
    ('222', 'bd1195d', '2026-12-01', 6, LOAD, 'p30k', 130.13, R + '1202-compressor/runs/long.err', '30504 tokens in 234.41 s = 130.13 t/s'),
    ('224', 'f28b1ac', '2026-12-02', 6, LOAD, 'p30k', 137.29, R + '1202-copies/runs/long.err', '30504 tokens in 222.18 s = 137.29 t/s'),
    ('226', '85e93ff', '2026-12-02', 6, LOAD, 'p30k', 153.18, R + '1202-fp8/runs/long.err', '30504 tokens in 199.14 s = 153.18 t/s'),
    ('227', '24a0a82', '2026-12-02', 6, LOAD, 'p30k', 167.95, R + '1202-attn/runs/long.err', '30504 tokens in 181.62 s = 167.95 t/s'),
    ('228', 'c65cae5', '2026-12-02', 6, LOAD, 'p30k', 176.10, R + '1202-attn-pv/runs/long.err', '30504 tokens in 173.22 s = 176.10 t/s'),
    ('295', '642bd44', '2026-12-05', 6, LOAD, 'p30k', 176.36, 'results/fans/long/full.err', '30504 tokens in 172.96 s = 176.36 t/s'),
    ('347', '530e791', '2026-12-17', 6, LOAD, 'p30k', 321.18, 'docs/steps.md', '320.84, 321.13, 321.18'),  # step 348's runs of the path before it
    ('348', '57b7fe4', '2026-12-17', 6, LOAD, 'p30k', 343.03, 'docs/steps.md', '343.63, 343.03'),
    ('350', '4128bce', '2026-12-18', 6, LOAD, 'p30k', 356.57, R + '1218-margin/runs.txt', '30k 512 2 # prompt: 30504 tokens in 85.55 s = 356.57 t/s'),  # step 352's runs of the path before it
    ('352', 'a19c72a', '2026-12-18', 6, LOAD, 'p30k', 360.10, R + '1218-margin/runs.txt', '30k new 2 # prompt: 30504 tokens in 84.71 s = 360.10 t/s'),
    ('354', '77c00c0', '2026-12-20', 6, LOAD, 'p30k', 359.63, R + '1220-index-scores/runs.txt', '30504 tokens in 84.82 s = 359.63 t/s'),
    ('355', 'd972206', '2026-12-20', 6, LOAD, 'p30k', 389.00, R + '1220-index-scores/runs.txt', '30504 tokens in 78.42 s = 389.00 t/s'),
]
# generation, from records: step, commit, the directory, its records of one repeat
RECORDS = [
    ('137', 'b9fe8fe', 'results/cleanup/heldout', 'cleanup-*-2.json'),
    ('151', 'a169a46', 'results/sampler/step151/spec-heldout', 'greedy-*-1.json'),
    ('202', '042e890', 'results/pinned/1124/heldout', 'registered-*-2.json'),
]


def flags_of(text):
    """a point's flags without the files, as history.tsv has them"""
    words = text.split()
    return ' '.join(w for i, w in enumerate(words) if not w.startswith('$') and w not in ('--rt', '--placement', '--gpu') and (not i or words[i - 1] != '--gpu'))


def main():
    rows = []
    for step, commit, date, sclk, flags, prompt, tps, source, text in PREFILL:
        assert f'{tps:.2f}' in text and text in open(source).read(), (step, prompt, source)
        rows.append([commit, date, ','.join([str(sclk)] * 4), 'prefill', flags, prompt, TOKENS[prompt], f'{tps:.2f}', '', '', step, source])

    flags = {}
    for l in open('results/heldout-history/points.tsv'):
        if not l.startswith('#') and l.strip():
            f = l.rstrip('\n').split('\t')
            flags[f[0]] = flags_of(f[3])
    lines = [l.rstrip('\n').split('\t') for l in open('results/heldout-history/history.tsv') if not l.startswith('#')]
    names = lines[0][3:11]
    for f in lines[1:]:
        step, commit, data = f[0], f[1], f[11]
        if commit.endswith('*'):
            continue
        head = open(data + '/summary.txt').readline()
        assert 'sclk 6' in head, data
        date = re.search(r'\d{4}-\d\d-\d\dT[\d:]+-\d\d:\d\d', head).group(0)
        for name, tps in zip(names, f[3:11]):
            m = re.search(r'^# prompt: (\d+) tokens .* generation: (\d+) tokens in \S+ s = (\S+) t/s', open(f'{data}/{name}.err').read(), re.M)
            assert m and m.group(3) == tps, (step, name, tps, m and m.group(3))
            rows.append([commit, date, '6,6,6,6', 'heldout', flags[step], name, m.group(1), '', m.group(2), tps, step, data])
    for step, commit, d, pattern in RECORDS:
        head = open(d + '/matrix.txt').readline()
        assert 'sclk 6 6 6 6' in head, d
        files = sorted(glob.glob(f'{d}/{pattern}'))
        assert len(files) == 8, (d, len(files))
        for path in files:
            r = json.load(open(path))
            c = r['counters']
            rows.append([commit, head.strip().rsplit(', ', 1)[1], '6,6,6,6', 'heldout', TUNED, r['label']['prompt'], r['prompt']['tokens'], '', c['gen_tokens'], f'{c["gen_tps"]:.2f}', step, d])

    with open(OUT, 'w') as f:
        f.write('# Speeds measured before history.tsv, in its columns; written by results/speed/backfill.py, which says what is in it.\n'
                '# step: the step whose change the commit holds. source: the file or directory in git that has the number.\n')
        f.write('commit\tdate\tsclk\tset\tflags\tprompt\tprompt_tokens\tprefill_tps\tgen_tokens\tdecode_tps\tstep\tsource\n')
        for r in rows:
            f.write('\t'.join(map(str, r)) + '\n')
    print(f'{OUT} written: {len(rows)} lines, {len({r[0] for r in rows if r[3] == "heldout"})} commits with generation, {len({r[0] for r in rows if r[3] == "prefill"})} with prompts')


if __name__ == '__main__':
    main()
