#!/usr/bin/env python3
"""Tokens per second against stored baselines, and the table of them by commit (README steps 190, 225):
`scripts/check.py speed`.

  python3 tests/speed_check.py [--out DIR] [--store]        exit code 1 if slower, or if an output differs

Two measurements, each prompt in a fresh process, twice. The first repeat is a warm-up (after a
boot prompts read from storage while generating, README step 178); the second is the measurement.
- Generation, the measurement the documents quote, unchanged: the eight held-out prompts with
  the fastest settings (results/cleanup/heldout.matrix: placement, adaptive cache with
  --cache-wait, the draft and speculation, --canon). ~41 minutes, most of it the 16 starts
  (README step 189).
- Prompt processing (step 225): two long prompts, 1,989 and 6,106 tokens, on the fastest prompt
  path (tests/data/speed/prefill.matrix: --canon --prefill-load without the adaptive cache: with it generation
  starts slower, step 230; so their generation is the plain loop's). ~5 minutes.

Verdict for generation, on the mean of the second repeat against tests/data/speed/baseline.tsv:
  slower by more than 2%   FAIL
  within 2%                the same (run to run the mean moves ~0.5%; no difference is claimed)
  faster by more than 2%   ok, and it says so: --store makes it the baseline
Per prompt the difference is printed, and marked beyond 5%: a single prompt moves more than the mean.
For prompt processing the same 2% rule per prompt against tests/data/speed/prefill.tsv (the two
lengths have different limits, so no mean; run to run a prompt moves 0.2%).
Not a measurement, and so a failure whatever the numbers: a GPU clock level other than the
baseline's, or a second-repeat held-out run that read more than 8 MB from storage while
generating (a cold first pass reads 17-77 MB per prompt; a warm one 0 to ~1 MB).
Every output must also be the stored bytes (results/cache-test/plain-canon-static/,
results/prefill/1201/runs/plain-canon-1-<prompt>.out): a faster wrong answer is not a result.

The table: a run that is a measurement (the outputs, the clock and the reads right; slower or
faster) appends the second repeat of every prompt to results/speed/history.tsv, one line per
prompt: commit, date, clock, which measurement and its flags, the prompt and its tokens, the
prompt's and the generation's tokens per second. The commit has a "+" when the engine's sources
differed from it. scripts/speed_page.py then writes the page that shows the table.
"""
import glob
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MATRIX, STORED_OUT, BASELINE = 'results/cleanup/heldout.matrix', 'results/cache-test/plain-canon-static', 'tests/data/speed/baseline.tsv'
PRE_MATRIX, PRE_STORED_OUT, PRE_BASELINE = 'tests/data/speed/prefill.matrix', 'results/prefill/1201/runs/plain-canon-1-', 'tests/data/speed/prefill.tsv'
HISTORY = 'results/speed/history.tsv'
ENGINE = ['src', 'apps', 'tools', 'Makefile', 'placements']  # what a binary and its runs are made of: a difference here is a "+" after the commit
TOL, TOL_PROMPT, READ_MAX = 0.02, 0.05, 8 << 20
HISTORY_HEAD = (
    '# The second repeat of every prompt of tests/speed_check.py (scripts/check.py speed), a line per prompt and run (README step 225).\n'
    '# set: heldout = the eight held-out prompts with the fastest settings for generation; prefill = two long prompts on the fastest prompt path.\n'
    '# commit: the commit the binary was built from, with + if the sources of the engine differed from it. flags: those of the run, without the files.\n'
    '# prefill_tps: prompt tokens per second; decode_tps: generated tokens per second. scripts/speed_page.py makes the page from this file.\n'
    'commit\tdate\tsclk\tset\tflags\tprompt\tprompt_tokens\tprefill_tps\tgen_tokens\tdecode_tps\n'
)


def read_base(path):
    base, sclk = {}, None
    if os.path.exists(path):
        for l in open(path):
            if l.startswith('# sclk '):
                sclk = l[7:].strip()
            elif l.strip() and not l.startswith('#'):
                p, v = l.split()
                base[p] = float(v)
    return base, sclk


def run_header(out):
    """the commit, clock and time of a directory of runs, and its flags: from the matrix.txt scripts/run_matrix.py left there"""
    lines = open(out + '/matrix.txt').read().split('\n')
    commit, sclk, date = re.search(r'; commit (\S+), sclk (.*), (\S+)$', lines[0]).groups()
    words = [w for l in lines if l.startswith(('base ', 'config ')) for w in l.split()[2 if l.startswith('config ') else 1:]]
    flags = [w for i, w in enumerate(words) if not w.startswith('$') and w not in ('--rt', '--placement') and not (i and words[i - 1] == '--placement')]
    return commit, sclk.replace(' ', ','), date, ' '.join(flags)


def history_rows(out, name, fresh):
    commit, sclk, date, flags = run_header(out)
    if commit.endswith('+changes'):  # run_matrix.py says it of any tracked file; the engine's own decide
        clean = fresh and subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--'] + ENGINE).returncode == 0
        commit = commit[:-len('+changes')] + ('' if clean else '+')
    rows = []
    for f in sorted(glob.glob(out + '/*-2.json')):
        r = json.load(open(f))
        c = r['counters']
        rows.append([commit, date, sclk, name, flags, r['label']['prompt'], str(r['prompt']['tokens']), f'{c["prompt_tps"]:.2f}', str(c['gen_tokens']), f'{c["gen_tps"]:.2f}'])
    return rows


def history_append(rows):
    os.makedirs(os.path.dirname(HISTORY), exist_ok=True)
    have = set()
    if os.path.exists(HISTORY):
        have = {tuple(l.rstrip('\n').split('\t')[:6]) for l in open(HISTORY) if not l.startswith('#')}
    new = [r for r in rows if tuple(r[:6]) not in have]
    with open(HISTORY, 'a') as f:
        if not have:
            f.write(HISTORY_HEAD)
        for r in new:
            f.write('\t'.join(r) + '\n')
    return len(new)


def main():
    os.chdir(ROOT)
    args = sys.argv[1:]
    store = '--store' in args
    out = args[args.index('--out') + 1] if '--out' in args else f'data/check/speed-{time.strftime("%Y%m%d-%H%M%S")}/runs'
    pre_out = out.rstrip('/') + '-prefill'
    fresh = {}
    for o, matrix in ((out, MATRIX), (pre_out, PRE_MATRIX)):
        fresh[o] = not glob.glob(o + '/*.json')
        if fresh[o]:
            rc = subprocess.run([sys.executable, 'scripts/run_matrix.py', matrix, '--reps', '2', '--keep-out', '--out', o]).returncode
            if rc != 0:
                print(f'FAIL  a run failed (scripts/run_matrix.py, exit code {rc}): see {o}/')
                return 1
    recs = [json.load(open(f)) for f in sorted(glob.glob(out + '/*.json'))]
    pre_recs = [json.load(open(f)) for f in sorted(glob.glob(pre_out + '/*.json'))]
    failed = 0

    def check(ok, what):
        nonlocal failed
        failed += not ok
        print(('ok    ' if ok else 'FAIL  ') + what, flush=True)

    # the outputs: every one the stored bytes
    for o, stored, n_recs in ((out, STORED_OUT + '/', len(recs)), (pre_out, PRE_STORED_OUT, len(pre_recs))):
        bad = []
        for f in sorted(glob.glob(o + '/*.out')):
            prompt = os.path.basename(f)[:-4].split('-', 1)[1].rsplit('-', 1)[0]
            if open(f, 'rb').read() != open(f'{stored}{prompt}.out', 'rb').read():
                bad.append(os.path.basename(f))
        n_out = len(glob.glob(o + '/*.out'))
        check(not bad and n_out == n_recs, f'{n_out - len(bad)} of {n_out} outputs are the stored bytes ({stored}*)' + (f'; not: {", ".join(bad)}' if bad else ''))

    rep2 = {r['label']['prompt']: r for r in recs if r['label']['rep'] == '2'}
    rep1 = {r['label']['prompt']: r for r in recs if r['label']['rep'] == '1'}
    tps = {p: r['counters']['gen_tps'] for p, r in rep2.items()}
    mean = sum(tps.values()) / len(tps)
    sclk = sorted({json.dumps(r['env'].get('gpu_sclk')) for r in recs + pre_recs})
    read = max(r['read_bytes']['gen'] for r in rep2.values())
    base, base_sclk = read_base(BASELINE)
    print(f'#   prompt          t/s   baseline   difference     (first repeat, read from storage while generating)')
    for p in tps:
        d = tps[p] / base[p] - 1 if p in base else None
        print(f'    {p:12s} {tps[p]:6.2f}   {base.get(p, float("nan")):8.2f}   {"" if d is None else f"{d:+7.1%}"}{"  <- beyond 5%" if d is not None and abs(d) > TOL_PROMPT else "":14s}'
              f' ({rep1[p]["counters"]["gen_tps"]:.2f}, {rep1[p]["read_bytes"]["gen"] / 1e6:.1f} MB)' if p in rep1 else '')
    pre2 = {r['label']['prompt']: r for r in pre_recs if r['label']['rep'] == '2'}
    pre1 = {r['label']['prompt']: r for r in pre_recs if r['label']['rep'] == '1'}
    pre_tps = {p: r['counters']['prompt_tps'] for p, r in pre2.items()}
    pre_base, pre_base_sclk = read_base(PRE_BASELINE)
    print(f'#   the prompt, {" ".join(run_header(pre_out)[3].split())}')
    print(f'#   prompt        tokens     t/s   baseline   difference     (first repeat; generation t/s)')
    for p in pre_tps:
        d = pre_tps[p] / pre_base[p] - 1 if p in pre_base else None
        print(f'    {p:12s} {pre2[p]["prompt"]["tokens"]:6d}  {pre_tps[p]:6.2f}   {pre_base.get(p, float("nan")):8.2f}   {"" if d is None else f"{d:+7.1%}"}       '
              f' ({pre1[p]["counters"]["prompt_tps"]:.2f}; {pre2[p]["counters"]["gen_tps"]:.2f})' if p in pre1 else '')
    want_sclk = {s for s in (base_sclk, pre_base_sclk) if s}
    check(len(sclk) == 1 and want_sclk <= {sclk[0]}, f'the GPU clock level: {", ".join(sclk)}' + (f' (the baselines\': {", ".join(sorted(want_sclk))})' if want_sclk else ''))
    check(read <= READ_MAX, f'the second repeat read at most {read / 1e6:.1f} MB from storage while generating (over 8 MB: not a measurement, run it again)')
    if not failed:  # a measurement, whatever it says: into the table
        n = history_append(history_rows(out, 'heldout', fresh[out]) + history_rows(pre_out, 'prefill', fresh[pre_out]))
        print(f'#   {HISTORY}: {n} lines added' + ('' if n else ' (these runs are in it)'), flush=True)
        page = subprocess.run([sys.executable, 'scripts/speed_page.py'], capture_output=True, text=True)
        print('#   ' + (page.stdout.strip() or 'scripts/speed_page.py failed: ' + page.stderr.strip()[-300:]), flush=True)
    else:
        print(f'#   not a measurement: nothing added to {HISTORY}')
    if store and not failed:
        commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
        for path, what, values in ((BASELINE, 'generation speed (t/s) per held-out prompt', tps), (PRE_BASELINE, 'prompt speed (t/s) per long prompt, --canon --prefill-load', pre_tps)):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, 'w') as f:
                f.write(f'# tests/speed_check.py --store: the second repeat\'s {what}; commit {commit}; {time.strftime("%Y-%m-%d")}\n')
                f.write(f'# sclk {sclk[0]}\n')
                for p in values:
                    f.write(f'{p} {values[p]:.3f}\n')
        print(f'#   {BASELINE} written: mean {mean:.2f} t/s' + (f' (it was {sum(base.values()) / len(base):.2f})' if base else ''))
        print(f'#   {PRE_BASELINE} written: ' + ', '.join(f'{p} {v:.2f}' + (f' (it was {pre_base[p]:.2f})' if p in pre_base else '') for p, v in pre_tps.items()))
    else:
        if not base:
            check(False, f'mean {mean:.2f} t/s; no baseline ({BASELINE}): --store writes it')
        else:
            bm = sum(base.values()) / len(base)
            d = mean / bm - 1
            word = 'slower' if d < -TOL else 'faster: --store makes it the baseline' if d > TOL else 'the same within 2%, no difference claimed'
            check(d >= -TOL, f'generation: mean {mean:.2f} t/s against the baseline\'s {bm:.2f}: {d:+.1%}, {word}')
        for p, v in pre_tps.items():
            if p not in pre_base:
                check(False, f'the prompt {p}: {v:.2f} t/s; no baseline ({PRE_BASELINE}): --store writes it')
                continue
            d = v / pre_base[p] - 1
            word = 'slower' if d < -TOL else 'faster: --store makes it the baseline' if d > TOL else 'the same within 2%, no difference claimed'
            check(d >= -TOL, f'the prompt {p} ({pre2[p]["prompt"]["tokens"]} tokens): {v:.2f} t/s against the baseline\'s {pre_base[p]:.2f}: {d:+.1%}, {word}')
    if failed:
        print(f'# the records and outputs: {out}/, {pre_out}/')
        print('# next: scripts/records.py on these records against an earlier run\'s (docs/record.md); where a step\'s time went:\n'
              '#   --trace FILE on the slower prompt and scripts/trace_critpath.py, against the same from the last good commit;\n'
              '#   for the prompt: --profile and scripts/trace_prefill.py (docs/prefill.md)')
    print('FAILED' if failed else 'all checks passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
