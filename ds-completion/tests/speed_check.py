#!/usr/bin/env python3
"""Tokens per second against stored baselines, and the table of them by commit (README steps 190, 225):
`scripts/check.py speed`.

  python3 tests/speed_check.py [--out DIR] [--store]        exit code 1 if slower, or if an output differs

Three sets of runs, each prompt once in a fresh process, after one run that is not measured (a long prompt of 1,989 tokens:
the first GPU run after a boot is not a measurement). A run needs the model in the page cache: scripts/check.py reads what is
missing before this check (scripts/model_cache.py). A prompt that still read more than 8 MB from storage runs once more, and its last run counts.
(Until 2026-12-24 every prompt ran twice and the first was a warm-up, from the time before model_cache.py; in the
last 30 runs of that kind the two passes' means differed by 1.0% at most and neither read from storage.)
- Generation, the measurement the documents quote, unchanged: the eight held-out prompts with
  the fastest settings (tests/data/speed/heldout.matrix: placement, adaptive cache with
  --cache-wait, the draft and speculation, --split-head since step 377, --canon). ~8 minutes, most of it the 8 starts (longer when the
  registration is slow: scripts/model_cache.py).
- Prompt processing (step 225): three long prompts, 1,989, 6,106 and 30,504 tokens, on the fastest prompt
  path (tests/data/speed/prefill.matrix: --canon --prefill-load without the adaptive cache: with it generation
  starts slower, step 230; so their generation is the plain loop's). ~3 minutes. The longest is the one
  that runs the indexer's two-level selection and shows what grows with the square of the length.
- The long prompts as a chat turn with the fastest settings (tests/data/speed/long.matrix: the cache, the draft,
  --prefill-load), 6,109 and 30,507 tokens: the prompt's speed with the cache's loads and the reply's
  speed at a long context. ~4 minutes. Their outputs are checked; their speeds are printed and recorded,
  with no verdict until their spread from run to run is known.

- The longer of the two once more in an engine whose first request was a short one, as a server's or a chat's is: at most 5%
  slower than as the first (step 380: it was 12%, and every other run here starts an engine for its prompt). ~2 minutes.

Verdict for generation, on the mean of the prompts against tests/data/speed/baseline.tsv:
  slower by more than 2%   FAIL
  within 2%                the same (run to run the mean moves ~0.5%; no difference is claimed)
  faster by more than 2%   ok, and it says so: --store makes it the baseline
Per prompt the difference is printed, and marked beyond 5%: a single prompt moves more than the mean.
For prompt processing the same 2% rule per prompt against tests/data/speed/prefill.tsv (the
lengths have different limits, so no mean; run to run a prompt moves 0.2-0.7%). The prompt of 1,989 tokens
has 3%: its loads wait for the CPU's copies, and it moves by 2.5% either way with nothing changed (step 371).
--store writes only what moved: the generation baseline when the mean differs by more than 2%, a
prompt's when it does or has none. A baseline that is "the same" stays, so that runs do not walk it.
Not a measurement, and so a failure whatever the numbers: a GPU clock level other than the
baseline's, or a prompt that read more than 8 MB from storage in its second run too: the held-out ones while
generating, the long ones also in the prompt (a cold pass reads 17-77 MB per held-out prompt; a warm one 0 to ~1 MB).
Every output must also be the stored bytes (results/1214/ref/heldout/,
results/1214/ref/prefill/plain-canon-1-<prompt>.out, fastest-chat-<prompt>.out): a faster wrong answer is not a result.

The table: a run that is a measurement (the outputs, the clock and the reads right; slower or
faster) appends the last run of every prompt to results/speed/history.tsv, one line per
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
MATRIX, STORED_OUT, BASELINE = 'tests/data/speed/heldout.matrix', 'results/1214/ref/heldout', 'tests/data/speed/baseline.tsv'
PRE_MATRIX, PRE_STORED_OUT, PRE_BASELINE = 'tests/data/speed/prefill.matrix', 'results/1214/ref/prefill/plain-canon-1-', 'tests/data/speed/prefill.tsv'
LONG_MATRIX, LONG_STORED_OUT = 'tests/data/speed/long.matrix', 'results/1214/ref/prefill/fastest-chat-'
HISTORY = 'results/speed/history.tsv'
ENGINE = ['src', 'apps', 'tools', 'Makefile', 'placements']  # what a binary and its runs are made of: a difference here is a "+" after the commit
TOL, TOL_PROMPT, READ_MAX = 0.02, 0.05, 8 << 20
TOL_AFTER_SHORT = 0.05  # the prompt p30k after a short request against the same as an engine's first (step 380: it was 12% slower)
TOL_PRE = {'p6000': 0.03}  # a long prompt whose speed moves more than TOL by itself (step 371); its baseline is a mean of many runs
HISTORY_HEAD = (
    '# The last repeat of every prompt of tests/speed_check.py (scripts/check.py speed), a line per prompt and run (README step 225).\n'
    '# set: heldout = the eight held-out prompts with the fastest settings for generation; prefill = long prompts on the fastest prompt path;\n'
    '# long (since step 357) = long prompts as a chat turn with the fastest settings, and the reply after each.\n'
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
    text = open(out + '/matrix.txt').read()
    again = text.find('\n# scripts/run_matrix.py ')  # a prompt that ran again (run_matrix.py --resume) left a second header and copy
    lines = (text if again < 0 else text[:again]).split('\n')
    commit, sclk, date = re.search(r'; commit (\S+), sclk (.*), (\S+)$', lines[0]).groups()
    words = [w for l in lines if l.startswith(('base ', 'config ')) for w in l.split()[2 if l.startswith('config ') else 1:]]
    flags = [w for i, w in enumerate(words) if not w.startswith('$') and w not in ('--rt', '--placement') and not (i and words[i - 1] == '--placement')]
    return commit, sclk.replace(' ', ','), date, ' '.join(flags)


def last_runs(out):
    """{prompt: the record of its last run} of a directory of runs"""
    recs = {}
    for f in sorted(glob.glob(out + '/*.json'), key=lambda f: int(f[:-5].rsplit('-', 1)[1])):
        r = json.load(open(f))
        recs[r['label']['prompt']] = r
    return dict(sorted(recs.items()))


def read_from_storage(name, r):
    """bytes a run read while it was measured: a held-out prompt's number is its generation's, a long one's also the prompt's"""
    return r['read_bytes']['gen'] + (0 if name == 'heldout' else r['read_bytes']['prompt'])


def measure(out, name, matrix):
    """every prompt of the matrix once, then once more those that read from storage; -> run_matrix.py's exit code"""
    cmd = [sys.executable, 'scripts/run_matrix.py', matrix, '--keep-out', '--out', out]
    rc = subprocess.run(cmd + ['--reps', '1']).returncode
    cold = [p for p, r in last_runs(out).items() if read_from_storage(name, r) > READ_MAX] if rc == 0 else []
    if cold:
        print(f'#   read more than {READ_MAX >> 20} MB from storage, once more: {", ".join(cold)}', flush=True)
        rc = subprocess.run(cmd + ['--reps', '2', '--resume', '--prompts', ','.join(cold)]).returncode
    return rc


def after_short(path):
    """the seconds of the prompt p30k as a chat turn in an engine whose first request was a short one (step 380); kept in `path`"""
    if not os.path.exists(path):
        import engine
        text = open('prompts/ds-completion-readme-ddf9b43.md', encoding='utf-8').read()
        engine.CONFIGS['serving'] = engine.CONFIGS['full'] + ['--prefill-load']
        e = engine.Engine('serving')
        first = e.request('gen n=60', engine.render('chat', 'Name five rivers.'))
        r = first and e.request('gen n=1', engine.render('chat', text))
        rc = e.close()
        if not r or rc != 0:
            print(f'#   the prompt after a short request: no reply ({e.said}), exit code {rc}')
            return None
        with open(path, 'w') as f:
            f.write(r.end['prompt_s'] + '\n')
    return float(open(path).read())


def history_rows(out, name, fresh):
    commit, sclk, date, flags = run_header(out)
    if commit.endswith('+changes'):  # run_matrix.py says it of any tracked file; the engine's own decide
        clean = fresh and subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--'] + ENGINE).returncode == 0
        commit = commit[:-len('+changes')] + ('' if clean else '+')
    rows = []
    for r in last_runs(out).values():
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
    pre_out, long_out = out.rstrip('/') + '-prefill', out.rstrip('/') + '-long'
    fresh = {}
    sets = ((out, 'heldout', MATRIX), (pre_out, 'prefill', PRE_MATRIX), (long_out, 'long', LONG_MATRIX))
    if not any(glob.glob(o + '/*.json') for o, _, _ in sets):
        print('#   one run that is not measured', flush=True)
        warm = out.rstrip('/') + '-warmup'
        rc = subprocess.run([sys.executable, 'scripts/run_matrix.py', PRE_MATRIX, '--reps', '1', '--prompts', 'p6000', '--out', warm]).returncode
        if rc != 0:
            print(f'FAIL  the first run failed (scripts/run_matrix.py, exit code {rc}): see {warm}/')
            return 1
    for o, name, matrix in sets:
        fresh[o] = not glob.glob(o + '/*.json')
        if fresh[o]:
            rc = measure(o, name, matrix)
            if rc != 0:
                print(f'FAIL  a run failed (scripts/run_matrix.py, exit code {rc}): see {o}/')
                return 1
    print('#   the prompt p30k once more, after a short request in the same engine', flush=True)
    after_s = after_short(long_out + '-after-short.txt')
    recs = [json.load(open(f)) for f in sorted(glob.glob(out + '/*.json'))]
    pre_recs = [json.load(open(f)) for f in sorted(glob.glob(pre_out + '/*.json'))]
    long_recs = [json.load(open(f)) for f in sorted(glob.glob(long_out + '/*.json'))]
    failed = 0

    def check(ok, what):
        nonlocal failed
        failed += not ok
        print(('ok    ' if ok else 'FAIL  ') + what, flush=True)

    # the outputs: every one the stored bytes
    for o, stored, n_recs in ((out, STORED_OUT + '/', len(recs)), (pre_out, PRE_STORED_OUT, len(pre_recs)), (long_out, LONG_STORED_OUT, len(long_recs))):
        bad = []
        for f in sorted(glob.glob(o + '/*.out')):
            prompt = os.path.basename(f)[:-4].split('-', 1)[1].rsplit('-', 1)[0]
            if not os.path.exists(f'{stored}{prompt}.out') or open(f, 'rb').read() != open(f'{stored}{prompt}.out', 'rb').read():
                bad.append(os.path.basename(f))
        n_out = len(glob.glob(o + '/*.out'))
        check(not bad and n_out == n_recs, f'{n_out - len(bad)} of {n_out} outputs are the stored bytes ({stored}*)' + (f'; not: {", ".join(bad)}' if bad else ''))

    held, pre, long_ = (last_runs(o) for o, _, _ in sets)
    tps = {p: r['counters']['gen_tps'] for p, r in held.items()}
    mean = sum(tps.values()) / len(tps)
    sclk = sorted({json.dumps(r['env'].get('gpu_sclk')) for r in recs + pre_recs + long_recs})
    read = max(read_from_storage(name, r) for (_, name, _), s in zip(sets, (held, pre, long_)) for r in s.values())
    base, base_sclk = read_base(BASELINE)
    print(f'#   prompt          t/s   baseline   difference')
    for p in tps:
        d = tps[p] / base[p] - 1 if p in base else None
        print(f'    {p:12s} {tps[p]:6.2f}   {base.get(p, float("nan")):8.2f}   {"" if d is None else f"{d:+7.1%}"}{"  <- beyond 5%" if d is not None and abs(d) > TOL_PROMPT else ""}')
    pre_tps = {p: r['counters']['prompt_tps'] for p, r in pre.items()}
    pre_base, pre_base_sclk = read_base(PRE_BASELINE)
    print(f'#   the prompt, {" ".join(run_header(pre_out)[3].split())}')
    print(f'#   prompt        tokens     t/s   baseline   difference     (generation t/s)')
    for p in pre_tps:
        d = pre_tps[p] / pre_base[p] - 1 if p in pre_base else None
        print(f'    {p:12s} {pre[p]["prompt"]["tokens"]:6d}  {pre_tps[p]:6.2f}   {pre_base.get(p, float("nan")):8.2f}   {"" if d is None else f"{d:+7.1%}"}       '
              f' ({pre[p]["counters"]["gen_tps"]:.2f})')
    print(f'#   the prompt as a chat turn and its reply, {" ".join(run_header(long_out)[3].split())}: recorded, no verdict')
    print(f'#   prompt        tokens  prompt t/s   reply tokens   reply t/s')
    for r in long_.values():
        c = r['counters']
        print(f'    {r["label"]["prompt"]:12s} {r["prompt"]["tokens"]:6d}  {c["prompt_tps"]:10.2f}   {c["gen_tokens"]:12d}   {c["gen_tps"]:9.2f}')
    want_sclk = {s for s in (base_sclk, pre_base_sclk) if s}
    check(len(sclk) == 1 and want_sclk <= {sclk[0]}, f'the GPU clock level: {", ".join(sclk)}' + (f' (the baselines\': {", ".join(sorted(want_sclk))})' if want_sclk else ''))
    check(read <= READ_MAX, f'the runs that count read at most {read / 1e6:.1f} MB from storage (over 8 MB: not a measurement, run it again)')
    if not failed:  # a measurement, whatever it says: into the table
        n = history_append(history_rows(out, 'heldout', fresh[out]) + history_rows(pre_out, 'prefill', fresh[pre_out]) + history_rows(long_out, 'long', fresh[long_out]))
        print(f'#   {HISTORY}: {n} lines added' + ('' if n else ' (these runs are in it)'), flush=True)
        page = subprocess.run([sys.executable, 'scripts/speed_page.py'], capture_output=True, text=True)
        print('#   ' + (page.stdout.strip() or 'scripts/speed_page.py failed: ' + page.stderr.strip()[-300:]), flush=True)
    else:
        print(f'#   not a measurement: nothing added to {HISTORY}')
    first_s = long_['p30k']['prompt']['tokens'] / long_['p30k']['counters']['prompt_tps']
    check(after_s is not None and after_s <= first_s * (1 + TOL_AFTER_SHORT),
          f'the prompt p30k after a short request: {after_s or float("nan"):.2f} s against {first_s:.2f} as an engine\'s first (at most {TOL_AFTER_SHORT:.0%} more)')
    bm = sum(base.values()) / len(base) if base else None
    moved = lambda v, b, tol=TOL: b is None or abs(v / b - 1) > tol
    if store and not failed:  # only what moved: a baseline that is "the same" stays
        commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
        head = lambda what: f'# tests/speed_check.py --store: {what}; commit {commit}; {time.strftime("%Y-%m-%d")}\n# sclk {sclk[0]}\n'
        if moved(mean, bm):
            with open(BASELINE, 'w') as f:
                f.write(head('generation speed (t/s) per held-out prompt') + ''.join(f'{p} {v:.3f}\n' for p, v in tps.items()))
            print(f'#   {BASELINE} written: mean {mean:.2f} t/s' + (f' (it was {bm:.2f})' if base else ''))
        else:
            print(f'#   {BASELINE} kept: mean {mean:.2f} t/s is within 2% of its {bm:.2f}')
        new_pre = {p: v if moved(v, pre_base.get(p), TOL_PRE.get(p, TOL)) else pre_base[p] for p, v in pre_tps.items()}
        if new_pre != {p: pre_base.get(p) for p in pre_tps}:
            with open(PRE_BASELINE, 'w') as f:  # (the header's commit: the last one that moved a prompt)
                f.write(head('prompt speed (t/s) per long prompt, --canon --prefill-load; a prompt within 2% of its baseline (p6000: 3%) keeps it')
                        + ''.join(f'{p} {v:.3f}\n' for p, v in new_pre.items()))
        print(f'#   {PRE_BASELINE}: ' + ', '.join(f'{p} {new_pre[p]:.2f}' + (' kept' if p in pre_base and new_pre[p] == pre_base[p] else f' (it was {pre_base[p]:.2f})' if p in pre_base else ' (new)') for p in pre_tps))
    else:
        if not base:
            check(False, f'mean {mean:.2f} t/s; no baseline ({BASELINE}): --store writes it')
        else:
            d = mean / bm - 1
            word = 'slower' if d < -TOL else 'faster: --store makes it the baseline' if d > TOL else 'the same within 2%, no difference claimed'
            check(d >= -TOL, f'generation: mean {mean:.2f} t/s against the baseline\'s {bm:.2f}: {d:+.1%}, {word}')
        for p, v in pre_tps.items():
            if p not in pre_base:
                check(False, f'the prompt {p}: {v:.2f} t/s; no baseline ({PRE_BASELINE}): --store writes it')
                continue
            d, tol = v / pre_base[p] - 1, TOL_PRE.get(p, TOL)
            word = 'slower' if d < -tol else 'faster: --store makes it the baseline' if d > tol else f'the same within {tol:.0%}, no difference claimed'
            check(d >= -tol, f'the prompt {p} ({pre[p]["prompt"]["tokens"]} tokens): {v:.2f} t/s against the baseline\'s {pre_base[p]:.2f}: {d:+.1%}, {word}')
    if failed:
        print(f'# the records and outputs: {out}/, {pre_out}/, {long_out}/')
        print('# next: scripts/records.py on these records against an earlier run\'s (docs/record.md); where a step\'s time went:\n'
              '#   --trace FILE on the slower prompt and scripts/trace_critpath.py, against the same from the last good commit;\n'
              '#   for the prompt: --profile and scripts/trace_prefill.py (docs/prefill.md)')
    print('FAILED' if failed else 'all checks passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
