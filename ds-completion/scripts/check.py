#!/usr/bin/env python3
"""The checks of this repository as a few fixed runs (docs/testing.md, "What to run"; README step 186).

  scripts/check.py unit        no model files, 10 s
  scripts/check.py default     unit, then the checks with the model: after every change to what the engine runs
  scripts/check.py speed       tokens per second against baselines: generation on the held-out prompts, the prompt on three long ones (to 30,504
                               tokens), and two of them with the fastest settings (recorded); a line per prompt into results/speed/history.tsv
                               (16-30 min: eleven starts wait for the registration)
  scripts/check.py session     a real coding session of 41 requests again, to 257,000 tokens of context, every reply against the logged one (~35 min): when
                               the person asks for it; it needs the session's file, which is private and not in git (tests/session_check.py)
  scripts/check.py complete    default, then everything else with a verdict, then speed: when the person asks for it (72 min right after a boot, step 210)
  scripts/check.py default|speed|complete --store    the same, and what the checks gave becomes what is expected

default has two halves after unit. The arithmetic (README step 187): the runtime's logits on
golden token sequences (12, 202 and 1,102 tokens; tests/data/e2e/), each file's sha256 against tests/data/e2e/expected.txt. And what stands around the arithmetic in the
product (steps 188, 205-206; tests/cases_check.py default): one engine with the fastest settings
takes the held-out prompts, sampled ones and a second turn, every reply's token ids against
tests/data/cases/expected.json, and a second engine a long prompt with its experts loaded
(--prefill-load without a cache, step 249); then one interactive session in a fresh process, and the
prompt's tokens of --chat, --think, -i and a raw prompt for a text that spells special tokens (tests/outputs_check.py, step 340).
speed (step 190; tests/speed_check.py) is the measurement the documents quote: each held-out
prompt once in a fresh process, their mean against tests/data/speed/baseline.tsv.
Since step 225 also the prompt's speed: three long prompts with --prefill-load, each against
tests/data/speed/prefill.tsv; then two of them as chat turns with the fastest settings, recorded
(tests/data/speed/long.matrix); and every prompt's last run goes into results/speed/history.tsv,
the table by commit that scripts/speed_page.py makes a page of.
complete (step 190) adds what default leaves out: the logits at 20,000 tokens;
the request test in both modes; six sessions; more cases (steps 205, 207, 208: on default's
engine the other six held-out prompts sampled and the sessions' conversations as single prompts;
sampling across the loops, on that engine and four more; three matrices and ten single runs, 59
processes, until then); two sampled runs with the flags on the command line; a 2,731-token prompt from a file.
(Until step 193 default and complete also ran a second implementation, the CPU reference path,
removed in steps 192-194.)
Not in any run: what has no verdict (the per-layer tables, the draft against the reference,
traces) and ref/check_weights.py, which reads the checkpoint over the network (docs/testing.md).
--store is for a change that is meant to move the logits or the outputs (a toolchain, the
numerics): only after the difference was compared with the reference (ref/compare_logits.py).
It prints old and new; a greedy reply that is not the project's reference is never stored.
What says where a difference is (ds-test's per-layer table, traces) is not part of any run: a
failed check names the command to run next.

A run is a fixed list: there is nothing to choose. It first builds everything (make, make HIP=1:
a stale program is a wrong verdict), then, for the runs with the model, reads into the page cache
what is not there and reads again a shard whose pages would register slowly with the GPUs
(scripts/model_cache.py, README step 204: a preparation, not a check), then runs each check and
prints one line per check:

  ok    <name>  <seconds>
  FAIL  <name>  <seconds>   and where its output is, and what to run next

and "all checks passed" or "FAILED" at the end. Exit code 1 if the build or a check failed.
Progress: a line when a check starts, and for the checks that take minutes (the ones that load
the model more than once or serve many requests) their own lines as they come, indented, so
this run's output alone says where it is.
The checks without the GPUs and the model's weights run beside the others, all from the start (BESIDE).
Every check's output is kept in data/check/<run>-<time>/ (data/ is not in git).
"""
import concurrent.futures
import os
import subprocess
import sys
import time

import hashlib

import model_cache

HOME = os.path.expanduser('~')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY_REF = HOME + '/venvs/ds-ref/bin/python'               # torch: the reference's own top-k (ref/check_topk.py)
# the model's chat format, which the server test renders with: each release's own
ENCODING = [HOME + f'/llms/DeepSeek-V4.1-Flash-{r}/official/encoding/encoding.py' for r in ('1214', '1017')]

sys.path.insert(0, os.path.join(ROOT, 'tests'))
from engine import D as DRAFT, F8, M as MODEL  # noqa: E402  (the model's files: tests/engine.py has their paths)
EXPECTED = 'tests/data/e2e/expected.txt'  # lines: <key> <sha256>


def logits(name):
    """ds-test --e2e on a cut golden set (ref/trim_golden.py): the runtime's logits of every step, as bytes;
    --canon: the numerics everything else runs with, here with every expert on the CPU (the same bytes with a placement: step 365)"""
    cmd = ['bin-hip/ds-test', '-m', MODEL, '-g', f'tests/data/e2e/{name}', '--runtime', F8, '--canon', '--e2e', '{out}']
    then = (f'how far from the reference: {PY_REF.replace(HOME, "~")} ref/compare_logits.py data/ref-1214/{name}.pt <the file>; '
            f'which layer: {cmd[0]} -m $M -g data/golden-1214/{name} --runtime $F8 --canon against the same from the last good commit')
    return (f'logits, the runtime, {name}', cmd, [MODEL, F8], then, f'runtime/{name}')


# (name, command, the files outside the repository it needs, what to run next if it fails[, the key in
# EXPECTED of the file the command writes at {out}])
UNIT = [
    ('fakequant: the rounding ops against the reference\'s, bit for bit', ['bin/test-fakequant'], [],
     'its output names the first values that differ; the functions are in src/fakequant.cpp'),
    ('sampler: temperature, top-p, one seed one sequence', ['bin/test-sampler'], [],
     'its output names the check; src/sampler.cpp'),
    ('top-k: the selection kernels against torch and the reference', [PY_REF, 'ref/check_topk.py'], [PY_REF],
     'its output names the case; src/kernels.hip (k_topk, k_candidate_blocks)'),
    ('kernels: M tokens per launch against one, bit for bit', ['bin-hip/bench-kernels', '--bitwise'], [],
     'its output names the kernel; src/kernels.hip'),
    ('indexer: the selections inside the candidate blocks against every key scored and masked', ['bin-hip/bench-index-cands', '0'], [],
     'its output has the count of keys and of queries; k_index_topk_in_candidates_m, src/kernels.hip (step 389)'),
    ('selection: 512 of a row of scores, long rows in chunks, against one block a row', ['bin-hip/bench-topk', '0'], [],
     'its output has the count of keys and of queries and the kind of scores; k_topk_m, src/kernels.hip (step 390)'),
    ('greedy rows: the first, the second and the hash of a row of logits, whole and in parts', ['bin-hip/test-row-picks'], [],
     'its output names the check; k_pick_rows, src/kernels.hip, and src/row_hash.h (the token record)'),
    ('token records: tests/token_diff.py finds the first difference', [sys.executable, 'tests/token_diff.py', '--self-test'], [],
     'tests/token_diff.py'),
    ('a logged request again: the verdicts of scripts/rerun_request.py', [sys.executable, 'scripts/rerun_request.py', '--self-test'], [],
     'scripts/rerun_request.py'),
    ('registers: the prompt\'s fp8 kernel keeps none in memory', [sys.executable, 'tests/kernel_regs_check.py'], [],
     'its output names the kernel; the empty asm statements in src/fp8_gemv.hip (step 363)'),
    ('server: ds_server.py against a fake engine', [sys.executable, 'tests/test_server.py'], ENCODING,
     'its output names the check; server/ds_server.py'),
    ('boot: the scripts and the installer of scripts/boot, against a stand-in for /sys', [sys.executable, 'tests/boot_test.py'], [],
     'its output names the check; scripts/boot'),
    ('session trace: scripts/session_trace.py on a made-up session', [sys.executable, 'tests/session_trace_test.py'], [],
     'its output names the check; scripts/session_trace.py'),
    ('trace: scripts/trace_cover.py on a made-up run', [sys.executable, 'scripts/trace_cover.py', '--self-test'], [],
     'its output names the check; scripts/trace_cover.py'),
    ('trace: scripts/trace_compare.py on made-up traces', [sys.executable, 'scripts/trace_compare.py', '--self-test'], [],
     'its output names the check; scripts/trace_compare.py'),
    ('status: the speeds in README.md and docs/timing.md are the stored ones', [sys.executable, 'tests/status_check.py'], [],
     'its output names the number and both values; the status in README.md is where it is changed'),
]
PY = sys.executable
FULL = [MODEL, F8, DRAFT]
LOGITS = [logits('hello-fp32'), logits('readme200'), logits('readme1100')]


def cases(run):
    """tests/cases_check.py: complete's run has default's cases too, on the same engines"""
    what = {'default': 'the held-out prompts, sampled ones, a second turn', 'complete': 'default\'s, the held-out prompts sampled, sampling across the loops, the sessions\' conversations as single prompts'}[run]
    return (f'cases: replies on one engine per configuration ({what})', [PY, 'tests/cases_check.py', run], FULL,
            'its output names the case and the first token that differs, and says how to narrow it down')


SESSION = ('session: one interactive session in a fresh process, and a user\'s text that spells special tokens', [PY, 'tests/outputs_check.py'], FULL,
           'its output says where what the session printed is, and the command')
TOKENS = ('tokens: a prompt\'s ids against the reference tokenizer\'s, with and without spans', [PY, 'tests/tokenize_check.py'], [MODEL],
          'its output shows the prompt and where the ids part; src/prompt_tokens.cpp')
MOVES = ('moves: the experts around a long prompt and a cancelled one, every slot in use and no expert in two', [PY, 'tests/moves_check.py'], FULL,
         'its output names the line of data/moves-check/moves.log')
DEFAULT = UNIT + [TOKENS] + LOGITS + [cases('default'), MOVES, SESSION]
SPEED = [('speed: the held-out prompts and the long prompts in fresh processes', [PY, 'tests/speed_check.py'], FULL,
          'its output has each prompt against its baseline and says how to look further')]
LONG_SESSION = [('session: a real session of 41 requests to 257,000 tokens of context', [PY, 'tests/session_check.py'], FULL,
                 'its output names the request, the first token with other logits, what the same engine gives after it, and the command that tells a changed computation from a fault that comes and goes')]
PROD = ['bin-hip/ds-completion', '-m', MODEL, '--rt', F8, '--placement', 'placements/study30.txt', '--canon']
CACHE = ['--cache-loads', '800', '--cache-period', '8', '--cache-wait']
COMPLETE = UNIT + [TOKENS] + LOGITS + [cases('complete'), MOVES, SESSION] + [
    logits('readme20k-s'),
    ('requests: the protocol on one engine, with speculation', [PY, 'tests/requests_test.py'], FULL, 'its output names the check; docs/requests.md'),
    ('requests: the same in the plain loop', [PY, 'tests/requests_test.py', '--no-spec'], [MODEL, F8], 'its output names the check'),
    ('sessions: six interactive sessions', [PY, 'tests/sessions_check.py'], FULL, 'its output names the session and where what it printed is'),
    # (until step 207 two matrices of 33 processes were here, results/sampler/plain.matrix and step151/spec.matrix: now cases.
    #  Two of their runs stay as processes: what a request does not pass through is the command line's --temp, --top-p, --seed and -p)
    ('a sampled run from the command line, with speculation and the cache', [PY, 'tests/record_check.py', 'fnv1a64:8a5a83f076edc552'] + PROD + CACHE + ['--dspark', DRAFT, '--spec',
     '--chat', '-p', 'What are the differences between TCP and UDP, and when would you choose each?', '-n', '300', '--temp', '1', '--top-p', '0.95', '--seed', '1'],
     FULL, 'the case full/s1/tcp-udp of tests/cases_check.py (the same reply by a request): if it passes, the difference is in the command line\'s path'),
    ('a sampled run from the command line, the plain loop, top-p 1', [PY, 'tests/record_check.py', 'fnv1a64:1b1e929932cfa739'] + PROD + [
     '--think', '-p', 'A triangle has sides 13, 14 and 15. Find its area, its inradius and its circumradius.', '-n', '500', '--temp', '1', '--seed', '1'],
     [MODEL, F8], 'the case plain/s1-p1/geometry of tests/cases_check.py (the same reply by a request)'),
    # (until step 205 a matrix of 16 processes, results/sampler/spec-heldout.matrix, was here: its sampled half is cases', its greedy half cases' and speed's)
    ('a long prompt from a file: 2,731 tokens in chunks of 512', [PY, 'tests/record_check.py', 'fnv1a64:44f0fd08f1213cc5'] + PROD + ['-f', 'tests/data/long-prompt.txt', '-n', '40'],
     [MODEL, F8], 'the logits check on readme1100 (the same chunks); then the prompt cut shorter'),
] + SPEED
RUNS = {'unit': UNIT, 'default': DEFAULT, 'speed': SPEED, 'session': LONG_SESSION, 'complete': COMPLETE}
WAITS = {'default': 2, 'speed': 11, 'session': 1, 'complete': 24}  # the starts of a run that wait for the registration of the expert tensors
LIVE = ('outputs_check.py', 'speed_check.py', 'requests_test.py', 'sessions_check.py', 'matrix_check.py', 'cases_check.py', 'session_check.py')  # long: their lines are shown as they come
# the checks that use neither the GPUs nor many threads: started together at the beginning, beside the others (their lines come as
# they end). Before the first check whose engine's replies are timed (cases, moves, speed), the run waits for all of them
BESIDE = ('test-fakequant', 'test-sampler', 'kernel_regs_check.py', 'test_server.py', 'boot_test.py', 'session_trace_test.py', 'status_check.py', 'tokenize_check.py', 'token_diff.py', 'rerun_request.py', 'trace_cover.py', 'trace_compare.py')
TIMED = ('cases_check.py', 'moves_check.py', 'speed_check.py', 'session_check.py')
STORING = ('speed_check.py', 'cases_check.py')  # the checks that keep their own expectation and take --store


def is_a(cmd, programs):
    return any(c.endswith(programs) for c in cmd)


def expected():
    return dict(l.split() for l in open(EXPECTED) if l.strip() and not l.startswith('#')) if os.path.exists(EXPECTED) else {}


def sclk():
    out = []
    for c in range(4):
        try:
            star = [l for l in open(f'/sys/class/drm/card{c}/device/pp_dpm_sclk') if '*' in l]
            out.append(star[0].split(':')[0].strip() if star else '?')
        except OSError:
            out.append('-')
    return ','.join(out)


def main():
    store = '--store' in sys.argv[2:]
    if len(sys.argv) < 2 or sys.argv[1] not in RUNS or [a for a in sys.argv[2:] if a != '--store']:
        print(__doc__.split('\n\n')[1], file=sys.stderr)
        return 2
    run = sys.argv[1]
    os.chdir(ROOT)
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', '.']).returncode != 0
    out = f'data/check/{run}-{time.strftime("%Y%m%d-%H%M%S")}'
    os.makedirs(out)
    print(f'# scripts/check.py {run}; commit {commit}{"+changes" if dirty else ""}; sclk {sclk()}; {time.strftime("%Y-%m-%d %H:%M")}; outputs in {out}/', flush=True)

    t_all = time.monotonic()
    for name, cmd in (('make', ['make', '-j16']), ('make HIP=1', ['make', '-j16', 'HIP=1'])):
        t0 = time.monotonic()
        log = f'{out}/build-{"hip" if "HIP=1" in cmd else "cpu"}.txt'
        rc = subprocess.run(cmd, stdout=open(log, 'w'), stderr=subprocess.STDOUT).returncode
        print(f'{"ok  " if rc == 0 else "FAIL"}  build: {name}  {time.monotonic() - t0:.1f} s' + ('' if rc == 0 else f'   see {log}'), flush=True)
        if rc != 0:
            print('FAILED (the build: no check was run)')
            return 1

    if run in WAITS and os.path.exists(MODEL):  # the model in the page cache, and in a state that registers fast (step 204)
        t0 = time.monotonic()
        print('..    the model\'s files in the page cache (scripts/model_cache.py)', flush=True)
        model_cache.prepare(WAITS[run], MODEL, lambda s: print('      | ' + s, flush=True))
        print(f'ok    the model\'s files in the page cache  {time.monotonic() - t0:.1f} s', flush=True)

    want, stored = expected(), {}

    def one(i, name, cmd, needs, then, *key):
        """runs a check; -> (whether it passed, the lines that say so)"""
        log = f'{out}/{i + 1:02d}-{name.split(":")[0].replace(" ", "-").replace(",", "")}.txt'
        made = log[:-4] + '.f32'
        cmd = [c.replace('{out}', made) for c in cmd] + (['--store'] if store and is_a(cmd, STORING) else [])
        missing = [f for f in needs if not os.path.exists(f)]
        lines = []
        t0 = time.monotonic()
        if missing:  # a check that cannot run has not passed
            open(log, 'w').write('missing: ' + ', '.join(missing) + '\n')
            rc = 1
        else:
            live = is_a(cmd, LIVE)
            if not is_a(cmd, BESIDE):
                print(f'..    {name}' + (f'  ({time.strftime("%H:%M")}; its lines follow, all of its output: {log})' if live else ''), flush=True)
            with open(log, 'w') as f:
                f.write('# ' + ' '.join(c.replace(HOME, '~') for c in cmd) + '\n')
                f.flush()
                child = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUNBUFFERED='1'))
                for line in child.stdout:
                    f.write(line.decode(errors='replace'))
                    f.flush()
                    if live:
                        print('      | ' + line.decode(errors='replace').rstrip('\n')[:200], flush=True)
                rc = child.wait()
        why = "missing: " + ", ".join(missing) if missing else "exit code " + str(rc)
        if rc == 0 and key:  # the file the check wrote, against the expected hash
            got = hashlib.sha256(open(made, 'rb').read()).hexdigest()
            stored[key[0]] = got
            if want.get(key[0]) != got and not store:
                rc, why = 1, f'sha256 {got[:16]}..., expected {(want.get(key[0]) or "nothing stored")[:16]}... ({EXPECTED}); the file is kept: {made}'
            elif want.get(key[0]) != got:
                lines.append(f'      stored: {key[0]} {(want.get(key[0]) or "-")[:16]}... -> {got[:16]}...')
            if rc == 0:
                os.remove(made)  # (kept only when it is not what was expected)
        lines.append(f'{"ok  " if rc == 0 else "FAIL"}  {name}  {time.monotonic() - t0:.1f} s')
        if rc != 0:
            lines += [f'      {why}', f'      output: {log}', f'      next: {then}']
        print('\n'.join(lines), flush=True)  # (one call: the checks that run beside this one print too)
        return rc == 0

    checks = list(enumerate(RUNS[run]))
    with concurrent.futures.ThreadPoolExecutor(len(BESIDE)) as pool:
        beside = [pool.submit(one, i, *c) for i, c in checks if is_a(c[1], BESIDE)]
        passed = []
        for i, c in checks:
            if is_a(c[1], TIMED):
                concurrent.futures.wait(beside)
            if not is_a(c[1], BESIDE):
                passed.append(one(i, *c))
        passed += [b.result() for b in beside]
    failed = passed.count(False)
    if store and not failed and stored:
        want.update(stored)
        with open(EXPECTED, 'w') as f:
            f.write('# The sha256 of what each check of scripts/check.py writes: ds-test --e2e logits, [steps][n_vocab] f32,\n'
                    '# 16 threads, this toolchain (ROCm 6.3.4, the compilers of QUICKSTART.md). Written by check.py --store.\n')
            for k in sorted(want):
                f.write(f'{k} {want[k]}\n')
        print(f'      {EXPECTED} written: {len(want)} entries')
    print(f'{"FAILED: " + str(failed) + " of " + str(len(RUNS[run])) + " checks" if failed else "all checks passed"} ({time.monotonic() - t_all:.0f} s)')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
