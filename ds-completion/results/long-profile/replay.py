#!/usr/bin/env python3
"""A long conversation under a profiler: the logged session of tests/session_check.py on one engine, most replies cut to one token.

  python3 results/long-profile/replay.py OUT [--mode none|stat|record|rocprof] [--measure 2:300,8:1200,...] [--last N]

--measure: these requests get a reply of up to so many tokens, and a line each for the prompt and the reply in OUT/windows.tsv. The requests
between them only build the context: their prompts, joined up to 16,000 new tokens, with one token of reply. A cut reply is the beginning
of the logged one (one seed, one reply), so the next prompt still goes on from the context; a measured reply that is not is an error.
--mode stat: `perf stat --per-thread` for every window (stat-<request>-<phase>.txt). record: `perf record` from the first prompt to the last reply
(perf.data, times on CLOCK_MONOTONIC as in windows.tsv). rocprof: the engine under `rocprofv3 --kernel-trace` (OUT/roc/).
Between two requests it rests while a die is over 75 C (up to 3 minutes), and it stops when a clock falls (steps 378, 388).
windows.tsv has counts and times only; engine.txt and the traces stay out of git.
"""
import glob
import os
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../tests'))
import engine as eng  # noqa: E402
import session_check as sc  # noqa: E402

PERF = os.environ.get('DS_PERF', '/usr/lib/linux-tools/5.15.0-217-generic/perf')  # (the wrapper in /usr/bin wants one of the running kernel's version)
RP = '/opt/rocm-6.3.4/bin/rocprofv3'
EVENTS = 'task-clock,cycles:u,instructions:u,LLC-load-misses:u,dTLB-load-misses:u,branch-misses:u,page-faults,context-switches'
JOIN = 16000
now = time.monotonic_ns
HZ = os.sysconf('SC_CLK_TCK')


def hottest():
    return max(int(open(p).read()) // 1000 for p in glob.glob('/sys/class/drm/card[0-3]/device/hwmon/hwmon*/temp2_input'))


def proc(pid):
    """the process's user and system seconds, its minor and major faults, its resident GB"""
    f = open(f'/proc/{pid}/stat').read().rsplit(')', 1)[1].split()
    return int(f[11]) / HZ, int(f[12]) / HZ, int(f[7]), int(f[9]), int(f[21]) * 4096 / 1e9


def engine_pid(p):
    """the engine itself: under rocprofv3 it may be a child"""
    todo = [p]
    while todo:
        q = todo.pop()
        if os.readlink(f'/proc/{q}/exe').endswith('/ds-completion'):
            return q
        todo += [int(c) for c in open(f'/proc/{q}/task/{q}/children').read().split()]
    sys.exit('no engine process')


def main():
    a = sys.argv[1:]
    val = lambda n, d: a[a.index(n) + 1] if n in a else d
    out, mode, last = os.path.abspath(a[0]), val('--mode', 'none'), int(val('--last', 42))
    measure = dict(tuple(map(int, x.split(':'))) for x in val('--measure', '2:300,8:1200,16:300,25:300,35:1200,42:300').split(','))
    os.makedirs(out, exist_ok=True)
    os.chdir(eng.ROOT)
    if sc.sclk() != sc.CLOCK:
        sys.exit(f'clocks {sc.sclk()}')
    cmd = eng.CONFIGS['full'] + ['--prefill-load', '--max-ctx', '262144']
    if mode == 'rocprof':
        cmd = [RP, '--kernel-trace', '-d', out + '/roc', '-o', 'k', '--output-format', 'csv', '--'] + cmd
    eng.CONFIGS['profile'] = cmd
    e = eng.Engine('profile', out + '/engine.txt')
    if not e.ready:
        sys.exit('no start')
    pid = engine_pid(e.p.pid)
    print(f'# {mode}; {e.command()}; the start {e.load_s:.0f} s; {time.strftime("%F %T")}', flush=True)
    rec = None
    if mode == 'record':
        rec = subprocess.Popen([PERF, 'record', '-q', '-F', '299', '-k', 'CLOCK_MONOTONIC', '-e', 'cycles:u', '-o', out + '/perf.data', '-p', str(pid)])
        time.sleep(1)

    def stat(name):
        if mode != 'stat':
            return None
        p = subprocess.Popen([PERF, 'stat', '--per-thread', '-x', ',', '-e', EVENTS, '-o', f'{out}/stat-{name}.txt', '-p', str(pid)], stderr=subprocess.DEVNULL)
        time.sleep(0.3)  # (it opens a counter per thread and event)
        return p

    def end(p):
        if p:
            p.send_signal(signal.SIGINT)
            p.wait()

    log = open(out + '/windows.tsv', 'w')
    print('request\tphase\tfrom_ns\tto_ns\tcontext\ttokens\tengine_s\tto_prompt_line_ms\tuser_s\tsys_s\tminflt\tmajflt\trss_gb\thottest', file=log, flush=True)
    reqs = [r for r in sc.requests() if r[0]['request'] <= last]
    kept = 0
    for i, (w, prompt, spans, reply) in enumerate(reqs):
        r = w['request']
        n = measure.get(r, 1)
        following = reqs[i + 1][0] if i + 1 < len(reqs) else None
        if n == 1 and following and following['request'] not in measure and following['prompt_tokens'] - kept <= JOIN:
            continue
        rest = time.monotonic()
        while hottest() > 75 and time.monotonic() - rest < 180:
            time.sleep(1)
        if sc.sclk() != sc.CLOCK:
            sys.exit(f'clocks {sc.sclk()} before request {r}')
        body = prompt.encode()
        full = n > 1
        st = stat(f'{r}-prompt') if full else None
        c0, t0 = proc(pid), now()
        e.p.stdin.write(f'gen n={min(n, w["n"])} temp={w["temp"]!r} top_p={w["top_p"]!r} seed={w["seed"]} bytes={len(body)} spans={len(spans)}\n'.encode() + body + spans.encode())
        e.p.stdin.flush()
        text, ids, tp, t1, c1 = b'', 0, t0, 0, c0
        while True:
            l = e.p.stdout.readline().decode().split()
            if not l or l[0] == 'error':
                sys.exit(f'request {r}: {l}')
            if l[0] == 'prompt':
                tp = now()
            elif l[0] == 'tok':
                if not ids:
                    t1, c1 = now(), proc(pid)
                    end(st)
                    st = stat(f'{r}-reply') if full else None
                ids += 1
                text += bytes.fromhex(l[2]) if len(l) > 2 else b''
            elif l[0] == 'end':
                break
        t2, c2 = now(), proc(pid)
        end(st)
        f = dict(x.split('=') for x in l[1:])
        if not reply.encode().startswith(text):
            sys.exit(f'request {r}: another reply than the logged one')
        kept = int(f['prompt_tokens']) + ids
        for phase, x, y, p, q, tok, s, ms in (('prompt', t0, t1, c0, c1, int(f['prompt_tokens']) - int(f['kept']), f['prompt_s'], (tp - t0) / 1e6),
                                              ('reply', t1, t2, c1, c2, ids, f['gen_s'], 0)):
            if phase == 'reply' and not full:
                continue
            print(r, phase if full else 'build', x, y, f['prompt_tokens'], tok, s, f'{ms:.1f}', *(f'{q[k] - p[k]:.2f}' for k in (0, 1)), *(q[k] - p[k] for k in (2, 3)), f'{q[4]:.1f}', hottest(), sep='\t', file=log, flush=True)
        print(f'{time.strftime("%T")} request {r}: context {f["prompt_tokens"]}, {int(f["prompt_tokens"]) - int(f["kept"])} new in {f["prompt_s"]} s ({(t1 - t0) / 1e9:.2f} from here), reply {ids} in {f["gen_s"]} s; hottest {hottest()} C, clocks {sc.sclk()}', flush=True)
    if rec:
        end(rec)
    print(f'# the engine\'s exit code {e.close()}; clocks {sc.sclk()}; {time.strftime("%T")}', flush=True)


main()
