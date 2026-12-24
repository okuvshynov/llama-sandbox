#!/usr/bin/env python3
"""in_process.py --bin PATH --procs 3 --requests 8 [--spin 4]: the 1,989-token prompt again and again in ONE
engine process (--requests, keep=0), then in another process: does its speed belong to the process or to the time?
--spin N: during every second request N other processes compute without touching memory (they keep the CPU's clocks up).
A line per request: the clock, the prompt's seconds, the host's wait, and with a build that has timers (timers.patch)
the ms of a load on each die: whole, the CPU's copy, the wait for a free buffer."""
import argparse, os, re, subprocess, sys, time
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..'))
sys.path.insert(0, 'tests')
from engine import F8, M  # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument('--bin', default='bin-hip/ds-completion')
ap.add_argument('--procs', type=int, default=3)
ap.add_argument('--requests', type=int, default=8)
ap.add_argument('--spin', type=int, default=0)
ap.add_argument('--err', default='data/short-prompt/in_process.err')
a = ap.parse_args()
text = open('results/prefill/1201/runs/p6000.txt', 'rb').read()
print(f'# in_process.py {" ".join(sys.argv[1:])}; commit {subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()}; {time.strftime("%Y-%m-%d %H:%M")}; sclk 6', flush=True)
for proc in range(a.procs):
    err = open(a.err, 'w')
    p = subprocess.Popen([a.bin, '-m', M, '--rt', F8, '--placement', 'placements/study30.txt', '--prefill-load', '--requests'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err)
    while p.stdout.readline() != b'ready\n':
        if p.poll() is not None: sys.exit('the engine ended')
    for r in range(a.requests):
        t0 = time.strftime('%H:%M:%S')
        spin = [subprocess.Popen([sys.executable, '-c', 'while True: pass']) for _ in range(a.spin * (r % 2))]
        p.stdin.write(b'gen n=1 keep=0 bytes=%d\n' % len(text) + text)
        p.stdin.flush()
        while not (l := p.stdout.readline()).startswith(b'end'):
            if not l: sys.exit('the engine ended')
        for s in spin: s.kill(), s.wait()
        e = open(a.err).read()
        waited = re.findall(r'waited (\d+) ms', e)[-1]
        timers = (re.findall(r'# timers (.*)', e) or [''])[-1]
        print(proc, r, t0, *([f'spin {len(spin)}'] if a.spin else []), re.search(rb'prompt_s=([\d.]+)', l)[1].decode(), waited, timers, flush=True)
    p.stdin.close()
    p.wait()
