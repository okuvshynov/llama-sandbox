#!/usr/bin/env python3
"""The 1,989-token prompt run many times, with what could set its speed observed or fixed from outside.

  results/prefill/1223-short-prompt-levels/levels.py --cases free,pin,... --reps 5 [--prompt FILE] [--bin PATH] --out DIR

The engine is not changed: a case sets the cores of its threads (sched_setaffinity by thread id)
as soon as they exist. The cases, run in turn (rep by rep):
  free    nothing set: what scripts/check.py speed runs
  pin     each of the three loader threads (load-die1..3) on a core of its own (13, 14, 15 and
          their second threads), the other threads on the other 13
  crowd   the three loader threads on the two threads of one core
  smt     the loaders on one hardware thread each of cores 13, 14, 15; the others anywhere else
A line per run: the prompt's seconds, the host's wait for the loads, the borrowed experts' way
back, the loaders' cores (how many different ones; the share of samples in which two loaders sat on
one physical core), the clock of their cores, and the temperatures of the CPU and the GPUs.
"""
import argparse, collections, glob, os, re, subprocess, sys, threading, time

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..'))
sys.path.insert(0, 'tests')
from engine import F8, M  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--cases', default='free')
ap.add_argument('--reps', type=int, default=5)
ap.add_argument('--prompt', default='results/prefill/1201/runs/p6000.txt')
ap.add_argument('--bin', default='bin-hip/ds-completion')
ap.add_argument('--extra', default='', help='more options for the engine; STEM in them is DIR/CASE-REP')
ap.add_argument('--out', required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
N = os.cpu_count() // 2  # physical cores; c and c + N are one core
both = lambda cs: {c for x in cs for c in (x, x + N)}


def temps(name):
    r = []
    for d in glob.glob('/sys/class/hwmon/hwmon*/name'):
        if open(d).read().strip() == name:
            r += [int(open(f).read()) // 1000 for f in glob.glob(os.path.dirname(d) + '/temp*_input')]
    return max(r) if r else 0


def affinity(case, name, k):
    if case == 'free': return None
    loader = re.match(r'load-die([123])$', name)
    if case == 'pin': return both([12 + int(loader[1])]) if loader else both(range(13))
    if case == 'crowd': return both([15]) if loader else None
    if case == 'smt': return {12 + int(loader[1])} if loader else set(range(2 * N)) - {13, 14, 15}
    raise SystemExit('no case ' + case)


def watch(pid, case, seen):
    done = set()
    while os.path.exists(f'/proc/{pid}/task'):
        at = {}
        try:
            tids = os.listdir(f'/proc/{pid}/task')
        except OSError:
            break
        for t in tids:
            try:
                s = open(f'/proc/{pid}/task/{t}/stat').read()
                name, rest = s[s.index('(') + 1:s.rindex(')')], s[s.rindex(')') + 2:].split()
                if (t, name) not in done:
                    done.add((t, name))
                    cpus = affinity(case, name, t)
                    if cpus: os.sched_setaffinity(int(t), cpus)
                if name.startswith('load-die') and name != 'load-die0': at[name] = (int(rest[36]), rest[0])
            except (OSError, ValueError):
                pass
        if at:
            cores = [c % N for c, _ in at.values()]
            seen['n'] += 1
            seen['shared'] += len(set(cores)) < len(cores)
            for c, st in at.values():
                seen['cores'].add(c % N)
                if st == 'R':
                    try:
                        seen['mhz'].append(int(open(f'/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq').read()) / 1000)
                    except OSError:
                        pass
        time.sleep(0.02)


print(f'# levels.py {" ".join(sys.argv[1:])}; commit {subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()}; {time.strftime("%Y-%m-%d %H:%M")}; up since {subprocess.run(["uptime", "-s"], capture_output=True, text=True).stdout.strip()}')
print('# case rep start | prompt s | waited ms | back ms | loaders: cores used, two on one core | MHz | CPU C, GPU C (before) | loaded in s', flush=True)
by = collections.defaultdict(list)
for rep in range(a.reps):
    for case in a.cases.split(','):
        ct, gt = temps('coretemp'), temps('amdgpu')
        t0 = time.strftime('%H:%M:%S')
        stem = f'{a.out}/{case}-{rep}'
        cmd = [a.bin, '-m', M, '--rt', F8, '--placement', 'placements/study30.txt', '--prefill-load', '-f', a.prompt, '-n', '1'] + a.extra.replace('STEM', stem).split()
        with open(stem + '.err', 'w') as err, open(stem + '.out', 'w') as out:
            p = subprocess.Popen(cmd, stdout=out, stderr=err)
            seen = {'n': 0, 'shared': 0, 'cores': set(), 'mhz': []}
            w = threading.Thread(target=watch, args=(p.pid, case, seen))
            w.start()
            rc = p.wait()
            w.join()
        e = open(stem + '.err').read()
        g = lambda rx: float((re.search(rx, e) or [0, 'nan'])[1])
        s = g(r'# prompt: \d+ tokens in ([\d.]+) s')
        waited, back, loaded = g(r'waited (\d+) ms'), g(r'back in (\d+) ms'), g(r'loaded in ([\d.]+) s;')
        by[case].append(s)
        mhz = sum(seen['mhz']) / max(1, len(seen['mhz']))
        print(f"{case:6} {rep} {t0} | {s:6.2f} | {waited:5.0f} | {back:4.0f} | {len(seen['cores']):2}, {100 * seen['shared'] / max(1, seen['n']):3.0f}% | {mhz:4.0f} | {ct} {gt} | {loaded:.1f}" + (f' EXIT {rc}' if rc else ''), flush=True)
for c, v in by.items():
    print(f'# {c}: mean {sum(v) / len(v):.2f} s, {min(v):.2f}-{max(v):.2f}, {len(v)} runs')
