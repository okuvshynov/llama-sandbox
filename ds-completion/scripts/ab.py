#!/usr/bin/env python3
"""Two or more builds of ds-completion on held-out prompts with the fastest settings, in turn.

  scripts/ab.py --bins base=PATH,new=PATH [--prompts a,b,c] [--reps 3] [--env BUILD:NAME=V,..] --out DIR

Order: repeat by repeat, prompt by prompt, the builds in turn (a drift of the machine falls on
all alike). Per run: the engine's stderr to DIR/BUILD-PROMPT-REP.err, the md5 of its stdout.
Prints generation t/s per prompt and build (each repeat, the mean), tokens per step, whether the
outputs are the same bytes, and each build's difference to the first with the spread of its
repeats: a difference inside the spread is not one.
"""
import argparse, hashlib, os, re, statistics as st, subprocess, sys, time

H = os.path.expanduser('~')
M = os.environ.get('DS_MODEL') or H + '/llms/UD-Q8_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00001-of-00009.gguf'  # DS_MODEL: step 323
F8 = H + '/llms/ds-1017-fp8/dense-fp8.gguf'
D = H + '/llms/dspark/dspark-DeepSeek-V4.1-Flash-1017-BF16.gguf'
FLAGS = ['--rt', F8, '--placement', 'placements/study30.txt', '--dspark', D, '--spec', '--canon',
         '--cache-loads', '800', '--cache-period', '8', '--cache-wait']

ap = argparse.ArgumentParser()
ap.add_argument('--bins', required=True)
ap.add_argument('--prompts', default='cpp-matrix,tcp-udp,ja-email,sql-report')
ap.add_argument('--reps', type=int, default=3)
ap.add_argument('--env', default='', help='BUILD:NAME=VALUE,... environment for one build')
ap.add_argument('--out', required=True)
a = ap.parse_args()
bins = [b.split('=', 1) for b in a.bins.split(',')]
envs = {}
for e in filter(None, a.env.split(',')):
    b, kv = e.split(':', 1)
    envs.setdefault(b, {}).update([kv.split('=', 1)])
prompts = {}
for l in open('results/spec-heldout/prompts.txt'):
    if l.startswith('#') or '|' not in l:
        continue
    name, mode, n, text = l.rstrip('\n').split('|', 3)
    prompts[name] = (mode, n, text)
os.makedirs(a.out, exist_ok=True)
sclk = []
for c in range(4):
    cur = [l for l in open('/sys/class/drm/card%d/device/pp_dpm_sclk' % c).read().split('\n') if '*' in l]
    sclk.append(cur[0].split(':')[0].strip() if cur else '?')
commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
print('# ab.py %s; commit %s; sclk %s; %s' % (' '.join(sys.argv[1:]), commit, ','.join(sclk), time.strftime('%Y-%m-%d %H:%M')), flush=True)
res = {}
for rep in range(a.reps):
    for p in a.prompts.split(','):
        mode, n, text = prompts[p]
        for b, path in bins:
            tag = '%s/%s-%s-%d' % (a.out, b, p, rep)
            env = dict(os.environ, **envs.get(b, {}))
            with open(tag + '.err', 'w') as ef:
                r = subprocess.run([path, '-m', M, '-p', text, '--' + mode, '-n', n] + FLAGS, stdout=subprocess.PIPE, stderr=ef, env=env)
            err = open(tag + '.err').read()
            g = re.search(r'generation: (\d+) tokens in [\d.]+ s = ([\d.]+) t/s', err)
            s = re.search(r'([\d.]+) tokens per step', err)
            row = (float(g.group(2)) if g else float('nan'), float(s.group(1)) if s else float('nan'), hashlib.md5(r.stdout).hexdigest()[:8], r.returncode)
            res.setdefault((p, b), []).append(row)
            print('run rep %d %-12s %-8s rc=%d %7.2f t/s  %.2f tokens/step  out %s' % (rep, p, b, row[3], row[0], row[1], row[2]), flush=True)
print('\n%-12s %-8s %-30s %7s %6s  %s' % ('prompt', 'build', 't/s by repeat', 'mean', 'spread', 'against ' + bins[0][0]))
tot = {b: [] for b, _ in bins}
for p in a.prompts.split(','):
    base = res[(p, bins[0][0])]
    for b, _ in bins:
        rows = res[(p, b)]
        v = [r[0] for r in rows]
        hashes = {r[2] for r in rows} | {r[2] for r in base}
        same = 'same bytes' if len(hashes) == 1 else 'OUTPUT DIFFERS'
        d = [x / y - 1 for x, y in zip(v, [r[0] for r in base])]
        tot[b].append(st.mean(v))
        print('%-12s %-8s %-30s %7.2f %5.1f%%  %s' % (p, b, ' '.join('%.2f' % x for x in v), st.mean(v), 100 * (max(v) - min(v)) / st.mean(v),
              '' if b == bins[0][0] else '%+.1f%% (by repeat: %s); %s' % (100 * st.mean(d), ' '.join('%+.1f' % (100 * x) for x in d), same)))
for b, _ in bins:
    print('%-12s %-8s mean of the prompts %.2f t/s%s' % ('all', b, st.mean(tot[b]), '' if b == bins[0][0] else '  %+.1f%%' % (100 * (st.mean(tot[b]) / st.mean(tot[bins[0][0]]) - 1))))
