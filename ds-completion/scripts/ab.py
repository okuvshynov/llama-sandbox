#!/usr/bin/env python3
"""Two or more builds of ds-completion on held-out prompts with the fastest settings, in turn.

  scripts/ab.py --bins base=PATH,new=PATH [--prompts a,b,c] [--files p6k=PATH,..] [--reps 3] [--env BUILD:NAME=V,..] [--static] [--whole-head] --out DIR

--static: the static placement without the adaptive cache (no --cache-loads, --cache-period,
--cache-wait): the settings without a cache, for a change of the draft-length rule.

--whole-head: without --split-head (in scripts/fastest.sh since step 377), for a build that does not have it.

--files: long prompts from files instead of the held-out ones, each as a chat turn with
--prefill-load as well (scripts/fastest.sh's settings) and 300 tokens of reply; then the prompt's
seconds are printed too, by build. The two of the speed check's set `long`:
  --files p20000=results/prefill/1201/runs/p20000.txt,p30k=prompts/ds-completion-readme-ddf9b43.md --reps 2
A build to compare with: a worktree of the other commit (git worktree add --detach DIR main),
built there with make HIP=1 product; its bin-hip/ds-completion is the PATH.

Order: repeat by repeat, prompt by prompt, the builds in turn (a drift of the machine falls on
all alike). Per run: the engine's stderr to DIR/BUILD-PROMPT-REP.err, the md5 of its stdout.
Prints generation t/s per prompt and build (each repeat, the mean), tokens per step, whether the
outputs are the same bytes, and each build's difference to the first with the spread of its
repeats: a difference inside the spread is not one. (How the long prompts were compared before
--files: results/prefill/1220-index-scores/ab.sh.)
"""
import argparse, hashlib, os, re, statistics as st, subprocess, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tests'))
from engine import D, F8, M  # noqa: E402  (the model's files: tests/engine.py has their paths)
ap = argparse.ArgumentParser()
ap.add_argument('--bins', required=True)
ap.add_argument('--prompts', default='cpp-matrix,tcp-udp,ja-email,sql-report')
ap.add_argument('--files', default='', help='NAME=PATH,...: long prompts from files, in place of --prompts')
ap.add_argument('--reps', type=int, default=3)
ap.add_argument('--env', default='', help='BUILD:NAME=VALUE,... environment for one build')
ap.add_argument('--whole-head', action='store_true', help='without --split-head, for a build before step 376')
ap.add_argument('--static', action='store_true', help='the static placement without the adaptive cache')
ap.add_argument('--out', required=True)
a = ap.parse_args()
FLAGS = ['--rt', F8, '--placement', 'placements/study30.txt', '--dspark', D, '--spec', '--canon']
if not a.whole_head:
    FLAGS += ['--split-head']
if not a.static:
    FLAGS += ['--cache-loads', '800', '--cache-period', '8', '--cache-wait']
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
if a.files:
    prompts = {n: ('file', '300', path) for n, path in (f.split('=', 1) for f in a.files.split(','))}
    a.prompts = ','.join(prompts)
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
                what = ['-f', text, '--chat', '--prefill-load'] if mode == 'file' else ['-p', text, '--' + mode]
                r = subprocess.run([path, '-m', M] + what + ['-n', n] + FLAGS, stdout=subprocess.PIPE, stderr=ef, env=env)
            err = open(tag + '.err').read()
            g = re.search(r'generation: (\d+) tokens in [\d.]+ s = ([\d.]+) t/s', err)
            s = re.search(r'([\d.]+) tokens per step', err)
            pr = re.search(r'# prompt: (\d+) tokens in ([\d.]+) s', err)
            row = (float(g.group(2)) if g else float('nan'), float(s.group(1)) if s else float('nan'), hashlib.md5(r.stdout).hexdigest()[:8], r.returncode,
                   float(pr.group(2)) if pr else float('nan'), int(pr.group(1)) if pr else 0)
            res.setdefault((p, b), []).append(row)
            print('run rep %d %-12s %-8s rc=%d %7.2f t/s  %.2f tokens/step  out %s' % (rep, p, b, row[3], row[0], row[1], row[2])
                  + ('  the prompt: %d tokens in %.2f s' % (row[5], row[4]) if mode == 'file' else ''), flush=True)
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
if a.files:  # the prompt's seconds, by build
    print('\n%-12s %-8s %-30s %7s %6s  %s' % ('prompt', 'build', 'the prompt, s by repeat', 'mean', 'spread', 'against ' + bins[0][0]))
    for p in a.prompts.split(','):
        base = [r[4] for r in res[(p, bins[0][0])]]
        for b, _ in bins:
            v = [r[4] for r in res[(p, b)]]
            d = [x / y - 1 for x, y in zip(v, base)]
            print('%-12s %-8s %-30s %7.2f %5.1f%%  %s' % (p, b, ' '.join('%.2f' % x for x in v), st.mean(v), 100 * (max(v) - min(v)) / st.mean(v),
                  '' if b == bins[0][0] else '%+.1f%% (by repeat: %s)' % (100 * st.mean(d), ' '.join('%+.1f' % (100 * x) for x in d))))
