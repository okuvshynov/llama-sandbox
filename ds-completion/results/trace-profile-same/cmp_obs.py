#!/usr/bin/env python3
"""cmp_obs.py BASE NEW: compare the --trace and --profile outputs of two sets of runs.
Times differ between runs; what must not: the output text, every trace event's name, track and
arguments other than times (in order per track), and every count the profile prints."""
import json, re, sys, collections
B, N = sys.argv[1], sys.argv[2]
ok = True
def say(good, what):
    global ok; ok &= good; print(('same   ' if good else 'DIFFER ') + what)
def events(path):
    per = collections.defaultdict(list)
    for e in json.load(open(path))['traceEvents']:
        a = {k: v for k, v in e.get('args', {}).items() if 'us' not in k.split() and 'ms' not in k.split()}
        per[e.get('tid')].append((e['name'], e['ph'], tuple(sorted(a.items()))))
    return per
for r in 'abcd':
    say(open(f'{B}/{r}.out').read() == open(f'{N}/{r}.out').read(), f'run {r}: the generated text')
for r in 'bd':
    eb, en = events(f'{B}/{r}.json'), events(f'{N}/{r}.json')
    nb = sum(len(v) for v in eb.values())
    say(eb.keys() == en.keys() and all(eb[t] == en[t] for t in eb),
        f'run {r}: the trace: {nb} events on {len(eb)} tracks (name, kind, arguments but times; in order per track)')
    withargs = sum(1 for v in eb.values() for e in v if e[2])
    print(f'         of them with arguments: {withargs}')
# the profile: the section of the CPU's experts per layer (run a: counts are a function of the placement)
def section(path, start):
    L = open(path).read().split('\n'); out = []
    for i, l in enumerate(L):
        if l.startswith(start):
            out.append(l); j = i + 1
            while j < len(L) and L[j].startswith('#  '): out.append(L[j]); j += 1
    return out
for r, start in (('d', '# CPU experts per layer'), ('c', '# CPU experts per layer'), ('c', '# prefetch prediction')):
    sb, sn = section(f'{B}/{r}.err', start), section(f'{N}/{r}.err', start)
    print(f'--- run {r}: "{start}": base {len(sb)} lines, new {len(sn)} lines')
    strip = lambda l: re.sub(r'[0-9.]+ ms', 'ms', l)
    if r == 'd': say([strip(x) for x in sb] == [strip(y) for y in sn], f'run d: the profile, CPU experts per layer, every count ({len(sb)} lines)')
    for x, y in zip(sb, sn):
        print('  base ' + x[:150]); print('  new  ' + y[:150])
print('RESULT:', 'no difference outside times' if ok else 'DIFFERENCES')
