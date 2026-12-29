#!/usr/bin/env python3
"""The CPU's side of a long conversation, from replay.py's runs.

  cpu.py stat OUT      per window: cores in use by kind of thread, instructions per cycle, misses (perf stat)
  cpu.py record OUT    per window: the functions, in cores (perf record)
Holds function names, counts and times only.
"""
import collections
import csv
import os
import re
import subprocess
import sys

PERF = os.environ.get('DS_PERF', '/usr/lib/linux-tools/5.15.0-217-generic/perf')
what, OUT = sys.argv[1], sys.argv[2]
win = list(csv.DictReader(open(OUT + '/windows.tsv'), delimiter='\t'))
for w in win:
    w['s'] = (int(w['to_ns']) - int(w['from_ns'])) / 1e9
    w['name'] = f"{w['request']} {w['phase']}"


def windows():
    print('\n%-12s %8s %7s %8s %8s %9s %8s %8s %8s %8s %6s' % ('window', 'context', 'tokens', 's', 'engine s', 'accept ms', 'user', 'system', 'minflt', 'majflt', 'RSS GB'))
    for w in win:
        print('%-12s %8s %7s %8.2f %8.2f %9s %8.2f %8.2f %8s %8s %6s' % (w['name'], w['context'], w['tokens'], w['s'], float(w['engine_s']), w['to_prompt_line_ms'], float(w['user_s']) / w['s'],
                                                                 float(w['sys_s']) / w['s'], w['minflt'], w['majflt'], w['rss_gb']))
    print('(user, system: cores. accept: from sending the request to the engine\'s "prompt" line: the tokenizer and what is kept)')


def stat():
    for phase in ('prompt', 'reply'):
        print(f'\n{phase}: cores in use by thread; the whole process: per cycle, per token')
        print('%8s %8s | %6s %8s %7s %7s | %5s %9s %9s %9s | %10s' % ('request', 'context', 'main', 'workers', 'loaders', 'others', 'IPC', 'LLC/tok k', 'GB/s LLC', 'dTLB/tok k', 'faults/tok'))
        for w in win:
            p = f"{OUT}/stat-{w['request']}-{phase}.txt"
            if w['phase'] != phase or not os.path.exists(p):
                continue
            t = collections.defaultdict(lambda: collections.defaultdict(float))
            for l in open(p):
                f = l.rstrip('\n').split(',')
                if len(f) < 4 or not re.match(r'[\d.]+$', f[1]):
                    continue
                t[f[0]][f[3].split(':')[0]] += float(f[1])
            pid = min((k for k in t if k.startswith('ds-completion-')), key=lambda k: int(k.rsplit('-', 1)[1]))
            kind = collections.defaultdict(float)
            s = w['s']
            for k, c in t.items():
                kind['main' if k == pid else 'loaders' if k.startswith('load-') else 'workers' if c['instructions'] > 0 and c['LLC-load-misses'] > 1e5 else 'others'] += c['task-clock'] / 1e3 / s
            a = lambda n: sum(c[n] for c in t.values())
            tok = int(w['tokens'])
            print('%8s %8s | %6.2f %8.2f %7.2f %7.2f | %5.2f %9.1f %9.1f %9.1f | %10.1f' % (w['request'], w['context'], kind['main'], kind['workers'], kind['loaders'], kind['others'],
                  a('instructions') / a('cycles'), a('LLC-load-misses') / tok / 1e3, a('LLC-load-misses') * 64 / 1e9 / s, a('dTLB-load-misses') / tok / 1e3, a('page-faults') / tok))


def record():
    """cycles by window, kind of thread and function"""
    p = subprocess.Popen([PERF, 'script', '-i', OUT + '/perf.data', '--ns', '-F', 'comm,tid,time,period,ip,sym,dso'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, errors='replace')
    R = re.compile(r'\s*(.+?)\s+(\d+)\s+(\d+)\.(\d+):\s+(\d+)\s+(?:\S+:\s+)?([0-9a-f]+)\s+(.*?)\s+\((.*?)\)\s*$')
    spans = sorted((int(w['from_ns']), int(w['to_ns']), i) for i, w in enumerate(win))
    cyc = [collections.Counter() for _ in win]
    out = collections.Counter()
    k, bad = 0, 0
    main_tid = None
    for l in p.stdout:
        m = R.match(l)
        if not m:
            bad += 1
            continue
        comm, tid, a, b, per, _, sym, dso = m.groups()
        ns = int(a) * 10**9 + int(b.ljust(9, '0'))
        sym = re.sub(r'\(.*', '', sym.replace('(anonymous namespace)::', ''))[:58]
        dso = os.path.basename(dso)
        key = (comm if comm.startswith('load-') else 'engine', sym if sym != '[unknown]' else '?', dso)
        for f, t, i in spans:  # (the samples of several CPUs come nearly in order; there are few windows)
            if f <= ns < t:
                cyc[i][key] += int(per)
                break
        else:
            out[key] += int(per)
    show = [i for i, w in enumerate(win) if w['phase'] != 'build']
    for phase in ('prompt', 'reply'):
        idx = [i for i in show if win[i]['phase'] == phase]
        tot = collections.Counter()
        for i in idx:
            for kk, v in cyc[i].items():
                tot[kk] += v / win[i]['s']
        print(f'\n{phase}: 1e9 user cycles a second by function (a core at full speed: ~3.2-4), by the length of the context')
        print('%-9s %-58s %-26s' % ('thread', 'function', 'in') + ''.join('%8s' % (win[i]['context'][:-3] + 'k') for i in idx))
        for kk, _ in tot.most_common(28):
            print('%-9s %-58s %-26s' % (kk[0], kk[1], kk[2][:26]) + ''.join('%8.3f' % (cyc[i][kk] / win[i]['s'] / 1e9) for i in idx))
        print('%-95s' % 'all' + ''.join('%8.3f' % (sum(cyc[i].values()) / win[i]['s'] / 1e9) for i in idx))
        if phase == 'reply':
            print('\nreply: 1e6 user cycles per token, the functions that grow or are over 1% (the longest context against the second shortest)')
            per = lambda i, kk: cyc[i][kk] / int(win[i]['tokens']) / 1e6
            for kk, _ in tot.most_common(28):
                print('%-9s %-58s %-26s' % (kk[0], kk[1], kk[2][:26]) + ''.join('%8.2f' % per(i, kk) for i in idx))
    print(f'\n({bad} lines of perf script not read; between the windows: {sum(out.values()) / 1e9:.1f}e9 cycles)')


windows()
{'stat': stat, 'record': record}[what]()
