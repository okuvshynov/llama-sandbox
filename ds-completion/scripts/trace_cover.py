#!/usr/bin/env python3
"""Does a --trace file show every kernel that ran, on the die and stream that ran it?

One run with both, and then this (docs/rocprof.md says where rocprofv3 is):

  rocprofv3 --kernel-trace -d DIR -o k --output-format csv -- bin-hip/ds-completion ... --trace T.json
  scripts/trace_cover.py T.json DIR/k_kernel_trace.csv [--below 98] [--all]

For the prompt and for the reply, per stream: the kernels, their time, the share of it that lies in a span of that
stream's row, and which kernels ran in which span; then the kernels outside every span, with what the steps' row had
at that time. --all: also the small ones. Exit code 1 if a stream has less than --below percent of its time in spans.
Run it after a change that moves work to another die or stream: work without a span makes a die look idle.

A stream is known by its kernels (`row_of`). The profiler's clock is not the trace's: the difference is found again for
every step and draft, for die 0 from the dispatch kernels against their groups, for another die from its experts'. So
this does not test where a span stands in time, only what it holds (under the profiler die 0's row stands some 200 us
late in a verify step; without it, it does not); where a draft meets a step, a few kernels can be counted to a neighbour. And a copy from or to host memory is no kernel: one without a span
is not found here. One prompt per run: everything after its last token is the reply.

  scripts/trace_cover.py --self-test       made-up files, no GPU
"""
import argparse, bisect, csv, json, os, re, statistics, sys, tempfile
from collections import Counter, defaultdict

MAIN, STEPS, GATHER, EXPERTS, LOADS = 2, 3, 5, 10, 20  # the rows (tid) of src/rt_trace.cpp; the last two: + the die


def row_of(die, names):
    """the trace's row of a stream, from the names of its kernels; None: it has none"""
    if 'moe_dispatch_kernel' in names: return MAIN
    if 'canon_base_kernel' in names: return EXPERTS + die
    if 'unpack_blocks_kernel' in names: return LOADS + die
    if 'place_cols_kernel' in names: return GATHER
    return None


class Row:
    def __init__(self, spans):
        self.spans = sorted(spans)
        self.starts = [s[0] for s in self.spans]
        self.ends = []  # the latest end so far
        for s in self.spans: self.ends.append(max(s[1], self.ends[-1] if self.ends else s[1]))

    def at(self, t):
        """the innermost span over t"""
        i = bisect.bisect(self.starts, t) - 1
        while i >= 0 and self.ends[i] >= t:
            if self.spans[i][1] >= t: return self.spans[i][2]
            i -= 1
        return None


def plain(name):
    """a span's name without its layer, half and counts"""
    return re.sub(r'\b(?!GPU )(L|e|)\d+\b', lambda m: m[1] + '#', re.sub(r' L\d+( [AB])?$', '', name))


def clock(launches, groups, steps, what, low):
    """the profiler's clock minus the trace's, as a function of the profiler's time: from launches and the spans they
    begin, in the same order. The trace places each step (steps: their starts) on its own, so only the nearest launch's
    step is used. low: a span begins with a copy, so its kernel starts later than it, by what the copy took"""
    if len(launches) != len(groups):
        sys.exit(f'{what}: {len(launches)} launches against {len(groups)} spans: not one run, or a launch without its span')
    if not launches: sys.exit(f'{what}: none in the trace')
    d = [k - g for k, g in zip(launches, groups)]
    step = [bisect.bisect(steps, g + 1) for g in groups]

    def at(t):
        i = bisect.bisect(launches, t)
        if i == len(launches) or (i and t - launches[i - 1] < launches[i] - t): i -= 1
        near = sorted(d[j] for j in range(max(0, i - 15), min(len(d), i + 16)) if step[j] == step[i])
        return near[min(1, len(near) - 1)] - 3 if low else statistics.median(near)
    return at


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('trace')
    ap.add_argument('kernels')
    ap.add_argument('--below', type=float, default=98)
    ap.add_argument('--all', action='store_true')
    a = ap.parse_args(argv)
    spans = defaultdict(list)
    for e in json.load(open(a.trace))['traceEvents']:
        if e['ph'] == 'X': spans[e['tid']].append((e['ts'], e['ts'] + e['dur'], e['name']))
    rows = {t: Row(s) for t, s in spans.items()}
    begin = rows[STEPS].starts[0]
    last = [s[1] for s in rows[STEPS].spans if s[2] == "decode (the prompt's last token)"]
    reply = last[0] if last else begin
    streams = defaultdict(list)
    for r in csv.DictReader(open(a.kernels)):
        name = re.sub(r'\(.*|^void |<.*', '', r['Kernel_Name'])
        streams[int(r['Agent_Id']) - 1, int(r['Queue_Id'])].append((int(r['Start_Timestamp']) / 1e3, int(r['End_Timestamp']) / 1e3, name))
    row = {}
    for key, ks in streams.items():
        ks.sort()
        row[key] = row_of(key[0], {k[2] for k in ks})
    steps = sorted(s[0] for s in rows[STEPS].spans if re.match('verify|decode|prompt|draft$', s[2]))
    clocks = {}
    for (die, q), t in row.items():
        if t != MAIN and not (t == EXPERTS + die and die): continue
        ks, groups = streams[die, q], [(s[0], s[2].split(' L')[0]) for s in rows[t].spans]
        launches = [k[0] for k in ks if k[2] == ('moe_dispatch_kernel' if t == MAIN else 'canon_base_kernel')]
        begun = [g[0] for g in groups if g[1] == ('ffn.dispatch' if t == MAIN else 'experts')]
        if t == MAIN:  # and the draft's first look-up of its Markov head, of one per drafted token
            drafts, looks = [g[0] for g in groups if g[1] == 'draft.markov'], [k[0] for k in ks if k[2] in ('gather_fp8_row_kernel', 'gather_bf16_row_kernel')]
            if len(launches) == len(begun): begun = sorted(begun + drafts)
            launches = sorted(launches + looks[::len(looks) // len(drafts) if drafts else 1])
        clocks[die, q] = clock(launches, begun, steps, f'die {die}', t != MAIN)
    main_clock = next((c for (die, q), c in clocks.items() if row[die, q] == MAIN), None)
    if not main_clock: sys.exit('no stream with die 0\'s dispatch kernels')
    bad = 0
    for phase in ('prompt', 'reply'):
        print(f'== the {phase}')
        for (die, q), ks in sorted(streams.items()):
            to_trace = clocks.get((die, q), main_clock)
            held, lost, during = defaultdict(lambda: [0, 0.0]), defaultdict(lambda: [0, 0.0]), defaultdict(Counter)
            for t0, t1, name in ks:
                mid = (t0 + t1) / 2 - to_trace(t0)
                if mid < begin or (mid >= reply) != (phase == 'reply'): continue
                span = rows[row[die, q]].at(mid) if row[die, q] in rows else None
                at = held[plain(span), name] if span else lost[name]
                at[0] += 1
                at[1] += (t1 - t0) / 1e3
                if not span: during[name][plain(rows[STEPS].at(mid) or 'nothing')] += 1
            total, inside = (sum(v[1] for d in ds for v in d.values()) for ds in ((held, lost), (held,)))
            if not total: continue
            share = 100 * inside / total
            short = share < a.below
            bad += short
            print(f'die {die}, stream {q}: {sum(v[0] for d in (held, lost) for v in d.values())} kernels, {total:.1f} ms, {share:.1f}% of it in spans'
                  + (' <-- too little' if short else '') + ('' if row[die, q] else ' (a stream without a row)'))
            by_span = defaultdict(list)
            for (span, name), v in held.items(): by_span[span].append((v[1], v[0], name))
            for span, v in sorted(by_span.items(), key=lambda x: -sum(k[0] for k in x[1])):
                ms = sum(k[0] for k in v)
                if ms < total / 100 and not a.all: continue
                v.sort(reverse=True)
                print(f'    {span:30} {ms:8.1f} ms: ' + ', '.join(f'{n} {c}' for _, c, n in v[:None if a.all else 4]) + (', ...' if len(v) > 4 and not a.all else ''))
            for name, v in sorted(lost.items(), key=lambda x: -x[1][1]):
                if v[1] < total / 1000 and not a.all: continue
                print(f'    outside: {name:21} {v[1]:8.2f} ms, {v[0]} launches, during ' + ', '.join(f'"{n}" {c}' for n, c in during[name].most_common(2)))
    print(f'{bad} streams with less than {a.below:g}% in spans' if bad else 'every stream has its work in spans')
    return bool(bad)


def self_test():
    """die 0 and die 1, a prompt's step and two of the reply; the head on die 1 with and without its span"""
    failed = 0
    for with_head in (True, False):
        ev, ks = [], []
        off = {0: 5e6, 1: 5e6 + 40}  # two dies' clocks

        def span(tid, t, d, name): ev.append({'ph': 'X', 'pid': 1, 'tid': tid, 'ts': t, 'dur': d, 'name': name})

        def kernel(die, q, t, d, name):
            ks.append({'Agent_Id': die + 1, 'Queue_Id': q, 'Kernel_Name': f'void {name}<8>(int)', 'Start_Timestamp': int((t + off[die]) * 1e3), 'End_Timestamp': int((t + d + off[die]) * 1e3)})
        kernel(1, 9, -5000, 50, 'unpack_blocks_kernel')  # before the first step: left out
        for i, step in enumerate(("decode (the prompt's last token)", 'verify 2 tokens', 'verify 3 tokens')):
            t = 1000 * i
            span(STEPS, t, 900, step)
            span(MAIN, t, 500, 'layer 3')
            span(MAIN, t, 500, 'ffn.dispatch L3')
            kernel(0, 1, t, 400, 'moe_dispatch_kernel')
            span(EXPERTS + 1, t + 500, 200, 'experts L3')
            kernel(1, 6, t + 510, 180, 'canon_base_kernel')
            kernel(1, 6, t + 750, 100, 'gemv_head_m_kernel')
            if with_head: span(EXPERTS + 1, t + 740, 120, 'head')
        with tempfile.TemporaryDirectory() as d:
            json.dump({'traceEvents': ev}, open(d + '/t.json', 'w'))
            with open(d + '/k.csv', 'w', newline='') as f:
                w = csv.DictWriter(f, list(ks[0]))
                w.writeheader()
                w.writerows(ks)
            out, sys.stdout = sys.stdout, open(d + '/out', 'w')
            try: rc = main([d + '/t.json', d + '/k.csv'])
            finally: sys.stdout.close(); sys.stdout = out
            text = open(d + '/out').read()
        want = ['die 1, stream 6: 4 kernels, 0.6 ms, 100.0% of it in spans', 'head                                0.2 ms: gemv_head_m_kernel 2'] if with_head else \
               ['64.3% of it in spans <-- too little', 'outside: gemv_head_m_kernel        0.20 ms, 2 launches, during "verify # tokens" 2']
        for ok, what in [(rc == (not with_head), 'the exit code')] + [(w in text, w) for w in want] + [('unpack' not in text, 'what ran before the first step is left out')]:
            failed += not ok
            print(('ok    ' if ok else 'FAIL  ') + ('with' if with_head else 'without') + ' the head\'s span: ' + what)
        if failed: print(text)
    return bool(failed)


if __name__ == '__main__':
    sys.exit(self_test() if sys.argv[1:] == ['--self-test'] else main(sys.argv[1:]))
