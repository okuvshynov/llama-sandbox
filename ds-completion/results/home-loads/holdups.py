#!/usr/bin/env python3
"""Die 0's main-stream kernels by the load copies in flight when they started, and the hold-ups: holdups.py PREFIX GEN_SECONDS
(PREFIX_kernel_trace.csv and PREFIX_memory_copy_trace.csv of rocprofv3; the last GEN_SECONDS of the trace are read). After
results/register/1124/analyze2.py (step 201). A hold-up: 40 us or more above the median of the same kernel at the same grid size with no load on this card."""
import bisect, collections, csv, re, statistics as st, sys
pre, gen_s = sys.argv[1], float(sys.argv[2])
K = [(int(r['Start_Timestamp']), int(r['End_Timestamp']), int(r['Queue_Id']), re.sub(r'\(.*', '', r['Kernel_Name']), r.get('Grid_Size_X', ''))
     for r in csv.DictReader(open(pre + '_kernel_trace.csv')) if r['Agent_Id'].split()[-1] == '1']
C = [(int(r['Start_Timestamp']), int(r['End_Timestamp']), int(r['Destination_Agent_Id'].split()[-1]))
     for r in csv.DictReader(open(pre + '_memory_copy_trace.csv')) if r['Direction'].endswith('HOST_TO_DEVICE')]
t1 = max(k[1] for k in K); t0 = t1 - int(gen_s * 1e9)
K = [k for k in K if k[0] >= t0]
q = collections.Counter(k[2] for k in K).most_common()
main = sorted(k for k in K if k[2] == q[0][0])
big = [c for c in C if c[1] - c[0] >= 250e3 and c[1] > t0]  # an expert's matrix is 6.27 MB, ~0.5 ms
def union(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]: out[-1][1] = max(out[-1][1], b)
        else: out.append([a, b])
    return out
U = {d: union(c[:2] for c in big if c[2] == d) for d in (1, 2, 3, 4)}
S = {d: [x[0] for x in U[d]] for d in U}
inside = lambda d, t: (i := bisect.bisect_right(S[d], t) - 1) >= 0 and U[d][i][1] > t
share = {d: 100 * sum(min(b, t1) - max(a, t0) for a, b in U[d]) / (t1 - t0) for d in U}
print(f'# {pre.split("/")[-1]}: {gen_s:.1f} s; die 0 kernels by queue {q[:5]}; load-sized copies by die {[sum(c[2] == d for c in big) for d in U]}, in flight % {[round(share[d]) for d in U]}')
cls = lambda t: 'to die 0' if inside(1, t) else 'to die 1 only' if inside(2, t) else 'none on this card'
by = collections.defaultdict(lambda: collections.defaultdict(list))
for s, e, _, n, g in main: by[(n, g)][cls(s)].append((s, e))
base = {k: st.median((e - s) / 1e3 for s, e in v['none on this card']) for k, v in by.items() if len(v['none on this card']) >= 5}
tot = collections.defaultdict(list); add = collections.defaultdict(list); held = []
bins = collections.defaultdict(lambda: collections.defaultdict(list))
for k, v in by.items():
    for c, l in v.items():
        for s, e in l:
            d = (e - s) / 1e3; tot[c].append(d)
            if k not in base: continue
            x = d - base[k]; add[c].append(x)
            b = next((i for i, u in enumerate((6, 12, 25, 50, 120)) if base[k] < u), 5)
            bins[b][c].append(x)
            if c == 'to die 0' and x >= 40: held.append(e)
for c in ('to die 0', 'to die 1 only', 'none on this card'):
    d = tot[c]
    if not d: print(f'{c:18s} none'); continue
    h = [sum(a <= x < b for x in d) / len(d) * 100 for a, b in ((0, 20), (20, 60), (60, 100), (100, 1e9))]
    a = add[c]
    print(f'{c:18s} {len(d):6d} kernels, mean {st.mean(d):5.1f} us, over the same kernels without a load {st.mean(a):+5.1f} us a kernel, held up {100 * sum(x >= 40 for x in a) / len(a):4.1f}%; run time <20/20-60/60-100/>100 us: ' + ' / '.join(f'{x:.0f}%' for x in h))
print('by normal time (us), held up % with a load to die 0 | to die 1 only | none:')
for b in sorted(bins):
    f = lambda c: f'{100 * sum(x >= 40 for x in bins[b][c]) / len(bins[b][c]):.0f}% ({st.mean(bins[b][c]):+.0f} us)' if bins[b][c] else '-'
    print(f'   {("<6", "6-12", "12-25", "25-50", "50-120", ">120")[b]:7s} {f("to die 0"):16s} {f("to die 1 only"):16s} {f("none on this card")}')
held.sort(); gaps = [(b - a) / 1e3 for a, b in zip(held, held[1:]) if (b - a) < 400e3]
if len(gaps) > 20: print(f'{len(held)} held up; from one\'s end to the next\'s end: quartiles {[round(x) for x in st.quantiles(gaps, n=4)]} us, {100 * sum(80 <= x < 100 for x in gaps) / len(gaps):.0f}% between 80 and 100')
