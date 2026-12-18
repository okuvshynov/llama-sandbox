#!/usr/bin/env python3
"""Step 351: from two traces of one prompt (--trace), per layer: how a layer's pairs are spread
over dies 1-3 (the largest die's pairs over the mean: of the layer, and of a unit on average),
die 0's wait for the dies, and the longest run of a unit's experts on a die.

    spread.py in-turn.json by-use.json
"""
import collections
import json
import re
import statistics
import sys


def load(path):
    d = json.load(open(path))
    ev = d["traceEvents"] if isinstance(d, dict) else d
    names = {(e["pid"], e["tid"]): e["args"]["name"] for e in ev if e.get("ph") == "M" and e.get("name") == "thread_name"}
    units = collections.defaultdict(lambda: [[], [], []])  # [layer][die]: (ts, ms, pairs) per unit
    wait = collections.Counter()
    for e in ev:
        if e.get("ph") != "X":
            continue
        n = names.get((e["pid"], e["tid"]), "")
        mm = re.search(r" L(\d+) ", e["name"] + " ")
        if not mm:
            continue
        L = int(mm.group(1))
        m = re.match(r"GPU ([123]) experts", n)
        if m and e["name"].startswith("experts"):
            units[L][int(m.group(1)) - 1].append((e["ts"], e["dur"] / 1e3, e["args"]["pairs"]))
        elif n.startswith("GPU 0 main") and e["name"].startswith("ffn.wait_for_gpu"):
            wait[L] += e["dur"] / 1e6
    return units, wait


def row(units, wait, L):
    us = [sorted(u) for u in units[L]]
    p = [sum(x[2] for x in u) for u in us]
    n = min(len(u) for u in us)
    per_unit = statistics.mean(max(u[k][2] for u in us) / max(1.0, sum(u[k][2] for u in us) / 3) for k in range(n))
    return max(p) / (sum(p) / 3), per_unit, wait[L], max(x[1] for u in us for x in u)


a, b = load(sys.argv[1]), load(sys.argv[2])
print("#        the dies in turn                       |  by expected use")
print("# layer  layer max/mean  unit max/mean  wait s  longest ms  |  layer max/mean  unit max/mean  wait s  longest ms")
tot = [0.0, 0.0]
for L in sorted(a[0]):
    ra, rb = row(*a, L), row(*b, L)
    tot[0] += ra[2]
    tot[1] += rb[2]
    print(f"{L:7d}  {ra[0]:14.2f}  {ra[1]:13.2f}  {ra[2]:6.3f}  {ra[3]:10.1f}  |  {rb[0]:14.2f}  {rb[1]:13.2f}  {rb[2]:6.3f}  {rb[3]:10.1f}")
print(f"# die 0's wait for the dies, all layers: {tot[0]:.2f} s in turn, {tot[1]:.2f} s by use")
