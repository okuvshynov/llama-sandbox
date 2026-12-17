#!/usr/bin/env python3
"""Median of repeated rs_probe runs and rocprof counter files (stdlib only)."""
import csv
import glob
import os
import re
import statistics
import sys


def summarize_probe(path):
    groups = {}
    order = []
    for line in open(path):
        if not line.startswith("n="):
            continue
        kv = dict(part.split("=", 1) for part in line.split())
        key = tuple((k, kv[k]) for k in ("n", "k", "stride", "pad", "r", "waves", "offset", "check"))
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append((float(kv["us"]), float(kv["gbs"])))
    print(f"## {os.path.basename(path)}")
    print(f"{'n':>6} {'k':>6} {'stride':>8} {'pad':>7} {'r':>3} {'w':>3} {'off':>8} {'chk':>3} "
          f"{'median_us':>10} {'gbs':>7} {'min_us':>8} {'max_us':>8} {'n':>2}")
    for key in order:
        d = dict(key)
        vals = groups[key]
        us = [v[0] for v in vals]
        gbs = [v[1] for v in vals]
        med = statistics.median(us)
        # GB/s corresponding to median time, not median of noisy ratios
        n, k = int(d["n"]), int(d["k"])
        print(f"{n:6d} {k:6d} {int(d['stride']):8d} {int(d['pad']):7d} {int(d['r']):3d} "
              f"{int(d['waves']):3d} {int(d['offset']):8d} {int(d['check']):3d} {med:10.2f} "
              f"{n * k / med / 1e3:7.1f} {min(us):8.2f} {max(us):8.2f} {len(us):2d}")
    print()


def summarize_prof(directory):
    print("## rocprof counters (median of loads_kernel launches)")
    files = sorted(glob.glob(os.path.join(directory, "*.csv")))
    cases = {}
    for f in files:
        base = os.path.basename(f)[:-4]
        st, counter = base.split("_", 1)
        vals = []
        for row in csv.DictReader(open(f)):
            if "loads_kernel" in row["Kernel_Name"]:
                vals.append(float(row["Counter_Value"]))
        if vals:
            cases.setdefault(st, {})[counter] = statistics.median(vals)
    counters = sorted({c for d in cases.values() for c in d})
    print(f"{'stride':>11} " + " ".join(f"{c:>34}" for c in counters))
    for st in sorted(cases, key=lambda x: [int(v) for v in (x + "o0").split("o")[:2]]):
        print(f"{st:>11} " + " ".join(
            f"{cases[st].get(c, float('nan')):34.4g}" for c in counters))
    print()


def main():
    out = sys.argv[1]
    for name in ("reproduce.txt", "fine-stride.txt", "multiples.txt", "row-lengths.txt",
                 "rows-per-wave.txt", "matrix-size.txt", "offset.txt", "bounds-check.txt"):
        p = os.path.join(out, name)
        if os.path.exists(p):
            summarize_probe(p)
    prof = os.path.join(out, "rocprof")
    if os.path.isdir(prof):
        summarize_prof(prof)


if __name__ == "__main__":
    main()
