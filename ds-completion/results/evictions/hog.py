#!/usr/bin/env python3
"""hog.py <GiB total> <GiB per step> <seconds between steps>: anonymous memory on 2 MiB pages,
taken step by step and held, to make the kernel compact and reclaim. Prints a line per step."""
import mmap, sys, time
total, step, pause = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
G = 1 << 30
held = []
got = 0
while got < total:
    m = mmap.mmap(-1, step * G, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    m.madvise(mmap.MADV_HUGEPAGE)
    for off in range(0, step * G, 4096):  # every 4 KiB page, so the count is right with or without huge pages
        m[off] = 1
    held.append(m)
    got += step
    print(f"{time.strftime('%H:%M:%S')} hog holds {got} GiB", flush=True)
    time.sleep(pause)
print("hog: holding; waiting for a kill", flush=True)
while True:
    time.sleep(1)
