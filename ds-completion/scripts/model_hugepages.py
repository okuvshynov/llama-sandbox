#!/usr/bin/env python3
"""The model's shards copied into a hugetlbfs directory: 2 MiB pages that the kernel neither
reclaims nor moves, and that stay until the files are removed or the machine restarts
(docs/plan.md item 36, C2; step 323).

    scripts/model_hugepages.py plan   <first shard>         # the two sudo commands to run first; changes nothing
    scripts/model_hugepages.py pages  <first shard>         # the number of 2 MiB pages alone (scripts/boot/install.sh)
    scripts/model_hugepages.py copy   <first shard> <dir>   # ~3 min from the disk
    scripts/model_hugepages.py verify <first shard> <dir>   # every byte against the disk
    scripts/model_hugepages.py remove <dir>                 # the copies gone, the pages back in the pool

The source is read with O_DIRECT, so the page cache does not fill with a second copy. A file in
hugetlbfs cannot be written with write(): the copy goes through a mapping. Its size is the
shard's rounded up to 2 MiB; the bytes after the shard's end are zero.
"""
import hashlib
import mmap
import os
import queue
import re
import sys
import threading
import time

HUGE = 2 << 20
CHUNK = 64 << 20  # a multiple of HUGE
THREADS = 8
POOL = "/sys/kernel/mm/hugepages/hugepages-2048kB/"


def say(*a):
    print(*a, flush=True)


def shards(first):
    m = re.search(r"-00001-of-(\d{5})\.gguf$", first)
    if not m:
        sys.exit("expected the first shard (...-00001-of-000NN.gguf): " + first)
    paths = [first[: m.start()] + "-%05d-of-%s.gguf" % (i, m.group(1)) for i in range(1, int(m.group(1)) + 1)]
    for p in paths:
        if not os.path.isfile(p):
            sys.exit("no such shard: " + p)
    return paths


def padded(n):
    return (n + HUGE - 1) // HUGE * HUGE


def open_direct(path):
    try:
        return os.open(path, os.O_RDONLY | os.O_DIRECT), True
    except OSError:
        return os.open(path, os.O_RDONLY), False


def run(jobs, work):
    """work(job, buf) on THREADS threads, each with a page-aligned buffer of CHUNK bytes; a line every 10 s."""
    q = queue.Queue()
    total = sum(j[-1] for j in jobs)
    for j in jobs:
        q.put(j)
    done, errors, lock, t0 = [0], [], threading.Lock(), time.monotonic()

    def loop():
        buf = mmap.mmap(-1, CHUNK)
        while not errors:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            try:
                work(j, buf)
            except Exception as e:  # noqa: BLE001: reported below, and every thread stops
                errors.append("%s at offset %d: %s" % (j[0], j[1], e))
            with lock:
                done[0] += j[-1]

    ts = [threading.Thread(target=loop) for _ in range(THREADS)]
    for t in ts:
        t.start()
    while any(t.is_alive() for t in ts):
        time.sleep(10 if total > 20 * CHUNK else 0.05)
        s = time.monotonic() - t0
        say("  %6.1f of %.1f GiB, %5.0f s, %.2f GB/s" % (done[0] / 2**30, total / 2**30, s, done[0] / 1e9 / max(s, 1e-9)))
    if errors:
        sys.exit("FAILED: " + errors[0])
    return time.monotonic() - t0


def pread_full(fd, mv, off, direct):
    """Reads into all of mv from offset off; with O_DIRECT the length asked for is whole 4 KiB blocks."""
    got = 0
    while got < len(mv):
        want = len(mv) - got
        if direct:
            want = (want + 4095) // 4096 * 4096
        n = os.preadv(fd, [mv[got : got + want]], off + got)
        if n <= 0:
            break
        got += n
    return min(got, len(mv))


def pages(first):
    return sum(padded(os.path.getsize(p)) for p in shards(first)) // HUGE


def plan(first):
    paths = shards(first)
    n = pages(first)
    have, free = (int(open(POOL + f).read()) for f in ("nr_hugepages", "free_hugepages"))
    mem = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
    say("%d shards, %.1f GiB: %d pages of 2 MiB" % (len(paths), n * HUGE / 2**30, n))
    say("the pool: %d pages, %d free; memory: %.0f GiB, %.0f GiB free, %.0f GiB of page cache"
        % (have, free, mem["MemTotal"] / 2**20, mem["MemFree"] / 2**20, mem["Cached"] / 2**20))
    need = have - free + n
    if need * HUGE > mem["MemTotal"] * 1024:
        # the pool is counted, not what is in it: with a model already there this is a second one
        say("The pool has %d pages in use, and %d more make %.0f GiB, above the memory: no command."
            % (have - free, n, need * HUGE / 2**30))
        say("If the files in use are this model's copy, nothing is to do; another model's: remove it first")
        say("  (scripts/model_hugepages.py remove <dir>).")
        return
    # written to be pasted by a user who has sudo: `sudo echo N > file` does not work, the
    # shell opens the file before sudo runs. tee prints what it was given, so the cat after
    # it is what shows how many pages the kernel found.
    say("Once per boot (soon after it: the pool needs contiguous free memory):")
    say("  echo %d | sudo tee %snr_hugepages > /dev/null && cat %snr_hugepages" % (need, POOL, POOL))
    say("  sudo mkdir -p /dev/hugepages/ds && sudo chown %s /dev/hugepages/ds" % os.environ.get("USER", "$USER"))
    say("The cat has to print the number asked for; less: memory was not contiguous, reboot and do it first.")
    say("Then:  scripts/model_hugepages.py copy %s /dev/hugepages/ds" % first)


def copy(first, dst):
    paths = shards(first)
    fs = os.statvfs(dst)
    need = sum(padded(os.path.getsize(p)) for p in paths)
    # the pool's own count: statvfs says 0 blocks free for a hugetlbfs mounted without a size
    free = int(open(POOL + "free_hugepages").read()) * HUGE
    if fs.f_bsize == HUGE and free < need:
        sys.exit("the pool has %.1f GiB free, the model needs %.1f: see `plan`" % (free / 2**30, need / 2**30))
    if fs.f_bsize != HUGE:
        say("# NOTE: %s is not on 2 MiB pages (block size %d)" % (dst, fs.f_bsize))
    maps, jobs = {}, []
    for p in paths:
        size, out = os.path.getsize(p), os.path.join(dst, os.path.basename(p))
        fd = os.open(out, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644)
        os.ftruncate(fd, padded(size))
        src, direct = open_direct(p)
        maps[p] = (memoryview(mmap.mmap(fd, padded(size))), src, direct)
        os.close(fd)
        jobs += [(p, off, min(CHUNK, size - off)) for off in range(0, size, CHUNK)]

    def work(job, _buf):
        p, off, n = job
        mv, src, direct = maps[p]
        want = min(padded(n), len(mv) - off) if direct else n  # room for O_DIRECT's whole blocks
        if pread_full(src, mv[off : off + want], off, direct) < n:
            raise OSError("short read")

    say("copying %d shards, %.1f GiB, to %s" % (len(paths), need / 2**30, dst))
    s = run(jobs, work)
    say("copied in %.0f s. Run the engine with  -m %s" % (s, os.path.join(dst, os.path.basename(paths[0]))))


def verify(first, dst):
    paths = shards(first)
    maps, jobs = {}, []
    for p in paths:
        size, out = os.path.getsize(p), os.path.join(dst, os.path.basename(p))
        if os.path.getsize(out) < size:
            sys.exit("FAILED: %s is %d bytes for a shard of %d" % (out, os.path.getsize(out), size))
        fd = os.open(out, os.O_RDONLY)
        src, direct = open_direct(p)
        maps[p] = (memoryview(mmap.mmap(fd, os.path.getsize(out), prot=mmap.PROT_READ)), src, direct)
        os.close(fd)
        jobs += [(p, off, min(CHUNK, size - off)) for off in range(0, size, CHUNK)]

    def work(job, buf):
        p, off, n = job
        mv, src, direct = maps[p]
        b = memoryview(buf)
        if pread_full(src, b[:n] if not direct else b[: (n + 4095) // 4096 * 4096], off, direct) < n:
            raise OSError("short read")
        # by a hash of each side: hashlib works without the interpreter's lock, a comparison of
        # two memoryviews holds it (0.5 GB/s for all threads together)
        if hashlib.blake2b(b[:n]).digest() != hashlib.blake2b(mv[off : off + n]).digest():
            raise OSError("the copy differs from the disk")

    say("comparing %d shards with %s" % (len(paths), dst))
    s = run(jobs, work)
    say("all bytes equal (%.0f s)" % s)


def remove(dst):
    n = 0
    for f in sorted(os.listdir(dst)):
        if f.endswith(".gguf"):
            os.unlink(os.path.join(dst, f))
            n += 1
    say("%d files removed from %s; the pool: %s pages free of %s"
        % (n, dst, open(POOL + "free_hugepages").read().strip(), open(POOL + "nr_hugepages").read().strip()))


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 2 and a[0] == "pages":
        print(pages(a[1]))
    elif len(a) == 2 and a[0] == "plan":
        plan(a[1])
    elif len(a) == 3 and a[0] == "copy":
        copy(a[1], a[2])
    elif len(a) == 3 and a[0] == "verify":
        verify(a[1], a[2])
    elif len(a) == 2 and a[0] == "remove":
        remove(a[1])
    else:
        sys.exit(__doc__)
