# gpu-page-tables: what registering host memory costs a GPU, and who can see it

A small probe and its measurements, on the Mac Pro 2019 with four Vega II dies (ROCm 6.3.4,
kernel 6.10.5, amdgpu).

`hipHostRegister` pins host pages and makes them readable by the GPU, so that a copy from
them needs no staging buffer. To do that the driver writes the GPU's own page tables for
those pages, and the page tables live in the GPU's memory. Three things about them are easy
to miss:

1. **`hipMemGetInfo` does not count them.** The kernel does:
   `/sys/class/drm/cardN/device/mem_info_vram_used` (no root needed). A program that sizes
   its allocations by `hipMemGetInfo` can run out of memory with hundreds of megabytes
   "free".
2. **Their size depends on where the host pages lie in physical memory**, by a factor of 500:
   a run of 2 MiB of contiguous pages takes one 8-byte entry, 512 scattered 4 KiB pages take
   512.
3. **They are written on every card**, also on cards the process never uses, and they stay
   until the process ends: neither `hipHostUnregister` nor unmapping the memory gives them
   back.

This is what ended `ds-completion`'s server on its first long request
(`ds-completion/docs/steps.md`, step 320; first measured in its step 201).

## The measurement

`pt_probe MODE` makes N GiB of host memory in one of four ways, registers it in pieces of
1 GiB, and prints each card's used memory by both counts after every stage.

    make
    ./pt_probe anon-4k --gb 512 --touch-random   # the worst case
    ./pt_probe anon-2m --gb 512                  # the best case
    ./pt_probe file-seq --gb 64                  # 64 files of 1 GiB, read as cat reads them
    ./pt_probe file-random --gb 64               # the same files, faulted in at random
    rm -r pt_probe_files                         # the files of the two file modes

The file modes need no root: the probe drops its own files from the page cache with
`posix_fadvise(DONTNEED)`. `--devs N` uses only the first N devices; `--piece-mb N` changes
the piece size.

## Results

Growth of one card's used memory during the registration. It was the same on all four
cards in every run. The driver's count did not change in any run.

| host memory | size | the kernel's count | per GiB | time to register |
|---|---|---|---|---|
| anonymous, 2 MiB pages | 512 GiB | +2.0 MiB | 0.004 MiB | 54 s |
| anonymous, 4 KiB pages first touched in random order | 512 GiB | +1,026.0 MiB | 2.004 MiB | 666 s |
| anonymous, 2 MiB pages | 128 GiB | +0.5 MiB | 0.004 MiB | 13 s |
| anonymous, 4 KiB pages touched in order | 128 GiB | +71.2 MiB, later +160.9 MiB | 0.556, later 1.257 MiB | 25 s, 29 s |
| files faulted in at random, read-ahead off | 64 GiB | +128.3 MiB (twice) | 2.004 MiB | 16 s |
| files read from start to end | 64 GiB | +70.1 MiB, later +74.6 MiB | 1.096, later 1.165 MiB | 17 s, 16 s |

The arithmetic: an entry is 8 bytes. One GiB of 4 KiB pages is 262,144 entries, 2 MiB. One
GiB of 2 MiB pages is 512 entries, 4 KiB. The two ends of the table are those two numbers;
the 0.004 MiB over 2.000 in the worst case is the level above.

So half a terabyte of scattered pages costs a gigabyte on each card that the driver's count
never shows, and the same half terabyte in 2 MiB pages costs 2 MiB.

### What decides the size

Not whether the memory is a file or anonymous: scattered pages cost 2.004 MiB per GiB both
ways. What counts is whether neighbours in the mapping are neighbours in physical memory,
and the driver finds that out by itself: it merges adjacent pages into larger entries where
it can.

- **2 MiB pages** (`MADV_HUGEPAGE`; `AnonHugePages` in `/proc/self/smaps_rollup` showed all
  of it) are contiguous by construction: the best case, exactly.
- **Random first touch** gives every page a physical page in the order of asking: the
  worst case, exactly.
- **In between it depends on the machine's state.** The same in-order run cost 0.556 MiB
  per GiB early in the session and 1.257 after the 512 GiB runs had been through memory. A
  sequential file read cost 1.096 and 1.165: ext4 on this kernel has no large pages for
  files, so a file's pages are as adjacent as the allocator happens to make them.

The same was seen with the real model (289 GB of expert tensors, registered on four dies;
the all-4-KiB size is 565 MB per die):

| the model's page cache | free on a die by the kernel's count, of 0.75 GB by the driver's |
|---|---|
| filled by page faults | 0.15 to 0.18 GB |
| evicted by the 512 GiB run, then read back with `cat` | 0.18 to 0.21 GB |

Reading the files with `cat` before the start is said to make the tables smaller
(`ds-completion`'s step 201 measured 58% of the full size, a day after a boot). Here, on
memory that the probe had just fragmented, it gained 30 MB per die where those numbers
promise about 200. It probably
helps most right after a boot, when free memory is still in large runs; that was not
measured here.

### Every card, and for the life of the process

From `results/run3-anon-4k-random-16-one-die.txt`: 16 GiB registered by a process that uses
only GPU 0 (kernel's count | driver's count, MiB):

| stage | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
|---|---|---|---|---|
| start | 74.4 \| 130.0 | 10.5 | 10.5 | 10.5 |
| registered | 106.5 \| 130.0 | 42.5 | 42.5 | 42.5 |
| unregistered | 106.5 \| 130.0 | 42.5 | 42.5 | 42.5 |
| 5 s later | 106.5 \| 130.0 | 42.5 | 42.5 | 42.5 |
| the memory unmapped | 289.2 \| 276.0 | 42.5 | 42.5 | 42.5 |

All four cards grow by the same 32 MiB at the registration and keep it. (GPU 0's last step
is the copy test between the two rows: a copy has a cost of its own, about 146 MiB by the
driver's count and 183 by the kernel's.) The next process starts from 74.4 and 10.5 again:
the tables go when the process does.

## What to do about it

- Size GPU allocations by the kernel's count, or leave room for the worst case: 2 MiB of
  every card per GiB registered.
- Allocate before registering, or allocate everything at startup: a late allocation is the
  one that fails.
- Where the memory is the program's own, ask for 2 MiB pages before touching it. For a
  model file in the page cache there is no such switch on this filesystem.
- Register only what is read through the registration: the cost is per registered page,
  whether a copy ever touches it or not, and on every card.

## Files

| | |
|---|---|
| `pt_probe.cpp`, `Makefile` | the probe (`make`; `ROCM=<dir>` for another ROCm) |
| `results/run1-*.txt` | the first pass: four modes, all four dies (the probe's first form: its stages after "registered" differ) |
| `results/run2-*.txt` | the two ends at 512 GiB |
| `results/run3-*.txt` | one die only; the file modes and the in-order case again, after the 512 GiB runs |

Not measured: other GPUs, other drivers, other kernels; a machine right after a boot; a
filesystem with large pages for files.
