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

It was found in `ds-completion` (`ds-completion/docs/steps.md`, steps 201 and 320), where it
ended a server on its first long request.

## The measurement

`pt_probe` makes N GiB of anonymous host memory in one of two ways, registers it in pieces
of 1 GiB, and prints each card's used memory by both counts after every stage: made,
registered, unregistered, 5 s later, a part registered again and copied from, unmapped.

    make
    ./pt_probe 4k --gb 512    # 4 KiB pages, first touched in random order: the worst case
    ./pt_probe 2m --gb 512    # 2 MiB pages: the best case

`--devs N` uses only the first N devices; `--piece-mb N` changes the piece size. It needs no
root.

## Results

Growth of one card's used memory during the registration. It was the same on all four
cards in every run. The driver's count did not change in any run.

| host memory | size | the kernel's count | per GiB | time to register |
|---|---|---|---|---|
| 4 KiB pages, scattered | 512 GiB | +1,026.0 MiB | 2.004 MiB | 666 s |
| 2 MiB pages | 512 GiB | +2.0 MiB | 0.004 MiB | 54 s |
| 4 KiB pages, scattered | 16 GiB | +32.1 MiB | 2.004 MiB | 4.2 s |
| 2 MiB pages | 16 GiB | +0.1 MiB | 0.004 MiB | 1.7 s |

The arithmetic: an entry is 8 bytes. One GiB of 4 KiB pages is 262,144 entries, 2 MiB. One
GiB of 2 MiB pages is 512 entries, 4 KiB. The two ends of the table are those two numbers;
the 0.004 MiB over 2.000 in the worst case is the level above.

So half a terabyte of scattered pages costs a gigabyte on each card that the driver's count
never shows, and the same half terabyte in 2 MiB pages costs 2 MiB.

### What decides the size

Whether neighbours in the mapping are neighbours in physical memory. The driver finds that
out by itself: it merges adjacent pages into larger entries where it can.

- **2 MiB pages** (`MADV_HUGEPAGE`; `AnonHugePages` in `/proc/self/smaps_rollup` showed all
  of it) are contiguous by construction: the best case, exactly.
- **Random first touch** of 4 KiB pages gives every page a physical page in the order of
  asking: the worst case, exactly.
- **Anything else lies between the two** and depends on how fragmented free memory is.
  The probe's earlier form (commit b4539a1, with its results) also measured 4 KiB pages
  touched in order (0.56 MiB per GiB, and 1.26 later in the same session) and file pages
  (1.10 to 1.17 read in order, 2.004 faulted in at random).

### Every card, and for the life of the process

From `results/4k-16-one-die.txt`: 16 GiB registered by a process that uses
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
- Where the memory is the program's own, ask for 2 MiB pages before touching it.
- Register only what is read through the registration: the cost is per registered page,
  whether a copy ever touches it or not, and on every card.

## Files

| | |
|---|---|
| `pt_probe.cpp`, `Makefile` | the probe (`make`; `ROCM=<dir>` for another ROCm) |
| `results/4k-512.txt`, `results/2m-512.txt` | the two ends at 512 GiB (run with the probe's earlier form: the same two cases, without the last stage) |
| `results/4k-16.txt`, `results/2m-16.txt` | the two ends at 16 GiB |
| `results/4k-16-one-die.txt` | 16 GiB, one die used |

Not measured: other GPUs, other drivers, other kernels.
