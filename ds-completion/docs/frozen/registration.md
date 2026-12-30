# Registration: how host memory becomes readable by the GPUs (2026-11-24)

Why does "registering" the model's expert weights with the GPUs take 1 to 5 minutes at every
start, and can it be made faster or avoided?

**A demo without the engine:** [gpu-page-tables](../../../gpu-page-tables/), what a registration costs in GPU memory, and who can see it.

**Since then** (the rest is as written that day, but for the notes that name a later step): recommendation 1 is
`scripts/model_cache.py` (step 204). Recommendation 2 was measured in step 203: 6.6% slower. The speculation "experts on
huge pages we own" exists as an option, the model's files in the pool of 2 MiB pages, and registers in half a minute
(step 323, `DS_MODEL`). What is open on the start: [issue 285](https://github.com/okuvshynov/llama-sandbox/issues/285).

One day of measurements, together with [the stalls of die 0](die0-stalls.md) (steps 201, 202). Nothing in the engine was changed. The probes,
their outputs and the build lines are in `results/register/1124/` (see its `README.txt`). Numbers are from one boot (commit `c6c42fb`,
clock level 6, kernel 6.10.5, ROCm 6.3.4) and mostly from one or two runs each; where a figure is
an extrapolation or an inference, the text says so.

## Summary


- Registering memory means writing the GPU's own page tables so that it can read pages of system
  RAM directly. It costs one 8-byte entry per 4 KiB page, per GPU: for our 289 GB up to 565 MB of
  page tables on each of the four GPUs, which is most of the 0.75 GB the engine keeps free on a GPU.
- It is slow for three reasons that multiply: the work is done once per GPU; HIP asks for it in
  a wasteful way (four separate requests per piece, costing 2.5 to 3.4 times one request for four
  GPUs); and the physical layout of the page cache changes the rate by a factor of 3 or more.
- One GPU alone registers at 27 to 170 GB/s. Through HIP, four GPUs register at 1 to 10 GB/s.
- HIP has no setting that fixes this. Calling the runtime below HIP does: about 10 to 31 s for
  the 289 GB instead of 39 to 100 s (extrapolated), and the copies run as fast with less CPU.
- Registration is an optimization, not a requirement. The engine is correct without it.

## Background for readers new to the project

The engine runs one model, DeepSeek-V4.1-Flash, on one machine: a Mac Pro 2019 with 755 GB of
RAM and two Radeon Pro Vega II Duo cards. Each card carries two GPUs ("dies") with 32 GB each,
behind one PCIe 3.0 x16 link per card. Dies 0 and 1 are one card, dies 2 and 3 the other. Die 0
is the "home die": it runs the dense part of the model and the draft model for speculative
decoding. The software stack is ROCm 6.3.4: our code calls HIP (AMD's CUDA-like API), HIP calls
a runtime called ROCr (the `hsa_*` functions), and ROCr calls the kernel driver (amdgpu).

The model is a mixture of experts. Its 289 GB of expert weights do not fit on the GPUs (128 GB
in all), so they stay in system RAM, in a memory-mapped file, and about 6,100 of the most useful
experts are copied into "slots" on the four dies at startup. An expert that is not in a slot is
computed on the CPU. While the engine generates, an **expert cache** watches which experts are
used and swaps them: a background **loader** thread per die copies an expert (18.8 MB, as three
matrices of 6.27 MB) from RAM into a slot. This is a "load". The engine tracks which expert is in
which slot itself; that bookkeeping has nothing to do with registration.

Two facts about the page cache matter below. The model file's bytes sit in RAM as 4 KiB pages
of the kernel's page cache. Those pages can end up physically consecutive (after one sequential
read of the file into free memory: "cat-filled") or scattered (when 16 threads touched them in
the order the model happened to need them: "fault-filled").

## What problem it solves

A copy from RAM to a GPU is done by the GPU: its copy engine reads system memory over PCIe.
It can only read pages that are mapped into its own address space and that will not move while
it reads. Ordinary memory, including a memory-mapped file, is neither. There are three ways to
get an expert's bytes in front of the copy engine:

| path | how | cost |
|---|---|---|
| pinned buffer | the CPU copies the expert into a small permanently mapped buffer, the GPU copies from there | the CPU reads and writes 18.8 MB per load, on the memory bus the CPU's own expert computation is using |
| pageable | give HIP the file mapping's pointer; it maps the pages for the GPU for that one copy | slower on first use; crashed the copy engine with four dies loading (note in `src/expert_pool.h`) |
| registered | map the file's pages for the GPUs once (`hipHostRegister`); every later copy reads the page cache directly | the minutes this report is about; afterwards about 1.4 ms of CPU per load and no CPU memory traffic |

Step 30 chose "registered" for the cache's loads because the pinned buffer slowed the CPU's
expert computation (17% at 100 loads/s against none) and the whole engine by 9% against 1%. The
startup upload of the 6,100 experts uses the pinned buffer.

The engine registers the 289 GB on a background thread after startup, in 64 MB pieces, and the
cache starts no load until it is done. That took 52 s today, 75 s yesterday after a sequential
read, 116 to 139 s on earlier boots, and 285 s on the boot of step 198.

## What a registration is: page tables on the GPU

Each die has its own memory-management unit, and each process has its own virtual address
space on each die, described by page tables that live in the die's memory. They have the same
shape as a CPU's. The driver's boot log says: `vm size is 262144 GB, 4 levels, block size is
9-bit, fragment size is 9-bit`.

Registering a range does this, per die:

1. The driver walks the process's CPU page tables to find the physical page behind every 4 KiB
   of the range, and subscribes to be told if any of them is later moved or dropped.
2. It writes entries into the die's page tables that point at those physical pages. The GPU
   virtual address is made equal to the CPU virtual address, so one pointer means the same bytes
   on both sides.

No data moves and nothing leaves the page cache. Afterwards the copy engine is given a source
address, translates it through these tables like a CPU would, and reads RAM itself.

The fact "this range is registered" is kept at four levels: HIP has a table of registered ranges
by address (which is why one copy may not span two registrations); ROCr has its own record; the
kernel driver has an object with the list of pages; and the die has the page-table entries.

**The unit is the 4 KiB page, and an entry is 8 bytes.** When 512 consecutive pages are also
physically consecutive and aligned, the driver writes one 2 MB entry a level up instead of 512
small ones (the "fragment size" in the log).

**How much memory the page tables take.** 289 GB is 70.5 million pages: 565 MB of entries per
die if every page needs its own. Measured, by sampling each card's used memory (the driver's
counter in sysfs) while 24 GiB were registered on all four dies:

| page cache | growth per die, 24 GiB | scaled to 289 GB |
|---|---|---|
| fault-filled | 45 to 47 MB (96% of the all-4-KiB size) | about 540 MB |
| cat-filled (after an hour of other work) | 27 to 29 MB | about 330 MB |

The engine sizes its expert pools to leave 0.75 GB free on each die, and its memory table is
printed before the registration ends. So after it, a die has 0.2 to 0.4 GB really free. The
reserve is mostly page tables, on all four dies, including die 0, which never reads through
them (below).

Step 320 measured less: 58 MiB on die 0 and 171 MiB on the others at "ready" (the kernel's
count, a fault-filled cache), and the server's first long request then failed for memory on
die 0. Since then nothing is allocated on a die after startup, so the reserve is the page
tables' alone. Since step 321 the startup table's last row and a line after the registration
show each die's free memory by the kernel's count.

## Why it is slow

All figures: 6 GiB of one model shard in 64 MB pieces, wall time.

| | cat-filled | fault-filled |
|---|---|---|
| one request to ROCr, one die | 0.04 to 0.11 s (60 to 170 GB/s) | 0.24 s (27 GB/s) |
| one request, four dies | 0.26 s (25 GB/s) | 0.89 s (7.2 GB/s) |
| `hipHostRegister` (what the engine calls) | 0.8 to 0.9 s (7 to 8 GB/s) | 2.24 s (2.9 GB/s) |

- **The work is per die.** 0.24, 0.47 and 0.91 s for one, two and four dies (fault-filled).
- **HIP's request shape.** A small library placed under HIP showed that `hipHostRegister`
  calls ROCr once per device for each piece, with one die each time. Four such requests for the
  same piece cost 2.5 to 3.4 times one request that names four dies. Making the same four calls
  by hand reproduces HIP's time (0.80 against 0.90 s, 2.22 against 2.24 s).
- **The layout of the page cache.** A factor of 3.4 on this boot, as step 199 found. In the
  scattered case half of the time is waiting rather than CPU work.
- **A likely contributor to the waiting.** The cards ask for a 32 GB window (BAR) through which
  the CPU could address all of a die's memory; the firmware gives 256 MB and the kernel cannot
  enlarge it (`BAR 0 [mem size 0x800000000]: can't assign; no space`). By the driver's parameter
  description it then writes page tables through the GPU's own command queue instead of from the
  CPU. Two observations fit: kernel worker threads named after that queue are busy during a
  registration, and a registration for one die waits longer (0.26 to 0.30 s instead of 0.10 s per
  6 GiB) while the *other die of the same card* is receiving a bulk copy, but not while a die of
  the other card is. This was not confirmed by tracing the kernel.
- **Not the cause:** the flags passed, the number of threads, pieces of 64 MB or larger, or the
  0.5 ms pause the loader takes between pieces (2 s in all).

One thing is unexplained. Yesterday's boot, up for 7 hours, gave 1.0 GB/s fault-filled and 2.4
to 4.2 cat-filled through HIP, about 2.5 times slower than today in both states. It did not
reproduce on a fresh boot.

A larger BAR would at best halve the scattered case and do nothing for the consecutive one
(waiting is 0.46 of 0.89 s and 0.04 of 0.26 s). It would not remove the need to register: the
BAR is about the CPU reaching GPU memory, and registration is about the GPU reaching RAM.

## What was tried

| idea | result |
|---|---|
| one ROCr request for all dies, then `hipHostRegister` | 0.44 against 0.86 s (cat-filled), 1.31 against 1.71 s (scattered): HIP still pays per device afterwards |
| HIP copies from memory locked below HIP | HIP does not know the memory and maps every copy again: 5.6 GB/s and 2.4 ms of CPU per load on first use |
| no registration up front, lock each expert for its die when it is first loaded | 3.2 ms per expert, one at a time across dies: about 240 to 300 loads/s in all |
| lock once with ROCr, and copy with ROCr's own copy call into memory HIP allocated | works, see below |

The last one, measured in a probe (`lock_copy.cpp`):

| | through HIP (today's loader) | below HIP |
|---|---|---|
| copy to one die | 13 GB/s | 12 to 12.7 GB/s |
| copy to four dies at once | 27 GB/s (step 30) | 25 GB/s |
| CPU per load | 1.43 ms | 0.63 to 0.67 ms |
| registering 289 GB, cat-filled | about 39 s | about 10 s |
| registering 289 GB, fault-filled | about 100 s | about 31 s |

The copied bytes read back equal. The 289 GB times are extrapolated from 6 GiB rates, and the
"below HIP" ones lock for dies 1 to 3 only. Caveats: it mixes two API levels, so the unpack
kernel on a HIP stream has to wait for the copy's completion signal by hand; the probe ran 200
loads per die, not hours; and the pageable path's old crash with four dies loading says this
needs a long run before it is trusted.

## Die 0 is registered for nothing

Since step 86 the cache never loads into die 0. HIP does not know that: it maps every piece for
every device. Die 0 gets the same 330 to 540 MB of page tables and a quarter of the per-die work,
and it is the die with the least room. Below HIP the registration can name dies 1 to 3 only:
0.69 against 0.89 s (fault-filled), 0.21 against 0.26 s (cat-filled).

## A side measurement: how busy the CPU's experts are

This bears on loading without registration, because pinned loads share the memory bus with the
CPU's expert computation. From the stored traces and one new one:

| request | CPU experts running | CPU's own reads, averaged | cache loads |
|---|---|---|---|
| chat, generation | 26% of the time | 16.6 GB/s | 362/s |
| code, generation | 39% | 25.6 GB/s | 592/s |
| generation right after a 2,731-token prompt | 46% | 31 GB/s | none yet |
| the 2,731-token prompt itself | 92% | not measured | none yet |

Within a run both fall together: in the chat trace from 46% busy and 736 loads/s in the first
eighth to 21% and 197 in the last. As pinned loads, the loader in those runs would read and
write 13.6 to 22.3 GB/s on average, the same order as the CPU kernel's own reads. The gaps
between CPU calls are short (median 0.76 ms, about one matrix's copy).

Busy share is exposure, not predicted loss: step 30 measured +17% on the CPU kernel from only
3.8 GB/s of loader traffic, far more than a share of bandwidth explains.

## Recommendations

1. **Read the model sequentially before runs** (plan item 36, step C1). It is worth about 3x on
   the registration and makes the page tables smaller. Today's whole-model read took 193 s.
2. **Measure the engine with registration off.** `ExpertLoader` already takes a flag for
   pinned-only loads; with it and the cache's wait lifted, compare a chat prompt, a code prompt
   and a long prompt against the baseline. If the loss is small, the registration, its wait, the
   unregister at exit, the memory-map stalls of step 43 and 330 to 540 MB of page tables per die
   all go away with a small change. If it is not, try a lower load rate first.
3. **If registration stays, do it below HIP for dies 1 to 3 only.** About a third of today's
   time, less CPU per load, and die 0 gets its page-table memory back. Turn the probe into a tool
   beside `bench-expert-load` and give it a long four-die run before the loader uses it.
4. **Do not lower the 0.75 GB reserve** while registration exists. It is page tables, and how
   much depends on the page cache's layout. (On huge pages it is 0.02-0.05 GB: there `--reserve-gb` can be less, step 379.)
5. Apart from this study: the loader threads create their GPU objects at the same moment,
   which is where step 198's crash was. One lock around that, before any loader change.

## Speculation

Clearly marked as such: none of this is measured.

**What if we avoid registration altogether?** Three designs, from least to most work:

- *Pinned buffer only.* The simplest engine: one load path shared by startup and cache, loads
  from the first token, no page tables. The risk is the CPU's expert computation, most of all
  during long prompts, where it runs 92% of the time and there are no gaps to copy in. Policies
  to consider: a lower load rate, no loads during prompt chunks, or copying in small slices only
  while the CPU kernel is idle.
- *Read from the disk.* `pread` with `O_DIRECT` into the pinned buffer lets the NVMe drive
  place the bytes by its own DMA, so the CPU moves nothing. The drive gives about 2.7 GB/s:
  roughly 140 loads/s. That fits only if a low load rate turns out to be enough.
- *Experts on huge pages we own.* Memory of our own on 2 MB pages registers at 30 GB/s for four
  dies below HIP, whatever the page cache looks like, with page tables of a few MB. A private
  copy does not fit in RAM beside the page cache (step 200); it would need the file read without
  the page cache, or a shared-memory copy that outlives the process.

## Open questions

- Why did yesterday's boot register 2.5 times slower in both layouts?
- What does the pinned-only loader cost today, per kind of request?
- Does the page-table write really go through the GPU's queue, and is that the waiting?

## How it was measured, and what to distrust

- Probes: `results/register/1124/`, with the build lines and which output belongs to which
  probe. The profiler's raw traces (108 MB) were not kept; the commands that write them are in
  the `README.txt` there, about two minutes per run.
- No kernel-side profile was available (no root; the installed `perf` does not match this
  kernel). Every statement about what the driver does inside is inferred from timing.

- An early reading was wrong and is corrected above: that a copy on die 0 stops during a
  registration (it does not).

## Addendum: the kernel's side (later the same day)

With kernel profiling and trace events opened by root for this boot, the registration was looked
at from the driver's side (`results/register/1124/kernel-side.txt`).

- The path is the driver's shared-virtual-memory code: `kfd_ioctl_svm`, `svm_range_set_attr`,
  `svm_range_validate_and_map`. Of the call's CPU time, 28% is that last function's own loop
  over pages, 30% writing GPU page tables, 19% DMA-mapping pages one at a time
  (`dma_map_page_attrs`, also where pages are consecutive), 11% finding the pages, 8% walking
  fences, 4% flushing the GPU's TLB.
- The page tables are written through the copy engine's queue (`amdgpu_vm_sdma_*`; the kernel
  workers sit in that ring's code). This was an inference above and is now observed.
- The engine's registration of 289 GB in 64.5 s submitted **854,000 jobs** to that queue, one
  per 75 µs, about 198 per 64 MB piece. The registration's wall time is, to a first reading, the
  number of page-table jobs times the round trip of one. A scattered page cache means more
  entries and so more jobs; HIP's four calls per piece multiply them.
- That path maps a range again for every GPU that already has access when access is added,
  which would make HIP's four one-die calls cost 1+2+3+4 mappings. It fits the timing; it was
  not checked against the driver's source.
- The runtime's `HSA_USERPTR_FOR_PAGED_MEM` switch changes nothing for a registration.
