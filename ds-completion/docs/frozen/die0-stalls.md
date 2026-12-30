# Stalls on die 0 while an expert is copied into it (2026-11-24)

Why did the engine get 8% faster when the expert cache stopped loading into GPU 0 (step 86)? That change was kept
because it helped; the mechanism was never found.

**No demo without the engine:** benchmarks with the same copies show the small cost per launch (effect one) and not the
stalls (effect two). "Not reproduced outside the engine" below has what was tried.

**Since then** (the rest is as written that day, but for the notes that name a later step): measured again in step 399, the
same size and the same period, so step 86's rule stays. The cause is still not known. The recommendation to make die 1 the last
choice for a load is not today's way: a long prompt's loads go to die 1 more than to the others (step 361).

One day of measurements, together with [the registration](registration.md) (steps 201, 202), whose "Background" explains the dies, the experts, the cache
and its loads. Nothing in the engine was changed. The probes, their outputs and the build lines are in `results/register/1124/`
(see its `README.txt`). Numbers are from one boot (commit `c6c42fb`,
clock level 6, kernel 6.10.5, ROCm 6.3.4) and mostly from one or two runs each; where a figure is
an extrapolation or an inference, the text says so.

## Summary


- While a bulk copy from system RAM is in flight to GPU 0, GPU 0's kernels take 2.2 times as
  long. Copies to the other GPU of the same card cost about 6%; copies to the other card nothing.
- The slowdown is not uniform. About every 90 to 96 µs one kernel is held up by 50 to 70 µs.
- It does not depend on the loader's unpack kernel, on its separate stream, or on whether the
  copy's source is registered or pinned memory. Only not copying to GPU 0 avoids it, which is
  what step 86 did.
- A benchmark of plain kernels with the same copies does not reproduce the stalls, so the
  engine has some ingredient on GPU 0 that is still unidentified.
- Separately, every bulk copy to a card adds a few microseconds to each kernel launch on both
  GPUs of that card. That part is understood and reproduced.

## What was known

Step 86 saw that a draft (8 ms of work on die 0) took 14 to 18 ms whenever the cache was
loading an expert into die 0, and stopped loading into die 0. Step 122 measured that rule as
worth 8%. Two guesses, the host thread and the loader's unpack kernel, had been ruled out; the
mechanism stayed open.

## Effect one: a copy taxes every launch on its card (understood)

A microbenchmark: 400 small kernels in a row on die 0 take 0.98 ms with nothing else running.
With 6.27 MB copies running back to back in the background (13 GB/s):

| background copies | host to device | device to host |
|---|---|---|
| die 0 | 2.27 ms | 1.20 ms |
| die 1 (same card) | 2.28 ms | 1.10 ms |
| die 2 (other card) | 0.97 ms | 0.97 ms |

A single kernel reading 1 GiB (32 to 36 ms) is unaffected in every case. So this is a cost per
launch of about 3 µs, shared by the two dies of a card, for copies in the direction RAM to GPU.
It scales with how much of the time a copy is in flight (one copy per ms: 1.30 ms; one per 4 ms:
1.01 ms). A second stream running tiny kernels costs nothing by itself.

The reading that fits: a die fetches each launch's packet and arguments from system memory over
the card's PCIe link, and a bulk copy nearly fills that link (about 13.5 GB/s per card). That the
launch queues live in system memory is from knowledge of the runtime, not checked here. The
sharing per card and the direction are measured.

In the engine this is the 6% that loads into die 1 cost die 0.

## Effect two: periodic stalls when the copy lands on die 0 (not understood)

The engine was built with a switch that turns step 86's rule off and run under AMD's profiler
(`rocprofv3`, kernel and memory-copy traces; cpp-matrix prompt, 150 tokens, about 310 loads
into die 0). Each of the 72,000 kernels on die 0's main stream during generation was classed by
which load-sized copy was in flight when it started. Mean time per kernel:

| run | copy to die 0 | copy to die 1 only | none on this card |
|---|---|---|---|
| the engine's normal load | 47.8 µs | 22.7 µs | 21.4 µs |
| the same, repeated | 47.9 µs | 23.0 µs | 21.6 µs |
| unpack kernel skipped on die 0 | 47.3 µs | 22.2 µs | 21.5 µs |
| pinned path instead of registered on die 0 | 48.9 µs | 25.4 µs | 21.5 µs |

Load copies to die 0 were in flight 15 to 16% of the time. The slowdown is the same with the
unpack kernel removed and with the other source memory, and kernels close to an unpack kernel
are no slower than the rest (49 to 50 against 47 µs).

**The shape.** Kernel run times with a copy to die 0 in flight split into two groups:

| run time | copy to die 0 in flight | no such copy |
|---|---|---|
| under 20 µs | 58% | 74% |
| 20 to 60 µs | 3% | 17% |
| 60 to 100 µs | 32% | 7% |
| over 100 µs | 8% | 3% |

One stretch of die 0's main stream during a single 918 µs copy (µs from the copy's start):

| start | run | kernel |
|---|---|---|
| 216.8 | 88.5 | `copy16` |
| 305.3 | 71.7 | `moe_combine` |
| 377.0 | 8.0 | `hc_post` |
| 385.0 | 7.4 | a device-to-device copy |
| 392.4 | 73.0 | `gemv_partial_m` |
| 465.3 | 10.4 | `split_sum_m` |
| 475.7 | 78.2 | `hc_split` |

Over the four runs, the time from the end of one held-up kernel to the end of the next is
sharply peaked: 57% of 8,426 intervals fall between 80 and 100 µs (quartiles 91, 96, 114). So
while the copy runs, something recurs about every 93 µs and holds up whichever kernel is at the
head of the queue by 50 to 70 µs.

**Which kernels are hit** (pooled over the four runs, a hold-up counted as 40 µs or more above
the kernel's normal time):

| kernel's normal time | held up | mean added |
|---|---|---|
| under 6 µs | 6% | 8 µs |
| 6 to 12 µs | 48% | 33 µs |
| 12 to 25 µs | 52% | 33 µs |
| 25 to 50 µs | 77% | 47 µs |
| 50 to 120 µs | 21% | 20 µs |

Per kernel type the rates are consistent and far apart: `router` 94%, `hc_split` 83%, `copy16`
81%, most fp8 projections 60 to 95%; `hc_post`, `swiglu`, `rope` and `quant_act` 0 to 5%; the
long `attn_partial` (81 µs) 13% against 9% without a copy. The kernels run in a fixed order
within a layer, so a kernel's rate may say more about where it sits in that order than about
what it computes.

**Ruled out**, each by a measurement: the loader's unpack kernel and stream; registered against
pinned source memory; die 0's own small copies waiting behind the load's (one ends inside only
1% of held-up kernels); a queue waking from idle (95% of held-up kernels start when the previous
one ends); kernels of die 0's other streams running at the same time (3% overlap); a message
about queue oversubscription in the kernel log (none).

**Not reproduced outside the engine.** A benchmark with tiny, 23 µs and 75 µs kernels and the
same copies shows only the per-launch tax of effect one (a few µs, equal for die 0 and die 1),
with the kernels' reads packed or spread over 28 GiB. Its test kernel's timing shifted between
builds, so its figures are rough, but there is no sign of 70 µs hold-ups.

A caveat on the profiler's times: a kernel's reported start equals the previous kernel's end in
over 90% of cases, with no gap at all. So a "run time" here is probably the time from a kernel
reaching the head of its queue to its completion, launch latency included, and a hold-up may be
a delay in starting a kernel rather than in running it.

## How this fits step 86

Loads into die 0 make die 0's roughly 2,000 kernels per verify step take 2.2 times as long for
15 to 16% of the time, which is the order of the 8% of step 122. The earlier puzzle that the bus
tax alone was too small is resolved: most of it is effect two. The pinned path makes no
difference to it, in either direction.

## Recommendations

1. **Make die 1 the last choice for a load.** Its copies tax die 0 by about 6% while they fly,
   about a third of the time in these runs. One speed run with victims preferred on dies 2 and 3
   says whether the placement's loss outweighs it.
2. **Keep step 86's rule.** Nothing about how a load is issued changes the stalls.
3. **Trace the kernel driver during a copy to die 0.** A recurring 93 µs is specific enough that
   the driver's own trace events and the interrupts should show what it is.

## Speculation

Clearly marked as such: none of this is measured.

**What if the dense part were a few large kernels instead of about 2,000 small ones per step?**

- The per-launch tax (effect one) is per launch, so it would shrink in proportion. So would the
  launch overhead itself, which the timing page put at 7 to 12% of a step then.
- For the stalls the evidence points the same way, without settling it. The hold-ups come on a
  clock of about 93 µs, and what they cost depends on the kernel: 8 to 50 µs kernels gain 33 to
  47 µs each, the under-6 µs ones mostly slip through, and several 70 to 110 µs kernels are
  barely touched (`attn_partial` +7 µs, two fp8 projections +7 to +9 µs). If a hold-up delays the
  *start* of a kernel and leaves a running one alone, then one long kernel pays once where twenty
  short ones pay ten times, and fusion would remove most of the cost. If instead the die's
  computation is paused, a fused kernel would be paused just the same. Other 75 to 81 µs kernels
  are held up 44 to 74% of the time, so the first reading is not safe yet.
- If fusion did remove the stalls, die 0 could take cache loads again. Step 122 put the price
  of die 0's fixed set at 0.1 points of expert uses on GPUs, so the prize there is small; the
  larger prize would be the launch overhead and the tax from the other dies' loads.
- Plan item 14 already estimates fusion at 37 to 22 launches per layer for 2 to 3 ms per step.
  This study adds a second reason, not a new estimate.

**What might the 93 µs be?** A copy of 6.27 MB at 7 to 10 GB/s moves 0.65 to 0.9 MB in 93 µs,
so it could be the copy engine working in chunks of about that size, with something on the die
(an address-translation flush, a queue hand-over) at each chunk. That is a guess.

## Open questions

- What recurs every 93 µs during a copy to die 0, and what does the engine have on die 0 that
  the benchmark lacks? Kernel-side tracing, or removing die 0's other work piece by piece in a
  scratch build, would answer it.
- Is the period tied to bytes copied or to time? The pinned and registered runs can be compared
  by copy rate.

## How it was measured, and what to distrust

- Probes: `results/register/1124/`, with the build lines and which output belongs to which
  probe. The profiler's raw traces (108 MB) were not kept; the commands that write them are in
  the `README.txt` there, about two minutes per run.
- The profiled engine is a scratch copy with three environment switches
  (`scratch-build.diff`). The repository's engine was not changed.
- The profiler slows generation (37.6 to 38.1 t/s against 54.5 unprofiled in step 122), so no total from those
  runs is a speed measurement. In the run with the unpack kernel skipped, die 0's slots held the
  wrong experts: its timing was used, its text is not the model's.
- No kernel-side profile was available (no root; the installed `perf` does not match this
  kernel). Every statement about what the driver does inside is inferred from timing.

- An early reading was wrong and is corrected above: that a second stream's kernels slow the die (the test kernel was
  simply heavy).

## Addendum: the kernel's side (later the same day)

With kernel profiling and trace events opened by root for this boot, the stalls were looked
at from the driver's side (`results/register/1124/kernel-side.txt`).

- Sampled system-wide during generation, the host is quiet with loads into die 0 and without:
  no driver or interrupt function above 0.01% of samples, the same user-space profile. The
  speeds were 50.24 and 54.46 t/s (the 8% of step 122 again, this time not under the profiler).
- With trace events on the profiler's clock, every kernel completion on die 0 shows as an
  interrupt 2 to 6 µs after the kernel's reported end (27,000 interrupts per second on die 0,
  6,000 on each other die). A held-up kernel has no copy-engine interrupt and no other event
  inside it (1 to 5% of 2,769). The copy engines raise one interrupt per copy, not one per
  93 µs. No page-table or scheduler event occurs during generation at all.
- Cutting the load's copy into 256 KB or 64 KB pieces changes nothing: the share of held-up
  kernels and the drafts' time stay as with whole 6.27 MB copies, and the 64 KB run is slower
  for its extra calls.

So the hold-up is not started by the host, not marked by anything the driver sees, and not tied
to the size of one copy request. It happens inside the card while its copy engine is writing
into the die that is computing. That closes the cheap ways of finding a cause; what is left is
removing die 0's other work piece by piece, or accepting step 86's rule as the answer.

One more practical point from the interrupt counts: every kernel on die 0 raises a completion
interrupt, about 2,000 per verify step. Fewer, larger kernels would cut those too.
