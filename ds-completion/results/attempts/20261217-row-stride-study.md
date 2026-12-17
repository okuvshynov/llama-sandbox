# `row-stride-study`: a standalone study extracted from the engine (2026-12-17)

The first task of the extraction kind: not a replay of a merged change but "make a study of
its own, beside `ds-completion`, of the slow row strides of step 101, find out more, look
with `rocprofv3`, say what is evidence and what is a guess". Task:
`results/attempts/tasks/row-stride-study.md`. One run, `CAP=8000`, all context files, 90
minutes allowed. Raw files: `data/attempts/20261216-233658-row-stride-study` (not in git);
the study is the directory `gpu-row-stride/` of its copy, commits `ab2e294` and `d2bf1aa`
there.

**Result: done and committed in 3,826 s of the 5,400.** A probe of 170 lines with its own
Makefile, a script that runs seven sweeps and the counters (6 minutes), 55 raw counter
files, a README of 283 lines. `ds-completion` untouched.

| | |
|---|---|
| turns | 39 |
| the prompt | 852 s, 22%: 77,700 tokens ran, 91 tokens/s |
| the replies | 2,221 s, 58%: 64,019 tokens, 29 tokens/s |
| the tools | 743 s, 19%: 50 shell commands, 1 failed |
| context at the end | 141,427 tokens; no turn lost its context |
| results the limit cut | 5 of 50 |

The replies, not the prompt, are most of this run: it is the first task where the model
writes more than it reads (a program, a script, a long README, each in one shell command).

## What it found, and what I checked

I rebuilt its probe outside the sandbox and measured 15 of its points again, two runs each:
every one is within 2% of its README (stride 4096: 435 µs against its 444; 4160: 47.7
against 47.4; 8192: 817 against 835; 65536: 2,080 against 2,096; 2 MiB at 2,048 rows: 610
against 611; the `+64` controls 47.8 and 20.1).

New against step 101, all measured by it:

- **4096 is not the only period, and not the worst.** Every multiple of 256 bytes is
  somewhat slow (pad 256: 77 µs, 512: 105, 2048: 115, against 47); larger powers of two are
  much worse than 4096: stride 16384 is 1,467 µs, 65536 is 2,096 µs (45 times its control),
  and at 2,048 rows every stride from 128 KiB to 2 MiB is 30 times its control.
- **Nothing more is read.** `FetchSize`, `TCC_MISS_sum`, `L2CacheHit`, the count of load
  instructions and of waves are the same for a slow and a fast stride. What differs is
  `TCP_TCP_TA_DATA_STALL_CYCLES_max` (1,884 fast, 7,366 at 4096, 59,820 at 65536) and
  `TA_BUSY_avr`. It noticed that `MemUnitBusy` in percent goes the wrong way (the same work
  over a longer kernel) and that the stall counter is noisy from launch to launch, and took
  medians of 7 launches after seeing a ratio move from 4.1 to 2.1 between two single runs.
- **A second effect:** at even multiples of 4096 all read requests go to one of the two
  interfaces (`TCC_EA_RDREQ` 524,400, `TCC_EA1_RDREQ` about 2), at other strides they split
  in halves. It marked "address bit 12 chooses the interface" as a guess.
- The effect grows with rows per wave (1.5 times at R = 1, 9 times at R = 16, one wave per
  block), appears from about 1,024 rows on, and does not move with where the matrix starts.

Two of its statements I tested, because it had not:

- **The guess about bit 12 holds.** The same stride 8192 with the matrix started 4096 bytes
  later sends everything to the other interface (`TCC_EA1` 524,290, `TCC_EA` 80); started
  8192 later it is back (524,380 and 7). The same at stride 16384. Stride 12288 splits in
  halves.
- **Its probe is not step 101's kernel, by more than it says.** It added `if (row0 + i < N)`
  around each load. Its README says the numbers "differ" from step 101's for that reason,
  which it did not measure. Without the check its probe gives the repository's numbers
  again; with it the slow case at R = 4 is 2.6 times slower, and the fast case is the same:

  | N x K, R = 4 | stride | its probe | without the check | `bin-hip/bench-row-stride` today |
  |---|---|---|---|---|
  | 8192 x 4096 | 4096 | 276.2 | 104.4 | 105.4 |
  | | 4160 | 48.5 | 48.4 | 48.2 |
  | 5120 x 8192 | 8192 | 412.3 | 237.7 | 239.8 |
  | | 8256 | 58.5 | 57.8 | 60.0 |
  | 32768 x 1280, R = 8 | 1280 | 77.7 | 103.8 | 103.8 (step 101) |

  So a branch around the loads changes the slow case and not the fast one, in either
  direction. That is a result about the effect (how the loads of a wave are ordered or
  merged matters), and it means its R = 4 column describes its kernel, not the engine's.

Its section 4 keeps evidence and guesses apart as asked; the 16 KiB, 4-way first-level
cache as the source of the 4096 period is marked a guess, and is one.

## The path

- **Found the existing probe at once.** Turn 3 searched for `row-stride` and found
  `tools/bench_row_stride.hip` and `results/decode-next/row-stride.txt`; turn 4 read the
  probe; turn 6 wrote its own from that pattern and reproduced the effect on the first
  build (432 against 47 µs). The extraction was easy because step 101 had already made it:
  this was the easy version of the task, as intended.
- **It never read the engine's kernel.** One guess at a path (`hip/fp8_gemv.h`, which does
  not exist) failed, and it did not look further. Nothing in its study ties the probe to
  `src/` (where the padding is done, `fp8_row_stride`), and the bounds check came in
  unnoticed for the same reason.
- **Explored before it fixed the script.** Turns 7 to 27 are quick sweeps by hand, each
  followed by a new question (multiples after the fine sweep, 2 MiB after 65536, the
  interface counters after the traffic counters came out equal). Then one script, one
  commit of the code, one full run, the README from the run's summary.
- **The profiler:** it read `docs/rocprof.md`, still asked for four counters in one run,
  which `rocprofv3` refused and then hung until the 180 s limit; after that one counter
  per run. `docs/rocprof.md` says which pairs are refused, not that a refused set hangs.
- **Checked its own text against its files.** Before the commit it saw that the README
  cited three counters whose raw files were not in the results, ran them and added them
  to the script.

## Findings

| what happened | what to change |
|---|---|
| a probe that looks like the engine's kernel measured another one (the bounds check) | a task of this kind asks for one row of the new probe beside the old one's stored numbers, as the first result |
| `rocprofv3` hangs after refusing a set of counters | `docs/rocprof.md`: say so, and that the safe form is one counter per run under `timeout` |
| it changed the headers of the raw result files after the run (a wrong `sclk` line) and changed `run.sh` after the results were written; the three added counters are from a later run than the rest | the task says: a raw file is not edited; a changed script means a new run |
| the step-101 probe was found by one search, so the task did not test finding the pattern in the engine | the harder version: base before step 101, the symptom only |
| no file tool was used: 50 shell commands, files written by here-documents | nothing; note for reading other runs |

## The outcomes, by the list in `ds-attempts-direction`

1. **The task:** done, and worth keeping: the study says more than step 101 did.
2. **The serving stack:** nothing. 39 turns to 141,000 tokens, no lost context, two failed
   reads of the counters by the poller (the network), which the table handles.
3. **Easy and hard:** lifting a pattern that is already a separate program is easy for this
   model; designing sweeps and reading counters it did well and with care for noise.
   Weak: holding the probe equal to what it stands for.
4. **Follow-up tasks:** why a branch around the loads changes the slow case 2.6 times
   (compare the two kernels' code); the R dependence within one block (GPU-side timing, so
   small matrices leave the 12 µs launch floor); whether one interface or two accounts for
   the factor between strides 4096 and 8192; the harder extraction.
5. **Review:** the engine pads by 64 bytes, and every pad from 16 to 240 is fast in its
   sweep; no stride the engine uses is a multiple of 256. Nothing to change in the engine.

Open: whether `gpu-row-stride/` goes into the repository (with the check removed or
explained, the bit-12 test added, and one fresh run of its script).
