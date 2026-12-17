# gpu-row-stride: reading matrix rows a multiple of 4096 bytes apart

A standalone probe of an effect [ds-completion](../ds-completion/) met in its step 101: on
this machine's GPUs a kernel that reads a matrix row by row is several times slower when the
rows start a multiple of 4096 bytes apart than when the same bytes lie 64 bytes further
apart. The step measured that and padded the rows; it left the cause open. This study
reproduces the effect outside `ds-completion`, maps what it depends on, and looks at it with
`rocprofv3` hardware counters. The cause is still not established; the last section says
what the measurements support.

Machine: Mac Pro 2019, four Vega II dies (gfx906), ROCm 6.3.4, Linux; GPU 0 only, sclk 6
(1608 MHz). Raw outputs: `results/2026-12-17_00-50-48/`. Every condition ran three times;
the numbers here are the medians (`summary.txt` has the minimum and maximum too).

The probe, the sweeps and the first version of this text were written by
DeepSeek-V4.1-Flash, served by `ds-completion` and working through an agent on a task
(`ds-completion/results/attempts/20261217-row-stride-study.md` is the review of that run).
Two things were added after the review: the section "A branch around the loads" and the
counters by where the matrix starts.

## The probe

`rs_probe` reads the first `K` bytes of each of `N` matrix rows whose starts are `ST` bytes
apart on the GPU, with the load pattern of `ds-completion`'s fp8 matrix product: 64 lanes per
row, 16 bytes per lane and step (1024 bytes per step), `R` rows per wave, `W` waves per
block. It XORs what it loads into a sum and writes one float per row; there is no other
arithmetic. `--offset` moves the matrix's start within its allocation.

    make
    ./rs_probe --n 8192 --k 4096 --stride 4096 --r 8 --waves 4   # slow
    ./rs_probe --n 8192 --k 4096 --stride 4160 --r 8 --waves 4   # fast
    ./run.sh [OUTDIR]                                            # all sweeps and counters, 7 minutes

`run.sh` writes one raw text file per sweep and the raw `rocprofv3` counter files under
`rocprof/`; `summarize.py` then writes `summary.txt`. `rs_probe.cpp` uses HIP and the C++
standard library only.

Times are per launch, from the host's clock around 100 to 200 queued launches. A matrix of
512 rows or fewer takes 11 to 12 us whatever it reads (the launch), so nothing here says
what one block does alone.

## 1. Reproduction

Step 101's shapes, us per call (GB/s of the bytes read), `W = 4`:

| N x K | stride | R = 1 | R = 2 | R = 4 | R = 8 |
|---|---|---|---|---|---|
| 8192 x 4096 | K | 82.7 (406) | 89.2 (376) | 104.5 (321) | **445.5 (75)** |
| | K + 64 | 74.3 (451) | 55.5 (605) | 48.3 (695) | **46.5 (721)** |
| 5120 x 8192 | K | 152.3 (275) | 127.9 (328) | 240.1 (175) | **350.7 (120)** |
| | K + 64 | 59.8 (701) | 59.0 (712) | 56.1 (747) | **55.9 (751)** |
| 1280 x 5120 | K | 10.3 (635) | 10.7 (611) | 13.6 (482) | 25.5 (257) |
| | K + 64 | 10.4 (628) | 10.8 (609) | 11.6 (563) | 20.8 (315) |
| 32768 x 1280 | K | 53.0 (792) | 50.4 (832) | 64.2 (653) | 103.9 (404) |
| | K + 64 | 54.2 (774) | 51.2 (819) | 67.8 (619) | 83.8 (501) |

At 8192 x 4096 and 8 rows per wave the same bytes take 445.5 us at stride 4096 and 46.5 us
at stride 4160: **9.6 times**, 75 against 721 GB/s. At 5120 x 8192 it is 6.3 times. Rows of
1280 or 5120 bytes show little. These are step 101's numbers again (424 and 49.5 us; 343 and
60) from a program of its own. `reproduce.txt` has pads 256, 1024, 1088 and 4160 too.

## 2. Which strides, and what else it depends on

Unless said otherwise: `K = 4096`, `N = 8192`, `R = 8`, `W = 4`.

### The stride in steps of 16 bytes

Expected: if rows 4096 bytes apart meet in something with a period of 4096 bytes, only pads
that are multiples of 4096 are slow.

| pad | us | pad | us | pad | us |
|---|---|---|---|---|---|
| 0 | **444.4** | 512 | **113.1** | 2304 | 77.7 |
| 16 | 49.3 | 768 | 58.3 | 2560 | 73.0 |
| 64 | 46.5 | 1024 | **97.5** | 2816 | 57.8 |
| 128 | 46.7 | 1280 | 58.1 | 3072 | 96.7 |
| 240 | 49.2 | 1536 | 71.3 | 3328 | 58.4 |
| 256 | **75.8** | 1792 | 75.5 | 3584 | 109.4 |
| 272 | 48.4 | 2048 | **117.5** | 3840 | 75.3 |
| 496 | 48.9 | | | 4096 (stride 8192) | **850.3** |

Not as expected: every pad that is not a multiple of 256 is fast (46.5 to 50.6 us, 30 of
them in `fine-stride.txt`), and **every multiple of 256 is slower than that**, by 1.2 to
2.5 times. 4096 is the strongest period below 8192, not the only one.

### Multiples of 4096

Expected: all multiples of 4096 as slow as 4096. Each has a control 64 bytes further.

| stride | N = 8192, us | its + 64 | stride | N = 2048, us | its + 64 |
|---|---|---|---|---|---|
| 4096 | 436.6 | 46.5 | 4096 | 60.3 | 18.6 |
| 8192 | 860.0 | 46.8 | 8192 | 125.3 | 18.6 |
| 12288 | 588.2 | 46.9 | 131072 | 552.0 | 18.6 |
| 16384 | 1482.2 | 44.0 | 262144 | 580.1 | 18.6 |
| 20480 | 654.9 | 46.9 | 524288 | 584.9 | 18.5 |
| 24576 | 1044.0 | 46.9 | 1048576 | 583.6 | 18.5 |
| 28672 | 675.2 | 46.8 | 2097152 | 585.6 | 19.0 |
| 32768 | 1898.8 | 44.1 | | | |
| 36864 | 702.2 | 46.9 | | | |
| 49152 | 1916.4 | 45.2 | | | |
| 65536 | 2148.7 | 46.1 | | | |

Not as expected: all are slow, and **larger powers of two are far slower than 4096**: 65536
is 47 times its control (16 GB/s), and at 2048 rows the strides from 128 KiB to 2 MiB are
30 times theirs. Odd multiples of 4096 (12288, 20480, 28672, 36864) are less slow than the
even ones beside them. Every control is fast, at any distance.

### Row length

Rows packed one after another (stride `K`), 64 bytes further, and 4096 bytes further; about
32 MB read in each:

| K (N) | stride K | K + 64 | K + 4096 |
|---|---|---|---|
| 1024 (32768) | 136.7 | 75.8 | 139.1 |
| 1280 (26208) | 77.6 | 54.4 | 78.7 |
| 2048 (16384) | 180.6 | 48.9 | 186.6 |
| 4096 (8192) | 442.3 | 46.5 | 855.4 |
| 5120 (6552) | 79.8 | 47.1 | 74.4 |
| 8192 (4096) | 424.7 | 46.1 | 235.4 |
| 16384 (2048) | 223.9 | 57.0 | 122.9 |

Packed rows of 1024 and 2048 bytes are already 1.8 and 3.7 times slower than their controls,
those of 4096 and 8192 bytes 9 times. So the stride decides, as in the two sweeps above, and
the row length matters through it.

### Rows per wave and waves per block

us per call at stride 4096, with stride 4160 after the slash:

| R | W = 1 | W = 2 | W = 4 | W = 8 |
|---|---|---|---|---|
| 1 | 64.8 / 44.9 | 82.6 / 59.8 | 80.9 / 72.6 | 78.6 / 78.6 |
| 2 | 75.1 / 46.8 | 72.7 / 43.8 | 88.7 / 55.6 | 90.5 / 53.2 |
| 4 | 102.7 / 51.9 | 106.2 / 49.3 | 104.6 / 48.3 | 118.4 / 48.3 |
| 8 | 326.5 / 47.2 | **173.3** / 45.6 | 446.5 / 46.5 | 542.8 / 46.8 |
| 16 | 459.1 / 49.4 | 518.4 / 49.8 | 562.2 / 48.7 | 595.5 / 48.4 |

The slow stride gets slower with every doubling of the rows per wave, with a jump between 4
and 8 (2 times its control at `R = 4`, 4 to 12 times at `R = 8`). One row per wave is not
free of it (1.4 times at `W = 1`). At stride 16384 the same: 165, 170, 312 and 1505 us for
`R` = 1, 2, 4, 8. The point `R = 8`, `W = 2` (173 us, the same in every repeat) belongs to
the next section.

### A branch around the loads

The probe as first written had a test `row < N` around every load, which a matrix whose `N`
is a multiple of `R` does not need. `--check 1` puts it back. us per call without / with:

| N x K | stride | R = 1 | R = 2 | R = 4 | R = 8 |
|---|---|---|---|---|---|
| 8192 x 4096 | K | 81.1 / 80.4 | 90.5 / 94.8 | 104.5 / **276.0** | 446.4 / 433.9 |
| | K + 64 | 72.5 / 72.5 | 54.9 / 58.6 | 48.3 / 48.4 | 46.6 / 47.0 |
| 5120 x 8192 | K | 152.0 / 153.1 | 128.0 / 129.3 | 240.4 / **413.7** | 345.7 / 356.4 |
| | K + 64 | 59.8 / 59.3 | 58.5 / 58.4 | 55.9 / 56.1 | 55.9 / 56.7 |
| 32768 x 1280 | K | 53.0 / 53.1 | 50.6 / 51.6 | 65.0 / 77.7 | 103.8 / **77.5** |
| | K + 64 | 54.2 / 54.3 | 50.9 / 51.4 | 67.5 / 93.4 | 83.8 / 66.4 |

The same loads of the same bytes, and the slow stride's time moves by up to 2.6 times with
the test, in either direction; at `R = 8`, `W = 2` and stride 4096 it is 173 us without and
447 us with. The fast stride of the two large shapes does not move. So **how slow a slow
stride is depends on the kernel's compiled form** (the order in which a wave issues its
loads is the likely part; the two kernels' code was not compared), and a number of this
study holds for this kernel. All other sections are without the test, which is also how
`ds-completion`'s kernel reads.

### Matrix size

| N | stride 4096, us (GB/s) | stride 4160, us (GB/s) |
|---|---|---|
| 256 | 11.1 (94) | 11.3 (93) |
| 512 | 11.6 (180) | 12.2 (171) |
| 1024 | 19.8 (211) | 16.9 (248) |
| 2048 | 55.0 (153) | 18.6 (451) |
| 4096 | 172.0 (98) | 25.6 (655) |
| 8192 | 444.0 (76) | 46.5 (721) |
| 16384 | 947.8 (71) | 94.1 (713) |
| 32768 | 1102.9 (122) | 187.4 (716) |

Up to 512 rows both are the launch. The difference appears at 1024 rows (128 waves) and
grows; why the slow stride is faster per byte at 32768 rows than at 16384 is not explained.

### Where the matrix starts

| offset | stride 4096 | stride 8192 | stride 4160 |
|---|---|---|---|
| 0 | 448.2 | 862.6 | 46.6 |
| 64 | 409.1 | 747.1 | 46.6 |
| 128 | 415.8 | 774.6 | 46.5 |
| 256 | 416.9 | 779.8 | 46.6 |
| 512 | 445.0 | 864.2 | 46.5 |
| 4096 | 446.4 | 863.6 | 46.6 |
| 65536 | 449.6 | 866.2 | 46.6 |
| 1048576 | 448.2 | 867.0 | 46.5 |

The effect is there at every start: it is the distance between the rows, not their place.
Starts of 64 to 256 bytes are 7 to 13% faster in the slow cases.

## 3. rocprofv3 hardware counters

One counter per profiled run (`rocprofv3` refuses some sets of counters and then does not
exit), 7 measured launches each, medians over the launches. A profiled launch takes longer
than a plain one, so these are counts, not times.

| stride | FetchSize, KB | L2CacheHit, % | TCC_MISS_sum | TA_BUSY_avr | TCP_TA_DATA_STALL_CYCLES_max | MemUnitBusy, % | TCC_EA_RDREQ | TCC_EA1_RDREQ |
|---|---|---|---|---|---|---|---|---|
| 4160 (fast) | 32,770 | 1.68 | 524,840 | 24,310 | 1,990 | 28.3 | 262,182 | 262,146 |
| 4352 (pad 256) | 32,770 | 1.67 | 524,839 | 23,991 | 1,700 | 20.5 | 262,180 | 262,149 |
| 4096 | 32,770 | 1.64 | 524,836 | 35,054 | 9,074 | 8.1 | 262,183 | 262,145 |
| 8192 | 32,771 | 1.62 | 524,838 | 49,117 | 24,153 | 6.4 | 524,324 | 1 |
| 16384 | 32,771 | 1.58 | 524,833 | 66,259 | 33,855 | 7.7 | 524,318 | 2 |
| 65536 | 32,771 | 1.58 | 524,866 | 74,199 | 65,461 | 5.5 | 524,320 | 3 |

- **Nothing more is read.** `FetchSize` is one pass over the matrix (32,768 KB) at every
  stride, `TCC_MISS_sum` is its 524,288 lines of 64 bytes and 550 more, `L2CacheHit` is 1.6 to 1.7%,
  `SQ_INSTS_VMEM_RD` is 32,768 and `Wavefronts` 1,024 everywhere.
- **What separates slow from fast** is `TCP_TCP_TA_DATA_STALL_CYCLES_max` (1,990 at the
  fast stride, 9,074 at 4096, 65,461 at 65536) and `TA_BUSY_avr` (24,310, 35,054, 74,199).
  The stall counter varies a lot from launch to launch (single launches at one stride
  differ by several times), hence the medians. It does not separate pad 256 from pad 64.
- `MemUnitBusy` in percent goes the other way (28% fast, 8% slow): it is the same work over
  a longer kernel, so it is not a sign of anything here.
- **Which of two interfaces a request takes depends on address bit 12.** At strides that
  are even multiples of 4096 all 524,000 requests go to `TCC_EA` and none to `TCC_EA1`; at
  the other strides they split in halves (12288 too: 262,186 and 262,151). `RDATA1_SIZE`
  agrees (16.8 M at 4096 and 4160, under 1,000 at 8192 and above). With the matrix started
  4096 bytes later the same strides send everything to the other interface, and 8192 bytes
  later it is back:

  | stride | offset | TCC_EA_RDREQ | TCC_EA1_RDREQ |
  |---|---|---|---|
  | 8192 | 0 | 524,324 | 1 |
  | 8192 | 4096 | 43 | 524,291 |
  | 8192 | 8192 | 524,328 | 3 |
  | 16384 | 4096 | 31 | 524,294 |
  | 16384 | 8192 | 524,320 | 6 |

  The time does not depend on which of the two it is (stride 8192: 863 us at offset 0, 864
  at 4096).

## 4. What the measurements support, and what they do not settle

Supported:

1. The slow strides do not read more, miss more in the second-level cache or execute more
   instructions. The time goes into waiting on the path between the waves and that cache
   (the stall and busy counters of the TA and TCP blocks).
2. It is a matter of the distance between the rows a wave (and its neighbours) reads at the
   same time: it grows with the rows per wave, does not move with the matrix's start, and
   64 bytes more between rows removes it at any distance up to 2 MiB.
3. Rows whose addresses all agree in bit 12 use one of the two interfaces to memory only.
   Even multiples of 4096 are 1.5 to 2.5 times slower than the odd ones beside them.
4. How slow a slow stride is depends on the kernel's compiled form, by up to 2.6 times.

Guesses, and what is open:

- **Which structure has the period of 4096 bytes.** A first-level cache of 16 KiB with 4
  ways and 64-byte lines would have 64 sets and that period, and the stall counter is on
  that path. The geometry is an inference: gfx906 offers no counter of first-level hits,
  and anything else with a period of 4096 bytes fits as well. *Guess.*
- **Why multiples of 256 bytes are somewhat slow**, and not told apart by the stall counter.
  *Open.*
- **Why powers of two from 16384 up are slower still**, to 47 times. One interface instead
  of two accounts for a factor of about two and no more. How the allocation lies in
  physical memory was not looked at. *Open.*
- **Whether one interface is the cause of the factor of two** or goes along with it: the
  two were not separated. *Open.*
- **Where the rows meet**: within a wave, between the waves of a block, or between blocks
  on one compute unit. A matrix small enough to tell is hidden by the launch; it needs
  times taken on the GPU. *Open.*
- **What the branch changes** in the compiled kernel. *Open.*

For `ds-completion` nothing changes: it pads such rows by 64 bytes, and every pad that is
not a multiple of 256 is fast here.

## Files

| | |
|---|---|
| `rs_probe.cpp`, `Makefile` | the probe (`make`; `ROCM=<dir>` for another ROCm) |
| `run.sh` | every sweep and the counters into a results directory |
| `summarize.py` | medians of the repeated runs and of the counter files |
| `results/2026-12-17_00-50-48/` | raw outputs of the probe (`*.txt`), raw counter files (`rocprof/`), `summary.txt` |
