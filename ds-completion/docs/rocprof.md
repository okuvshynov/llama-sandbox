# Profiling the GPUs with rocprofv3

`--profile` and `--trace` show a step as the host sees it. AMD's `rocprofv3` shows what ran on the GPUs: every kernel's own time, every HIP
call, every copy, and hardware counters that say why a kernel is slow. It needs no rebuild and does not change the output.

Start with `--profile` ([running.md](running.md)): it costs less and names the part. This is for the next question: which kernel, and why.

## Install

    sudo apt install rocprofiler-sdk6.3.4 hsa-amd-aqlprofile6.3.4     # the second is for the counters

The program is `/opt/rocm-6.3.4/bin/rocprofv3`. The `rocprof` and `rocprofv2` in `/usr/bin` are of another ROCm and do not fit our build.

## Run

Put it in front of the command, and keep the run short: one prompt, or some tens of tokens. In bash, from `ds-completion/`:

    . scripts/fastest.sh                       # FASTEST: the program with the fastest settings
    RP=/opt/rocm-6.3.4/bin/rocprofv3

    # every kernel: the usual start
    $RP --kernel-trace --stats -d prof -o k --output-format csv -- "${FASTEST[@]}" -p "..." --chat -n 64

    # kernels, HIP calls and copies, and a timeline
    $RP --runtime-trace --stats -d prof -o r --output-format csv pftrace -- "${FASTEST[@]}" -p "..." --chat -n 64

    # counters of one kernel, in a benchmark that runs it alone
    timeout 120 $RP --pmc VALUBusy LDSBankConflict --kernel-include-regex index_scores_m_kernel \
        -d prof -o p --output-format csv -- bin-hip/bench-index-scores 5

The first two take a little over two minutes each, most of it the load; the last a few seconds. The files are `prof/k_*.csv` and so on:

| file | what |
|---|---|
| `k_kernel_stats.csv` | per kernel: launches, total, average, min, max; the largest total first |
| `k_kernel_trace.csv` | per launch: the kernel, the die (`Agent_Id`: 1 is die 0, 2-4 the others), the stream (`Queue_Id`), start, end, grid size |
| `r_hip_api_trace.csv`, `r_memory_copy_trace.csv` | per HIP call the thread, start and end; per copy the direction, start and end |
| `r_results.pftrace` | all of it on a timeline, for https://ui.perfetto.dev (read in the browser, not uploaded) |
| `p_counter_collection.csv` | per launch and counter: the value |

The stats files cover the whole process, the load included. These read a trace for the part that matters:

| | |
|---|---|
| `scripts/kernel_trace.py prof/k_kernel_trace.csv TOKENS` | a prompt (run it with `-n 1`; TOKENS: the prompt's): per die and stream the launches and time, die 0's kernels by total. `--sizes`: by grid; `--idle`: the idle time in front of each kernel |
| `scripts/trace_cover.py T.json prof/k_kernel_trace.csv` | a run with `--trace T.json` too: which kernels ran in which span of the trace, and which in none. For a change that moves work to another die or stream: without a span that die looks idle |
| `results/rocprof/busy.py prof/k_kernel_trace.csv TOKENS` | a reply (TOKENS: the reply's): each die's busy share, die 0's largest kernels, its idle gaps by length and between which kernels they are |
| `results/rocprof/gap_calls.py prof/r AFTER BEFORE` | of a `--runtime-trace`: the HIP calls during die 0's gaps between two kernels. It adds up all threads, the expert loader's too, so more than 100% is possible |
| `results/long-profile/replay.py OUT --mode rocprof` | a long conversation under the profiler; `gpu.py` and `gaps.py` there read it |

## What to look for

| question | where | what it says |
|---|---|---|
| Which kernels take the time? | `kernel_trace.py`, `busy.py` | the few at the top are the candidates, if die 0 is busy then |
| Is a die working or waiting? | the busy share and the long gaps | a long gap is a wait: for the CPU's experts, another die, a copy, the host. A faster kernel does not shorten it |
| What does it wait for? | the kernels at both ends of the gap; `gap_calls.py` | a gap full of the main thread's HIP calls: the host is still issuing work. None: the host is busy elsewhere |
| What grows? | the same trace at two lengths of context or prompt | a kernel whose share grows is the one that matters in long sessions, however small it is in a short run |
| One kernel, very different times? | min against average; `--sizes` | different sizes under one name, or launches that something holds up |
| Too many small launches? | launches per token, and their average time | removing one saves 0.25-2 us (step 324), so only hundreds matter |
| Why is a kernel slow? | the counters, below | arithmetic, memory, or waiting inside the kernel |

**A share is not a saving.** Before making a kernel faster, ask what the step waits for (`--trace` and `scripts/trace_critpath.py`); after it,
measure with ordinary runs.

### Counters

`$RP -L` lists them. Useful so far:

| counter | what it says |
|---|---|
| `VALUBusy` | the share of the time the arithmetic units work. Low in a kernel that should only compute: it is held up by something |
| `LDSInsts`, `LDSBankConflict` | reads of the memory a group's threads share, and their collisions |
| `FetchSize` | KB read from video memory; exact (step 142). Against the size of the weights: are they read once? |
| `MemUnitBusy`, `L2CacheHit` | how busy the memory unit is, how much the cache serves |
| `GRBM_GUI_ACTIVE` | cycles with the die busy: the kernel's time without the clock's level |

- **A few per run.** A set the hardware cannot count together is refused ("error code 38"), and the program may then hang: always use `timeout`.
- **In a benchmark if there is one** (`bin-hip/bench-*`), else with `--kernel-include-regex`: counting every kernel makes the engine 4-6 times slower.
- **Compare a kernel with itself**, before and after a change at one size. The shares of time contain a fixed part around the kernel, so a
  short kernel looks idle beside a long one (step 142).

## What the profiler itself does

- **A profiled run is not a timing.** A reply is about 10% slower, a prompt 2-8%, with `--runtime-trace` more.
- **HIP calls look slow:** a launch takes about 8 us on the host for 2.4 without it. Count them, do not time them.
- **A `--trace` made under the profiler** has die 0's row some 200 us late in a verify step, so a die's head seems to start before die 0
  staged its input. Without the profiler it does not.
- **A copy from or to host memory is not a kernel** and shows as idle time in a kernel trace.
- **Two streams on one die delay each other** more than without it. In step 223 two idle times stood out: one was real, the copies of the
  residual stream; the other was the profiler's and is not there in an ordinary run. Repeat a finding without the profiler before acting on it.

## An example: the indexer in long conversations

How the profiler led to a faster kernel (steps 389-396):

1. **What grows?** A conversation of 257,000 tokens under `--kernel-trace` (step 394). One kernel grew with the context, `index_scores_m_kernel`,
   which scores every earlier key: from 3% of a prompt's time to 21%, die 0's largest kernel. In a short run nobody would look at it.
2. **Why is it slow?** The counters, in `bench-index-scores` (step 389): the arithmetic units were busy 41% of the time, in a kernel that does little but
   multiply and add, with no bank conflicts.
3. **A guess, and a probe.** It looked like waiting for reads, which more waves would hide. A small program measured the shared memory
   instead: 128 bytes a clock, where the kernel needed 256. It was bandwidth, and more waves could not have helped much.
4. **The change** (step 396): four threads share what each reads, a quarter of the reads. The counters again: busy 63%, reads 16,477 -> 4,420 a thread.
5. **The result without the profiler:** the kernel alone 1.3-1.5 times faster with the same bits, then the ordinary checks.

The trace found the kernel, the counters said what kind of problem it was, and the probe corrected the explanation.
