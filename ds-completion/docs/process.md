# How this was done: the method and the mistakes

How the project was worked on: the rules that held, who did what, and the mistakes. It is meant for someone who wants to learn the *approach*
(how to make a large model fast on odd hardware without losing correctness), not only the
result. The decisions themselves, and what was expected against what was measured, are the steps:
each says both. Details and every number: [docs/steps.md](steps.md) (the lab
notebook). Plans and cost models as they evolved: [docs/plan.md](plan.md). A 20-minute summary: [docs/overview.md](overview.md).

Sources: the repository (docs, scripts, results, 100+ commits) and the visible messages of the
working sessions (a person directing, an AI assistant, Claude, implementing and measuring), from 2026-10-26 on.

## 1. The method in ten rules

Each rule is followed by where it mattered most.

1. **Build the correctness ladder before any speed work.** A slow but trusted reference, gates
   per layer and end to end, and a rule for every later change: bit-identical where only
   placement or batching changed, a stated tolerance where kernels changed.
   (README "Correctness ladder", steps 2-3; every step since re-runs the gates.)
2. **Verify your inputs, not only your code.** The local safetensors turned out to be a
   different checkpoint from the GGUF; we proved which one the GGUF was by reading byte ranges
   of the official release over HTTP. (Step 1, "Which checkpoint".)
3. **Prefer exactness that hardware makes cheap.** gfx906 has no fp8 or fp4, but those values
   become fp16 exactly and fp16 products are exact in fp32. So the GPU computes the reference's
   quantized math exactly instead of approximately. Exactness later paid for itself: it made
   batching, speculation and placement-invariance testable as "the same bytes". (Steps 5, 7, 28.)
4. **Measure ceilings before optimizing.** Before building expert placement, put whole layers
   of experts on the GPUs (no statistics needed) to see what moving work there buys; before
   building a cache, run a perfect-knowledge (oracle) placement as the upper bound.
   (Steps 8, 15.)
5. **Keep a cost model and attack its largest term.** Every planning point started from "where
   does a token's time go", measured (profiles, single-kernel benchmarks) and extrapolated from
   unit costs (an expert: 0.27 ms on the CPU, ~0.065 ms on a GPU, ~1.4 ms to copy).
   (Then PLAN "Current cost model"; today docs/timing.md and docs/overview.md section 6.)
6. **Measure the cheap unknown that decides the design.** The routing study (30 prompts, a few
   hours, no runtime changes) decided between a fixed hot set and an adaptive cache before
   either was built. (Step 13.)
7. **Simulate before building, and calibrate the simulator on reality.** The cache was
   simulated with load rates, latency and speculative chunks, with a time model fitted on
   measured runs (and checked against an independent measurement when the fit was confounded).
   (Step 29.)
8. **Isolate risky mechanisms and measure them alone first.** The load path was benchmarked
   standalone, then live with loads into slots nothing reads, before any cache logic existed.
   (Step 30.)
9. **Make every risky optimization prove "nothing changed".** Speculative decoding must equal
   plain greedy byte for byte; with canonical numerics any placement must equal the CPU-only
   run byte for byte; background loads must not change a byte. (Steps 20, 28, 30, phase 3.)
10. **Record negative results and surprises as carefully as wins.** HIP graphs did not help,
    32 threads were slower than 16, pre-decoded activations were slower, a faster clock did not
    help speculation more. (OVERVIEW section 5; README "tried and measured no better" notes.)

## 2. How the collaboration worked

- **The person** set goals and priorities (correctness, clarity, performance; a CLI, one
  sequence), asked the questions that steered the work (several of the turning points
  started as "I wonder if..."), did everything needing hands or privileges (installing the
  Infinity Fabric bridges, setting GPU clock levels with sudo, the Python environment,
  downloading models), and decided when to commit.
- **The assistant** read the code and papers, implemented, ran the measurements, reported
  numbers with their uncertainty, and proposed the next step with an estimate.
- **The cadence:** one step at a time; "commit, then do X"; docs updated with every commit;
  plans written down before implementing (PLAN.md) and revised when measurements disagreed.
- **Since step 298 a change goes out before its long check ends**: when the code builds and
  the short checks pass, the pull request is opened, the check that fits the change
  (`default`, `speed`, or the one of `complete` that runs the changed code) is started, and
  the assistant watches the pull request for comments while it runs
  (`scripts/pr_watch.sh`). The check's result is a commit on the same branch and a comment
  on the pull request. The person reads the change while the machine checks it, instead of
  after; the order in full is in `CLAUDE.md`, "How a change is made".
- **Hypotheses were written before measuring** where possible, so the result could prove them
  wrong (a step says what was expected before it says what was found).

## 3. Mistakes and how they were caught

The mistakes up to step 332. A later one is an entry in "Mistakes" of the sandbox's
`CLAUDE.md`, which every working session reads.

- **Wrong checkpoint** (local safetensors vs GGUF): caught by per-layer gates disagreeing,
  confirmed against the official files.
- **Thread count**: 32 threads looked natural for 32 logical CPUs; the oracle bound falling
  short of its estimate exposed it.
- **Comparing speculative output to the wrong baseline**: the draft's memory changes the
  placement, so plain and speculative runs must both load the draft (until canonical
  numerics, which remove the dependence).
- **A confounded simulation fit**: caught by checking the model at the extremes (it predicted
  speculation slower than plain at full hits) and against independent per-step data.
- **Unbounded asynchronous queues** and **spinning waits**: caught only by measuring under
  load, not by unit tests.
- **A trace that looked right but did not nest** (README step 51): a check over every span found
  ~1% of groups 0.1 us past their layer, from rounding start and length separately; and a run
  ~15% slower than the day before was a cold page cache after a reboot, not the change (rerun:
  back to the earlier speed).
  The per-die expert counts added later were checked the same way: in every layer the dies' and
  the CPU's pairs add up to 6 x tokens.
  The person then spotted layer 13's experts inside layer 14's span: die 0's track was anchored
  at the time its first event was issued, 0.3-0.4 ms before it ran. Fixed by anchoring where the
  host waits on the GPU anyway, and checked by causality (a wait ends after what it waits for).
- **An overhead claimed without a like-for-like run** (README step 58): the trace's cost was
  written as 1-3% from runs of different days; measured properly (untraced, `--profile`,
  `--trace` on the same prompts and build) it is ~7%, most of it the profile's events.
- **Each summary answers a question someone asked** (README step 62): docs/timing.md gained a
  section on background loads when the person asked how long moving an expert takes; every
  number in it was already measured (steps 30, 42-44, 59) except today's load rate, read from
  the latest runs' logs.
- **A summary document goes stale quietly** (README step 58): docs/timing.md's tables kept numbers
  from four clock settings and a dozen steps back while every later step appended a sentence; the
  person noticed. Refreshed from one build and one clock, with the data in `results/`.
- **False alarms from the measuring scripts** (a trailing newline in a prefix comparison):
  every "differs" was investigated before being believed or dismissed.

## 4. What a reader should take away

- Exactness and determinism are not a cost here; they are what made aggressive optimizations
  (batching, speculation, moving experts at runtime) safe to try and easy to verify.
- The largest wins came from measurements that changed the plan (routing transfer, the oracle
  bound, the thread count, the clock result), not from the first idea.
- Simple models of where time goes, kept up to date and checked against measurements, chose
  almost every next step.
