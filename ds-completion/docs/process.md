# How this was done: method and decision log

This is the story of the project as a sequence of decisions: at each point, the question we
asked, what we expected, what we measured, and what we decided. It is meant for someone who
wants to learn the *approach* (how to make a large model fast on odd hardware without losing
correctness), not only the result. Details and every number: [docs/steps.md](steps.md) (the lab
notebook). Plans and cost models as they evolved: [docs/plan.md](plan.md). How to rerun
everything: [docs/reproduce.md](reproduce.md). A 20-minute summary: [docs/overview.md](overview.md).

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
  sequence), asked the questions that steered the work (several of the turning points below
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
  wrong (section 4 lists predictions against outcomes).

## 3. Decision log

### Prerequisites: the machine (2026-10-26, separate repositories)

- **Q:** Do the newly installed Infinity Fabric (XGMI) bridges work under Linux? **Found:**
  after reseating, two pairs (dies 0-1, 2-3), not one group of four; ROCm crashes on cross-card
  runtime copies. **Decided:** within a pair GPU-to-GPU, across cards through host memory.
  (`macpro-2019-vega-if`.)
- **Q:** How fast are skinny matmuls (batch 1-8) on gfx906 with ggml? **Found:** quantized
  GEMV at ~45-60% of HBM bandwidth; a ceiling probe at ~880 GB/s per die.
  (`llama-sandbox/mlp-matmul`.) This set expectations for everything below.

### Phase A: correctness first (steps 1-3)

- **Q:** Can the official Python implementation be run at all, to serve as a reference?
  **Problem:** its kernels (tilelang) do not run on gfx906, and the model is far larger than
  any GPU. **Decided:** a pure-torch CPU version of its kernels, run one layer at a time,
  decoding only the experts actually used; golden activations per layer and logits end to end.
- **Q:** Which checkpoint is the GGUF? **Found:** the local safetensors are the base release,
  the GGUF is 1017; proved by HTTP range reads of the official 1017 files. **Decided:** the GGUF
  is the source of truth; references read 1017 weights remotely when needed.
- **Q:** Should our CPU forward emulate the reference's fp8/fp4 fake quantization?
  **Measured:** KL 1.8e-2 with it vs 3.0e-2 without. **Decided:** emulate it exactly.
- **Result:** CPU-only 3.47 t/s, the same as the llama.cpp fork, matching the reference per layer.

### Phase B: the first GPU path and its ceiling (steps 4-9)

- **Q:** Dense part on one GPU through ggml, experts on the CPU? **Predicted:** >10 t/s with
  overlap. **Measured:** 6.0 t/s; GPU and CPU take turns, the GPU part is half launches.
  **Decided:** write a plan before more code (PLAN.md: experts, fp8 repack, tensor parallelism,
  fusion, speculation, prefill), starting with what does not depend on routing.
- **Q:** Can the dense weights go back to fp8 losslessly and be computed exactly?
  **Found:** yes (repack verified byte-wise; an exact fp8 GEMV, 311 us per layer vs ggml's 832).
- **Q:** Own the decode path or stay in ggml? **Decided:** own it (every op in our HIP kernels
  on one die): 9.4 -> ~10 t/s, deterministic, and later ggml's GPU path was removed.
- **Q:** An exact CPU expert kernel? **Built:** AVX-512 fp4 x fp8, exact (ggml's re-quantizes
  activations to int8, ~1e-2 off).
- **Q (the person's):** Can we test a ceiling by loading whole layers of experts onto the GPUs,
  without routing statistics? **Measured:** 13 layers -> 11.4 t/s; each layer moved saves
  ~1.4 ms. Extrapolated: all 40 layers -> ~20 t/s. **Learned:** experts cost 5x more to copy
  than to compute on the CPU, so experts can only help from GPUs if already resident.
- **Q:** What does the GPU clock buy? **Measured** (levels 0-8, set by hand): the dense part
  38 -> 29 ms; most of the gain by level 4-6.

### Phase C: re-prioritizing from measurements (steps 10-13)

- **Q (the person's):** With these numbers, should tensor parallelism, expert parallelism or
  CPU/GPU work-sharing come first? **Reasoned from the cost model:** tensor parallelism saves
  ~8-10 ms of a ~100 ms step, so it waits; splitting each layer's experts between GPUs and CPU
  concurrently makes the step cost the slower side, not the sum; its value depends on how
  concentrated routing is, which nobody had measured.
- **Decided:** free GPU memory first (prompt through the runtime, drop ggml's dense copies:
  -14 GB on die 0), then measure routing.
- **Q:** Do HIP graphs remove the launch overhead? **Measured:** 0.1-2 us per launch on this
  ROCm: no. Only fusion reduces launches.
- **Q:** Routing study (30 prompts, 9 categories): how much do hot experts catch, and does a
  hot set transfer between prompts? **Found:** in-sample 80% at 128 GB, but only 71% from
  other prompts (code, math, Chinese worst); an LRU cache warm-started from other prompts
  reaches ~95% with ~11 loads per token. **Decided:** the end state is an adaptive cache, built
  in stages, starting from a fixed set (study30).

### Phase D: experts on all GPUs, and the oracle bound (steps 14-18)

- **Built:** expert pools (slot per expert), a ranked placement file, a dispatch kernel that
  splits each token's experts into per-die and CPU lists, all running concurrently, summed in a
  fixed order. Gate: four placements (all CPU, all GPU, random, real) pass per layer.
- **Measured:** study30 17.7-21.7 t/s (at 16 threads).
- **Q (the person's):** What is the best caching could ever do? **Built:** an oracle placement
  from the prompt's own routing. **Measured:** only ~16 t/s with 97% of experts on GPUs, far
  below the ~24 predicted. **Learned:** the expert path itself was serialized. Three fixes
  followed, each measured: no die waits for the host; a faster kernel for few experts; and the
  largest, **16 CPU threads instead of 32** (32 starved the host thread and the HIP runtime):
  every configuration +25-50%, oracle ~25 t/s.

### Phase E: speculative decoding (steps 19-27)

- **Q (the person's):** A DSpark draft model was released for 1017; can it work here?
  **Estimated:** with study30 it barely pays on chat (~22 vs ~20 t/s) because CPU misses grow
  with the number of verified tokens; with a good cache it is the biggest lever (~30-40).
  **Decided:** first measure acceptance in *shadow mode* with our own exact numerics (not the
  fork's numbers): 2.95 / 5.10 tokens per main step (chat / code).
- **Plan:** batched verification must be **bit-identical** to plain greedy decoding. Phase 0
  proved the fp8 GEMV gives each token the same bits at 2-8 tokens before anything else was
  built.
- **Built in order, each measured:** the speculative loop (output identical); a chunk forward;
  a batched expert block (verify step 267 -> 207 ms); a faster draft (26 -> 11.7 ms); batched
  hyper-connection kernels (207 -> 181 ms); a multi-token fp8 kernel (181 -> 171 ms).
- **Surprise:** batching does not make GEMVs free on gfx906: at 6 tokens the fp8 GEMV cost 3x
  one token, bound by arithmetic (decoding activations per row), not memory.
- **Q:** How long should drafts be? **Found:** the draft's confidence head is calibrated as is
  (sigmoid(score) = acceptance rate, AUC 0.875). **Decided:** choose the draft length per step
  by expected tokens per unit time, with a verify-cost line fitted online.
- **Measured on 8 held-out prompts:** +7% to +33%, geometric mean +22%; with the oracle
  placement up to +71% (code). Output identical to plain greedy on every prompt.
- **Hypothesis (the person's):** more GPU compute (higher clock) should help speculation more
  than plain decoding. **Measured (sclk 0/2/8):** +8% plain, +9% speculative from level 2 to 8:
  no. **Why:** CPU misses (~70 ms of a 170 ms verify step) do not scale with the GPU clock.
  This pointed straight at the cache.

### Phase F: the adaptive expert cache, the decode work after it, sessions and two machines (steps 28-114; from step 87 on as rows of section 4's table)

- **Q:** What could go wrong with a cache that changes what runs where while decoding?
  **Found:** an expert's bits depend on where it runs (GPU and CPU kernels sum in different
  orders), so output would depend on load timing, and speculation would stop matching plain
  decoding. **Options:** (A) make expert numerics placement-invariant, (B) make the cache
  schedule deterministic. **Decided:** decide by measurement, A if it costs under ~15%.
- **Q (the person's):** Is aggressiveness a setting rather than a constant? Rarely updating a
  placement should beat never updating it. **Decided:** load budget, admission rule and
  rebalance period become knobs; 0 = today's static placement.
- **Phase 0, measured:** both sides compute exact integer block sums (VNNI on the CPU,
  v_dot4_i32_i8 on the GPU) with one fixed conversion and summation tree: GPU = CPU bit for bit,
  CPU +5%, GPU +13% (later +2%). **Decided: A.** The fast kernels stay the default
  (the person's request: test the approach, keep the fast path).
- **Phase 1, simulated:** routing logs now include verify chunks and rejected drafts; a time
  model fitted on 16 measured runs (4.8% rms). **Found:** the load rate (loads/s, not per step)
  is the knob; frequency-based rebalancing beats LRU by 2.5-5.5 t/s at limited rates; rejected
  drafts do not pollute; held-out `--spec` 18.8 -> ~29 t/s at 100 loads/s. **Lesson on method:**
  the first fits were confounded (chunk size vs misses) and predicted nonsense at the extremes;
  pinning the GPU cost from the oracle runs' per-step data fixed it.
- **Phase 2, measured:** copying straight from the registered model mapping is ~8x cheaper for
  the CPU than through pinned memory; live, 100 loads/s cost ~1% with identical output. Two
  bugs only measurement found: an unbounded copy queue stalls a die's other copies whatever the
  stream priority; spinning waits in loader threads cost the CPU kernel 5%.
- **Phase 3a, built and gated:** `--canon` in the runtime (each expert writes its own row, one
  kernel sums shared + rows in router-rank order; the host copies back only the rows each die
  computed, sized from the dispatch counts it already has). **Gate:** the same bytes with all
  experts on the CPU, two placements, three dies only, and `--spec` at two placements
  (results/canon-gate.txt). Batching the canonical GPU kernel over experts also cut its cost
  from +13% to +2%. The end-to-end speed cost against the fast kernels: phase 3b below. **Decided:** build the cache manager (3b) on top.

- **Phase 3b, built and measured:** the cache manager (frequency rebalance, loads only once the
  expert memory is registered, table changes only between forwards). First live run: canonical
  numerics cost 9-11% end to end, far above the kernel benchmarks' +5% / +2%. **A profile found
  why:** the canonical CPU path prepared its inputs on one thread, which dominates with the
  runtime's usual 1-2 misses per layer (the benchmark used 6), and the combine kernel ran one
  block per token. Fixed: canonical costs 1-2%, and its CPU kernel is now faster than the fast
  one at 1-2 experts. **Measured** (held-out, `--spec`): fast static 19.97 -> 25.55 t/s with the
  cache at 200 loads/s, every output identical; at sclk 8 22.19 -> 29.09.
- **Hypothesis revisited (the person's, step 27):** a higher clock helps speculation more. Without
  the cache: no (+9% vs +8%). With it: partly (+14% for `--spec`), because the cache turned CPU
  misses into GPU work.
- **A bug in the measuring method:** compiling during a timing run (CPU-bound timings): the run
  was stopped and redone.
- **Q (the person's):** do we support the model's full context? **Found** (against the official
  code): everything implemented matches at any position, but the runtime stops at 4,096 tokens
  and the candidate-block pre-filter (>16k) is missing. **Decided:** long context before any
  cache tuning (PLAN "Long context").

- **Q (the person's):** with the cache and speculation, where does a step go now? **Measured**
  (6-token verify steps, sclk 8): the dense part ~64%, CPU experts ~20% (77.6 -> 24.8 ms), the
  draft ~10%, GPU experts ~3% visible. **Decided:** record the next levers by part (PLAN
  "Further optimization ideas": cache tuning, the dense part and TP, speculation, the draft),
  then long context first.

- **Long context, steps 1, 2, 4 (README step 34):** the reference's selection rules were read
  first (sorted top-k indices; candidate blocks with the newest block pinned), then built as one
  radix-select kernel used twice, then **gated against the reference's own functions** on the
  same scores before any end-to-end run (46 of 46; the one apparent mismatch was a tie at the
  512th value, where torch's choice is unspecified, so the check now detects ties itself). End
  to end: 7.4k and 29.5k-token prompts give accurate summaries at 17.5 / 17.2 t/s. **Open:** a
  numerical end-to-end gate past 16k needs a very long reference run.

- **The long-context gate (README step 35).** **Predicted:** 6-10 h for a 20k-token reference
  run (scaled from 22 minutes for 1,100 tokens). **Measured:** 42 minutes; the short run was
  fixed cost. Memory was watched while it ran (it rose to ~500 GB: freed heap the allocator
  kept, identified from the process's memory map, not a leak), with a guard to stop it before
  the system ran out. **Result:** 9/9 greedy tokens, KL at the short-context level, per-layer
  errors as at 1,100 tokens. The indexer overlap fell (0.97-0.99 -> 0.85-0.94); rather than
  explain it away (at 1,100 tokens 512 of 550 were picked, so overlap was nearly free), the
  reference was rerun recording its own scores, and every disagreement was ranked against them:
  all just past the cutoff, gaps under 1% of the top-512 range in the median. **Caught on the
  way:** the per-layer tool silently skipped most columns of a `--keep-last` golden in runtime
  mode (blank cells, not wrong numbers); fixed before reading any result.

- **Q (the person's):** a short prompt that reasons for long: can it come from a file, and is
  the reasoning effort controlled? **Found:** the official encoding takes an effort of 1-100
  (default 75, the value `--think` had fixed). **Done:** `-f` and `--effort`, checked against
  `encode_messages` (same tokens). **Noted:** a slow first prompt after a memory-heavy job is the
  model's pages coming back from disk, not the runtime (README step 36).

- **Batched prompt processing (README step 37).** Order chosen by payoff for the person: prompt
  speed was the practical limit of long context. **First the cheapest change:** prompt chunks
  through the existing verify path (bit-identical per token): +26% / +55%, every output the same.
  **Then a profile before designing more:** CPU experts were 53% of the time and did not
  amortize. **Predicted:** chunks of 64 would share expert reads. **Measured:** no change; with
  384 experts, 64 tokens give each CPU expert about one token. **Then** chunks of 512: still no
  change, and a kernel benchmark showed why: batched, the kernel was compute-bound, not reading
  the weights; tiling 4 rows x 4 tokens fixed it (0.27 -> 0.086 ms per expert-token at 16
  tokens, bit-identical). **Caught on the way:** a "difference" in the fast path that was the
  expert placement changing with buffer sizes (the reason canonical numerics exist): the gate
  compares with `--canon` across builds. And a separate stall: expert registration blocks the
  GPU for ~90 s (step 36's slow prompt).

- **CPU/GPU overlap (README step 38).** The profile showed the two sides taking turns, each about
  half the time. **Predicted:** up to ~2x by overlapping halves of a chunk. **Measured:** 1.5x;
  the overlap is nearly complete (the GPU waits 6 of 40 s), but each half gives the CPU half the
  tokens per expert, so the CPU's own time grew slightly; both sides are now equal, which says
  the next gains need both (GPU kernels and CPU sharing). The restructuring kept every output
  identical (gate: with and without overlap, and canonical against the token-by-token build).

- **fp8 matrix multiply (README step 39).** The constraint first: bit-identical results, so the
  kernel keeps the GEMV's per-output order and is free only in tiling. A sweep, then two fixes
  found by reading the kernel (idle lanes in short K tiles) and the compiler's resource report
  (registers: pipelining made it slower). **Predicted** ~3 ms per prompt token saved on the GPU;
  **measured** ~3.5 ms (34 -> 27 s), but end to end only +10%: with the GPU faster the CPU's
  experts set the pace. Tuning the kernel further waits until the CPU side is faster.

- **Q (the person's):** at what chunk size does moving the CPU's experts to the GPUs beat
  computing them on the CPU? **Estimated** from measured unit costs (no code): a load is a fixed
  ~0.7 ms per expert, the CPU ~0.09-0.17 ms per expert-token, so ~4-8 tokens per expert, i.e.
  chunks of ~500-1,000; the loads hide behind the GPU's work from ~450. **Decided** (the
  person's): document it with all the options (PLAN P1-P9), then first the pure optimizations
  (kernel tuning: P8, P5, P6) before restructuring.

- **P8, kernel tuning (README step 40).** Each knob tested for speed and bit-identity together
  (0 differences in ~400 configuration x tensor runs). Hypotheses tested and rejected: that
  decoding the inputs per block was the limit (decoding once globally: not faster), that shared
  memory capacity was (scales moved out: mixed). Kept only what helped (a register cap for the
  narrow shapes); the rest was removed from the code and recorded in the results file, so the
  reasoning survives without the dead code. Stopped at diminishing returns, since end to end the
  CPU sets the pace.

- **P5, the canonical CPU kernel (README step 41).** **Predicted** from the fast kernel's history:
  the same flaw (one row at a time, activations re-read per row), so tiling should help; ~25% at
  most, since its integer formula costs more per product. **Measured:** 0.17 -> 0.14 (~20%), and
  an L1 capacity effect found on the way (16 tokens slower than 8) fixed by blocking the tokens.
  End to end the canonical prompt gained the same ~20%, since there the CPU is the limit.

- **Docs check (the person's request).** QUICKSTART, the README status, OVERVIEW and PLAN still
  described the prompt as token by token, the cache's startup as ~30-40 s (it is ~40-90 s and
  stalls the GPUs) and `--canon` as ~2% slower (true for generation, not the prompt), and the
  "fastest" command was not the fastest. QUICKSTART now gives the fastest settings per job
  (long generation: `--spec --canon --cache-loads 200`; short runs and long prompts: `--spec`
  without the cache and `--canon`).

- **P1, streaming the experts: measure before building (README step 42).** The person asked about
  the design (does parallelism matter; TP2 over the XGMI pairs?). Answered from the structure
  (experts are independent: no TP on the expert side; the dense part is where TP2 or a pipeline
  would go), then measured what the estimate had assumed: real routing of two long prompts.
  **Found:** a long document uses fewer experts with more tokens each than the per-token average
  (10 vs 6 at 512), which favours streaming. **Calibrated** the model against a profiled run
  of the same prompt before trusting it (the CPU model was 1.65x optimistic), and tried a lower
  load rate for sensitivity. **Decided:** the hybrid at today's chunk size; P3 first.

- **P3, the registration stall (README step 43).** Three hypotheses, each tested by a probe in
  a standalone benchmark before changing the runtime: HIP calls blocked (no), page faults blocked
  (no), mmap/munmap blocked (yes, seconds). The runtime's own profile had pointed at the host
  (microsecond GPU groups taking 20+ s), which is what made the third hypothesis worth testing.
  Also found by the benchmark: a copy may not span two registrations, which the fix (pieces)
  had to handle. Checked after: no stall, loads still work and are as fast, output unchanged.

- **P2, streaming during the prompt: tried and dropped (README step 44).** Built behind a flag
  and kept correct from the first run (canonical output byte-identical), so every stage was a
  pure speed question. The model from step 42 had used the standalone load rate; in the runtime
  the loads were 3x slower and the instrumentation (time from submit to done, time waited after
  the CPU's share) showed it at once. Four fixes were tried one at a time against that number
  (home die out, loader pipelining, fewer CPU threads, stream priority); one helped. **Decided
  (the person's):** too complicated for its gain; removed, documented with its measurements.
  **Lesson:** a unit cost measured alone (the load rate) does not carry over to a resource
  shared with the work it overlaps; measure it in place before building on it.

- **The CPU kernel's in-place overhead (README step 45).** The cheapest option on the list,
  chosen after P2. Instrumented first (time per phase): the overhead theories (grouping,
  barriers) were wrong, the kernels themselves were slow. Then each difference between the
  benchmark and the runtime was removed one at a time: the workload (a replay of the runtime's
  exact pairs), the overlap, thread placement, and the build flags, which were it. **Lesson:** a
  benchmark is only a proxy if it is built the same way as the program it stands for; the
  runtime had been 1.6x slower than its own kernel's benchmark since step 37. Checked after:
  every gate and output byte-identical.

- **P4, chunks of 1,024 (README step 46).** Predicted from step 37's reasoning (more tokens per
  weight read); measured slower. The premise had changed with step 45: the kernel became
  arithmetic-bound, so the per-pair saving was ~6%, outweighed by a coarser overlap. Reverted;
  a reminder that an option's expected gain must be re-derived after the profile changes.

- **Q (the person's): does speculation need momentum, or does the draft handle it?** Answered by
  a test on existing logs rather than by argument: does past success add predictive power beyond
  the confidence head, judged on prompts left out of the fit (so an in-sample improvement from an
  extra parameter is not mistaken for signal)? It does not. Recorded as a checked-and-rejected
  idea, with what is still unchecked (long runs, the cache).
- **docs/timing.md (the person's request):** a one-page "where the time goes", for a reader who wants
  the feel of the numbers (what a millisecond is worth, what-ifs) before the details.

- **The live speculation measurement (README step 48).** Planned to answer "does it adapt?"
  (calibration, behaviour over time, distance to the best choice per step, momentum), and it
  did. It also turned up two things nobody asked about:
  - **A repetition loop.** I first called it greedy behaviour without checking; the person
    asked whether it was a bug. The checks then separated the parts: plain vs speculative (same
    bytes), old vs new build (same bytes), and the independent CPU path on the same context
    (also loops). On the way, a prefix ending in a space looked like evidence against the loop
    until the token boundary was fixed. **Lesson:** "it's the model" is a claim to test, and the
    referee must see exactly the same tokens.
  - **A speed regression since step 37,** visible only because the per-prompt numbers were
    compared with step 32's. Separated from run-to-run noise (up to ~20% between single runs) by
    repeating old and new builds three times each, then traced to a per-step copy sized by the
    largest chunk. **Lesson:** the byte gates protect correctness, not speed: a change that
    grows a buffer must also be checked for the copies sized by it, and generation speed belongs
    in the checks after any change to shared code.

- **A fresh decode profile before choosing (README step 49).** Step 33's breakdown was four
  builds old; the person asked for the ideas not yet explored, and the answer depended on
  numbers I did not have (launch overhead was a guess). The installed profiler could not trace
  the runtime, so the two missing numbers were measured directly: a launch counter (LD_PRELOAD
  shim) and a launch microbenchmark. **Found:** the CPU's misses had grown back to the largest
  item on code (step 33 measured chat); launches matter less than the count suggested.

- **Ask what a cost depends on before optimizing it (README steps 50-52).** Two plausible ideas
  were checked by measurement before any build: the person suspected one miss per layer would
  hide behind the GPU's work and several would not; a per-layer histogram showed the cost is
  linear and almost nothing hides, which pointed back to the hit rate (the cache tuning: +5.6%).
  The person proposed prefetching the next layer's likeliest CPU expert; a bar was set first
  (~60% right), the predictability was logged in the existing profile, and it came out ~20-28%:
  not built. A trace (`--trace`, Perfetto) was added because the overlap question was easier to
  see than to tabulate. The baseline run separating the kernel gain from the cache gain was lost
  once to a waiting loop whose `pgrep -f` matched itself (as `pkill -f` had before).

- **Look at the picture, then ask what the slow thing is (README steps 53-54).** The trace made
  the router stand out (as slow as an expert); its size said it should not be, so the cause had
  to be structure: one single-wave launch per token. The person then asked whether co-selected
  experts form clusters to place by; the analysis set its own bar (a perfect balance) before any
  build and showed at most 1-3%, and its cost fit exposed the real GPU-side item (an expert's
  reads are not shared across its tokens). A cold page cache after a reboot was caught by a
  mixed result (two prompts faster, three slower, outputs identical) and `fincore`.

- **A fit is not a mechanism (README step 55).** Step 54's cost fit (~30 us per pair, ~0 per
  distinct expert) was read as "the weights are read once per pair"; the bit-identical grouped
  kernel showed otherwise within two benchmarks, and two cheap probes (more rows per lane group,
  decoding once) ruled out the obvious alternatives. With no profiler for this runtime the next
  step would have been guessing, so the attempt was reverted and kept as a patch with its numbers.

- **Make the benchmark look like the runtime before trusting it (README step 56).** The static
  schedule won 15-22% back to back; adding the runtime's idle gap reversed it, CPU settings
  restored it, and the runtime still showed nothing. Each step was cheap and kept the result
  honest; the change, the runtime flag and the settings were all removed, and the benchmark mode
  that found it stays. The person applied the sudo settings one at a time, as with the GPU clock.

- **Split a cost before naming it (README step 57).** Step 56 called the one-expert call's extra
  0.25 ms "fixed per-call cost" and listed wake-ups and barriers; splitting the call into its
  phases next to the one-token kernel and an empty parallel region showed neither: one phase on
  the wrong routine. The fix was two lines; the end-to-end gain (+1.1%) was a fraction of the
  per-call one, as the layers without CPU experts predict.

- **Check a comparison's knobs are matched (README step 59).** Decay first looked worse than the
  window; the candidate threshold ("at least 2 uses") means more for decayed scores. Matched, the
  two were the same. The one knob that moved hits, the threshold, was then settled live, where
  the simulator's free-vs-charged loads could not.

- **Measure the budget before planning to shrink a part of it (README step 60).** The next
  cache lever was assumed to be fp8 compressed caches; a ledger from the driver's own numbers
  (per startup phase, three context lengths) showed them at 0.04-0.43 GB and the draft at 8 GB.
  The person asked for the visualization first, which is what found it.
  The ledger's own follow-up then made the mistake it had caught: the draft's 8 GB was called
  bf16 from its file's name; reading the loader (step 61) showed fp8 and mxfp4 already.

- **Profile the part before parallelizing it (README step 62).** The person proposed expert
  parallelism for the draft; its existing per-part profile showed the experts at 16% and the
  output head at 27%, and the head's slowness was the same L2-bound pattern as before: inputs
  re-read per wave. The fix kept every row's arithmetic, so the gate was one benchmark mode.

- **A good predictor is not yet a good policy (README steps 63-64).** The person's idea held up
  (the next layers' experts guessed 4-7x better than by counts), and the simulation said what it
  is worth: the bound for perfect guesses is 10%, the policies reach a quarter of it. Two of my
  own errors were caught on the way: the first tally read the cache's residency after the step
  had published its loads, and the first simulation queued loads that could not land in time
  (deadline-blind), which made even the perfect predictor look bad. And `pkill -f` matched its
  own shell again: stop a process by its PID.

- **Unblock before batching (README step 66).** The attention core could not be batched while
  the window ring was exactly the window; the first stage changes only the ring and proves it
  exact (prompt gate, long context with `--canon`, held-out prompts), so the later stages start
  from a known-good base. A fast-mode difference was explained (4 fewer expert slots) before
  being accepted, by checking the placement in both runs.

- **Stages that each prove themselves (README steps 66-68).** The plan put every risk in its own
  stage with its own gate (the ring, then the phases, then the launch), and stage 3 carried a
  check mode comparing each batched token against a one-token launch (0 of ~260,000 differ).
  Stage 2 gained 2% before the main change. Stages 2 and 3 share a commit: stage 3 was written
  in the same files before stage 2 was committed.
  The traces were then regenerated (README step 69) and compared span by span with the old ones:
  the attention core is the only span that moved by more than ~1 ms, which is what the change
  claims and nothing else.
- **Revisit dropped ideas when the profile shifts (README step 70).** After the attention work
  the person asked to re-score every decode idea, the dropped ones included. Two moved up (a
  CPU-cache prefetch, now with a better predictor; attention over two dies, now that attention
  is a third of a step), one appeared that no summary had separated (the CPU's handoffs, ~8%),
  and a one-line probe of an untried one (verify steps in halves) was exact but 10-13% slower:
  measured in minutes instead of planned for days.
- **Moving work is not removing it (README step 71).** The first fix for the CPU's handoffs
  moved the dies' copies earlier and the tail shrank in the trace, but nothing got faster: the
  HIP calls that issue them (~10-15 us each) had moved in front of the CPU's experts. A
  temporary host timer showed it (189 us before the CPU starts); issuing the copies while the
  host is ahead of the GPU, with a bound of rows instead of the counts, removed it. A single
  prompt's t/s also misled once more: the draft-length rule took 66 steps instead of 64, hiding
  a 2.7% faster step; the 8 prompts and ms per step settled it.
- **One ruler for the whole history (README step 72).** The person asked for the held-out speed
  per step. Only steps 48-71 shared a clock and prompt set; the earlier numbers mixed sclk 2 and
  8 and other settings, so they are rerun from their commits rather than adjusted by a guessed
  factor. Each old commit was built and smoke-tested first, so the overnight run does not fail
  at its first point.
  The run took ~5 h, not ~12, and its reruns of steps 48-74 matched their original numbers within
  0.2 t/s, which is what lets the old and new points share one chart. A small status script
  (progress, a stall warning) made the long run checkable at a glance; its first version
  counted the summary's header line as a prompt, caught when it printed "9 of 8".
- **Ask what the time is made of before moving it (README step 73).** The engram fetch looked
  like ~2 ms of host work to hide behind layer 0; moved there it gained only 0.3 ms, because it
  was longer than layer 0's front and delayed that layer's CPU experts. A fault counter showed
  the ~1.4 ms was ~200 minor page faults on a 189 GB mapping (one per row read); pread removed
  them, and the move then fit. The trace found the last piece (the copy waiting on die 0's
  stream). The end result is small (+0.3% mean, ~1 ms per step); the person's question about
  huge pages was answered from the access pattern (scattered first touches) rather than tried.
- **Ask whether the work is used at all (README step 74).** Asked whether the indexer was serial,
  the per-layer trace answered yes (~76 us per token), but the larger finding was that at the
  held-out lengths every compressed position is kept, so its result was never used. Skipping it
  was three lines and exact by construction (+2.4%); batching it, the answer to the question as
  asked, only pays at long context and went to the backlog with its exactness requirements.
- **Measure the limiter before fixing it (README step 75).** The fp8 kernel's own comment blamed
  decoding; removing the decode made it slower. The register count then pointed at occupancy, and
  raising it also made it slower. Four cheap variants, each with its bits checked, were enough to
  show the kernel needs a different work split; stopped there rather than restructure it.
  Step 65 had already measured part of this (and concluded "not done"); the README's earlier
  steps should be searched for a kernel before an option built on it is ranked first.
- **Price the hand-off and the memory, not just the work moved (README step 76).** The split
  of attention's output was estimated from the work it moves (~140 us per layer at 6 tokens) less
  a hand-off cost measured alone. The real sequence cost ~55 us per layer of extra kernels and
  waits, and the moved weights took 1.41 GiB from die 1's expert cache, which the estimate left
  out; together they left +0.6%. A bench of the whole sequence on the real shapes (bits checked)
  showed the first in minutes; the trace's CPU expert pairs showed the second.
- **Find the ceiling before building toward it (README step 77).** A CPU with a large cache
  looked like the way to keep experts on the CPU: prefetch the guessed ones during attention. Its
  ceiling is the kernel on an expert already in cache, a few minutes to measure here (one expert
  fits): x1.2, against x3-6 for a plain read. A first reading ("bound by its arithmetic") was
  one step too quick: the next measurement put the arithmetic at about half the warm call
  (step 78).
- **Reproduce under the runtime's conditions before believing a bench (README step 78).** The
  warm call's 2x was reproduced in a bare loop and pinned on reading freshly written activations;
  per-thread copies took 25% off back to back, and the end to end A/B gave nothing. The bench had
  shown why in its 1.5 ms gap case (the runtime idles that long between calls), which was read as
  noise. Also: a reboot empties the page cache; the first run after it (38.4 instead of 43 t/s)
  was set aside and the cache warmed before measuring.
  The suspected after-gap cost then measured at 5-10%; the open question (why fresh activations
  read slowly) was left for hardware counters instead of a fifth variant.
- **Counters turn guesses into one experiment (README step 79).** Four variants had failed to
  explain the slow reads. The counters (machine clears, HITM loads, L2-miss stalls) pointed at
  sharing, and one more variant (a single writer) isolated it: the lines were slow because many
  threads wrote them. Installing perf took one apt command; it would have saved the earlier guesses.
- **Make the fix cheap enough, then apply the finding directly (README step 80).** The counters
  said one writer removes the penalty; it was too slow only because its code was scalar. A
  vector version checked byte for byte against the scalar one (kept as the specification) on 2M
  blocks of edge cases made one writer cost 7 us, and the finding applied as is: +1.0%, where
  the workarounds (copies, flushes, aligned chunks) had given 0-0.2%.
- **Two prompts are not the held-out set (README step 81).** A spinning host wait won both
  cpp-matrix pairs (+1.5%) and was flat on tcp-udp; on all 8 prompts it was -0.5%. The A/B is
  for a quick no; a keep needs the full set. Also: one variable per sudo request (C6 off was
  answered in one bench run and switched back before the next test).
- **Bench the alternatives next to the plan (README step 82).** The plan was to prefetch the next
  task; the same bench run also tried static, guided and larger chunks. Prefetching only hurt;
  contiguity was the effect, and the plain OpenMP setting that keeps most of it after the gap
  (chunks of two) gave +2.3%. A one-constant change, found because the bench measured the cases
  the plan did not expect.
- **Look at the distribution, not the median (README step 84).** A breakdown script showed ~160
  us per layer for a copy of a few hundred KB; its median was 44 us, the cost was the tail (p99
  1.5 ms), and one run without background loads named the cause. A fix that removes a delay can
  expose the next one: half the gain came back as waiting for the other dies, whose copies
  share the same problem.
- **Correlate before fixing (README step 86).** Half the drafts were twice as slow, in turns. Two
  guesses were wrong (the host launching too slowly: the issue span had been measured through a
  blocking copy; the unpack kernel: 7x faster, no change), and one more trace track (each load,
  per die) settled it: 36 of 36 slow drafts overlapped a load into die 0, none of the fast ones.
  The fix was to stop loading there, +8.7%, the largest step since the cache's tuning.

## 4. Predictions against outcomes

Estimates were made before measuring wherever possible; this is how they fared.

| step | prediction (or, without one, the question) | outcome | why the difference |
|---|---|---|---|
| dense on GPU via ggml (4) | >10 t/s with overlap | 6.0 t/s | no overlap; half the GPU time was launches |
| whole layers on GPUs (8) | all 40 layers -> ~20 t/s | 13 layers 11.4 t/s, consistent | |
| per-layer split, study30 (14) | ~18 t/s | 17.7-21.7 t/s (after fix 3) | |
| oracle placement (15) | ~24 t/s | 16 t/s, then ~25 after three fixes | the expert path was serialized; 32 threads starved the host |
| speculation with study30 (19) | chat ~22 vs ~20 t/s | +7% to +33%, gmean +22% | draft length chosen per step (phase 4) |
| higher clock helps speculation more (27) | yes (the person's hypothesis) | no: +8% plain, +9% spec | CPU misses do not scale with the GPU clock |
| canonical numerics cost (28) | within 15% | CPU +5%, GPU +13% (+2% after batching) | |
| load cost at 100 loads/s (30) | 2.7% (the simulation's pessimistic case) | ~1.1% with direct copies | |
| canonical cost end to end (32) | ~5% (kernel benchmarks) | 9-11%, then 1-2% after two fixes | benchmarks used 6 experts; the runtime's CPU gets 1-2 |
| cache, `--spec`, 100 loads/s (29 -> 32) | ~28.9 t/s, 87% hits (1,024 tokens, no canonical cost) | 24.5 t/s, 80% hits (300 tokens) | shorter runs adapt for a larger share of the run |
| reference run, 20k tokens (35) | 6-10 h (scaled from 1,100 tokens) | 42 min | the 1,100-token run was mostly fixed cost |
| chunks of 64 share CPU expert reads (37) | most of the 53% saved | nothing | 384 experts: ~1 token per CPU expert per chunk; then compute-bound until tiled |
| CPU/GPU overlap of two half-chunks (38) | up to ~2x | 1.5x | half the tokens per CPU expert; both sides now ~33 s |
| runtime's CPU experts = the benchmark x 1.65 (42) | overhead around the kernel | the build: -O2 vs -O3 | the runtime was compiled with the common CXXFLAGS (-O2) |
| loads hidden behind the GPU's work (42 -> 44) | ~0.7 ms per load (standalone rate) | 1.9-2.4 ms | the unpack kernels queue behind the dies' own compute |
| chunks of 1,024 cut CPU expert time 20-30% (46) | 20-30% | ~6% per pair, prompt 6-12% slower | the kernel had become arithmetic-bound (step 45) |
| the long proof's loop is a bug (48) | possible | the model's greedy behaviour | both implementations continue the loop from the same tokens |
| one CPU miss per layer hides behind the GPU's work (50) | partly | 0.05-0.15 of ~0.35-0.48 ms | the GPU's work alongside (shared expert, each die's experts) is shorter than one miss |
| next layer's CPU expert guessable for a prefetch (52) | >= 60% needed | 17-28% (top-1) | the CPU's experts are the tail the cache did not keep |
| batched router top-k (53) | ~4% (5-6 ms per code step) | +4.6% held-out, +1-4% prompt | as estimated; the prompt hides most of it behind the CPU |
| co-selected experts on different dies (54) | some gain if clusters exist | <= 0.3% (bound 1-3%) | weak affinities; the CPU sets a layer's pace |
| reading each expert once on the dies (55) | ~20 us saved per shared pair | -21% at heavy sharing, +23% without | a pair's cost was not the weight reads (a fit read as a mechanism) |
| static schedule for verify-step CPU experts (56) | ~7% of a code step | 15-22% in the benchmark, 0-1% slower end to end | the benchmark lacked the gap before each call and the runtime's other threads |
| one-token groups on the one-token routine (57) | the ~0.25 ms "fixed cost" removed | -35% per one-expert call, +1.1% end to end | the cost was one phase (down) on the wrong routine, not fixed overhead |
| decayed counts / hysteresis for the cache (59) | settle the churn, some gain | decay = window, margins lose | the loads they skip were useful; misses left are unpredictable |
| fp8 compressed caches free expert slots (59 -> 60) | the next lever | 21 slots at 64k | the caches are small; the draft is 8 GB |
| the draft in fp8 frees ~4 GB (60 -> 61) | ~210 slots | nothing | its dense part was already fp8 and its experts mxfp4: assumed from the file's name |
| expert parallelism for the draft (62) | proposed by the person | ~1 ms at best | experts are 16% of the draft; the head (27%) was the item |
| the head through LDS (62) | ~1-2% | +1.4% held-out, +2% on code | as estimated from the per-part times |
| the next layers' experts from this layer's router input (63) | "demonstrated for some models" (the person) | 72% one layer ahead, 4-7x the use counts for CPU experts | the residual stream changes little per layer |
| a GPU prefetch from those guesses (64) | ~15% if a third of misses covered | 2.5% simulated (bound 10%) | loads need 3-4 layers' notice, where guesses are weaker; wrong loads take link time |
| the fp8 projections lose the step 62 way (65) | 3-7% | ~1% at 3-4 inputs, 0 at 6 | the cost is decoding inputs per lane group, not L2 reads; the fixes keep the bits only partly |
| launches / host gaps (65) | <= 7-12% | <= 3-5% | the host is usually 0.1-1 ms ahead; it waits on its own work, not on launches |
| the batched attention core (66-68) | attn.core 17.7 -> 6-9 ms, +6-8% on code | 7.8 ms, +5.7% mean (+10% on cpp-matrix), the prompt +6-12% | as planned; the stages kept every output identical |
| attention's output over dies 0-1 (76) | ~3.5% of a code step | +0.6% | ~55 us per layer of hand-off kernels and waits; the weights on die 1 cost its cache 1.41 GiB (CPU expert pairs +4.4%) |
| a CPU expert from cache vs DRAM, the ceiling of an LLC prefetch (77) | ~3x (assumed, for a large-LLC EPYC) | x1.2 | DRAM is not the call's limit: half of a warm call is neither DRAM nor arithmetic (step 78) |
| per-thread activation copies in the CPU call (78) | ~8-10% on code (from -0.1 ms per expert back to back) | flat | the runtime's calls follow a ~1.5 ms idle gap, after which the copy costs what it saves |
| aligned 16-block activation chunks (79) | ~40% of the read penalty, ~1-2% end to end | +0.2% held-out (chat +0.5-1.1%) | the remaining penalty is the spread over 16 writers; the cold path and the gap dominate a call |
| one writer per token / pair, AVX-512 digits (80) | the bench's -0.1 ms per call; +2-4% | +1.0% held-out (A/B +1.2-1.7%) | a call is ~1 per layer with CPU experts; the rest of it (cold memory, compute) is unchanged |
| a spinning host wait after the idle gap (81) | ~1-2% (the bench's ~0.02 ms per call, and a quicker handoff) | -0.5% held-out (A/B: code +1.5%) | a spinning host thread takes a core the CPU's experts share; the A/B's code gain did not carry over |
| a claim-ahead scheduler prefetching the next task (82) | -10-25% per cold CPU expert, 3-8% end to end | the prefetch slower; chunks of 2 tasks instead: +2.3% held-out | the cold starts cost less than lost contiguity; prefetch bursts compete with the streams |
| a CPU weight layout (83, bench) | decode ~0.03 ms cheaper per expert, 2-4% | compute x1.8, a cold call -9%, warm -18%; est. +1.5-2.5%, not deployed | a cold call is mostly DRAM time now; deploying needs a second 269 GB expert store |
| the CPU's rows copied by a kernel, not the copy engine (84) | most of ~5-6 ms per code step, +3-5% | +1.1% held-out | the dies' results then arrive last in ~10% of layers: their own copies wait behind their loads |
| background loads paced by the layers (85) | the dies' ~3 ms per code step of waiting | slower or no change | one matrix per layer starves the cache; more bunch up against the next layer's attention; holding loads back in the expert phase is too late |
| the home die keeps its startup experts (86) | the slow drafts (~3%), +4-5% in traces | +8.7% held-out | die 0's loads had also slowed its own dense work, not only the draft |
| the draft's experts pruned by usage (87, measured only) | skewed: half of them for ~3% more capacity | skewed within a prompt, not across prompts: top 64 cover 70-89% of an unseen prompt's choices | a draft for every kind of prompt needs most of its experts; the per-prompt working set is the small one |
| the verify step's argmax on the GPU (88) | ~1% on code, ~0.8% on chat | +0.9% held-out (+1.1-1.5% on code, +0.6% on chat) | as estimated from the step's tail |
| the time outside the layers (89, traces) | ~5-6 ms per code step, the head and overhead | ~2-3 ms untraced, almost all the head; the trace's bookkeeping 1.2-1.7 ms | a traced run's own overhead looked like the step's; the head kernel is what is left |
| the GPU clock level (90: sclk 2 / 6 / 8) | a third or so of the time scales with the clock | 36.8 / 41.1 / 42.1 t/s: ~35% of a token's time at sclk 6 scales with it | the fit on two levels predicts the third within 0.1%; the ~65% is the CPU side and HBM-bound GPU work (step 94) |
| the CPU layout as a copy in RAM (91, not kept) | +1.5-2.5% (step 83's bench), +0.5-1% with half the layers | -7-12% per CPU expert in the same run (control 0%); all layers +1.6% held-out | down gains, gate + up is memory-bound after the gap; 269 GiB, ~45 s per start and an unexplained abort for 1.6% |
| the draft's head over the most frequent ~32k tokens (92, simulated) | ~1.5-2% (the head's 2.2 ms at a quarter) | -8.8% at 32k, -0.5% at 96k; at best +4% with an oracle | 12% of emitted tokens fall outside 32k, and each cuts a chain of accepted drafts; the Markov part was a second V-wide cost |
| a rare abort at exit (93, investigated) | a double free in our teardown, found with gdb or ASan | not repeated in 56 runs (14 plain, 30 gdb, 10 ASan) | rare and timing-dependent: a race at shutdown; a stack handler kept for the next one |
| step 70's verify halves, traced (94) | overlap the CPU's ~25 ms with die 0; the loss was host blocking or doubled per-call costs | -13 / -17%; die 0 +28 ms per code step, less overlap (4 vs 8 ms) | die 0 reads its weights once per half: two 3-token halves cost ~84 ms against 54.5 for one 6-token step |
| llama.cpp upstream instead of the fork (95) | upstream merged DSV4.1, so the fork can go | upstream reads our GGUF silently wrong: garbage | the files' type 43 is the PR's MXFP8, upstream's plain fp8; fork kept, pinned by hash for new machines |
| the exit abort revisited (96) | step 93 missed something in the teardown | its window was too narrow (the stats line comes before the loader stops); concurrent loader frees alone: 7,800 clean | three teardown fixes (stop under the mutex, serial frees, unregister); the handler prints phase, thread and loads |
| the dies' results in smaller copies (97) | a review of the traces span by span: the tail's copies took the worst-case size | 3 rows per token first, a second copy for the rest (3.5%); the staged block in one copy: +2.1% | kept; the exit abort seen again: after main, in the HSA runtime's shutdown |
| the compressor's projections per chunk (98) | the same review: the one span still growing per token | both weights read once per chunk, the state token by token: +1.3% | kept |
| the review's leftovers (99) | four smaller items from step 97's review | hc kernels fused: 35.2 vs 35.7 us; the compressor's state per chunk: decode 0.0%, prompt +1.1%; a gather stream per die: -0.5%; the draft's head in fp8: slower with today's fp8 kernel (estimate) | none kept; patches saved |
| traces at step 98 (100) | the traces were step 88's | regenerated; a 6-token code step 89.4 -> 87.1 ms (tail 6.3 -> 4.4, front 53.9 -> 52.3) | PLAN B refreshed |
| padded weight rows (101) | what limits the fp8 GEMV at 6 inputs: a ceiling probe, then why more rows per wave slowed bare loads | rows a multiple of 4096 bytes apart read at 279 GB/s, 715 with 64 bytes of padding; the attention output matrices padded: +2.4% (short steps up to +5.6%) | kept; the other kernels' matrices and the 6-input kernel next |
| the other kernels; wave slots (102) | step 101's padding on the f32 / bf16 matrices and the expert slots; then why the compressor's GEMV took 51 us at any input count | padding helps only the router; a launch of 2017-2048 waves (the GPU's wave slots filled exactly) takes ~48 us even empty, found by sweeping wave counts and counting a run's launches with a preload shim; the light ones sent as two launches: +1.0% together | kept (split for the compressor and the quantize, router / compressor rows padded); expert slots padded and the fp8 GEMVs split: not kept |
| the fp8 GEMVs by wave count (103) | do query B and output A pay for launching on multiples of 2048 waves? the same kernel over a matrix a few waves shorter | no (a little faster on the multiple); but the several-input kernels step every ~512 waves: a launch just over a multiple pays a whole extra round (query A 30.0 us at 640 waves, 21.6 at 512) | measured only; ~1-1.5% if the tail round went away, part of the several-input kernel's design |
| the several-input fp8 kernel (104) | what exactly fixes a 64-lane row's bits, and can a faster work split keep it? | the 64 partial sums and their tree, not which lane computes them: 16 or 32 physical lanes each carry 4 or 2 of the sums (the shared-memory kernel plus an accumulator index); bit-identical in every layout; attention output A 113 -> 79 us at 6 inputs; +1.3% held-out | kept; less than the bench suggested (traces next); the prompt kernel could use it |
| traces at step 104; the gap (105) | the bench's savings summed to ~3% of a step, the held-out mean rose 1.3%: where did the rest go? traced with the kernel off and on | nowhere: the kernel saves 3.2 ms of GPU work per code step as benched, but the shared expert's 0.9 ms is hidden behind the CPU's experts, and three of eight prompts take 1-2-token steps; back to back +2.0% / +2.1% on the two code and math prompts | the estimate was wrong, not the kernel; die 0's wait for the CPU is the largest piece on code |
| drafting ahead, estimated (106) | the draft is serial on die 0 while dies 1-3 idle: would its experts on the other dies help, or the next draft started during the verify? (the person's question) | experts: 1.6 of 8 ms to split, little; drafting ahead from the logs: the guessed anchor holds in 25% of steps, the draft needs the verify's layers 37-39 so only ~5.5 ms can overlap, code steps verify all 5 drafts and have no sixth guess: ~+1-2% | not built |
| a second draft block, in shadow (107) | on code most steps accept all 5 drafts and an extra verified token is cheap: would a second block, drafted before the verify, be accepted? measured without using it | no: without the main model's states for the first block's tokens its first draft is right under half the time (~1.2 of 5 accepted); every rule loses 1-4%, an oracle +3.2% | not built; the shadow log stays |
| an interactive chat session (108) | towards serving the model (the person: a small chat-like CLI first): what does a second turn need? | nothing reset or recomputed: turns are appended to one context in the reference's chat format; the context must hold exactly what was printed (a token cut by -n carried over, the last speculative step commits no further); replies byte-identical to fresh runs on the whole conversation | kept; --chat only (thinking mode needs a rewind) |
| thinking mode across turns (109) | the reference drops earlier turns' reasoning from the prompt: how much of the context's state must be saved to go back to a point? | little: per layer the window ring and the compressor's partial group, the draft's rings (~55 MB); the caches keyed by position rewrite themselves. A turn rewinds to before its reasoning and reruns only the answer; replies byte-identical to fresh runs on encoding.py's prompts. First version wrong and varying: a new buffer's zero fill landed after the first save into it | kept; a device sync after allocating |
| the second machine; a range of layers (110) | how to use a second identical machine? (the person: first for capacity, the model in two halves, not for parallelism) | the machine reproduces every output at the same speed; layer 20 is a clean cut (nothing but the residual stream crosses: 64 KB per token); the runtime runs a layer range with the stream handed in and out, ids identical to the whole model; each half holds ~88% of its expert pairs on GPUs against 42% | kept; next the two processes over TCP |
| a second machine (PLAN's cost model -> 111) | ~1-2 ms per token once the cache adapts | +14% on 300-token runs, nothing on a 3,000-token run | right where it said (an adapted cache); the 300-token runs we measure end before the cache has adapted that far |
| two processes, two machines (111) | what does the second machine's GPU capacity give with the model in two halves? | held-out mean 44.60 -> 50.85 t/s (+14.0%), every output identical; the gain is the CPU's experts (expert uses on GPUs 75-88% -> 97-99%): +23-27% where many ran on the CPU, +2.5% on 1-2-token steps, 0 on the long proof; the network costs nothing visible; a wrong-device bug with the cache and a home die other than 0 found on the way | kept; the machines take turns: parallelism is next |
| one trace of both machines (112) | two traces on two clocks do not show a step: how well can the clocks be aligned over the link the halves already use? | to ~1 us: NTP-style samples on the small exchanges, but only those with near-least delay (a draft request queued behind the back's commit biases its sample: the first fit had 90 us residuals). A 6-token code step: front 36.4 ms, back 36.1, draft 9.35, network 0.5; no wait for the CPU on either half | kept; the documents now cover both setups |
| review round 1 (113) | the person: pause performance, review code and documents | two independent reads (the recent code; the documents as a newcomer with two machines): no wrong output; a lone half ran and printed garbage, errors aborted, the halves did not check each other, the launcher could strand a back; QUICKSTART could not be followed for two machines | fixed; outputs unchanged |
| review round 2 (114) | the older core, never read from outside: is the rollback complete, can a kernel read a half-loaded expert, what do the loaders trust? | both invariants hold as the comments claim; no wrong bits on this model. Found: bookkeeping skipped on steps without logits, a third launch for two, loaders that crash on a damaged file, checks missing for another model's shapes, dead code; pinning `-ffp-contract` changed every object and was not kept | fixed; outputs unchanged; a list of what stays open |
| a run as one record (115) | the person: the checks are many and each its own script; can a run be one primitive (arguments and environment in, values and counters out) and a test a run plus a check? Start small, change no procedure yet | a first `--record`: ten options, the prompt's token hash, load time and speeds, as JSON; two runs give the same hash and the stderr lines' numbers. The first run happened to be cold (load 92.7 s against 4.0) and the record does not say so by itself | kept; the record grows field by field (`docs/record.md`), then faults are put in on purpose to see what it shows, before any test is written on it |
| the GPU clock in the record (116) | the person: record the clock level, and "auto" where it may change during the run | the cards were on auto (a reboot resets the setting) and step 115 had called it "sclk 1", the level read while idle; sampled during a run, every card showed levels 1, 5 and 8. The same command gave 47.70 and 55.05 t/s an hour apart, same clock mode: not explained | the field kept (level, or the mode's name); step 115's labels corrected; the 15% is a question for the next field (storage reads per phase) |
| storage reads in the record (117) | can a record say a run was cold by itself, and was step 116's unexplained 47.70 t/s storage? The process's own `read_bytes` per phase; expected 0 when warm | 0 when warm; an evicted 6.84 GB file read back to the byte, in the load; and, not expected: a prompt not run since the reboot read 72 MB during generation (engram rows, the table mostly out of the page cache) and ran at 41.2 t/s against 46.8 on its repeat. Major faults do not measure it (1 for 64 MiB) | kept; step 116's outlier was the first run of its prompt after the reboot (fits, not recorded); read the model through after a reboot before timing |
| speculation in the record (118) | the person: the speculation counters next. Which ones, so that other draft modules can be compared later? | totals, not the ratios stderr prints: steps, steps without a draft, drafts accepted, the steps by drafts verified, draft and verify time; the stderr lines' numbers follow from them. Draft + verify are 98.9% of a generation's time | kept; `null` without `--spec`, and `steps` > 0 is the proof that speculation ran |
| experts and the cache in the record (119) | the person: the expert and cache counters next. Do the cache's totals at the record's time equal the ones printed at shutdown? | yes: loads start and are published only between forwards. Uses on GPUs / CPU, experts placed per die, the cache's four totals, each equal to the same run's stderr lines in three configurations | kept; with step 118 the record now shows that speculation, the placement and the cache each ran |
| the tuning knobs in the record (120) | which other options matter? The person: the tuning knobs first, and an option not given should hold its default, not be absent | `cache_window`, `cache_min`, `cache_wait`, `spec_n` added as they took effect; every record has the same keys, and a changed default shows as a changed value | kept; next candidates: the options that perturb timing (`--profile`, `--trace`, the `DS_*` switches), the draft's file, commit and host |
| what perturbs timing, in the record (121) | which records are not clean timings? `--profile` and the like, and the `DS_*` switches; and what do two of them cost against repeated clean runs? Expected for `DS_FP8_PAD=0`: step 101's 2.4% | four on/off arguments and every `DS_*` variable; six clean runs within ~1% (54.55-55.11 t/s); `--profile` -8.0%; `DS_FP8_PAD=0` -7.5%, three times step 101's figure (not looked into) | kept; the first fault put in on purpose, seen and named by the record |
| loads per die in the record (122) | the person: review step 86 (no loads on the home die); then record the loads per die. Would the record show that rule broken, and was "the loads also slowed die 0's dense work" true (an inference then)? | with the rule switched off in a second binary: 13% of the loads on the home die, 49.9-50.5 against 54.5-54.6 t/s (-8.1%), drafts +50%, verify steps +3.5% with no more uses on the CPU: yes to both. The rule costs 0.1 points of GPU uses on this prompt | field kept; the rule's worth re-measured at 8% (8.7% in step 86); its mechanism is still not known |
| the draft's experts in the pool (123) | the person: are the draft's experts the main model's kind (shapes, types)? They are; then make them slots of the pool. Can that be done with nothing changing? | yes: slots at the end of the home die's pool, the kernels' view moved to them; old against new the same output and the same drafted ids in three configurations, the same speed and draft time, one main-model slot more | kept; the move alone gains nothing. Next: draft experts left out, which needs a rule for the ones not resident and a way to change the set without loading into the home die |
| fewer draft experts (124) | to free draft memory: keep fewer experts, or requantize all to ~2 bits? Fewer first, measured with a router mask before anything is left out. Expected from step 87: a fixed half covers 88% of a new prompt's choices, so some loss | accepted drafts at a fixed draft length, 8 prompts: the 142 pairs never chosen elsewhere cost +1.5% steps (0 on 5 prompts); 192 chosen without the prompt +11.6% (the one Japanese prompt halves); 96 chosen for the prompt +1.4%, 48 +4.6% | the question is how the set is chosen, not its size; next the unchosen third left out for real, to measure what the slots give |
| draft experts left out (125) | what do the freed slots give? Expected a few percent (step 76: 75 slots on die 1 = 1.5 ms per code step), less on the static home die | ~140 more experts on the home die: GPU share +0.1-0.6 points, speed -0.7% over 8 prompts (+1.1% to -2.9%); the draft's lost steps cost as much as the slots return | the expectation was wrong: not the default; home-die memory is not the limit, so no draft cache and no requantizing for slots. The switch stays, off |
| the output hash in the record (126) | the person: use steps 123-125 as a case study of `--record`: what was missing? Then start with a hash of the emitted ids | missing: values (output, drafted ids), a label, a tool that reads records with their spread, the draft's state, uses per die, the binary's and files' identity. `output.hash`: equal on the plain and speculative paths, different for another length and for the CPU path (not `--canon`), recomputed from the token log | kept; next from the list as asked. No check reads it yet |
| a label in the record (127) | the person: `--record` alone is not enough; the scripts are of different kinds (reusable, one-off): how to clean up? And: the new tools reuse `--record`? | 43 scripts sorted: mostly one-step evidence, the sweeps one pattern repeated. Two tools on top of the record replace the pattern and need one more field, the run's names: `--record-label` | the order: label, reader, runner, then file the old scripts with their results; old sweeps are not rewritten |
| a reader of records (128) | can one tool over the records replace the table makers, and refuse differences inside the noise? | `scripts/records.py` reproduces step 125's table from its 40 records in one command and marks 4 of its 8 speed differences as inside the spread of the repeats; its condition fails and holds where it should | kept; two repeats underestimate the spread (noted in the tool). Next the runner |
| a runner of records (129) | can a sweep be a short file of configurations, with the reading left to the reader? | `scripts/run_matrix.py`: step 125's comparison from a 12-line matrix, 8 runs, read by one `records.py` command: +1.1% and -3.4% (step 125: +1.1%, -2.9%), one output hash per prompt; a failed run is reported and `--resume` works | kept: new sweeps are matrix files. Next the filing of old scripts |
| the scripts filed (130) | the person: file the old scripts with their results | 33 of 44 moved (to `results/<topic>/`, or `results/` beside a single file), 11 stay; root paths and imports fixed, 153 mentions updated, results' headers left as written; offline checks pass, three tables regenerate byte for byte | kept; the moved sweeps were not rerun. A new sweep is a matrix file, not a script |
| run() split, part 1 (131) | the person: another look for leftovers, keeping speed and observability, code easier to understand | a survey: `run()` 664 lines, `rt.cpp` 2,297, ~200 lines of unadopted studies. First the options and the record out of `run()`, code moved and not changed: 8 usage errors and 7 kinds of run the same old against new | kept; next the loops, then the studies (the person: study code can go, the kernels stay) |
| run() split, part 2 (132) | the two generation loops as functions, behaviour unchanged? | `Turn`, `generate_spec`, `generate_plain`, `report_shadow`: eleven kinds of run give the same output, records, logs and speed old against new; `run()` 268 lines | kept; next the unadopted studies out, one per commit |
| the second draft block out (133) | remove a study that was measured and not built, with nothing else changing? | `DS_DRAFT2_LOG`, `draft_shadow` and `gap` removed (33 lines); the draft's paths the same old against new: ids, report, draft time, speed | kept; the study stays reproducible from commit 012bf44. Next `--load-test` |
| --load-test out (134) | the same for step 30's load test, which shares the loader with the cache | options, spare slots and the loader's test mode removed (59 lines); the cache's paths the same old against new: hashes, placement, loads published, speed, the trace's load spans | kept; reproducible from commit def1a2a. Next the router lookahead |
| the router lookahead out (135) | the largest leftover; and: is the draft's hidden-state dump dead code, as I had said? | lookahead removed (174 lines), the routing log, profile lines, counts and speed the same old against new. The dump is not dead: `ds-test` writes it for `ref/dspark_check.py`; my search had covered the engine's files only | lookahead out, reproducible from 8798740; the dump kept; searches for callers now cover every directory with code |
| rt.cpp split, part 1 (136) | the person: keep the remaining switches for now. `rt.cpp` holds four things; does moving the observability code to its own file cost speed (`mark()` no longer inlined)? | `hip/rt_trace.cpp`, 243 lines moved unchanged; profile lines, trace kinds and the ledger the same; fastest settings 54.68 against 54.57 t/s over three runs each | kept; next the two-machine code, then the constructor |
| rt.cpp split, part 2 (137) | the two-machine code to its own file; how to check it without the second machine? | `hip/rt_peer.cpp`, 136 lines moved unchanged; two processes over localhost, old and new builds in all four pairings: the whole model's output each time | kept; the speed on two machines is not measured (the second machine needs this build) |
| the held-out set after the round (138) | each cleanup step was checked against the one before on 1-2 prompts: is the end state right on all eight, and no slower? | 16 runs from a matrix file: every output the stored one's bytes; 44.75 -> 44.70 t/s, 7 of 8 differences inside the spread; the output hashes stored as the first reference values. The first start had not run at all (a wrong indent, an `echo` hiding the exit code) | kept; a run is announced only after its first line is read |
| libraries and programs apart (139) | the person: `src/` holds both the libraries and the test_/bench_ programs; separate them clearly | `apps/`, `tests/`, `bench/`; `src/` and `hip/` without a `main`; Makefile paths and mentions updated, no include changed; 25 programs rebuilt, the held-out set equal to the reference values | kept; the names are the person's to change |
| a profiler for the GPU side (140) | `perf` covers the CPU; what exists for HIP, and does it work on gfx906 with our binary? | only ROCm 5.7.1's tools were installed; with `rocprofiler-sdk6.3.4`, `rocprofv3` attaches without a rebuild, the output unchanged, generation -21% (kernels) to -26% (kernels, HIP calls, copies); device time per kernel and ~2,200 launches per token | kept as a tool for ranking and counting, not for speed; `docs/rocprof.md` |
| its hardware counters (141) | do `--pmc` counters work on gfx906, how many at once, at what cost? | after one more package: 86 counters per die; one to three per run (a larger set is refused, and a refusal can hang: `timeout`); a launch 35-90 times slower, 4.0-7.4 t/s; the output unchanged; a first table per kernel | kept as a tool for one kernel at a time; the values are relative until checked against a kernel of known behaviour |
| the counters against known kernels (142) | do the values mean what their names say? An fp8 kernel must read K x N bytes once | 8 tensors, 2.5-150 MB: `FetchSize` = the weights + 0.10-0.38%; misses x 64 bytes = `FetchSize`; `MemUnitBusy` 11.7% at 7 us and 91% at 209 us on the same kernel | `FetchSize` and the hit rate are trusted; busy shares only within one kernel at one size; step 141's 41 MB doubt settled (attn_q_b once) |
| the dies' busy share (143) | is the home die idle between launches, so that fusing kernels would pay? | from step 140's trace: a kernel runs 49.8% of the step on the home die, 5% on each other; short gaps total 0.92 ms per token; the idle time is 35 waits of 506 us for the CPU's experts and 37 gaps of 176 us after the die's own experts | fusion stays closed (bound ~2%); the 176 us gap to be named with `--trace`; repeat on the fastest settings |
| the same on the fastest settings (144) | does step 143's picture hold with speculation and the cache? | tracing costs 10% here; home die 53.8% busy; waits for the CPU's experts 7.2 ms of a 20.0 ms token (36%); gaps under 20 us 0.17 ms; other dies 14-15% busy, the cache's loads 0.24 ms per token | holds: the CPU's experts stay the largest item, launches are not one; the 176 us gap is 1.0 ms per token here |
| the 176 us gap named (145) | what happens between the home die's own experts and the next kernel? | from the runtime trace: 91% of the gap is the main thread in HIP calls, 3 `hipSetDevice` per gap: `moe_launch`'s loop over the other dies, issued before the shared expert; the control (the CPU wait) has 3% | named; the die's idle time is slack before the CPU wait, the host's time in the loop is the known cost (steps 71, 97); no change made |
| a perfect draft-length rule (146) | the person: with the same draft, what would a rule give that verifies exactly the drafts that will be accepted and skips the draft when none will? | an oracle visits the `--spec-n 5` run's steps, so it is those steps at other costs: 53.59 t/s against 44.82 (+19.6%), of which the length alone +16.9%; +29-36% on tcp-udp, zh-travel, ja-email | a bound: the limit on the poor prompts is what the confidence head knows; costs are modelled to a few percent |
| the reasoning as a moving line (147) | the person: a long reasoning gets in the way of the answer in a chat session; show it moving, or at least its last tokens | `--think-show all/line/none` (`apps/think_view.h`); default unchanged byte for byte, the other modes print the end of that output; the line stays inside the terminal's width with wide characters | kept, `chat.sh` uses `line`; a background test took the GPUs from the person's session: tests now ask first |
| a sampler as a library (148) | the person: a minimal server for their benchmark needs sampling (the model card: temperature 1.0, top-p 0.95 or 1.0); will a sampler keep "one output" checkable, with speculation too? | `src/sampler.h`: the random number is a hash of (seed, position), so a position's token does not depend on drafts; the distribution checked by chi-square, top-p against a full sort (4,800 of 4,800 draws equal); 0.9 ms per draw | kept; not yet used by a program. Next the plain loop, then the speculative one |
| the sampler in the plain loop (149) | does a sampled run stay checkable: one seed, one output on any placement, and greedy untouched? Predicted yes with `--canon` (the same logits everywhere), at ~-2% speed | `--temp`, `--top-p`, `--seed`; 18 runs: greedy has the stored hashes, seed 1 one hash per prompt on three placements and a repeat, seed 2 and top-p 1 other outputs; speed -3 to -8% in single runs with different texts | kept. `--temp` with `--spec` refused until the speculative loop samples; a `reps=2` in the matrix did nothing, the repeat was run by hand |
| the sampler in the speculative loop (150) | accept a draft if it is the token the sampler takes at that position: the same output as the plain loop? Predicted yes; and clearly fewer drafts accepted at temperature 1 | `verify()` can copy the chunk's logits to the host; 15 of 15 outputs equal the plain loop's (greedy, two seeds, top-p 1, `--spec-n 5`); held-out mean 44.76 greedy, 41.79 sampled (-6.6%) with 2.58 and 2.80 tokens per step | kept. The acceptance prediction was wrong: the loss is ~4-6 ms per verify step (copy and draws), not measured in parts; open. Not with `--remote` yet |
| the sampled step's extra time (151) | where do the ~4-6 ms go: the copy to pageable memory, the threads' start, the allocation per draw? | none of the three mainly: the copy is 0.3 ms, the allocation ~0.04 ms per draw; a draw is ~1.0 ms of arithmetic (scalar `exp` 0.63, `max_element` 0.22), 1.45 with six at once, plus ~1.2 ms to start the threads | vector `exp` and maximum (0.9 -> 0.5 ms a draw), draws in turn up to the first rejected draft: 3.8 -> 2.4 ms per step, 31 of 31 outputs unchanged, held-out sampled against greedy -6.6% -> -4.2%. The rest is ~0.5 ms per draw; left |
| a request mode (152) | can one loaded engine answer independent prompts, each as a single run would? `mark()` at position 0 and `rewind()` per request should be enough; a reset to 0 had never been run | `--requests`: a header line and the prompt's bytes on stdin, token lines on stdout (`docs/requests.md`); 9 of 9 replies equal the single runs' with each loop, greedy and sampled, in mixed order; errors keep the session | kept; nothing new in the runtime was needed. Next: the HTTP front. The expert cache is carried between requests |
| an HTTP front (153) | can the benchmark's Anthropic script run against the engine unchanged, with the format left to the model's `encoding.py`? | `server/ds_server.py`: `POST /v1/messages`, the prompt and the reply's parsing by `encoding.py`; 26 checks against a fake engine; the benchmark's script with two synthetic samples: a parsed `make_guesses` call after 42,960 tokens of reasoning in 19 min (38.5 t/s), 1 of 2 solved | kept. A stream is pings and then the whole message; one request at a time. A silent 10 minutes led to a progress line in the log. Next: the person's samples; the OpenAI endpoint if wanted |
| a cancel (154) | a client that left blocks the engine for up to 19 minutes: can the request be stopped without a second thread in the engine? | `SIGUSR1` sets a flag read between steps and prompt chunks, `end stop=cancel`; the server sees a closed connection within a second and sends it. A reply stops 0.1 s after the signal, a prompt within a chunk (10 s; 40 s before `prefill_stop`); the requests after a cancel give the single runs' replies, both loops | kept. A signal, not a stdin line: no reader thread; the rule is to send it only while a reply is awaited |
| the traces again (155) | do traces of the current code still look like step 104's? Expected yes: the greedy path was not touched since | first 14% and 10% slow: `engram fetch` 1.2 -> 13 ms per step, a cold page cache three hours after a restart. After `cat` of the model files: 49.28 and 35.05 t/s traced against 49.26 and 34.88, no span moved by more than 1.3 ms per step | `results/trace/` replaced, `compare-step104.txt` added. Check the uptime before a measurement. The two-machine traces wait for the second machine |
| the documents reorganized (156) | eight documents in the root, the README a 5,680-line notebook: what should a reader meet first? | reviewed: stale status and statements (QUICKSTART said greedy only), October's plans kept beside current ones | README becomes a front page, the notebook `docs/steps.md`; QUICKSTART updated; old plans removed; the other documents move to `docs/` one per commit. "README step N" is left as written, explained in two places |
| tool results in a conversation (157) | the person wants the server to work with the pi coding harness (first in principle, then efficiently): what does pi send that the server does not read? | read from pi's source (`packages/ai/src/api/anthropic-messages.ts`): everything is read except history blocks (`thinking`, `tool_use`, `tool_result`: refused), and pi sends a thinking block with an empty signature back as text. `encoding.py` renders all three already. A loop's second prompt = the first + the reply as written + the new turn, to the character | the blocks are read, the signature is `ds-completion`. pi then ran two small coding tasks against the model (5 requests, parallel tool calls, both right); 101 of 118 s were prompts, each request's prompt the last one plus its reply. Next: a prefix kept between requests (compared by tokens) |
| a context kept between requests (158) | 101 of pi's 118 s were prompts, each one the last prompt + its reply + a turn: can the engine go on from its context and still give the reply of an empty one? Predicted: yes, with no change to the runtime, if the comparison is by token ids | yes: 5 conversations (greedy, sampled, reasoning, across chunk borders) equal the same requests with `keep=0`, both loops; the earlier 25 checks unchanged. pi's two tasks: 118 -> 63 s, prompts 101 -> 46 s; a follow-on request's prompt 15-25 s -> 1.1-1.3 s | kept, on by default (`keep=0` is the control). All or nothing: what is left (43 of 46 s) is the ~1,500 tokens of system prompt and tools at the start of each new conversation, which needs a second saved point |
| the pi setup as a document (159) | can the person repeat the setup by hand on the second machine from the documents? | no: it was spread over a results file's header, a section of `server.md` and this session (nvm's PATH, `npm run build` for pi's model data, `< /dev/null`, `encoding.py`) | `docs/pi.md`, in the order to do it, with the failures seen and what was not tested |
| a saved point for what conversations share (160) | 43 of pi's 46 prompt seconds are the system prompt and tools at the start of each new conversation: can the engine return to their end? Predicted: yes with a second saved point, if the point is dropped whenever the positions before it are run with other tokens (the compressed caches are not copied) | yes: a second `mark` slot; the point is put where a prompt and the context part (64 tokens or more), by the second conversation. New conversations: 14.4 s -> 0.1-0.3 s of prompt, replies equal `keep=0`'s, both loops. pi's third task: its first request 0.3 s, the task 7.6 s. The test's first version failed on its own prompts ("Name a ..." twice put the point inside the user's turn) | kept. One point, set at the second conversation; a prompt that does not start with it ends it. Two machines not tested |
| a reply streamed as it is generated (161) | pi shows nothing until a reply is complete: can the stream carry it as it is made and still be the message the plain request gets? Predicted: yes for reasoning and text, with the tool block held to the end | yes: an incremental splitter in the server, the whole-reply parser kept for tool calls; 180 split cases and three model requests rebuilt from their events equal the plain messages. The first version ended every stream a second late (found by printing event times) | kept. Tool calls stay whole at the end. The stream's cost was not measured: the check's order (stream first) confounds it with the engine's own speed |
| the server's observability, as a plan (162) | pi works against the server: what would we need to see to run it for days and to debug a prompt that did not go on from the context? Reviewed, nothing built or measured | the server already has most of a metrics page's numbers; the engine computes the whole choice of context and prints only `kept=N`; `/health` does not look at the engine; `--dump` leaves out the cancelled and failed requests; `--record`'s counters are not available with `--requests` | plan item 33, four small steps, the engine's choice of context first (the only one that gives what cannot be had today). No histograms: nothing collects the metrics yet. To be reviewed by the person before any of it is built |
| a trial build against upstream llama.cpp (163) | the setup needs llama.cpp at a PR's commit: would upstream do now? Predicted from step 95's note: not as it is (type 43), but a shim in our loader should be enough | upstream is unchanged (43 is still plain fp8), and the shim is enough for the GPU runtime: three places depend on the fork, two changed in a copy (the type as a number, 20 lines decoding the Engram rows); built against upstream master, the 8 held-out outputs and `fp8pack`'s file are byte-identical. The CPU-only path and the gates were not covered | documented in `docs/llama-cpp-upstream.md`; no code changed, the pin stays (the person). A move is two small steps when wanted |
| the move to upstream llama.cpp (168) | step 163's two steps: our own Engram decoder on both paths and a size check, then the gates against upstream. Predicted: the GPU runtime the same bytes; the CPU path's numbers may move, ggml's CPU kernels have a month of upstream changes | the same bytes everywhere: against the pin and against upstream `e626db7ca`, the per-layer gate (201 rows) and the end-to-end logits on both paths equal the build before the change, and 16 of 16 held-out outputs equal the stored ones on each. The CPU path did not move (on the 5-step gate; the longer sets were not run). One prompt read 3.4% slow on the pin build and 54.9-55.0 t/s in three more runs of the same binary: a session's variation, cause not found | kept. QUICKSTART names upstream `e626db7ca`; the PR's commit stays documented for llama.cpp's own programs (`llama-logits`, the CPU baseline), which upstream still gets wrong. This machine's build stays on the pin |
| the product and the tools: the map (169) | the code that serves stands among the second implementation, tests and benchmarks: can the line be drawn without moving anything? Predicted: mostly, the directories nearly follow it | yes, with four exceptions found by reading includes, the Makefile and each file's llama.cpp calls: `hip/rt.h` includes `forward.h` (for `engram_rows` and `Taps`), `fakequant.cpp` holds both kinds, `ds-completion` without `--rt` is the reference path, `make` has one target. The serving path computes no ggml graph | documented only (the person: small steps, no refactoring). Next: Makefile targets, then the two names out of `forward.h`; the larger questions wait |
| Makefile targets for the three kinds (170) | can the build say what the map says, with `make` unchanged? Predicted: yes, three lists and three names | yes: `make product`, `make tests`, `make tools`. `make` and `make HIP=1` list the same 9 and 30 outputs as before, and are up to date on the existing tree. The product alone from nothing takes 19 s (CPU) and 82 s (GPU) against 58 and 240 s. Not expected: a GPU-side object's bytes depend on the path it is written to (the same path twice: the same bytes), so builds in two directories cannot be compared with `cmp` | kept. Binaries are compared by building to the same path, or by what they compute |
| the runtime without the reference path's header (171) | `hip/rt.h` included `src/forward.h` for two names: can they move with no change in what any program computes? Predicted: yes, a move of text | yes: `engram_rows` to `src/engram.{h,cpp}`, `Tap`/`Taps` to `src/taps.h`; `forward.h` includes both, so its users are unchanged. Both builds without warnings; the per-layer gate (201 rows) and end-to-end logits on both paths the same bytes as before, 3 held-out outputs the stored ones, the server's 58 checks pass | kept. The rule "nothing in `hip/` includes `forward.h`" now holds. The product's binary still links `forward.cpp` (the mode without `--rt`): one of the deferred questions |
| `fakequant` in two (172) | the person decided the CPU-only mode is a reference tool. The first thing in the way of a product without it: one file holds the runtime's rounding functions and the reference path's ggml ops. Predicted: a move of text, the same bytes everywhere | yes: `fakequant.{h,cpp}` has no ggml now, the ops are in `fakequant_graph.{h,cpp}`; the scale rule both halves use became an inline function in the header. The unit test bit-exact (3 x 45,312 values), the gate on both paths and the end-to-end logits the same bytes, `fp8pack`'s file the same bytes, 3 held-out outputs the stored ones | kept. The product's binary still links the reference path (the mode without `--rt`); taking it out is next and changes the command line, so it gets its own step |
| the CPU path as a program of its own (173) | the person: the CPU-only mode is a reference tool, and a program of its own, not a build option. Can `ds-completion` lose it with one source file and no change to either path's output? Predicted: yes; the binary gets smaller and stops linking ggml's graph code | half: two programs from `apps/ds_completion.cpp` (`ds-completion` with the runtime, `--rt` required; `ds-ref` without), `Options` to its own header. `ds-ref` gives the old CPU build's bytes; the product's gates, held-out outputs with and without `--spec`, and the request test's 59 checks are the same; no `Engine` symbol left (53 before), 18.5 -> 16.7 MB. Wrong: ggml is still linked, all 967 functions, because the tokenizer's `libllama.a` brings it | kept. The product now depends on nothing of the reference path. Dropping ggml from the binary would need a tokenizer that is not libllama's: not planned |
| the longer golden sets again (174) | steps 168-173 were gated on the shortest set (10 tokens, 5 steps) and on stored outputs. Do the longer sets, last run weeks ago, still give their numbers? Predicted: yes for the CPU path; for the runtime the errors against the reference could differ slightly from 2026-10-29, an early runtime at another clock | the same everywhere, the runtime too: the four CPU tables (200 to 360 rows) and the runtime's 20,000-token table equal the stored ones in every column but the time; the 20,000-token logits and top-k dump are the stored files' bytes. The prompt took 465 s, 1,684 then | the gate holds at every length it was made for. Not run with the upstream llama.cpp build: step 168's "the CPU path did not move" still rests on the short set |
| upstream llama.cpp as the only llama.cpp (175) | step 168 gated the upstream build on the shortest set and the held-out outputs, and both builds stayed documented. Does everything else hold with upstream, so that the PR's commit can leave the instructions? Predicted: yes, since the code takes only the tokenizer, the GGUF reader and ggml's CPU operations from it | yes: the unit tests, `fp8pack`'s bytes, seven per-layer tables (to 20,000 tokens on the runtime), the 20,000-token logits and top-k dump byte for byte, `ds-ref`, 16 held-out outputs, 59 request checks, the server test. One held-out run aborted in ROCm's exit after its output (step 93's abort, a second sighting) | upstream `e626db7ca` is the one pinned commit in QUICKSTART and reproduce; the PR's commit stays only as history and for `bin/llama-logits`, which left `make tests` because with upstream it gives wrong logits without an error |
| the checkout's place and the variable's name (176) | `FORK` and `~/forks/llama.cpp` are names from when llama.cpp was a pull request's commit. Rename both; predicted: the same binaries, since only a path changes | the binaries differ in bytes: llama.cpp's libraries hold their source's path. So gated by the checks instead: unit tests, six per-layer tables, `ds-ref`, 16 held-out outputs, request and server tests, all the same. And looking for the old path found a dependency step 175 had missed: the Python reference read the Engram table through the PR's `gguf-py` and failed with upstream's (`AttributeError: MXFP8`) | `LLAMA_CPP`, default `~/projects/llama.cpp` (`FORK=` still accepted); `ref/weights.py` decodes the table by its layout like the C++, checked against the Hugging Face checkpoint. Lesson: step 175's "every check" was every check of the programs; nothing ran the Python reference, so a grep for the dependency's path found what the runs could not |
| the documents after the move to upstream (177) | steps 168-176 changed what the programs are called, what they need and where llama.cpp lies. Do the front page, QUICKSTART and the program's own help say the same? Predicted: a few leftovers | eight places, among them: the README's example command ran nothing any more (no `--rt`), QUICKSTART qualified eight statements by "with `--rt`" though `ds-completion` has no other mode, one usage text served both programs and offered each the other's options, the README's map left `fakequant_graph` in the product | corrected; a usage text per program. The options QUICKSTART names and the ones the program parses are the same set. Left: the names inside old steps and results files, which describe their own time |
| the two-machine link removed (178) | the person, after a review: does the model in two halves earn its place? It gave +14% on short runs and 0 on a long one, without parallelism; it was a branch in every call of the runtime and nothing built since step 112 ran on it. Remove it in small steps, the link first. Predicted: the same bytes everywhere, since one machine never took those branches | 376 lines out, 30 in. Per-layer rows, end-to-end logits, `ds-ref`'s hash, a range against the whole model, 16 held-out outputs, the request and server tests: all the same; second-repeat mean 44.80 t/s (44.8). Seen on the way: the first runs after a boot read from storage and are 7-14% slower, and in this boot the starred clock level reads 1 at idle though level 6 is in effect, so the records label the runs wrongly | removed; the scripts filed with their results; the last commit with the code named in the documents. Next: the layer range. Lesson: a feature that every later step lists under "not done" is a cost on each of those steps, and its measurement keeps its value after the code is gone |
| the layer range removed (179) | with the link gone, the runtime's first layer and its stream in and out serve only the test written for two machines. Remove them; keep what `ds-test --layers` needs (a runtime of layers 0 .. k without a head). Predicted: the same bytes | 166 lines out, 44 in; `hip/rt_peer.cpp` gone. Three per-layer tables (all layers, 0-5, 3 and 20), end-to-end logits, `ds-ref`'s hash, a 2,731-token prompt, 16 held-out outputs, the request and server tests: all the same; second-repeat mean 44.91 t/s. The long prompt's first run on the old program was 68.8 t/s against ~85 on every later run of either: the first run after a boot, not the change | removed. In the code nothing is left of two machines. Lessons: after a boot the first pass is not a measurement (it would have shown a 25% gain here), and fans and clock are set before any GPU program (then the clock's reading was right again; one case, not a proof) |
| a last read (180) | what did the two removal steps leave in the code and the current documents? Expected little: the documents moved with the code | one unused parameter (`verify()`'s `head`) and two passages in the present tense; held-out outputs the stored bytes, 44.88 t/s | removed and corrected; the removal is done in three commits as planned. Open from it: the longer golden sets, sessions and sampling on the new build |
| the gates not run since the removal (181) | sessions, sampling and the longer golden sets on the build after steps 178-180. Predicted: all the stored bytes (the removed code was not on these paths) | all the same: 6 sessions and 10 fresh runs, 49 sampling runs by hash, 960 CPU rows, the 20,000-token set per layer and end to end; 3 h 04 min, about 2 h of it 52 loads of the model; one false alarm from a comparison helper written for the step | the removal is closed. The cost and the hand-written comparisons are the next subject: the testing process (PLAN item 35) |
| the documents and comments against the tree (182) | the person: after the clean-ups, is everything written still true? Expected: little, since steps 177 and 180 had read the documents | two checks by program clean; four independent readings found ~70 stale statements, none from the two-machine removal: numbers stated in several places that drifted apart, text a later step overtook, comments that moved away from their code, and one dead line in the Makefile (`FORK`) | corrected where it is text; the compiled code is the same (disassembly), so no GPU run. Eight kinds of findings that change code are listed for steps of their own. A reading by someone who did not write the text finds what the writer's own reading (177, 180) did not |
| a request header that was not understood (183) | step 182's reading: a bad field after `bytes=` is answered without reading the prompt. Does the engine then read the prompt as a header? Predicted yes | yes (`error bad field foo=1`, then `error unknown request ...; closing` for the prompt's text); `bytes=five` likewise, as a length of 0 | any header not understood closes the engine, one rule in one place; eight header cases in the request test, each on a small engine of its own (~9 s to load: an engine without experts on GPUs is a cheap way to test the protocol, of use for the testing process) |
| the testing written down (184) | the person: before changing the testing, describe it: terms, what each test needs, how long it takes, what it tests | `docs/testing.md`: 27 tests in four groups and the speed measurements; 9 of them give a verdict themselves; the comparison with the reference on the small set is under a minute, the 4 hours are loads of the product; the golden sets are not in git | the page is the base for item 35. Describing before changing found three things the plan's first draft (step 181) did not have: `ds-test` has no verdict, the reference data is not in git, and the short tests are already fast |
| verdicts and localizers (185) | the person: some tests give pass or fail, others say which layer was wrong. Which is which, and are they used that way? | section 3.6 of `docs/testing.md`: each test by what it gives, and the ladder from a failed verdict to its cause. Localizers are run as gates (the per-layer tables every step); some verdicts have no localizer (a hash), some localizers no verdict (the draft) | a rule for item 35: tiers run verdicts, a localizer runs when its verdict fails |
| the runs decided; `check.py unit` (186) | the person: simplicity, iteration speed, and no choosing of tests per change. Can four kinds of run do: unit, default, complete, localizers? And tokens per second on its own | yes as a plan (PLAN "The testing process"); `unit` built: five checks, one verdict, 30 s, no model files, after `test-sampler` went from 80 s to 19 s and the rounding test's data into git; a negative control fails as it should | `default` next. A fixed list per run replaces the tiers "by what changed" of step 181's draft: fewer decisions is worth more than the minutes a selection would save |
| `default`, the logits half (187) | can the arithmetic be checked after every change in about a minute, from what is in git? Predicted yes: `ds-test` starts in seconds | five end-to-end runs (runtime at 12, 202, 1,102 tokens; CPU path at 12, 202) in 75 s, each file's sha256 against a stored one; the golden sets cut to tokens and logits are 9.5 MB in git. A control (one eps changed) fails the three runtime checks while every greedy token stays the same | kept. The control is the case for checking logits and not only outputs: a real numeric change that no output comparison on that set would have seen |
| `default`, the outputs half (188) | can the product's whole loop (chunks, speculation, cache, sampling, a kept context, a session) be checked in one load? Budget: 5-10 minutes for all of `default` | yes: one engine and 12 requests in 204 s, a fresh session in 21 s; `default` is 13 checks in ~5.5 min. The control changes 7 of 8 greedy replies and leaves one. And the 140 s "load" is 13 s of load plus 105 s of registering expert tensors for the cache, waited for even at the exit of a run that loaded nothing | `default` is done. The registration is the next thing to look at: it is two thirds of `speed`'s time and two minutes at the end of every chat session. Timing a test in parts found what a month of calling it "the load" had hidden |
| the registration (189) | what does registering the expert tensors cost, can it be made faster, who must wait for it? Guess: threads would help (the faults are per page) | no: 1, 4 and 16 threads give the same 2.1-2.2 GB/s, the flags change nothing, all of the time is in the kernel; mapping the pages first gives 2.9. Constant within a boot (115.4-116.3 s over 130 runs), different between boots (139, 119): the "growth" of step 181 was a boot | a process that ends first stops the registration (a chat session: 126 -> 21 s). The rest is a choice of how much to register and when, put to the person. The guess about threads was wrong, and cost ten minutes to find out |
| `speed` and `complete` (190) | the person: leave the registration and the measurement as they are, build the split first, improve each run after. Can the two remaining runs be built from today's measurements with a verdict each? | `speed`: 36 min, the mean against a baseline with a 2% band, outputs and clock checked; baseline 44.88 t/s. `complete`: the list is built and each new part tried on its own; the whole run stopped by the person, for a night. Progress lines added after the person found the speed run silent | the four runs exist. Structure first and tuning after kept this step small: no decision about the cache or the baseline was needed to finish the split. My storage-read limit failed a good 36-minute measurement; the kept records saved the rerun |
| the last expected hash (191) | before a hash is stored as expected, what does the file say against the reference? | the CPU path's logits at 1,102 tokens: 4 of 5 argmaxes (the runtime: 5 of 5); the one that differs is a near-tie of the reference (0.08 between its two best logits), KL at the runtime's level, on a bf16 golden set | stored, as "what the path computes today", with the observation written down and an fp32 set of that length named as what would decide it. Looking before storing is the whole point of `--store` being a separate act |
| removing the CPU reference path, 1 (192) | the person: do we need the CPU reference path at all? No: the runtime is checked against the reference directly. What would be left untested once it goes? | the rounding test called only the path's graph ops; it now calls the runtime's host functions. A control with a wrong tie rule passed the fp8 comparison: the data held no e4m3 tie | test retargeted, two rows of ties added from the reference. A control is for the test as much as for the code: the hole was in data that had been called complete in its own docstring |
| removing the CPU reference path, 2 (193) | can the program `ds-ref` and the path's checks go without the product's outputs moving? | yes: `default` passes (11 checks, 301 s for 13 in 326 s); the long prompt's record hash is the stored one. The program's source lost its 15 conditional sections and what only served them | `ds-ref` removed; the last commit with it named where its speed is quoted. A leftover `else` from the scripted edit was caught by the build |
| removing the CPU reference path, 3 (194) | do the path's sources and `ds-test`'s CPU mode go without the runtime's test or the product moving? | yes: `default` passes; the runtime's per-layer table is equal line for line to the old program's; the CPU expert benchmark still runs with its own copy of the one graph op it used | removed: one implementation, checked against the official reference. An edit script that stopped at its own check was followed in the same command by the deletion it was meant to precede: nothing lost, but a deletion should not be chained after a step that can fail |
| the directories, 1 (195) | the person: the source directories should say what a file is for. First: can every test and its data live under `tests/`? | yes, a pure move: three tests came from `server/` and `results/`, the data went to `tests/data/`; `default` passes | done; next `hip/` into `src/`, then `bench/` to `tools/`. Old steps keep old paths |
| the directories, 2 (196) | with one implementation left, does the split of `src/` and `hip/` still say anything but the compiler? | no. 18 files moved, no names met; the Makefile already listed which objects need ROCm; `default` passes | merged into `src/` (34 files, flat). My path replacement also hit ROCm's `<hip/hip_runtime.h>`: caught by the build |
| the directories, 3 (197) | the last move: do the tools have one place? | `bench/` renamed `tools/`, `ds_inspect` joins it; `apps/` is the product's two programs; `default` passes | the tree now follows the three groups the Makefile and README already used: product (`src/`, `apps/`, `server/`), tests, tools |
| `complete`, the first whole run (198) | do the checks never run whole work, and how long is the run? ~4 h expected | 16 of 18 pass in 6 h 43 min; no output differs; two crashes in the ROCm runtime: the exit abort (hashes all right) and a new segfault at a loader thread's first allocation, 0x363 bytes apart in libhsa; speed by hand 44.81 vs 44.88; registration 285 s per start in this boot against 116-139 | the new checks are right as written; the two crashes may be one (concurrent allocation from the loader threads: to test); the registration decides the run's length, so it is next; the speed check should judge the second repeat when a first-repeat run fails |
| the slow registration (199) | 285 s per start in one boot, 116 in another: the machine or the engine, and what state? | the bare probe is 2.5x slower too; half the time nothing is on a CPU (it waits for the GPU's page-table queue); dropping the files from the page cache and reading them back with `cat` gives 1.0 -> 4.2 GB/s on a shard and 285 -> 75 s for the whole model | the cache's layout decides the rate: filled by the engine's page faults it is slow, by a sequential read fast, and it stays as filled for the boot; the fix needs no root and no engine change (drop + `cat`, 3 min); to decide: who runs it |
| the load, studied (200) | where is a start's time, and what does the machine allow? | 12.9 s of load (experts 7.0 s at 18.5 GB/s, dense weights and draft 4.7 s for 8.7 GB), then 75-285 s of registration that the cache waits for, 4.5 s of exit; the bus allows 27 GB/s: ~5 s for everything; huge pages register at 9.7 GB/s | generating, full speed and an adapting cache need different things, and the load does them in sequence; proposed: cache loads at once by the copying path, upload at the bus rate, registration short; the person decides |
| the registration and the stalls (201) | why minutes for a registration, and why did step 86's rule help? Thought: huge pages or the page cache for the first; the copy on the bus for the second | the registration is the GPUs' page tables, per die, 8 bytes per 4 KiB page (330-540 MB per die); HIP locks once per device (2.5-3.4x one call for four dies), the layout is 3.4x; one die alone 27-170 GB/s. Loads into die 0: its kernels 2.2x while a copy is in flight, in hold-ups every ~93 us; not the unpack kernel, the stream or the source memory; a benchmark of plain kernels shows only a per-launch tax shared per card (the 6% from die 1) | nothing built. The copy on the bus explains the small part only; the 93 us needs the driver's trace. To decide: pinned-only loads measured; the registration below HIP for dies 1-3; die 1 last for loads. Two readings of mine on the way were wrong (a copy stopped by a registration; a second stream slowing the die) and were caught by a control and a repeat: `docs/registration-and-stalls.md` |
| the kernel's side (202) | with the driver visible: where is the registration's time, and what recurs every 93 us during a copy to die 0? Expected: an interrupt or a driver event per chunk of the copy | the registration is the SVM path, page by page, its page tables written by 854,000 jobs on the copy engine's queue (one per 75 us); during generation the host shows nothing: no driver function above 0.01%, no interrupt inside a held-up kernel, one copy-engine interrupt per copy; smaller copy pieces change nothing | the expectation was wrong: the hold-up is inside the card and nothing on the host marks it. The registration's cost is its count of page-table jobs, which the layout and HIP's four calls multiply. Step 86's rule stays |
| pinned-only loads, the reserve, huge pages (203) | what do loads without registration cost, what is the cards' freed memory worth, and does registration work on huge pages? Expected: pinned loads cost most where the CPU's experts are busiest (the long prompt); 96 more slots under 1%; huge pages ~30 s through HIP, ~10 s below it | pinned: -6.6% on the held-out prompts, all of it in the verify steps, and nothing on the long prompt; 200 loads/s worse (-11.1%); no loads before the registration ends: -34.2%. The reserve at 0.3 GB: +0.2% / -0.3%. Huge pages: registered at 7.8-8.6 GB/s through HIP, 11.3-13.3 below it (22-37 s for 289 GB), page tables 0-2 MB per die for 6 GiB against 11-13 | two expectations wrong: the long prompt (so the cost is not simply the copy against the CPU's kernel: the mechanism is open, and is the next question), and 10 s below HIP (the DMA mapping stays per 4 KiB). Loads before the registration ends are worth 42% to a short run. Huge pages do what was hoped for the registration's time and the cards' memory; reserving 474 GiB is untried |
| the page cache prepared before the checks (204) | can `check.py` make sure no start waits 285 s for the registration, by a probe of a few seconds and a second read of what is slow? Predicted: yes; a second read gives a shard the best rate (step 199: 1.0 -> 4.2 GB/s) | the probe takes 6 s and is within 25% of the engine (46 s against 37.8 s); a read right after a boot registers at 6-7.6 GB/s, faster than anything stored; a second read gave 3.1 and 4.1 GB/s, and took a shard that had 6.2 down to 3.1 | the prediction was half wrong: a second read helps a shard at 1 GB/s and harms one at 6. Step 199 had one state before and one after, and I read "a sequential read gives 4.2" where it was "a second read gives 3-4, a first one after a boot 6+". The first rule compared shards with the boot's best and acted on the probe's own scatter (6.2 against 6.5): a threshold has to stand clear of the instrument's noise and of what the action can reach. The slow state itself was not reproduced: the rule's threshold rests on step 199's numbers |
| checks as cases on one engine (205) | can a matrix of processes become requests to one engine without losing what it checks, and can adding a check be one line? Predicted: yes for what a request can carry; the replies equal the single runs' (with `--canon` a reply does not depend on the engine's history; the requests test has shown it on three prompts) | the eight held-out prompts sampled: eight hashes equal to the eight single runs' records, 2 min 14 s where the matrix took 41-84 min; a killed engine costs one case, a changed id is named with its position | as predicted. What is given up is named, not hidden: five of eight prompts no longer have a sampled run in a process of their own. The check was shown to fail before it was trusted (a changed id, a killed engine); the first try of that killed its own shell, since `pkill -f` matched the command line that held the pattern: the check went on and gave the result anyway |
| the outputs check's requests as cases (206) | can the product's outputs in `default` (twelve requests on an engine of their own) be cases of the same table, without a second kind of machinery? Predicted: yes, with references other than a single run's record (the greedy reference, another reply of the run) and conditions on the reply's fields; `default` no faster (the same one start), `complete` one start less | 20 of 20 cases pass against the ids the old check stored, 3 min 13 s; `default` 256 s (259 before); three changed ids fail three cases, each naming its token | kept; `tests/outputs_check.py` is the one fresh session now. Next the two 3-prompt sampling matrices, with new configurations |
| the 3-prompt sampling matrices as cases (207) | do 33 processes of two matrices reduce to requests on a few engines, one per setting a request cannot carry? Predicted: yes, five engines (one already running); every reply the matrix record's; ~10 min in place of 53 | 47 of 47 cases, 11 min 20 s for all five engines; 27 new replies stored, each the hash of its matrix record; the two runs kept as processes pass (82 s, 28 s); `complete`'s waiting starts 53 -> 38 | as predicted. Two runs stay processes for the command line's sampling flags, which no request passes through. Next the ten single runs of the sessions check |
| the sessions' single runs as cases (208) | are the ten `-f` runs (a session's reply k from the conversation before it as one prompt) requests like the others? Predicted: yes, with a check of the reply's bytes against the session's stored file; ~2 min on the running engine in place of 24 | ten of ten byte for byte, 3 min 4 s alone; 57 of 57 cases in 13 min 7 s; waiting starts 38 -> 28 | as predicted, after a mistake of mine that served as the control: the first try sent the file without BOS (the command line adds it), nine of ten replies differed and were refused. The tenth (12 tokens) passed without BOS: a short reply is a weak check, and is kept only beside the longer one of the same conversation |
| the request test on the shared library (209) | should the request test become cases too? Predicted: no: it is one scenario where the order is the check; it should only stop carrying its own copies of the paths, the rendering and the hash | 28 lines out, 6 in; 67 of 67 checks in both modes, as in the stored run | kept as a program of its own on `tests/engine.py`. The second part of the round is done but for one whole run of `complete` |
| `complete` whole after the round's second part (210) | does everything still pass together, and how long is it now? Predicted: passes; "roughly 4 hours or less", since 41 of 69 waiting starts are gone: no number, and too high by a factor of three | all checks passed, exit code 0; 4,320 s = 72 min. `speed` 980 s where step 190 had 2,138: a start's load 45.9-48.1 s in this boot. Mean 44.84 t/s against 44.88 | the round's step 2 is closed. The 72 min is for a boot with the model read once; `speed` is now the largest part with fresh processes (16 of the 28 waiting starts) |
| prompt processing against generation (211) | how much faster is a prompt token than a generated one, and what limits it? Expected from timing.md: 93 / 63 t/s, the CPU slightly the slower side in fast numerics | 96-104 fast, 68-81 `--canon`, 22-23 plain generation: 3-5 times. The host computes CPU experts 86-94% of the wall time; die 0 waits 31% / 47%; dies 1-3 nearly idle; the cache moves the GPU share 60 -> 62% during a prompt. A model of swaps between chunks: 37% -> 13-15% of pairs on the CPU | plan item 37: traces of a chunk first, then the cache between chunks, then die 0's work. Not the in-chunk streaming of step 44 again |
| traces of a prompt chunk (212) | what does a chunk look like in time: is the host ever idle, how busy are the dies? I had written that `--trace` leaves the prompt out: wrong, die 0's groups and the dies' spans were there, without the CPU, the halves' names or the clock anchor. Expected the dies ~10% busy from 18 us per pair | the host computes CPU experts 87-96% of a chunk, issues fronts 3-9%, never waits for a GPU; die 0 waits for the CPU 28-58% of a chunk (`--canon`); a die's pair costs 40-54 us with its copy in (`--canon`), 49-68 fast, so the dies are 10-12% / 16-20% busy; chunks of one prompt run at 55-82 t/s with their pairs on the CPU. A trace without `--canon` repeated the last chunk's CPU phases on every generated token: fixed | the picture step A needs. The per-pair cost on a die goes into its estimate at the measured value |
| no CPU work at all (213; the person's experiment) | what is prompt processing worth if the CPU's experts vanish? Expected from the traces: die 0's 7-8 ms per token becomes the wall, ~125-140 t/s | 15 layers, all experts on GPUs: 300 / 343 t/s against 196 / 253 (x1.53 / x1.36), 112 / 129 scaled to 40 layers: below my figure, because die 0's own experts slow its dense stream (shared expert group 2.10 s against 0.34 with none there). Dies 1-3 only, 13 layers: 480 fast (156 scaled), 321 `--canon` (three dies too few). Step 211's "slow canonical shared expert" was this contention | the expert side alone is bounded at ~110-130 t/s; die 0's dense work (~6 ms per token, ~166 t/s) is the wall after it. The GPU side comes next |
| another layout for the prompt (214; the person's idea) | layers loaded over the bus while others compute: with or without expert parallelism, dies alone or in pairs? Estimated first: the window with expert parallelism ~156 / 110 t/s, the dies one by one ~260 if four dies do not disturb each other and loads can be afforded, pairs ~157. Expected a load beside a computing die to cost its sibling ~6% and the die itself much more (step 201) | four dies at once: 828-836 t/s each on three layers, as alone; uploads beside a computing die: ~1% of its prompt (2.5% in flight to the sibling, 5% to itself), upload rates unchanged (8.7 GB/s a die, 27 four); four layers fit on a die. Step 201's stalls were of generation's small kernels and do not carry over | the dies one by one, loading while they compute: ~250 t/s of compute, the bus's 11-14 s the floor. Pairs dropped. First code: the prompt layer by layer |
| the prompt layer by layer (215) | can the engine run every token through layer L before L + 1 and give the same bytes? What must a token carry across layers? Predicted: the residual stream and pre-mix; found by reading: also an index source's selection and the candidate blocks; the engram rows per layer; the draft's hiddens of the last chunk. Predicted cost: ~6% from the stream's copies | the same bytes in both numerics at 1,989, 6,106 and 30,504 tokens, at chunk sizes 1-512, with the draft, and through the default checks, the sessions and the request test on this path. 1.3-2.7% slower `--canon`, 3.5-10% fast. Two bugs of mine found by the tests: `--no-overlap` reset the stream's buffer between a front and its back; a stopped prompt left the layers at different positions (no test showed it; found by reading why one check failed) | kept behind `--prefill-layers`, the default unchanged. A stopped prompt returns to its start. Next: a layer's experts whole on the GPUs while it runs |
| a layer's experts loaded before it runs (216) | with the prompt layer by layer, does loading each layer's missing experts pay? Predicted (213-214): 110-130 t/s, die 0's dense work the next limit; the loads ~1-5% of a computing die; 289 GB over the bus at worst | 97-99 t/s `--canon` (from 69-80), 120 fast (from 94-106), the `--canon` bytes unchanged to 30,504 tokens. 195 GB loaded (the missing 8,837 experts and the 768 borrowed), the host waiting 0.3 s for them at 2,000 tokens and up; 9.1 s at 364 tokens, where the prompt takes 13 s against 4.8. Die 0's groups cover 91-93% of the prompt. A false alarm from my own script: a shell function's `n` overwrote the loop's, and five equal outputs were printed as different (the same slip as in step 215's run) | kept behind `--prefill-load`. Open: with the cache; a length threshold; the dense work off die 0 |
| traces of the prompt with the loads (217) | where is a layer's time now, and do the loads show beside the layers? | traces of both numerics beside step 212's (kept). Per layer 0.45 s `--canon` at 1,989 tokens; eight layers take 0.64-0.83 s: the index sources, where the indexer (and in four the compressor) do their work token by token and the host issues launches for 0.32-0.74 s. A die's loads are in flight 47-60% of the prompt, 3.1-3.6 ms each. Two wrong guesses of mine for the slow layers before the groups were read per layer (the engram fetch: 0.17 s in all; every layer with a compressor: that is all of them from 2 on) | the trace reader reads both forms. The per-token compressor and indexer (plan item 37 B) now cost a visible share |
| a page on the prompt (218) | three paths now process a prompt and their description is spread over steps 37-45 and 211-217: one page for how it works today? | `docs/prefill.md`: the task, the three paths, where the time goes, how to look, what is open. No code, no measurement | kept current with the code: a change to the prompt's paths updates it |
| die 0's experts out of the prompt (219) | with `--prefill-load` die 0 is the limit and also runs 1,228 experts: load those onto dies 1-3 for the prompt? Predicted: +10-15% (the shared expert was 3.6 s of 21.6, slowed by die 0's experts) | the prediction failed: `--canon` 4% slower, die 0's wait for the other dies up from 3.8 to 7.0 s. The trace showed why: with `--canon` a unit's copy back was queued behind the next unit's experts on the die's stream. A second stream for the copy fixed that and slowed the loads (3-7 s of waiting at 1,989 tokens, also where the stream is never used); holding the next unit's launch until the copy is issued did not. `--canon` 119 t/s at 1,989 tokens and 130 at 6,106 (97-99 before), fast 119 and 131 (120) | kept, moved is the default (`DS_PREFILL_HOME_EXPERTS=1`: as before). A full verification passing says nothing about speed: the timing of the same runs has to be read against the last build's. A check of an explanation (the on/off switch) before the next fix |
| die 0 in the prompt, by kernel (220) | with the CPU out of the prompt, where are die 0's 8.2 ms per token: kernels, launches or the unit's size? No prediction written down beforehand; I expected the attention core to lead | the unit's size is worth 5% over a factor of 8. By kernel (`rocprofv3`): the fp8 matrix products 2.46 ms, the attention core 2.11, the indexer's scores and top-k 0.69, ~105 small launches per token 1.0, idle between launches ~1.4. Skipping die 0's empty expert launches: nothing (130.5-130.7 against 130.3-130.4) | the indexer and compressor batched over a unit first (launch-bound, up to 2.5-3 ms), then the matrix kernel against the die's limits, the attention core last. A stream's device time under the profiler is not work when two streams share a die |
| the indexer for a unit at once (221) | step 220 read the per-token indexer as bound by launches: do a unit's queries in a few launches give that back? Predicted: most of the indexer's 1.17 ms per token (the device time of its small kernels and the idle time between them) | 1.17 -> 0.41 ms per token; `--canon` and fast 145 t/s at 6,106 tokens (130), 126 at 1,989 (119), 128 at 30,504 (118). Every selection equal to the one-query kernels' (`DS_IDX_CHECK`, 0 of 167,794 differ at 30,504 tokens), outputs the reference bytes | kept; the prediction held. The check compares what the change produces (the selections), not only the generated bytes |
| the compressor for a unit at once (222) | the same for the compressor's per-token copies and per-group kernels? Predicted: most of its 0.41 ms per token | 0.41 -> 0.28 ms per token, +2% at every length (147.4 t/s at 6,106 tokens, 128.7 at 1,989, 130.1 at 30,504). Every unit equal to the tokens one by one (`DS_CMP_CHECK`, 0 of 61,563 groups' units differ at 30,504 tokens; units of 3-100 tokens too) | kept. The prediction was too high: I had counted the group's projections as per-token work, and they already ran 8 tokens per launch. Next: confirm with the profiler where the 8-input projection kernel's launches are before widening it |
| the idle time on die 0's main stream (223) | is the idle time in front of the mixing's projection and the attention core a property of those launches? Guessed (222): the 8-input projection kernel's many launches | no. In isolation a slice has no gap (`bench-slices`). The mixing's 0.54 ms per token is 911 gaps of 3.3 ms, one per unit and layer: the residual stream's copies from and to host memory (0.50 ms per token, 7%). The attention core's 0.38 is the profiler's: it vanishes when die 0's second stream has no kernels, and `--profile` has no room for it | next: the copies. Two mistakes of reading: an average of gaps taken for a per-launch cost (the median was 0), and a profiled run's idle time taken for the engine's |
| the stream's copies beside the compute (224) | the residual stream's copies from and to host memory hold die 0's main stream 3.3 ms per unit and layer (223): on a stream of their own, through device stages? Step 223's figure allowed up to 0.50 ms per token (7%); open was what one more stream on die 0 costs (219) | +6% at 6,106 tokens in both numerics (156.5 t/s `--canon`, 157.1 fast), +5.5% at 30,504 (137.3), +1% at 1,989 (130.0), where the host now waits 1.65 s for the loads instead of 1.0. Nothing on `--prefill-layers` without loads. The same outputs everywhere | kept. Moving only the two large copies gave nothing: a 4 KB copy on the main stream held it as long, so the gap was not transfer time. The attention core's idle time under the profiler (223: "the profiler's") went away too, with the launches it was blamed on still there. Next: the fp8 matrix kernel, the attention core; the loads at 2,000 tokens |
| the speed table and its page (225) | the prompt's speed had no check and no history in one place: measure it in `check.py speed` and keep every run in a table? | `check.py speed` runs two long prompts with `--prefill-load` after the held-out ones (5 min more), each against a baseline; every prompt's second repeat goes to `results/speed/history.tsv`; `scripts/speed_page.py` makes the page. First run: generation 44.80 t/s (baseline 44.88), the prompt 129.75 and 156.46 | kept. The two columns come from different settings until `--prefill-load` runs with the cache |
| the many-input fp8 kernel on step 104's layout (226) | the fp8 matrix products are 2.5 of 6.4 ms per prompt token: what does the kernel do at 256 inputs against the die's limit? Measured first, no prediction | the first table had it: on the largest matrices the many-input kernel (tuned in step 40 at clock level 2) was slower than 8-input slices of step 104's layout (4,058 against 2,883 us). A many-input kernel on that layout (32 physical lanes, 2 rows, tiles of 8): 1.4-1.6x on every 64-lane matrix, the same bits. 177.0 t/s at 6,106 tokens (156.6), 153.2 at 30,504 (137.3), 132.3 at 1,989 (129.9: the loads) | kept. A tuned choice has a date and a clock: rerun the benchmark that chose it before working around it. Next: the attention core, the query's second matrix, the loads at 2,000 tokens |
| the attention core: tokens per launch, a second partial kernel (227) | the core is 2.1 of 5.65 ms per prompt token at 0.8 G multiply-adds per ms: where is its time? Measured first; then guessed: the score pass's two shared-memory loads per multiply-add | the score pass is the larger part (about 270 of 464 us per 8 tokens). A kernel with a key against 8 heads per thread was slower and gave other bits. Slower because a launch of 8 tokens does not fill the die, which holds for the old kernel too (464 -> 391 us at 64 per launch); other bits because the compiler fuses the new loop's multiply-add and not the old one's. With 64 per launch and contraction off: 340 us, the same bytes. 194.8 t/s at 6,106 tokens (175.5 with 8 per launch), 168.0 at 30,504 (153.2), 132.5 at 1,989 (the loads) | kept: 64 tokens per launch, the second kernel from 17 per launch (generation keeps the first). The guess was half right and the larger gain was not in it. A benchmark with zeros and one key had hidden the memory side. Open: the 8-per-launch control is 1% under step 226's number |
| the attention core's weighted sum (228) | the second kernel reads a chunk's keys once per 8 heads, two dims per thread: fewer, larger loads? Swept, no prediction | 4 dims per thread and 16 heads per pass: 341 -> 264 us per 8 tokens, the same bytes; beyond that the accumulators do not fit (8 x 16: 338). 202.7 t/s at 6,106 tokens (194.8), 176.1 at 30,504 (168.0), 134 at 1,989 | kept. The first kernel's weighted sum turned out fused where its score loop is not: both forms are written out in the second kernel now. Next: the fp8 products (the query's second matrix), the scores, the wait for the dies' experts |
| the query's second matrix (229) | the largest fp8 call (2.2 ms per unit and layer, rows of 8 lanes): is its instance still the best at today's clock (226's lesson), and what bounds it? | still the best of 23. No part dominates: weight loads 29%, dot products 33%, shared-memory reads 12%. A swapped grid made every other matrix 3-11% faster in the benchmark and the prompt 0.2% faster in the engine: the benchmark calls a matrix back to back and starts warm | nothing kept. A benchmark of one matrix back to back measures the kernel's work, not its memory order. The traces again: dies 1-3 are busy 60-64% of a 6,106-token prompt, so the limit is moving to them. Next: what an expert unit costs on the dies |
| `--prefill-load` with the cache (230) | the fastest prompt path and the fastest generation exclude each other: can the cache lend the slots, and what state does it start generation in? | it lends its 768 least used; the prompt's speed is the plain loop's (201 and 141 t/s against 111 and 70 chunk by chunk), the same bytes. Generation after it: 36.7 against 39.8 t/s, 33.4 against 34.1; without the draft 7.5% slower. Filling the slots with the prompt's most used and counting only its last 256 tokens took back 1 and 3.5 t/s | kept. The cache that followed the prompt has made its swaps before generation; here they run during it. Next: the swaps during the prompt, layer by layer |
| the cache's swaps during the prompt (231) | generation after `--prefill-load` starts with the cache unadapted: can it swap between the prompt's layers, and does that close the gap? | 2,750 swaps in a long prompt, the CPU's uses in generation equal to chunk by chunk, and still 4% behind. The traces: after a prompt loaded through a second (pinned) loader the cache's loads stall the dies' expert spans (54 over 1 ms of 8,000, none chunk by chunk). The prompt's loads through the cache's loader, urgent: no stalls, 38.9 against 39.8 t/s (36.7 before), and the 1,989-token prompt 162 t/s instead of 141 | kept. An equal state and a slower run: look at the spans, not the counts. The direct loads are worth 15% on a short prompt. Next: them for the plain loop |
| a least prompt length for `--prefill-load` (232) | the chat and server scripts ran the prompt chunk by chunk (111 t/s where 201 is there): can they take `--prefill-load`, when its loads cost the same for any prompt? I had "slower below roughly 1,000 tokens" from one 364-token run | the loads are a floor of 11.2 s (87 tokens: 11.2 s against 1.5); the paths cross at ~720 tokens. A least length of 700 in the engine (`--prefill-load-min`); the scripts have the option: a 16-token chat prompt 0.5 s, a 6,109-token request 201 t/s | kept. The person first chose to ignore short prompts; the 11 s floor on every chat turn was the reason to measure it and to put the choice in the engine and not in the scripts. A cancelled long prompt now keeps nothing |
| the prompt against the GPU clock (233; the person's measurement) | how sensitive is the prompt with `--prefill-load` to the clock level (2 / 6 / 8)? No prediction written down | 6,106 tokens: 170 / 203 / 205 t/s, so +19% for +34% of clock up to level 6 and +1% for +7.6% above it. 1,989 tokens: flat without the cache (130-134, it waits for its loads), 145 / 162 / 163 with it | nothing to change: level 6 stays. Above it the prompt is bounded by something the clock does not move, as generation is; not looked into. One run per cell |
| the documents after the prompt round (234) | 23 steps changed the prompt's path: do the front page, QUICKSTART, the plan and the baselines still say what is true? | six documents described the chunk path as the only or the best one; plan item 37 was "planned"; the speed check's prompt baseline was step 224's, 24% under today's. The code and the results index were in order | corrected. A baseline that is only replaced by `--store` falls behind when every step is faster: the check said so at each run and nobody acted on it |
| the paths of reproduce.md (235) | ~30 paths in the index do not exist as written: are they mistakes? | mostly not: a row has its commit's commands, and three later moves are explained in rows below the ones they concern. Two statements about today were wrong (`tests/fq/`, the switches' files under `hip/`) | the reading rule moved to the table's head, six rows name a moved file's place now, the two statements corrected; the old commands left as run |
| the environment's switches read in one way (236) | a round of small readability changes, one per pull request: what is a first one that changes no behaviour? | `getenv` in four spellings at 21 places -> `env_has` and `env_int` in `src/env.h`; two Makefile rules were missing a header they compile | kept. The person's rule for the round: small changes, also ones that are not the most important; a branch and one commit each, reviewed before the next |
| the cache's ranking in one function (237) | the second small change: what repeats in the code of steps 230-231? | the policy's two sorted lists were built twice, in `rebalance()` and in `step_layer()`: one `rank(n, cand, res)` now | kept; `lend()`'s order differs by a tie-break and stays its own |
| the prompt's choice of path, in named parts (238) | the third small change: which condition takes the longest to read? | `prefill`'s choice between chunks and layers: five conditions in one expression, one a negated conjunction -> three named values and a comment in their order | kept. The first pull request opened from the session |
| the expert table's entry by name (239) | the fourth small change: which detail is written out at every use? | the table's packing of die and slot (`>> 16`, `& 0xFFFF`, `<< 16 \|`) at 17 places -> `table_entry`, `entry_die`, `entry_slot` in `src/kernels.h`, host and kernel | kept |
| the table's "on the CPU" by name (240) | the fifth small change, from the review of the fourth (the person: would two 16-bit fields be better?): what else knows how an entry is stored? | the value -1 and its tests (`>= 0`, `< 0`) at 17 places -> `kOnCpu`, `on_die(entry)` | kept. The storage is now five lines of `src/kernels.h`; two 16-bit fields would read better and cost nothing, as a later step |
| the prompt's chunk size in one place (241) | the sixth small change: which expression is repeated as it stands? | `std::clamp(opt.prefill_chunk, 1, kChunk)` four times in `src/rt.cpp` -> `Runtime::chunk_tokens()` | kept. The two 16-bit fields of step 240 are dropped (the person: the names are enough) |
| the time since a point, in one header (242) | the seventh small change: what do the main file and the loader spell out that the runtime has a name for? | elapsed time: `std::chrono::duration<double>(Clock::now() - t).count()` eight times beside the runtime's `ms_since` -> `src/clock.h` with `Clock`, `ms_since`, `s_since` | kept; the tools keep their own |
| a swap's two halves, each in one function (243) | the eighth small change: step 237 joined the ranking of `step()` and `step_layer()`; what else do the two share? | the start of a swap (five lines) and the upload of the table followed by the loads (nine), word for word -> `begin_swap`, `start_loads` | kept. The rule about the order (table first, then the slot) was a comment in one copy only; it is on the function now |
| the scripts' settings in one file (244) | the ninth small change: where did step 232 have to change two files in the same way? | the chat and the server scripts each wrote out the model paths and the fastest settings -> `scripts/fastest.sh`, sourced by both | kept. Both run: a chat turn and a server request. Stopping the test server: a script started with `&` from a non-interactive shell ignores SIGINT; the server's own process takes it |
| the start of a prompt's load in one function (245) | the tenth small change: where is step 231's choice of loader made? | twice, in `load_submit` and in `load_end`, with the slot's tag and count beside it -> `Runtime::load_start` | kept |
| the home die by name (246) | the eleventh small change: which question is asked in two spellings? | "is this the home die?" as `d.dev == opt.gpu` or `d.dev == home` at seven places, and a loop for "is there another die?" twice -> `is_home`, `has_other_dies` | kept. The checks now include the runs without a cache from the start (step 245's lesson) |
| a time on the trace's scale, in one function (247) | the twelfth small change: what does the trace code spell out at every use? | microseconds since the trace began, six times in three files (the draft reaching into the runtime for the epoch) -> `Runtime::trace_us` | kept. A first version also took a span's duration as a difference of two such times: put back, it would have changed the last digits of a trace. The check here is a trace that the reader script still reads |
| the clock by its one name (248) | the thirteenth small change: step 242 named the clock; who still spells it out? | the cache, the loader's header, the draft, the CPU kernel (also as a local `Clk`) and the reasoning's view: `Clock` in all | kept. A candidate that is not a readability change was set aside for the person to decide: a case without a cache on the prompt's loads in `default` (step 245's gap), which adds an engine start to every run |
| a check of the prompt's loads without a cache (249) | step 245: the checks never ran `--prefill-load` without a cache. What does a case need to show that the loads happened, when every path gives the same ids? Predicted cost: ~45 s per run of `default` | a second engine (`plain-load`, ready in 10 s) and one case on step 211's 1,989-token prompt: the bytes of the single run, and a new condition on the engine's own lines (`says`). 35 s. Two controls fail as they must: without the option the ids are the same and only `says` fails | kept. A check of a path needs a sign of the path; here the reply alone could not fail. The loads through the cache's loader are still only in the variable's run |
| the usage message in lines (250) | the fourteenth small change: what does someone see who starts the program wrongly? | one line of 480 characters, without the options of steps 216 and 232 -> nine lines, the options in the documents' groups | kept; the first change of the round that a user of the program sees |
| the model files' paths, one place per language (251) | the fifteenth small change: step 244 put the scripts' settings in one file; where else are the three model paths written? | in six files -> `scripts/model-files.sh` for the shell, `tests/engine.py` for Python (`check.py` and `model_cache.py` import it) | kept. The matrix files keep theirs: they record a run. `spec-measure.sh` was checked for syntax only |
| the command line fills the runtime's options directly (252) | the sixteenth small change: which values are written down twice? | twelve options had a field and a default in `Args` and a line copying them into `RtOptions` -> `Args` holds an `RtOptions`; 22 lines for 40 | kept. A default written in two places is the kind that drifts: `--prefill-chunk`'s 512 stood in both |
| the table's upload in one function (253) | the seventeenth small change: which device copy is written out with its size each time? | the expert table's, at four places in the runtime (the size as `* 4` once) -> `Runtime::upload_table(L = -1)` | kept. Step 249's case makes `default` alone enough for the loads without a cache |
| the registration's ranges by name (254) | the eighteenth small change: a function outside the runtime, read from its first line | `register_expert_tensors`: page rounding as bit masks, ranges as unnamed pairs, the undo loop twice -> `Range`, `page_floor` / `page_ceil`, `give_up()`, `kPause` | kept. Its check is a number the engine prints: the registered amount, the same before and after |
| the placement's slots for a prompt, in their own function (255) | the nineteenth small change: `load_begin` does four things; which one hides the others? | picking the slots: one line for the cache, fourteen for the placement -> `Runtime::placement_last_slots(want)`, `SlotsByDie` | kept. The first change of the round whose moved lines step 249's case checks in `default` itself |
| the current device by name (256) | the twentieth small change: which call has a number in it that has been wrong before? | `CHECK(hipSetDevice(...))` at 17 places in the runtime, by `opt.gpu`, a local `home` or `d.dev` -> `use_home()`, `use(d)` | kept. The destructor's unchecked calls stay as they are |
| a pair's key by name (257) | the twenty-first small change: which arithmetic is the same idea at many places? | `layer * n_expert + expert` at nine places, `/` and `%` back at two -> `pair_key`, `pair_layer`, `pair_expert` in the runtime and the cache | kept. Two classes, two sets of one-line members: the cache has its own `n_expert` |
| the server's generation settings in a function (258) | the twenty-second small change, the first in the server: what in the 214 lines of `do_POST` is a question by itself? | which `max_tokens`, temperature, `top_p` and seed a request gets: eleven lines -> `generation_settings(req, temp, top_p, seed)` | kept. `do_POST` is 205 lines still: the next parts to take out are the two ways of sending the reply |
| the server, a client that left (259) | the twenty-third small change: what does `do_POST` say three times? | that the client is gone: the flag, the log's line, the engine's cancel -> `stop_for_gone_client()` | kept. The test has two clients that leave; the third way to notice is the same call |
| the server's message object in one function (260) | the twenty-fourth small change: what does `do_POST` build twice? | the message object, as the reply and as a stream's start, each with the rule for the kept tokens -> `message_of(...)` | kept. The keys' order is kept, so a client's bytes are |
| a request's first line, parsed in its own function (261) | the twenty-fifth small change: what in the 340 lines of `run()` has an input and an output of its own? | the `gen n=... bytes=...` line: twenty lines -> `parse_request_head(head, rq)`, `RequestHead` | kept. The function has the errors that end the input, the loop the ones it can go on after |
| where a prompt parts from the context, reported by its own function (262) | the twenty-sixth small change: in the block that chooses a request's context, what is not the choice? | the report of where prompt and context part: eight wide lines -> `report_prefix_mismatch(...)`; the lambda -> `common_prefix(a, b)` | kept. `tests/requests_test.py` reads these lines, so it is run with `default` |
| the two readers of the input by name (263) | the twenty-seventh small change: how does `run()` read its input? | in two ways, written out in the loop: a session's line, a request's first line -> `read_user_line()`, `read_request_line()` | kept. Each says what its empty result means, which differs |
| how a reply ended, said by the turn (264) | the twenty-eighth small change: which condition in `run()` needs both generation loops in mind to read? | cancel, eos or length for the `end` line -> `Turn::stop(eos)`, with how each loop notes the model's end | kept. A helper for the prompt in two parts was tried first and dropped: the two places differ when the second part is cancelled |
| clang-tidy, set up and run once (265) | does a static analysis tool run on this code as it is, and how much does it find? | yes (clang-tidy 17 from ROCm 5.7.1, nothing installed): 77 findings with the analyzer, the bug and the performance checks; 59 of them one kind, an `int` product used as a size or an offset | kept: `.clang-tidy`, `scripts/tidy.sh`. Next: the 59, then the rest, then CI. Const-correctness (312) left off by choice |
| the widened products of four files (266) | are the `int` products that clang-tidy finds overflows? | the first 28 (four files), read one by one: none can overflow, the largest value is 32,768 | fixed all the same (a cast of one operand), so that the check can stay on with an empty list; 49 findings left, 31 of this kind in `src/rt.cpp` |
| the widened products of the runtime (267) | the other 31, in `src/rt.cpp`: any overflow among them? | none; 19 are a copy's length written `n * 4` | `n * sizeof(float)` or `sizeof(int)` for those (the type read at each buffer), a cast for the 12 others; 18 findings left, none of this kind |
| four dead stores and four parameters by value (268) | which of the 18 findings left are what they say? | these eight: four variables never read (leftovers; hipcc compiles without `-Wall`), four parameters copied | removed, and `const&` or a move; 10 findings left, to be decided: fix, mark, or turn off |
| the last ten findings; the list is empty (269) | fix, mark or turn off the ten that are left? | 8 `reserve`s added; the padding check turned off (one object); the unset value led to a bound that was missing: the Engram's n-gram size against an array of 8 on the stack | `Model::load` refuses a size outside 1..8. 0 findings. Of 77, one was worth having, and found beside where the tool pointed. Next: CI |
| llama.cpp moves to upstream's current commit (270) | 390 upstream commits since the pin (14 in the headers we use): does it still build, give the same bytes, run at the same speed? | yes: builds without a new warning, `fp8pack`'s file byte-identical, `default` and `speed` pass (generation -0.5%, the prompts -0.1% and -1.4%, each within the check's 2%) | the pin is `59b716523`. `complete` was not run on it. `e626db7ca` is the way back |
| upstream's fp8 with scales does not read our Engram table (271) | upstream now has scales for fp8: can it read our files' Engram table, or would the files have to be made again? | made again: upstream keeps the scales in a second tensor, ours are inside the tensor; and its converter writes this table as BF16, 366 GiB for 189 | nothing changes. Read from the commit and the files' tensors; upstream's programs were not run |
| a first page for an agent (272) | what does an agent get when it starts here, and what should it get? | the sandbox's `CLAUDE.md`: 60 KB, mostly other projects' mistakes; nothing on this project's build, checks or documents. Now `CLAUDE.md` here, about 100 lines | written from the documents, each command and path checked against the tree; whether it helps is not measured |
| the steps, one row each (273) | where does one find what a step did without reading 640 KB, and where should the line of a new step go? | the lines stood inside an ideas section of `docs/plan.md`, about 400 of its 970 lines, from step 53 only. Now `docs/steps-index.md`: 272 rows, the title of each step, those lines moved unchanged | a move by a script that checked that no character was lost; steps 1 to 52 and eight later ones have a title and no line yet |
| a line for each of the sixty steps without one (274) | the index has a title and no line for steps 1 to 52 and eight later ones: can each get a line from its own text? | yes: 60 lines written from `docs/steps.md`, in the form of the others; a script found every number of every line in its step's section | new text, unlike step 273's move: to be read once by the person. Every row of the index has a line now |
| the switches of the environment in one table (275) | which `DS_*` variables does the code read, and where does one learn what each does? | 26 in `src/`, `apps/` and `tools/`, 2 more in a test and a script; two partial lists (11 names in `docs/reproduce.md`, 13 in `docs/testing.md`), and 2 named only in one row of commands. Now `docs/switches.md`: all 28, and 11 names the documents still use that the tree no longer reads | a table and pointers, two comments changed; whether the twelve "form before a step" switches stay is left to the person |
| the prompt's loads in a file of their own (276) | can `src/rt.cpp` (2,378 lines, one class) be taken apart by concern in moves small enough to review, each leaving everything working? | the first: the seven `load_*` functions of `--prefill-load`, 148 lines, moved unchanged to `src/rt_prefill_load.cpp`; `check.py default` passes plain and with `DS_PREFILL_LOAD=1`, clang-tidy has 0 findings | a move, no statement changed; the order of the next four moves is in step 276 |
| the prompt's paths in a file of their own (277) | the second move out of `src/rt.cpp`: do the prompt's five functions come out as cleanly as its loads did? | yes, with one helper shared: `dalloc` to `src/rt_internal.h`. 374 lines unchanged in `src/rt_prefill.cpp`, `prefill` first; `check.py default` passes on the three prompt paths, clang-tidy has 0 findings | a move; `src/rt.cpp` 2,230 -> 1,844 lines. Next: the attention |
| the attention in a file of its own (278) | the third move out of `src/rt.cpp`: the attention with its compressor and indexer | five functions, 292 lines unchanged and in their order, in `src/rt_attn.cpp`; nothing new to share; `check.py default` passes plain and with `DS_PREFILL_LOAD=1`, clang-tidy has 0 findings | a move; `src/rt.cpp` 1,844 -> 1,552 lines. The engram's three functions stay: not attention. A waiter of mine read the run before's result files and said "finished" while the checks ran: wait on the process, or remove old result files first |
| the experts in a file of their own (279) | the fourth move out of `src/rt.cpp`: the two functions of a layer's experts | `moe_launch` and `moe_finish`, 367 lines unchanged, in `src/rt_moe.cpp`; nothing new to share; `check.py default` passes plain and with `DS_PREFILL_LOAD=1`, clang-tidy has 0 findings | a move; `src/rt.cpp` 1,552 -> 1,185 lines. `moe_finish` is 237 lines with trace and statistics among the work: the first to take apart inside, after the setup's move |
| the constructor in a file of its own (280) | the setup is about 600 lines: one move, or two that are each easier to read? | two. This one: the constructor and `rope_freqs`, 381 lines unchanged, in `src/rt_setup.cpp`; `check.py default` passes plain and with `DS_PREFILL_LOAD=1`, clang-tidy has 0 findings | a move; `src/rt.cpp` 1,185 -> 803 lines. `setup_experts` and the destructor follow into the same file |
| the placement's load and the destructor beside the constructor (281) | do `setup_experts` and the destructor belong with the constructor, and does any document still name `src/rt.cpp` for what has left it? | yes: 235 lines unchanged to `src/rt_setup.cpp`, so a buffer and its free are in one file; `check.py default` passes plain and with `DS_PREFILL_LOAD=1`, clang-tidy has 0 findings. And yes: `docs/switches.md` named `src/rt.cpp` as the reader of nine switches that steps 277-280 had moved | a move; `src/rt.cpp` 803 -> 567 lines. The column is corrected; after a move, grep the documents for the old file's name. Next: the includes of `src/rt.cpp` |
| `src/rt.cpp` includes what it uses (282) | after six moves, which of the file's 21 includes does it still use, and how is a change of includes checked? | 9 of them; twelve removed, `<cstdio>` and `<string>` added. The object files `rt.o` and `rt_setup.o` are byte-identical to `main`'s, `check.py default` passes, clang-tidy has 0 findings | done; for a change that should not alter the code, compare the object files: it is a sharper check than any run. The split of `src/rt.cpp` ends: 2,378 -> 556 lines. Next: `moe_finish` from the inside |
| `moe_finish` without its reports (283) | can the lines of `moe_finish` that only report (trace, profile) leave it without changing a trace or a profile, when no check runs either? | yes: two functions, called where the blocks stood; `moe_finish` 237 -> 162 lines. A comparison written for it (`results/trace-profile-same/`): the traces' events and arguments and the profile's counts of both builds are the same in plain decoding and in a prompt; the default checks pass. The first comparison (a `--spec` run) differed, and so did the base binary's second run: the spec loop's forwards follow measured times | kept. To compare two builds' traces, use a run without `--spec`; and repeat the base before reading a difference as the change's. Next: the copies back in `moe_finish` |
| the dies' rows back to the home die, in one place (284) | who issues which copy of a die's results, in each kind of forward? It took reading three places and their conditions | written down once, as a table of four cases above two functions (`dies_copy_back`, `dies_gather`) that hold `moe_finish`'s two parts unchanged; `moe_finish` 162 -> 113 lines. The default checks pass plain and with `DS_PREFILL_LOAD=1`; with `DS_EARLY_ROWS=1` (the second copy 1,338 times and not 29) the same text | kept. A check passing does not say a rare path ran: force it (`DS_EARLY_ROWS=1`) and read its count. Next: the CPU's experts in `moe_finish` |
| the CPU's experts as one function (285) | the CPU's experts in `moe_finish` were two blocks (a chunk; a loop that runs only when M is 1) with the setup twice: can they be one function without changing a call? | yes: `cpu_experts`, 22 lines for 41, returns the number of pairs; the kernel calls, the mark and the timer's span are the same by reading. The default checks pass plain and with `DS_PREFILL_LOAD=1`; step 283's comparison (traces, profile counts) shows no difference | kept; `moe_finish` is 78 lines (237 three steps ago). The comparison of step 283 was used a second time: a check written for one step is kept as a script. Next: `prefill_layers` |
| a speed check after ten steps of moving code; `prefill_layers`, its first two parts (286) | ten steps said "no speed was measured": did the sum of them move anything? And where does a 267-line function with four lambdas start to come apart? | no: `check.py speed` at step 285's commit is within 2% of the baseline on generation (-0.3%) and both prompts (+0.1%, +1.6%). `prefill_layers`: first the two parts that depend on nothing (`prompt_units`, `carry_begin`), with the unit's type moved to `rt.h`; the default checks pass plain and with `DS_PREFILL_LOAD=1` | kept. A run of the speed check after a series of structural changes, not after each. Next: the engram rows of a unit, then the unit's front and back |
| the Engram table's rows are read in one place (287) | `prefill_layers` reads a unit's Engram rows with a copy of the loop in `fetch_engram_rows`: what do the two share, and where does it belong? | the reading of one token's rows of one slot (the file's offset, `pread`, the decode): `EngramReader` in `src/engram.*`, beside the hash. The callers keep the tokens, the slots and the copy to the GPU. The default checks pass plain and with `DS_PREFILL_LOAD=1` | kept; `prefill_layers` 248 -> 239 lines, and the reason for `pread` (step 73) is written once. Next: the unit's front and back |
| a prompt unit's front and back as functions (288) | `prefill_layers` is mostly four lambdas that capture everything: can they be functions, and what do they really need? | yes: `unit_at`, `unit_fetch`, `unit_front`, `unit_back`, and a struct of seven fields (`PromptPass`) for what was captured. `prefill_layers` 239 -> 137 lines. The default checks pass plain and with `DS_PREFILL_LOAD=1`; the two branches they do not take (`DS_CARRY_MAIN=1`, `--no-overlap`) give the base's text on a prompt of 2,731 tokens | kept. For a branch behind a switch, a run with the switch belongs to the change that touches it. Next: the end of `prefill_layers`, then `run()` in `apps/ds_completion.cpp` |
| one layer of a prompt as a function; where the runtime's long functions stand (289) | what is left in `prefill_layers` that is not its own subject, and when does taking a function apart stop helping? | the units through one layer: `prompt_layer`; `prefill_layers` 137 -> 104 lines, its loop now five things by name. Its end (things done once, in an order that matters) is left: a function each would only move the list. Checks pass; the layer path's trace and profile line equal the base's | the runtime's part of the readability list ends here: `rt.cpp` 2,378 lines in one file -> seven files, `moe_finish` 237 -> 78, `prefill_layers` 267 -> 104. Next: `run()` in `apps/ds_completion.cpp` |
| where a request starts in the context, as a function (290) | `run()` is 298 lines of several subjects in one loop: which part has the clearest input and output? | the choice of where a request's prompt starts (continue, saved, empty): `start_request`, which returns the five values that were `run()`'s locals; `run()` 252 lines. `check.py default` and the request test, with and without speculation, pass | kept. A substitution by script changed two messages that no check reads: compare the changed lines that hold a string before building. The request test is not in `default`: run it for a change to `--requests`. Next: reading a request |
| reading a request, as a function (291) | reading a request left `run()`'s loop from four places: can the protocol's rule (which mistake ends the run, which only the request) be in one place? | yes: `read_request` returns `Run`, `Next` or `End`, with the rule in its comment; the loop has one `break` and one `continue` for it. `run()` 252 -> 227 lines. `check.py default` and the request test, with and without speculation, pass (its lines cover the three outcomes) | kept. Next: a session's turn |
| a session's turn, as a function (292) | what does one turn of `-i` leave for the next, and can the 18 lines that use it leave `run()`? | the answer after `</think>`, the tokens printed but not run, and three constants: a struct, `Session`. The lines are `read_turn`, false when the session ends; `turn_text` is a function. `run()` 227 -> 199 lines. `check.py default` passes and the six sessions print the stored bytes | kept. The sessions check is in `complete` only: run it for a change to `-i`. Next: the reports after a turn |
| the fans at half, the GPU clock at level 0 (293) | the fans at full speed are loud and nothing has been near a thermal limit: at level 0 with the fans at half, how much slower, how warm? No prediction was written before the run | generation -19.2% (36.28 against 44.88 t/s), the long prompt -27.0%, the shorter -6.3%, the same bytes; the highest junction 58 C of 100, memory 53 of 94, the CPU 56 of 90 | a measurement; the procedure stays at level 6 with the fans full until level 6 is measured with the fans at half. `scripts/fans_set.sh` and `scripts/temps_log.sh` kept |
| the fans at half at level 6 (294) | step 293's open question: is the middle fan level enough at the level everything is measured at? No prediction was written before the run | the speed is the baseline's (generation -0.3%, the prompts -0.2% and -0.9%); generation leaves die 0's junction at 61 C; the 6,106-token prompt takes it to 88 C of 100 in 25 seconds, still rising when the run ended | not settled for long prompts: the procedure stays at `fans_full.sh` until the 30,504-token prompt is logged at both fan levels. A highest value over a run says nothing about a longer run when the last readings are still rising: read the end of the log, not only its maximum |
| the long prompt with the fans at half (295) | step 294 left die 0 at 88 C and rising after 25 s: where does it level in a prompt of three minutes? No prediction; a stop at 95 C written into the run | it does not level: 21 C a minute from 10 s to 60 s, 95 C at 61 s, the engine killed. The other three dies hold at 73-81 C | the fans at half are not for long prompts; `fans_full.sh` stays. The stop was what made the run safe to try: a run that may pass a limit gets its own watchdog, not a person watching. Open: the same run with the fans full, which was never logged |
| the long prompt with the fans full (296) | the procedure's own margin: where is die 0 at the end of the 30,504-token prompt with the fans full? Never logged; no prediction written | the prompt finishes at the usual speed; die 0 at 92 C of 100 at its end, 17 C cooler than with the fans at half after a minute | `fans_full.sh` stays and is needed for long prompts; half is for checks and generation. "We never hit a thermal problem" was a statement without a measurement behind it, and the measurement was a script of 30 lines: log what a limit depends on before reasoning about the margin |
| MXFP4's layout in one header (297) | two files define `QB = 32, BLK = 17`: is it one fact, and who else uses it? | one file format, defined nowhere and described in three comments; three files define the pair, six more write sizes as `/ 32 * 17` (19 lines), two decode the scale byte, three hold the codes' values. `src/mxfp4.h` has the layout, the two constants, the values and the decode; the two CPU kernels use it; the checks pass | kept, in two parts: this one is the two files that were asked about, the sizes in the other files are next. The registers' tables stay with their kernels: an encoding chosen for an instruction is not the format |
| the pull request first, its check beside the review (298) | the check ran before the pull request, so reading began when the machine was done, and comments were seen when pointed at: can both run at once? | the order written down (ready, pull request, check, watch, result) and `scripts/pr_watch.sh`, which waits for something new on a pull request; tried on 68 up to its first line | kept as the process. Not yet seen: the script ending on a real comment, and a check failing after the pull request is open (the rule: said there at once, fixed on the branch) |
| the sizes of MXFP4 data through one function (299) | step 297 left 19 lines in six files that write a size as `/ 32 * 17`: one function for them? | `mxfp4_bytes(values)`; 20 lines changed in seven files, each expression the same number; the 16s of the dies' own layout stay. The first build failed on a missing include | kept. The first change made in step 298's order: the pull request opened after the build, `unit` and `tidy`, `default` run beside the review |
| the engine says how it chose the context (164) | a prompt that does not go on from the context leaves only `kept=0`: can the engine say where the tokens part, without changing a reply? Predicted: yes, the choice is already computed; only its report is missing | yes: `ctx`, `common`, `how` in the `prompt` line; on stderr a line per request and, where the two part, the token's index, ids and the text around it. 59 checks in both loops (46 before): the fields on every existing case, 61 lines for 61 requests, 37 parting lines at their `common`; replies unchanged | kept. The server reads the fields in the plan's next steps. Not yet used on a real miss |
| a metrics page (165) | can the server show what it does over days, for a collector that is not set up yet, without a dependency and without waiting for the engine? Predicted: yes, the numbers are already in the per-request log line | yes: `GET /metrics`, 17 metrics in the Prometheus text format written by hand, counters and gauges; `/health` is 503 when the engine is gone. 48 checks with the fake engine (38 before): the page while one request runs and one waits, its totals against the test's own count, the engine gone. With the model: four requests, tokens and kept tokens add up to the usages. My first expected count of tool calls in the test was wrong (4 for 3) | kept. Tokens and seconds are counted for completed requests only, so ratios are of the same requests. The context's size is left to step 4 |
| a log of requests (166) | the per-request line on stderr is for reading; can each request also be one record, whichever way it ends, and the dump cover the requests one would debug? Predicted: yes, one way out of the handler writes all three (counter, line, dump) | yes: `--log FILE`, a JSON line of 30 keys per request; `--dump` for cancelled, failed and refused ones; the date and time on the server's lines. 58 checks with the fake engine (48 before). With the model, 7 requests: the lines agree with the log's and the engine's. Two of my test's own expectations were wrong at first (which requests have no prompt tokens) | kept. The first real run showed a thing nobody had looked for: a request with reasoning ends the saved point of conversations without (2 shared tokens), in `docs/pi.md` now |
| a script that starts the server with every log (167) | the person runs pi against the server by hand: what should a start keep so that real use can be looked at afterwards? | `scripts/serve.sh`: the request log, dumps, stderr, `/metrics` every minute and the run's conditions (commit, GPU clock, page cache, pi's `models.json`) in a new directory outside the repository. Tried: a request, the files, a clean stop. Its first version took `--max-ctx` from pi's `models.json` (1,000,000 there): the home die then has 480 expert slots, 802 at the engine's default, 734 at 262,144 | kept, with 262,144 as the default and a warning when pi's number is larger (the person). The speed cost of a larger context is not measured |

## 5. Mistakes and how they were caught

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

## 6. What a reader should take away

- Exactness and determinism are not a cost here; they are what made aggressive optimizations
  (batching, speculation, moving experts at runtime) safe to try and easy to verify.
- The largest wins came from measurements that changed the plan (routing transfer, the oracle
  bound, the thread count, the clock result), not from the first idea.
- Simple models of where time goes, kept up to date and checked against measurements, chose
  almost every next step.
