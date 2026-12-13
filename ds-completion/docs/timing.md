# Where the time goes

A one-page feel for the numbers: what a millisecond is worth, and what changes if a part gets
faster or slower. Each section says what holds today, with the step or the file a number is
from; what a section said before, and what was measured on code that is gone, is under
"Earlier" at the end. Details and measurements: [docs/steps.md](steps.md) (steps cited), plans:
[docs/plan.md](plan.md). Brought to this form at step 329 (2026-12-12).

Generation and prompt numbers are at sclk 6 (the GPU clock level), greedy unless a section
says sampled. The clock: at sclk 6 ~35% of a generated token's time scales with it (step 90);
the rest is the CPU side and HBM-bound GPU work (step 94). Held-out 36.8 / 41.1 / 42.1 t/s at
sclk 2 / 6 / 8 when last swept (step 90; sclk 6 is 45.4 since). The prompt with
`--prefill-load` (step 233): 170 / 203 / 205 t/s at sclk 2 / 6 / 8 at 6,106 tokens; at 1,989
tokens 145 / 162 / 163 with the cache and 130-134 at any level without it (it waits for its
loads).

## Generation (one sequence, speculative decoding with the adaptive cache)

The settings: `--spec --canon --cache-loads 800 --cache-period 8` on `placements/study30.txt`
(`scripts/fastest.sh`). A step drafts up to 5 tokens, then verifies the anchor and n drafts in
one forward, and yields the accepted drafts plus one token of its own. The numbers of this
section are step 325's runs of these settings (300 tokens per prompt, after the cache's
registration), put in tables by `results/timing/step.py` (`results/timing/step.txt`).

Held-out mean: **45.4 t/s** (35-57; the speed check's baseline, step 316).

    step  ~=  draft (3-8 ms)  +  verify: ~34 ms for one token, ~+8 ms per token after it

**A step, prompt by prompt** (unprofiled; ms per step):

| | tokens per step | draft | verify | step | t/s |
|---|---|---|---|---|---|
| code (cpp-matrix): 30 of 76 steps verify 6 tokens | 3.95 | 7.4 | 66.1 | 73.9 | 53.4 |
| math (geometry) | 4.01 | 7.5 | 63.3 | 71.2 | 56.3 |
| SQL (sql-report) | 3.85 | 7.5 | 71.6 | 79.6 | 48.3 |
| JSON (summary-json) | 3.38 | 7.2 | 66.4 | 74.0 | 45.6 |
| code (py-lru) | 2.63 | 5.9 | 49.4 | 55.6 | 47.4 |
| chat (tcp-udp): 87 of 165 steps verify 1-2 tokens | 1.82 | 5.7 | 39.7 | 45.7 | 39.8 |
| Japanese (ja-email) | 1.40 | 4.5 | 32.5 | 37.3 | 37.6 |
| Chinese (zh-travel) | 1.08 | 3.2 | 27.4 | 30.9 | 34.8 |

So **~4 tokens per step on code and structured text, ~2 on chat, 1-1.4 on Chinese and
Japanese**.

**What a millisecond is worth:** on the code step 1 ms is 1.4% (0.7 t/s), on the chat step
2.2% (0.9 t/s). For the draft, holding its length and acceptance fixed:

| draft per step | code step | code t/s | chat step | chat t/s |
|---|---|---|---|---|
| 1 ms | 67.5 ms | 58.5 (+10%) | 41.0 ms | 44.3 (+11%) |
| **today (7.4 / 5.7 ms)** | **73.9 ms** | **53.4** | **45.7 ms** | **39.8** |
| twice today's | 81.3 ms | 48.5 (-9%) | 51.3 ms | 35.4 (-11%) |

(A cheaper draft also gets used more: the rule would draft on more steps and verify more, so
the gain at 1 ms would be somewhat larger.)

**Where a verify step goes** (`--profile`, which adds ~5%; medians over the second half of
each run's steps, when the cache has followed the prompt):

| part | code, 6 tokens | | chat, 2 tokens | |
|---|---|---|---|---|
| attention: core, output, q, indexer, compressor, kv | 27.1 ms (out 8.4, core 7.9, q 5.5) | 35% | 16.2 ms (out 5.4, q 4.4, core 3.5) | 37% |
| other dense: shared expert, hyper-connections, head, router, dispatch, engram, sum | 22.4 ms (shared 8.2, hc 4.9) | 29% | 17.2 ms (shared 5.7, hc 4.3) | 39% |
| die 0 waiting for the CPU's experts | 20.0 ms | 26% | 7.6 ms | 17% |
| die 0 waiting for the other dies' experts | 5.9 ms | 8% | 2.9 ms | 7% |
| **verify** | **76.6 ms** | | **44.2 ms** | |

By the tokens verified, the chat prompt: 35.2 / 44.2 / 52.3 / 59.8 ms for 1 / 2 / 3 / 4.

- **Die 0's dense work is ~two thirds of a verify step, its wait for the CPU's experts a
  sixth to a quarter**, with 8% of the (token, expert) pairs on the CPU. That is the second
  half of a reply. At its start the cache has not followed the prompt yet: over the 8 prompts
  20% of the pairs are on the CPU in the first fifth of the steps and 8% in the last
  (step 325), and the code prompt's first 6-token steps wait 55-75 ms for them.
- **What the CPU's experts are worth in all:** started from its own routing (2-3.5% of the
  pairs on the CPU throughout; in-sample, a bound) the same 8 prompts run at 56.4 t/s, +24%
  (step 325).
- **A CPU miss:** per layer ~0.27 ms per distinct expert plus ~0.1 ms for having any, little
  of it hidden behind the GPUs (step 50); a cold CPU call is ~0.24-0.32 ms per expert (step
  82). A verify step's expert streams at ~55-62 GB/s against ~90-105 GB/s for a plain read
  (step 56). That gap is not DRAM: from cache the call is only x1.2 faster (step 77); a cold
  call's memory and compute nearly add up, and after the runtime's wait for the GPU a call
  loses ~0.03-0.04 ms (step 81). Contiguous rows per thread stream best; the tasks go out in
  pairs (step 82), as a static schedule waits for the core that idled longest.
- **An expert on a die** costs ~30 us per (token, expert) pair, mostly arithmetic rather
  than weight reads (steps 54-55).
- **Kernel launches:** 436 per token on a code prompt and 897 on chat on the home die, at
  2.4 us each: 6% and 9% of a token if none cost anything, 1-4% for what fusing the small
  kernels could remove (step 324). A kernel is running 54% and 65% of the time there; 8.3 ms
  per token are gaps of 100 us and more.
- **The host:** the GPU waits for the host's own work at most 3-5% of the time (step 65).

## Sampling

With `--temp` the host draws each token from the logits instead of taking the device's argmax
(README steps 148-151):

    a draw  ~=  0.5 ms on one thread: the maximum, exp of 129,280 logits (8 at a time), their sum, top-p

| | |
|---|---|
| plain loop | one draw per token: ~0.5 ms on a ~35-40 ms step |
| speculative loop | the chunk's logits copied to the host (up to 6 x 129,280 floats: 0.3 ms), then one draw per accepted draft and one more: 2.4 ms per step (mean, traced) |
| held-out mean, temperature 1, top-p 0.95 | 43.1 t/s against 44.9 greedy in the same session (-4.2%) |

- The acceptance does not pay for it: 2.80 tokens per step sampled against 2.58 greedy on the
  held-out prompts (other texts, so a comparison of two workloads).
- Top-p sorts only the tokens above a floor; on logits where the tail holds most of the
  probability (not what the model gives) a draw is 6.6 ms.

## Prompt (chunks of 512 tokens)

(The chunk path, the engine's default. With `--prefill-load`, which the scripts use for prompts
of 700 tokens or more, a prompt token is 4.9-7.4 ms and die 0's dense work is the limit:
[prefill.md](prefill.md), "Where the time goes now".)

The CPU and the GPU work on different halves of each chunk at the same time (README step 38),
so a prompt token costs roughly the slower of the two, plus a little:

    per prompt token  ~=  max(CPU experts, GPU work) + ~1-2 ms

Step 211's runs (`results/prefill/1201/`, the plain loop on the fixed placement, `--profile`):

| per token | generation, one plain step | prompt, fast | prompt, `--canon` |
|---|---|---|---|
| the host computing CPU experts | ~21 ms | 9.2 ms (0.095 ms per pair) | 13.8 ms (0.143) |
| die 0's own work | ~29 ms | 6.8 ms | 7.6 ms |
| die 0 waiting for the CPU's experts | (in the step) | 3.2 ms | 6.9 ms |
| wall | ~50 ms profiled, 45 without | 10.2 ms | 14.8 ms |

(1,989 tokens; at 6,106 tokens: CPU 8.6 / 11.6 ms, die 0's work 7.4 / 8.3 ms.) Without the profile:
96-101 t/s fast and 68-69 `--canon` at 1,989 tokens, 104 and 80-81 at 6,106, against 22-23 t/s of
plain generation after the prompt: a prompt token costs a fifth to a third of a generated one.
Die 0's work per prompt token: the attention core 1.9 ms, its output 1.35, the indexer 0.8 (1.2 at
6,106 tokens), the shared expert 0.7 (1.8 with `--canon`: die 0's own experts running beside it, step 213; 0.34 s of 6.2 with none on die 0), q 0.5, the compressor 0.4, hc 0.3. The
CPU sets the pace in both numerics; dies 1-3 run their experts 10-12% of the time with `--canon` and
16-20% fast (step 212's traces: 40-54 and 49-68 us per pair with the copies; `results/trace/prefill/`).
The host issues the fronts for 0.74 ms per token and never waits for a GPU. What an expert cache adapting between chunks would change: plan.md,
"Prompt processing, again".

**Scale:** a 30,000-token document takes ~5.4 min at ~93 t/s, 2.9 min at 176 with `--prefill-load` (it took ~30 min token by token).
10,000 tokens of reasoning take ~3 min at ~57 t/s (the held-out long proof's speed; ~3.7 min
at the 45.4 mean).

## A request through the server

The server adds nothing measurable per token (it reads lines from a pipe); a request's time is
the engine's (README steps 152-154):

| | |
|---|---|
| the benchmark's request: 1,305 prompt tokens | 23.9 s (55 t/s; `--canon`, the cache's loads running) |
| its reply: 42,960 tokens of reasoning and a tool call | 1,117 s at 38.5 t/s (2.97 tokens per step) |
| a 3,008-token prompt | 40 s (74 t/s) |
| replies on the held-out prompts in `--requests` mode | as single runs (38.9 / 47.9 / 51.2 against 38.9 / 50.8 / 52.0 t/s) |
| the engine ready after its start | ~116 s with `--cache-wait`; 139 s in step 181's records. Of it the load is ~13 s; the rest is the registration of the expert tensors for the cache (105 s in step 188; 2.2-2.9 GB/s whatever the threads or flags, constant within a boot and 100-125 s between boots, step 189; a run that ends first stops it) |

- **Requests wait in line:** one at a time, so a second client's 19-minute request starts
  when the first one ends.
- **A cancel** (the client left): seen within 1 s; a reply stops within one step (~0.1 s), a
  prompt at its next chunk of 512 tokens (up to ~10 s; with `--prefill-load`, which `scripts/serve.sh`
  has since step 232, a prompt of 700 tokens or more stops at its next layer and keeps nothing).
- **A request that goes on from the last one runs only its new tokens** (step 158): in pi's
  tool loops a follow-on prompt of 1,661-2,312 tokens took 1.1-1.3 s, not 15-25 s, and two
  small tasks 63 s, not 118. **A new conversation returns to a point saved at the end of what
  it shares with the last ones** (step 160), from the third on: pi's system prompt and tools,
  ~1,500 tokens, 0.3 s where they took 14 s. Not yet measured on the benchmark, whose prompts share
  their tools block and rules (95% of the stored request's characters come before its
  history: an estimate of ~20 s of each request's 24).

## Seeing a step: traces

`results/trace/tcp-udp.json.gz` (chat) and `cpp-matrix.json.gz` (code), 300 tokens each with
speculation and the tuned cache (the stored ones from step 155), open in ui.perfetto.dev. Per layer: die
0's "layer N" span with its groups nested (attention, router, shared expert, the wait for the
CPU, the sum); the host's "CPU experts" span with how many experts and tokens and its phases (`cpu.*`, step 84);
the draft's parts (`draft.*`), commit's parts and the cache's loads per die (step 86);
die 0's `ffn.cpu_rows_copy`, the CPU's rows coming back; each die's routed
experts with theirs. The things above show up directly: a verify step is ~40 layers of 1.6-2.5
ms; in a layer with CPU experts die 0 sits in `ffn.wait_for_cpu_experts` for most of the CPU's
span, while the dies' experts finish in 0.1-0.35 ms.

Measuring costs time: `--profile` 5-6% of generation speed, `--trace` 8-10% (step 155's: 38.9 / 54.6 t/s untraced vs 35.05 / 49.28 traced), so a trace's times run a few percent long;
its proportions hold. `--trace FILE` writes the file for any run; `scripts/trace_compare.py OLD
NEW` lists two traces' spans side by side (the stored comparisons: "Earlier" below). `scripts/trace_critpath.py TRACE` splits each verify size into
die 0's front, the handoffs to and from the CPU, the CPU's experts, the tail and the draft
(`results/trace/critpath.txt`).

## Background expert loads (the adaptive cache)

A load copies one expert (gate, up, down: 3 x 6.27 MB = 18.8 MB of mxfp4) from the model file in
the page cache to a GPU over PCIe and unpacks it into a free slot, on a low-priority stream; one
loader thread per GPU (README steps 30, 32). The copy engine reads host memory directly (the
expert tensors are registered with HIP), so the CPU only issues API calls (~1 ms per load).

| | per load | rate |
|---|---|---|
| one GPU alone | ~2 ms (9.2 GB/s) | 491 loads/s |
| all four GPUs | ~0.7 ms of host-link time each | 1,437 loads/s (27 GB/s) |
| during the prompt, competing with its copies | 1.9-2.4 ms | |

(Standalone at sclk 2, README steps 30, 42-44.) A loaded expert is used from the next forward
after its copy and unpack finish; its victim leaves the routing table before its slot is
overwritten, so outputs never depend on load timing.

**What the cache asks for:** every 8 tokens it swaps the most-used experts not on a GPU for the
least-used ones that are, at up to 800 loads/s. In 300-token runs it starts 310-465 loads/s,
**~11-12 per generated token**, about a quarter of what the links could carry (README step 62's
runs). A token takes ~22 ms (at ~45 t/s); a missed expert costs the CPU ~0.25-0.3 ms on the critical path, a load
~2 ms of one GPU's copy engine in the background.

**What loads cost generation:** not nothing. Loading at 100 / 200 loads/s cost a decode 1-2% / 5%
when only loads were added (README step 30), and the copies share the PCIe links and host memory
with the CPU's expert reads. Letting the cache load ~60% more often (`--cache-min 1`) gained 1-1.6
points of experts on GPUs and lost ~0.7% (README step 59). The tuned rate and threshold are where
loads still pay.

**At startup:** before the first load the 289 GB of expert tensors must be registered with HIP,
~95-135 s in the background (103 s today; 64 MB pieces so the rest of the process is not
stalled, README step 43); generation runs meanwhile on the startup placement. `--cache-wait`
waits for it, for measurements. With the model on 2 MiB pages of the hugetlb pool (step 323, an option): 27-29 s.

Could loads be timed by the experts the next layers will choose? Layer L's router input passed
through layer L+j's router guesses them well (README step 63), but a load needs ~2.9 ms, so it
must start 3-4 layers ahead, where the guesses are weaker: a prefetch simulates to ~2.5% of
decode time at best against a 10% bound for perfect guesses (step 64).

## Memory

Expert slots fill 88% of the four GPUs: 21.8 GB on die 0 and 33.2 GB on each other die, a slot
18.8 MB. Die 0 also holds the dense fp8 weights (6.88 GB), the small weights (1.92),
activations and scratch (0.99), the sequence's state at 65,536 tokens of context (0.50), the
draft's own weights (0.79; its 384 routed experts are 384 slots of die 0's pool, step 123) and
what requests need (0.34, step 320), so the model's experts have 775 slots there against
1,765 on each other die: 6,070 pairs at startup, 39.5% (the ledger of step 325's runs, with
the model on the hugetlb pool; from the page cache the registration's page tables take
0.3-0.5 GB per die and die 0 has 708, steps 201, 320). The runtime prints this ledger at
startup, with each die's free memory by the kernel's count (step 321).

## Fixed costs

Model load ~9-20 s (from the page cache; minutes if it must come back from disk), expert upload
for a placement 5-30 s, the cache's expert registration ~100 s in the background (its loads
start only after it; 27-29 s with the model on the hugetlb pool, where the fastest settings with
`--cache-wait` are loaded in 41 s, step 323). For short runs these dominate: a 20-token prompt and 100 tokens of answer
take ~5 s of work after ~20-30 s of startup.

**After a reboot** the page cache is empty, and a run reads what it touches from disk: the
experts once, and the engram table's rows for every new text (1.2 -> 13 ms per verify step,
10-14% of generation speed, three hours after a restart; README step 155). `cat` of the model
files (508 GB, ~3 min) before measuring or serving.

## Earlier

What this page said before, and what was measured on code that has been removed. Each part is
as it was written at its step: "today" and "now" inside it mean that step.

### Generation at steps 57-58 and 105-155 (held-out mean 32.0, then 44.6 t/s)

The way to today's mean: 28.0 t/s at step 48, 32.0 at step 57, 44.6 at step 104, 44.88 as the
speed check's first baseline, 45.36 after steps 307-309 (`results/heldout-history/`,
`results/speed/history.tsv`).
Every change on the way from step 57's 32.0, on one ruler: `results/heldout-history/` (README
step 72).
The tables below are from step 57's runs, before steps 66-82. For scale: step 48 measured 28.0 at the same clock before
the cache tuning and the router and CPU-routine fixes (steps 50, 53, 57).


All at sclk 6 with today's settings (`--spec --canon --cache-loads 800 --cache-period 8`; README
steps 57-58). A step drafts up to 5 tokens, then verifies the anchor and n drafts in one forward:

    step  ~=  draft (~8 ms)  +  verify: ~38 ms for one token, ~+9 ms per token after it

(verify steps of a chat prompt, the traces of README step 105, the same in step 155's, medians: 1 token 38 ms, 2: 47,
3: 56, 4: 65; a code prompt's 6-token step 85; at step 58 these were 40, 56, 70, 85 and 108). A step yields the accepted drafts plus one token of its own:
**~2 tokens per step on chat and Chinese/Japanese, 3.3-4.5 on code and structured text**. Two
typical steps, from the held-out run (README step 57):

| | tokens per step | draft | verify | step | t/s |
|---|---|---|---|---|---|
| code (cpp-matrix), mostly 6 tokens verified | 4.48 | 12 ms | ~109 ms | 121 ms | 36.9 |
| chat (tcp-udp), mostly 2-3 verified | 2.16 | 10 ms | ~65 ms | 75 ms | 28.9 |

**What a millisecond is worth:** on the code step 1 ms is 0.8% (~0.3 t/s), on the chat step 1.3%
(~0.4 t/s). For the draft (holding draft length and acceptance fixed):

| draft per step | code step | code t/s | chat step | chat t/s |
|---|---|---|---|---|
| 1 ms | 110 ms | 40.7 (+10%) | 66 ms | 32.8 (+14%) |
| **step 57 (12 / 10 ms)** | **121 ms** | **36.9** | **75 ms** | **28.9** |
| 24 ms | 133 ms | 33.6 (-9%) | 89 ms | 24.3 (-16%) |

(A cheaper draft also gets used more: the rule would draft on more steps and verify more, so the
gain at 1 ms would be somewhat larger.)

**Where a verify step goes.** Today (README step 105's traces, and step 155's on the current code: no span moved by more than 1.3 ms; a code prompt's 6-token step, 85 ms
plus the draft's 8): die 0's dense part 48 ms (the shared expert 8, attention's output 8, its core
6, its query 5, hyper-connections 5), its wait for the CPU's experts 27, for the other dies 5,
outside the layers 5. The table below is the same breakdown at step 58 (`--profile`, sclk 6,
medians of the run's second half; profiling adds ~5%), kept for the proportions it started from:

| part | code, 6 tokens | | chat, 2 tokens | |
|---|---|---|---|---|
| attention: core, output, q, indexer, compressor, kv | 45.6 ms (core 17.7, out 11.9) | 39% | 21.4 ms (out 7.3, core 5.6) | 33% |
| other dense: shared expert, hyper-connections, head, router, dispatch, engram, sum | 27.9 ms (shared 10.9) | 24% | 17.8 ms (shared 5.5) | 28% |
| CPU experts (die 0 waiting for them) | 26.2 ms | 22% | 11.2 ms | 17% |
| GPU experts (die 0 waiting for the other dies) | 5.9 ms | 5% | 4.1 ms | 6% |
| draft | 12.2 ms | 10% | 10.0 ms | 16% |
| **verify + draft** | **~118 ms** | | **~65 ms** | |

(The fp8 projections cost ~2x one token at 6 because each lane group decodes every input again;
the GPU waits for the host's own work at most 3-5% of the time; README step 65.) So the dense
part is ~60% of a step, the CPU's misses about a fifth. The attention core runs token
by token, so it grows fastest with the tokens verified (5.6 -> 17.7 ms from 2 to 6). Kernel launches (~3,000-3,900 per step at ~2.4 us) are at
most 7-12% (step 49). About half of a warm CPU call was reading activation digits written by
16 threads (one writer each since step 80).

### Sampling before step 151

- Before step 151 a draw was ~1.0 ms (scalar `exp` 0.63, an unvectorized maximum 0.22) and the
  six rows were drawn on six threads, which cost ~1.2 ms to start and 1.45 ms per draw:
  -6.6%.

### The prompt's chunk path at step 58

1,989-token prompt, sclk 6 (wall: README step 53's runs without profiling; parts: `--profile`,
README step 58, which adds ~5%):

| per prompt token | fast | `--canon` |
|---|---|---|
| CPU: routed experts not on a GPU (~40% of expert uses) | 10.4 ms | 15.0 ms |
| GPU: attention core 4.0, attention output 1.4, indexer 1.0, compressor 0.7, shared expert 0.7, q 0.5, router 0.2, the rest 1.1 | 9.6 ms | ~10.3 ms |
| **wall** | **12.0 ms (~83 t/s)** | **16.8 ms (~59.5 t/s)** |

(The router was 1.1 ms per token before its top-k went into one launch, README step 53. Since
step 68 the attention core runs 8 tokens per launch: this prompt at 93 t/s fast, 63 `--canon`.) The two
sides are close in the fast numerics, the CPU now slightly the slower, so halving the GPU's work
alone gains nothing (the table after this one is step 58's; step 211's follows it):

| if | wall per token | t/s |
|---|---|---|
| step 58's profile (fast; 93 t/s since step 68) | 12.0 ms | 83 |
| CPU experts 2x faster | ~11.2 (now the GPU sets the pace) | ~89 |
| GPU work 2x faster | ~12.0 (the CPU sets the pace) | ~83 |
| both 2x faster | ~6.8 | ~147 |

With `--canon` the CPU is the limit (15.0 vs ~10.3 ms): its exact integer kernel costs ~1.5x the
fast one per (token, expert) pair, so only the CPU side helps there.


### Two machines (the model in two halves): measured, then removed

What a second identical machine gave (README steps 110-112), kept here for what it says about
one machine: the cost of the CPU's experts. The code was removed in step 178 (the last commit
with it: `efa4e03`).

Layers 0-19 ran on one machine, layers 20-39 with the head and the draft on a second one; per step
the stream of the verified tokens went over once (64 KB per token) and a few ids came back
(README steps 110-112). Held-out mean **50.9 t/s** against 44.6 on one machine.

- **A 6-token code step** (merged trace, medians): the front's layers 36.4 ms, the stream over
  0.4, the back's layers and head 36.1, the ids back 0.14, the draft 9.35: **82.7 ms** against
  92.9 on one machine. A 2-token chat step: 21.4 + 22.4 + 8.8 = 53.7.
- **What it removed:** die 0's wait for the CPU's experts (26.7 ms of a 6-token step on one
  machine, 0 on both halves there): each machine held ~88% of its half's experts on GPUs (~42% on
  one machine) and 97-99% of the expert uses.
- **What it did not change:** the dense work (48 ms of a step on one machine, ~36 + ~36 there,
  as each half's layers included what used to hide under the CPU's time). So the gain followed
  the CPU's share: +23-27% where a third of the experts ran on the CPU, +8% on chat, +2.5% on Chinese and
  Japanese (1-2 tokens per step),
  0 on a 3,000-token reasoning run whose cache had 97% on GPUs already.
- **The network** was ~0.5 ms per step. A millisecond of the back's work was a millisecond of the
  step: the front waited for exactly what the back took (answers arrived ~155 us after it was done).
- **The machines took turns:** half of the two machines' GPUs was idle at any moment. The draft
  call waited ~1 ms behind the back's commit.


### Traces: the stored comparisons

`scripts/trace_compare.py`'s outputs in `results/trace/`: `results/trace/compare-step58.txt`: the attention
core 14.8 -> 6.0 ms per code verify step, everything else within ~1 ms; `compare-step69.txt`: the
handoffs and the engram fetch of steps 71 and 73; `compare-step73.txt`: the indexer skip of step 74;
`compare-step74.txt`: steps 80-84; `compare-step84.txt`: step 86; `compare-step86.txt`, `-88`, `-98`: steps 88, 98, 104;
`compare-step104.txt`: the fifty steps to step 155, nothing moved.
The traces before step 155's: README steps 51, 58, 69, 73, 75, 84, 86, 88, 98, 105. `--trace`
cost 8-10% then as now (step 86's: 35.28 / 50.08 t/s untraced vs 32.28 / 45.02 traced; README
steps 58, 69, 73, 75, 84, 86).

`results/trace/two-machines/` holds the merged traces of the two-machine runs (README step 112);
the script that merged them, now `results/trace/two-machines/trace_merge.py`, was filed there when that code left in step 178.
