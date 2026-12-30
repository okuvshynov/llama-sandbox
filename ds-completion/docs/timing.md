# Where the time goes

A one-page feel for the numbers: what a millisecond is worth, and what changes if a part gets
faster or slower. Each section says what holds today, with the step or the file a number is
from. Details and measurements: [docs/steps.md](steps.md) (steps cited), what is open:
[the issues](https://github.com/okuvshynov/llama-sandbox/issues).

Generation and prompt numbers are at sclk 6 (the GPU clock level), greedy unless a section
says sampled. The clock: at sclk 6 ~35% of a generated token's time scales with it (step 90);
the rest is the CPU side and HBM-bound GPU work (step 94). Held-out 36.8 / 41.1 / 42.1 t/s at
sclk 2 / 6 / 8 when last swept (step 90; the mean at sclk 6 has risen since). The prompt with
`--prefill-load` (step 233, before step 347 and not swept since): 170 / 203 / 205 t/s at sclk 2 / 6 / 8 at 6,106 tokens; at 1,989
tokens 145 / 162 / 163 with the cache and 130-134 at any level without it (it waits for its
loads).

## Generation (one sequence, speculative decoding with the adaptive cache)

The settings: `--spec --cache-loads 800 --cache-period 8 --split-head` on `placements/study30.txt`
(`scripts/fastest.sh`). A step drafts up to 5 tokens, then verifies the anchor and n drafts in
one forward, and yields the accepted drafts plus one token of its own. The numbers of this
section are step 386's runs of these settings on the 1214 release (`results/timing/run.sh`:
300 tokens per prompt, 350, 206 and 103 where a reply ends by itself; after the cache's
registration), put in tables by `results/timing/step.py` (`results/timing/step.txt`).

The held-out mean and range: the status in [README.md](../README.md) (the speed check's baseline).

    step  ~=  draft (3-8 ms)  +  verify: ~36 ms for one token, ~+8 ms per token after it

**A step, prompt by prompt** (unprofiled; ms per step):

| | tokens per step | draft | verify | step | t/s |
|---|---|---|---|---|---|
| code (cpp-matrix): 39 of 69 steps verify 6 tokens | 4.35 | 6.2 | 67.9 | 74.5 | 58.4 |
| SQL (sql-report) | 4.00 | 6.2 | 68.9 | 75.6 | 52.9 |
| math (geometry) | 3.98 | 6.1 | 60.5 | 67.0 | 59.3 |
| JSON (summary-json) | 3.96 | 6.1 | 64.4 | 70.9 | 55.9 |
| code (py-lru) | 3.85 | 5.9 | 62.7 | 69.0 | 55.8 |
| chat (tcp-udp): 52 of 102 steps verify 2-3 tokens | 2.94 | 5.9 | 50.8 | 57.1 | 51.5 |
| Chinese (zh-travel) | 2.16 | 5.8 | 46.1 | 52.2 | 41.4 |
| Japanese (ja-email): 8 of 90 steps verify 1 token | 2.29 | 5.8 | 45.1 | 51.2 | 44.7 |

So **~4 tokens per step on code and structured text, ~2.9 on chat, 2.2-2.3 on Chinese and
Japanese**.

The table is one run of each prompt, and **the steps of a prompt vary between runs**: the rule
that chooses how many drafts to verify fits its costs to the times it measures while it runs,
so the same prompt can go through other steps to the same output. In two runs of the 8
prompts on the 1017 release five took the same steps and three did not (step 333: cpp-matrix
66 steps at 55.6 t/s and 76 at 53.4); the mean moved by 0.15%.

**What a millisecond is worth:** on the code step 1 ms is 1.3% (0.78 t/s), on the chat step
1.8% (0.90 t/s). For the draft, holding its length and acceptance fixed:

| draft per step | code step | code t/s | chat step | chat t/s |
|---|---|---|---|---|
| 1 ms | 69.3 ms | 62.7 (+7%) | 52.2 ms | 56.4 (+9%) |
| **today (6.2 / 5.9 ms)** | **74.5 ms** | **58.4** | **57.1 ms** | **51.5** |
| twice today's | 80.7 ms | 53.9 (-8%) | 63.0 ms | 46.7 (-9%) |

(A cheaper draft also gets used more: the rule would draft on more steps and verify more, so
the gain at 1 ms would be somewhat larger.)

**Where a verify step goes** (`--profile`, which adds ~5%; medians over the second half of
each run's steps, when the cache has followed the prompt):

| part | code, 6 tokens | | chat, 3 tokens | |
|---|---|---|---|---|
| attention: core, output, q, indexer, compressor, kv | 24.0 ms (out 8.4, core 7.4, q 5.4) | 35% | 18.5 ms (out 6.3, core 5.0, q 4.7) | 38% |
| other dense: shared expert, hyper-connections, head, router, dispatch, engram, sum | 20.3 ms (shared 7.6, hc 5.1) | 30% | 18.1 ms (shared 7.1, hc 4.5) | 38% |
| die 0 waiting for the CPU's experts | 18.4 ms | 27% | 8.6 ms | 18% |
| die 0 waiting for the other dies' experts | 4.1 ms | 6% | 2.5 ms | 5% |
| **verify** | **68.5 ms** | | **48.2 ms** | |

By the tokens verified, the chat prompt: 48.2 / 54.5 / 57.6 ms for 3 / 4 / 5.

- **Die 0's dense work is ~two thirds of a verify step, its wait for the CPU's experts a
  sixth to a bit over a quarter**, with 8% of the (token, expert) pairs on the CPU. That is the second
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
of 700 tokens or more, no expert runs on the CPU, a prompt token costs a few times less and die 0's dense work is the limit:
[prefill.md](prefill.md), "Where the time goes now".)

The CPU and the GPU work on different halves of each chunk at the same time (README step 38),
so a prompt token costs roughly the slower of the two, plus a little:

    per prompt token  ~=  max(CPU experts, GPU work) + ~1-2 ms

Step 211's runs (`results/prefill/1201/`, the plain loop on the fixed placement, `--profile`):

| per token | generation, one plain step | prompt |
|---|---|---|
| the host computing CPU experts | ~21 ms | 13.8 ms (0.143 ms per pair) |
| die 0's own work | ~29 ms | 7.6 ms |
| die 0 waiting for the CPU's experts | (in the step) | 6.9 ms |
| wall | ~50 ms profiled, 45 without | 14.8 ms |

(1,989 tokens; at 6,106 tokens: CPU 11.6 ms, die 0's work 8.3 ms.) Without the profile:
68-69 t/s at 1,989 tokens and 80-81 at 6,106, against 22-23 t/s of
plain generation after the prompt: a prompt token costs about a third of a generated one.
Die 0's work per prompt token: the attention core 1.9 ms, its output 1.35, the indexer 0.8 (1.2 at
6,106 tokens), the shared expert 1.8 (die 0's own experts running beside it, step 213: over 13 layers 1.82 s with them, 0.34 without), q 0.5, the compressor 0.4, hc 0.3. The
CPU sets the pace; dies 1-3 run their experts 10-12% of the time (step 212's traces, `results/trace/prefill/`).
The host issues the fronts for 0.74 ms per token and never waits for a GPU.

**Scale:** a 30,000-token document takes ~6.5 min at ~77 t/s, about a minute with `--prefill-load` (its speed: the status in README.md; 2.9 min at 176 t/s before step 347; it took ~30 min token by token).
10,000 tokens of reasoning take ~3 min at ~57 t/s (the held-out long proof's speed; ~3.4 min
at the held-out mean).

## A request through the server

The server adds nothing measurable per token (it reads lines from a pipe); a request's time is
the engine's (README steps 152-154):

| | |
|---|---|
| the benchmark's request: 1,305 prompt tokens | 23.9 s (55 t/s; the cache's loads running) |
| its reply: 42,960 tokens of reasoning and a tool call | 1,117 s at 38.5 t/s (2.97 tokens per step) |
| a 3,008-token prompt | 40 s (74 t/s) |
| replies on the held-out prompts in `--requests` mode | as single runs (38.9 / 47.9 / 51.2 against 38.9 / 50.8 / 52.0 t/s) |
| the engine ready after its start | "The start" in README's status. The load is 10-13 s of it; the rest is the registration of the expert tensors for the cache, whose rate is set by how the files came into the page cache (step 199); a run that ends first stops it |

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
NEW` lists two traces' spans side by side (stored comparisons: `results/trace/compare-step*.txt`). `scripts/trace_critpath.py TRACE` splits each verify size into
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
runs). A token takes ~20 ms (at the held-out mean); a missed expert costs the CPU ~0.25-0.3 ms on the critical path, a load
~2 ms of one GPU's copy engine in the background.

**What loads cost generation:** not nothing. Loading at 100 / 200 loads/s cost a decode 1-2% / 5%
when only loads were added (README step 30), and the copies share the PCIe links and host memory
with the CPU's expert reads. Letting the cache load ~60% more often (`--cache-min 1`) gained 1-1.6
points of experts on GPUs and lost ~0.7% (README step 59). The tuned rate and threshold are where
loads still pay.

**At startup:** before the first load the 289 GB of expert tensors must be registered with HIP,
in the background (in 64 MB pieces so the rest of the process is not stalled, README step 43);
generation runs meanwhile on the startup placement. `--cache-wait` waits for it, for
measurements. How long it takes, from the page cache and from huge pages: the status in [README.md](../README.md).

Could loads be timed by the experts the next layers will choose? Layer L's router input passed
through layer L+j's router guesses them well (README step 63), but a load needs ~2.9 ms, so it
must start 3-4 layers ahead, where the guesses are weaker: a prefetch simulates to ~2.5% of
decode time at best against a 10% bound for perfect guesses (step 64).

## Memory

Expert slots fill 88% of the four GPUs: 21.9 GB on die 0 and 33.1 GB on each other die, a slot
18.8 MB. Die 0 also holds the dense fp8 weights (6.88 GB), the small weights (1.92),
activations and scratch (0.98), the sequence's state at 65,536 tokens of context (0.50), the
draft's own weights (0.79; its 384 routed experts are 384 slots of die 0's pool, step 123) and
what requests need (0.34, step 320), so the model's experts have 778 slots there against
1,760 on each other die (5 fewer since step 372, for the shared expert's weights and buffers): 6,058 pairs at
startup, 39.4% (the ledger of a run of 2026-12-24, the model in the page cache after a boot's sequential
read). The registration's page tables come out of the 0.75 GB left free on each die: 0.03-0.06 GB in
that run, 0.3-0.5 when the page cache was laid out badly (step 201). The runtime prints this ledger at
startup, with each die's free memory by the kernel's count (step 321).

## Fixed costs

Model load ~9-20 s (from the page cache; minutes if it must come back from disk), expert upload
for a placement 5-30 s, the cache's expert registration in the background (its loads
start only after it; how long: the status in [README.md](../README.md)). For short runs these dominate: a 20-token prompt and 100 tokens of answer
take ~5 s of work after ~20-30 s of startup.

**After a reboot** the page cache is empty, and a run reads what it touches from disk: the
experts once, and the engram table's rows for every new text (1.2 -> 13 ms per verify step,
10-14% of generation speed, three hours after a restart; README step 155). `cat` of the model
files (508 GB, ~3 min) before measuring or serving.
