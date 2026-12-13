# ds-completion plan

Status: **done**, **next** (agreed, in order), **planned** (agreed, later), **idea** (not
decided). Today (sclk 6, 16 CPU threads): `--spec` with the adaptive cache (`--canon
--cache-loads 800 --cache-period 8`) 45.36 t/s mean on the 8 held-out prompts (35.0-56.8; the speed check's baseline, step 316; 44.57 at
step 104; every decode change on the same ruler: `results/heldout-history/`). Prompt processing
93 t/s (63 `--canon`; 1,989 tokens, README step 68; 96-101 and 68-69 at step 211). Where a token's time goes today: docs/timing.md.

What each step found, in a line: [steps-index.md](steps-index.md) (here until step 273).
This file is the list of items with their status, the dated plans ("The testing process", "The product and the tools", "Observability of the
server"), the list of ideas still open ("Further optimization ideas") and "Two machines", kept
as history ("today" inside a dated section means its date).
The plans that have been carried out were removed in step 156: the cost model of 2026-10-27,
the plans for batched verification, expert placement, the adaptive cache, long context and
prompt processing, and the first brainstorm with its sections 1-6. Steps and other documents
cite them, and this file, as PLAN.md ("PLAN.md B0", "PLAN.md 'Adaptive expert cache'": it stood in the
project's directory until step 156); the letters A-G of that
brainstorm are in the items' names below, and the text is
`git show 64f5e05:ds-completion/PLAN.md`.

## Overview

Correctness and the base path

| | item | status | one line |
|---|---|---|---|
| 1 | CPU reference forward (ggml Engine) | done | every module of the reference, gated per layer against the official implementation (steps 1-3) |
| 2 | Exact fake quantization | done | fp8/fp4 rounding at the reference's points, so outputs match to ~1e-7 per layer |
| 3 | ggml GPU path | done, removed | dense part on one die through ggml (6 t/s); superseded by the own runtime (steps 4, 11) |
| 4 | fp8 repack of dense weights (B0) | done | lossless 6.4 GB fp8 file instead of 14 GB bf16 |
| 5 | Exact fp8 GEMV (B1) | done | 311 us per layer vs ggml's 832, bit-exact products |
| 6 | Own HIP decode runtime (D3) | done | every op of a token in our kernels on one die: 9.4 -> ~10 t/s |
| 7 | Exact CPU expert kernel (A3) | done | AVX-512 fp4 x fp8, exact; ~85 GB/s at 16 threads in its benchmark, back to back (0.22 ms per expert in a 6-expert call); in the runtime, after its wait for the GPU, a cold call ~0.24-0.32 ms per expert (README steps 77-82) |
| 8 | Exact GPU expert kernel | done | 4 launches, 4-byte weight decode: 1/2/3/6 experts in 72/110/151/281 us (406 GB/s for 6) (README step 17) |
| 9 | Whole expert layers on GPUs | done, replaced | `--gpu-moe`: 15 layers resident on 4 dies -> 12.2 t/s; superseded by item 15 |
| 10 | Prompt through the runtime | done | frees 14 GB on die 0; prompt 6 -> 10 t/s |
| 11 | Remove ggml's GPU path | done | the runtime is self-contained; no fork HIP build needed |
| 12 | GPU clock sweep | done | dense GPU part 38 -> 29 ms from sclk 0 to 8; level 4-6 is the sweet spot |
| 12a | 16 CPU threads, not 32 | done | 32 starved the host thread and the HIP runtime: every configuration +25-50% (README step 18) |

Speed

| | item | status | one line |
|---|---|---|---|
| 13 | Routing statistics (A0) | done | 30 prompts: fixed hot sets transfer poorly (71% at 128 GB), an adaptive LRU cache reaches 95% with ~11 loads per token (README step 13) |
| 14 | HIP graphs + kernel fusion (D) | started | engram per step + experts mapped at load done (~1%); graphs save little on this ROCm, fusion ~37 -> ~22 launches per layer for ~2-3 ms (README step 12). Step 324, measured again: 436-897 launches per token on the home die at 2.4 us; fusing every chain of short kernels 1-4% by estimate: not planned |
| 15 | Per-layer expert split, CPU and all dies concurrently (A1/EP) | done | `--placement`: fixed set from the study; 17.7-21.7 t/s (README steps 14-18) |
| 15a | Expert path fixes: no die waits for the host; faster small-count kernel; 16 threads | done | oracle bound 16 -> ~25 t/s (README steps 15-18) |
| 16 | Adaptive expert cache (A1 + A2) | done; rate and period tuned (step 50) | `--canon --cache-loads R`: frequency rebalance, held-out `--spec` +28% at sclk 2 (25.6 t/s), 29.1 at sclk 8, outputs identical (README steps 28-33; with steps 50-82 37.16 at sclk 6); tuning: "Further optimization ideas" A |
| 17 | Tensor parallelism, 2-way then 4-way (C1/C2) | planned; step 76 tried wo_a/wo_b over 0-1 (+0.6%, not kept) | split the dense GEMVs over dies: ~-6..10 ms per step, matters once experts are mostly on GPUs |
| 18 | Shared expert by TP, routed by EP (C4) | planned | the dense shared expert splits like any other GEMV under TP |
| 19 | DSpark speculative decoding (E1) | done | `--dspark ... --spec`, output identical to plain greedy; held-out prompts +7% to +33% (geometric mean +22%), oracle placement +19% / +71% (README steps 19-26) |
| 20 | Batched prompt processing (F) | done (steps 37-46, 68: 93 / 63 t/s fast / `--canon`, 1,989 tokens) | README steps 37-38: chunks of up to 512, CPU experts batched, CPU/GPU overlap; byte-identical output: 16.8 -> 51.6 t/s (fast), 17.4 -> 40.0 (canon), 1,989 tokens. CPU and GPU now balanced (~33 s each): step 39 (fp8_gemm, bit-identical): 57.1 t/s fast; now the CPU experts are the limit (30 of 36 s). Options and the expert-streaming estimate: "Prompt processing: where it stands and the options" (a section removed in step 156: `git show 64f5e05:ds-completion/PLAN.md`) (P1-P9) |
| 30 | Expert registration stalls the GPU | done | README step 43: not HIP calls but the memory-map lock: one registration call holds it, any mmap/munmap meanwhile waits (up to seconds for the ~48 GB ranges). 64 MB pieces (copies split at piece boundaries): no stall; registration (~95-135 s) still delays the cache's first loads |
| 21 | Dynamic expert cache (A2) | merged into 16 | item 13 showed recent usage beats fixed sets |
| 22 | Faster GPU fp4 expert kernel | partly done | 287 -> 406 GB/s (item 8); the per-row fp8 activation decode is the next cost; matters little while it overlaps |
| 22a | Router + dispatch fusion, copy only what dies need | idea | the per-layer expert overhead (dispatch, copies, waits) is ~7 ms per token at high hit rates |
| 23 | Weight interleaving for TP (C3) | idea | lay out weights so each die's slice is contiguous |
| 24 | fp8 output head | idea | halves the 2.3 ms head, but is no longer exact vs the reference |
| 25 | Clock level by phase | idea | sclk 4-6 for decode with CPU experts, 8 once GPU experts dominate |
| 32 | Further optimization ideas (2026-10-29) | ideas | cache tuning, the dense part of a verify step and TP, speculation tuning, a faster draft: see the section below |
| 31 | Two machines, the model in two halves | done (steps 110-112), then removed (step 178: the link; step 179: the layer range) | layers 0-19 / 20-39 on two Mac Pros over TCP: held-out 44.60 -> 50.85 t/s, outputs identical. One machine is the scope: "Two machines" below |

Features and limits

| | item | status | one line |
|---|---|---|---|
| 26 | Context above 4096 with the runtime | done | 65,536 by default, 1M with `--max-ctx`; README steps 34-35 |
| 27 | Candidate-block selection (>16k tokens) | done (runtime) | the reference's layer-20 path, checked against its own function; the CPU path still stops at 16k |
| 28 | Full 1017 checkpoint | not needed | item 19 runs from the GGUF; exact references read the release by HTTP ranges (README "Which checkpoint") |
| 29 | Sampling beyond greedy | started | temperature and top-p for a minimal server (the person's benchmark). Step 148: the sampler as a library with its test. Step 149: `--temp`, `--top-p`, `--seed` in the plain loop, one seed one output on any placement. Step 150: the speculative loop samples too (the plain loop's outputs; held-out mean 41.8 t/s against 44.8 greedy, not with `--remote`). Step 151: that loss was the draws (~1 ms each and the threads' start); a vector `exp` and draws in turn: 43.1 t/s against 44.9 greedy. Step 152: `--requests`, the engine's side of the server (prompts on stdin, each on an empty context; `docs/requests.md`). Step 153: the HTTP front, `server/ds_server.py` (Anthropic Messages; the model's `encoding.py` renders and parses): the benchmark's script runs against it unchanged. Step 154: a request whose client left is cancelled (`SIGUSR1` to the engine). Sampling with `--spec` on two machines, long listed as open, went with the two machines (step 178). Next: the person's samples, the OpenAI endpoint if wanted. Greedy loops on some long reasoning (README step 48) |
| 33 | Observability of the server | started (steps 1-3 of 4 done, steps 164-166) | a metrics page in the Prometheus format, the engine's choice of context in the protocol and the log, a log of requests as JSON lines: "Observability of the server" below (README step 162) |
| 34 | The product and the tools | the three small steps done (steps 169-171), `fakequant` in two (172), the CPU path as its own program `ds-ref` (173). Open: where `ds-test` belongs, directory moves, a tokenizer without libllama | say and then make true which code is the product and which checks or measures it: "The product and the tools" below |
| 35 | The testing process: the same guarantees in less time | done as a split (steps 186-190): `unit`, `default`, `speed`, `complete`; each to be improved | a full pass is ~3.5 h, most of it loads of the model, with overlapping runs and comparisons written by hand per step: "The testing process" below |
| 37 | Prompt processing, again | in progress (2026-12-01; measured in steps 211-214; `--prefill-load` in steps 215-233: 134-203 t/s with `--canon` against 69-84) | a prompt token costs a fifth to a third of a generated one, the CPU's experts set the pace in both numerics and dies 1-3 are nearly idle: "Prompt processing, again" below |
| 36 | The load, rethought | planned (2026-11-23; measured in steps 199-200); the person tests by hand first | a start is 12.9 s of load where the bus allows ~5, and then the cache waits 75-285 s for a registration its loads do not strictly need: "The load" below |
| 38 | The code's hard places | in progress: the long functions cut in steps 275-300; the list of what readers found confusing is `docs/confusing.md`, tracked since step 301 (26 items since step 317, which read it again; closed: 7, 8, 9, 11, 13) | each item closed when its invariant is a type, an assertion or a comment at the place of use; names and comments first, then small changes with the same bits, then the changes of design one at a time |

## Prompt processing, again (2026-12-01)

Measured in step 211 (`results/prefill/1201/`). The earlier round (steps 37-46, 66-68, 98) and its
options P1-P9: `git show 64f5e05:ds-completion/PLAN.md`, "Prompt processing: where it stands and
the options".

**Where it stands (step 233):** with `--prefill-load` 134 t/s at 1,989 tokens, 203 at 6,106 and 176 at 30,504 (`--canon`; 162 and 202 with
the adaptive cache); die 0's dense work is the limit (4.4 ms per token), dies 1-3 are busy 60-64%. How it works: [prefill.md](prefill.md). What is open: the list at its end.

**At the start (step 211, the chunk path):** 96-101 t/s fast and 68-69 with `--canon` at 1,989 tokens, 104 and 80-81 at 6,106, against
22-23 t/s of plain generation. Per prompt token the host computes CPU experts for 9.2 ms (fast)
or 13.8 ms (`--canon`), die 0 works 6.8 or 7.6 ms and waits for the CPU 3.2 or 6.9 ms. Dies 1-3
hold 60-66% of the expert uses and are busy 10-12% of the time with `--canon`, 16-20% fast (step 212's traces). The cache, as it is, hardly
moves that share during a prompt (60 -> 62% with ~3,000 loads).

**The steps, in the order proposed:**

| | step | expected | check |
|---|---|---|---|
| 0 (done, step 212) | traces of a prompt chunk, as generation has them: the halves named, the CPU's experts and the host's calls as spans, die 0 on the host's clock; `scripts/trace_prefill.py` reads them | the picture of one chunk: the two halves, what each die does when, where die 0 waits | read against `--profile`'s sums: the same within 2% |
| A | the cache adapts between prompt chunks: its planned loads finish at a chunk boundary, usage counted over the prompt so far | the model on a 6,106-token prose prompt: pairs on the CPU 37% -> 13-15% with 3,400-4,200 loads, 8-10% in the later chunks (`cache-sim.txt`). Then die 0 sets the pace: ~105-110 t/s `--canon` (from 80), ~115-125 fast (from 104); less on a 4-chunk prompt, whose first chunk gains nothing | `--canon` outputs byte for byte; a second routing log (code) through the model first; `default` |
| B | die 0's work, which is the limit after A: the indexer batched (one token per launch, growing with the context), die 0's own experts off its dense stream (step 213: the shared expert's group is 2.10 / 1.38 / 0.34 s with 1,440 / today's / no experts on die 0, in both numerics: not a slow canonical kernel), the attention core past 8 tokens per launch | each a part of 7-8 ms per token | every output identical; `--profile` |
| C | the dense work on several dies (layers in a pipeline over the four dies) | the only step past ~140 t/s; the largest change | after B |

**The bound on A** (step 213, an experiment: the first 15 layers with every expert on a GPU, no CPU work): 1.3-1.5 times
today's placement with `--canon`, 1.15-1.36 times fast; scaled to 40 layers ~107-112 and ~121-129 t/s, and ~156 fast with
die 0 holding no experts (13 layers on dies 1-3; `--canon` loses there, three dies do not keep up). Die 0 is then busy ~90%
of a chunk: its dense work is ~0.15 ms per token and layer, ~6 ms for 40 layers, ~166 t/s. Past that only B and C count.

**Another layout for the prompt** (the person, 2026-12-01; estimates and four experiments in step 214). The prompt layer by
layer (all its tokens through layer L before L + 1; ~82 KB of residual stream per token kept between layers), so that a layer's
experts can be on the GPUs whole while it runs and the next layers' load over the bus meanwhile. Three ways to use the dies:

| | layout | per token and layer | 6,106 tokens | limits |
|---|---|---|---|---|
| 1 | a sliding window with expert parallelism: die 0 the dense work, dies 1-3 a layer's experts, the missing ones of L + 1 streaming in | 0.16 ms fast, 0.22 `--canon` (measured on 13 and 3 layers) | ~39-55 s | one die's dense work: ~156 t/s fast, ~110 `--canon`; keeps the decode placement |
| 2 | the dies one by one: each holds whole layers and does all of their work, a die one chunk behind the die before it | 0.39-0.40 ms on one die, four dies at once without loss (measured): ~0.10 | ~25 s (~245 t/s), both numerics | the bus: 289 GB once, ~11-14 s; the decode placement put back after (~7 s) |
| 3 | the cards as pairs: one die dense, its sibling the experts | ~0.23 ms (the one expert die) | ~39 s | no better than 1, and the reason for it (a load next to a computing sibling) costs ~2.5% |

Measured for these (step 214): a die loses ~1% of a 39 s prompt while 21.7 GB uploads run again and again to its sibling, to
the other card or 7.2 GB at a time to itself (~2.5% and ~5% while one is in flight); an upload runs at 8.7 GB/s to one die
whether or not its neighbour computes, 27 GB/s to four; four layers fit on a die (2.7 GB left). So a die can load its next
layers while it computes, and layout 2 is the one to try. Today's path stays the faster below ~1,000-1,500 tokens.
Not measured: the residual stream handed from die to die per chunk; the engine's own loader beside its compute in one
process. The first code, whatever the layout: the prompt layer by layer in the engine, `--canon` outputs byte for byte (done, step 215:
`--prefill-layers`; 1-3% slower with `--canon`, 4-10% fast, from the stream's way through host memory). Then, in small steps: a layer's
missing experts loaded before it runs and dropped after it (no CPU work in the prompt, the dies as today; done, step 216: `--prefill-load`,
97-99 t/s `--canon` and 120 fast, die 0 busy for the whole prompt; step 219: die 0's experts loaded onto dies 1-3 too and the `--canon` copy back in order, 119-130 t/s in both numerics; with the adaptive cache: steps 230-231; a least length of 700 tokens, below which the chunk path runs: step 232); the dense work of a layer
on the die that holds its experts; the dies one after another, a chunk apart.

**Not again:** experts streamed inside a chunk (step 44: loads 3x slower next to the dies'
compute; dropped as too complicated), chunks of 1,024 (step 46: slower).

**Limits of the model in A:** one prompt of prose; which experts die 0 holds is approximated (its
static share is 37.1%, the records say 34.6%); the cost of the loads themselves (3-4 s at ~1 ms
each) and of rarer experts on the CPU (fewer tokens per expert, more per pair) is not in it.

## The load (2026-11-23)

Measured in steps 189, 199 and 200 (`results/register/`). Nothing below is built; the person
runs tests by hand before any of it starts.

**Today, with a well-filled page cache:** start and mapping 1.3 s; dense weights, small
weights and the draft to GPU 0 4.7 s (8.7 GB); the placement's 6,097 experts 7.0 s (114.6 GB at
18.5 GB/s); "loaded in" 12.9 s. Then the registration of the 289 GB of expert tensors in the
background: 75 s when the files came into the page cache by a sequential read, 285 s when the
engine's page faults brought them in. The cache starts no load until it ends. Exit 4.5 s.

**What the machine allows:** 27 GB/s to the four dies (two PCIe 3.0 x16 slots, two dies each;
step 30, at sclk 2): 57 GB and 66 GB per card in 4.2 s and 4.9 s. Registration: 1.0-4.2 GB/s
on page-cache pages by their layout, 4.8 on our own 4 KiB pages, 9.7 on 2 MB huge pages.

**Three things a start has to reach, each with its own need:**

| | needs | today |
|---|---|---|
| able to generate | the dense weights on GPU 0; the CPU kernel reads every expert once the files are mapped | after the whole load, 12.9 s |
| full speed | the placement's experts in their slots | the same moment |
| the cache adapts | loads: direct from registered memory, or by a host copy to a pinned buffer (same rate, 2-3 times the CPU per load) | after the registration, 88-298 s |

**The steps, in the order proposed:**

| | step | expected | check |
|---|---|---|---|
| A | The cache's loads from the first token: the copying path for an expert whose memory is not registered yet, the direct path once it is (the loader already knows per piece) | no correctness check waits for the registration: 47 of `complete`'s 63 starts go from 88-298 s to ~13 s | `default`; `speed` before and after with `--cache-wait` kept there; the speed of the first 75 s of a process measured, since the copying path costs the CPU expert kernel (step 30: noticeable at 400 loads/s; a 300-token run starts ~630/s) |
| B | The upload at the bus rate: two threads per die or direct transfers, and the dense weights to die 0 while experts go to the others | "loaded in" 12.9 -> ~6 s | `default`; the load's phases timed again (`results/register/ts.py`); the bus rate measured again at sclk 6 first |
| C1 (done, step 204: `scripts/model_cache.py`, by shard, only below 2 GB/s; the engine's own line is not done) | The registration short by the page cache: a script that drops the model's files from the cache and reads them back sequentially (3 min, no root), run by `check.py speed` and `complete` at their start; one line from the engine when it registers below ~2 GB/s | 285 -> 75 s per start whatever filled the cache | one start before and after |
| C2 | The same by a copy that outlives the process: the experts once per boot in shared memory on huge pages | ~30 s; needs root once per boot (`shmem_enabled`), a second loader path, and the logits checks on it | only if 75 s is still too long after A. Step 323: done as an option, with whole files in the hugetlb pool and no second path: 27-29 s |
| D | Generating before the upload is over: the placement as the cache's first target, the CPU serving what has not arrived | the first token at ~3 s instead of ~6 | left unless wanted: ~4 s for the most code touched |

**Open questions the hand tests may answer:** whether the page-cache layout explains every
boot's rate (step 199 has two points and an inferred mechanism); what the copying path costs at
the cache's real rate; whether the exit's 4.5 s matters to anyone.

Apart from this item: the two crashes of step 198 in the ROCm runtime (the exit abort; the
segfault at a loader thread's first allocation), which may be one fault of concurrent
allocation from the loader threads. B changes that code, so the test of it (stages created one
at a time, many starts) belongs before B.

**After step 201** (`docs/registration-and-stalls.md`): the registration is not needed for correctness and holds 330-540 MB of
page tables on every die, die 0 included. Before A or C2: the engine measured with pinned-only loads (chat, code, a long
prompt). If the registration stays: below HIP, for dies 1-3 (~10-31 s instead of ~39-100, extrapolated). The reserve of
0.75 GB per die is mostly those page tables and stays.

**After step 322:** registered pages are not pinned. When the kernel migrates or reclaims one, every queue of the
process stops until all is mapped again: 56 and 51 s under memory pressure, nothing in a normal run. Pages of the
hugetlb pool are not reclaimed or compacted: one more reason for C2.

**After step 323:** C2 tried whole, without a second loader path: all nine shards in a hugetlbfs directory
(`scripts/model_hugepages.py`, root once per boot), the engine unchanged. Registration 27-29 s, loaded in 41 s, page
tables 0.02-0.05 GB per die, outputs and speed the same. An option (`DS_MODEL`), not the default. Open: the pressure
test of step 322 on it; whether it becomes the default, and the reserve then; the pool reserved at boot. With it A
matters less (41 s where it aimed at ~13) and C1 not at all.

**After step 325:** a bound for the expert cache's start: the 8 held-out prompts from their own rankings (in-sample)
run at 56.4 t/s against the default's 45.4 (+24%; +3% to +43%), with 2-3.5% of the routed experts on the CPU over the
whole reply where the default has 20% in its first fifth and 8% in its last. The cache on top of the right start
loses 3%. Open, not planned: a start a request could have (from the prompt's own tokens, or by kind of prompt).

**After step 326:** a report of what is unused (`results/unused/`): 16 includes, one device function, four kernel
parameters, two Python imports; no unused function, object or field; removed in step 327. Talked
about and not started: complexity through clang-tidy (`readability-function-cognitive-complexity`, `-size`),
clang-format fitted to the present style, ruff for the Python.

## The testing process (2026-11-22)

The current state, test by test, with terms, needs and times: [testing.md](testing.md) (step 184).

**Why.** After the two-machine code left, gating three commits took ~3.5 h of runs (steps
179-181). A run is ~140 s of load for ~8 s of generation; several runs repeat each other; each
step wrote its own comparison code, and one of them raised a false alarm (step 181).

**What overlaps** (to confirm by reading the matrices side by side):

- the eight held-out greedy `--spec` runs: `results/cleanup/heldout.matrix`, and the `greedy`
  configurations of the two sampling matrices;
- per layer and end to end on one golden set: at 20,000 tokens 32 min and 9 min; the logits'
  bytes are the sharper check, the table says where a difference starts;
- the CPU reference tables after a change that touched only `hip/`;
- a session against stored bytes, and again against fresh runs on the whole conversation
  (10 loads for what the stored bytes already hold);
- each sampling property on three prompts.

**Decided (the person, 2026-11-23, after `docs/testing.md`).** The aims: simplicity and speed
of iteration, and no choosing of tests per change, because that is where mistakes happen. So a
few fixed runs, each one command of `scripts/check.py` with one verdict:

| run | when | what | time | state |
|---|---|---|---|---|
| `unit` | after every change | no model files: the rounding ops, the sampler, the selection kernels, the batched kernels, the server against a fake engine | 30 s | done, step 186 |
| `default` | after every change | the model, loads kept to a minimum. Two verdicts: logits against stored bytes on golden token sequences (`ds-test --e2e`: a 12-token set and a long prompt; it starts in seconds); and the product's outputs in one load: one engine with `--requests` and the full configuration (placement, cache, draft, speculation, `--canon`) takes the held-out prompts, a sampled seed, a conversation that goes on, each reply's hash against a manifest in git. One short `-i` session in a fresh process for the two paths `--requests` does not take | ~5.5 min | done, steps 187-188 |
| `speed` | when a change is about speed (small gains were the common case) | the held-out prompts' tokens per second in fresh processes, as the documents quote it: the second repeat's mean against `tests/data/speed/baseline.tsv` (2%: slower fails, within is "the same"); every output the stored bytes | 36 min, ~28 of them the registration of expert tensors for the cache (step 189); 16 min at step 210, a start's load 47 s | done as it is measured today, step 190 |
| `complete` | overnight, and before anything is called done | `default`, then: the 20,000-token logits, the request test in both modes, six sessions and ten single runs, the three sampling matrices, a long prompt from a file, and `speed` | ~4 h (72 min at step 210, right after a boot) | done, step 190 |
| localizers | only when a verdict failed | the per-layer table, per token, near-ties, traces: not part of any run; a failed check prints the command to run next | | the hint is in `check.py`'s output |

What this needs, in the order of work: the expected logits and the token ids of the golden
sets in git (a few MB; the 73 GB of golden tensors stay outside, for the localizers); a
manifest of expected hashes; the request test's engine as the default run's second part; the
load itself (139 s) looked at, since it is the floor of `default` and most of `speed`.

Known limits of `default`, accepted: no context past 16k tokens (the 20,000-token set is 9
minutes: `complete`); its speeds are of one process with an adapted cache, comparable between
default runs only; stored logits are bytes of one toolchain, so a ROCm or compiler change is
decided by `complete`'s comparison with the reference and then stored again on purpose.

**To improve, now that the runs exist** (the person, 2026-11-23: iterate after the split is in place): the
registration (loads before it is complete; step 189) and with it `speed`'s 36 minutes; `complete`'s
repeated runs (the held-out greedy runs appear in `speed` and in a sampling matrix; a session and
its ten single runs); the draft against the reference as a check with a verdict; the code
findings of step 182's review.

**The second round (the person, 2026-11-25).** Keep the four runs and all they cover; make each
faster and a check easier to add. Reviewed: `complete` starts the engine 69 times with
`--cache-wait` (5.7 of step 198's 6.7 hours are those starts), and what varies between most of
those runs can vary per request. In order:

| | step | state |
|---|---|---|
| 1 | no start at the slow registration rate: the page cache prepared before the checks | done, step 204 |
| 2 | many checks on one engine: a library for a `--requests` engine (`tests/engine.py`) and a table of cases (configuration, request, prompt, the key of the expected ids); `check.py` starts each configuration once. Six configurations cover today's runs: the fastest one, the same with `--spec-n 5`, the plain loop on two placements and with the cache, and the `-i` sessions. Moved one at a time: the held-out sampling matrix first (16 starts; done, step 205: `tests/cases_check.py`, 2 min 14 s), then `outputs`' requests as 14 cases of `default` (done, step 206: `complete` starts that engine once), the other two matrices (done, step 207: 27 cases, four more configurations, two fresh runs kept for the command line's flags) and the ten single runs (done, step 208: ten cases with a check of the reply's bytes). Two or three fresh runs stay for the command line's `--temp`, `--top-p`, `--seed` and plain `-p` | done, steps 205-209; `complete` whole: all passed, 72 min (step 210) |
| 3 | `speed` on one engine, with a request that puts the cache back to the placement: to be shown equal to fresh processes within the 2% first | idea |
| 4 | loads from the first token (item 36, A): `default` ~5.5 -> ~3.7 min | planned with item 36 |
| 5 | a check of many starts and exits, for the two crashes of step 198, which fewer starts would meet less often | later (the person) |

Not worth it for the checks: the model on huge pages (item 36, C2). After step 2 about 11 starts wait, and the checks would run on pages the product does not use by default.

**A rule from the description** (step 185; testing.md 3.6): a tier runs verdicts (bytes, hashes, a test's
exit code); what says where a difference is (the per-layer table, per token, the traces) runs
when its verdict fails. Where a verdict has nothing behind it (a hash without the ids), the
record or the tool should keep enough to find the first difference.

**To check first:** that outputs through `--requests` are the fresh process's bytes on all
held-out prompts (with `--canon` they should be: the output does not depend on the cache's
state); what cannot vary per request (the placement, `--spec-n`: their own loads); why the
load takes ~140 s and why it was ~116 s at step 151.

## The product and the tools (2026-11-21)

**Why.** The project grew from experiments, and the code that serves requests stands among the
second implementation, the tests and the benchmarks. All of them stay; what is missing is a
line between them that a reader, a build and a packager can rely on.

**The rule.** The product is what runs under `scripts/serve.sh`: `ds-completion --rt`, the
server, `fp8pack`. What checks it (the CPU reference path, the tests, the Python reference) and
the tools (benchmarks, measurement scripts) may depend on it; it should not depend on them.
The map, file by file: `docs/overview.md`, "Code map".

**Small steps, each its own commit, none changing what a program computes:**

| step | what | status |
|---|---|---|
| 1 | the map in `README.md` and `docs/overview.md`, with the places where the rule does not hold yet | done (step 169) |
| 2 | Makefile targets: the product alone, the tests, the benchmarks; `all` stays everything | done (step 170): `make product`, `make tests`, `make tools` |
| 3 | `engram_rows` and `Taps` out of `src/forward.h` into a header of their own, so `hip/` includes nothing of the reference path | done (step 171): `src/engram.{h,cpp}`, `src/taps.h` |

Checked after 2 and 3: the programs build, the short gate and a held-out prompt give the same bytes.

**Deferred until those are done** (each is a decision, not a cleanup):

- `src/fakequant.cpp` in two files (the runtime's host functions; the reference path's graph ops): done, step 172.
- `ds-completion` without `--rt` as a build option or a program of its own (done, step 173: the
  program `ds-ref`; the person chose a program): a serving build would
  then take only the tokenizer and the GGUF reader from llama.cpp (it uses only those; ggml is
  still linked, it comes with `libllama.a`). Is the CPU-only mode part of
  the product? **Decided (the person, 2026-11-21): no, it is a reference tool.** Step 173
  took it out of the product's binary, as a program of its own.
- Moving directories (`src/forward.*`, the analysis scripts): it breaks paths the documents and
  the results' headers name; the moment for it is a move to a repository of its own, if that comes.
- Where `ds-test` belongs: it gates both paths.

## Observability of the server (2026-11-19)

Item 33. From a review of `server/ds_server.py` and the `--requests` loop in
`apps/ds_completion.cpp` after step 161 (README step 162); nothing is built. Two aims: numbers
to watch while the server runs for days (a metrics page), and enough in the logs to say why a
prompt did or did not go on from the context.

**What there is.** The server writes one line per request to stderr (mode, prompt tokens, kept,
prompt seconds, t/s, the wait for the engine, the stop reason) and a progress line every 30 s;
`--dump DIR` writes the request, the prompt, the raw reply and the message. The engine's
protocol has `kept` in its `prompt` line and `kept`, `saved` and the two times in its `end`
line; its own lines per request (speculation, routed experts, speeds) go to the same stderr.

**What is missing.**

- The choice of context cannot be seen. The engine computes how many tokens the prompt shares
  with the context and with the saved point, and takes one of three ways (goes on from the
  context, returns to the saved point, starts empty); it prints `kept=N`. When a prompt does
  not go on, nothing says where the tokens part.
- The server does not read `saved`: a point being set or ended is in no log.
- `GET /health` answers ok without looking at the engine. With the engine gone every request
  is a 500 and the health check is still ok.
- `--dump` writes completed requests only: not the cancelled ones, not the failed or refused.
- The time to the first token is not taken (only when the engine accepted the request).
- The log lines have no time of day, and the engine's lines no request number.
- `--record` is refused with `--requests`, so the record's counters (the speculative loop's
  totals, the routed experts, the cache's loads, bytes read from storage, the GPU clock) are
  not available for a request.

**The steps, in order, one commit each.**

1. **Done (step 164).** **The engine's choice of context, reported.** In the `prompt` line: `ctx=` (the context's
   tokens), `common=` (how many of them the prompt starts with), `how=continue|saved|empty`.
   One stderr line per request with the same; when the prompt parts from the context before
   its end, the index of the first token that differs, the id on each side, and the text of a
   few tokens around it on each side. Both tests read the protocol's lines as key=value pairs,
   so new fields do not break them; `tests/requests_test.py` gains checks of the
   new fields on the cases it already has. First because it is the only step that gives what
   cannot be had today: the others put together what is already logged.
2. **Done (step 165)**, but for `ds_context_tokens`, which waits for step 4 (the server cannot tell
   it exactly from what the engine says today); `ds_engine_load_seconds` was added.
   **`GET /metrics`** in the Prometheus text format, written by hand (the server uses only the
   standard library), from what the server already knows. It does not take the engine's lock,
   so it answers while a request runs. `/health` looks at the engine's process. Tested with
   `tests/fake_engine.py`.

   | metric | kind | labels |
   |---|---|---|
   | `ds_requests_total` | counter | `outcome`: ok, cancelled, bad_request, engine_error |
   | `ds_stop_reason_total` | counter | `reason`: end_turn, tool_use, max_tokens |
   | `ds_prompt_tokens_total` | counter | `kind`: run, kept |
   | `ds_generated_tokens_total` | counter | |
   | `ds_prompt_seconds_total`, `ds_generation_seconds_total`, `ds_queue_wait_seconds_total`, `ds_first_token_seconds_total` | counter | |
   | `ds_context_total` | counter | `how`: continue, saved, empty (from step 1) |
   | `ds_reply_parse_failures_total`, `ds_stream_mismatch_total` | counter | |
   | `ds_engine_up`, `ds_engine_busy`, `ds_requests_waiting` | gauge | |
   | `ds_context_tokens`, `ds_saved_point_tokens` | gauge | |
   | `ds_start_time_seconds` | gauge | |

   No histograms for now (the person, 2026-11-19): nothing collects the metrics yet, and one
   request runs at a time. Speeds are ratios of the counters (generated tokens over
   generation seconds).
3. **Done (step 166).** **A log of requests as JSON lines** (`--log FILE`): one object per request with the time,
   the request's number and message id, every field of today's summary line, `saved`, how the
   context was reached and the time to the first token. The time of day on the stderr lines;
   `--dump` also for cancelled, failed and refused requests.
4. **More of the engine in the `end` line**, for a second set of metrics: the speculative
   loop's steps and accepted drafts, the routed experts on GPUs and on the CPU, bytes read from
   storage (step 155's cold page cache would have shown at once), the GPU clock setting (a
   level, or auto after a reboot). The same numbers `--record` writes, so the code that takes
   them is shared with it.

**Not decided.**

- A comparison of texts in the server (the last prompt and reply against the new prompt: which
  message differs first). Easier to read than token ids, but the tokens are what the engine
  compares; only if step 1's line is not enough.
- The request number in the engine's stderr lines: it needs the number in the request's header
  (a new field of the protocol).
- Setting up a collector (Prometheus) and what to draw: the person's, after step 2.

## Two machines (2026-11-12; removed 2026-11-22)

**Removed** (the person, 2026-11-22; README step 178): for this model and this hardware the aim
is one solid, well-tested and clear single-machine implementation. The two-machine path gave
+14% on short runs and nothing on long ones, was not parallel, was a second branch in every call
of the runtime, and was the least tested path (nothing after step 112 ran on it: not sampling
with `--spec`, the server, records). In three commits: the link (`--remote`, `--serve`,
`src/peer.h`; step 178), the layer range (`--layers`, `--teacher`, the stream in and out; step
179), a last read of the code and the documents (step 180; most documents moved with the two code steps). The last commit with all of
it: `efa4e03`; with the layer range: `519ffd4`. The measurements, the traces and the two
scripts stay under `results/split/` and `results/trace/two-machines/`. What follows is the text
as it stood, for what it says about one machine (the CPU's experts are what a second machine's
GPU memory bought).

**Was done** (README steps 110-112): a second identical Mac Pro; the model cut at layer 20, the only
cut where nothing but the residual stream crosses (compressed caches and index picks stay within
each half; the engram is in the front, the draft and the head in the back); the halves as two
processes over TCP (`src/peer.h`), the front driving; one merged trace. Held-out mean 44.60 ->
50.85 t/s, outputs identical.

**What the split is and is not.** It is GPU room: each machine holds ~88% of its half's expert
pairs (42% before), so the CPU's experts (26.7 ms of a 6-token code step) are gone from both
halves. It is not parallelism: a 6-token code step is front 36.4 ms, then back 36.1 ms, then the
draft 9.35 ms, and one machine idles throughout. A long reasoning run, whose cache already had
97% of the uses on GPUs, runs at the same 57.0 t/s.

**Ideas, none pursued (closed with the removal):**

| idea | what it could give | what it needs |
|---|---|---|
| The draft without waiting for the commit | ~1 ms per step (the draft call queues behind the back's commit, which seeds the draft's rings) | the verify answer carrying enough for the back to commit and draft at once (the back can apply the accept rule itself), or the seed done lazily |
| Overlap between the halves | up to the smaller half of a step: the front runs the next step's layers 0-19 while the back runs this step's 20-39 | the next step's tokens before the back's answer: a guess (the drafts all accepted, the next draft from the back). Steps 106-107 measured such guesses on one machine: right 25-45% of the time, and a draft made without fresh states is weak. To be estimated from the two-machine logs before building |
| The dense part over each machine's idle dies | each half's ~36 ms is one die's dense work | this machine's XGMI pair is not on the second; attention split by heads was studied (step 76) |
| A cache budget per half | the cache was tuned for one machine (800 loads/s every 8 tokens) | a sweep; not parameter tuning for its own sake, since the split changes what is worth loading |
| Sessions and serving on two machines | `scripts/chat.sh` and a server use one machine | the back serving more than one front in a row (a reset of its context), a launcher |

## Further optimization ideas (2026-10-29)

From the verify-step breakdown with the cache (README step 33: per verify step + draft ~122 ms
at sclk 8: dense part ~64%, CPU experts ~20%, draft ~10%, GPU experts ~3% visible). Brief; each
needs its own measurement first. Order (then): after long context (README step 34).

**Decode profile (README step 49, sclk 6, the cache warm):** a verify step is 62 ms (chat, 2
tokens) to 134 ms (code, 6 tokens); the GPU waits 25-38% of it for the CPU's experts (~0.3 ms
each, the single-token kernel reading at ~63 GB/s); then the attention core (per token, ~10% on
code), the router (~4%), launches (at most 7-12%), the small-batch fp8 kernels (~5%). Order:
the CPU's misses first (fewer: cache tuning, A; cheaper: the single-token CPU kernel's memory
bandwidth), then the batched attention core.

**Done since (README steps 50-52):** the CPU kernel's preparation in parallel (+2.6%), the cache
at 800 loads/s and every 8 tokens (+5.6%; held-out mean 30.3 t/s at sclk 6), a per-layer miss
histogram (cost is linear, ~0.27 ms per distinct CPU expert, little hidden: the hit rate is the
target), `--trace` for Perfetto, and a prefetch of the next layer's likely CPU expert measured
and not built (the guess is right ~20-28% of the time).
Steps 53 to 272, one line each, stood here until step 273: they are in
[steps-index.md](steps-index.md), with every later step.

**Triage (2026-11-07, after README step 90).** A 6-token code step (~89 ms traced): die 0 waits
~25 ms for the CPU's experts (the part the GPU clock does not touch, step 90), die 0's dense front
~54 ms (fp8 GEMVs ~25), the draft 8.4, the tail after the CPU's rows 6.3; outside the layers ~2-3
ms untraced (step 89). Die 0 and the CPU still take turns.

Promising, in order:
1. Tried (step 91, not kept): +1.6% with all layers as a copy in RAM, too costly for the gain.
   Only as a repacked expert file that is the only source (the GPU loader reading it), if ever.
2. Closed (step 92, simulated): a vocabulary subset for the draft's head loses at every size.
3. Closed (step 94): verify halves double die 0's weight reads (+~30 ms per code step), more
   than the CPU's 25-30 ms they could hide.
4. Done (step 97): the tail was the dies' worst-case copies, not their loads: 3 rows per token
   first, the staged block in one copy, +2.1%. With it the compressor batched (step 98, +1.3%).
   The review's leftovers (step 99): hc kernels fused, the compressor's state per chunk (prompt
   +1.1%, decode 0), a gather stream per die: tried, not kept; the draft's head in fp8 waits for
   the multi-input fp8 kernel.
5. A simulation of ~190 more slots on die 0 (`results/cache_sim.py`): what a draft-expert cache
   would buy, before building one.
6. Commit's 0.86 ms wait: the draft's window seeded for all kept tokens at once (~1%).

Step 101: the fp8 matrices with rows a multiple of 4096 bytes apart had read at half speed
(cache collisions); padded by 64 bytes: +2.4%. Step 102 closed the same check elsewhere: only the
router gains (padded), the head, hc projection and expert slots do not. It also found that a
launch of 2017-2048 waves takes ~48 us whatever it does (`bin-hip/bench-wave-slots`): the light
ones (compressor, a 4-token quantize) go out as two launches, +1.0% together. Query B and output A,
on multiples of 2048 waves, do not pay for it (step 103).

Done (step 104, +1.3%): the fp8 GEMVs at 3-8 tokens on 16 / 32 physical lanes carrying the 64
partial sums; attention output A 113 -> 79 us at 6 tokens. The runtime gets what the bench
measured (step 105). Left there: the prompt kernel on the large matrices, 2-token calls.
Was: the fp8 GEMVs at 6 tokens (step 101's probe: the multiplies fit, the
activations' loads per lane and step are the cost; a kernel that keeps the 64-lane order of
additions on an 8- or 16-lane work split; local variants failed in 65 and 75; step 103: at
several inputs a launch just over a multiple of ~512 waves pays a whole extra round, query A
640 waves, the shared expert's gate / up 1152, down 640: ~1-1.5% of a step in those tails);
drafting ahead while the verify runs: estimated in step 106 at ~+1-2% (the guess holds in 25% of
steps, the draft needs the verify's last layers, code steps have no sixth guess); not built.

Speed round of 2026-12-05 (steps 307-310): +2.1% from three changes of order and batching (the dies' copies by the counts from a thread of their own, the batched compressor in verify steps, the draft's seeds in one pass and its routed experts on the second stream); not kept: the CPU kernel's arithmetic (it is bound by memory), OpenMP's settings; `scripts/ab.py` resolves ~1%.

Backlog (less likely): cache policy tweaks (59 lost; 63-64 2.5% simulated), an LLC prefetch (77:
x1.2 ceiling), CPU micro-fixes around the idle gap (78, 79, 81), load pacing (85), attention over
dies 0-1 / TP (76: +0.6%), small-op fusion (65: launches not the limit), speculation tuning and
trees (94% of the hindsight bound), the fast path's activation (held-out runs `--canon`), PGO and
compile-time shapes, the batched indexer (long context), die 0's staleness metric (long runs).

**A. Tuning the expert cache** (the CPU experts' ~25 ms)
- Hysteresis: a newcomer must beat its victim by a margin, so the cache settles in long runs
  instead of churning at the noisy boundary; window length / decayed counts; the default rate
  (100-200 loads/s). Simulate first (`results/cache_sim.py`), then live.
  Step 325: started from a prompt's own ranking the cache as tuned loses 3% (misses 2% -> 5% over a reply).
- Place newcomers so each layer stays spread over the dies (today a newcomer takes its victim's
  slot).
- More slots: compressed caches in fp8/fp4 (part of "Long context") and anything else freed on
  die 0.
- The fast path's activation (`fq_fp8_host`, scalar, written in parallel 8-block tasks): the
  canonical path's step 80 (AVX-512, one writer per token / pair) has no fast-path counterpart;
  the CPU's fixed per-layer latency (~0.03-0.04 ms after the idle gap, step 81).
- Hardware (discussed, not planned): DDR5 or a multi-socket box with experts striped by rows
  across sockets (exact under the canonical numerics).

**B. The dense part of a verify step** (updated after README step 105: cpp-matrix's die 0 spans
in step 104's traces, means over all its verify steps, ms per step: ffn.shared 8.3 (while the CPU
computes: hidden), attn.out 7.7 (11.5 at step 98), attn.core 5.7, attn.q 5.1, hc 5.0, the wait for
dies 1-3's experts 3.8, attn.compressor 2.5, router 2.4, the head 2.2, dispatch 2.1, attn.kv 1.7,
indexer 1.2, engram 1.1; die 0 waits 30.7 for the CPU's experts. A 6-token step, medians: 84.8 ms,
front 48.2, the wait for the CPU 26.7, the tail 4.7, outside the layers 5.0; the draft 8.1 more)
- Done: the router's top-k in one launch (step 53), the head through LDS (step 62), the batched
  attention core (steps 66-68: 17.7 -> ~6 ms), the engram fetch off the critical path (step 73),
  the indexer skipped while it picks every position (step 74), the head's argmax on the GPU
  (step 88), the dies' results in smaller copies and the staged block in one (step 97), the
  compressor's projections once per chunk (step 98).
- Tried, not kept: verify steps in two halves (step 70), the fp8 GEMV for 2-8 inputs as local
  variants (steps 65, 75), attention's output over the XGMI pair 0-1 (step 76), the hc kernels
  fused, the compressor's state per chunk, a gather stream per die (step 99).
- Left: the fp8 GEMVs at 6 tokens (attn.out, shared expert, q: ~25 ms, weights read at ~270 GB/s
  against ~580 at one token) need a restructured kernel: more rows per wave without holding M
  decoded inputs (step 75's conclusion).
- Kernel fusion of the small ops (hc, norms, quantize; item 14): launches are not the limit
  (step 65: the host is ahead; step 99: the hc kernels fused took the same time; step 324: a launch is
  2.4 us, every chain of short kernels as one kernel would be 1-4% by estimate).
- Tensor parallelism (items 17, 18, 23): step 76 split attention's output over the pair 0-1 and
  lost to the exchange; not before the kernels above.

**C. Tuning speculation**
- The draft-length rule refits its verify-cost line online, so with the cache it already sees
  cheaper verifies; check that it now picks longer drafts and whether the backoff still pays.
- A tiny tree (top-2 at the first draft slot): the sandbox's offline study (`dspark-tree`, on
  V4-Flash) found trees buy little (+0.2 accepted tokens for one extra draft token, +0.7 for 25x
  the budget), so only the smallest trees are worth a test.
- Per-prompt-type expectations: code accepts ~2x more than chat; nothing to tune, but the
  held-out mix decides the average.
- Momentum (trust drafts more after recent successes): checked and rejected (README step 47):
  past success adds nothing beyond the confidence head; rechecked live with the cache (step 48):
  the same, and the head stays calibrated.
- The rule is at 94% of a hindsight lower bound per step (step 48): little left in draft-length
  choices; the cost side (verify step, draft) is where speculation still gains.

**D. A faster draft** (updated after README step 88: 8.3 ms of GPU time per call on die 0, GPU-bound
(step 86); 3 layers, fp8 dense weights (step 61), 128 mxfp4 experts top-3 per layer, all resident)
- Its parts per call (step 86's traces): the head 2.2 (the main model's bf16 head, 1.32 GB, for 5
  tokens), routed experts 1.7, the Markov part 1.0, attn.out 0.8, attn.core 0.75, attn.proj 0.6,
  shared expert 0.5, hc 0.3.
- Done: fp8 dense weights (an exact repack at load), the head through LDS (step 62), no cache
  loads into its die (step 86: drafts had doubled while die 0 loaded).
- The head over a subset of the vocabulary (the most frequent ~32k tokens by a row-index list,
  from prompts outside the held-out set): ~2.2 -> ~0.6 ms; outputs cannot change (the verify
  decides), its confidence is its own projection (not the logits); acceptance may drop on chat
  in other languages.
- Its experts in less memory (step 87: concentrated per prompt, not across prompts): a draft
  expert cache following the prompt (~4-5 GB of the 7.2 freed for the main model); a cache
  simulation first.
- Overlap: start drafting as soon as the verify's accepted prefix is known (a few ms), or draft
  ahead assuming every draft is accepted, kept only if it was; on another die it needs the
  draft's weights there.
- Batching it with the verify (one forward for both) is the larger structural idea, and the
  hardest.

**E. Build-level specialization** (2026-11-01, after README step 45's -O2 finding)
- PGO (`-fprofile-generate`, a prompt or two, `-fprofile-use`) for the host code. Expected
  small (0-5%): the hot CPU loops are hand-written AVX-512 whose instruction mix the numerics
  fix; PGO helps inlining, branch layout and unroll choices, which mattered once (-O2) and is
  fixed. Risk: GCC fuses multiply-adds by default (`-ffp-contract=fast`) and PGO changes
  inlining, so plain C++ numeric code (SiLU, fake quantization) could change bits between
  builds; the canonical numerics must stay bit-identical to the GPU's, so every PGO build
  would need the gates. First `-ffp-contract=off` on the numeric files (bits independent of the
  optimization level), then a ~30-minute experiment (speed and output bytes).
- Compile-time shapes (E = 5120, F = 2304, 6 experts per token) as template constants in the CPU
  kernels: full unrolling without runtime bounds; cheap, deterministic per build.
- The GPU side has no practical PGO in ROCm's device compiler; its equivalent is the kernel
  sweeps already done (README steps 39-40).

**F. The indexer batched over a verify step's tokens** (2026-11-03, long context only; README step 74)
- Today the indexer (layers 2, 8, 14, 20, 24, 28, 32, 36) runs one token at a time inside
  `attn_prep`: ~6 launches per token, `idx_q_b` (fp8) and `idx_proj` (bf16) read again for every
  token, ~76 us per token and source layer at short context (~3.4 ms of a 6-token code step).
  Step 74 skips it while every compressed position is picked (<= 512: up to ~1,024 tokens on
  layers 2-19, 512 on 20-39), so this only matters beyond that, where scoring also grows with
  the context (`k_index_scores` over n / ratio keys, then `k_topk`).
- Batched: the two projections, the rope and the fake quantization for all M tokens in one
  launch each (they do not depend on the compressor's per-token state; `q_b` is already batched
  the same way); one scores kernel for M queries with each token's own key count (a group
  completed mid-chunk adds a key for the later tokens only), reading every key once for all M;
  then the top-k per token (M blocks in one launch), the candidate blocks likewise.
- Exactness: each token's scores and picks must equal the one-token path bit for bit (the
  batched gemv rows already are; the scores kernel needs the same per-key reduction order, the
  top-k the same tie rule); gate with an `attn_check`-style comparison and the 6,106-token
  prompt.
- Measure first: decode t/s against position (step 34's 0.3k / 7.4k / 29.6k points) and the
  indexer's share of a verify step there.
