# ds-completion plan

What is open: the items that are not done, the plans in progress and the ideas. An item that
is done leaves the tables and gets a row in "Done" at the end: its number, its name, its steps.

- The numbers of today are not repeated here: the status in [README.md](../README.md), where a
  token's time goes in [timing.md](timing.md).
- What each step found, in a line: [steps-index.md](steps-index.md).
- Status words: **next** (agreed, in order), **planned** (agreed, later), **in progress** or
  **started**, **idea** (not decided).
- A dated section is of its date: "today" inside it means that day.
- Steps and code comments cite this file as PLAN.md, by item ("item 30") or by section. A
  section that is not here was a plan that is carried out; the steps it names have what it
  said, and its text is in git: "The testing process", "The product and the tools",
  "Observability of the server", "Two machines" and the first part of "Further optimization
  ideas" in `git show 2adac25:ds-completion/docs/plan-done.md` (`plan-done.md` held them from step 332 until it was
  deleted); the cost model, batched verification, expert placement, the adaptive cache, long
  context and the first brainstorm in `git show 64f5e05:ds-completion/PLAN.md`.

## Overview

The open items. Their numbers are those they always had; the 26 that are missing are done,
removed, merged or not needed ("Done" at the end).

Speed

| | item | status | one line |
|---|---|---|---|
| 14 | HIP graphs + kernel fusion (D) | started | engram per step + experts mapped at load done (~1%); graphs save little on this ROCm, fusion ~37 -> ~22 launches per layer for ~2-3 ms (README step 12). Step 324, measured again: 436-897 launches per token on the home die at 2.4 us; fusing every chain of short kernels 1-4% by estimate: not planned |
| 17 | Tensor parallelism, 2-way then 4-way (C1/C2) | planned; step 76 tried wo_a/wo_b over 0-1 (+0.6%, not kept) | split the dense GEMVs over dies: ~-6..10 ms per step, matters once experts are mostly on GPUs |
| 18 | Shared expert by TP, routed by EP (C4) | planned | the dense shared expert splits like any other GEMV under TP |
| 22 | Faster GPU fp4 expert kernel | partly done | 287 -> 406 GB/s (item 8); the per-row fp8 activation decode is the next cost; matters little while it overlaps. `--canon`'s kernels for a prompt's unit: an expert's weights decoded once for up to 8 of its tokens, 33 -> 21 us a pair (steps 357-358) |
| 22a | Router + dispatch fusion, copy only what dies need | idea | the per-layer expert overhead (dispatch, copies, waits) is ~7 ms per token at high hit rates |
| 23 | Weight interleaving for TP (C3) | idea | lay out weights so each die's slice is contiguous |
| 24 | fp8 output head | idea | halves the 2.3 ms head, but is no longer exact vs the reference |
| 25 | Clock level by phase | idea | sclk 4-6 for decode with CPU experts, 8 once GPU experts dominate |
| 32 | Further optimization ideas (2026-10-29) | ideas | cache tuning, the dense part of a verify step and TP, speculation tuning, a faster draft: see the section below |

Features and limits

| | item | status | one line |
|---|---|---|---|
| 29 | Sampling beyond greedy | started | temperature and top-p for a minimal server (the person's benchmark). Step 148: the sampler as a library with its test. Step 149: `--temp`, `--top-p`, `--seed` in the plain loop, one seed one output on any placement. Step 150: the speculative loop samples too (the plain loop's outputs; held-out mean 41.8 t/s against 44.8 greedy, not with `--remote`). Step 151: that loss was the draws (~1 ms each and the threads' start); a vector `exp` and draws in turn: 43.1 t/s against 44.9 greedy. Step 152: `--requests`, the engine's side of the server (prompts on stdin, each on an empty context; `docs/requests.md`). Step 153: the HTTP front, `server/ds_server.py` (Anthropic Messages; the model's `encoding.py` renders and parses): the benchmark's script runs against it unchanged. Step 154: a request whose client left is cancelled (`SIGUSR1` to the engine). Sampling with `--spec` on two machines, long listed as open, went with the two machines (step 178). Next: the person's samples, the OpenAI endpoint if wanted. Greedy loops on some long reasoning (README step 48) |
| 33 | Observability of the server | started (steps 1-3 of 4 done, steps 164-166) | a metrics page in the Prometheus format, the engine's choice of context in the protocol and the log, a log of requests as JSON lines: "Observability of the server" below (README step 162) |
| 34 | The product and the tools | the three small steps done (steps 169-171), `fakequant` in two (172), the CPU path as its own program `ds-ref` (173). Open: where `ds-test` belongs, directory moves, a tokenizer without libllama | say and then make true which code is the product and which checks or measures it: "The product and the tools" below |
| 37 | Prompt processing, again | in progress (2026-12-01; measured in steps 211-214; `--prefill-load` in steps 215-233: 134-203 t/s with `--canon` against 69-84; step 347: the layers above 20 run a prompt's last tokens only, 1.3-1.8 times that from 6,000 tokens; steps 355-360: the indexer's scores, the experts' kernels and the attention core for a prompt's units) | on the chunk path the CPU's experts set the pace and dies 1-3 are nearly idle; with `--prefill-load` die 0's dense work does, and dies 1-3 are idle half of the time: "Prompt processing, again" below |
| 36 | The load, rethought | planned (2026-11-23; measured in steps 199-200); the person tests by hand first | a start is 12.9 s of load where the bus allows ~5, and then the cache waits 75-285 s for a registration its loads do not strictly need: "The load" below |
| 38 | The code's hard places | in progress: the long functions cut in steps 275-300; of the 26 places readers found hard to follow 5 are closed (steps 302-306) and 21 open | each item closed when its invariant is a type, an assertion or a comment at the place of use: the list is in "The code" below |

What is largest, by measurement (steps 324, 325, 329): the CPU's experts at the start of a reply
("The cache's start" below), then die 0's dense work (items 17, 18; "Further optimization
ideas" B).

## Prompt processing, again (2026-12-01)

Measured in step 211 (`results/prefill/1201/`). The earlier round (steps 37-46, 66-68, 98) and its
options P1-P9: `git show 64f5e05:ds-completion/PLAN.md`, "Prompt processing: where it stands and
the options".

**Since step 347** the layers above the last source of compressed KV run the prompt's last tokens only: the speeds are the status's in README.md, and what is open is at the end of [prefill.md](prefill.md).

**Where it stands (step 363):** with `--prefill-load` die 0's own work is 95% of a 30,504-token prompt and 80% of a 6,106-token one (the loads between the layers are the rest), and dies 1-3 are busy with experts under half of the time. Steps 355-360 took repeated work out of the kernels a prompt's unit runs (the indexer's scores, the experts' weights decoded once for an expert's tokens, the attention core without its partial outputs), and step 363 the waits for memory out of the fp8 kernel, each from a benchmark of its own with the outputs compared bit for bit. The ideas from here, none decided, in the order they would be tried (the list at the end of [prefill.md](prefill.md) has each): the shared expert on another die; the engram rows' copy off die 0's main stream (up to 0.8 s at 30,504 tokens); the loads, still 1.2-3.3 s of a prompt after step 361 (the three dies now end together): only the likely experts in the layers above 20, the rest on the CPU (step 364, a model: 0.3-1.8 s); a layer's units in turn on two dies (row C of the table below, within a layer and not as a pipeline of layers). Not wanted: fused multiply-adds in the attention's scores, which change every output.

**Where it stood (step 233):** with `--prefill-load` 134 t/s at 1,989 tokens, 203 at 6,106 and 176 at 30,504 (`--canon`; 162 and 202 with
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

## The cache's start (after step 325)

A bound for the expert cache's start: the 8 held-out prompts from their own rankings (in-sample)
run at 56.4 t/s against the default's 45.4 (+24%; +3% to +43%), with 2-3.5% of the routed experts on the CPU over the
whole reply where the default has 20% in its first fifth and 8% in its last. The cache on top of the right start
loses 3%. Open, not planned: a start a request could have (from the prompt's own tokens, or by kind of prompt).
The cache's tuning for it: "Further optimization ideas" A.

## The code (items 34, 38)

**Item 38, in progress: the places readers found hard to follow.** A list of places where a
reader has to reconstruct an invariant that the code neither states nor enforces (pull request
72; checked against the code in steps 301 and 317). An item is closed when the invariant is
enforced or stated at the place of use, in this order of preference: a type that cannot hold
the wrong thing, an assertion, a comment beside the code that depends on it. Tiers, cheapest
first: **A** names and comments (`check.py default`); **B** small mechanical changes with the
same bits (`default`, and `speed` in a hot path); **C** changes of design, one at a time, each
with its own plan. A question in a review of the kind "what does X do?" is answered in the
code; if it names a pattern and not one line, it gets a row here. A closed item leaves the
table (7, 8, 9, 11, 13 so far: steps 302-306).

| item | the place | tier, and where it stands |
|---|---|---|
| 1 | `Runtime` is one class for every path | C; step 317: which of its parts the product never runs |
| 2 | the scratch buffers' names | A |
| 3 | whole-chunk and half-chunk addressing | C |
| 4 | per-step state is ambient | C |
| 5 | the destructor mirrors the constructor | C |
| 6 | the MoE copy protocol | A: the table; B: a function per case |
| 10 | the short forward's bound | A; since step 302 the uses call `early_rows(M)`, which stands under the reason for 3 |
| 12 | deferred batched work | C |
| 14 | what a stopped prompt leaves; the third mark | A |
| 15 | `LayerCarry`'s pipeline | A; step 314 removed `stage()` and `same_slot`, the rest is as written |
| 16 | `prefill_layers` as a driver | B |
| 17 | `load_wait`; the name `ll` | A: the name; C: the wait |
| 18 | verify / commit as a state machine | C |
| 19 | the `DS_*` switches | A; for what is left: eight switches, read in three ways (steps 311-315 removed fourteen, every one that chose an older path; step 318 two of the draft's) |
| 20 | `dalloc`'s synchronize; `CHECK` | C; for `CHECK`; step 320 moved the allocations inside a step to startup (they had run a die out of memory) |
| 21 | the current device is ambient | C |
| 22 | a bare `true` / `false` that chooses a mode | A |
| 23 | `apps/` is not on the list | the two generation loops read in step 317 (two notes), `parse_args` and `run()` not yet |
| 24 | one name for two things | A; step 317: `mark` |
| 25 | a step's beginning and end, written three times | B |
| 26 | what `--profile` prints at the end includes a study's table | A: remove |

The readers' own text of each item, with the lines it names and the notes of steps 301 and
317: `git show 329ac28:ds-completion/docs/confusing.md`.

- **After step 326:** a report of what is unused (`results/unused/`): 16 includes, one device
  function, four kernel parameters, two Python imports; no unused function, object or field;
  removed in step 327. Talked about and not started: complexity through clang-tidy
  (`readability-function-cognitive-complexity`, `-size`), clang-format fitted to the present
  style, ruff for the Python.
- **Item 34, what is open:** where `ds-test` belongs; directory moves (they break paths the
  documents and the results' headers name: the moment is a move to a repository of its own, if
  that comes); a tokenizer without `libllama.a`, which brings ggml into the product's link.
  The rest was done in steps 169-173 and 192-194.

**A weaker reader (step 344).** The served model was set to three tasks here through pi
([attempts.md](attempts.md); `results/attempts/`). What it left open:

| | what | state |
|---|---|---|
| a | an agent's hour is the prompt: 52-80% of a run, 81-89 tokens per second past 100,000 tokens of context | item 37 |
| b | it reads files whole: 56-436 KB of tool output for changes of 13-123 lines | step 345: `CAP=8000` cut the prompt's tokens by 20% on a long task, which then finished; used for long tasks |
| c | the two `CLAUDE.md` files are 20,000 tokens before the task, most of it other projects' mistakes | step 345: without them a short task takes half the time and a long one more; they stay. Open: this project's file alone (3,500 of the tokens) on a long task |
| d | a task cannot say what its sandbox must not have (`server-test-ds-flash` needs `~/llms/ds-flash/encoding` absent, other tasks need it) | open: a line in the task's head |
| e | `CLAUDE.md` says when `default` is run and not when `unit` is; one attempt skipped it | open |
| f | `check.py default` runs to its end after a `unit` check has failed in it, and says nothing of it | open |

## The checks: what is left (item 35)

The four runs of `scripts/check.py` exist (steps 186-190) and [testing.md](testing.md) says
what each is. Open from the second round of that work (the person, 2026-11-25; its first two
entries are steps 204-210):

| | step | state |
|---|---|---|
| 3 | `speed` on one engine, with a request that puts the cache back to the placement: to be shown equal to fresh processes within the 2% first | idea |
| 4 | loads from the first token (item 36, A): `default` ~5.5 -> ~3.7 min | planned with item 36 |
| 5 | a check of many starts and exits, for the two crashes of step 198, which fewer starts would meet less often | later (the person) |

And from "To improve" (2026-11-23), not looked at again since steps 204-210 changed the checks:
`complete`'s repeated runs; the draft against the reference as a check with a verdict; the code
findings of step 182's review.

## The server: what is left (items 29, 33)

Item 33's steps 1-3 are done (steps 164-166: the engine's choice of context reported, `GET
/metrics`, a log of requests as JSON lines). Its step 4:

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

Item 29: the person's samples; the OpenAI endpoint if wanted.

## Two releases of the model (after item 39)

DeepSeek-V4.1-Flash-1214 is the default release since step 335 and 1017 stays beside it (the
person, 2026-12-15: a quality benchmark is to run on both); `DS_RELEASE` chooses, and
`QUICKSTART.md`, "The two releases", has what differs. Open:

- The checks' stored outputs are 1214's alone, so `scripts/check.py` beyond `unit` passes on
  the default release only. A second set for 1017 if a change has to be checked on it.
- The server answers whatever model a request names with the release it was started with.
  A benchmark of the two has to look at the `model` field of the replies, or the server
  could refuse the other release's name.
- Seen in step 334: the draft's comparison with the official `forward_spec` gives 5 of 12
  steps on 1017 where step 19 had agreement to ~8e-8.

## Further optimization ideas (2026-10-29)

Brief; each needs its own measurement first. They came from step 49's profile; what of the list was
done or closed since is in steps 50-105 and 307-310. Inside A-F, "Done" and "Tried, not kept" lines are left where they give an idea its
reason.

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
- Since step 221 the indexer of any forward of more than one token runs in slices of queries
  (`idx_unit`, `src/rt_attn.cpp`; the scoring kernel of step 355): built and measured for a
  prompt's units. What is left of this section is its last point, the measurement of a
  verify step at a long context.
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

## Done

The items that are done, removed, merged or not needed, by their numbers. What each found is
in the steps named ([steps-index.md](steps-index.md)). Where no step is named the item's row
had none: items 2-12 are of steps 1-18, item 27 of the long context (steps 34-35).

| | item | what became of it |
|---|---|---|
| 1 | CPU reference forward (ggml Engine) | done (steps 1-3) |
| 2 | Exact fake quantization | done |
| 3 | ggml GPU path | done, removed (steps 4, 11) |
| 4 | fp8 repack of dense weights (B0) | done |
| 5 | Exact fp8 GEMV (B1) | done |
| 6 | Own HIP decode runtime (D3) | done |
| 7 | Exact CPU expert kernel (A3) | done (steps 77-82) |
| 8 | Exact GPU expert kernel | done (step 17) |
| 9 | Whole expert layers on GPUs | done, replaced |
| 10 | Prompt through the runtime | done |
| 11 | Remove ggml's GPU path | done |
| 12 | GPU clock sweep | done |
| 12a | 16 CPU threads, not 32 | done (step 18) |
| 13 | Routing statistics (A0) | done (step 13) |
| 15 | Per-layer expert split, CPU and all dies concurrently (A1/EP) | done (steps 14-18) |
| 15a | Expert path fixes: no die waits for the host; faster small-count kernel; 16 threads | done (steps 15-18) |
| 16 | Adaptive expert cache (A1 + A2) | done (steps 28-33; its rate and period tuned in step 50) |
| 19 | DSpark speculative decoding (E1) | done (steps 19-26) |
| 20 | Batched prompt processing (F) | done (steps 37-46, 68) |
| 30 | Expert registration stalls the GPU | done (step 43) |
| 21 | Dynamic expert cache (A2) | merged into 16 |
| 31 | Two machines, the model in two halves | done (steps 110-112), then removed (steps 178-179) |
| 26 | Context above 4096 with the runtime | done (steps 34-35) |
| 27 | Candidate-block selection (>16k tokens) | done |
| 28 | Full 1017 checkpoint | not needed |
| 35 | The testing process: the same guarantees in less time | done as a split (steps 186-190) |
| 39 | The move to DeepSeek-V4.1-Flash-1214 | done (steps 334-340): the engine runs it unchanged; the stored outputs, the speed baselines and the default release are 1214's; the placement stays; a special token's spelling in a text is text (the request's spans, the server by release, `-i`). 1017 stays beside it: "Two releases of the model" |
