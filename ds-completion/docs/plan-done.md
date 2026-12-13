# ds-completion plan: what is done, removed or closed

The other half of [plan.md](plan.md), which has what is open. Both were one file until step
332; the item numbers and the section names are the ones steps and code comments cite. This
file only grows: an item comes here when it is done, removed or closed, with its row as it
stood.

Each section is as it was written: "today" inside a dated section means its date, and the
numbers are of then. Today's: the status in [README.md](../README.md).

## Overview

The 26 items that are done, removed, merged or not needed.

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
| 15 | Per-layer expert split, CPU and all dies concurrently (A1/EP) | done | `--placement`: fixed set from the study; 17.7-21.7 t/s (README steps 14-18) |
| 15a | Expert path fixes: no die waits for the host; faster small-count kernel; 16 threads | done | oracle bound 16 -> ~25 t/s (README steps 15-18) |
| 16 | Adaptive expert cache (A1 + A2) | done; rate and period tuned (step 50) | `--canon --cache-loads R`: frequency rebalance, held-out `--spec` +28% at sclk 2 (25.6 t/s), 29.1 at sclk 8, outputs identical (README steps 28-33; with steps 50-82 37.16 at sclk 6); tuning: "Further optimization ideas" A |
| 19 | DSpark speculative decoding (E1) | done | `--dspark ... --spec`, output identical to plain greedy; held-out prompts +7% to +33% (geometric mean +22%), oracle placement +19% / +71% (README steps 19-26) |
| 20 | Batched prompt processing (F) | done (steps 37-46, 68: 93 / 63 t/s fast / `--canon`, 1,989 tokens) | README steps 37-38: chunks of up to 512, CPU experts batched, CPU/GPU overlap; byte-identical output: 16.8 -> 51.6 t/s (fast), 17.4 -> 40.0 (canon), 1,989 tokens. CPU and GPU now balanced (~33 s each): step 39 (fp8_gemm, bit-identical): 57.1 t/s fast; now the CPU experts are the limit (30 of 36 s). Options and the expert-streaming estimate: "Prompt processing: where it stands and the options" (a section removed in step 156: `git show 64f5e05:ds-completion/PLAN.md`) (P1-P9) |
| 30 | Expert registration stalls the GPU | done | README step 43: not HIP calls but the memory-map lock: one registration call holds it, any mmap/munmap meanwhile waits (up to seconds for the ~48 GB ranges). 64 MB pieces (copies split at piece boundaries): no stall; registration (~95-135 s) still delays the cache's first loads |
| 21 | Dynamic expert cache (A2) | merged into 16 | item 13 showed recent usage beats fixed sets |
| 31 | Two machines, the model in two halves | done (steps 110-112), then removed (step 178: the link; step 179: the layer range) | layers 0-19 / 20-39 on two Mac Pros over TCP: held-out 44.60 -> 50.85 t/s, outputs identical. One machine is the scope: "Two machines" below |

Features and limits

| | item | status | one line |
|---|---|---|---|
| 26 | Context above 4096 with the runtime | done | 65,536 by default, 1M with `--max-ctx`; README steps 34-35 |
| 27 | Candidate-block selection (>16k tokens) | done (runtime) | the reference's layer-20 path, checked against its own function; the CPU path still stops at 16k |
| 28 | Full 1017 checkpoint | not needed | item 19 runs from the GGUF; exact references read the release by HTTP ranges (README "Which checkpoint") |
| 35 | The testing process: the same guarantees in less time | done as a split (steps 186-190): `unit`, `default`, `speed`, `complete`; each to be improved | a full pass is ~3.5 h, most of it loads of the model, with overlapping runs and comparisons written by hand per step: "The testing process" below |

## Plans carried out before step 156

The plans that have been carried out were removed in step 156: the cost model of 2026-10-27,
the plans for batched verification, expert placement, the adaptive cache, long context and
prompt processing, and the first brainstorm with its sections 1-6. Steps and other documents
cite them, and this file, as PLAN.md ("PLAN.md B0", "PLAN.md 'Adaptive expert cache'": it stood in the
project's directory until step 156); the letters A-G of that
brainstorm are in the items' names below, and the text is
`git show 64f5e05:ds-completion/PLAN.md`.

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

(What is left of this: plan.md, "The checks: what is left".)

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

(What is left of this: plan.md, "The code".)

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

(What is left of this: plan.md, "The server: what is left".)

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

## Further optimization ideas (2026-10-29): the profile, the triage, what was done

The head of the section of this name; its lists A-F, with what is still open, are in plan.md.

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
