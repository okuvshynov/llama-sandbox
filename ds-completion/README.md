# ds-completion: DeepSeek-V4.1-Flash inference for the Mac Pro (755 GB RAM, 4x Vega II)

An inference engine for one model, DeepSeek-V4.1-Flash (its releases 1214, the default, and
1017), written from scratch for one machine: a Mac Pro 2019 with two Radeon Pro Vega II Duo cards.

    bin-hip/ds-completion -m <model.gguf> --rt <dense-fp8.gguf> -p "prompt"

Priorities, in order: correctness (outputs that match the official reference implementation),
clarity, performance. Non-goals: other models, other quantizations, other hardware, serving
many users at once.

New to the code: [docs/start-here.md](docs/start-here.md), two pages. How to build and run it:
[QUICKSTART.md](QUICKSTART.md).

## Status (2026-12-24, step 373)

The one place for today's numbers: the other documents link here. `scripts/check.py unit`
compares the speeds below with the speed check's baselines (`tests/status_check.py`).

What the engine does today, at sclk 6 (the GPU clock level). On the CPU alone the model runs
at 3.5 t/s (llama.cpp with the model's pull request; steps 2-3).

- **Speed:** 48.8 t/s mean (39-56) on the 8 held-out prompts with speculative decoding
  and the adaptive expert cache, every output byte-identical to plain greedy decoding (the
  baseline of `scripts/check.py speed` on the 1214 release, stored after step 370; 45.4 on the 1017
  release). On the static placement, without the cache: 30.5 t/s with speculative decoding
  (21.6-36.0; step 325, on 1017) and 22-23 plain (128 tokens after a long prompt; the speed
  check's runs). With every routed
  expert on the CPU ~12 t/s at sclk 2 (step 18; not measured since). Where a token's time
  goes: [docs/timing.md](docs/timing.md).
- **Exact and deterministic:** fp8 and fp4 weights computed exactly on hardware without them;
  the output does not depend on where an expert runs. Gated per layer and end to
  end against the official implementation.
- **Prompt processing:** by default in chunks of 512: 68-69 t/s on a 1,989-token prompt
  (step 211); the CPU's experts set the pace. Layer by layer with each layer's
  experts loaded onto the GPUs first (`--prefill-load`, steps 215-233), and the layers from 20 up
  run for the prompt's last tokens only (steps 347, 362; layer 20's compressor for all of them), a long prompt's shared expert on the other dies (step 372): 144 t/s at 1,989 tokens, 349 at 6,106 and 540 at 30,504
  (the speed check's baselines; the first moves by 2.5% either way, step 371), the same bytes; as a chat turn with the adaptive cache and the
  draft (`scripts/fastest.sh`'s settings; the speed check's set `long`, step 372) 204 at 1,989 tokens (a raw prompt, step 371), 409 at 6,109
  tokens and 562 at 30,507, and the reply after 30,507 tokens at 45 t/s (since step 373 the cache keeps the prompt's
  experts it wants where they are, which speeds up a reply's first tokens). Before step 347: 203 at 6,106 and 176 at 30,504, with
  the cache 162 and 202. Not the engine's default; `scripts/chat.sh` and
  `scripts/serve.sh` use it, and a prompt of fewer than 700 tokens still runs in chunks
  (step 232; [docs/prefill.md](docs/prefill.md)).
- **The start:** the cache's first loads wait for the experts' memory to be registered with
  the GPUs: 35-285 s with the model in the page cache, and with `--cache-wait` the engine is
  loaded in 50 s right after a boot's sequential read (step 371) and in up to five minutes when page faults brought the files in (step 199). With the model's files on 2 MiB pages of the hugetlb pool
  (`DS_MODEL`; an option, not the default) the registration is 27-29 s and the engine is
  loaded in 41 s (step 323).
- **Long context:** 65,536 tokens by default, up to 1M; gated against the reference at 20,000
  tokens (steps 34-35, again in 174-175).
- **Sampling:** temperature and top-p with a seed; one seed gives one output with or without
  speculative decoding (steps 148-151). Greedy is the default.
- **Interactive sessions** (`-i`, `scripts/chat.sh`): chat and thinking mode over several
  turns (steps 108-109).
- **A server:** the engine answers requests from stdin (`--requests`, step 152), and
  `server/ds_server.py` puts the Anthropic Messages API in front of it: one request at a time,
  tools, tool results and reasoning effort rendered by the model's own `encoding.py`
  (steps 153-154, 157). The pi coding harness runs against it (step 157); a request that goes on from the
  last one runs only its new tokens (step 158), and a new conversation starts from a point
  saved at the end of the shared system prompt and tools (step 160). A stream carries the
  reasoning and the text as they are generated (step 161). `GET /metrics` has counters and
  gauges in the Prometheus format (step 165).
- **Checks:** `scripts/check.py` in four sizes: `unit` (10 s, no model), `default` (6-7 min),
  `speed` (~15 min), `complete` (1-2 h) (steps 186-190; [docs/testing.md](docs/testing.md));
  clang-tidy with 0 findings (step 269).
- **Depends on** llama.cpp for the tokenizer, the GGUF reader and ggml's
  tensor types (no ggml graph is built or computed): upstream, at one commit of its main branch (steps 168, 270); ROCm 6.3.4; Python's
  standard library for the server.
- **One machine, one sequence at a time, text only.**

## The product and the tools around it

Three kinds of code live here, and the directories alone do not say which is which
(file by file: [docs/overview.md](docs/overview.md), "Code map"):

| | what | where |
|---|---|---|
| **The product** | the engine with the GPU runtime (`bin-hip/ds-completion --rt ...`), the HTTP server in front of it, and `fp8pack`, which makes one of its files | `apps/ds_completion.cpp`, `apps/fp8pack.cpp`, `src/`, `server/ds_server.py`, `scripts/serve.sh`, `scripts/chat.sh`, `placements/` |
| **What checks it** | the test programs, the fixed runs of `scripts/check.py`, the official Python reference and the golden data it writes | `tests/`, `scripts/check.py`, `ref/` |
| **Tools** | benchmarks, the runner of measurements and the readers of records and traces, the inspector, every measurement's raw output | `tools/`, `scripts/` (the rest), `results/` |

`make product`, `make tests` and `make tools` build one kind each (`make`: all three).
The second and third may depend on the product; the product does not depend on them
(steps 169-173): `ds-completion` has no CPU path.

## The documents

Two in this directory: this page and [QUICKSTART.md](QUICKSTART.md) (what it needs, how to
build, check and start it, the limits).

| | |
|---|---|
| [docs/attempts.md](docs/attempts.md) | how a weaker model is set to work on a task here, and how its path is read |
| [docs/experts.md](docs/experts.md) | where the routed experts are and how they move: startup, a prompt's loads, the adaptive cache in generation |
| [docs/running.md](docs/running.md) | every option, which settings suit which job, the model in the page cache or on huge pages |
| [docs/steps.md](docs/steps.md) | the lab notebook: every step in order, what was done, measured and decided. "README step N" and "step N", in code comments, results files and the other documents, mean its section "Step N" (it was this file until step 156) |
| [docs/steps-index.md](docs/steps-index.md) | every step in one row: its number, its title and what it found, in a line |
| [docs/start-here.md](docs/start-here.md) | two pages for a person new to the code: one token's path with the file for each stage, which parts are hard, what to read next |
| [docs/overview.md](docs/overview.md) | a 20-minute read: what was built, how a token is computed, what we learned, what is open, the code map |
| [docs/timing.md](docs/timing.md) | where the time goes in generation, in the prompt, in a request and at the start |
| [docs/prefill.md](docs/prefill.md) | how the prompt is processed today: chunk by chunk, layer by layer, with the experts loaded |
| [docs/prefill-improvements.md](docs/prefill-improvements.md) | a record (2026-12-21): what made long prompts faster in steps 347-360, a table with each commit and its result |
| [docs/numerics.md](docs/numerics.md) | operand types, how they map to the GPUs, accumulation |
| [docs/plan.md](docs/plan.md) | what is open: the items not done, the plans in progress, the ideas, the places of the code readers found hard to follow |
| [docs/process.md](docs/process.md) | how the work was approached: the method in ten rules, who did what, the mistakes and how they were caught |
| [docs/testing.md](docs/testing.md) | what checks the engine today: the terms (golden set, variant, table, held-out), every test with its target, what it needs and how long it takes |
| [docs/switches.md](docs/switches.md) | every `DS_*` environment variable the programs read: what it does, its default, the step it is from |
| [docs/record.md](docs/record.md) | `--record`: a run as one JSON object |
| [docs/requests.md](docs/requests.md), [docs/server.md](docs/server.md) | `--requests`, the protocol between the engine and a front; the HTTP front |
| [docs/pi.md](docs/pi.md) | the pi coding harness on this engine: the setup, step by step |
| [docs/rocprof.md](docs/rocprof.md) | the GPU side under AMD's profiler |
| [docs/registration-and-stalls.md](docs/registration-and-stalls.md) | a study (2026-11-24): what registering memory with the GPUs is and costs, the GPU page tables, and the stalls of die 0 while a copy lands on it |
| [docs/llama-cpp-upstream.md](docs/llama-cpp-upstream.md) | llama.cpp: why it was a pull request's commit until step 167, what upstream reads wrong in these files, and how we came to build against upstream alone |
| [scripts/README.md](scripts/README.md) | the tools still in use |

Until step 156 the documents of `docs/` with a lower-case name of one word stood in this
directory in capitals, and code comments and results files still name them so: "PLAN.md" is
`docs/plan.md`, and the same for OVERVIEW, TIMING, NUMERICS and PROCESS. REPRODUCE.md, the table of which
command produced which results file, is deleted: a results file's `#` header says it, and the
table is `git show 552950d:ds-completion/docs/reproduce.md`.

## Docs and commits

A change that measured or decided something about the engine is a step: an entry at the end
of `docs/steps.md` and its row in `docs/steps-index.md`. Any other change is its commit
message and its pull request. The documents say what holds today, and a current number stands
in this page's status alone. The rule in full, with where each part of a change goes:
[CLAUDE.md](CLAUDE.md), "How a change is made". A change is a pull request, opened when the code builds and the short checks pass; its long check runs while it is read, and the result is added to it (step 298). (The rule for the assistant is in the sandbox's CLAUDE.md; [CLAUDE.md](CLAUDE.md) here is an agent's first page: what to run, where things are, which document answers what.)
