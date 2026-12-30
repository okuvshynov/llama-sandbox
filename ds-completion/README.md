# ds-completion: DeepSeek-V4.1-Flash inference for the Mac Pro (755 GB RAM, 4x Vega II)

An inference engine for one model, DeepSeek-V4.1-Flash (its releases 1214, the default, and
1017), written from scratch for one machine: a Mac Pro 2019 with two Radeon Pro Vega II Duo cards.

    bin-hip/ds-completion -m <model.gguf> --rt <dense-fp8.gguf> -p "prompt"

Priorities, in order: correctness (outputs that match the official reference implementation),
clarity, performance. Non-goals: other models, other quantizations, other hardware, serving
many users at once.

New to the code: [docs/start-here.md](docs/start-here.md), two pages. How to build and run it:
[QUICKSTART.md](QUICKSTART.md).

## Status (2026-12-30, step 397)

The one place for today's numbers: the other documents link here. `scripts/check.py unit`
compares the first two rows with the speed check's baselines (`tests/status_check.py`).

Speed in tokens per second, on the 1214 release at sclk 6 (the GPU clock level):

| | t/s | |
|---|---|---|
| **generation**, the fastest settings | **52.2** mean (41-60) | the 8 held-out prompts; speculative decoding, the adaptive expert cache, the output head split over the dies |
| **a long prompt**, `--prefill-load` | **144** at 1,989 tokens, **349** at 6,106, **540** at 30,504 | the first moves by 2.5% either way (step 371) |
| the same with the fastest settings | 204 at 1,989 tokens, 416 at 6,109, 576 at 30,507 | the draft and the cache on; the reply after 30,507 tokens runs at 50 (steps 372, 396) |
| a long conversation, the same settings | 39.7 for its replies | a logged session of 41 requests, sampled, to 257,000 tokens of context (step 396) |
| a prompt in chunks of 512 | 75 at 513 tokens, 69 at 1,988; with the draft 69 and 64 | the engine's default, and what a prompt of fewer than 700 tokens gets with `--prefill-load` too (step 397) |
| generation without the cache | 33.1 mean (24-40) | speculative decoding, the head split, experts where the placement put them (step 397) |
| plain generation | 23.7 mean (20-26) | no speculative decoding, no cache; 22 after a prompt of 1,988 tokens (step 397) |
| the CPU alone | 3.5 | llama.cpp with the model's pull request (steps 2-3) |

`scripts/chat.sh` and `scripts/serve.sh` use the fastest settings (`scripts/fastest.sh`). Where the time goes:
[docs/timing.md](docs/timing.md), and for a prompt [docs/prefill.md](docs/prefill.md).

**The start**, with `--cache-wait`: the engine is loaded in 47-48 s right after a boot's sequential read of the model
(step 396's speed check; 10-13 s without the cache), in up to five minutes when page faults brought the files into the page cache (step 199), and in 37-44 s with the
model on huge pages (`DS_MODEL`, an option; step 323). Most of it is registering the experts' memory with the
GPUs: 35-285 s from the page cache, 27-29 s from huge pages.

**What it does:**

- **Exact and deterministic:** fp8 and fp4 weights computed exactly on hardware without them. The
  output does not depend on where an expert runs, and speculative decoding does not change it.
  Gated per layer and end to end against the official implementation.
- **Context:** 65,536 tokens by default, up to 1M with `--max-ctx`; gated against the reference at 20,000.
- **Sampling:** temperature and top-p with a seed; one seed gives one output. Greedy is the default.
- **Interactive sessions** (`-i`, `scripts/chat.sh`), in chat and thinking mode.
- **A server** for the Anthropic Messages API (`scripts/serve.sh`, [docs/server.md](docs/server.md)): streaming, tools,
  reasoning effort. A request that goes on from the last one runs only its new tokens. A log line per
  request, and `GET /metrics`. The pi coding harness runs against it ([docs/pi.md](docs/pi.md)).
- **Limits:** one machine, one sequence at a time, text only; more in [QUICKSTART.md](QUICKSTART.md), "Limits".

**It depends on** llama.cpp for the tokenizer, the GGUF reader and ggml's tensor types (no ggml graph is built or
computed): upstream, at one commit of its main branch (step 270); ROCm 6.3.4; Python's standard library for the server.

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

Live ones say what holds today and change with the code. The history is not brought up to date.

**To use it**

| | |
|---|---|
| [QUICKSTART.md](QUICKSTART.md) | what it needs, how to build, check and start it, the limits |
| [docs/running.md](docs/running.md) | every option, which settings suit which job, the model in the page cache or on huge pages |
| [docs/server.md](docs/server.md) | the HTTP server: what it reads of a request, streaming, the metrics, the log |
| [docs/pi.md](docs/pi.md) | the pi coding harness on this engine: the setup, step by step |

**How it works**

| | |
|---|---|
| [docs/start-here.md](docs/start-here.md) | two pages for a person new to the code: one token's path with the file for each stage, which parts are hard, what to read next |
| [docs/overview.md](docs/overview.md) | a 20-minute read: what was built, how a token is computed, what we learned, the code map |
| [docs/experts.md](docs/experts.md) | where the routed experts are and how they move: startup, a prompt's loads, the adaptive cache in generation |
| [docs/prefill.md](docs/prefill.md) | how the prompt is processed: chunk by chunk, layer by layer, with the experts loaded |
| [docs/timing.md](docs/timing.md) | where the time goes in generation, in the prompt, in a request and at the start |
| [docs/numerics.md](docs/numerics.md) | operand types, how they map to the GPUs, accumulation |

**To work on it**

| | |
|---|---|
| [CLAUDE.md](CLAUDE.md) | how a change is made, what to run, where things are |
| [the issues](https://github.com/okuvshynov/llama-sandbox/issues) | what is open; the label `next` is what comes next |
| [docs/testing.md](docs/testing.md) | what checks the engine: what to run, the terms, every test, what it needs and how long it takes |
| [docs/switches.md](docs/switches.md) | every `DS_*` environment variable the programs read |
| [docs/requests.md](docs/requests.md) | `--requests`, the protocol between the engine and the server |
| [docs/record.md](docs/record.md) | `--record`: a run as one JSON object |
| [docs/rocprof.md](docs/rocprof.md) | the GPU side under AMD's profiler |
| [docs/attempts.md](docs/attempts.md) | how a weaker model is set to work on a task here, and how its path is read |
| [scripts/README.md](scripts/README.md) | the scripts still in use |

**History**

| | |
|---|---|
| [docs/steps.md](docs/steps.md) | the lab notebook: what was done, measured and decided, in order; it still grows at its end. "README step N" and "step N", in code comments, results files and the other documents, mean its section "Step N" (it was this file until step 156) |
| [docs/steps-index.md](docs/steps-index.md) | every step in one row |
| [docs/process.md](docs/process.md) | how the work was approached: the method in ten rules, the mistakes and how they were caught (up to step 332) |
| [docs/prefill-improvements.md](docs/prefill-improvements.md) | what made long prompts faster in steps 347-360 |
| [docs/registration-and-stalls.md](docs/registration-and-stalls.md) | a study (2026-11-24): registering memory with the GPUs, their page tables, the stalls of die 0 |
| [docs/llama-cpp-upstream.md](docs/llama-cpp-upstream.md) | llama.cpp: how we came to build against upstream, and what upstream reads wrong in these files |

Until step 156 the documents of `docs/` with a lower-case name of one word stood in this
directory in capitals, and code comments and results files still name them so: "PLAN.md" is
`docs/plan.md`, and the same for OVERVIEW, TIMING, NUMERICS and PROCESS. The plan is deleted, its open items are
issues, and its text is `git show 71cf318:ds-completion/docs/plan.md`. REPRODUCE.md, the table of which
command produced which results file, is deleted: a results file's `#` header says it, and the
table is `git show 552950d:ds-completion/docs/reproduce.md`.

## Docs and commits

A change that measured or decided something about the engine is a step: an entry at the end
of `docs/steps.md` and its row in `docs/steps-index.md`. Any other change is its commit
message and its pull request. The documents say what holds today, and a current number stands
in this page's status alone. A change is a pull
request, opened when the code builds and the short checks pass; its long check runs while it is read, and the
result is added to it (step 298). The one place the rule is written in full, with where each part of a change goes:
[CLAUDE.md](CLAUDE.md), "How a change is made".
