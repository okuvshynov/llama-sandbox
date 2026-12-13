# ds-completion: DeepSeek-V4.1-Flash inference for the Mac Pro (755 GB RAM, 4x Vega II)

An inference engine for one model, DeepSeek-V4.1-Flash-1017, written from scratch for one
machine: a Mac Pro 2019 with two Radeon Pro Vega II Duo cards.

    bin-hip/ds-completion -m <model.gguf> --rt <dense-fp8.gguf> -p "prompt"

Priorities, in order: correctness (outputs that match the official reference implementation),
clarity, performance. Non-goals: other models, other quantizations, other hardware, serving
many users at once.

How to build and run it: [QUICKSTART.md](QUICKSTART.md).

## Status (2026-12-12, step 327)

What the engine does today, at sclk 6 (the GPU clock level). What was built, measured and then
removed is under "Earlier, and removed" below.

- **Speed:** 45.4 t/s mean (35-57) on the 8 held-out prompts with speculative decoding
  and the adaptive expert cache, every output byte-identical to plain greedy decoding (the
  baseline of `scripts/check.py speed`, step 316; 45.40 in step 327's run). Plain generation
  is 22-23 t/s ([docs/timing.md](docs/timing.md)).
- **Exact and deterministic:** fp8 and fp4 weights computed exactly on hardware without them;
  with `--canon` the output does not depend on where an expert runs. Gated per layer and end to
  end against the official implementation.
- **Prompt processing:** by default in chunks of 512: 96-101 t/s on a 1,989-token prompt, 68-69
  with `--canon` (step 211); the CPU's experts set the pace. Layer by layer with each layer's
  experts loaded onto the GPUs first (`--prefill-load`, steps 215-233): 133 t/s with `--canon`
  at 1,989 tokens and 203 at 6,106 (the speed check's baselines), 176 at 30,504, the same
  bytes; with the adaptive cache 162 and 202. Not the engine's default; `scripts/chat.sh` and
  `scripts/serve.sh` use it, and a prompt of fewer than 700 tokens still runs in chunks
  (step 232; [docs/prefill.md](docs/prefill.md)).
- **The start:** the cache's first loads wait for the experts' memory to be registered with
  the GPUs: 72-285 s with the model in the page cache, and with `--cache-wait` the engine is
  loaded in 88 s and more. With the model's files on 2 MiB pages of the hugetlb pool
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
- **Checks:** `scripts/check.py` in four sizes: `unit` (30 s, no model), `default` (~5 min),
  `speed` (21-41 min), `complete` (~72 min) (steps 186-190; [docs/testing.md](docs/testing.md));
  clang-tidy with 0 findings (step 269).
- **Depends on** llama.cpp for the tokenizer and the GGUF reader, and in the reference path
  ggml: upstream, at one commit of its main branch (steps 168, 270); ROCm 6.3.4; Python's
  standard library for the server.
- **One machine, one sequence at a time, text only.**

### Earlier, and removed

Each number is of its time, not comparable with the status above without its step.

- **The model on the CPU alone:** 3.5 t/s, as llama.cpp with the DeepSeek-V4.1 PR. It was a
  program of its own, `ds-ref`, removed in step 193; the last commit with it is `bb42f51`.
- **The model in two halves on two machines:** 50.9 t/s on the held-out prompts against 44.6
  on one machine then, the same outputs (steps 110-112). Removed in step 178: the machines
  took turns, and it was a second path through every call of the runtime.
- **The held-out mean, step by step:** 44.6 at step 104 (this page's number until step 328),
  44.88 as the speed check's first baseline, 45.36 after steps 307-309
  (`results/heldout-history/`, `results/speed/history.tsv`).

## The product and the tools around it

Three kinds of code live here, and the directories alone do not say which is which
(file by file: [docs/overview.md](docs/overview.md), "Code map"):

| | what | where |
|---|---|---|
| **The product** | the engine with the GPU runtime (`bin-hip/ds-completion --rt ...`), the HTTP server in front of it, and `fp8pack`, which makes one of its files | `apps/ds_completion.cpp`, `apps/fp8pack.cpp`, `src/`, `server/ds_server.py`, `scripts/serve.sh`, `scripts/chat.sh`, `placements/` |
| **What checks it** | the test programs, the fixed runs of `scripts/check.py`, the official Python reference and the golden data it writes (a second implementation of the model on the CPU was removed in steps 192-194) | `tests/`, `scripts/check.py`, `ref/` |
| **Tools** | benchmarks, the runner of measurements and the readers of records and traces, the inspector, every measurement's raw output | `tools/`, `scripts/` (the rest), `results/` |

`make product`, `make tests` and `make tools` build one kind each (`make`: all three).
The second and third may depend on the product; the product does not depend on them
(steps 169-173): `ds-completion` has no CPU path and includes nothing of it. The model on the
CPU alone was a program of its own, `bin/ds-ref`, until step 193.

## The documents

Two in this directory: this page and [QUICKSTART.md](QUICKSTART.md) (what it needs, how to
build, check and start it, the limits).

| | |
|---|---|
| [docs/running.md](docs/running.md) | every option, which settings suit which job, the model in the page cache or on huge pages |
| [docs/steps.md](docs/steps.md) | the lab notebook: every step in order, what was done, measured and decided. "README step N" and "step N", in code comments, results files and the other documents, mean its section "Step N" (it was this file until step 156) |
| [docs/steps-index.md](docs/steps-index.md) | every step in one row: its number, its title and what it found, in a line |
| [docs/overview.md](docs/overview.md) | a 20-minute read: what was built, how a token is computed, what we learned, what is open, the code map; what it said before in its last section |
| [docs/timing.md](docs/timing.md) | where the time goes: what holds today, section by section, and what it said before under "Earlier" |
| [docs/prefill.md](docs/prefill.md) | how the prompt is processed today: chunk by chunk, layer by layer, with the experts loaded |
| [docs/numerics.md](docs/numerics.md) | operand types, how they map to the GPUs, accumulation |
| [docs/plan.md](docs/plan.md) | what is open: the items not done, the plans in progress, the ideas |
| [docs/plan-done.md](docs/plan-done.md) | the plan's items and sections that are done, removed or closed, as written |
| [docs/confusing.md](docs/confusing.md) | where the code is hard to follow: a list from readers, each item with its status; the queue of the readability work |
| [docs/process.md](docs/process.md) | how the work was approached: the method, the decision log and predictions against outcomes up to step 332, mistakes |
| [docs/testing.md](docs/testing.md) | what checks the engine today: the terms (golden set, variant, table, held-out), every test with its target, what it needs and how long it takes |
| [docs/reproduce.md](docs/reproduce.md) | how to rebuild the setup and which command produced which results file |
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
`docs/plan.md`, and the same for OVERVIEW, TIMING, NUMERICS, PROCESS and REPRODUCE.

## Docs and commits

A change that measured or decided something a later reader needs is a step: an entry at the
end of `docs/steps.md` (the question, what was expected, the run, the result, the decision) and
its row in `docs/steps-index.md`, in the same commit. Any other change (a refactor with the same
outputs, a cleanup, a change of documents) is its commit message and its pull request, and no
step. Either kind updates `docs/reproduce.md` for a new script or results file, and the
documents whose statements it made wrong. The documents say what holds today: what one said
before is in git and in the steps, and a current number stands in this page's status, with
links to it from the others. New results files start with a `#` header naming the command or
script, the commit, the clock level and the date. A change is a pull request, opened when the code builds and the short checks pass; its long check runs while it is read, and the result is added to it (step 298). (The rule for the assistant is in the sandbox's CLAUDE.md; [CLAUDE.md](CLAUDE.md) here is an agent's first page: what to run, where things are, which document answers what.)
