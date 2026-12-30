# ds-completion: notes for an agent

The page to read first when working in this directory. It says where things are and what to
run; it repeats nothing that another document owns. The sandbox's `../CLAUDE.md` has the docs
rule in full and the list of past mistakes (most of them from other projects in the sandbox).

## What this is

An inference engine for one model (DeepSeek-V4.1-Flash: its releases 1214, the default, and
1017, chosen by `DS_RELEASE`; the checks' stored outputs are 1214's) on one machine (a Mac Pro 2019,
755 GB RAM, four Vega II GPU dies, ROCm 6.3.4, Linux). Priorities, in order: correctness
(outputs that match the official reference), clarity, performance. Other models, other
hardware and many users at once are not goals.

Words: a **die** is one of the four GPU chips; **sclk** is the GPU clock level (0-8, 6 in
use); a **placement** is a file ranking the routed experts by use; the **held-out prompts**
are the 8 prompts every speed number is quoted on; the output is independent of
where an expert runs. The rest: `docs/testing.md`, "Terms".

## Build and check

    make && make HIP=1            # bin/ (CPU: fp8pack, unit tests) and bin-hip/ (GPU: ds-completion, ds-test, tools)
    make HIP=1 product            # only ds-completion and fp8pack
    scripts/check.py unit         # no model files, 10 s (five of its checks use the GPUs): after every change, documents too
    scripts/check.py default      # 6-7 min, needs the model and the GPUs: after every change to what the engine runs
    scripts/check.py speed        # ~17 min: for a change about speed
    scripts/check.py session      # ~45 min: a real session to 257,000 tokens of context; only when the person asks for it
    scripts/check.py complete     # 1-2 h: only when the person asks for it; no change requires it
    scripts/tidy.sh               # clang-tidy; 0 findings is the state to keep

Each `check.py` run builds first and ends with "all checks passed" or names what failed and
what to run next. Expected outputs are stored; `--store` replaces them and is only for a change
meant to move the outputs, after comparing with the reference.

Before any GPU run in a session: `uptime -s` and
`cat /sys/class/drm/card0/device/power_dpm_force_performance_level`. If it says `auto` (a
reboot resets it), ask the person to run `scripts/fans_full.sh` and `scripts/set_vega_freq.sh`
(sudo) and wait. The first pass after a boot is warm-up, not a measurement.

A run with the model takes minutes: redirect its output to a file and read the file; do not
pipe it through `tail`.

## Where things are

| | |
|---|---|
| `apps/ds_completion.cpp` | the program: options, the record, the two generation loops, requests, `run()` |
| `src/rt.h`, `src/rt.cpp` | `Runtime`: a token or a chunk through the model on the GPUs; most changes land here |
| `src/rt_*.cpp` | parts of `Runtime` in files of their own: `rt_trace.cpp` (profile, trace, the memory ledger), `rt_attn.cpp` (a layer's attention, the compressor, the indexer), `rt_moe.cpp` (a layer's experts: the router, the dies, the CPU, the sum), `rt_prefill.cpp` (the prompt's two paths), `rt_prefill_load.cpp` (the prompt's loads), `rt_setup.cpp` (the constructor: weights uploaded, buffers allocated; the placement's load; the destructor); `rt_internal.h`: what they share |
| `src/kernels.hip`, `src/fp8_gemv.hip`, `src/fp4_moe.hip` | the GPU kernels (HIP; compiled by hipcc) |
| `src/cpu_moe.cpp`, `src/canon_dot.cpp` | the routed experts on the CPU (AVX-512), the placement-invariant sums; `src/mxfp4.h`: their weights' layout in the GGUF |
| `src/expert_pool.*`, `src/expert_loader.*`, `src/expert_cache.*` | experts on the dies: memory, loads, the adaptive cache |
| `src/dspark.*` | the draft for speculative decoding |
| `src/prompt_tokens.*` | a prompt's text to token ids, with or without the spans that are special tokens |
| `src/model.*`, `src/engram.*` | the GGUF loader (mmap), the Engram table's rows |
| `server/ds_server.py` | the HTTP server (Anthropic Messages API) in front of `--requests` |
| `tests/`, `scripts/check.py` | the checks; `tests/data/` has what is expected |
| `ref/` | the official Python reference and what writes the golden sets |
| `tools/` | benchmarks, `ds-inspect`, `ds-tokenize` (a prompt's ids, for `tests/tokenize_check.py`); the product does not depend on them |
| `scripts/` | the scripts still in use (`scripts/README.md`); a script of one step lies with its results |
| `results/` | every measurement's raw output; a file's `#` header (or its directory's `README.txt`) says what produced it |
| `data/` | not in git: golden sets, logs, scratch |

File by file: `docs/overview.md`, "Code map". The product (what `scripts/serve.sh` runs) must
not depend on the tests or the tools.

## Which document answers what

| question | document |
|---|---|
| what it needs, how to build, check and start it, the limits | `QUICKSTART.md` |
| every option, which settings for which job, the model in the page cache or on huge pages | `docs/running.md` |
| the current numbers | the status in `README.md` |
| the first two pages for a person new to the code | `docs/start-here.md` |
| how a token is computed, what was learned | `docs/overview.md` (20 minutes) |
| what is open, what comes next | the issues: `gh issue list`; `gh issue list --label next` is what was agreed to come next. "What is open" below |
| which places of the code readers found confusing, and which are open | [issue 289](https://github.com/okuvshynov/llama-sandbox/issues/289) |
| which step did something, each step in a line | `docs/steps-index.md` (`grep -n -i word docs/steps-index.md`) |
| what step N did | `docs/steps.md`: `grep -n '^## Step N:' docs/steps.md`, then read from that line |
| why something was decided | the step (`docs/steps.md`) |
| how the work is approached, the mistakes and how they were caught | `docs/process.md` |
| which command made a results file | the file's `#` header: command or script, commit, sclk, date; for a file of the first steps without one, the step |
| what each check is | `docs/testing.md` |
| where the time goes | `docs/timing.md`, `docs/prefill.md` |
| which experts are on which die, and when they move | `docs/experts.md` |
| what a `DS_*` variable does | `docs/switches.md` |

`docs/steps.md` is over 1 MB: never read it whole. Find the step in `docs/steps-index.md`, then
its heading, and read that section. In comments and older documents "README step N" means its "Step N", and "PLAN.md",
"PROCESS.md" and the like are `docs/plan.md`, `docs/process.md`. The plan is deleted (its open items are issues now);
its text, with the numbered items that steps and comments cite: `git show 71cf318:ds-completion/docs/plan.md`.

## How a change is made

- One small change at a time that breaks nothing, on its own branch, as a pull request. The
  branch starts from `main`. On another open pull request's branch only when the change
  cannot be made without it; then `main` is merged into it as soon as that one is merged
  (GitHub goes on showing the merged commits otherwise; step 302).
- The order (step 298), so that the review and the check run at the same time:
  1. **The code is ready**: it builds without a warning, `scripts/check.py unit` passes
     (10 s; no model files, but five of its checks use the GPUs, so not beside a `speed` run), `scripts/tidy.sh` has 0 findings, and the step is written in the
     documents with what is known so far, if it is a step (below).
  2. **The pull request**: commit, push, `gh pr create`. Its text says which check is
     running. Never merge it: the person does.
  3. **The check**, started right after, its output to a file: `scripts/check.py default`
     for any change to what the engine runs; `scripts/check.py speed` as well for a change
     about speed or in a kernel, the experts, the attention or the prompt's path; and the
     check of `complete` that runs the changed code when `default` does not
     (`tests/requests_test.py` with and without `--no-spec` for the request protocol,
     `tests/sessions_check.py` for `-i`, `DS_PREFILL_LOAD=1 scripts/check.py default` for the
     prompt's loads; `docs/testing.md` has each). Documents or scripts alone: `unit` (it
     compares numbers in the documents and tests some of the scripts) and no other check, and
     the pull request says so. One check at a time: they share the GPUs.
  4. **The watch**: `scripts/pr_watch.sh N` in the background beside the check. It ends when
     the pull request has a new comment or review or is merged or closed. A comment is
     answered on the branch (a commit, or a reply when nothing changes), and the watch is
     started again. A question about what the code does is answered in the code; if it
     names a pattern, it gets a line in [issue 289](https://github.com/okuvshynov/llama-sandbox/issues/289).
  5. **The result**: when the check ends, its verdict goes into a comment on the pull
     request; if the change is a step, its lines also go into the step, as a commit on the
     same branch, and with them the rows `speed` appended to `results/speed/history.tsv`. A check that fails is said there at once, with the line that failed, and
     fixed on the branch.
- **Which kind of change it is decides where each part of it goes.** This section is the one
  place the rule is written; the sandbox's `CLAUDE.md` and `README.md` point here.

  | | a refactor, a cleanup, a removal (the same outputs); documents; the process | an optimization, or any change of what the engine computes or how fast | a measurement; an experiment that is not kept |
  |---|---|---|---|
  | a step: "Step N" at the end of `docs/steps.md`, its row at the end of `docs/steps-index.md` | no | yes | yes |
  | what was done and why | the commit message and the pull request | the step; the commit message in short | the step |
  | the check | `default`, and `speed` in a hot path; `unit` alone for documents or scripts | `default` and `speed` | none, unless code changed |
  | the check's result | a comment on the pull request | a comment on the pull request, and the step's table of checks | the step |
  | results files | the rows `speed` appended to `results/speed/history.tsv`, if it ran | `results/<topic>/`, and the rows of `history.tsv` | `results/<topic>/`, with the script that made them |
  | the code of what was not kept | | | a patch in `results/<topic>/`, named in the step |
  | the status in `README.md` | no | when a baseline moves, below | when it changes a number of the status |
  | the issues | a place of the code that is closed is ticked in [issue 289](https://github.com/okuvshynov/llama-sandbox/issues/289) | `Closes #N` in the pull request, or a comment on what is left | what it opens or closes |

- **A step** says the question, what is expected, the run, the result, the decision; its
  index row the question and what was found and decided, in a line. A choice about the
  engine made without a run is a step too; a choice about the documents or the process is
  not (this section is its record). A result inside the noise (2% in `check.py speed`) is
  not claimed. New entries go after the previous step's, in increasing order. (Up to step
  332 every change was a step.)
- **A results file** starts with a `#` header: the command or script, the commit, the sclk
  level, the date. That header is the record of what produced it; a directory of raw outputs
  has a `README.txt` instead, and a new script says at its head what it is for.
- **When a speed baseline moves** (`scripts/check.py speed --store`, only for a change meant
  to move it; it writes every baseline that moved by more than its limit, also one the change did
  not touch: look at the diff of `tests/data/speed/` and put such a line back): the status in `README.md` gets the new numbers, `results/timing/run.sh` and
  `results/timing/step.py` make `results/timing/step.txt` again, and the three tables of
  `docs/timing.md`, "Generation", are brought to it. `scripts/check.py unit` fails until
  the status equals the baselines and the tables equal `step.txt`
  (`tests/status_check.py`).
- **Every change, in the same commit:** the documents whose statements it made wrong.
  Options: `docs/running.md`. A check: `docs/testing.md`. A `DS_*` variable:
  `docs/switches.md`. The prompt's path: `docs/prefill.md`. How a token is computed, or
  where a file is: `docs/overview.md`, `docs/start-here.md` and "Where things are" above. What it needs or how it
  is built: `QUICKSTART.md`. The server: `docs/server.md`, `docs/requests.md`.
- **Not in a document:** a description of a change to a document (the commit message); what
  a document said before (git and `docs/steps.md`: no "Earlier" sections, no "was X until
  step N"); a current number in a second place (the status in `README.md` has it: link
  there, or give it only as one side of a comparison); a row per step in a second document.
- **A study that is complete** goes into `docs/frozen/`, with a row in its `README.md`: it is not brought up to date, but for a note
  at its top that names a later step. If it can be shown without the engine, the demo is a directory beside `ds-completion/`
  (as `../gpu-page-tables/`), linked from it. Its issue is closed. What holds today must not stand there alone.
- **A mistake worth keeping** is an entry in "Mistakes" of the sandbox's `CLAUDE.md`, which
  every session reads. The list in `docs/process.md` is of the mistakes up to step 332.

## What is open

Work that is open is an issue, and no document has a list of it.

- `next`: agreed to be worked on next, at most three. `idea`: not decided. `log`: a running log, not a task.
  An issue gets `next` when the person agrees to it.
- An issue says what is known (the steps), what to try, what was tried and is not worth trying again, and what
  has to hold. Small related things share one issue as a checklist; not an issue an idea.
- **Before an idea goes into an issue, look for it in `docs/steps-index.md`:** many were simulated or tried and not kept. A number gets
  its step, and today's if there is one (`docs/timing.md`, `docs/prefill.md`).
- **What was learned is in the step,** also when nothing was kept: an issue is not reviewed, and a reader without the
  network does not have it. So nothing that has to be known may stand in an issue alone.
- The pull request that finishes an issue says `Closes #N`. One that finishes a part ticks its line or comments.

## Traps of this project

- Do not run llama.cpp's own programs (`llama-cli`) on these GGUF files: they misread the
  Engram table and give garbage without an error (`docs/llama-cpp-upstream.md`).
- A safetensors download and a GGUF can be different checkpoints (once: the base release against
  the GGUF of 1017);
  check which one before comparing weights.
- Against the official reference with fp8 rounding, compare variant against matching variant
  (`docs/testing.md`): one rounding flips a whole fp8 step, so a mismatch of variants looks
  like a 2-10% error.
- Environment variables `DS_*` switch checks, logs and paths that are not the default on and
  off at the point of use: `docs/switches.md` has every one. A switch read as set / unset is on at any
  value, `=0` too. A record (`--record`) lists the ones set.
