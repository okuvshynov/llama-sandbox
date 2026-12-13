# ds-completion: notes for an agent

The page to read first when working in this directory. It says where things are and what to
run; it repeats nothing that another document owns. The sandbox's `../CLAUDE.md` has the docs
rule in full and the list of past mistakes (most of them from other projects in the sandbox).

## What this is

An inference engine for one model (DeepSeek-V4.1-Flash-1017) on one machine (a Mac Pro 2019,
755 GB RAM, four Vega II GPU dies, ROCm 6.3.4, Linux). Priorities, in order: correctness
(outputs that match the official reference), clarity, performance. Other models, other
hardware and many users at once are not goals.

Words: a **die** is one of the four GPU chips; **sclk** is the GPU clock level (0-8, 6 in
use); a **placement** is a file ranking the routed experts by use; the **held-out prompts**
are the 8 prompts every speed number is quoted on; `--canon` makes the output independent of
where an expert runs. The rest: `docs/testing.md` section 2.

## Build and check

    make && make HIP=1            # bin/ (CPU: fp8pack, unit tests) and bin-hip/ (GPU: ds-completion, ds-test, tools)
    make HIP=1 product            # only ds-completion and fp8pack: about three times faster
    scripts/check.py unit         # no model files, 30 s
    scripts/check.py default      # ~5 min, needs the model and the GPUs: after every change
    scripts/check.py speed        # 21-41 min: for a change about speed
    scripts/check.py complete     # ~72 min: before anything is called done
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
| `src/model.*`, `src/engram.*` | the GGUF loader (mmap), the Engram table's rows |
| `server/ds_server.py` | the HTTP server (Anthropic Messages API) in front of `--requests` |
| `tests/`, `scripts/check.py` | the checks; `tests/data/` has what is expected |
| `ref/` | the official Python reference and what writes the golden sets |
| `tools/` | benchmarks and `ds-inspect`; nothing depends on them |
| `scripts/` | the scripts still in use (`scripts/README.md`); a script of one step lies with its results |
| `results/` | every measurement's raw output; `docs/reproduce.md` section 6 says what produced each |
| `data/` | not in git: golden sets, logs, scratch |

File by file: `docs/overview.md`, "Code map". The product (what `scripts/serve.sh` runs) must
not depend on the tests or the tools.

## Which document answers what

| question | document |
|---|---|
| what it needs, how to build, check and start it, the limits | `QUICKSTART.md` |
| every option, which settings for which job, the model in the page cache or on huge pages | `docs/running.md` |
| the current numbers | the status in `README.md` |
| how a token is computed, what was learned | `docs/overview.md` (20 minutes) |
| what is open, what comes next | `docs/plan.md`: the "Overview" tables, then the plans in progress and the ideas |
| what was planned and is done, removed or closed | `docs/plan-done.md`: the same item numbers and section names |
| which places of the code readers found confusing, and which are open | `docs/plan.md`, "The code" |
| which step did something, each step in a line | `docs/steps-index.md` (`grep -n -i word docs/steps-index.md`) |
| what step N did | `docs/steps.md`: `grep -n '^## Step N:' docs/steps.md`, then read from that line |
| why something was decided | the step (`docs/steps.md`) |
| how the work is approached, what was predicted against what was measured, the mistakes | `docs/process.md` |
| which command made a results file | `docs/reproduce.md` |
| what each check is | `docs/testing.md` |
| where the time goes | `docs/timing.md`, `docs/prefill.md` |
| what a `DS_*` variable does | `docs/switches.md` |

`docs/steps.md` is 640 KB: never read it whole. Find the step in `docs/steps-index.md`, then
its heading, and read that section. In comments and older documents "README step N" means its "Step N", and "PLAN.md",
"PROCESS.md" and the like are `docs/plan.md`, `docs/process.md`.

## How a change is made

- One small change at a time that breaks nothing, on its own branch, as a pull request. The
  branch starts from `main`. On another open pull request's branch only when the change
  cannot be made without it; then `main` is merged into it as soon as that one is merged
  (GitHub goes on showing the merged commits otherwise; step 302).
- The order (step 298), so that the review and the check run at the same time:
  1. **The code is ready**: it builds without a warning, `scripts/check.py unit` passes
     (30 s, no GPU), `scripts/tidy.sh` has 0 findings, and the step is written in the
     documents with what is known so far, if it is a step (below).
  2. **The pull request**: commit, push, `gh pr create`. Its text says which check is
     running. Never merge it: the person does.
  3. **The check**, started right after, its output to a file: `scripts/check.py default`
     for any change to what the engine runs; `scripts/check.py speed` as well for a change
     about speed or in a kernel, the experts, the attention or the prompt's path; and the
     check of `complete` that runs the changed code when `default` does not
     (`tests/requests_test.py` with and without `--no-spec` for the request protocol,
     `tests/sessions_check.py` for `-i`, `DS_PREFILL_LOAD=1 scripts/check.py default` for the
     prompt's loads; `docs/testing.md` has each). Documents or scripts alone: no check, and
     the pull request says so. One check at a time: they share the GPUs.
  4. **The watch**: `scripts/pr_watch.sh N` in the background beside the check. It ends when
     the pull request has a new comment or review or is merged or closed. A comment is
     answered on the branch (a commit, or a reply when nothing changes), and the watch is
     started again. A question about what the code does is answered in the code; if it
     names a pattern, it gets a row in `docs/plan.md`, "The code".
  5. **The result**: when the check ends, its verdict goes into a comment on the pull
     request; if the change is a step, its lines also go into the step, as a commit on the
     same branch. A check that fails is said there at once, with the line that failed, and
     fixed on the branch.
- **A step** is written for a change that measured or decided something a later reader
  needs: the question, what is expected, the run, the result, the decision, as a new
  "Step N" at the end of `docs/steps.md` and a row at the end of `docs/steps-index.md` (the
  question and what was found and decided, in a line). A result inside the noise (2% in
  `check.py speed`) is not claimed.
- **No step** for a refactor with the same outputs, a cleanup, a removal, a change of
  documents or of process: the commit message and the pull request say what was done and
  why. (Since step 332; before it every change was a step.)
- Either way, in the same commit: `docs/reproduce.md` for a new script or results file, and
  the documents whose statements the change made wrong (`QUICKSTART.md`, `docs/overview.md`,
  `docs/plan.md`, `docs/timing.md`, the status in `README.md`).
- The documents say what holds today. Not in them: a description of a change to a document
  (the commit message), what a document said before (git, `docs/steps.md`), a current number
  in a second place (the status in `README.md` has it; link there), a row per step in
  `docs/process.md`.
- A new results file starts with a `#` header: the command, the commit, the sclk level, the date.
- New entries go after the previous step's, in increasing order.

## Traps of this project

- Do not run llama.cpp's own programs (`llama-cli`) on these GGUF files: they misread the
  Engram table and give garbage without an error (`docs/llama-cpp-upstream.md`).
- The local safetensors download and the GGUF are different checkpoints (the GGUF is 1017);
  check which one before comparing weights.
- Against the official reference with fp8 rounding, compare variant against matching variant
  (`docs/testing.md`): one rounding flips a whole fp8 step, so a mismatch of variants looks
  like a 2-10% error.
- Environment variables `DS_*` switch checks, logs and paths that are not the default on and
  off at the point of use: `docs/switches.md` has every one. A switch read as set / unset is on at any
  value, `=0` too. A record (`--record`) lists the ones set.
