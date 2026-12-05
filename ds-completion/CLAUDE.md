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
| how to build, every option, the current numbers, the limits | `QUICKSTART.md` |
| how a token is computed, what was learned | `docs/overview.md` (20 minutes) |
| what is open, what comes next | `docs/plan.md`: the "Overview" tables, then the dated plans |
| which step did something, each step in a line | `docs/steps-index.md` (`grep -n -i word docs/steps-index.md`) |
| what step N did | `docs/steps.md`: `grep -n '^## Step N:' docs/steps.md`, then read from that line |
| why something was decided | `docs/process.md` (one row per step) |
| which command made a results file | `docs/reproduce.md` |
| what each check is | `docs/testing.md` |
| where the time goes | `docs/timing.md`, `docs/prefill.md` |
| what a `DS_*` variable does | `docs/switches.md` |

`docs/steps.md` is 640 KB: never read it whole. Find the step in `docs/steps-index.md`, then
its heading, and read that section. In comments and older documents "README step N" means its "Step N", and "PLAN.md",
"PROCESS.md" and the like are `docs/plan.md`, `docs/process.md`.

## How a change is made

- One small change at a time that breaks nothing, on its own branch, as a pull request.
- A step: the question, what is expected, the run, the result, the decision. A result inside
  the noise (2% in `check.py speed`) is not claimed.
- The documents move in the same commit: `docs/steps.md` (a new "Step N" at the end),
  `docs/steps-index.md` (a row at the end), `docs/process.md` (a row), `docs/reproduce.md` (a
  new script or results file), and `QUICKSTART.md`, `docs/overview.md`, `docs/plan.md`,
  `docs/timing.md` and the status in `README.md` when what they say changed.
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
- Environment variables `DS_*` switch checks and older forms of a kernel on and off at the
  point of use: `docs/switches.md` has every one. A switch read as set / unset is on at any
  value, `=0` too. A record (`--record`) lists the ones set.
