# scripts/: the tools still in use

Since README step 130 this directory holds only what a next step would start. A script written
for one step lives with that step's results (`results/<topic>/`, or `results/` beside a single
results file); the step that used it names it.

| | |
|---|---|
| `check.py` | the checks as fixed runs with one verdict each: `check.py unit` (no model files, 10 s; step 186), `check.py default` (unit, the logits against stored hashes, the product's outputs against stored ids, a long prompt with its experts loaded: 6-9 min, after every change of the engine; steps 187-188, 249), `check.py speed` (the held-out prompts' t/s and three long prompts' against baselines, and two long prompts with the fastest settings, 16-30 min) and `check.py complete` (everything with a verdict; step 190; 1-2.5 h). The checks themselves are in `tests/` (docs/testing.md) |
| `tidy.sh` | clang-tidy over `src/*.cpp` and `apps/*.cpp` with the checks of `.clang-tidy`: each finding once, their number by check; exit code 0 only with none (step 265) |
| `model_cache.py` | the model's files in the page cache, in a state that registers fast: reads what is missing, probes the registration's rate (`bin-hip/reg-probe`), reads a slow shard again; `--status` only looks. `check.py` runs it first (step 204) |
| `model_hugepages.py` | the model's shards copied into a hugetlbfs directory, on 2 MiB pages that the kernel neither reclaims nor moves (step 323): `plan` (the commands for root, once per boot), `pages` (the number of 2 MiB pages alone, for `boot/install.sh`), `copy` (2.5 min, the disk read with `O_DIRECT`), `verify` (every byte against the disk), `remove`. `DS_MODEL=<the copy's first shard>` then sends `check.py`, `run_matrix.py`, `ab.py`, `serve.sh` and `chat.sh` to it |
| `run_matrix.py` | start prompts x configurations x repeats from a matrix file, one `--record` file per run (step 129); `--keep-out` also keeps each output (step 138); a prompt can be a file (`name|file|n|PATH`, step 225) |
| `speed_page.py`, `speed_page.html` | the page of `results/speed/history.tsv`, the table `check.py speed` appends to, `backfill.tsv`, what was measured before it, and `fixed-prompt.tsv`, one prompt on the workstation with huge pages: the prompt's and generation's speed by commit, written to `data/speed-page/index.html` and published from there as an artifact (step 225; docs/testing.md) |
| `expert_moves.py`, `expert_moves.html` | the page of an experts' log (`ds-completion --log-experts FILE`): the loads per second by kind, and every slot of each die at the moment its slider is on; written to `data/expert-moves/index.html`, which opens from disk |
| `records.py` | read records: groups, the spread of repeats, a comparison, a condition (step 128) |
| `model-files.sh` | the paths of the model's three files for the shell scripts (sourced by `fastest.sh`, `spec-measure.sh` and `boot/install.sh`; the Python checks take them from `tests/engine.py`; step 251) |
| `fastest.sh` | the engine's command with the fastest single-machine settings, sourced by the two scripts below so that they cannot differ (step 244): the draft and speculation, the cache at 800 loads/s with `--cache-wait` (the engine starts after the experts' registration: "The start" in README's status), `--prefill-load` (a prompt of 700 tokens or more layer by layer with its experts loaded, steps 232 and 347; its speed: the status in `README.md`) |
| `chat.sh` | an interactive chat with those settings |
| `serve.sh` | the HTTP server with the same settings, `--cache-wait` and a context of 262,144 tokens (`MAX_CTX`), and all its logs (the request log, dumps, `/metrics` every minute) in a new directory per start, for a client such as pi (step 167) |
| `spec-measure.sh`, `spec_analysis.py` | the held-out prompts with speculation and the cache, logged per step, and its analysis; the measurement most steps before 129 used |
| `trace_compare.py`, `trace_critpath.py` | read `--trace` files: two traces side by side, a verify step's critical path |
| `ab.py` | two or more builds on held-out prompts with the fastest settings, in turn, repeat by repeat: generation t/s per prompt, each build's difference to the first next to the spread of its repeats, and whether the outputs are the same bytes (step 307; it resolves ~1%, where `check.py speed` claims nothing under 2%). `--files NAME=PATH,..`: long prompts from files as chat turns with `--prefill-load`, and the prompt's seconds by build: the comparison a change of the prompt's path is claimed on. `--static`: the static placement without the adaptive cache (for a change of the draft-length rule) |
| `trace_cover.py` | a `--trace` file against a `rocprofv3 --kernel-trace` of the same run: the kernels in each span, and the ones in none |
| `trace_prefill.py` (also the layer-by-layer form, steps 215-217) | reads a `--trace` file's prompt chunks: per chunk the host's, die 0's and the other dies' time, the CPU's pairs; `--layers`: by layer and half (step 212); the prompt's loads per die, with the ones that got stuck (issue 216); last, which input each kind of block started after |
| `kernel_trace.py` | reads a `rocprofv3 --kernel-trace` file of a prompt: per die and stream the launches and device time, the home die by kernel (`--sizes`: by launch grid; step 220; `--idle`: the main stream's idle time in front of each kernel, step 223) |
| `profile_verify.py` | the `--profile` output of verify steps as a per-group timeline |
| `route_stats.py` | read `--log-routing` files (also imported by the simulators under `results/`); writes placement files (`--emit-placement`) |
| `boot/` | what the machine needs after a boot (the fans, the GPU clock, the model on huge pages), done by the boot itself: `sudo scripts/boot/install.sh` installs a service for the fans, a udev rule and a service for the GPU clock, a sysctl file for the pool of 2 MiB pages and a service that copies the model into it; `--remove` takes them away; with `DESTDIR=dir` it only writes the files there (`docs/running.md`, "At every boot") |
| `fans_full.sh`, `set_vega_freq.sh` | the Mac Pro after a boot, with sudo: the four fans at full speed; the GPU clock fixed at one level (6) on the four dies. Before any GPU program (QUICKSTART, "What it needs") |
| `fans_set.sh`, `temps_log.sh` | the four fans at a percentage between their lowest and highest speed (sudo; 50 without an argument, 100 is `fans_full.sh`); the dies' and the CPU's temperatures, the dies' power, the fans' speeds, and each die's clock with the limits the firmware holds it to (power, current, heat), a line every 5 s (step 293) or as often as asked: 0.2 to see why a clock fell. The fans at half are enough for the checks and for generation and not for a prompt of more than about a minute, which needs `fans_full.sh` (steps 294-296) |
| `smc_power.py` | with sudo: the power keys of the Mac's controller (SMC) beside the dies' clocks, and every key that changed when a clock fell to 1000 MHz; `list`: all its keys |
| `rerun_request.py` | a request of a `serve.sh` directory again on a new engine, every token's logits against the logged ones: did the engine compute the reply wrongly, or is it the model's own (issue 284) |
| `session_trace.py` | a session of `serve.sh` as a trace for ui.perfetto.dev: per request the prompt, the reasoning and the reply, between them the tools, the harness and the person, and a table of the seconds of each; with FreeHand's own files each tool call has its own time |
| `pr_watch.sh` | waits for something new on a pull request (a comment, a review, a comment on a line, merged or closed), prints it and ends: `scripts/pr_watch.sh N`, in the background beside a check (step 298; needs `gh`) |

A new measurement: a matrix file next to its results, read with `records.py`; a new script only
for what those two cannot do, and then it is filed with its results from the start.

A results file's `#` header names the command as it was at the header's commit: for a file
older than step 130 that may be `scripts/<name>` for a script that has since moved. Its place
now: `git log --follow -- <path>`.

The simulators that need numpy run with the reference's environment (`~/venvs/ds-ref/bin/python`).
