# ds-completion: the switches of the environment (`DS_*`)

Every environment variable the programs here read, in one table. They are not options: each
was added for one step's measurement or check and is read where it takes effect, so the
command line does not show them. `ds-completion --record` writes every `DS_*` variable that
is set into the record (`env.ds`), read by the program or not, so a misspelt one shows too.

How they are read (`src/env.h`), which matters for the values:

- **set / unset** (`env_has`): the variable is on when it is set to *any* value. `DS_ATTN_OLD=0`
  turns it on, like `DS_ATTN_OLD=1`. To turn it off, unset it.
- **a number** (`env_int`): the value through `atoi`; a text that is no number is 0. Unset:
  the default in the table.
- **a path**: a file to read or to write.

None of them changes the output with `--canon`: the steps that added them say so, and the
checks below are how it was shown. Without `--canon` the output follows where the experts run
(step 31), so the switches that change what is loaded where (`DS_PREFILL_LOAD`,
`DS_DRAFT_KEEP`) should be able to change its last bits, as any change of the placement
does (reasoned from step 31, not measured).

To find the code: `grep -rn 'env_has\|env_int\|getenv' src apps tools`.

## Paths that are not the default

For running a command, most often `scripts/check.py`, on a path that an option would
otherwise turn on (docs/prefill.md, docs/testing.md section 7).

| variable | read as | what it does | step | read in |
|---|---|---|---|---|
| `DS_PREFILL_LAYERS` | set / unset | the prompt layer by layer, as `--prefill-layers` | 215 | `apps/ds_completion.cpp` |
| `DS_PREFILL_LOAD` | set / unset | the prompt layer by layer with each layer's experts loaded first, as `--prefill-load`, but without the least prompt length (the option runs a prompt of fewer than 700 tokens chunk by chunk; the checks' prompts are short) | 216, 232 | `apps/ds_completion.cpp` |
| `DS_PREFILL_HOME_EXPERTS` | set / unset | with the loads: the home die runs its own experts in the prompt, as in step 216 (default: they are loaded onto the other dies) | 219 | `apps/ds_completion.cpp` |

## Checks: the same work twice, compared

Each prints a count at exit on stderr; 0 differences is expected. They slow the run down:
not for timings.

| variable | read as | what it does | step | read in |
|---|---|---|---|---|
| `DS_ATTN_CHECK` | set / unset | every token of a batched attention launch again alone, the results compared | 68 | `src/rt_setup.cpp` (used in `src/rt_attn.cpp`) |
| `DS_IDX_CHECK` | set / unset | every indexer query of a prompt unit again with the one-query kernels, the selections compared | 221 | `src/rt_setup.cpp` (used in `src/rt_attn.cpp`) |
| `DS_CMP_CHECK` | set / unset | after a prompt unit's compressor the same tokens one by one over its result: the cache rows, the index keys and the group state must not change | 222 | `src/rt_setup.cpp` (used in `src/rt_attn.cpp`) |
| `DS_EARLY_ROWS` | a number, at least 1 (default 3) | with `--canon`: the rows per token a die copies back early; `1` forces the second copy everywhere, a path that is otherwise rare | 97 | `src/rt_setup.cpp` |

## The form before a step, kept for comparisons

Each gives the same bits as the default and another speed: the "before" of a measurement.
The step says what the difference was.

| variable | read as | what it does | step | read in |
|---|---|---|---|---|
| `DS_FP8_PAD` | a number (default 64) | bytes added to an fp8 matrix's rows when they would lie a multiple of 4096 bytes apart; `0`: the layout before, which reads at half speed | 101 | `src/fp8_gemv.hip` |
| `DS_F32_PAD` | a number (default 16) | the same for f32 rows, in floats; `0`: the layout before | 102 | `src/kernels.hip` |
| `DS_STALL_SPLIT` | a number (default 1) | `0`: a light launch of 2017-2048 waves goes out as one launch (~48 us) and not as two | 102 | `src/fp8_gemv.h` |
| `DS_FP8_VIRT` | a number (default 1) | `0`: the fp8 GEMV for 3 to 8 inputs without the kernel of step 104 | 104 | `src/fp8_gemv.hip` |
| `DS_FP8_GEMM_VIRT` | a number (default 1) | `0`: the many-input fp8 kernel of step 40 for 64-lane rows | 226 | `src/fp8_gemv.hip` |
| `DS_ATTN_TOK` | a number, 1 to 64 (default 64) | tokens per launch of the attention core; `8`: as before step 227 | 227 | `src/rt_attn.cpp` |
| `DS_ATTN_OLD` | set / unset | the attention's first partial kernel at any number of tokens | 227 | `src/kernels.hip` |
| `DS_ATTN_NEW_FROM` | a number (default 16) | the second partial kernel from this many tokens per launch (not read when `DS_ATTN_OLD` is set) | 228 | `src/kernels.hip` |
| `DS_IDX_PER_TOKEN` | set / unset | the indexer one query per launch in a prompt too, as before step 221 | 221 | `src/rt_setup.cpp` (used in `src/rt_attn.cpp`) |
| `DS_CMP_PER_TOKEN` | set / unset | the compressor token by token in a prompt too, as before step 222 | 222 | `src/rt_setup.cpp` (used in `src/rt_attn.cpp`) |
| `DS_CARRY_MAIN` | set / unset | on the layer paths: the residual stream's copies from and to host memory on die 0's main stream, as before step 224 | 224 | `src/rt_prefill.cpp` |
| `DS_CACHE_LAYERS` | a number (default 1) | `0`: no swaps of the cache between the prompt's layers, as in step 230 | 231 | `src/rt_prefill.cpp` |

## Logs and profiles

| variable | read as | what it does | step | read in |
|---|---|---|---|---|
| `DS_DRAFT_PROFILE` | set / unset | the draft's GPU time per part, summed over the run, printed at exit | 22 | `src/dspark.cpp` |
| `DS_DRAFT_ROUTE_LOG` | a path, written | per draft call the experts its router chose | 87 | `src/dspark.cpp` |
| `DS_DRAFT_TOKEN_LOG` | a path, written | per verify step the drafted token ids and the emitted ones | 92 | `apps/ds_completion.cpp` |

## A study of the draft's experts

| variable | read as | what it does | step | read in |
|---|---|---|---|---|
| `DS_DRAFT_KEEP` | a path, read | lines "layer expert": the experts the draft's router may choose; with the draft's experts in the home die's pool the others are not loaded and their slots go to the main model. How often drafts are accepted can change, the output cannot (the main model verifies) | 124, 125 | `src/dspark.cpp` |
| `DS_DRAFT_KEEP_RESIDENT` | a number (default 0) | with `DS_DRAFT_KEEP`: not 0 loads the others all the same (step 124's measurement) | 124 | `src/dspark.cpp` |

## Read by a tool, a test or a script only

| variable | read as | what it does | step | read in |
|---|---|---|---|---|
| `DS_ATTN_DUMP` | a path, written | `bench-slices` writes the attention core's results of three passes; the files of two runs are compared with `cmp` | 227 | `tools/bench_slices.cpp` |
| `DS_ATTN_PER` | a number (default 8) | with `DS_ATTN_DUMP`: tokens per launch | 227 | `tools/bench_slices.cpp` |
| `DS_BIN` | a path | the request test's header cases against another `ds-completion` (default `bin-hip/ds-completion`) | 183 | `tests/requests_test.py` |
| `DS_LOGS` | a path | where `scripts/serve.sh` makes its directory of logs per start (default `~/ds-serve-logs`) | 167 | `scripts/serve.sh` |

## Names in the documents that the tree no longer reads

`docs/reproduce.md` names these in the commands of old steps. A grep through the code finds
nothing: each was removed, or existed only with a patch from `results/` applied or in a build
that was not kept.

| variable | step | where it is now |
|---|---|---|
| `DS_ROUTE_AHEAD`, `DS_ROUTE_LOG` | 63 | removed in step 135; a build of commit 8798740 |
| `DS_DRAFT2_LOG` | 107 | removed in step 133; a build of commit 012bf44 |
| `DS_FP8_LDS64` | 65 | `results/decode-next/fp8-lds64.patch` |
| `DS_SPIN_WAIT` | 81 | `results/cpu-decode/spin-wait.patch` |
| `DS_LOAD_GATE`, `DS_LOAD_PER_LAYER` | 85 | `results/decode-next/load-gate.patch` |
| `DS_VERIFY_HALVES` | 94 | `results/decode-next/verify-halves.patch` |
| `DS_T_POOLPAD` | 102 | `results/decode-next/pool-pad.patch` |
| `DS_EXP_LAYERS` | 214 | step 213's scratch binary, not in the history |
| `DS_EXP_SKIP_HOME` | 220 | `results/prefill/1201-kernels/skip-home.patch` |

## To decide

Twelve switches keep the form before a step alive in the code. Each was the "before" of a
measurement that is made and written down, and each is a second path through a kernel or the
runtime that the checks do not run. Which of them a next measurement would still want is the
person's to say; step 135 removed such switches once (`DS_ROUTE_AHEAD` and others) and kept
the checks.

A new switch gets its row here in the commit that adds it, and a removed one moves to the
last table.
