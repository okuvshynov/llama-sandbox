# ds-completion: the switches of the environment (`DS_*`)

Every `DS_*` variable the programs here read. But for the first three they are not options: each
was added for one step's measurement or check and is read where it takes effect, so the
command line does not show them. `ds-completion --record` writes every `DS_*` variable that
is set into the record (`env.ds`), read by the program or not, so a misspelt one shows too.

How they are read (`src/env.h`), which matters for the values:

- **set / unset** (`env_has`): the variable is on when it is set to *any* value. `DS_ATTN_CHECK=0`
  turns it on, like `DS_ATTN_CHECK=1`. To turn it off, unset it.
- **a number** (`env_int`): the value through `atoi` (`DS_LOAD_COST`: `atof`); a text that is no number is 0. Unset:
  the default in the table.
- **a path**: a file to read or to write.

None of the engine's own changes the output (`DS_RELEASE` and `DS_MODEL` choose the model): the steps that added them say so, and the
checks below are how it was shown.

To find the code: `grep -rn 'env_has\|env_int\|getenv' src apps tools`.

## For using the engine

The three a user may want; the rest of this page is for measuring and checking.

| variable | read as | what it does | step | read in |
|---|---|---|---|---|
| `DS_MODEL` | a path | the model's first shard somewhere else, such as the copy on huge pages (default: the one in `~/llms/DeepSeek-V4.1-Flash-1214/UD-Q8_K_XL/`) | 323 | `tests/engine.py`, `scripts/model-files.sh`, `scripts/run_matrix.py` |
| `DS_RELEASE` | a text (default `1214`) | the files of another release of the model, by the date in its name (`~/llms/DeepSeek-V4.1-Flash-<release>/`): the model, `dense-fp8.gguf`, the draft, for the server its `encoding.py` and the model's name (`docs/server.md`, "Two releases"), and for `ref/` the checkpoint on Hugging Face. The stored outputs of the checks are the default release's | | the same, `server/ds_server.py` and `ref/weights.py` |
| `DS_LOGS` | a path | where `scripts/serve.sh` makes its directory of logs per start (default `~/ds-serve-logs`) | 167 | `scripts/serve.sh` |

`scripts/serve.sh` also reads `PORT`, `MAX_CTX`, `RESERVE_GB` (the engine's `--reserve-gb`), `TOKEN_RECORD` (`0`: no token record) and `PI_CODING_AGENT_DIR`: its head says what they are.

## Paths that are not the default

For running a command, most often `scripts/check.py`, on a path that an option would
otherwise turn on (docs/prefill.md, docs/testing.md section 1).

| variable | read as | what it does | step | read in |
|---|---|---|---|---|
| `DS_PREFILL_LAYERS` | set / unset | the prompt layer by layer, as `--prefill-layers` | 215 | `apps/ds_completion.cpp` |
| `DS_PREFILL_LOAD` | set / unset | the prompt layer by layer with each layer's experts loaded first, as `--prefill-load`, but without the least prompt length (the option runs a prompt of fewer than 700 tokens chunk by chunk; the checks' prompts are short) | 216, 232 | `apps/ds_completion.cpp` |
| `DS_SPLIT_HEAD` | set / unset | the output head's rows split over the dies, as `--split-head`; without a placement on another die it does nothing (the option is an error there) | 376 | `src/rt_setup.cpp` |
| `DS_ROWS_MAIN_STREAM` | set / unset | a chunk's rows from the other dies are copied into the home die in its main stream, as before step 350 (default: on the gather stream, beside the next unit's front) | 350 | `src/rt_setup.cpp` (used in `src/rt_moe.cpp`) |
| `DS_PREFILL_MARGIN` | N | with the loads: the tokens at the prompt's end that the layers from the last kv source up keep right beyond the windows (default: by what reads them, 0 / 128 with the draft / the cache's units, step 352; 512 is what it was before) | 352 | `src/rt_setup.cpp` (used in `src/rt_prefill.cpp`) |
| `DS_REFILL_WAIT` | set / unset | with the loads and the cache: a prompt ends when its borrowed slots hold experts again, as before step 354 (default: their loads are left to the cache and the reply starts) | 354 | `src/rt_setup.cpp` (used in `src/rt_prefill_load.cpp`) |
| `DS_CACHE_NO_ADOPT` | set / unset | with the loads and the cache: the cache loads the experts it wants of a prompt's layer into its own slots, as before step 373 (default: it keeps them where the prompt loaded them) | 373 | `src/rt_setup.cpp` (used in `src/rt_prefill_load.cpp`) |
| `DS_LOAD_COST` | X | with the loads: the time of a load on a die that shares its card's bus link with another loading die, against 1 on a die that does not; a layer's loads are shared out by it (default: 1.5 for direct loads, 1.15 for the others; 1: equal counts as far as the free slots allow, which is not the order before step 361: that took the slot free the longest, on any die, and has no switch) | 361 | `src/rt_setup.cpp` (used in `src/rt_prefill_load.cpp`) |
| `DS_PREFILL_ALL_LAYERS` | set / unset | every layer runs every prompt token whole, as before step 347 (default, with the loads: a layer above the last kv source runs the prompt's last tokens only, and that source only its compressor for the tokens before its own last ones, step 362; default, with the loads or without: the last layer runs no expert for the tokens before the prompt's last, step 393); read by `ds-test` too | 347, 362, 393 | `apps/ds_completion.cpp`, `tests/ds_test.cpp` |
| `DS_FP8_AHEAD` | N | 0: a prompt's fp8 matrices with 64-lane rows through step 226's kernel (default 1: step 363's, for 64 inputs or more; the same bits) | 363 | `src/fp8_gemv.hip` |
| `DS_PREFILL_HOME_EXPERTS` | set / unset | with the loads: the home die runs its own experts in the prompt, as in step 216 (default: they are loaded onto the other dies) | 219 | `apps/ds_completion.cpp` |
| `DS_ENGRAM_ONE` | set / unset | an engram layer's gate one token per launch, as before step 349 (default: a chunk's tokens in one launch) | 349 | `src/rt_setup.cpp` (used in `src/rt.cpp`) |
| `DS_IDX_CANDS_ONE` | set / unset | an indexer query with candidate blocks (past 16,384 compressed positions) runs alone and scores every key, and the compressor token by token there, as before step 348 (default: with the unit's, and only the candidates' keys, step 389) | 348 | `src/rt_setup.cpp` (used in `src/rt_attn.cpp`) |
| `DS_EARLY_ROWS` | a number, at least 1 (default 3) | the rows per token a die copies back early; `1` forces the second copy everywhere, a path that is otherwise rare | 97 | `src/rt_setup.cpp` |

## Checks: the same work twice, compared

Each prints a count at exit on stderr; 0 differences is expected. They slow the run down:
not for timings.

| variable | read as | what it does | step | read in |
|---|---|---|---|---|
| `DS_ATTN_CHECK` | set / unset | every token of a batched attention launch again alone, the results compared | 68 | `src/rt_setup.cpp` (used in `src/rt_attn.cpp`) |
| `DS_IDX_CHECK` | set / unset | every indexer query of a prompt unit again with the one-query kernels, the selections compared, and with candidate blocks the source's masks (step 348) | 221 | `src/rt_setup.cpp` (used in `src/rt_attn.cpp`) |
| `DS_CMP_CHECK` | set / unset | after a prompt unit's compressor the same tokens one by one over its result: the cache rows, the index keys and the group state must not change | 222 | `src/rt_setup.cpp` (used in `src/rt_attn.cpp`) |

## Logs and profiles

| variable | read as | what it does | step | read in |
|---|---|---|---|---|
| `DS_DRAFT_TOKEN_LOG` | a path, written | per verify step the drafted token ids and the emitted ones | 92 | `apps/ds_completion.cpp` |

## Read by a tool, a test or a script only

| variable | read as | what it does | step | read in |
|---|---|---|---|---|
| `DS_ATTN_DUMP` | a path, written | `bench-slices` writes the attention core's results of three passes; the files of two runs are compared with `cmp` | 227 | `tools/bench_slices.cpp` |
| `DS_ATTN_PER` | a number (default 8) | with `DS_ATTN_DUMP`: tokens per launch | 227 | `tools/bench_slices.cpp` |
| `DS_BOOT_SYS` | a path (default `/sys`) | another tree in place of `/sys` for the boot scripts, for their test (`tests/boot_test.py`) | commit 81e1272 | `scripts/boot/fans.sh`, `scripts/boot/gpu-clock.sh` |
| `DS_BOOT_WAIT` | a number of seconds (default 60 for the fans, 30 for the clock) | how long a boot script waits for its device's files to appear | commit 81e1272 | `scripts/boot/fans.sh`, `scripts/boot/gpu-clock.sh` |
| `DS_ENCODING_DIR` | a path | the directory of the release's `encoding.py` for the reference tokenizer's cases (default: the 1214 release's `official/encoding`) | 338 | `ref/tokenize_cases.py` |
| `DS_TOKENIZER` | a path | the `tokenizer.json` those cases read (default `~/llms/ds-flash/tokenizer.json`) | 338 | `ref/tokenize_cases.py` |
| `DS_BIN` | a path | the request test's header cases against another `ds-completion` (default `bin-hip/ds-completion`) | 183 | `tests/requests_test.py` |

## Names in the documents that the tree no longer reads

Old steps and old results files' headers name these in their commands. A grep through the code finds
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
| `DS_FP8_PAD`, `DS_F32_PAD`, `DS_STALL_SPLIT`, `DS_FP8_VIRT`, `DS_FP8_GEMM_VIRT` | 101, 102, 104, 226 | removed in step 311 (the default is all there is); a build of commit 99c474f |
| `DS_ATTN_TOK`, `DS_ATTN_OLD`, `DS_ATTN_NEW_FROM`, `DS_IDX_PER_TOKEN`, `DS_CMP_PER_TOKEN` | 221, 222, 227, 228 | removed in step 312; a build of commit 99c474f |
| `DS_CARRY_MAIN`, `DS_CACHE_LAYERS` | 224, 231 | removed in step 313; a build of commit 99c474f |
| `DS_DRAFT_KEEP`, `DS_DRAFT_KEEP_RESIDENT` | 124, 125 | removed in step 315; a build of commit f4baf66 |
| `DS_DRAFT_PROFILE`, `DS_DRAFT_ROUTE_LOG` | 22 and 62, 87 | removed in step 318; a build of commit ee861d0 |

## No older forms behind a switch

The aim, not yet the state: several under "Paths that are not the default" keep an older form ("as before step N") and can go. Twelve
others used to keep the form before a step alive in the code, each the "before" of
a measurement, each a second path through a kernel or the runtime that no check ran. Steps
311 to 313 removed them (step 135 had removed others the same way); the last table has the
commit that still reads them. To compare with the form before a step, build that step's
commit; a switch for a new measurement is removed when the measurement is written down.

A new switch gets its row here in the commit that adds it, and a removed one moves to the
last table.
