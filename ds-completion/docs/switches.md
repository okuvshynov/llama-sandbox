# The switches of the environment (`DS_*`)

Every `DS_*` variable the programs here read. Running the engine needs none of them: the first table is for files in other places,
the rest is for checks and measurements. None changes a reply, but for `DS_RELEASE` and `DS_MODEL`, which choose the model.

Read as **set** means on at *any* value: `DS_ATTN_CHECK=0` turns it on too; unset it to turn it off (`env_has`, `src/env.h`). A number goes
through `atoi`, so a text that is none is 0. `--record` writes every `DS_*` variable that is set into the record, so a misspelt one shows.
The code: `grep -rn 'env_has\|env_int\|getenv' src apps tools tests`.

## For using the engine

| variable | what it does |
|---|---|
| `DS_RELEASE` | the model's release, `1214` (default) or `1017`: its files, the server's `encoding.py` and model name, the checkpoint `ref/` reads. Read by the scripts, the server and the tests, not by `ds-completion` |
| `DS_MODEL` | the model's first shard in another place, such as the copy on huge pages ([running.md](running.md)). Read by the scripts and the tests |
| `DS_LOGS` | where `scripts/serve.sh` makes its directory of logs per start (default `~/ds-serve-logs`) |

`scripts/serve.sh` also reads `PORT`, `MAX_CTX`, `RESERVE_GB`, `TOKEN_RECORD` and `PI_CODING_AGENT_DIR`: its head says what they are.

## To run the checks on another path

In front of a command, most often `scripts/check.py` ([testing.md](testing.md), section 1).

| variable | read as | what it does | step |
|---|---|---|---|
| `DS_PREFILL_LAYERS` | set | `--prefill-layers` | 215 |
| `DS_PREFILL_LOAD` | set | `--prefill-load`, without its least prompt length, as the checks' prompts are short | 216, 232 |
| `DS_SPLIT_HEAD` | set | `--split-head`; ignored without a placement on another die, where the option is an error | 376 |
| `DS_PREFILL_ALL_LAYERS` | set | every layer runs every prompt token whole; without it the layers from the last kv source up leave out what nothing reads. Read by `ds-test` too | 347, 362, 393 |
| `DS_EARLY_ROWS` | a number, default 3 | the rows per token that a die copies back early. `1` forces the second copy, a path that is otherwise rare | 97 |
| `DS_LOAD_COST` | a decimal number | the time of a prompt's load on a die that shares its card's bus link, against 1 on one that does not. Default: 1.5 for direct loads, 1.15 for the others | 361 |

## Checks: the same work twice, compared

Each prints a count of differences on stderr at exit; 0 is expected. Not for timings.

| variable | read as | what it does | step |
|---|---|---|---|
| `DS_ATTN_CHECK` | set | every token of a batched attention launch again alone | 68 |
| `DS_IDX_CHECK` | set | every indexer query of a prompt unit again with the one-query kernels; with candidate blocks the source's masks too | 221, 348 |
| `DS_CMP_CHECK` | set | after a prompt unit's compressor the same tokens one by one over its result, which must not change | 222 |

## Read by one tool, test or script

| variable | what it does | read in |
|---|---|---|
| `DS_DRAFT_TOKEN_LOG` | a file to write: per verify step the drafted and the emitted token ids | `apps/ds_completion.cpp` |
| `DS_DRAFT_SALIENCY_LOG` | a file to write: per draft routing decision, `layer block_pos expert_id gate_value act_norm` (study: REAP-style expert saliency) | `src/dspark.cpp` |
| `DS_DRAFT_KEEP` | a file listing `layer expert_id` pairs the draft's router may choose; others get bias −1e30 (study: expert pruning, steps 124-125, dspark-reap) | `src/dspark.cpp` |
| `DS_SESSION` | the private file of the session check, in another place | `tests/session_check.py` |
| `DS_BIN` | another `ds-completion` for the request test's header cases | `tests/requests_test.py` |
| `DS_ATTN_DUMP`, `DS_ATTN_PER` | a file to write: the attention core's results; the tokens per launch in it (default 8) | `tools/bench_slices.cpp` |
| `DS_ENCODING_DIR`, `DS_TOKENIZER` | the `encoding.py` directory and the `tokenizer.json` of the reference tokenizer's cases | `ref/tokenize_cases.py` |
| `DS_BOOT_SYS`, `DS_BOOT_WAIT` | for `tests/boot_test.py`: another tree in place of `/sys`; the seconds to wait for a device's files | `scripts/boot/` |

## Adding and removing one

A new switch gets its row here in the commit that adds it. One for a measurement is removed when the measurement is written down: to
compare with an older form, build that step's commit.

A name that is in a step or a results file and not here was removed. Those of steps 219 and 348 to 373 that kept an older form are read up to commit f6b6451, whose copy of this page lists them;
`git show f6cfe7d:ds-completion/docs/switches.md` has the earlier ones, each with the commit or the patch that still reads it.
