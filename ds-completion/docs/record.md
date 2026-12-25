# `--record`: a run as one JSON object

`ds-completion --record FILE` writes what a run was given and what came of it. A test is then a
run, or several, and a check of the records; the engine never judges its own. For one prompt
(not with `-i` or `--requests`). How the fields came about: steps 115-129.

    bin-hip/ds-completion ... --record run.json --record-label config=fastest,prompt=p30k,rep=1

The file is opened before the model loads and written after the generation. A run that fails or
is killed in between leaves it **empty**: an empty record means "did not finish". A directory that
does not exist is reported in the first second, not after the load.

## An example

A prompt of 30,507 tokens and 300 tokens of reply with the fastest settings (a run of
`scripts/check.py speed`, 2026-12-24):

```json
{
  "schema": 1,
  "label": {"config": "fastest", "prompt": "p30k", "rep": "1"},
  "args": {"mode": "chat", "effort": 75, "n": 300, "threads": 16, "runtime": true, "canon": true, "spec": true,
           "placement": "placements/study30.txt", "cache_loads": 800, "cache_period": 8, "cache_window": 256, "cache_min": 2,
           "cache_wait": true, "spec_n": 0, "temp": 0, "top_p": 1, "seed": 0,
           "profile": false, "trace": false, "spec_log": false, "log_routing": false},
  "prompt": {"tokens": 30507, "hash": "fnv1a64:a3e80448e0fbff7a"},
  "env": {"gpu_sclk": [6, 6, 6, 6], "ds": {}},
  "read_bytes": {"load": 0, "prompt": 0, "gen": 0},
  "spec": {"steps": 74, "plain_steps": 1, "accepted": 227, "verified": [2, 2, 6, 20, 21, 23], "draft_ms": 535.0, "verify_ms": 5998.4},
  "experts": {"gpu_uses": 3932753, "cpu_uses": 11167, "dies": [0, 1, 2, 3], "placed": [778, 1760, 1760, 1760],
               "cache": {"rebalances": 34, "swaps_planned": 5971, "loads_started": 3997, "loads_published": 3994,
                         "loads_started_by_die": [0, 1250, 1308, 1439]}},
  "output": {"tokens": 300, "hash": "fnv1a64:38770da203d5e097"},
  "counters": {"load_s": 51.788, "prompt_s": 54.4121, "prompt_tps": 560.666, "gen_tokens": 300, "gen_s": 6.5654, "gen_tps": 45.694}
}
```

## The fields

| field | what |
|---|---|
| `schema` | 1 |
| `label` | the names given with `--record-label key=value[,key=value...]` (repeatable), as strings in the order given; `{}` without it. The program never reads them. A key twice, a part without `=`, or a label without `--record` is refused before the load |
| `args` | options as they took effect: one not given has its default, and `n` is the limit after `--max-ctx` capped it. `spec_n` 0: the number of drafts verified is chosen per step. `temp` 0: greedy. `runtime` and `canon` are always true today. **Not every option is here**: below |
| `prompt` | the number of tokens, and a hash of their ids after the chat template (FNV-1a, 64 bits, each id as four bytes, least significant first). Equal hashes: the same tokens ran, whatever text or options produced them |
| `env.gpu_sclk` | the GPU clock setting per AMD card as the run started: the level (0-8) where it is fixed, `"auto"` (or another mode's name) where the driver moves it, as after a reboot, `"unknown"` if it could not be read |
| `env.ds` | every environment variable named `DS_*` with its value ([switches.md](switches.md)), read by the program or not, so a misspelt one shows too |
| `read_bytes` | what this process fetched from storage while loading, in the prompt and in the generation (`/proc/self/io`). 0: the phase did not wait for the disk. Not 0 in the last two: a cold run, not a measurement. `null`: not available |
| `spec` | the speculative loop's totals, `null` without `--spec`. `steps`: verify steps; `plain_steps`: those without a draft; `accepted`: drafts the main model agreed with; `verified`: the steps by the number of drafts verified, from 0; `draft_ms`, `verify_ms`: the time in each. Tokens per step is `gen_tokens / steps` |
| `experts` | `gpu_uses`, `cpu_uses`: routed-expert uses by where they ran, prompt and rejected drafts included. `dies`, `placed`: the dies that hold experts and how many each held after startup |
| `experts.cache` | the adaptive cache's totals, `null` without `--cache-loads`. `loads_started_by_die` is in the order of `dies`; the home die takes no loads, so its place holds 0 (step 86) |
| `output` | the number of tokens printed and the same hash over their ids, without the end-of-sequence id. Equal hashes: the same tokens were chosen; the logits may still differ |
| `counters` | the times and speeds of the `# loaded in ...` and `# prompt: ... generation: ...` lines |

A record with `profile`, `trace`, `spec_log` or `log_routing` on, or with a `DS_*` switch that does
extra work, is not a clean timing.

**What a record does not say:** `--prefill-load` and `--max-ctx` (the example ran with the first,
and only its label could say so), the draft's file, the commit the program was built from, and
which model files it read. `scripts/run_matrix.py` writes the commit, the clock and the whole
matrix, with every option, to `matrix.txt` beside its records. What is to be added:
[plan.md](plan.md), "The checks: what is left".

## Which inputs may change the output

| inputs | examples | may they change the output? |
|---|---|---|
| identity | the model, the prompt's token ids, the tokens to generate, the sampler's settings | yes |
| free | the placement, the cache, speculation and its draft, the prompt's path, threads, the GPU clock, the machine | no: this is what the numerics promise ([numerics.md](numerics.md)) |
| provenance | the commit, build flags, ROCm and compiler versions, the `DS_*` switches | they should not; a toolchain change can |

So records with the same identity have the same `output.hash`, whatever the rest is, and two records
that differ in one free input can be compared for speed, against the spread of repeated runs.

## Making and reading them

- `scripts/run_matrix.py MATRIX` starts prompts x configurations x repeats, a record each,
  with the labels `config`, `prompt` and `rep`.
- `scripts/records.py FILE...` prints chosen fields per group with the spread of the repeats, compares groups
  (`--vs`: a difference inside the spread is not printed as one) and checks that a field is the
  same (`--same output.hash --within prompt`).
- `tests/record_check.py HASH COMMAND...` runs a command and compares its `output.hash`;
  `tests/matrix_check.py` does it for a matrix against stored records.

The head of each has its options.

## Records in git

A record is committed when something in the repository points at it; otherwise it stays out.

- **Evidence:** the records a step quotes, in `results/`, never overwritten. A record does not carry
  its commit and date, so it sits in a text file under the usual `#` header, or as a `.json` file
  with the header beside it (`README.txt`, or `run_matrix.py`'s `matrix.txt`).
- **References:** stored values that checks compare against. Values only, no counters, since
  counters differ on every run; changed only by a commit that says why. The first (README step
  138): `results/record/reference/heldout-output.tsv`, the held-out prompts' output hashes on the
  1017 release. Since step 335 the checks compare with the 1214 release's, `results/1214/ref/`:
  the same table, the sampled runs' records, the sessions' replies and the long prompts' outputs.
- **One-off runs** (comparisons, sweeps, repeated timings): not in git; `data/` is ignored
  already. One that ends up deciding something moves to `results/` in that commit.
