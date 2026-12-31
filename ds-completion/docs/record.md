# `--record`: a run as one JSON object

`ds-completion --record FILE` writes what a run was given and what came of it: one prompt and its reply, not `-i` or `--requests`. The engine
judges nothing; a check is a run, or several, and a comparison of the records.

    bin-hip/ds-completion ... --record run.json --record-label config=fastest,prompt=p30k,rep=1

The file is opened before the model loads and written after the generation, so an **empty** record is a run that did not finish.

## Making and reading them

| | |
|---|---|
| `scripts/run_matrix.py MATRIX` | runs prompts x configurations x repeats, a record each, labelled `config`, `prompt`, `rep` |
| `scripts/records.py FILE...` | chosen fields per group with the spread of the repeats; compares groups (`--vs`); checks that a field is the same (`--same output.hash --within prompt`) |
| `tests/record_check.py HASH COMMAND...` | runs a command and compares its `output.hash` |
| `tests/matrix_check.py MATRIX DIR` | the same for a matrix, against stored records |

The head of each has its options.

## An example

The prompt `p30k` of `tests/data/speed/long.matrix`, with the fastest settings:

```json
{
  "schema": 1,
  "label": {"config": "fastest", "prompt": "p30k", "rep": "1"},
  "args": {"mode": "chat", "effort": 75, "n": 300, "threads": 16, "runtime": true, "canon": true, "spec": true,
           "placement": "placements/study30.txt", "cache_loads": 800, "cache_period": 8, "cache_window": 256, "cache_min": 2,
           "cache_wait": true, "spec_n": 0, "temp": 0, "top_p": 1, "seed": 0,
           "max_ctx": 65536, "prefill_load": true, "prefill_load_min": 700, "split_head": true, "reserve_gb": 0.75,
           "profile": false, "trace": false, "spec_log": false, "log_routing": false},
  "prompt": {"tokens": 30507, "hash": "fnv1a64:a3e80448e0fbff7a"},
  "env": {"gpu_sclk": [6, 6, 6, 6], "ds": {}},
  "read_bytes": {"load": 0, "prompt": 0, "gen": 0},
  "spec": {"steps": 71, "plain_steps": 1, "accepted": 230, "verified": [2, 1, 4, 15, 24, 25], "draft_ms": 433.1, "verify_ms": 5473.7},
  "experts": {"gpu_uses": 3929242, "cpu_uses": 11366, "dies": [0, 1, 2, 3], "placed": [831, 1743, 1743, 1743],
               "cache": {"rebalances": 34, "swaps_planned": 6273, "loads_started": 3855, "loads_published": 3798,
                         "loads_started_by_die": [0, 1150, 1322, 1383]}},
  "output": {"tokens": 300, "hash": "fnv1a64:38770da203d5e097"},
  "counters": {"load_s": 116.361, "prompt_s": 53.0436, "prompt_tps": 575.131, "gen_tokens": 300, "gen_s": 5.9373, "gen_tps": 50.528}
}
```

## The fields

| field | what |
|---|---|
| `label` | the names given with `--record-label key=value[,key=value...]` (repeatable), as strings. The program never reads them |
| `args` | the options as they took effect ([running.md](running.md) has each): one not given has its default, and `n` is what `--max-ctx` left of it. `spec_n` 0: the number of drafts verified is chosen per step. `temp` 0: greedy. `runtime` and `canon` are always true |
| `prompt` | the number of tokens, and a hash of their ids after the chat template (FNV-1a, 64 bits, each id as four bytes, least significant first) |
| `env.gpu_sclk` | the clock setting per AMD card as the run started: the level (0-8) where it is fixed, `"auto"` (or another mode's name) where the driver moves it, `"unknown"` if it could not be read |
| `env.ds` | every environment variable named `DS_*`, with its value, whether the program reads it ([switches.md](switches.md)) or not: a misspelt one shows, and so would a password kept in one |
| `read_bytes` | what the process fetched from storage while loading, in the prompt and in the generation. Not 0 in the last two: a cold run, not a measurement. `null`: not available |
| `spec` | the speculative loop's totals, `null` without `--spec`. `steps`: verify steps; `plain_steps`: those without a draft; `accepted`: drafts the main model agreed with; `verified`: the steps by the number of drafts verified, from 0; `draft_ms`, `verify_ms`: the time in each |
| `experts` | `gpu_uses`, `cpu_uses`: routed-expert uses by where they ran, prompt and rejected drafts included. `dies`, `placed`: the dies that hold experts and how many each held after startup |
| `experts.cache` | the adaptive cache's totals, `null` without `--cache-loads`. `loads_started_by_die` is in the order of `dies`; the home die takes no loads |
| `output` | the number of tokens printed and the same hash over their ids, without the end-of-sequence id. Equal hashes: the same tokens were chosen; the logits may still differ |
| `counters` | the times and speeds of the lines `# loaded in ...` and `# prompt: ... generation: ...` |

**Not a clean timing:** a record with `profile`, `trace`, `spec_log` or `log_routing` on, or with a `DS_*` switch that does extra work.

**Not in a record:** `--prefill-layers`, `--prefill-chunk`, `--gpu`, `--moe-dies`, `--log-experts` (it adds work too), the draft's file, the
model's files, the commit. `run_matrix.py` writes the commit, the clock, the date and the whole matrix to `matrix.txt` beside its records.
What is to be added: [issue 290](https://github.com/okuvshynov/llama-sandbox/issues/290).

## Which records can be compared

| what differs | examples | the same `output.hash`? |
|---|---|---|
| what is asked | the model, the prompt's ids, `n`, the sampler's settings | no |
| how it is run | the placement, the cache, speculation and its draft, the prompt's path, threads, the clock | yes: [numerics.md](numerics.md) |
| what it was built with | the commit, build flags, ROCm and the compiler, the `DS_*` switches | it should be; a toolchain can change it |

For speed, compare two that differ in one thing of the second kind, against the spread of repeated runs.

## Records in git

- **The ones a step quotes:** in `results/`, never overwritten, with a `#` header or a `README.txt`, as a record has no commit or date.
- **The ones checks compare with:** `results/1214/ref/`, changed only by a commit that says why.
- **All others stay out:** `data/` is ignored.
