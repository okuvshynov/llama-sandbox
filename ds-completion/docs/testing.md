# Testing

What checks this engine: what to run, what "correct" means here, the terms, every test, and where to
look when one fails. What is left to do about the checks:
[issue 290](https://github.com/okuvshynov/llama-sandbox/issues/290).

## 1. What to run

A few fixed runs, each one command with one verdict and an exit code. There is nothing to choose
inside a run; which run a change needs: `../CLAUDE.md`, "How a change is made".

| run | command | when | time |
|---|---|---|---|
| unit | `scripts/check.py unit` | after every change, documents too | 10 s, and up to a minute of building |
| default | `scripts/check.py default` | after every change of what the engine runs | 6-9 min; with `DS_PREFILL_LOAD=1` 9-11 |
| speed | `scripts/check.py speed` | a change about speed | 16-30 min |
| session | `scripts/check.py session` | when the person asks for it: after a change of the attention, the experts' moves or the context kept between requests, or for a fault that comes and goes | ~35 min; needs a private file, below |
| complete | `scripts/check.py complete` | when the person asks for it, before a release for example | 1-2.5 h |

The times are ranges because a start with the expert cache waits until the expert tensors are registered
with the GPUs, and how long that takes changes from boot to boot: such a start was 48 s on one
day and 116 s on the next. `speed` has eleven of them.

**`unit`** needs no model files: everything of 4.1.

**`default`** is `unit` and, with the model:
- a prompt's token ids against the reference tokenizer's;
- the arithmetic: the logits at 12, 202 and 1,102 tokens, each file's sha256 against `tests/data/e2e/expected.txt`;
- what stands around it: 15 replies, each one's token ids against `tests/data/cases/expected.json` ("Cases" below);
- the experts' moves around long prompts, cancelled and not;
- one interactive session in a fresh process, and a user's text that spells special tokens.

**`speed`** starts a fresh process per prompt, after one run that is not measured:

| runs | verdict |
|---|---|
| the eight held-out prompts with the fastest settings | their mean generation speed against `tests/data/speed/baseline.tsv`: more than 2% slower fails, within 2% is "the same", faster says so |
| three long prompts (1,989, 6,106 and 30,504 tokens) with `--prefill-load` | each prompt's speed against `tests/data/speed/prefill.tsv`, the same rule; 3% for the shortest, which moves by 2.5% with nothing changed (step 371) |
| two long prompts as chat turns with the fastest settings | none: recorded |
| the longest once more after a short request in the same engine | at most 5% slower than as an engine's first (step 380) |

It also fails if an output is not the stored bytes, if the clock level is not the baseline's, or if a
run that counts read more than 8 MB from storage (such a prompt first runs once more by itself). A
claim under 2%, or on a path this check does not run, rests on `scripts/ab.py` (two builds in turn).

**`complete`** is `default`, then the logits at 20,000 tokens, the request test with and without
speculation, six interactive sessions, 43 more cases, two sampled runs with the flags on the command line, a
2,731-token prompt from a file, and `speed`.

**`session`** sends a real coding session of 41 requests again, on one engine with the fastest
settings: the context grows to 257,000 tokens, follow-up prompts have 73 to 16,000 new tokens,
sampled replies up to 11,335. Every reply must be the logged one, and every token's logits those of a correct run, so a wrong
computation shows also when it changes no token. No other check goes past
30,504 tokens of context, or keeps one engine busy so long.
- *The session's file is private and not in git* (`~/ds-sessions/`, or `DS_SESSION`); the repository has
  its sha256 and, per request, the counts, the settings and the reply's sha256 (`tests/data/session/`). Without the
  file the check fails, so it is not part of `complete`. `tests/session_check.py --pack DIR` makes both from the log directory of a server's start.
- *The correct run's logits* are hashes, in `<name>.tokens.tsv` beside it, as private. `--store-tokens` makes that file again, after a change meant to move the logits.
- *After the first difference* the check names the token and the step, lets the next request go on from that context, and runs the wrong one
  again from an empty one: that tells wrong weights from the rest, while the engine still lives. A wrong context and a fault that is over it tells apart only when the
  wrong reply has the logged text: else the next request keeps nothing of it. Tried with faults put in on purpose (step 401). The run's files are
  kept as `data/session-check-failed-<time>/`.
- *Then* the same on a new engine (`--last N`): a changed computation is wrong in the same way, a fault that comes and goes is not;
  `--rounds R` looks for the second kind.
- *The seconds* have no verdict. A passing run adds them to `results/speed/session.tsv`, unless a die's
  clock was not at level 6 (after heat a die can stay at 1000 MHz until a reboot, step 378; all four at once: step 421).

### How a run goes

- **It builds first**: a stale program is a wrong verdict.
- **It prepares the page cache** (`scripts/model_cache.py`, step 204): reads what is missing, and reads a
  shard again whose pages would register so slowly that the run's starts would wait longer than the reading takes.
- **It prints** a line when a check starts, a line with its verdict and time, and for a failed check where its output is and
  what to run next. Every check's output is kept in `data/check/`. A check whose file is missing fails; it is not skipped.
- **Checks that use neither the GPUs nor the weights run beside the others**; the first check whose replies are
  timed waits for them (`BESIDE` and `TIMED` in the script).
- **`--store`** on `default`, `speed` or `complete` makes what the checks gave the new expectation. It is for a change
  meant to move the outputs, after the difference was compared with the reference. A greedy reply that is not the reference's
  is never stored, and of the speed baselines only those that moved by more than their limit are written. (The 1,989-token prompt's is best
  set by hand, as a mean of several runs: step 371.)
- **A `DS_*` variable** in front of the command runs the same checks on another path or with an additional check
  ([switches.md](switches.md)): `DS_PREFILL_LOAD=1`, `DS_PREFILL_LAYERS=1`, `DS_SPLIT_HEAD=1`, `DS_IDX_CHECK=1` and the
  like. With `DS_PREFILL_LAYERS=1` one check of `tests/requests_test.py` cannot pass: on that path a cancelled prompt keeps nothing.

### Cases

A check that needs only a reply does not start a process: it is a line in the table of `tests/cases_check.py`, and
all cases of one configuration (`tests/engine.py`: the placement, the cache, the draft and speculation) share one engine.

- The expected token ids are in `tests/data/cases/expected.json`. A case can also name a reference from outside them, which `--store` cannot
  replace: the project's hash of a greedy held-out reply, the record of a single run, or another case's reply in the same run.
- A case can put conditions on the reply's `prompt` and `end` lines (`stop=length`, `how=continue`, `kept>0`).
- `default` has 15: the held-out prompts, two of them sampled, a short `n`, a second turn, and a long prompt with its experts
  loaded, on an engine of its own. `complete` has 43 more: the other held-out prompts sampled, sampling across
  configurations, and ten stored conversations as single prompts, whose replies must be the session's.
- `--only KEY-PREFIX` runs a part of the table.

### The speed table and its page

`results/speed/history.tsv` has a line per prompt and run of `speed`: commit, date, clock, which runs (`heldout`,
`prefill`, `long`: the first three rows of the table above) and their flags, the prompt and its tokens, `prefill_tps` and `decode_tps`. A run is
appended if the outputs, the clock and the reads were right, slower or faster. The commit gets a "+" when the engine's
sources differed from it. So the order for a change about speed is: commit, run, commit the new lines on the same branch.

`scripts/speed_page.py`, which the check runs at its end, writes `data/speed-page/index.html` from it and from
- `backfill.tsv`: what was measured before the table (`results/speed/backfill.py`);
- `fixed-prompt.tsv`: one prompt of 30,507 tokens on the workstation with huge pages, the person's runs in
  [issue 188](https://github.com/okuvshynov/llama-sandbox/issues/188). A new comment there with the default settings is a line a run, by hand;
- `session.tsv`: the long session.

The page is published as the artifact <https://claude.ai/artifact/8FdxLAnKUSZzNXmKEcU2EZ> (slug
`3abb2837-6a8a-490b-a417-10690423a73e`), not by the check: a Claude Code session republishes the file to that slug.

## 2. What "correct" means here, and the chain of evidence

The claim: the product (`bin-hip/ds-completion --rt ...`) computes what DeepSeek's official
implementation computes for this checkpoint. Nothing compares the two directly on a real
prompt at full speed; the claim rests on a chain, each link checked by its own test:

| link | claim | checked by |
|---|---|---|
| 1 | the GGUF files hold the official checkpoint's weights, tensor by tensor | `ref/check_weights.py` |
| 2 | the official code, run on the CPU from those files, is the reference | `ref/ds_ref.py` (the official `model.py` unmodified, on pure-torch stand-ins for its GPU kernels, `ref/kernel_cpu.py`) |
| 3 | our rounding functions are the reference's, bit for bit | `test-fakequant` |
| 4 | each layer of our code, given the reference's input, gives the reference's output | `ds-test` per layer, on the golden sets |
| 5 | the layers together give the reference's logits | `ds-test --e2e` and `ref/compare_logits.py` |
| 6 | the selection kernels, the sampler and the draft are the reference's or meet their own specification | `test-topk` with `ref/check_topk.py`, `test-sampler`, `test-row-picks`, `ref/compare_dspark.py` |
| 7 | everything faster than "one token at a time on one placement" changes no output: prompt chunks, speculation, the expert cache, sessions, requests, the server | outputs against stored outputs (4.3, 4.4) |

Links 1 to 6 compare against the reference. Link 7 compares the product against itself: the
plain greedy output was established once, and every faster path must print the same bytes.

## 3. Terms

- **The reference.** The official implementation (`inference/model.py` of the release, in
  `~/llms/ds-flash/`), run by `ref/ds_ref.py` in the Python environment `~/venvs/ds-ref`. Slow
  (minutes per forward) and large (~500 GB of RAM at 20,000 tokens).
- **The runtime.** The product's implementation on the GPUs: `src/rt.cpp`, `src/rt_*.cpp` and what they use, the class `Runtime`.
- **A golden set** (`data/golden-1214/<name>/`). One run of the reference on one prompt, recorded: for every forward (the
  prompt, then each decoded token) and every layer, the layer's input, its intermediate and output tensors, the routed
  experts' ids, the indexer's selection, and the logits. Making one needs the reference, using one does not.
- **A variant** of the reference. The real one computes in bf16 and rounds activations to fp8 / fp4 ("fake
  quantization"). One bf16-against-f32 difference before a rounding moves a value by a whole fp8 step, so against it a
  correct implementation shows 2-10% error per layer, which hides bugs. So the reference is also run in **fp32** (`-fp32` in a
  set's name: activations in fp32, rounding kept), where agreement is ~1e-7 to 1e-3 and a structural bug
  stands out. Compare with the matching variant.
- **Teacher-forced, per layer.** Each layer is given the reference's own input for that layer, so errors cannot
  accumulate and a row of the table tests one layer.
- **End to end (e2e).** The whole model on the golden set's token sequence; the logits of every step are written to a file and compared.
- **The table** of `ds-test`: a row per step and layer with the relative error of each intermediate, the share of tokens
  with the same routed experts, the share of queries with the same selection. It has no pass or fail: it is compared with
  another build's, in every column but the last (milliseconds).
- **The stored bytes, a stored hash.** An output file, or an FNV-1a hash of the output's token ids, kept in git from an earlier run.
- **Byte-identical output and identical logits** are different strengths. Greedy decoding maps
  many logits to one token, so identical text does not show identical arithmetic. Comparing logits files byte for byte does.
- **The held-out prompts.** Eight prompts (`results/spec-heldout/prompts.txt`: chat, code, SQL, math with thinking,
  Chinese, Japanese, JSON) that were not among the 30 of the routing study the placement
  comes from. The standard set for output and speed.
- **A record** (`--record FILE`, [record.md](record.md)). A run as one JSON object: its arguments, the output's hash,
  speeds, counters. `scripts/run_matrix.py` makes them for prompts x configurations x repeats
  from a **matrix** file; `scripts/records.py` reads them.
- **A verdict and a localizer.** A verdict says same or not; a localizer says where a difference is (which layer, which
  token, how far off). The fixed runs are made of verdicts; the localizers are for after one failed (section 5).
- **The first pass after a boot** is not a measurement: prompts read from storage while generating and run 7-14% slower. Outputs are unaffected.

Only in older steps and results: **the CPU reference path** is our own first implementation on ggml graphs (`src/forward.*`,
`bin/ds-ref`), removed in steps 192-194, not the official code; **`-nq`** sets are the reference without the rounding; **a gate**
is what a step ran before there were fixed runs; **`--canon`** is the numerics that are the only ones since step 366 ([numerics.md](numerics.md)).

## 4. The tests

Each has an exit code, but where it says "by hand".

### 4.1 Without the model: `unit`

| test | what it checks | compared with |
|---|---|---|
| `bin/test-fakequant` | the host's fp8 and fp4 rounding (`src/fakequant.cpp`); the CPU experts' activation in AVX-512 | the reference's outputs on 45,440 values per function, with ties (`tests/data/fq/`); its scalar form |
| `bin/test-sampler` | temperature, top-p, one seed gives one sequence, distributions | its own specification |
| `ref/check_topk.py` (GPU) | the indexer's kernels: top-k, candidate blocks | torch's `topk` and the reference's `select_candidate_blocks`, 46 cases |
| `bin-hip/bench-kernels --bitwise` (GPU) | the kernels for M tokens a launch | the one-token kernels |
| `bin-hip/bench-index-cands 0` (GPU) | the selections inside the candidate blocks, to 250,000 keys (step 389) | every key scored, then masked |
| `bin-hip/bench-topk 0` (GPU) | the selection of 512 with long rows in chunks, to 250,000 keys (step 390) | one block a row |
| `bin-hip/test-row-picks` (GPU) | a greedy step's rows: the first and second logit and the row's hash (step 392) | the host's sort and `row_hash` |
| `tests/token_diff.py --self-test` | the comparison of two token records | made-up records |
| `scripts/rerun_request.py --self-test` | its verdicts: the same, a fault that went, a fault that stays | made-up records |
| `scripts/trace_cover.py --self-test` | its verdicts: a head with its span, one without | a made-up trace and kernel list |
| `scripts/trace_compare.py --self-test` | which spans count as generation: one request, two, plain decoding | made-up traces |
| `tests/kernel_regs_check.py` | the prompt's fp8 kernel keeps no registers in memory: with a spill it is right and 8 times slower (step 363) | the built object's own count |
| `tests/test_server.py` | `server/ds_server.py`: prompts rendered, replies parsed, streams, refusals, cancels, metrics, logs | canned replies of `tests/fake_engine.py`; both releases' `encoding.py` |
| `tests/boot_test.py` | `scripts/boot`: the fans' and the clock's scripts, and `install.sh`. Not that the units start at a boot | a tree of files that stands for `/sys` and `/` |
| `tests/session_trace_test.py` | `scripts/session_trace.py` on a made-up session. Not how it looks in Perfetto | the values expected in the test |
| `tests/status_check.py` | the speeds in README.md's status and the tables of `docs/timing.md` | the stored baselines, `results/timing/step.txt` |

### 4.2 Against the reference, on golden sets

The golden sets are the 1214 release's. Compare a release only with its own: the other's differs everywhere, like a bug.

| set | prompt | variant | steps | made for |
|---|---|---|---|---|
| `hello` | 12 tokens, chat | real (bf16 + rounding) | 17 | the first comparison; errors of 2-10% by construction |
| `hello-fp32` | 12 tokens | fp32 + rounding | 5 | the standard small set |
| `hello-fp32-dspark` | 12 tokens | fp32 + rounding, with the draft | 13 | the draft's guesses and confidences |
| `readme200` | 202 tokens | real | 9 | past the 128-token window (the ring buffer) |
| `readme1100` | 1,102 tokens | real | 5 | compressed attention with many blocks |
| `readme20k-s` | 20,002 tokens | real, with the indexer's scores | 9 | long context: candidate blocks, selection past 16k (65 GB) |

**In the fixed runs** the verdict is on the logits: `ds-test --e2e`, each file's sha256 against `tests/data/e2e/expected.txt`, with every
expert on the CPU. `hello-fp32`, `readme200` and `readme1100` are in `default` (5 to 45 s each), `readme20k-s` in `complete` (12 min). They
use cut sets that are in git (`tests/data/e2e/`, made by `ref/trim_golden.py`: the token ids and the reference's logits).

**By hand**, on the whole sets. The command, after `. scripts/model-files.sh`:

    bin-hip/ds-test -m $M -g data/golden-1214/hello-fp32 --runtime $F8

| options | what it tells | compare with |
|---|---|---|
| none; `--layers 0-5` for some layers; `--per-token` for a row per prompt token | the table | the same command at the last good commit; `results/1214/rt-*.txt` are step 334's |
| `--e2e FILE` | the logits end to end; with `--placement placements/study30.txt --prefill-load` the same bytes, and `readme20k-s` in 1 min | `cmp` with another build's file; the reference with `ref/compare_logits.py` (argmax, KL) |
| those, with and without `DS_PREFILL_ALL_LAYERS=1` | that what the prompt leaves out in the upper layers changes nothing (steps 347, 362, 393) | the two files with `cmp` |
| `--dump-topk FILE` on `readme20k-s` (about half an hour), then `ref/check_topk_ties.py` | whether a selection that differs is a near-tie | the reference's scores in the golden set |
| `--e2e FILE --dspark D --dspark-out FILE` on `hello-fp32-dspark`, then `ref/compare_dspark.py` | the draft's guesses | the reference's `forward_spec`: the same five in 9 of 12 steps (step 334) |

At 20,000 tokens the argmax is the reference's in 7 of 9 steps, both misses near ties (step 365).

`ref/check_weights.py` (exit code; needs the network) compares the GGUF with the release on Hugging Face by HTTP ranges, when the model files change:
7 min for `--layers 0 --experts 0`, 12 for 9 layers. `--hf-release` compares with another release, which must fail.

Making a golden set (`ref/ds_ref.py`, then `ref/export_golden.py`) is needed only for a new prompt, a new checkpoint or a change in
the reference: minutes for the short ones, ~42 min and ~500 GB of RAM for `readme20k-s`. All of a release's: `results/1214/golden.sh`
(`DS_RELEASE=1017` for the other's).

### 4.3 The product's outputs against stored outputs

| test | what it checks | compared with | time | run |
|---|---|---|---|---|
| `tests/tokenize_check.py` | a prompt's token ids, by the functions `ds-completion` uses: with the special tokens' spans and without; after a context that holds the prompt's start (steps 343, 395) | the reference's ids for 2,076 prompts (`tests/data/tokenize/cases.jsonl`, by `ref/tokenize_cases.py`) | 28 s | default, complete |
| `tests/cases_check.py default` | 15 replies | section 1, "Cases" | 3-4 min | default, complete |
| `tests/cases_check.py complete` | 43 more | section 1, "Cases" | ~13 min for all | complete |
| `tests/moves_check.py` | the experts' moves around long prompts, cancelled and not: a pair is used only at a slot that holds its bytes; at the end no slot without an expert or a load (step 373) | the rules of `tests/expert_log_check.py`, on the engine's log | 2-3 min | default, complete |
| `tests/outputs_check.py` | one session in a fresh process; the prompt's tokens for a user's text that spells special tokens (step 340) | the stored session; the official code's token counts | 1 min | default, complete |
| `tests/sessions_check.py` | six interactive sessions: chat and thinking over three turns, rewinds, the context kept between turns | `results/1214/ref/chat/*.out` | ~20 min | complete |
| `tests/record_check.py HASH COMMAND...`, three runs | the command line's `--temp`, `--top-p`, `--seed`, `-p` in both loops; a prompt from a file | a stored `output.hash` | ~2 min each | complete |
| `tests/session_check.py` | a real session to 257,000 tokens of context | the logged replies' sha256 (`tests/data/session/`), a correct run's logits by their hashes | ~35 min | session |
| `tests/speed_check.py` | the outputs of the held-out and the long prompts, beside their speeds | `results/1214/ref/heldout/`, `results/1214/ref/prefill/` | 16-30 min | speed, complete |

### 4.4 The request protocol and the server

| test | what it checks | compared with | time | run |
|---|---|---|---|---|
| `tests/requests_test.py` | `--requests` on one engine: replies greedy and sampled, a short `n`, mistakes in values, cancels, a context kept or saved between requests | the stored hashes of single runs (`results/1214/ref/`) | ~12 min | complete |
| the same with `--no-spec` | the plain loop behind requests | as above | ~10 min | complete |
| the same with `--headers-only` | headers that cannot be followed (part of the two above) | the protocol's rule | ~1 min | |
| `tests/test_server.py` | the server against a fake engine | 4.1 | 9 s | unit |
| pi on the server ([pi.md](pi.md)) | a real client, tools, long conversations | by eye | by hand | |

## 5. When a check fails: from the verdict to the cause

`check.py` names the first command for the check that failed. From the cheapest verdict down to the cause:

| what failed | then | then |
|---|---|---|
| an output's bytes, ids or hash | the logits checks of `default`: is the arithmetic off, or the loop around it (speculation, cache, chunks, session)? | arithmetic: the next row. The loop: `--spec-log`, the `# context:` lines, the same run without `--spec` or without the cache |
| the logits | `ref/compare_logits.py`: at the reference's noise level, or a real difference? And at which step | `ds-test`'s table on the same set, then `--per-token`: the step, the layer, and the part of it |
| the selection (the table's `topk` column) | `ref/check_topk_ties.py`: a near-tie or not | `ref/check_topk.py`: the kernel alone |
| a reply of the server that looks wrong | keep the start's directory of logs; `scripts/rerun_request.py DIR REQUEST`: did the engine compute it wrongly, or is it the model's own | wrongly: the next row, with the token and the step it names. The model's own: nothing to fix |
| a reply that is wrong only sometimes | two runs with `--token-log`, `tests/token_diff.py`: the first position whose logits differ, and how near its choice was | the `DS_*_CHECK` variables ([switches.md](switches.md)) |
| the experts' moves, or a wrong reply with the cache | `--log-experts FILE`, `tests/expert_log_check.py FILE`: the log's line, the pair and the slot | [experts.md](experts.md) |
| the draft's acceptance | `--spec-log`, `ref/compare_dspark.py` | `ref/dspark_check.py`: the draft itself, or the hidden states the model hands it |
| speed | `--trace`, `scripts/trace_critpath.py`, `scripts/trace_compare.py` against the previous build's trace | `--profile`, the benchmark (`tools/`) of the kernel named |
| a request or the server | the engine's `# context:` lines, the server's `--log` and `--dump`: what a request did and why | |

## 6. What the checks need outside the repository

| needed | where | who needs it |
|---|---|---|
| ROCm 6.3.4 and the GPUs | the clock at sclk 6 (by hand with sudo after a boot) matters for speed only | every run; five checks of `unit` |
| `~/venvs/ds-ref` (`ref/requirements.txt`) | torch, numpy | `unit` (`check_topk.py`), everything in `ref/` |
| the releases' chat format | `~/llms/DeepSeek-V4.1-Flash-<release>/official/encoding/`, both releases | `unit` (`test_server.py`), the server |
| the model, 474 GiB in the page cache | `~/llms/DeepSeek-V4.1-Flash-1214/UD-Q8_K_XL/*.gguf` | everything but `unit` |
| `dense-fp8.gguf` | made once by `bin/fp8pack` | every run of the runtime |
| the draft | `~/llms/DeepSeek-V4.1-Flash-1214/dspark/*.gguf` | speculation, so every run but `unit` |
| the private session | `~/ds-sessions/` | `session` |
| the whole golden sets, 71 GB, and the reference's files behind them, 36 GB | `data/golden-1214/`, `data/ref-1214/` | only what is run by hand in 4.2 |
| the official code | `~/llms/ds-flash/` | making golden sets, `ref/tokenize_cases.py` |

## 7. What no fixed run covers

- The draft against the reference (`ref/compare_dspark.py`, by hand). A worse draft costs speed and changes no output.
- The per-layer tables, which have no verdict.
- A context above 20,000 tokens against the reference: above it there are only our own stored outputs.
- `-i` beyond the six stored sessions.
- What `--profile`, `--trace`, `--log-routing` and `--spec-log` write (for a change to the code behind the first two:
  `results/trace-profile-same/`, which compares two builds, step 283). Whether a trace has a span for everything that runs is
  `scripts/trace_cover.py` against the kernel profiler: after a change that moves work to another die or stream.
- The metrics and logs of the real server: only those against the fake engine.
