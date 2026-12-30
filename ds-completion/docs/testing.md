# Testing

What checks this engine: what to run, what "correct" means here, the terms, and every test with
what it tests, what it is compared against, what it needs and how long it takes. What is left to
do about the checks: [issue 290](https://github.com/okuvshynov/llama-sandbox/issues/290).

Times are from this machine at sclk 6 with the model in the page cache. "Measured at step N"
names the results file's step; times without a step are in `results/dist/testing-times.txt`.

## 1. What to run

A few fixed runs, each one command with one verdict and an exit code. There is nothing to choose
inside a run; which run a change needs is the second column (and `../CLAUDE.md`, "How a change is made").

| run | command | when | time |
|---|---|---|---|
| unit | `scripts/check.py unit` | after every change, documents too | 9 s and the build: ~4 s after a change of a C++ file, 11 s of `src/kernels.hip`, 45 s of `src/fp8_gemv.hip` |
| default | `scripts/check.py default` | after every change of what the engine runs | 6-7 min; with `DS_PREFILL_LOAD=1` 9 |
| speed | `scripts/check.py speed` | a change about speed | ~17 min when a start waits ~36 s for the registration; eleven starts wait, so 100 s more of waiting are 18 min more |
| session | `scripts/check.py session` | when the person asks for it: after a change of the attention, the experts' moves or the context kept between requests, or for a fault that comes and goes; no change requires it | ~45 min; needs a private file, below |
| complete | `scripts/check.py complete` | overnight, when the person asks for it (before a release, for example); no change requires it | 1-2 h by estimate; the last runs (2026-12-15) took 1.5-2.5 h, when `speed` ran every prompt twice |

**`unit`** needs no model files: everything of 4.1, and that the speeds in README.md's status and the
tables of `docs/timing.md` are the stored ones (`tests/status_check.py`).

**`default`** is `unit` and, with the model:
- a prompt's token ids against the reference tokenizer's (`tests/tokenize_check.py`);
- the runtime's logits at 12, 202 and 1,102 tokens, each file's sha256 against
  `tests/data/e2e/expected.txt`: the arithmetic;
- 15 replies of the product, each one's token ids against `tests/data/cases/expected.json`
  ("Cases" below): what stands around the arithmetic;
- the experts' moves around a long prompt and a cancelled one (`tests/moves_check.py`);
- one session in a fresh process, and the prompt's tokens for a user's text that spells special
  tokens (`tests/outputs_check.py`).

**`speed`** starts a fresh process per prompt, after one run that is not measured:
- the eight held-out prompts with the fastest settings: their mean against
  `tests/data/speed/baseline.tsv`. Slower by more than 2% fails, within 2% is "the same", faster says so;
- three long prompts (1,989, 6,106 and 30,504 tokens) with `--prefill-load`: each prompt's speed
  against `tests/data/speed/prefill.tsv` by the same rule (3% for the shortest, whose speed moves by
  2.5% either way with nothing changed: step 371);
- two long prompts as chat turns with the fastest settings (`tests/data/speed/long.matrix`): their
  speeds are recorded, without a verdict.

It also fails if an output is not the stored bytes, if the clock level is not the baseline's, or if a
run that counts read more than 8 MB from storage (such a prompt first runs once more by itself). A
claim under 2%, or on a path this check does not run, rests on `scripts/ab.py` (two builds in turn).

**`complete`** is `default`, then the logits at 20,000 tokens; the
request test with and without speculation; six sessions; 43 more cases; two sampled runs with the
flags on the command line; a 2,731-token prompt from a file; and `speed`.

**`session`** (`tests/session_check.py`) sends a real coding session of 41 requests again, on one
engine with the fastest settings: the context grows to 257,000 tokens, follow-up prompts have 73
to 16,000 new tokens, replies are sampled, up to 11,335 tokens. Every reply must be the logged one.
No other check goes past 30,504 tokens of context, or keeps one engine busy so long.
- *The session's file is private and not in git* (`~/ds-sessions/`, or `DS_SESSION`); the repository has its sha256, and per
  request the counts, the settings and the reply's sha256 (`tests/data/session/`). Without the file the check fails, so it
  is not part of `complete`. Another machine needs a copy of the file. `--pack DIR` makes both from the log directory of a
  server's start.
- *A wrong reply* is kept with its ids in `data/session-check/`, and the check says where the texts part. The same
  request again (`--last N`) tells a changed computation, which gives the same wrong reply, from a fault that comes
  and goes; `--rounds R` looks for the second kind.
- *The seconds* have no verdict: a passing run adds a line per stretch of the context to
  `results/speed/session.tsv`, unless a die's clock was not at level 6 (after heat a die can stay at 1000 MHz until a reboot, step 378). With `-- --profile` and `results/session-profile/report.py`, where they went.

`check.py` builds first (`make`, `make HIP=1`: a stale program is a wrong verdict), prints a
line when a check starts and, for the checks that take minutes, their own lines as they come
(indented), then one line per check with its verdict and time, keeps every check's output under `data/check/`, and for a failed check prints
where its output is and what to run next. A check whose needed file is missing fails; it is
not skipped. The checks that use neither the GPUs nor the model's weights start together at the
beginning and run beside the others; the first check whose replies are timed waits for them (`BESIDE` and `TIMED` in the script).

When a check fails, section 5 says how to find where it went wrong.

What `unit` needs outside the repository: ROCm and the GPUs (three checks run kernels),
`~/venvs/ds-ref` (torch, for the reference's own top-k), both releases' `encoding.py` in
`~/llms/DeepSeek-V4.1-Flash-<release>/official/encoding/` (the chat format the server test
renders with). No weights. The special tokens' spellings the server test compares with are in
the repository: `tests/data/server/special-tokens.json`, the `content` of every entry of
`added_tokens` in the model's `tokenizer.json`.

Before the checks of a run with the model, `check.py` prepares the page cache
(`scripts/model_cache.py`, step 204): what is not cached is read sequentially, a probe of 6 s
(`bin-hip/reg-probe`) says how long the expert tensors would take to register, and a shard that
registers below 2 GB/s is dropped and read again when the run's starts (2, 10, 23) would wait
longer for it than the reading takes. This keeps a run out of step 198's state, where every start
waited 285 s. It is a preparation without a verdict.

`default`'s logits checks read cut golden sets that are in git (`tests/data/e2e/<name>/`: per step
the token ids and the reference's logits, made by `ref/trim_golden.py`), so they need only the
model and `dense-fp8.gguf`. `scripts/check.py default --store` replaces the expected hashes: for
a change meant to move the logits, after the difference was compared with the reference.

`--store` on `default`, `speed` or `complete` makes what the checks gave the new expectation:
the logits' hashes, the outputs' token ids (never a greedy reply that is not the reference's),
the speed baseline. For a change that is meant to move them. Of the speed baselines only what
moved is written: generation's when the mean differs by more than 2%, a prompt's when it does (the 1,989-token
prompt's from 3% on, and then best by hand, as a mean of several runs: step 371).

**Not in any run** (by hand, when their subject changes): what gives no verdict, i.e. the
localizers of section 5 (the per-layer tables, `--per-token`, `check_topk_ties.py`, traces) and the
draft against the reference (`compare_dspark.py`: numbers to read); `ref/check_weights.py`,
which reads the checkpoint from Hugging Face (when the model files change); pi on the real
server.

(Every `DS_*` variable named below, and the others, in one table: [switches.md](switches.md).)

**The prompt layer by layer** (step 215, `--prefill-layers`) is not the default and no fixed run uses it. `DS_PREFILL_LAYERS=1`
in the environment turns it on for any command: `DS_PREFILL_LAYERS=1 scripts/check.py default` runs the same checks against the
same stored ids on that path. One check of `tests/requests_test.py` cannot pass there: a cancelled prompt keeps nothing.
`DS_IDX_CHECK=1` (step 221): every indexer query of a prompt unit again with the one-query kernels, the selections compared (with candidate blocks, past 16,384 positions, the source's masks too: step 348; `readme20k-s` reaches them); the count of differences is printed at the end (0 expected; not a timing).
`DS_CMP_CHECK=1` (step 222): after a prompt unit's compressor the same tokens one by one over its result; the cache rows, the index keys and the group state must not change (the count of units that differ is printed at the end, 0 expected; not a timing).
`DS_ATTN_CHECK=1` (step 68): every token of a batched attention launch again alone, the results compared; with 16 or more tokens per launch that is the second partial kernel (steps 227, 228) against the first.
`DS_PREFILL_LOAD=1` does the same for `--prefill-load` (steps 216, 219); since step 230 the runs with the adaptive cache load too. The variable has no least prompt length (the option runs a prompt of fewer than 700 tokens chunk by chunk, step 232; the checks' prompts are short). With the variable the cases' engine loads through the cache's loader; the loads without a cache (the prompt's own loader) are the case `plain-load/prompt/p6000` of `default`, with or without the variable (step 249).

`DS_SPLIT_HEAD=1` (step 376) runs the checks with the output head split over the dies (`--split-head`), against the same stored ids.

**Cases** (step 205). A check that needs a reply of the product need not start a process: it is
a line in the table of `tests/cases_check.py` (a run, a configuration, a key, the request's
fields, a prompt, and where there is one the stored record of a single run as its reference).
The cases of one configuration share one engine; a configuration (`tests/engine.py`) is what a
request cannot change: the placement, the cache, the draft and speculation. Expected ids are in
`tests/data/cases/expected.json`, written by `--store`, which refuses a reply that is not its
reference's. A reference is the project's stored hash for a greedy held-out reply, the stored
record of a single run, or another case's reply in the same run (a short `n` against the full
reply; a second turn on an empty context against the one that went on from the kept context);
a case can also put conditions on the reply's `prompt` and `end` lines (`stop=length`,
`how=continue`, `kept>0`). `default` has 15 cases: the held-out prompts, two of them sampled, a short `n` and
a second turn on one engine, and a long prompt with its experts loaded on an engine of its own.
`complete` has 43 more: six on `default`'s engine (the other held-out prompts sampled), 27 of sampling
across configurations (`full`, `spec-n5`, `plain`, `plain-oracle`, `plain-cache`) and ten whose prompt is a
stored conversation and whose reply's bytes must be a stored session's reply. `--only KEY-PREFIX` runs a
part of the table. What stays outside it: the request test (the protocol itself), the six sessions
(`-i`), the speed check and the runs kept as processes for the command line.

**The speed table and its page** (step 225). `results/speed/history.tsv` has a line per prompt and
run of `speed`: commit, date, clock, which measurement (`heldout`: generation with the fastest
settings; `prefill`: the long prompts on the fastest prompt path; `long`: two of them as chat turns
with the fastest settings, where `decode_tps` is the reply's speed at that context) and its flags,
the prompt and its tokens, `prefill_tps` and `decode_tps` (its last run). Appended when the run is a measurement
(the outputs, the clock and the reads right), slower or faster; the commit gets a "+" when the
engine's sources (`src`, `apps`, `tools`, `Makefile`, `placements`) differed from it. So the order
for a change about speed is: commit, then `scripts/check.py speed`, then commit the table's new
lines on the same branch.
What was measured before the table, from step 6 on for generation and step 36 for prompts, is in
`results/speed/backfill.tsv`, collected from the steps' results by `results/speed/backfill.py`.
`scripts/speed_page.py` (run by the check at its end) writes `data/speed-page/index.html` from the
two tables: the prompt's speed and generation's by commit, with the switch from release 1017 to 1214 marked, and the points;
from `results/speed/fixed-prompt.tsv` one prompt of 30,507 tokens on the workstation with huge pages (the person's runs in
[issue 188](https://github.com/okuvshynov/llama-sandbox/issues/188), only those with the default settings: a new comment there is a line a run, by hand);
and from `results/speed/session.tsv` the long session's, its first run beside its latest. That file is published as
the artifact <https://claude.ai/artifact/8FdxLAnKUSZzNXmKEcU2EZ> (slug
`3abb2837-6a8a-490b-a417-10690423a73e`); publishing is not part of the check: it is done from a
Claude Code session, which republishes the file to that slug. The two measurements use different
settings, because generation after `--prefill-load` with the adaptive cache is 2-5% slower still
(step 231); when it is not, one set of runs can give both columns.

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
| 7 | everything faster than "one token at a time on one placement" changes no output: prompt chunks, speculation, the expert cache, sessions, requests, the server | outputs against stored outputs (sections 4.3 to 4.5) |

Links 1 to 6 compare against the reference. Link 7 compares the product against itself: the
plain greedy output was established once, and every faster path must print the same bytes.

## 3. Terms

- **The reference.** The official implementation (`inference/model.py` of the release, in
  `~/llms/ds-flash/`), run by `ref/ds_ref.py` in the Python environment `~/venvs/ds-ref`. Slow
  (minutes per forward) and large (~500 GB of RAM at 20,000 tokens). Not to be confused with
  the next term.
- **The CPU reference path** (history; in older steps and results). Our own first
  implementation of the model, in C++ on ggml graphs (`src/forward.*`, the class `Engine`, the
  program `bin/ds-ref`, `bin/ds-test` without `--runtime`); not the official code. Removed in
  steps 192-194: the runtime is compared with the reference directly. The last commit with it
  is `bb42f51`; its stored tables (`results/test-*.txt` without `-runtime`) stay as history.
- **The runtime.** The product's implementation on the GPUs (`src/rt.cpp`, `src/rt_*.cpp` and what they use, the class `Runtime`; in `hip/` until step 196).
- **A golden set** (`data/golden-1214/<name>/`, made from `data/ref-1214/<name>.pt` by `results/1214/golden.sh`; the number is the release's). One run of the
  reference on one prompt, recorded: for every forward (the prompt, then each decoded token)
  and every layer, the layer's input and its intermediate and output tensors, the routed
  experts' ids, the indexer's selection, and the logits. `ref/export_golden.py` turns the
  reference's `.pt` file into a flat `data.bin` + `index.txt` that the C++ tests read without
  torch. A golden set is fixed data: making one needs the reference, using one does not.
- **A variant** of the reference. The real reference computes in bf16 and rounds activations
  to fp8 / fp4 ("fake quantization"). One bf16-against-f32 difference before a rounding moves
  a value by a whole fp8 step, so against the real reference a correct implementation shows
  2-10% error per layer, which hides bugs. So the reference is also run in **fp32** (`-fp32`
  in a set's name: activations in fp32, rounding kept), and each comparison is made with the
  matching variant, where agreement is ~1e-7 to 1e-3 and a structural bug stands out. (Older
  results also name **`-nq`** sets, "no quant", without the rounding: `--no-quant` of `ds_ref.py`.
  The runtime always rounds, so none is kept.)
- **Teacher-forced, per layer.** Each layer is given the reference's own input for that layer
  and its output is compared with the reference's. Errors cannot accumulate from layer to
  layer, so a row of the table tests one layer.
- **End to end (e2e).** The whole model on the golden set's token sequence; the logits of
  every step are written to a file and compared.
- **A table** (`results/test-*.txt`, `results/rt-*.txt`). `ds-test`'s output: one row per
  step and layer, the relative error of each intermediate, the share of tokens with the same
  routed experts, the share of queries with the same selection. `ds-test` has **no pass or
  fail**: it prints numbers, to be compared with a stored table in every column but the last
  (milliseconds).
- **Stored bytes, a stored hash.** An output file or an FNV-1a hash of the output's token ids
  kept in git from an earlier run. "The stored bytes" in a step means `cmp` found no
  difference.
- **Byte-identical output and identical logits** are different strengths. Greedy decoding maps
  many logits to one token, so identical text does not show identical arithmetic. Comparing
  logits files byte for byte does.
- **`--canon`.** The numerics (the only ones since step 366; the option does nothing) in which an expert gives the same bits wherever it runs
  (CPU or any GPU). The output does not depend on the placement or on the expert
  cache's state, which is what makes "the same bytes" a valid check across configurations.
- **The held-out prompts.** Eight prompts (`results/spec-heldout/prompts.txt`: chat, code,
  SQL, math with thinking, Chinese, Japanese, JSON; 300 tokens each, 98 to 345 generated) that
  were not among the 30 prompts of the routing study the placement comes from. The standard
  set for output and speed.
- **A record** (`--record FILE`, [record.md](record.md)). A run as one JSON object: its
  arguments, the output's hash, speeds, counters. `scripts/run_matrix.py` makes them for
  prompts x configurations x repeats from a **matrix** file; `scripts/records.py` reads them.
- **A verdict and a localizer.** A test's result is either a verdict (same or not, pass or
  fail) or an account of where a difference is (which layer, which token, how far off). Few
  tests give both. The fixed runs are made of verdicts; the localizers are for after one failed (section 5).
- **A gate** (in older steps). Whatever a step ran to show its change broke nothing, before the fixed runs.
- **The first pass after a boot** is not a measurement: prompts read from storage while
  generating and run 7-14% slower. Outputs are unaffected.

## 4. The tests

Columns: **needs**: M = the model's nine GGUF shards (474 GiB, in the page cache), F8 =
`dense-fp8.gguf`, D = the draft's GGUF, GPU = the four dies with ROCm, G = golden sets under
`data/golden-1214/` (not in git), py = `~/venvs/ds-ref` (torch), ref = the official code and
checkpoint access. **verdict**: "auto" = the test itself exits non-zero on a failure;
"by hand" = someone compares its output with a stored file. **run**: the fixed run of section 1 it is in.

### 4.1 Without the model (seconds): `unit`

| test | target | compared with | needs | time | verdict |
|---|---|---|---|---|---|
| `bin/test-fakequant` | the host rounding functions the runtime calls (`src/fakequant.cpp`: `fq_fp8_host`, `fq_fp8_split`) and the scalar fp4 rules, put together as the reference does; the CPU experts' activation, AVX-512 (`canon_swiglu`), against its scalar form on 4.2 M floats | `ref/kernel_cpu.py`'s outputs on 45,440 values per function, with ties of both grids (`tests/data/fq/`, made by `ref/make_fq_test.py`): bit-identical | nothing | < 1 s | auto |
| `bin/test-sampler` | `src/sampler.*`: temperature, top-p, one seed gives one draw sequence, distributions (chi-square) | its own specification | nothing | 4.5 s (19 s on one thread) | auto |
| `ref/check_topk.py` (runs `bin-hip/test-topk`) | the indexer's selection kernels: top-k, candidate blocks | torch's `topk` and the reference's `select_candidate_blocks` on 46 cases | GPU, py | 3 s | auto |
| `bin-hip/bench-kernels --bitwise` | the batched (M-token) kernels | the one-token kernels: bit-identical | GPU | 1 s | auto |
| `bin-hip/bench-index-cands 0` | the later indexers' selections inside the candidate blocks (step 389), 1 to 32 queries, 16,385 to 250,000 keys | every key scored, then masked: the same picks in the same order | GPU | 0.6 s | auto |
| `bin-hip/bench-topk 0` | the selection of 512 with long rows in chunks (step 390), 1 to 32 queries, 513 to 250,000 keys | the kernel until step 390, one block a row: the same picks in the same order | GPU | 0.5 s | auto |
| `bin-hip/test-row-picks` | a greedy step's rows (step 392): the first and the second logit and the row's hash, whole and in parts | the host's sort and `row_hash` on rows with and without ties; 2,000 single bits turned change the hash | GPU | 1 s | auto |
| `python3 tests/token_diff.py --self-test` | the comparison of two token records | made-up records | nothing | 0.1 s | auto |
| `python3 tests/kernel_regs_check.py` | the prompt's fp8 kernel (step 363) keeps no registers in memory: with a spill it gives the right bits 8 times slower | the built object's own count | a build | 0.1 s | auto |
| `python3 tests/test_server.py` | `server/ds_server.py`: prompts rendered, replies parsed (also with a special token's spelling written out as text, step 341), streams, refusals, cancels, metrics, logs | canned replies from `tests/fake_engine.py`, cut into tokens as the model's are | both releases' `encoding.py` (`~/llms/DeepSeek-V4.1-Flash-<release>/official/encoding/`) | 9 s | auto |
| `python3 tests/boot_test.py` | `scripts/boot`: the fans' and the clock's scripts of root, and `install.sh` (its eight files, the pool's size from the model, `--remove`). Not checked: that the units start at a boot, which is seen on a machine with them installed | the values expected in a tree of files that stands for `/sys`, and in a directory that stands for `/` | no root, no model | 0.3 s | auto |
| `python3 tests/session_trace_test.py` | `scripts/session_trace.py` on a made-up session: spans nested, calls side by side, a refused and a cancelled request, the components' sum, `--no-text`; with FreeHand's files and without. Not checked: how it looks in Perfetto | the values expected in the test | nothing | 0.3 s | auto |

### 4.2 Against the reference, on golden sets

The golden sets, not in git, are the 1214 release's, in `data/golden-1214/`. Compare a release only with
its own: the other's differs everywhere, like a bug. For 1017 they have to be made first
(`DS_RELEASE=1017 results/1214/golden.sh`, which writes `data/golden-1017/`). The commands below in full, after `. scripts/model-files.sh`:
`bin-hip/ds-test -m $M -g data/golden-1214/hello-fp32 --runtime $F8`.

| set | prompt | variant | steps | made for |
|---|---|---|---|---|
| `hello` | 12 tokens, chat | real (bf16 + rounding) | 17 | the first comparison; errors of 2-10% by construction |
| `hello-fp32` | 12 tokens | fp32 + rounding | 5 | the standard small set |
| `hello-fp32-dspark` | 12 tokens | fp32 + rounding, with the draft | 13 | the draft's guesses and confidences |
| `readme200` | 202 tokens | real | 9 | past the 128-token window (the ring buffer) |
| `readme1100` | 1,102 tokens | real | 5 | compressed attention with many blocks |
| `readme20k-s` | 20,002 tokens | real, with the indexer's scores | 9 | long context: candidate blocks, selection past 16k (65 GB) |

The verdict in the fixed runs is on the logits: `ds-test --e2e` on the cut sets in git
(`tests/data/e2e/`), each file's sha256 against `tests/data/e2e/expected.txt`: `hello-fp32`,
`readme200` and `readme1100` in `default` (seconds each), `readme20k-s` in `complete` (12 min). The
table is what is run by hand, on the whole sets.

| test | target | compared with | needs | time | verdict |
|---|---|---|---|---|---|
| `bin-hip/ds-test -g hello-fp32 --runtime F8` | every layer of the runtime (one die, experts on the CPU) | the reference's tensors, then the table of the previous build | M, F8, GPU, G | 5 s | by hand |
| the same with `--layers 0-5`, `--layers 3,20` | a runtime of some layers (the test's own mode) | the previous build's table | as above | seconds | by hand |
| `... --runtime F8 --e2e FILE`, then `ref/compare_logits.py` | the runtime end to end | a stored logits file byte for byte (`data/ds/`, not in git); the reference's logits (argmax, KL) | as above, py | 5 s + 2 s | by hand |
| `bin-hip/ds-test -g readme20k-s --runtime F8 --dump-topk FILE` | the runtime per layer at 20,000 tokens, the selection | `results/rt-readme20k.txt`; the dump byte for byte with `data/ds/readme20k-topk.bin` | M, F8, GPU, G | 32 min (step 181) | by hand |
| `... -g readme20k-s --runtime F8 --canon --e2e FILE`, `compare_logits.py` | the runtime end to end at 20,000 tokens, with `--canon` as `complete` runs it | the sha256 in `tests/data/e2e/expected.txt`; the reference: argmax 7 of 9, both misses near ties (step 365) | as above, py | 12 min; 1 min and the same bytes with `--placement placements/study30.txt --prefill-load` (step 365) | by hand |
| `bin-hip/ds-test -g readme20k-s --runtime F8 --placement placements/study30.txt --prefill-load --canon --e2e FILE`, twice: as it is and with `DS_PREFILL_ALL_LAYERS=1` | the prompt's skip of the upper layers (step 347), of the last kv source but its compressor (step 362) and of the last layer's experts (step 393) leaves what every layer on every token leaves | the two logits files byte for byte with `cmp` | M, F8, GPU, G | 1 min and 1.7 min (step 347) | by hand |
| `ref/check_topk_ties.py` | whether selection differences at 20,000 tokens are near-ties | the reference's scores in the golden set | G, the dump, py | not timed here | by hand |
| `ds-test --e2e ... --dspark D --dspark-out`, `ref/compare_dspark.py` | the draft's guesses | the reference's `forward_spec` (`hello-fp32-dspark`) | M, F8, D, GPU, G, py | not timed here; last run at step 334: 9 of 12 steps with the same five guesses on 1214 | by hand |
| `ref/check_weights.py` | the GGUF is the checkpoint; the Engram table | the release on Hugging Face by HTTP ranges | M, py, network | 7 min for `--layers 0 --experts 0` (2.9 GB fetched, step 176); the 9-layer check ~6 GB, 12 min (step 334). It prints both sides first; `--hf-release` compares with another release, which must fail | auto |

Making a golden set (`ref/ds_ref.py`, then `ref/export_golden.py`): minutes for the short
ones; ~42 min and ~500 GB of RAM for `readme20k-s`. Needed only for a new prompt, a new
checkpoint or a change in the reference. For a new checkpoint every set in use again:
`results/1214/golden.sh` (step 334).

### 4.3 The product's outputs against stored outputs

A start of `ds-completion` with `--cache-wait` takes 50 s to five minutes ("The start" in README's
status; what it consists of: steps 188 and 199), so a check that needs only a reply is a case on
a running engine (section 1, "Cases").

| test | target | compared with | needs | time | run |
|---|---|---|---|---|---|
| `python3 tests/cases_check.py default` | 15 replies: greedy, sampled, a short `n`, a second turn, a long prompt with its experts loaded | the ids in `tests/data/cases/expected.json`; the hashes of single runs | M, F8, D, GPU | 2 min 40 s with its two starts | default, complete |
| `python3 tests/cases_check.py complete` | 43 more: one seed gives one reply across the plain loop, two placements, the cache, speculation and `--spec-n 5`; a session's reply equals the reply to its conversation as one prompt | as above; the sessions' stored replies | M, F8, D, GPU | 13 min for 57 (step 208) | complete |
| `python3 tests/moves_check.py` (step 373) | the experts' moves around long prompts, cancelled and not: a pair is used only at a slot that holds its bytes; at the end no slot without an expert or a load | the rules of `tests/expert_log_check.py`, on the engine's log | M, F8, D, GPU | 105 s | default, complete |
| `python3 tests/outputs_check.py` | one session in a fresh process; the prompt's tokens for a user's text that spells special tokens (step 340) | the stored session; the official code's token counts | M, F8, D, GPU | one start with the cache, five short ones | default, complete |
| `python3 tests/sessions_check.py` | chat and thinking over three turns, rewinds, the context kept between turns: six sessions of `-i` | the stored replies (`results/1214/ref/chat/*.out`) | M, F8, D, GPU | 20 min (step 181) | complete |
| `tests/record_check.py HASH COMMAND...`, three runs | the command line's `--temp`, `--top-p`, `--seed`, `-p` in both loops; a 2,731-token prompt from a file | a stored `output.hash` | M, F8, D, GPU | ~2 min each | complete |
| `python3 tests/session_check.py` | a real session of 41 requests to 257,000 tokens of context, on one engine | the logged replies' sha256 (`tests/data/session/`) | M, F8, D, GPU, the session's private file | ~45 min | session |
| `python3 tests/speed_check.py` | the held-out prompts and the long prompts in fresh processes: their outputs, beside the speeds; the longest once more after a short request (step 380) | the stored bytes (`results/1214/ref/heldout/`, `results/1214/ref/prefill/`) | M, F8, D, GPU | ~17 min | speed, complete |

### 4.4 The request protocol and the server

| test | target | compared with | needs | time | verdict |
|---|---|---|---|---|---|
| `python3 tests/tokenize_check.py` | a prompt's token ids, by the functions `ds-completion` uses (`bin/ds-tokenize`, `src/prompt_tokens.cpp`): with the spans that are special tokens, and without; and a prompt given after a context that holds its start in tokens of its own (step 343: 6,228 cuts of those prompts, 421 of them not the tokenizer's own start), and after one that ends at a special token's edge, where only the rest is tokenized (step 395: at all 13,489 such places the ids of the whole text) | the reference's ids for 2,076 prompts (`tests/data/tokenize/cases.jsonl`, written by `ref/tokenize_cases.py`: the 1214 release's `tokenize_prompt`, and the tokenizer on the text alone) | M (the vocabulary) | 25 s | auto: `default`, `complete` |
| `python3 tests/requests_test.py` | `--requests` on one engine: replies greedy and sampled, a short `n`, mistakes in values, cancels, a context kept or saved between requests, the engine's account of it | each reply's hash with the stored hash of a single run (`results/1214/ref/heldout-output.tsv`, `results/1214/ref/sampler/spec-heldout/`) | M, F8, D, GPU | 12 min, 2 of them the load (step 183); 76 checks | auto: `complete` |
| the same with `--no-spec` | the plain loop behind requests | as above | M, F8, GPU | ~10 min | auto: `complete` |
| `... --headers-only` | headers that cannot be followed | the protocol's rule | M, F8, GPU | 66 s (8 engines without experts on GPUs) | auto |
| `tests/test_server.py` | see 4.1 | | | 8 s | auto |
| pi on the server (`docs/pi.md`) | a real client, tools, long conversations | by eye; `results/server/pi*.txt` | everything, pi | by hand, last at step 161 | by hand |

### 4.5 Speed and timing (measurements, not tests)

| what | target | compared with | time |
|---|---|---|---|
| `scripts/check.py speed` | generation speed, the mean of eight prompts; the prompt's speed on three long ones | the stored baselines (`tests/data/speed/baseline.tsv`, `prefill.tsv`); within 2% is the same; run to run the mean moves ~0.5% | ~17 min |
| `scripts/ab.py` | two builds in turn: a claim under 2%, or on a path `speed` does not run | each other | by the number of runs |
| `--trace FILE` on one prompt, `scripts/trace_critpath.py` | where a step's time goes | the previous trace (`scripts/trace_compare.py`) | ~3 min |
| the benchmarks (`tools/`) | one kernel or the loader | their own earlier numbers | seconds to minutes each, run when their code changes |

## 5. When a check fails: from the verdict to the cause

A verdict is cheap to read and says little when it fails ("the output differs at byte 412"). What
says where is run by hand afterwards. `check.py` names the first command for the check that failed;
from the cheapest verdict down to the cause:

| a verdict fails | then | then |
|---|---|---|
| an output's bytes or hash | `--e2e` logits on a golden set: is the arithmetic off, or the loop around it (speculation, cache, chunks, session)? | arithmetic: the per-layer table, then `--per-token`; the loop: `--spec-log`, the `# context:` lines, the same run without `--spec` / without the cache |
| logits against stored bytes | `compare_logits.py`: at the reference's noise level or a real difference? | the per-layer table on the same set |
| the selection (the table's `topk` column) | `check_topk_ties.py` | `check_topk.py` on the kernel alone |
| the draft's acceptance or speed with `--spec` | `--spec-log`, `compare_dspark.py` | `dspark_check.py` |
| speed | `trace_critpath.py` against the previous trace | `--profile`, the benchmark of the kernel named |

What each test says when it fails, and what only says where:

| test | a verdict | where |
|---|---|---|
| the unit tests, the kernels' `--bitwise`, the server test, the request test | yes | the name of the check or case that failed |
| a case of `tests/cases_check.py` | yes | the case and the first token that differs |
| `cmp` of an output with stored bytes (held-out, sessions, the long prompt) | yes | the first byte that differs, nothing about why |
| a stored `output.hash` (sampling, the request test, the long prompt) | yes | nothing: not even the first token that differs |
| `ds-test --e2e` logits against stored bytes | yes, the sharpest: the arithmetic, not what was sampled from it | the step, with `compare_logits.py`: argmax, KL, largest difference |
| `ds-test` per layer (the table) | none of its own (by hand: equal to the stored table) | the step, the layer, and the part: attention in / out, FFN in / out, the stream out, the router's weights, the experts chosen, the selection |
| `ds-test --per-token` | none | as above per prompt token |
| `ds-test --runtime --placement FILE` | none | as the table, with experts on GPUs: a placement's effect per layer |
| `ref/check_topk_ties.py` | none | whether a selection that differs is a near-tie, and by how much |
| `ref/dspark_check.py` | none | the draft itself, or the hidden states the main model hands it |
| `--trace` with `trace_critpath.py` / `trace_compare.py`, `--profile`, `--spec-log` | none | where a step's time went; which drafts were accepted |
| `scripts/records.py` on two sets of records | a comparison outside the repeats' spread | the prompt and configuration, not the cause |
| the engine's `# context:` lines, the server's `--log` and `--dump` | none | what a request did and why |
| `--log-experts FILE` with `tests/expert_log_check.py FILE` (step 353) | yes: a pair enters the table only at a slot whose bytes are its own and once; a load only into a slot with no pair in the table | the log's line, the pair and the slot |
| the token record (`--token-log`) with `tests/token_diff.py` (step 392) | two runs of one request: every position's logits | the first position whose logits differ, its step, its row in the step, how near its choice was; not the layer |
| `tests/moves_check.py` (step 373; in `default` and `complete`) | yes: the row above, for long prompts, cancelled and not, with short ones between them, on one engine with the fastest settings; and at the end no slot without an expert or a load | the log's line; `data/moves-check/moves.log` |

## 6. What each test needs

| needed | what it is | in git | who needs it |
|---|---|---|---|
| the model (M), 474 GiB in the page cache | `~/llms/DeepSeek-V4.1-Flash-1214/UD-Q8_K_XL/*.gguf` | no | everything in 4.2 to 4.5 |
| `dense-fp8.gguf` (F8) | made once by `bin/fp8pack` | no | every run of the runtime |
| the draft (D) | `~/llms/DeepSeek-V4.1-Flash-1214/dspark/*.gguf` | no | speculation: held-out, sessions, sampling with `--spec`, the request test |
| the GPUs, ROCm 6.3.4, the clock set (sclk 6, by hand with sudo after a boot) | | | everything on `bin-hip/`; the clock matters for speed only |
| golden sets (G) | `data/golden-1214/`, 71 GB; `data/ref-1214/*.pt`, 36 GB, behind them | **no** (`data/` is ignored) | `ds-test` |
| stored logits and dumps | `data/ds/*.f32`, `readme20k-topk.bin` | **no** | the byte-for-byte end-to-end checks |
| `tests/data/fq/` | inputs and expected outputs of the rounding test | yes (since step 186; `data/fq/` before) | `test-fakequant` |
| stored tables | `results/test-*.txt`, `results/rt-readme20k.txt` | yes | `ds-test`, compared by hand |
| stored outputs, hashes and records | `results/1214/ref/` (the 1214 release's, step 335: `heldout-output.tsv` and `heldout/`, `sampler/`, `chat/`, `prefill/`); the questions of the sessions in `results/chat/`; 1017's in `results/cache-test/plain-canon-static/`, `results/record/reference/`, `results/sampler/`, `results/chat/` | yes | 4.3, 4.4 |
| `~/venvs/ds-ref` (torch, numpy) | the reference's environment | no (`ref/requirements.txt`) | making golden sets, `compare_logits.py`, `check_topk.py`, `check_weights.py`, the draft's comparison |
| the official code | `~/llms/ds-flash/` (the model's code and `tokenizer.json`, the same in both releases) | no | making golden sets, `ref/tokenize_cases.py` |
| a release's chat format | `~/llms/DeepSeek-V4.1-Flash-<release>/official/` (`encoding/`, from the release's repository) | no | the server, `tests/test_server.py` (both releases'), `ref/tokenize_cases.py` (1214's) |
| the network | Hugging Face | | `ref/check_weights.py` only |
| the previous build's programs | built in a second checkout or copied before a change | | every "against the previous build" comparison |

Between tests: `compare_logits.py` needs `ds-test --e2e`'s file; `check_topk_ties.py` needs
`ds-test --dump-topk`'s; the request test needs the held-out outputs and the sampling records to
exist in `results/`.

What a test does **not** need is as useful: nothing in 4.1 needs the model; `ds-test` on the
short sets needs neither the draft nor a placement and starts in seconds, because it maps the
model and uploads only the dense weights.

## 7. What no fixed run covers

- `-i` beyond the six stored sessions; `--think-show` (checked once, step 147).
- What `--profile`, `--trace`, `--log-routing` and `--spec-log` write (for a change to the code
  behind the first two: `results/trace-profile-same/`, which compares two builds, step 283).
- The metrics and logs of the real server (only against the fake engine).
- A context above 20,000 tokens against the reference (above it: only our own stored outputs).
- The draft against the reference, since step 19.
- The per-layer tables need the whole golden sets, which are not in git: a clean checkout has to
  make them with the reference first.
