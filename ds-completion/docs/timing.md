# Where the time goes

What a generated token, a request and the start spend their time on. Today's speeds: the status in
[README.md](../README.md). A prompt: [prefill.md](prefill.md). How the experts move: [experts.md](experts.md).
The numbers are at sclk 6 (the GPU clock level) with the fastest settings (`scripts/fastest.sh`), greedy unless said otherwise.

## Generation

A step drafts up to 5 tokens, then verifies the last token and n of the drafts in one forward. It yields the
accepted drafts and one token of its own.

    step  ~=  draft (~6 ms)  +  verify (~36 ms for one token, ~6 ms for each one more)      (step 410)

**A step, prompt by prompt** (step 407's runs without a profile, `results/timing/step.txt`; ms per step):

| | tokens per step | draft | verify | step | t/s |
|---|---|---|---|---|---|
| code (cpp-matrix) | 4.29 | 5.9 | 64.9 | 71.2 | 60.2 |
| SQL (sql-report) | 3.70 | 5.8 | 63.1 | 69.3 | 53.4 |
| math (geometry) | 3.98 | 5.9 | 58.1 | 64.5 | 61.7 |
| JSON (summary-json) | 3.81 | 5.7 | 59.6 | 65.7 | 58.1 |
| code (py-lru) | 3.75 | 5.6 | 59.7 | 65.7 | 57.1 |
| chat (tcp-udp) | 2.88 | 5.6 | 48.1 | 54.1 | 53.3 |
| Chinese (zh-travel) | 2.19 | 5.6 | 44.0 | 49.9 | 43.8 |
| Japanese (ja-email) | 2.29 | 5.5 | 42.6 | 48.5 | 47.2 |

- **A millisecond less per step** is 1.4% on the code prompt and 1.8% on chat. A draft of 1 ms, not 6, would give 7% and 9%.
- **Where a draft goes** (step 413, traced): its experts 27%, the output head 18%, its attention 34% (the core 13%), the Markov head 9%, the rest 12%.
  About a quarter is not reading weights. With the Markov head in fp8 (step 412) a draft is ~0.3 ms shorter than in the table above.
- **The steps vary between runs, the output does not:** how many drafts to verify is chosen by the times the run measures. The mean
  over the prompts moved by 0.15% between two runs (step 333).

**Where a verify step goes** (`--profile`, which adds ~5%; medians over the second half of each reply, when the cache has
followed the prompt; the same file):

| | code, 6 tokens | | chat, 3 tokens | |
|---|---|---|---|---|
| attention | 23.8 ms | 36% | 18.1 ms | 38% |
| the rest of die 0's dense work (shared expert, hyper-connections, router, ...) | 18.1 ms | 27% | 15.8 ms | 33% |
| die 0 waiting for the CPU's experts | 19.6 ms | 30% | 8.4 ms | 18% |
| die 0 waiting for the other dies' experts | 4.3 ms | 6% | 2.1 ms | 4% |
| **verify** | **66.3 ms** | | **47.4 ms** | |

- **The CPU's experts** are 8% of the (token, expert) pairs here, but 22% in the first fifth of a reply, before the cache has
  followed the prompt (step 411). Were the right experts on the dies from the first token, the 8 prompts would run 36% faster: die 0 would
  wait 0.7 ms a token for the CPU, not 5.9. That is a bound, from rankings that have seen the reply, and for replies of 100 to 350 tokens.
- **One expert on the CPU** costs 0.2-0.3 ms of a step (step 386). Neither memory nor arithmetic alone sets it (steps 77-82).
- **Kernel launches** are 6-9% of a token; fusing the small kernels could remove 1-4% (step 324).
- **Cold code** is 1.5-2% of a token: most launches find their code out of the 32 KB instruction cache. About 1 us per KB of a large kernel, which a benchmark of one kernel does not show (step 402).
- **The clock:** about a third of a token's time scales with it (step 90, a sweep of an older engine: 36.8 / 41.1 / 42.1 t/s at sclk 2 / 6 / 8). A later engine on the second machine, from sclk 6 to 7 (+4.1% clock): a long prompt +2.8%, its reply +0.8% (step 421).

**The cache's loads:** 11-17 experts per generated token, less than half of what the links could carry (step 396). A load takes ~2 ms of a
GPU's copy engine, in the background. Loads are not free, they share the bus and the host's memory with the CPU's experts: 60% more of
them cost 0.7% (step 59). 800 loads a second and a period of 8 tokens are still right (step 383).

**Sampling** (`--temp`): the host draws each token from the logits, ~0.5 ms a draw, 2.4 ms per step. The held-out mean is
53.7 t/s against 56.8 greedy on the same engine (step 410; other texts, so a comparison of two workloads).

## A request through the server

The server adds nothing measurable per token (steps 152-154).

| | |
|---|---|
| a prompt of 422 tokens (in chunks) | 2.8 s (step 410) |
| of 1,228 tokens (with its experts loaded, as from 700 on) | 9.0 s |
| of 3,114 tokens | 10.0 s: the loads set the time, not the length ([issue 274](https://github.com/okuvshynov/llama-sandbox/issues/274)) |
| of 30,000 tokens | about 50 s |
| a real session: 41 requests, to 257,000 tokens of context | 198,000 new prompt tokens in 523 s, 59,000 tokens of replies in 1,403 s (step 409) |
| accepting a request | 12-54 ms at 15,000-153,000 tokens of context (step 395) |

A request that goes on from the last one runs only its new tokens, and a new conversation can start from a saved point
([requests.md](requests.md), "A kept context").

## The start

The model and the placement's experts load in 10-13 s from the page cache, in minutes from disk. With the cache the
registration of the expert tensors follows, half a minute to five ("The start" in README's status). After a reboot the
model has to be read into memory first, or the first replies run 10-14% slower ([running.md](running.md)).

## Memory

What is on the GPUs with the fastest settings and 65,536 tokens of context (GB; the engine prints this ledger at the start; step 398's run):

| | die 0 | each other die |
|---|---|---|
| expert slots, 18.8 MB each | 22.9 (831 of the model's, 384 of the draft's) | 32.8 (1,743) |
| dense weights | 7.5 | |
| activations, scratch, buffers | 1.0 | 0.4 |
| the sequence's state (at 262,144 tokens: 1.76) | 0.5 | |
| the draft's own weights | 0.8 | |
| a quarter of the output head | 0.3 | 0.3 |
| what requests need | 0.3 | |
| left free, for the registration's page tables (`--reserve-gb`) | 0.75 | 0.75 |

So 6,060 of the model's 15,360 experts are on the GPUs, 39.5%.

## Seeing it

- `--profile`: a table per step; it costs 5-6% of generation's speed.
- `--trace FILE`: a run's spans, for ui.perfetto.dev; generation is 5-8% slower, so its times are a few percent long. `scripts/trace_critpath.py` says what a
  verify step waits for, `scripts/trace_compare.py` puts two traces side by side.
- The tables above again: `results/timing/run.sh`, then `results/timing/step.py`.
