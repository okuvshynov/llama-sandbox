# ds-completion: read this first

For a person who is new to the code: what the program does, the path of one token
with the file for each stage, the model's own words, which parts are hard and which are plain, and what to read
next. It has no numbers of today (the status in [README.md](../README.md) has them) and no
history ([steps.md](steps.md) has that; do not start there).

## What it is

One language model, DeepSeek-V4.1-Flash, running on one machine: a Mac Pro 2019 with 16
cores, 755 GB of memory and four GPU chips of 32 GB each. The model's weights are 474 GiB,
so they cannot be on the GPUs, and the CPU alone gives 3.5 tokens per second. Everything
here follows from that: the small part every token needs is on one GPU, the large part of
which a token needs little is spread over the four GPUs and the CPU, and the rest of the
code is about keeping that fast without changing one bit of the output.

The output must equal the official implementation's. That rule decides more of the code
than speed does: kernels are written to give the same bits whatever the batch, and most of
`tests/` compares against stored outputs.

## One token

```
 token id
    |
    v
 embedding                                  host           src/rt.cpp
    |
    v
 +--------- 40 layers, each: ----------------------------------------------------+
 |                                                                               |
 |  attention block                          GPU 0          src/rt_attn.cpp      |
 |    looks back over the context, part of                  src/kernels.hip      |
 |    it compressed; all weights on GPU 0                   src/fp8_gemv.hip     |
 |    |                                                                          |
 |    v                                                                          |
 |  expert block                                            src/rt_moe.cpp       |
 |    router: picks 6 of 384 experts         GPU 0                               |
 |    shared expert: always runs             GPU 0                               |
 |    the 6 picked, each where it is:                                            |
 |       loaded on a GPU  ................   GPU 0..3       src/fp4_moe.hip      |
 |       not loaded  .....................   CPU            src/cpu_moe.cpp      |
 |    sum of the 7 results, fixed order      GPU 0                               |
 |                                                                               |
 +-------------------------------------------------------------------------------+
    |
    v
 head: a score for each of 129,280 tokens    GPU 0, or a quarter of its rows on each GPU
    |
    v
 the next token                              host           src/sampler.cpp
```

Words the code uses: a **die** is one of the four GPU chips, and die 0 is "the home die";
an **expert** is one of a layer's 384 small networks (19 MB each, 15,360 in all); a
**placement** is the list that says which experts are loaded on which die at the start.
More words: [experts.md](experts.md), "The pieces" (the engine's), and [testing.md](testing.md),
section 3 (the tests').

The loop around this picture is in `apps/ds_completion.cpp`: `run()` loads the model and
reads the prompt, then `generate_plain()` or `generate_spec()` produces tokens. Start
reading there, and at `Runtime` in `src/rt.h`, whose public functions are the list of what
the engine can do (`prefill`, `decode`, `draft`, `verify`, `commit`).

## The model, in its own words

40 layers, hidden size 5,120, a vocabulary of 129,280.

- **Attention: four kinds of layer** (`LayerKind`, `src/model.h`; `src/rt_attn.cpp`). Every layer attends to the last 128
  tokens, its *window*. Beside it:

  | layers | kind | what they attend to |
  |---|---|---|
  | 0, 1 | window only | |
  | 2, 8, 14, 20 | *kv source* | a *compressor* makes a shorter KV of the whole context, and an *indexer* picks which of its positions a token attends to |
  | 24, 28, 32, 36 | indexer only | layer 20's KV, by an indexer of their own |
  | the other 30 | *reader* | a source's KV, with the selection an earlier indexer made |

  Past 16,384 compressed positions layer 20 first picks *candidate blocks*, and the later indexers score inside those only.
  Nothing after layer 20 adds to the compressed KV, so a long prompt can skip most of the work above it.
- **Hyper-connections:** the residual stream is four copies; a block's input is a mix of them, by weights the
  block before has computed (the *pre-mix*).
- **Engram:** layers 1 and 14 add rows of a 189 GB table, found by a hash of the last tokens (`src/engram.cpp`).

## The four ideas that carry the speed

These are the hard parts. Each is more than its code shows, so read its explanation first.

1. **Where an expert runs** (`src/rt_moe.cpp`, `src/expert_pool.hip`). The CPU is the slow
   place for an expert, and only about 40% of the experts fit on the GPUs.
   Each layer sorts its 6 experts into a list per die and one for the CPU, all run at the
   same time, and the results come back to die 0. The care is in what waits for what:
   the dies start their experts without the host, and die 0 waits for the host only at the
   layer's sum, when some of its experts ran on the CPU.
2. **Which experts are loaded** (`src/expert_cache.cpp`, `src/expert_loader.cpp`). Which
   experts a text uses changes with the text, so a cache watches the router's choices and
   swaps experts in and out while tokens are generated, on threads of their own. This is
   the largest single gain and the part with the most tuning.
3. **Several tokens per pass** (`src/dspark.cpp`; `verify` and `commit` in `src/rt.cpp`;
   `generate_spec`). A small draft model, which came with the release, guesses the next few
   tokens; the main model checks them all in one pass, keeps the right ones and rolls back
   the rest. One pass over a weight matrix then serves several tokens. How many guesses to check
   is chosen per step, by the draft's own confidence and the times the run has measured. The output is the
   same as without it, byte for byte, and a check holds it to that; also with sampling, as a token's random number is a
   hash of the seed and its position (`src/sampler.h`).
4. **Exact arithmetic on hardware that lacks it** (`src/fp8_gemv.hip`, `src/fp4_moe.hip`,
   `src/canon_dot.cpp`). The weights are 8-bit and 4-bit floats, which these GPUs do not
   have. The kernels compute with them exactly anyway, and an expert gives
   the same bits on the CPU and on any die. [numerics.md](numerics.md) is the short account.

The prompt has a path of its own (`src/rt_prefill.cpp`, [prefill.md](prefill.md)): the same
layers, run for hundreds of tokens at once. With `--prefill-load` (as `scripts/chat.sh` and
`scripts/serve.sh` start it) and 700 tokens or more, the layers from 20 up run
its last tokens only (nothing else of theirs is read later, but the compressed KV that layer 20
builds from every token). It is the fifth hard part and can wait until
the four above are clear.

Two words from it show up in a trace. A layer takes the prompt in units of 256 tokens, and
a unit has two halves:

- **front**: attention, the router and the shared expert on die 0 (in a layer that
  runs about 4,000 of the prompt's tokens or more, the other dies run the shared expert), and the start of the other dies' experts;
- **back**: the CPU's experts, if there are any, then all results collected and summed.

The next unit's front starts before this unit's back, so die 0 works on attention while
the other dies run experts.

## What is plain

Read these when you need them; they hold no surprises.

| | |
|---|---|
| `src/model.cpp`, `src/engram.cpp` | reading the model's file; a lookup table two of the layers use |
| `src/prompt_tokens.cpp`, `src/sampler.cpp` | text to token ids; a score list to one token |
| `src/rt_setup.cpp` | allocating and uploading everything at the start: long, in a straight line |
| `src/rt_trace.cpp` | timers and logs |
| `server/ds_server.py` | an HTTP server in front of the program; the engine does not know it is there |
| `tools/`, `scripts/` | benchmarks and helpers; the engine does not depend on them |

Two things in the code that look like more than they are:

- **`DS_...` environment variables.** In `src/` and `apps/` each switches on a check, a log, or a path that is not the
  default. None of those is set in normal use; when reading, take the branch where it is
  not set. (Two are settings of the scripts: `DS_RELEASE`, which release of the model, and
  `DS_MODEL`, where its file is.) [switches.md](switches.md) lists them.
- **"step 101" in a comment.** The work was recorded as numbered steps, and a comment names
  the step that explains a choice. You rarely need it. When you do:
  `grep -n '^## Step 101:' docs/steps.md` and read that section only. Most comments say
  "README step 101", as the steps were in README.md once: it is the same section. "PLAN.md" was
  `docs/plan.md`, now deleted: `git show 71cf318:ds-completion/docs/plan.md`.

## What to read next

| if you want | read | size |
|---|---|---|
| to build and run it | [QUICKSTART.md](../QUICKSTART.md) | 10 minutes |
| where the experts are and how they move | [experts.md](experts.md) | 10 minutes |
| where a token's time goes | [timing.md](timing.md) | 10 minutes |
| how the output is held equal to the reference's | [testing.md](testing.md), section 2 | 5 minutes |
| how a prompt is processed | [prefill.md](prefill.md) | 15 minutes |
| what a file is for | the comment at its head (of a `.cpp` or `.hip`, often in its `.h`); [CLAUDE.md](../CLAUDE.md), "Where things are" | |
| to change something | [CLAUDE.md](../CLAUDE.md), "How a change is made" | 5 minutes |

A good first hour: this page, then `run()` and `generate_plain()` in
`apps/ds_completion.cpp`, then `Runtime::decode`, `block_pre` and `block_post` in `src/rt.cpp`
(the attention is in `src/rt_attn.cpp`), then `moe_launch` and `moe_finish` in `src/rt_moe.cpp`. That is one token from end to end
without the draft and without the cache, and the rest is added to it.
