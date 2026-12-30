# What made long prompts faster: steps 347 to 360

A record of 2026-12-17 to 2026-12-21, from the first large gain (the layers above 20 skipped
for most of a prompt) to step 360. It is not brought up to date: today's numbers are in the
status of [README.md](../README.md), how the prompt is processed now in
[prefill.md](prefill.md), and each step's question, runs and checks in [steps.md](steps.md).

**In short:** a 30,504-token prompt went from 173 s to 68 s (176 to 446 t/s, 2.5 times), a
6,106-token one from 30.0 s to 19.5 s (203 to 313 t/s, 1.5 times). Step 347 is the larger
part; the steps after it took a further 28% off the long prompt's time and 14% off the short
one's. Generation did not change, and every output is the same bytes as before.

## The improvements

| step | commit | what changed | short prompt, 6,106 tokens, t/s | long prompt, 30,504 tokens, t/s | generation, t/s |
|---|---|---|---|---|---|
| | before | every token through all 40 layers | 203 | 176 | 46.7 |
| 347 | [530e791](https://github.com/okuvshynov/llama-sandbox/commit/530e79163233074c5cb455d44e77f837fce26066) | Layers above 20 run only the prompt's last tokens: what a later token reads from a far one is made by layers 0-20 | 268 (-24.1%) | 321 (-45.2%) | 46.6 |
| 348 | [57b7fe4](https://github.com/okuvshynov/llama-sandbox/commit/57b7fe40e713cb025e073df533bb5949e8987072) | The indexer's queries with candidate blocks (past 16,384 positions) run 32 a launch, not one | 268 (does not apply) | 343 (-6.5%) | 46.3 |
| 349 | [d887a1a](https://github.com/okuvshynov/llama-sandbox/commit/d887a1a208b85c0e01fa9ff7b3116ff7346c0b13) | The engram gate: one launch for a unit's 256 tokens, not one a token | 268 (not resolved) | - (-0.8% †) | 46.3 |
| 350 | [4128bce](https://github.com/okuvshynov/llama-sandbox/commit/4128bcefe18bca92685abac3eeb83d78c50f1f7b) | The experts' rows are copied into die 0 beside the next unit's work, not between two units | 274 (-2.1%) | 357 (-3.4% †) | 46.3 |
| 352 | [a19c72a](https://github.com/okuvshynov/llama-sandbox/commit/a19c72ad95384c8f8da6e08f856774be0cf37f32) | The upper layers keep 0, 128 or 256 tokens at the prompt's end, by what reads them, not always 512 | 278 (-0.7%) | 360 (-1.0%) | 46.1 |
| 354 | [77c00c0](https://github.com/okuvshynov/llama-sandbox/commit/77c00c0dd3d3b8ec519c05f8441499847ea09484) | With the cache: the 768 borrowed slots are filled again beside the reply, the host does not wait | 276 (-3.3% ‡) | - (-0.8% ‡) | 46.3 |
| 355 | [d972206](https://github.com/okuvshynov/llama-sandbox/commit/d972206da1770f50530637c183a41c042b21651b) | The indexer's scores: a block reads 256 keys once for several queries, a key stays in registers | 277 (-1.2%) | 389 (-7.7%) | 46.3 |
| 357 | [4be433f](https://github.com/okuvshynov/llama-sandbox/commit/4be433f49b38452176202be065edc38f9cb1b28f) | The experts' down kernel: a token's first output row is computed once, not in every thread | 286 (-3.7%) | 401 (-3.2%) | 46.2 |
| 358 | [2c01efd](https://github.com/okuvshynov/llama-sandbox/commit/2c01efd1843dc7fb901be88df990ff0a2217dd41) | An expert's weights are read and decoded once for up to 8 of its tokens, not once a token | 298 (-4.4%) | 410 (-2.3%) | 46.9 |
| 359 | [72df6ae](https://github.com/okuvshynov/llama-sandbox/commit/72df6ae7ddfdf19eab3a67e54452a39fb2089701) | No experts' kernels are launched on die 0, which holds no experts in a prompt | 300 (-0.5%) | 414 (-0.7%) | 46.9 |
| 360 | [f28d143](https://github.com/okuvshynov/llama-sandbox/commit/f28d14352e39e0f156bfc5794966e95f75ca9608) | The attention core: scores first, then the weighted sum merged in the block; no partial outputs through memory | 313 (-6.1%) | 446 (-8.1%) | 46.6 |

How to read a cell, for example "313 (-6.1%)":

- **The speed** is the level after the step: one run, or the mean of a few, with `--canon
  --prefill-load` on the static placement, on tomb (the machine these documents describe) at sclk 6 (the GPU clock level). The short prompt and generation
  are the step's `scripts/check.py speed` run; the long prompt is in that check from step 357
  on, and before it is the step's own runs. Levels of different days differ by 1-2%, so a
  small step does not show in them (276 after 278).
- **The percentage** is the change of the prompt's time in the step's own runs, the old and
  the new way in turn: what the step is worth. Exceptions: step 347's at 6,106 tokens is from
  the speed check, before and after. From step 353 on those runs have the settings of
  `scripts/fastest.sh` (the draft and the cache), where the prompts are 3 tokens longer.
- **Generation** is the mean of the 8 held-out prompts with the fastest settings. Its
  differences, 46.1 to 46.9, are inside the check's 2%: no step is claimed to change it.
- † On the second machine (the other workstation, which has the model on huge pages; the runs in issue 188), the model on huge pages. The 357 of step 350 is from tomb.
- ‡ With the cache only; the plain setting of the speeds beside it does not run the change.
- "-": not measured on tomb in the plain setting.

## What the table does not show

- **A reply after a long prompt** is faster since step 355: 42.4 to 44.2 t/s after 30,507
  tokens, as its steps score their tokens against the same 30,000 keys.
- **A prompt of 1,989 tokens** did not get faster: 138 t/s before, 136 after step 360, and
  135 to 140 between. The upper layers skip little at that length, and the loads of the
  experts set its time. What looked like two levels, about 135 and 139.5 (steps 359, 360), is
  the spread of the CPU's copies in those loads (step 371).
- **With the fastest settings**, as a chat turn (step 360): 355 t/s at 6,109 tokens and 460
  at 30,507.

## Tried and not kept

| step | commit | what was tried | result |
|---|---|---|---|
| 351 | [9b6bba0](https://github.com/okuvshynov/llama-sandbox/commit/9b6bba02657e022f03397c02ca092a7fe8bacb3b) | a layer's loads to the die with the least expected use | no change: which experts a unit uses moves along the prompt, and no spread chosen before the layer runs follows it |
| 353 | [1cf52b4](https://github.com/okuvshynov/llama-sandbox/commit/1cf52b4568b81a1f8c0416fbdccdcfac139603ab) | the cache keeps an expert where the prompt loaded it | 1,600 loads fewer and no time (-0.3% / 0.0%): nothing waited for those loads |

Step 356 ([7f98279](https://github.com/okuvshynov/llama-sandbox/commit/7f982799de10ef78b4538eaf4fb036196b181129)) changed no speed: it corrected the trace, whose
own marks had cost 6 s of a traced long prompt and hidden die 0's wait for the other dies.
Steps 357 and 358 came from that.

## What the steps have in common

- **The limit moved, and each step was chosen by a trace of the one before.** After step 347
  it was die 0's own work and its copies (348-350), then the indexer (355), then the busiest
  expert die (357, 358), and now die 0's own work again (360).
- **Most kernel gains came from memory, not arithmetic:** the same keys or weights read once
  for several queries or tokens (355, 358), or intermediate results not written out and read
  back (360).
- **Removing work that nobody waits for gives little:** steps 351 and 353 gave nothing, and
  step 352 saved 1.1 s of computing at 6,106 tokens of which the prompt got 0.14 s.

What is open: [issue 274](https://github.com/okuvshynov/llama-sandbox/issues/274), [issue 288](https://github.com/okuvshynov/llama-sandbox/issues/288) and [issue 249](https://github.com/okuvshynov/llama-sandbox/issues/249).
