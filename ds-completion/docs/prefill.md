# How the prompt is processed (2026-12-24, step 373)

A short description of the code as it is. The measurements and the reasons are in
[steps.md](steps.md) (steps 37-45 for the chunk path, 211-233 and 346-373 for the rest); what is planned is
in [plan.md](plan.md), item 37. What each of steps 347-360 gave, in one table:
[prefill-improvements.md](prefill-improvements.md).

## The task

A prompt of T tokens: T - 1 of them only have to leave the sequence's state behind (per layer:
the attention's window, the compressor's state, the compressed caches). The last one goes
through the generation path and gives the first logits. `Runtime::prefill` (`src/rt_prefill.cpp`) does
the first part in one of three ways and always ends with `decode(last token)`.

The model: 40 layers, each with attention and 384 routed experts of which a token uses 6. (The words for
the layers' attention, kv source, compressor, indexer, reader, candidate blocks, and the pre-mix: [overview.md](overview.md), section 3.) Die 0
does the dense work of every layer (attention, router, shared expert). The routed experts run
where they are: on a die that holds them (6,484 of the 15,360 with `placements/study30.txt` and no draft, 6,058 with it) or
on the CPU.

| | option | 1,989 tokens | what limits it |
|---|---|---|---|
| chunk by chunk | (default) | 69 t/s | the CPU's experts |
| layer by layer | `--prefill-layers` | 67 | the same; a step towards the next |
| layer by layer, experts loaded (a prompt of 700 tokens or more) | `--prefill-load` | 134 in step 233 (today's: the status in README.md) | at this length the loads; from 6,000 tokens die 0's dense work (95% of the time at 30,504) |

The three give the same bytes. Plain generation is 22 t/s.

## Chunk by chunk (the default)

`forward_chunk`: 512 tokens (`--prefill-chunk`) through all 40 layers, then the next 512.

A chunk is two halves, A and B, and a layer of a half is a front and a back:
- **front** (`block_pre`): attention, the router, the shared expert, and the dispatch that
  splits each token's 6 experts by where they live. The dies start their experts.
- **back** (`block_post`): the CPU's experts (the host computes them here), the sum, the
  residual stream's update.

The host issues `front(L, A) front(L, B) back(L, A) front(L+1, A) back(L, B) ...`, so while it
computes one half's CPU experts, die 0 runs the other half's front (step 38). Per-token buffers
have a region per half (`set_half`).

The fp8 matrices take a unit's tokens in one launch each (`fp8_gemm`; the
matrices with 64-lane rows in tiles of 16 inputs, the weights and inputs requested a step ahead
of their use, step 363). Within a front the attention's core runs up to 64 tokens per launch (step 227; 8 before, and in generation), the scores of a token's chunks of keys first and then the weighted sum with the chunks merged in the block (step 360: no partial outputs through memory) and the indexer 32 queries per
launch (step 221; a query reads only the keys of its own position, and a block of the scoring kernel takes a tile of keys against several of the queries, step 355; past 16,384 compressed positions with its candidate blocks, step 348); the compressor does the
groups that lie inside the unit in one launch per kernel (step 222), and token by token the
few tokens that complete a group begun before it.

A die's rows are copied back when the host knows their number, in the back;
the next unit's experts are queued on that die after this copy, not in front of it (step 219).
From the host's memory the rows go into die 0 on the gather stream, each die's when it is
done, beside the next unit's front; the main stream waits for the last (step 350; 31 MB a
unit of 256 tokens. `DS_ROWS_MAIN_STREAM=1`: in the main stream).

After a chunk: the cache takes a step, the draft's rings are seeded from the chunk's hiddens,
and a stop (`prefill_stop`, a cancelled request) is looked at. A stopped prompt keeps its
finished chunks.

## Layer by layer (`--prefill-layers`, step 215)

`prefill_layers`: every token through layer L, then every token through layer L + 1.

Within a layer it is the same machinery. The prompt is cut into chunks (a short one first, so
the last is whole), each chunk into two halves; these units take the two buffer regions in
turn and run as `front(u0) front(u1) back(u0) front(u2) back(u1) ...`. A layer's own state sees
the tokens in order, as before.

How the units overlap (layer 10 of a 6,106-token prompt, step 372's traces; a character is about 1 ms):

```
ms      0                 18                36                54
GPU 0   [--- front 8 ---]7[--- front 9 ---]8[-- front 10 ---]9
GPU 1-3 [ experts 7 ]>>>  [ experts 8 ]>>>  [ experts 9 ]>>>
```

`experts 8` starts when die 0 has ended front 8; `>>>` is their rows' way through host memory into die 0; the digit
is die 0's sum of that unit. So the copies cost nothing while the other dies are done before die 0's next front is.

Why front 9 need not wait for experts 8: attention is the only part of a layer that looks at other
tokens, and it looks at their keys and values, which come from what a token was when it *entered* the
layer. The experts work on each token by itself, and what they give unit 8 is first needed in the next layer:

```
unit 8 (from layer 9) --> front 8 --> experts 8 --> sum 8 --> to layer 11
                             |
                             | keys and values of unit 8
                             v
unit 9 (from layer 9) --> front 9 --> experts 9 --> sum 9 --> to layer 11
```

So this needs the order layer by layer. At a layer's end there is no next front, and die 0 waits (about
14 ms a layer). A generated token has no next unit; a verify step cut into two was slower, as each half
reads all the dense weights again (steps 70, 94).

**The shared expert** (`SharedAway`, step 372): in a layer of 16 units or more the other dies run it, each a third of a unit's
tokens behind its routed experts. Its weights (36 MB a layer) come to each die with the layer's loads, into one of
two places; die 0 keeps its own for all layers and uses them in shorter prompts, in the upper layers and in generation.

What a token carries from one layer to the next waits in pinned host memory (`LayerCarry`),
copied to die 0 before a unit's front and back after its back:
- the residual stream and the next block's pre-mix (82 KB per token);
- the selection an index-source layer made, for the layers that attend through it;
- the candidate blocks (past 16,384 tokens).

The stream, the pre-mix and the selection on its way in travel on a stream of their own
(`LayerCarry::st`, step 224), beside the compute: a unit's rows land in a stage on the device
while the unit before it in the same buffer slot computes, and the front takes them with a
device copy; a back leaves its result in an out stage the same way. Events order the two
streams per slot, and the host waits for both at a layer's end. Any copy from host memory
left on the main stream between a unit's kernels holds it about 3 ms, whatever its size.

Differences from the chunk path:
- the engram rows are fetched per unit at the two engram layers, ahead: when a unit's front is issued the host
  reads the next two units' rows, and they are copied on the engram stream (step 369; their gate: one launch for
  the unit's tokens, step 349);
- the draft's rings are seeded once, from the last chunk;
- the cache takes one step for the whole prompt (with the loads it also swaps between the
  layers: below);
- a stop is looked at between two layers, and a stopped prompt returns to where it began
  (nothing of it is kept);
- with `--log-routing`, or a chunk shorter than the draft's window, the chunk path runs.

By itself this is 1-3% slower (measured in step 215, with the
copies on the main stream; step 224 changed nothing here).

## With the experts loaded (`--prefill-load`, steps 216, 219, 230-232)

The layer-by-layer path, and no expert runs on the CPU or on die 0: before a layer runs, its
experts that no die holds, and those die 0 holds, are loaded onto dies 1-3 (`load_begin` ..
`load_end`). Die 0 does the dense work alone. (`DS_PREFILL_HOME_EXPERTS=1`: die 0 runs its
own experts, as in step 216.)
Die 0 launches no experts' kernels for a layer none of whose experts it holds
(step 359: the launch on empty lists was 0.5-0.7% of a long prompt in runs in turn; step 346
had found nothing in single runs). In a trace die 0's expert row keeps a span per unit, with
0 pairs.

- The prompt borrows 768 slots: the placement's lowest-ranked experts on dies 1-3. They leave
  the table the dispatch reads.
- Between two layers, when nothing is in flight: the last layer's loaded experts leave the
  table (die 0's point at die 0 again) and free their slots; the host waits for this layer's loads; they enter the table; the
  next layer's loads start, and run while this layer computes.
- A layer's loads are shared out over dies 1-3 by time (step 361): each goes to the die that would
  be done with it first, of those with a free slot. A load costs 1 on die 1, which has its card's
  bus link to itself, and more on dies 2 and 3, which share one: 1.5 for the cache's direct
  loads, 1.15 for the others, which the CPU copies first (`Runtime::load_cost`; constants, so
  that an expert's place does not change from run to run). About 111 / 74 / 74 of 260 with the
  cache. The slots allow it but where two layers fill all 768 (with the cache, in layers
  1, 3 and 5; no layer waits there). The prompt's line "# prompt loads:" has the slots by die.
- At the end, or at a stop, the 768 borrowed experts are loaded back (with the cache: below).
- Step 347: a layer above the last kv source (layer 20) runs the prompt's last tokens only,
  from T - D - 128 (40 - L) on (`Runtime::prompt_first_token`). D is what something other
  than the next token's attention reads at the prompt's end (`prompt_margin`, step 352): 0
  with neither the draft nor the cache, 128 with the draft (its rings' positions), with the
  cache the units it counts (256 with the defaults). A
  token far from the end leaves nothing in those layers that is read after the prompt: the
  compressed KV is layer 20's, and a layer's window reaches 127 tokens back. The logits and the
  reply are the same bytes. `DS_PREFILL_ALL_LAYERS=1`: every token in every layer.
- Step 362: layer 20 itself runs the units before its own T - D - 128 x 20 through the
  compressor alone (`Runtime::unit_compress`): the hyper-connection's mix and norm of the
  layer's input, the compressor's projections, the compressed KV and the index keys. No
  attention, no indexer, no experts, and nothing written back to the carry.
- Step 393: the last layer (39) runs no expert and loads none, on the chunk path too. The prompt's last
  token runs alone (`decode`), so nobody reads what the layer gives for the tokens before it. Read of them are
  the window KV and the layer's input (the draft's hidden), and by the cache the router's picks
  (`Runtime::LayerPart`): without a cache, or for the units it does not count, a unit computes its window KV
  only; for the units it counts, the attention and the router as well.

Per prompt about 10,600 loads (none for the last layer, step 393) and 768 on the way back, 213 GB over the bus, whatever the length.
The host waits 2.9-3.3 s for them in all at 30,504 and at 6,106 tokens, 1.2 with the cache (step 361's traces), nearly all of it in the
layers above 20, which run few tokens (0.3 s before step 347); at 2,000
tokens 5.7-5.8 s of 13.3 without the cache: a faster prompt of that length waits for the bus. The way back
takes under 1 s; with the cache the host does not wait for it (step 354: the pairs enter the
table as their loads finish, in the reply's first tokens; `DS_REFILL_WAIT=1`: it waits). A short prompt waits for the bus: with the cache, the draft and speculation
(step 232) the loads are a floor of 11.2 s (87 tokens: 11.2 s against 1.5 chunk by chunk),
and the two paths cross at about 720 tokens. So with `--prefill-load` a prompt of fewer than
700 tokens runs chunk by chunk (`--prefill-load-min N`; 0: every prompt loads;
`DS_PREFILL_LOAD=1` has no least length). The count is of the tokens the prompt runs: on
the server, the new ones after what the context keeps.

By length, before step 347 (since then: the status in README.md; at 30,504 tokens the skip is 1.82 times every layer in the same session, 94.9 s against 173.4): 134 t/s at 1,989 tokens, 203 at 6,106,
176 at 30,504, against 70, 84 and 77 chunk by chunk.

By the GPU clock (step 233; everything else here is at sclk 6): 170 / 203 / 205 t/s at sclk
2 / 6 / 8 at 6,106 tokens; 1,989 tokens with the cache 145 / 162 / 163, without it 130-134
at any level.

One stream per die for the experts, and no second one: a second stream on a die slows the
loads to it (step 219; the reason is not known).

With the adaptive cache (`--cache-loads`, steps 230-231):
- The cache's 768 least used experts lend the slots; at the end the slots get the experts
  the prompt's last 256 tokens used most, and the cache counts those tokens only.
- Between two layers the cache keeps the experts of the last layer that it wants where the prompt
  loaded them and gives slots of its own for them (step 373); then it starts its swaps among the
  layers done (they are not read again in the prompt), at up to `--cache-loads` per second.
- The prompt's loads go through the cache's loader (one stream per die, the direct path from
  the registered mapping) and are served before the swaps.
- With the draft and speculation, before step 347 (since then: the status in README.md): 201.6 t/s at 6,106 tokens and 162 at 1,989 (chunk by chunk
  111 and 70); generation after it 38.9 against 39.8 t/s over 300 tokens, and 32.5 against
  34.1 (at 1,989 tokens the swaps get little time in the prompt).

## Where the time goes now

`--prefill-load`, per prompt token (step 363's traces, from before step 372 moved the shared expert off die 0;
`results/prefill/1222-fp8-ahead/`, one run each from a cool start; a layer from 20 up runs only the
prompt's last tokens in full, so its time is spread over all of them):

| | 6,106 tokens | 30,504 tokens |
|---|---|---|
| wall (traced) | 2.24 ms | 1.87 ms |
| die 0's own work | 2.11 | 1.85 |
| die 0 waiting for the other dies' experts | 0.09 | 0.02 |
| the host waiting for loads between layers | 0.54 | 0.10 |
| dies 1-3 busy with experts | 48-53% of the time | 46-51% |

- (Before step 372, which took the shared expert off die 0 in the layers of 16 units or more: a unit from 20.3 ms to 18.1.)
- Die 0's work at 30,504 tokens: the attention output 0.39, the attention core 0.45, the
  query 0.21, the shared expert 0.18, the stream mixing 0.19, the indexer 0.11, the router
  0.09, the engram layers 0.08, the compressor 0.05. At 6,106: 0.47, 0.52, 0.25, 0.22, 0.24,
  0.06, 0.12, 0.08, 0.05. The indexer grows with the length. (Step 369 took 0.03 of the stream mixing at 30,504,
  the engram rows' copy that was counted there.)
- Die 0's own work sets the pace of every layer below 20: since step 358 the other dies'
  experts take less than half of a layer's time, and die 0 waits for them 0.6 s of a
  30,504-token prompt (5.2 s before step 357, 2.5 before step 358): about 14 ms in every layer,
  layer 0 too.
- A unit of 256 tokens: die 0's cycle is 23 ms in a reader layer (step 357's traces); a die's
  experts about 11 ms since step 358 (an expert's weights decoded once for its tokens of the
  unit; 17.5 ms before), and the rows are in die 0 2.0-2.4 ms after the last die ends (step 351).
- Every token in every layer, before step 347 (step 229's traces, `results/trace/prefill-228/`):
  5.16 ms at 6,106 tokens, die 0's own work 4.43, its wait for the dies 0.61.
- The size of a unit hardly matters: 32 tokens instead of 256 is 5% slower (step 220).

On the chunk path the CPU's experts set the pace (step 211; [timing.md](timing.md), "Prompt").

## Looking at it

- `--profile`: one line per chunk, or one for the prompt layer by layer, with die 0's groups.
- `--trace FILE` and `scripts/trace_prefill.py FILE`: per chunk or per layer, the host, die 0,
  the dies and the loads. A "prompt layer N" span names the tokens the layer ran in full
  ("prompt layer 35: 768 tokens"); a kv source that also ran earlier tokens through its
  compressor alone adds them ("prompt layer 20: 2560 tokens (+3545 compressor)"), and the
  span's arguments give the prompt's length ("prompt tokens"). The reader's per-layer t/s uses
  the layer's own count; the totals at the end are per token of the prompt. Traces stored
  before this change name the prompt's length in every layer, so their upper layers' t/s reads
  too high (the reader cannot know better). Stored traces: `results/trace/prefill/` (chunk by chunk),
  `results/trace/prefill-356/` (step 356's, the newest kept whole; of the steps since, the reader's tables: `results/prefill/1220-expert-tokens/`, `1221-expert-groups/`, `1221-home-idle/`, `1221-attn-core/`; step 228's: `prefill-228/`; step 219's: `prefill-home/`; step 217's: `prefill-load/`).
- Slow loads: the same script gives each die's mean and median time per load, and the loads over 10 times
  the median. One to three a die at the prompt's start are usual. Many of them, or a mean far over the median, mean that
  something shares a copy engine or a hardware queue with the loads. The rule: a copy that waits long (a unit's
  input, issued a front ahead) must not be on the engine of one that should not wait. HIP
  gives the engines out by the order of the streams' first copies, so a new stream, or a copy added at the start, can
  change it (`setup_shared_away` in `src/rt_prefill_load.cpp`; step 372; a program that shows it: issue 216).
- A trace of a prompt shows what depends on what. Click a block: an arrow comes
  from each block it waited for, and one goes to each block that waited for it. Blocks that are
  only next to each other in time have none. The block's arguments say how long before its start
  each input was ready ("ready us before the start"), and which was the last ("held by"): an
  input that was ready 10 ms before did not hold the block, arrow or not. Two inputs have no
  arrow: "own stream" (the block before it on the same row: a stream runs in order, whether or
  not the second needs the first) and "issued by the host". `scripts/trace_prefill.py` ends with
  the shares of each. The arrows: die 0's dispatch -> a die's experts -> (their
  rows to the host) -> the rows into die 0 (the gather stream's row) -> the sum; and the two
  buffers that a unit leaves to the next one. With the loads: "submit the loads of layer L" ->
  the first of them on each die, and each die's last one -> "prompt layer L" (a layer waits for
  all of its loads; a die serves its own in order, so the last stands for them). Not there yet:
  the units' own copies (`LayerCarry`), the CPU's experts and generation. Two dies' times agree
  to some tens of microseconds, no better.
- `DS_IDX_CHECK=1`, `DS_CMP_CHECK=1`: the unit's indexer and compressor against the per-token
  kernels ([testing.md](testing.md)).
- `DS_PREFILL_LAYERS=1` / `DS_PREFILL_LOAD=1` in the environment turn the paths on for any
  command, e.g. `scripts/check.py default` ([testing.md](testing.md)).

## Open

- Die 0's wait for the other dies is gone (0.6 s of a 30,504-token prompt after steps 357 and
  358, about 14 ms a layer). The other three dies
  are busy about half of the time (the table above): part of die 0's dense work can run on them. The shared expert does since step 372, which used up
  the slack inside a unit (1.6 ms left of 6). The largest left: the units of a layer in turn on two dies, a layer's dense
  weights loaded there as its experts are; whether a layer's units depend on each other only
  through state that is made from the layer's input is to be checked first.
- The fp8 kernel of step 363 waits less for memory, but by its count of instructions the
  arithmetic is still under two thirds of its time.
- Heat: a 30,504-token prompt ends with die 0 at about 90 C (limit 100). Two such prompts in a row, or
  a longer one, can lower its clock (step 363); not logged at 60,000 tokens.
- The engram layers (1 and 14): 9.6 ms of die 0 per unit for the projection of
  a token's 24 rows (25,600 x 6,144 weights, as many as the rest of a layer's dense part).
- The loads of the layers above 20, which run only the prompt's last tokens: 38% of the experts loaded for
  layers 22 to 39 are never used. Load the likely part by the placement's order, a smaller
  share the higher the layer, and leave the rest to the CPU: by a model (step 364) about 1.8 s
  at 6,106 tokens and 1.5 at 30,504 without the cache, 0.3 with it on huge pages. The path can
  already run an expert on the CPU (`--prefill-layers` does), so the change is in which loads a layer
  submits. To model first: a prompt of 1,000 to 3,000 tokens, where every layer waits for its loads.
- The same wait from the other side: loads that run further ahead than one layer, so that the lower layers,
  where the loaders are idle, bank loads for the upper ones. The slots for it: those of the layers the prompt has
  finished, whose own experts it does not need again (about 110 a layer on GPUs 1-3). By a model (step 368) 768 of
  them save 0.8-0.9 s with the plain settings and 0.6 at 30,504 tokens with the cache on huge pages, nearly
  the whole wait there. Only with the cache, whose loads after a prompt run beside the reply: a prompt that waits for
  its experts to come back loses what it gained. Memory left free is too little (72 slots, 0.1 s). To find
  out first: what a reply loses while twice as many slots are being filled; and 1,000 to 6,000
  tokens with the cache, which no trace here covers. It and the item above take from the same wait, so their gains do not add up.
- The indexer at a long context: about 3.3 s of a 30,504-token prompt, 0.86 s in each of layers
  2, 8 and 14 (layer 20's 1.50 s went with step 362, which runs only its last tokens' queries).
  The scores were about 0.2 s of a layer after step 389, and step 396 made their kernel 1.5 times faster (59% of a die's nominal rate); the rest, about 0.5 s a layer, is the queries' projections, the top-k and a launch of each
  kernel per 32 queries. What is left in the scores is not to compute most of them (a
  threshold while scoring, with the exact repair), or keys of fewer bytes.
- Where the loads' wait is (2.9-3.3 s of a prompt from 6,000 tokens up with the plain settings, 1.2 with the cache,
  step 361; the way back takes 0.9 more without it): 0.3 s before layer 0; the layers from
  about 28 up, which compute in 0.1-0.3 s where their 285 loads take 0.36; the 768 borrowed
  experts back before the first token. The loads run one layer ahead, because 768 slots hold
  two layers; more slots are the item above on loads further ahead than one layer. With the cache the way back runs beside
  generation (step 354); to try: the same without a cache. Whatever shortens the upper layers' compute turns into this wait until then: step
  352 took 1.1 s of compute from a 6,106-token prompt and the prompt gained 0.14 s.
  With the cache on, its own loads between the layers are not part of this wait (step 353).
- What is on the dies when generation starts: the bus time the skipped layers leave could
  load for generation (it starts cold after a long prompt).
- The direct loads for the plain loop's prompt (15% at 1,989 tokens with the cache, step 231; the registration at startup is the cost).
- The attention core's scores: 12.7 of the core's 23 us a token at 640 keys, bound by the reads of the keys and not by the arithmetic (step 360: a block that reads a token's keys for 8 heads only is slower). (The query's second matrix: measured in step 229, nothing to take.)
- The loads at about 2,000 tokens: the host waits 5.7-5.8 s of 13.3 for them without the cache (step 361).
  Most of a load there is the CPU's copy into the pinned buffer, 2.4 ms of 3.0-3.5, and its speed
  moves the prompt by 2.5% either way; with direct loads by 0.4% (step 371).
- About half of a unit's attention output on the other dies: 5.6% less per unit in a benchmark, at best 2.3 s of a 30,507-token prompt,
  and the experts' loads would take part of that (step 378; not built; low priority, after faster experts and loads:
  [issue 249](https://github.com/okuvshynov/llama-sandbox/issues/249)).
- Why a small copy from host memory holds the main stream 3 ms (step 224).
