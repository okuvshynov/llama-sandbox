# How the prompt is processed (2027-01-01, step 410)

A short description of the code as it is. The measurements and the reasons are in
[steps.md](steps.md) (steps 37-45 for the chunk path, 211-233 and 346-410 for the rest); what is open is
in [issue 274](https://github.com/okuvshynov/llama-sandbox/issues/274) (the loads), [issue 288](https://github.com/okuvshynov/llama-sandbox/issues/288) and [issue 249](https://github.com/okuvshynov/llama-sandbox/issues/249) (die 0's work).

## The task

A prompt of T tokens: T - 1 of them only have to leave the sequence's state behind (per layer:
the attention's window, the compressor's state, the compressed caches). The last one goes
through the generation path and gives the first logits. `Runtime::prefill` (`src/rt_prefill.cpp`) does
the first part in one of three ways and always ends with `decode(last token)`.

The model: 40 layers, each with attention and 384 routed experts of which a token uses 6. (The words for
the layers' attention, kv source, compressor, indexer, reader, candidate blocks, and the pre-mix: [start-here.md](start-here.md), "The model, in its own words".) Die 0
does the dense work of every layer (attention, router, shared expert). The routed experts run
where they are: on a die that holds them (6,484 of the 15,360 with `placements/study30.txt` alone, 6,060 with the draft and the split head) or
on the CPU.

| | option | what limits it |
|---|---|---|
| chunk by chunk | (default) | the CPU's experts |
| layer by layer | `--prefill-layers` | the same; a step towards the next |
| layer by layer, experts loaded (a prompt of 700 tokens or more) | `--prefill-load` | at 2,000 tokens the loads; from 6,000 die 0's dense work |

The three give the same bytes. Their speeds are in the status in [README.md](../README.md); layer by layer without the loads is
1-3% slower than chunk by chunk (step 215).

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
unit of 256 tokens).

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

## With the experts loaded (`--prefill-load`, steps 216, 219, 230-232)

The layer-by-layer path, and no expert runs on the CPU or on die 0: before a layer runs, its
experts that no die holds, and those die 0 holds, are loaded onto dies 1-3 (`load_begin` ..
`load_end`). Die 0 does the dense work alone.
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

Per prompt about 10,600 loads (none for the last layer) and 768 on the way back, 213-215 GB over the bus, whatever the length.
How long the host waits for them: "Where the time goes now". The way back takes 0.9 s; with the cache the host does not wait
for it (step 354: the pairs enter the table as their loads finish, in the reply's first tokens).

A short prompt waits for the bus: the loads are a floor of about 9 s with the fastest settings (step 410), where 422 tokens chunk by
chunk take 2.8. So with `--prefill-load` a prompt of fewer than
700 tokens runs chunk by chunk (`--prefill-load-min N`; 0: every prompt loads;
`DS_PREFILL_LOAD=1` has no least length). The count is of the tokens the prompt runs: on
the server, the new ones after what the context keeps.

One stream per die for the experts, and no second one: a second stream on a die slows the
loads to it (step 219; the reason is not known).

With the adaptive cache (`--cache-loads`, steps 230-231):
- The cache's 768 least used experts lend the slots; at the end the slots get the experts
  the prompt's last 256 tokens used most, and the cache counts those tokens only. In a conversation it goes by the replies before
  and counts no token of the prompt ([experts.md](experts.md), "A conversation's next prompt").
- Between two layers the cache keeps the experts of the last layer that it wants where the prompt
  loaded them and gives slots of its own for them (step 373); then it starts its swaps among the
  layers done (they are not read again in the prompt), at up to `--cache-loads` per second.
- The prompt's loads go through the cache's loader (one stream per die, the direct path from
  the registered mapping) and are served before the swaps.

## Where the time goes now

Step 410's traces (`results/prefill/0101-traces/`, one run each), seconds. "Plain" is `--prefill-load` with the placement, "fastest"
`scripts/fastest.sh`:

| | 1,989 tokens: plain | fastest | 6,106: plain | fastest | 30,504: plain | fastest |
|---|---|---|---|---|---|---|
| the prompt (traced) | 13.0 | 9.6 | 15.9 | 13.9 | 49.6 | 48.1 |
| the layers running | 5.3 | 5.6 | 11.2 | 11.8 | 44.7 | 45.8 |
| of it die 0's own work | 4.6 | 4.9 | 9.8 | 10.3 | 41.9 | 42.2 |
| of it die 0 waiting for the other dies | 0.6 | 0.6 | 1.1 | 1.2 | 2.4 | 3.1 |
| the host waiting for loads between layers | 6.6 | 3.7 | 3.5 | 1.7 | 3.3 | 1.5 |
| dies 1-3 busy with experts, of the layers' time | 52-60% | 52-60% | 61-68% | 60-68% | 64-71% | 62-72% |

- **At 30,504 tokens die 0's own work is 88% of the prompt** with the fastest settings, at 6,106 74%. ms per token at 30,504: the attention core 0.43,
  the attention output 0.37, the query 0.20, the stream mixing 0.07, the engram layers 0.07, the indexer 0.06, the
  router 0.04, the compressor 0.02, the rest 0.12. The indexer grows with the length.
- **By layer at 30,504:** 1.9-2.2 s in most layers below 20, 2.5 in 2 and 8 (a compressor and an indexer), 2.4 in layer 1 (engram) and 3.6 in 14 (both).
  Layer 20 takes 0.6 s and the 19 above it 2.7 together: they run only the prompt's last tokens.
- **A unit of 256 tokens** is about 15 ms of die 0 in a layer below 20, and 9 to 15 of another die's.
- **At 1,989 tokens the loads set the pace:** with the fastest settings dies 2 and 3 load from the first moment to the last. Every
  layer up to 38 but one waits for its loads.
- **In longer prompts the host waits** 0.3 s before layer 0, and in the upper layers, which compute in less time than their
  loads take: from about layer 22 up, 2.9 s with the plain settings and 1.1 with the cache, whose loads are faster (1.9-3.0 ms each against
  3.0-3.6: no copy by the CPU).
- The size of a unit hardly matters: 32 tokens instead of 256 is 5% slower (step 220).

On the chunk path the CPU's experts set the pace: 13.8 ms of CPU work per token beside 7.6 ms of die 0's, which overlap (step 211, 1,989 tokens, plain loop).

## Looking at it

- `--profile`: one line per chunk, or one for the prompt layer by layer, with die 0's groups.
- `--trace FILE` and `scripts/trace_prefill.py FILE`: per chunk or per layer, the host, die 0,
  the dies and the loads. A "prompt layer N" span names the tokens the layer ran in full
  ("prompt layer 35: 768 tokens"); a kv source that also ran earlier tokens through its
  compressor alone adds them ("prompt layer 20: 2560 tokens (+3545 compressor)"), and the
  span's arguments give the prompt's length ("prompt tokens"). The reader's per-layer t/s uses
  the layer's own count; the totals at the end are per token of the prompt. The prompt's last token is the span
  `decode (the prompt's last token)` after them. Stored traces: `results/prefill/1230-traces/` (with the loads, the fastest
  settings) and `results/trace/prefill/` (chunk by chunk). Older ones with the loads are in `results/trace/prefill-*`; they name the prompt's
  length in every layer, so their upper layers' t/s reads too high.
- Slow loads: the same script gives each die's mean and median time per load, and the loads over 10 times
  the median. One to three a die at the prompt's start are usual. Many of them, or a mean far over the median, mean that
  something shares a copy engine or a hardware queue with the loads. The rule: a copy that waits long (a unit's
  input, issued a front ahead) must not be on the engine of one that should not wait. HIP
  gives the engines out by the order of the streams' first copies, so a new stream, or a copy added at the start, can
  change it (`setup_shared_away` in `src/rt_prefill_load.cpp`; step 372; [frozen/copy-engine.md](frozen/copy-engine.md)).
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

## What holds it back

- **Die 0's own work** in a long prompt. The other dies have 2 to 8 ms of a unit's 16 left, so moving more of it to them gains little: the
  attention's output shared out was 5.6% less per unit in a benchmark (step 378). [issue 288](https://github.com/okuvshynov/llama-sandbox/issues/288), [issue 249](https://github.com/okuvshynov/llama-sandbox/issues/249).
- **The loads**, of a prompt of 700 to 4,000 tokens above all: whole layers are loaded, whatever the prompt uses of them.
  They run one layer ahead, because 768 slots hold two layers, and whatever shortens the upper layers' compute turns into a wait for
  loads: step 352 took 1.1 s of compute from a 6,106-token prompt and the prompt gained 0.14 s. [issue 274](https://github.com/okuvshynov/llama-sandbox/issues/274).
- **Heat.** A 30,504-token prompt ends with die 0 at about 90 C (limit 100). Two such prompts in a row, or a longer one,
  can lower its clock (steps 363, 390).
