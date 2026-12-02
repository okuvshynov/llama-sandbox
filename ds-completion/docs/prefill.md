# How the prompt is processed (2026-12-02, step 227)

A short description of the code as it is. The measurements and the reasons are in
[steps.md](steps.md) (steps 37-45 for the chunk path, 211-227 for the rest); what is planned is
in [plan.md](plan.md), item 37.

## The task

A prompt of T tokens: T - 1 of them only have to leave the sequence's state behind (per layer:
the attention's window, the compressor's state, the compressed caches). The last one goes
through the generation path and gives the first logits. `Runtime::prefill` (`src/rt.cpp`) does
the first part in one of three ways and always ends with `decode(last token)`.

The model: 40 layers, each with attention and 384 routed experts of which a token uses 6. Die 0
does the dense work of every layer (attention, router, shared expert). The routed experts run
where they are: on a die that holds them (6,523 of the 15,360 with `placements/study30.txt`) or
on the CPU.

| | option | 1,989 tokens, `--canon` / fast | what limits it |
|---|---|---|---|
| chunk by chunk | (default) | 69 / 94-99 t/s | the CPU's experts |
| layer by layer | `--prefill-layers` | 67 / 89 | the same; a step towards the next |
| layer by layer, experts loaded | `--prefill-load` | 132 / about the same (129 in step 222, not rerun) | at this length the loads; from 6,000 tokens die 0's dense work |

With `--canon` the three give the same bytes. Plain generation is 22 t/s.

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

The fp8 matrices take a unit's tokens in one launch each (`fp8_gemm`; since step 226 the
matrices with 64-lane rows on step 104's layout, tiles of 8 inputs). Within a front the attention's core runs up to 64 tokens per launch (step 227; 8 before, and in generation) and the indexer 32 queries per
launch (step 221; a query reads only the keys of its own position); the compressor does the
groups that lie inside the unit in one launch per kernel (step 222), and token by token the
few tokens that complete a group begun before it.

With `--canon` a die's rows are copied back when the host knows their number, in the back;
the next unit's experts are queued on that die after this copy, not in front of it (step 219).

After a chunk: the cache takes a step, the draft's rings are seeded from the chunk's hiddens,
and a stop (`prefill_stop`, a cancelled request) is looked at. A stopped prompt keeps its
finished chunks.

## Layer by layer (`--prefill-layers`, step 215)

`prefill_layers`: every token through layer L, then every token through layer L + 1.

Within a layer it is the same machinery. The prompt is cut into chunks (a short one first, so
the last is whole), each chunk into two halves; these units take the two buffer regions in
turn and run as `front(u0) front(u1) back(u0) front(u2) back(u1) ...`. A layer's own state sees
the tokens in order, as before.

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
(`DS_CARRY_MAIN=1`: the copies on the main stream, as before.)

Differences from the chunk path:
- the engram rows are fetched per unit at the two engram layers;
- the draft's rings are seeded once, from the last chunk;
- the cache takes one step for the whole prompt;
- a stop is looked at between two layers, and a stopped prompt returns to where it began
  (nothing of it is kept);
- with `--log-routing`, or a chunk shorter than the draft's window, the chunk path runs.

By itself this is 1-3% slower with `--canon` and 4-10% fast (measured in step 215, with the
copies on the main stream; step 224 changed nothing here with `--canon`, fast not rerun).

## With the experts loaded (`--prefill-load`, steps 216 and 219)

The layer-by-layer path, and no expert runs on the CPU or on die 0: before a layer runs, its
experts that no die holds, and those die 0 holds, are loaded onto dies 1-3 (`load_begin` ..
`load_end`). Die 0 does the dense work alone. (`DS_PREFILL_HOME_EXPERTS=1`: die 0 runs its
own experts, as in step 216.)

- The prompt borrows 768 slots: the placement's lowest-ranked experts on dies 1-3. They leave
  the table the dispatch reads.
- Between two layers, when nothing is in flight: the last layer's loaded experts leave the
  table (die 0's point at die 0 again) and free their slots; the host waits for this layer's loads; they enter the table; the
  next layer's loads start, and run while this layer computes.
- At the end, or at a stop, the 768 borrowed experts are loaded back.

Per prompt 10,833 loads, 218 GB over the bus, whatever the length. At 6,000 tokens and more
the host waits 0.3 s for them in all; at 2,000 tokens 3.5 s of 15 (1.0 before step 224, 1.7
before step 226, 2.8 before step 227): a faster prompt of that length waits for the bus. The way back
takes under 1 s. A short prompt waits for the bus: 364 tokens take 14.5 s against 4.8 chunk
by chunk; the two cross near 1,000 tokens (not measured in between).

By length, `--canon` (fast is 2% faster at 6,106): 132 t/s at 1,989 tokens, 195 at 6,106,
168 at 30,504, against 70, 84 and 77 chunk by chunk.

One stream per die for the experts, and no second one: a second stream on a die slows the
loads to it (step 219; the reason is not known).

Not with the adaptive cache (`--cache-loads`): the prompt then runs as `--prefill-layers`.

## Where the time goes now

`--prefill-load`, 1,989 tokens, `--canon` (step 219's trace): 8.1 ms per token; fast is the
same within 0.1.
- Die 0's own work 7.1 ms: the attention's core 1.9, the attention's output 1.35, the indexer
  0.93, the stream's mixing and copies 0.80, the shared expert 0.60, the compressor 0.48, the
  queries 0.47, the rest 0.5.
- Die 0 waiting for the other dies' experts 0.8 ms (0.6 fast).
- Dies 1-3 are busy with experts 39-42% of the time, and with loads 65-82% of it.
- The eight index-source layers take 0.53-0.71 s against 0.35 for the others: the indexer and
  the compressor work token by token there.

Since steps 221-222 the indexer is 0.41 ms per token instead of 1.17 and the compressor 0.28
instead of 0.41; the trace figures above are from before them.

By kind at 6,106 tokens now (step 227; 5.13 ms per token): the batched fp8 matrix products
1.7 ms (2.5 before step 226), the attention core 1.5 (2.1 before step 227), the other kernels
0.9, waiting for the dies' experts 0.6, what is left of the stream's copies 0.1 (they were 0.5 on the main stream,
step 223), between layers and the rest 0.3. The size of a unit hardly matters: 32 tokens
instead of 256 is 5% slower (step 220).

On the chunk path the CPU's experts are 87-96% of a chunk's time in both numerics (step 211).

## Looking at it

- `--profile`: one line per chunk, or one for the prompt layer by layer, with die 0's groups.
- `--trace FILE` and `scripts/trace_prefill.py FILE`: per chunk or per layer, the host, die 0,
  the dies and the loads. Stored traces: `results/trace/prefill/` (chunk by chunk),
  `results/trace/prefill-home/` (this state; step 217's: `results/trace/prefill-load/`).
- `DS_IDX_CHECK=1`, `DS_CMP_CHECK=1`: the unit's indexer and compressor against the per-token
  kernels ([testing.md](testing.md)).
- `DS_PREFILL_LAYERS=1` / `DS_PREFILL_LOAD=1` in the environment turn the paths on for any
  command, e.g. `scripts/check.py default` ([testing.md](testing.md)).

## Open

- `--prefill-load` with the adaptive cache, which is how the product usually runs.
- A prompt length below which the chunk path runs.
- The dense work off die 0: it is the limit now, 7.1 of the 8.1 ms per token.
- The attention core's weighted sum, and one launch per unit. The query's second matrix (8-lane rows).
- The wait for the dies' experts (0.6 ms per token).
- The loads at about 2,000 tokens: the host waits 3.5 s of 15.0 for them.
- Why a small copy from host memory holds the main stream 3 ms (step 224).
