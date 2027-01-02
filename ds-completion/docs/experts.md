# Where the experts are, and how they move

A description of the code as it is (2026-12-30), for the fastest settings
(`scripts/fastest.sh`: a placement, the adaptive cache with `--cache-wait`, the draft and
speculation, `--prefill-load`) and one request: a long prompt, then generated tokens.
The reasons and the measurements are in [steps.md](steps.md); the prompt's path as a whole is
[prefill.md](prefill.md); what registering memory costs is
[frozen/registration.md](frozen/registration.md).

## The pieces

A layer has 384 routed experts and a token uses 6 of them. A **pair** is one layer's expert:
40 x 384 = 15,360 pairs, 18.8 MB each (its gate, up and down matrices in 4-bit codes). All of
them are in the model's files in host memory; about 6,000 fit on the four dies beside the
draft.

| piece | what it is | where |
|---|---|---|
| a **slot** | room for one pair on a die, in the layout the expert kernel reads | `ExpertPool`, `src/expert_pool.*` |
| a die's **pool** | its slots: as many as fit in the die's free memory at startup, less 0.75 GB (`--reserve-gb`) | `pool_slots_that_fit` |
| the **table** | per pair: the die and slot that hold it, or "on the CPU". The dispatch kernel reads the device copy and splits each token's 6 experts by it | `h_table`, `d_table`, `upload_table` |
| the **placement** | a file that ranks the pairs by their use (`study30.txt`: over 30 study prompts); it decides what the dies hold at startup | `placements/study30.txt`, `place_experts` |
| a **loader** | one thread and one stream per die: copies a pair's three matrices from host memory to the die and unpacks them into a slot | `ExpertLoader`, `src/expert_loader.*` |
| the **cache** | counts each pair's use over the last 256 tokens (after a long prompt in a conversation: of its replies, "A conversation's next prompt" below) and swaps pairs between the CPU and dies 1-3 | `ExpertCache`, `src/expert_cache.*` |
| the **prompt's loads** | for a long prompt: every pair of the layer in work on dies 1-3, in borrowed slots | `src/rt_prefill_load.cpp` |

Die 0 (the home die) does every layer's dense work, so its pool is smaller, and it also holds
the draft's own experts. A pair that is on no die runs on the CPU. The output
does not depend on where a pair runs, so every move below changes speed only.

**One rule orders every move** (`src/expert_cache.h`, "Table protocol"): the table changes only
when no kernel reads a pool: between two forwards in generation, between two layers in a prompt
that runs layer by layer. A pair leaves the table before its slot is
written, and enters it only after its copy and unpack are done. So a kernel never reads a slot
that is being written, and for the time of a load the pair that left runs on the CPU.

## A request, in order

```
 startup          the prompt, layer by layer                          generation
 ───────          ──────────────────────────                          ──────────
 dies filled      768 slots borrowed on dies 1-3                      every 8 tokens:
 by the           per layer L:                                          most used pairs on the
 placement          L-1's loaded pairs leave the table, slots free      CPU swap with the least
 (6 s)              wait for L's loads; they enter the table            used on dies 1-3,
                    L+1's loads start, run while L computes             up to 800 loads a second
 the expert         the cache keeps pairs of L-1 where they are,
                    and swaps pairs of the layers done
 tensors          end: the 768 slots get the pairs the prompt's
 registered         last 256 tokens used most
 (--cache-wait)
```

### 1. Startup

1. **The pools are sized.** After the dense weights, the buffers and each die's quarter of the
   output head (`--split-head`) are on the dies, the free memory of each is measured and its pool gets the slots that
   fit: 1,743 on each of dies 1-3 and 1,215 on die 0, 384 of them the draft's (step 398's run). The dies are full from here on:
   nothing below allocates.
2. **The placement fills them** (`place_experts`). The file's pairs, most used first, each to
   a die: a layer's pairs go to the dies in turn, so that one layer's work is spread over all
   four. 6,060 pairs, 39.5% of all (831 on die 0), loaded in about 6 s by four threads through pinned
   memory.
3. **The table is written** from the placement and uploaded.
4. **The expert tensors are registered** with the GPUs (289 GB of host memory, read-only), on
   a background thread of the cache's loader. A registered page can be read by the die's copy
   engine itself (the *direct* path: about 1 ms of CPU a load, no copy on the host); before
   that a load goes through a pinned buffer (the *pinned* path). `--cache-wait` holds the
   start until the registration is done: half a minute with the model on huge pages, half a
   minute to five from the page cache ("The start" in README's status). The cache starts no swap before it.

### 2. The prompt (`--prefill-load`, 700 tokens or more)

The prompt runs layer by layer: every token through layer 0, then through layer 1. Which of its 384
pairs a layer uses is known only when its router has run, so for the time it runs they are all on dies 1-3,
and die 0 does the dense work alone: for a layer none of whose pairs it holds it launches
no expert kernel (step 359).

1. **Slots are borrowed** (`load_begin`). The cache lends 768 slots on dies 1-3: those of its
   least used pairs (`ExpertCache::lend`). These pairs leave the table. (Without a cache: the
   placement's lowest-ranked pairs on dies 1-3.) 768 is two layers' worth.
2. **Per layer L**, between two layers, when nothing is in flight on a die (`prefill_layers`):
   - the cache keeps the pairs of L-1 it wants where the prompt loaded them (`load_adopt`, step
     373): one used more in the window than the cache's least used pair of the layers done, on the
     same die, changes places with it. That pair leaves the table and its slot becomes the borrowed one; no
     bytes move;
   - layer L-1's other loaded pairs leave the table and their slots are free again; die 0's own
     pairs of L-1 point at die 0 again;
   - the cache publishes its finished swaps and starts new ones among the layers already
     done, which the prompt does not read again (`step_layer`);
   - the host waits until layer L's loads are done (`load_wait`), and they enter the table;
   - layer L+1's loads are submitted (`load_submit`): every pair of L+1 that is not on dies
     1-3, die 0's included, all 384 in layers 0 to 4 and 220 to 315 after them, to free slots,
     each to the die that would be done with it first (step 361). They run while layer L computes.
3. **The loads share the loaders** with the cache's swaps: one queue per die, the prompt's
   loads first (`urgent`).
4. **At the end** (`load_end`) the 768 slots do not get their lenders back but the pairs the
   prompt's last 256 tokens used most that are on no die (`ExpertCache::refill`). The host
   does not wait for these loads (step 354): the cache takes them (`lent_return`) and each
   pair enters the table when its load is done, as a swap's does; the CPU runs it until
   then, in the reply's first tokens. A cancelled prompt ends the same way. (Without a cache
   the host waits, and the lenders come back.)

Per prompt, whatever its length: about 10,600 loads and 768 at the end, 215 GB over the bus. A
layer from 20 up runs its experts only for the prompt's last tokens (steps 347, 362) but loads
all its pairs. The last layer, 39, runs none and loads none (step 393): what a layer's experts give is read by the next
layer, and after the last one only by the output head, to choose the next token. In a prompt the next token is known. Only
the prompt's last token needs the head, and it runs alone afterwards, as a generated token does.

### 3. Generation

1. **Every forward is counted** (`observe`, from `moe_finish`): a token, or a chunk of
   speculated tokens with the rejected ones. The pairs it used enter a window of the last 256
   tokens (`--cache-window`).
2. **At each step boundary** (`ExpertCache::step`, after the forward's GPU work):
   - finished loads are published: the pair enters the table;
   - every 8 tokens (`--cache-period`) the plan is made again (`rebalance`): the pairs on the
     CPU used at least twice in the window, most used first, against the pairs on dies 1-3,
     least used first; pair i of one list swaps with pair i of the other while the newcomer
     was used more;
   - swaps start, up to 800 a second (`--cache-loads`; a bucket of at most 160): the victim
     leaves the table, the table is uploaded, and only then the loader may write the slot.
3. **Die 0 keeps its startup pairs** (`fixed_die`): a load onto it holds up the kernels of its dense
   work and of the draft, 7% of the generation's speed ([frozen/die0-stalls.md](frozen/die0-stalls.md), step 399).

So a pair that becomes hot is on the CPU for a few tokens, then on a die; a pair that goes
cold stays on its die until something hotter needs the slot.

### 4. A conversation's next prompt

What the last replies used tells more about the next reply than the prompt between does (steps 418, 420). So the cache
keeps the pairs that the last 1,024 generated tokens used, and when a prompt of 700 tokens or more begins and at least 64 of them are
there (`keep_replies`), its window becomes 256 tokens picked evenly of those (`window_from_replies`). The prompt itself is then not
counted. So everything in "2. The prompt" that goes by use goes by the replies: which pairs lend their slots,
which of a layer's loaded pairs stay, the swaps, and what the borrowed slots get at the end.

- The reply starts with the last replies' pairs on the dies. As it comes its own tokens push the 256 out, as always.
- Only what is still in the context counts: when a request goes back to an earlier point, or starts on an empty context, the
  tokens generated from there on are dropped. The first prompt of a conversation is counted as in 2.
- A shorter prompt runs chunk by chunk and is counted as any forward.
- `DS_CACHE_PROMPT` switches this off ([switches.md](switches.md)).

## Who may write a slot

| slot | startup | in a prompt | in generation |
|---|---|---|---|
| die 0, the main model's | the placement | nobody (the pair leaves the table for its layer and comes back) | nobody |
| die 0, the draft's | the draft | nobody | nobody |
| dies 1-3, the 768 borrowed | the placement | the prompt's loads, layer after layer | the refill's loads in the first tokens, then the cache |
| dies 1-3, the others | the placement | the cache, for pairs of layers already done | the cache |

## What it costs

The numbers of one run are in the lines the engine prints at its end (`# prompt loads: ...`,
`# expert cache: ...`, `# routed experts on GPUs: ...`); the current speeds are the status in
[README.md](../README.md). In a prompt: the host waits before layer 0 and before the upper
layers, whose loads take longer than they compute ([prefill.md](prefill.md), "What holds it back"). In generation: a load takes a die's copy engine and a few
milliseconds of its stream, and the pairs not yet on a die run on the CPU, which is what the
share "generation N% on GPUs" says.

## The log

`--log-experts FILE` writes every load and every table change of a run, a line each
([running.md](running.md), "Options"); `scripts/expert_moves.py FILE` makes a page of it: the
loads per second by kind, and each die's slots at the moment its slider is on.
`tests/expert_log_check.py FILE` replays the log against the table's rule above and fails at
the first line that breaks it. `tests/moves_check.py`, a part of `scripts/check.py default` and `complete`, does that
around a long prompt and a cancelled one, and counts the slots without an expert.

## What is loaded twice

A prompt loads whole layers, whatever is asked for later, so some pairs come over the bus more than once (the fastest settings, a prompt of
1,992 tokens, counted in its log):

- The 768 pairs that lend their slots are loaded again when their layer comes, as any pair
  of the layer.
- The pairs die 0 holds, 810 of its 831, are loaded onto dies 1-3 for their layer: die 0 does no experts
  in a prompt. (The other 21 are of layer 39, which loads none.)
- Of the 768 loaded at the prompt's end 492 had been loaded in the prompt, into slots that a
  later layer's loads took.
