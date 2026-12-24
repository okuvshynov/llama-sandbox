# ds-completion: overview (2026-12-24)

A ~20-minute read: what was built, how it works, what we measured, what we learned, and what
is next, as things are today. How to run it: [QUICKSTART.md](../QUICKSTART.md). Where the time goes, one page: [docs/timing.md](timing.md). Every step and number in detail:
[docs/steps.md](steps.md). What is open: [docs/plan.md](plan.md). Operand types and accumulation:
[docs/numerics.md](numerics.md).

## 1. Goal and scope

Text completion with **DeepSeek-V4.1-Flash** (its release 1214, the default since step 335, and 1017; `DS_RELEASE`) on one Mac Pro 2019, as fast as the machine
allows, with **outputs that match the official reference implementation**. One machine is the whole scope.

- Priorities, in order: correctness, code clarity, performance.
- Non-goals: other models, other hardware, serving many users at once.
- One sequence at a time, text only. Greedy by default; temperature and top-p with a seed
  (steps 148-151).
- Three ways in, one engine: a program for one prompt (`ds-completion -m model --rt dense-fp8.gguf -p "prompt"`),
  an interactive session (`-i`), and requests on stdin (`--requests`, steps 152-154) with
  a small HTTP server in front that speaks the Anthropic Messages API.

| | |
|---|---|
| model | 40 layers, hidden 5120; MoE with 384 routed experts (top-6) + 1 shared; compressed sparse attention with an indexer; hyper-connections (4 copies); engram n-gram memory (189 GB table) in 2 layers |
| weights | GGUF (UD-Q8_K_XL, 474 GiB = 508 GB), lossless against the official release (1214: 314 comparisons by HTTP ranges, none differs, step 334; 1017 the same way before it): experts mxfp4 (269 GB), dense weights fp8 expanded to bf16 |
| machine | Xeon W-3245 (16 cores, AVX-512), 755 GB RAM (~112 GB/s), 2x Radeon Pro Vega II Duo = 4 GPU dies, 32 GB HBM each (gfx906: no fp8, no bf16 math, no matrix cores) |

## 2. Results

Speed: the status in [README.md](../README.md) has today's numbers: generation with the cache, on the static placement and
plain, the prompt on both of its paths, the start. For scale, the model on the CPU alone runs at
3.5 t/s (llama.cpp with the model's pull request, and our first implementation; steps 2-3), and
a prompt started from its own routing, a bound no request can have, 24% above the status's
mean (step 325).

Sampled (temperature 1, top-p 0.95; README steps 149-151): 43.1 t/s mean on the same prompts
against 44.9 greedy in the same session. The loss is the draws (~0.5 ms each on the host), not
acceptance: as many drafts are accepted as with greedy decoding.

Through the server (README step 153): one request of the benchmark it was written for, 1,305
prompt tokens and 42,960 tokens of reasoning ending in a tool call, at 38.5 t/s: 19 minutes.

The fastest settings per job: [running.md](running.md).

Accuracy, against the official implementation run on the CPU in fp32:

- **Per layer**, teacher-forced (each layer gets the reference's own input): attention and FFN
  outputs within ~1e-7 at decode, i.e. equal up to fp32 summation order. Larger errors appear only
  where an fp8 rounding step flips at a near tie, and they appear in every exact implementation.
- **End to end:** the top token matches the reference at 16 of 17 steps (the miss is a near
  tie), the same for every mode, llama.cpp with the DeepSeek-V4.1 PR included. Median KL ~1e-5.
- **Deterministic:** repeated runs give bit-identical output.
- **Speculative decoding changes nothing in the output:** it is byte-identical to plain greedy
  decoding on every prompt tested (18 prompts; 4 of them at 5 fixed draft lengths too), because every batched kernel
  gives each token the same bits as a one-token call.

## 3. How a token is computed

```
token -> embedding (host) -> 40 x [ engram (layers 1, 14) -> attention block -> FFN block ] -> head -> logits
                                        all on GPU 0                   router on GPU 0, then:
                                                                        shared expert  -> GPU 0
                                                                        6 routed experts -> wherever they live:
                                                                          GPU 0..3 expert pools  (hits)
                                                                          CPU, from the mmap      (misses)
                                                                        sum in a fixed order on GPU 0
```

- **Dense part on GPU 0** (`src/rt.cpp`, `src/rt_*.cpp`, `src/kernels.hip`, `src/fp8_gemv.hip`): our own HIP
  kernels, one token or one chunk per forward; 436-897 kernel launches per generated token with speculative decoding (step 324). The dense linears come from a
  lossless fp8 repack (`fp8pack`, 6.8 GB instead of 14 GB bf16); the GEMV multiplies fp8 x fp8
  exactly with fp16 dot products and fp32 accumulation.
- **Attention: four kinds of layer** (`LayerKind`, `src/model.h`; `src/rt_attn.cpp`). Every layer attends to the
  last 128 tokens, its *window*. Layers 0 and 1 have only that. Layers 2, 8, 14 and 20 are *kv sources*: a *compressor*
  makes a shorter KV of the whole context, and an *indexer* picks which of its positions a token attends
  to. Layers 24, 28, 32 and 36 run an indexer of their own over layer 20's KV. The other 30 are *readers*: they use
  a source's KV with the selection an earlier indexer made. Past 16,384 compressed positions layer 20 first picks
  *candidate blocks*, and the later indexers score inside those only. So nothing after layer 20 adds
  to the compressed KV, which is what lets a long prompt skip most of the work above it.
- **Hyper-connections:** the residual stream is four copies; a block's input is a mix of them, by weights the
  block before has computed (the *pre-mix*).
- **Routed experts on GPUs** (`src/expert_pool.hip`, `src/fp4_moe.hip`): each die holds a pool of
  expert slots (18.8 MB each). A placement file ranks (layer, expert) pairs by how often the router
  chose them in a 30-prompt study; at startup the top ones that fit are uploaded (6,058 of the 15,360 experts =
  39.4%, with the draft at the default context; the rest of the dies' memory: [timing.md](timing.md), "Memory"). The fp4 kernel is exact too: a block's products are summed as integers, so an expert gives the same bits on any die and on the CPU ([numerics.md](numerics.md)).
- **Routed experts on the CPU** (`src/cpu_moe.cpp`): an AVX-512 kernel reading the mxfp4 weights in
  place from the memory-mapped GGUF; exact; a cold call ~0.25-0.3 ms per expert after the
  runtime's wait for the GPU (README steps 77-82: neither DRAM nor arithmetic alone sets it).
- **Per layer, the split:** a dispatch kernel sorts the router's 6 experts into one list per die
  and one for the CPU. One 20 KB copy brings the input and lists to host memory; dies 1-3 get it
  from there (cards are not peer-connected), GPU 0 runs its own list next to the shared expert,
  and the host runs only the CPU's misses. The dies start their experts without the host; die 0
  waits for the host only at the layer's sum, when some of the experts ran on the CPU (the
  largest wait of a step: [timing.md](timing.md)).
- **Prompt:** chunks of up to 512 tokens through the same path (README steps 37-41): the dense
  projections as fp8 matrix multiplies, the CPU's experts batched per expert and computed for
  one half of the chunk while the GPU runs the other half's attention; attention in launches of up to 64
  tokens, each token seeing only the state it would see alone. Every result bit-identical to token by token. With `--prefill-load`
  (README steps 215-233): layer by layer, each layer's experts loaded onto dies 1-3 before it
  runs, no expert on the CPU; the layers above the last source of compressed KV (layer 20) run
  the prompt's last tokens only (step 347), and that layer only its compressor for the tokens
  before its own last ones (step 362). Die 0 then does the dense work, but for a long prompt's shared expert
  (step 372: on dies 1-3), and sets the prompt's pace; dies 1-3 run the experts, an expert's weights decoded once for its tokens of a
  unit (step 358) ([prefill.md](prefill.md)).
- **Speculative decoding** (`src/dspark.cpp`, `Runtime::verify/commit`): the release's DSpark
  draft (3 small layers reading the main model's layers 37-39, 8.0 GB on GPU 0) guesses the
  next 5 tokens, 3-8 ms per step. The main model then runs [last token, guesses] as one chunk:
  projections, the head and the expert block read their weights once for all tokens; attention
  runs for all its tokens in one launch, each seeing only the positions before it. The longest correct prefix plus the model's own next token
  is kept, the rest rolled back (window slots, compressor state). How many guesses to verify is
  chosen per step from the draft's confidence head, which turned out to be calibrated: the n
  with the most expected tokens per ms, with verify costs fitted during the run.
- **The next token** (`src/sampler.cpp`): the largest logit, or with `--temp` a draw from the
  softmax with top-p. The random number of a token is a hash of the seed and the token's
  position, not the next value of a generator, so one seed gives one output with and without
  speculation: the speculative loop draws the main model's token at each verified position
  and accepts a draft if it is that token.
- **Requests and the server** (`--requests`, `server/ds_server.py`): the engine reads a whole
  rendered prompt and its settings from stdin, goes on from its context if the prompt starts
  with all of it and from an empty one otherwise (the same reply either way), and writes the
  reply's tokens as lines. The server in front converts an API request to the model's own
  message format and lets the model's `encoding.py` render the prompt (system block, tools,
  reasoning effort) and parse the reply (reasoning, text, tool calls). One request at a time;
  a signal cancels a request whose client left.

## 4. How correctness is kept

- **Python reference** (`ref/ds_ref.py`): the official implementation, run on the CPU with the
  release's weights (from the GGUF, verified lossless), in three variants: as released, fp32, and
  fp32 without fake quantization. It records every layer's intermediates ("goldens").
- **`ds-test`**: feeds each layer the reference's own input and compares its outputs, for the
  runtime (`--runtime`, with or without `--placement`); `--e2e` compares
  logits. Errors cannot accumulate across layers, so every row tests one layer.
- **Rule for every change:** placement-only or reordering changes must be bit-identical to the
  previous version; numerics changes must stay at the same error level against the reference.
  Every step in `docs/steps.md` records its gate.
- **Batched kernels** (speculative verification) have bitwise tests against one-token calls
  (`bench-fp8 --bitwise`, `bench-kernels --bitwise`, `bench-expert-pool`), each with a control
  that the test can see a difference; the end-to-end gate is speculative output = plain greedy
  output, byte for byte.

- **Stored outputs:** the held-out prompts' outputs are kept as hashes of their token ids
  (`results/1214/ref/`, the stored outputs of the checks on the 1214 release); a run writes itself as a record (`--record`), and
  `scripts/run_matrix.py` runs prompts x configurations and compares. The output
  must be the stored one on any placement, with or without speculation or the cache.
- **Sampling and requests** are held to the same kind of gate: a sampled speculative run must
  equal the plain loop's with the same seed; a reply in `--requests` mode must equal a single
  run of that prompt, also after other requests, errors and cancels.

## 5. What we learned (the surprises)

- **The local safetensors were a different checkpoint** (the base release, not 1017). The GGUF
  was verified against 1017 over HTTP range reads and became the source of truth.
- **gfx906 can do the reference's fp8/fp4 math exactly** without fp8 hardware: fp8 values become
  fp16 by a bit shift, whose products are exact in fp32, and fp4 x fp8 fits in integers.
- **GPU nondeterminism** came from rocBLAS split-K atomics (fixed by an environment variable while
  we used ggml's GPU path; our runtime has no atomics).
- **Owning the decode path beat staying inside ggml:** ggml's GPU path reached 6 t/s; our runtime
  10 t/s with the same expert placement. ggml's GPU path was then removed entirely.
- **HIP graphs do not help on this ROCm** (0.1-2 us saved per launch); only fewer, fused kernels do.
- **A routed-expert hot set does not transfer well between prompts** (71% of experts served at
  128 GB from other prompts' statistics), but **recent usage does** (an LRU cache: ~95%). Code,
  math and Chinese prompts transfer worst.
- **Perfect placement exposed the expert path's serialization**, then fixes showed **the CPU
  thread count mattered most**: `-t 32` (all logical CPUs) starved the host thread and the HIP
  runtime; `-t 16` made every configuration 25-50% faster.
- **Cold starts:** the model is memory-mapped; after a reboot the first run reads experts from
  NVMe. Mapping the CPU experts at load (`MADV_POPULATE_READ`, 1.2 s) also removes ~4k page
  faults per first-used expert.
- **The DSpark draft's confidence head is calibrated out of the box** (sigmoid(score) = the
  observed acceptance rate), so choosing the draft length per step needs no tuning; the official
  code computes it but never uses it.
- **Batching does not make GEMVs free on gfx906:** at 6 tokens the exact fp8 GEMV first cost 3x
  one token, bound by decoding the activations in every row (arithmetic), not by memory;
  decoding each tile once into shared memory fixed half of it.
- **A rare GPU memory fault** at startup came from copying experts straight out of the mmap;
  staging through pinned memory removed it (and made uploads 4x faster).
- **GPU clock** (sclk) matters for latency-bound kernels, little for bandwidth-bound ones:
  sclk 4-6 gives most of the speed at much less power than 8. With speculation too, the clock
  bought little at step 27, when CPU expert misses were half of a verify step: level 2 -> 8 gave +8% plain,
  +9% `--spec`, for ~30% more power (a later sweep: [timing.md](timing.md)); level 0 was slower at the same energy per
  token as level 2.
- **Sampling at temperature 1 did not lower the draft's acceptance** on the held-out prompts
  (2.80 tokens per step against 2.58 greedy; predicted: clearly fewer). The model is sure of
  most tokens, and where it is not, the draft was often wrong under greedy decoding too
  (README step 150).
- **129,280 scalar `exp` calls are a millisecond.** A draw from the whole vocabulary cost more
  than the copy of the logits it reads; a vector `exp` and stopping at the first rejected draft
  halved it (README step 151).
- **Two traces side by side name a cause in one line.** Runs that came out 10-14% slow were
  the engram rows read from disk, 1.2 -> 13 ms per step, three hours after a reboot; every
  other span was level (README step 155).
- **Memory registered with the GPUs is not pinned.** When the kernel moves or drops one of the
  model's pages, the driver stops every queue of the process on every die until all of it is
  mapped again: nothing in a normal run, two stops of 56 and 51 s under memory pressure
  (step 322).
- **The cache's start costs more than its steady state.** Started from its own routing a prompt
  runs 24% faster on the mean (+3% to +43%): the default has 20% of the routed experts on the
  CPU in the first fifth of a reply and 8% in the last (step 325).

## 6. Where a token's time goes

[docs/timing.md](timing.md) has the numbers and their sources. In short, with speculation and
the cache: a step is a draft and a verify, and yields about four tokens on code and structured
text, three on chat and a little over two on Chinese and Japanese. Die 0's dense work
(attention, the shared expert, hyper-connections) is about two thirds of a verify step and
its wait for the CPU's experts a quarter; in a reply's first steps, before the cache has
followed the prompt, that wait is about three times as long. Sampling adds one draw per
accepted draft and one more.

## 7. What is next

The list with each item's status is [docs/plan.md](plan.md); this is what is open in it at
step 373, largest first. Nothing here is decided beyond what the plan says.

1. **The CPU's experts at the start of a reply.** The largest measured gap: +24% on the held-out
   mean with the right experts on the dies from the first token (step 325, a bound). Open, not
   planned: a start a request could have, from the prompt's own tokens or by kind of prompt;
   the cache's tuning for it (as tuned it loses 3% once the start is right).
2. **Die 0's dense work**, two thirds of a verify step: the dense GEMVs split over dies (plan
   items 17, 18: planned; step 76's first try gave +0.6%). Fusing the small kernels is not
   planned (step 324: 1-4% by estimate).
3. **The prompt** (plan item 37, in progress): with `--prefill-load` die 0's dense work is the
   limit and the other three dies are idle about half of the time. A long prompt's shared expert runs on them since
   step 372, which used up the slack inside a unit; what could move next is a layer's units in turn on two dies; the whole list is at the end of [prefill.md](prefill.md).
4. **The load** (plan item 36): the model on huge pages is an option (step 323); whether it
   becomes the default, and the pool reserved at boot, is open.
5. **The code's hard places** (plan item 38, in progress): the list of places readers found hard to
   follow is in [docs/plan.md](plan.md), "The code". Talked about and not started: complexity through
   clang-tidy, clang-format fitted to the present style, ruff for the Python (step 326).
6. **The server** (plan items 29, 33): the last step of its observability; the OpenAI endpoint
   if wanted.
7. **Long context** (steps 34-35): runs to 1M with `--max-ctx`, gated against the reference at
   20k tokens. Left: compressed caches in fp8/fp4 (far beyond 64k).
8. **The tuned values** (issue #206; #204 was step 370): which constants were chosen by
   a measurement and whether they still fit; first the least prompt length of `--prefill-load` (700).

Explored, not planned: an MI210 for the dense part (~33 t/s estimated),
more hardware for the experts, and a hypothetical V4.1-Pro (engram on SSD is easy; experts
barely fit in two machines' RAM).

## 8. Open questions for review

- Which prompts represent real use? The placement and the cache's starting set depend on it.
- Which GPU clock level is acceptable for power (sclk 6 for every measurement since step 48; 4-6 is the sweet spot; level 8
  cost ~17-25% more energy per token for ~8-9% speed at step 27; not measured since)?
- Should chat need Python and the model's `encoding.py` (as the server does), or stay inside
  the C++ program?
- Is the remaining correctness risk acceptable: near-tie fp8 rounding flips make the top token
  differ from the reference occasionally (1 of 17 steps on the test prompt), in every
  implementation we compared, llama.cpp with the DeepSeek-V4.1 PR included.

## 9. Code map

Libraries and programs are apart (README step 139): `src/` is the engine, without a `main`
(the Makefile knows which files need ROCm); `apps/` has the programs one runs, `tests/` the
test programs, `tools/` the benchmarks, `ds-inspect` and `ds-tokenize`. `scripts/` has the scripts still in use; a script written
for one step lies with its results.

The directories do not say what is the product and what stands around it, so the map is in
three parts (README step 169). The rule: the product depends on neither of the other two.

- **The product** is what runs when `scripts/serve.sh` or `scripts/chat.sh` runs:
  `bin-hip/ds-completion --rt ...`, the server in front of it, and `fp8pack`, which makes one
  of its files once. On this path no ggml graph is built or computed; from llama.cpp it takes
  the tokenizer, the GGUF reader and tensor metadata.
- **What checks it** is the programs that compare and what they compare with: the tests,
  `scripts/check.py`, the Python reference and its golden sets. It may depend on the product.
- **Tools** measure and inspect; nothing depends on them.

What is shared between the product and its tests is by design: the
loader, the sampler and the CPU expert kernels. And one thing remains linked that the product
does not use: ggml itself comes in with `libllama.a`, which the tokenizer needs.

The Makefile has the three as targets (step 170): `make product`, `make tests`, `make tools`,
each also with `HIP=1`; `make` builds all of them. `ds-completion`, `ds-test` and the GPU benchmarks
are built only with `HIP=1`, into `bin-hip/`; without it `make product` gives `fp8pack` alone. Each source is compiled once, into
`bin/obj` or `bin-hip/obj`, and the compiler writes which headers it read, so the Makefile lists none.

### The product

| path | what |
|---|---|
| `apps/ds_completion.cpp` | the CLI of `ds-completion` (`--rt` required). Top to bottom: the options (`Args`, `parse_args`), the record (`write_record`: `--record` writes a run as one JSON object, `docs/record.md`), the two generation loops (`generate_spec`, `generate_plain`), then `run`: load, the turns (one prompt, `-i`'s lines or `--requests`' requests), the summaries |
| `apps/think_view.h` | how a reply is printed: `--think-show`, the reasoning as one moving line or hidden (README step 147) |
| `apps/record.h` | what `--record` writes beyond the program's own variables: the id hashes, the GPU clock, the storage reads |
| `apps/fp8pack.cpp` | lossless fp8 repack of the dense weights |
| `src/model.{h,cpp}` | GGUF loading (zero-copy mmap), the model's schema and hyperparameters |
| `src/engram.{h,cpp}` | `engram_rows`: which rows of the Engram table a position reads (the n-gram hash); `EngramReader`: a token's rows from the table as floats, for a forward and for a prompt's unit (step 287) |
| `src/taps.h` | `Tap`, `Taps`: a layer's named intermediates as `run_layer` returns them on either path, for `ds-test`; in serving the runtime's pointer to them is null |
| `src/cpu_moe.{h,cpp}` | the exact AVX-512 routed-expert kernel |
| `src/mxfp4.h` | MXFP4 as ggml stores it, the routed experts' format in the GGUF: the block of 32 values in 17 bytes, the codes' values, the scale byte (step 297) |
| `src/canon_dot.{h,cpp}`, `src/canon_math.h` | one specification of an expert's arithmetic that the CPU and the GPU kernels both reproduce bit for bit, so an expert gives the same bits wherever it runs |
| `src/sampler.{h,cpp}` | the next token from the logits: greedy, or temperature and top-p with a random number per (seed, position) (README steps 148-151); `tests/test_sampler.cpp` checks it |
| `src/prompt_tokens.{h,cpp}` | a prompt's text to token ids with llama.cpp's tokenizer: every special token's spelling as that token, or only the byte ranges the caller names, the rest as text (step 338); `tests/tokenize_check.py` holds both against the reference's tokenizer |
| `src/fakequant.{h,cpp}` | the reference's fp8/fp4 rounding without ggml: the scalar rules, the host functions the runtime calls, the fp8 repack of `fp8pack` |
| `src/env.h` | `env_has`, `env_int`: how the diagnostic switches of the environment (`DS_*`) are read |
| `src/clock.h` | `Clock`, `ms_since`, `s_since`: the clock the program times itself with |
| `src/fatal.h` | where the process is, for the handler that reports a fatal signal |
| `src/rt.{h,cpp}` | the GPU runtime: state, layer order, the expert split |
| `src/rt_setup.cpp` | the runtime's constructor: the fp8 file mapped and uploaded, the small weights, the rotary frequencies, the state and the per-token buffers on the home die; `setup_experts` (the placement loaded onto the dies) and the destructor (steps 280, 281) |
| `src/rt_trace.cpp` | the runtime's observability: the startup memory ledger, `--profile`'s groups, `--trace` (`src/rt_internal.h`: the helpers the runtime's files share) |
| `src/rt_attn.cpp` | a layer's attention for a chunk's tokens: the projections, the window ring, the compressor and the indexer (`attn_prep`, `compress_*`), the attention kernel's launches (step 278) |
| `src/rt_moe.cpp` | a layer's experts: `moe_launch` (the router, the dispatch to the dies and the CPU, the dies' experts, the shared expert) and `moe_finish` (the CPU's experts, the copies back, the sum); the CPU's experts (`cpu_experts`), the dies' rows back to the home die (`dies_copy_back`, `dies_gather`, with the table of who issues which copy) and what a `--trace` and a `--profile` report are functions of their own below (steps 279, 283-285) |
| `src/rt_prefill.cpp` | the prompt: `prefill` chooses the path, chunk by chunk (`prefill_chunk`) or layer by layer (`prefill_layers`: the layers and the loads between them; `prompt_layer`: the order of the units' fronts and backs in one layer; `unit_front`, `unit_back`, `unit_fetch`: one unit in one layer, with what a token carries between layers in host memory); docs/prefill.md (steps 277, 286-289) |
| `src/rt_prefill_load.cpp` | the prompt's loads (`--prefill-load`): a layer's missing experts into borrowed slots before the layer runs, the slots given back at the prompt's end (`Runtime::load_*`; step 276) |
| `src/kernels.{h,hip}` | the runtime's kernels (norms, attention: split by chunks of keys for a token or a few, scores then weighted sum for a prompt's launches, step 360; indexer, hyper-connections, router, dispatch) |
| `src/fp8_gemv.{h,hip}` | exact fp8 x fp8 GEMV |
| `src/fp4_moe.{h,hip}` | the exact fp4 routed-expert kernel of the main model and the draft (`fp4_moe_canon_rows`: a block takes an expert with up to 8 of its tokens, steps 357-358) |
| `src/expert_pool.{h,hip}` | expert slots per die, placement reading and assignment |
| `src/expert_cache.{h,cpp}` | the adaptive cache: which experts to swap in and out, from recent use |
| `src/expert_log.h` | `--log-experts`: every load and every change of the table of the routed experts, a line each ([experts.md](experts.md)) |
| `src/expert_loader.{h,cpp}` | the background loads into pool slots, one thread per die |
| `src/dspark.{h,cpp}` | the DSpark draft (3 layers, Markov and confidence heads) |
| `docs/requests.md` | `--requests`: the protocol between the engine and a server's front (README step 152) |
| `docs/server.md`, `server/` | the HTTP front: `ds_server.py` (Anthropic Messages over `--requests`; its test without a model is `tests/test_server.py` with `tests/fake_engine.py`, README steps 153-154), `pi-models.json` for the pi harness (docs/pi.md) |
| `placements/` | ranked expert placements (`study30.txt` is the default) |

Also the product's: `scripts/serve.sh` and `scripts/chat.sh` (the two ways to start it; their settings in `scripts/fastest.sh`),
`server/ds_server.py`, and DeepSeek's `encoding.py` from the model's directory.

### What checks it: the tests

| path | what |
|---|---|
| `tests/ds_test.cpp` | per-layer and end-to-end tests against the goldens |
| `tests/test_fakequant.cpp`, `tests/test_topk.cpp` | the host rounding functions (`src/fakequant.cpp`) and the indexer's selection against the reference's, bit for bit |
| `tests/data/e2e/`, `tests/data/fq/` | what the checks compare with, in git: golden sets cut to tokens and logits with the expected hashes (`ref/trim_golden.py`, step 187); the rounding test's vectors; `tests/data/cases/expected.json`, the expected token ids of `tests/cases_check.py` (steps 188, 205-206); `tests/data/speed/baseline.tsv` and `prefill.tsv`, the speed check's baselines |
| `tests/*_check.py` | the checks `scripts/check.py` runs that are more than one command: one interactive session in a fresh process, and the prompt's tokens of `--chat`, `--think`, `-i` and a raw prompt for a user's text that spells special tokens (`outputs_check.py`, step 340; until step 206 also the product's outputs in one load, now cases), tokens per second for generation and the prompt, and the table of them by commit (`speed_check.py`, steps 190 and 225), sessions (`sessions_check.py`), a matrix against stored records (`matrix_check.py`; by hand since step 207), one run against a hash (`record_check.py`) (steps 188, 190) |
| `tests/engine.py`, `tests/cases_check.py`, `tests/data/cases/` | checks as a table of cases: one `--requests` engine per configuration takes the cases one after another, each reply against stored token ids (step 205); `default`'s product outputs are its cases (step 206), the sampling matrices of `complete` (step 207) and the sessions' single runs (step 208); `engine.py` is what such checks share |
| `ref/` | the Python reference, golden export, weight checks, logits comparison |

`tests/test_server.py` with `tests/fake_engine.py` (the front without a model) and
`tests/requests_test.py` (`--requests` with the model) belong here too.

### Tools

| path | what |
|---|---|
| `tools/ds_inspect.cpp` | load the model, or some layers, through the real loader and show what it found |
| `tools/bench_*` | benchmarks of each kernel and of the loader, CPU and GPU (the Makefile knows which need `HIP=1`) |
| `tools/reg_probe.cpp` | how fast the expert tensors would register with the GPUs in this state of the page cache, from a sample, per shard (step 204); `scripts/model_cache.py` reads it |
| `scripts/` | the tools still in use ([scripts/README.md](../scripts/README.md)): the checks as fixed runs (`check.py`, step 186), the runner of a matrix of runs (`run_matrix.py`) and the reader of their records (`records.py`; README steps 128-129), the chat launcher (`chat.sh`), the held-out measurement (`spec-measure.sh`), the trace tools, `route_stats.py`, the Mac Pro's fans and GPU clock (`fans_full.sh`, `set_vega_freq.sh`). A script written for one step lies with its results under `results/` (README step 130) |
| `docs/testing.md` | the tests as they are: terms, each test's target, needs and time (step 184) |
| `docs/rocprof.md` | the GPU side under AMD's `rocprofv3`: how to run it, its files, how to read them (README step 140) |
| `results/` | raw outputs of every measurement quoted in the steps (a file's `#` header says which command produced it) |
