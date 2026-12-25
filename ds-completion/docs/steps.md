# ds-completion: the steps

The lab notebook: every step in order, with what was done, what was measured and what was
decided on the numbers. Everywhere in this repository (code comments, results files' headers,
the other documents) "README step N" and "step N" mean the section "Step N" of this file: it
was the README until step 156.

The front page: [../README.md](../README.md). How to run: [../QUICKSTART.md](../QUICKSTART.md).

Before the steps: what the model is, the correctness ladder every step is checked on, and
which checkpoint the files are.

## What the model is (measured from the files, 2026-10-26)

- 40 blocks, hidden 5120, 64 heads x 512 head_dim, a single shared KV latent
  (MQA-like). q is low-rank (5120 -> 1280 -> 64x512), and the output projection
  is grouped low-rank (8 groups, 4096 -> 1024 each, then 8192 -> 5120).
- **Hyper-connections**: the residual is 4 parallel copies of 5120. Each
  sublayer mixes them with coefficients from a 20480 -> 24 projection plus 20
  Sinkhorn iterations.
- **Attention**:
  - Every layer has a 128-token sliding window.
  - Layers 2-19 also see KV compressed 2:1, and layers 20-39 see it 1:1.
  - Only layers 2, 8, 14 and 20 build the compressed KV; the others reuse it.
  - An indexer (32 heads x 128) picks the top 512 compressed positions. It
    runs in 8 layers (2, 8, 14, 20, 24, 28, 32, 36), the others reuse the
    result.
  - Layer 20 also pre-selects 2048 candidate blocks of 8 for the later
    indexers.
  - Each head has an attention sink.
- **MoE**: 384 routed experts, top-6, plus 1 shared expert, inter 2304.
  - Scores are sqrt(softplus); the bias is used only for selection.
  - Routing weights are normalized, x1.5.
  - SwiGLU is clamped at 10.
- **Engram** (layers 1 and 14):
  - The last 2-4 tokens, mapped to a 99k "normalized" vocab, are hashed into
    24 rows of 256.
  - Those rows go through a 6144 -> 25600 projection, which gives a key per
    hc copy plus one value.
  - A gated add puts the value into the residual.
- MTP / DSpark draft layers exist in the safetensors but **not** in the GGUF.

| part | GGUF type | size | bytes read per decode token |
|---|---|---|---|
| routed experts | mxfp4 (= original fp4) | 269 GiB | 4.5 GB (6 x 40 x 18.8 MB) |
| engram table | mxfp8 (= original fp8) | 189 GiB | ~0 (48 rows) |
| attention + indexer | bf16 (original **fp8**, 32x32 e8m0 scales) | 9.6 GiB | 10.1 GB |
| shared experts | bf16 (original **fp8**) | 2.6 GiB | 2.8 GB |
| head / embed | bf16 (original bf16) | 1.2 + 1.2 GiB | 1.3 GB |
| engram proj, router, hc, norms | bf16 / f32 | ~1 GiB | ~1 GB |

- **The GGUF is lossless against the original** (fp4 -> mxfp4, fp8 -> mxfp8,
  fp8 -> bf16).
- **About half of each decode token's bytes are bf16 copies of fp8 weights.**
  Packing them back to fp8 is lossless and cuts the dense reads from ~15 GB
  to ~8 GB per token.

Machine:

- RAM: 755 GB. The whole GGUF is currently in the page cache.
- CPU read bandwidth: 112 GB/s (16 threads; measured today).
- GPUs: 4 x 32 GB HBM (~880 GB/s/die), XGMI within each card (0-1, 2-3).
  Cross-card traffic goes through host memory (see `macpro-2019-vega-if`).

Ceilings this implies:

- **CPU only:** ~20 GB/token at 112 GB/s gives ~5.5 t/s. The fork measures
  3.5 t/s.
- **Dense on a GPU, experts on the CPU:** the 4.5 GB of experts alone is
  ~40 ms of CPU reads, so ~20 t/s.
- **Faster than that** requires experts on the dies. After the dense weights,
  the 128 GB of HBM fits ~40% of them.

Prior work worth re-reading, with caution (it covers the previous V4-Flash,
150 GiB, which fit mostly in HBM, and ran without XGMI):

- `hip-moe/README.md`:
  - Stock llama.cpp with `-ncmoe 13` reached 10 t/s.
  - The fork's DSV4 ops (HC, lightning indexer) compile and run under HIP.
  - CPU mxfp4 experts reach ~95 GB/s with CPU_REPACK and 32 threads.
  - The ROCm 5.7 runtime has a lower dispatch overhead than 6.3.

## Correctness ladder

1. **Reference, `ref/`:** the official `inference/model.py` math, fed with weights decoded from
   the GGUF by `ref/weights.py` (see "Which checkpoint" below). tilelang does not
   run on gfx906, so a pure-torch CPU `ref/kernel_cpu.py` replaces `kernel.py`
   (act_quant, fp4/fp8 gemm, sparse_attn, sinkhorn).
   - It runs **one layer at a time**: it decodes the layer's dense weights and
     the 6 routed experts actually used, runs, then frees them.
   - That makes the whole model feasible on CPU, slowly. It produces golden
     per-layer activations and final logits for fixed prompts.
2. **Second opinion:** the fork, through libllama: per-step logits on the reference's
   own token sequence (`bin/llama-logits`). This tells "my bug" apart from "the fork's
   bug". (Per-tensor dumps from the fork were planned but not needed: the per-layer
   gates against the reference were tight enough.)
3. **Gates:**
   - Each layer is checked against the reference, given the same input
     (relative error, per sublayer).
   - End to end: top-k logits and KL against the reference on a handful of
     prompts, plus greedy token agreement.
   - Every performance step re-runs the gates against the previous step:
     bit-identical where only placement changed, a tolerance where the
     kernels changed.
4. **Discrete decisions are checked separately:** expert ids (router top-6),
   indexer top-512 and the candidate blocks. A tiny numerical change can flip
   them, so we log the mismatch rate rather than only the output error.

Precision (decided in step 3):

- The reference fake-quantizes activations to fp8 before every GEMM, stores KV
  as fp8/fp4, and indexer q/k as fp4.
- **CPU mode emulates all of it exactly** (`--no-quant` turns it off). Mean KL
  vs the reference: 1.8e-2 with it, 3.0e-2 without.
- **GPU mode runs without it** for now (CPU-only custom ops): mean KL 2.0e-2.
- The remaining inexact op is ggml's mxfp4 expert kernel, which re-quantizes
  activations to int8.

(As of step 3. The ggml GPU path went in step 11; the expert kernels are exact since step 7 on
the CPU and step 17 on the GPUs, and the own runtime has no inexact op.)

## Which checkpoint (found in step 1)

`~/llms/ds-flash` is the **base DeepSeek-V4.1-Flash** release (HF commit `314113f8`). The GGUF
was converted from **DeepSeek-V4.1-Flash-1017** (HF commit `1bae0e10`, 2026-10-17).

- **Same everywhere else:** config, inference code, tokenizer, encoding and all 96085 tensor
  names are byte-identical between the two repos.
- **The weights differ:** close but not equal (correlation 0.9999997 on the attention sinks).
  Only a handful of tensors are bit-equal across the two, e.g. the router bias.

Consequences:

- The reference *code* in `ds-flash/inference` is the right code.
- Its weights must be 1017's. We take them from the GGUF (`ref/weights.py` decodes it
  independently of ggml), after proving the GGUF equals 1017 exactly.
- Proving it doesn't need a 510 GB download. `HFRemote` reads only the needed tensors from
  huggingface.co using HTTP range requests.
- `ds-flash` safetensors are no longer needed. Their files that matter (inference code,
  tokenizer) are identical to 1017's.

## Step 1: loader + weight provenance

`src/model.{h,cpp}` memory-maps the 9 shards with zero copies. Each shard is wrapped as a ggml CPU
buffer.

- **Strict schema:** every tensor of every selected layer is checked for its exact type and
  shape. Every tensor in the file must be claimed, so unknown structure fails at load.
- **Layer wiring comes from the hparams:** the KV source, index source, candidates and engram
  slot are derived there, and the tensors present must agree with it.
- **Results:**
  - The full model loads in 0.07 s: 1043 tensors, all claimed.
  - Reading through the mappings runs at 91 GB/s (32 threads) from the page cache.

Layer wiring, as `ds-inspect` prints it:

| layers | attention | compressed KV from | top-k from |
|---|---|---|---|
| 0-1 | window only (1: + engram) | - | - |
| 2-7, 8-13, 14-19 | window + 2:1 compressed | 2 / 8 / 14 | same layer as the KV |
| 20-23 | window + 1:1 compressed | 20 | 20 (also picks the candidate blocks) |
| 24-27, 28-31, 32-35, 36-39 | window + 1:1 compressed | 20 | 24 / 28 / 32 / 36, scoring inside 20's candidates |

Also: 14 is an engram layer too, and dense bytes per decode token come to 13.2 GiB of layers
plus 1.2 GiB of head. Routed experts add 4.2 GiB (6 of 384 per layer).

`ref/check_weights.py` (results in `results/check-weights-1017.txt`):

- **Hparams:** all GGUF hparams match config.json.
- **Engram constants:** the GGUF's engram hash constants match what the reference `engram.py`
  computes from scratch: primes, offsets, multipliers and the 129280 -> 99092 compressed token
  map.
- **Every tensor is exact against 1017:** each tensor of layers 0, 1, 2, 3, 14, 20, 21, 24 and 39,
  plus the globals, is bit-exact after decoding both sides. Decoding uses ggml's mxfp4/mxfp8
  block semantics for the GGUF and the reference's fp8/fp4 semantics for the safetensors.
- **Coverage:** routed experts are sampled (first, last and 8 random per tensor). The engram
  table is checked on 3 runs of 1024 rows plus 512 random rows per layer.
- **Nothing dropped:** every HF tensor of those layers is accounted for.
- **Result: ALL OK.** 256 exact comparisons, 6.25 GB fetched, 522 s.

## Step 2: the CPU reference and golden runs

`ref/ds_ref.py` runs the official `inference/model.py` **unmodified** on the CPU:

- **Kernels:** `ref/kernel_cpu.py` replaces the tilelang kernels with plain torch, keeping the
  same semantics. That covers fp8/fp4 fake-quant (e8m0 and e4m3 scales, round-half-to-even fp4),
  the fp8 x fp8 and fp8 x fp4 GEMMs, sparse attention with sinks, and the Sinkhorn split.
- **Weights from the GGUF, all exact (asserted):**
  - fp8 linears are re-blocked into the reference's own e4m3 + 32x32 e8m0 format.
  - Experts are repacked from mxfp4 into its fp4 layout.
  - Engram rows are read straight from the table.
- **Memory:** routed experts are materialized only when routed to, then dropped again.
- **What each golden file records, per step:**
  - per layer: block input and output (hc stream and pre-mix), the attention and MoE inputs and
    outputs, router weights and expert ids, the indexer's top-k, and the engram input;
  - per step: the final logits.
- **Speed:** a 10-token prefill takes 84 s and a decode step 10-18 s (16 threads).

`ref/llama_logits.cpp` (`bin/llama-logits`) is the second opinion: the fork's libllama (CPU),
fed the reference's exact token sequence, recording the logits per step.
`ref/compare_logits.py` compares any two of these.

Golden runs (`data/ref/`, git-ignored; logs in `results/ref-*.txt`):

| file | prompt | decode | exercises |
|---|---|---|---|
| hello.pt | chat "Hello, how are you?" (10 tok) | 16 | short context, decode path |
| readme200.pt | `prompts/ds-v41-readme.md`, 200 tok | 8 | past the 128-token window (ring buffer) |
| readme1100.pt | same, 1100 tok, `--keep-last 32` | 4 | indexer top-512 actually selects (ratio-1: 1100, ratio-2: 550 positions) |

**Reference vs fork, hello** (`results/compare-hello-ref-vs-fork.txt`):

- Argmax agrees on 16 of 17 steps; KL is typically 1e-7 to 1e-3.
- The miss (step 12) is a near tie: 😊 vs " I" are top-2 for both, in swapped order.
- Max logit difference is 0.4-0.8 x the logit std.
- Two independent implementations agreeing this closely rules out a structural bug in either.
  The remaining gap fits the reference's fp8 activation quantization before every GEMM,
  which llama.cpp does not do.

Reference completion: "Hello! I'm doing well, thank you for asking. 😊 I'm ready". The fork
in llama-cli: "Hello! I'm doing well, thanks for asking. How can I help you today?".

## Step 3: CPU v0

`src/forward.{h,cpp}` is the forward pass as ggml graphs on the CPU backend, written module by
module after `model.py`. It uses the fork's ggml kernels:

- matmuls and `mul_mat_id`;
- the DeepSeek-specific ops `dsv4_hc_comb` / `hc_pre` / `hc_post` and `lightning_indexer`;
- `swiglu_clamp`, `soft_max_ext` with sinks, and `top_k`.

Design:

- **Positions are handled on the host.** Ring slots, which compression groups complete in a chunk,
  and what each query may see are all worked out in `make_plan`. The graph only does arithmetic,
  gathers and `set_rows` into persistent state tensors.
- **Any chunking works.** The reference only prefills at position 0; here tokens can be fed at any
  position in chunks of any size.
- **Reads before writes.** Every in-graph write to state takes its rows from the tensor that read
  that state, so a write cannot run before the read.
- **Fake quantization** (`src/fakequant.{h,cpp}`) copies the reference's fp8/fp4 rounding as ggml
  custom ops. It is bit-exact against `ref/kernel_cpu.py` on 45k values, ties included
  (`bin/test-fakequant`).
- **Not implemented yet:** candidate-block selection, which only changes anything past 16k tokens.
  `make_plan` refuses such contexts.

Testing has to work around a property of fp8: one bf16-vs-f32 difference on the input of an fp8
rounding can move a value by a whole fp8 step (~6%). That makes "ours vs the real reference"
noisy at the 2-10% level per layer, which is too loose to catch a subtle bug. So the reference
also runs in variants, and each of our modes is compared against the matching one (teacher
forced, per layer, all 40 layers x all steps):

| ours | vs reference variant | attn_in | attn_out | ffn_out | notes |
|---|---|---|---|---|---|
| exact quant | fp32 + fake quant | ~1e-7 | 6e-8 at decode; 1e-4..3e-2 where an fp8 rounding flips | 1e-3..1e-2 | the routed experts are the one inexact op |
| no quant | fp32, no quant | ~1e-7 | 1.3e-3..5.5e-3 on all 200 rows, no outliers | 2e-3..1e-2 | noise from ggml rounding inputs to bf16 |
| exact quant | the real reference (bf16 + quant) | ~2e-3 | 2-10% | 2-10% | rounding chaos, as expected |

- **Exact in decode:** window attention, rope (with YaRN), sinks, the grouped output projection,
  the compressor, the compressed KV, the engram and the hyper-connections all agree with the fp32
  reference to 1e-7 at decode.
- **The routed experts are the one inexact part.** ggml's mxfp4 kernels re-quantize activations to
  int8 (q8_0), which the reference does not do. That puts ~1e-2 on ffn_out and occasionally flips
  a near-tie expert.
- **f32 compressor and index-key weights.** These small weights are kept in f32 (`Engine::f32w`).
  ggml would otherwise round their input to bf16, and the compressed KV's fp4 rounding then
  magnifies that to ~2e-2 in attention. The reference runs the compressor in fp32.

End to end (`--e2e`, hello, 17 steps, vs the real reference):

| implementation | argmax agrees | mean KL | median KL |
|---|---|---|---|
| ds-completion, exact quant (default) | 16/17 | 1.8e-2 | 1.3e-5 |
| ds-completion, `--no-quant` | 16/17 | 3.0e-2 | 2.7e-5 |
| the fork (llama.cpp CPU) | 16/17 | 2.5e-2 | 2.1e-5 |

- **The one miss is a near tie:** the reference picks 😊 at step 12, while we and the fork pick
  " I". Our completion: "Hello! I'm doing well, thank you for asking. I'm ready to help you with
  whatever you need. How".

Long context (teacher forced):

- **readme200 vs the fp32/no-quant reference.** This prompt is past the 128-token window, so the
  ring buffer wraps. attn_out stays at 1.3e-3..5e-3 on every layer, at prefill and at every
  decode step: the same noise floor as at 10 tokens, with no outliers.
- **readme1100 vs the real reference.** Here the indexer's top-512 really selects (1100 ratio-1
  and 550 ratio-2 positions). Our selected sets overlap the reference's with Jaccard 0.95-0.996
  per layer. The differences are near-ties at the cutoff; the reference ranks bf16 scores.
  Random picks would give about 0.3.

Speed (CPU only, nothing optimized yet; "Write a haiku about memory bandwidth.", --chat):

| threads | prompt (12 tok) | decode |
|---|---|---|
| 16 | 7.1 t/s | 3.23 t/s |
| 32 | 8.3 t/s | 3.47 t/s |

That is the fork's speed (3.5 t/s decode in llama-cli). Prefill of 1100 tokens took ~4-6 s per
layer through `ds-test`'s per-layer graphs.

## Step 4: dense part on one GPU

Building the fork for gfx906 (ROCm 6.3.4) needed a one-line fix:

- `patches/fork-hip-ballot-sync.patch`, applied to `~/forks/llama.cpp`.
- ggml's HIP shims define `__shfl*_sync`, `__all_sync` and `__any_sync`, but not `__ballot_sync`.
  That breaks `topk-moe.cu` (grouped-expert top-k, which this model does not use).
- Build: `cmake -S . -B build-hip -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx906 -DBUILD_SHARED_LIBS=ON ...`
  (the recipe in `hip-moe/README.md`).
- `test-backend-ops` passes on ROCm0 for every op the forward pass uses.

`--gpu D` (Options::gpu):

- **On the GPU:** the dense weights (attention, indexer, compressor, shared experts, router,
  hyper-connections, engram projection, head; 921 tensors, 14.45 GiB, uploaded in ~3.5 s) and
  the sequence state.
- **On the CPU:** routed experts (mxfp4), the token embedding and the engram table, all in the
  page-cache mmap.
- **Splitting the graph:** `ggml_backend_sched` splits it, with `op_offload` off: 86 splits per
  step, i.e. GPU -> CPU (routed experts) -> GPU in every layer.
- **Weights flag:** the mmap buffers must be flagged `GGML_BACKEND_BUFFER_USAGE_WEIGHTS`.
  Otherwise the scheduler treats experts and tables as inputs and tries to copy 470 GB to the
  GPU.
- **No fake quantization on the GPU.** The fake-quant ops are CPU custom ops; on the GPU each
  would be a round trip. A HIP version means adding a real ggml op, which is left for later.

Correctness (teacher forced, all layers, vs the fp32/no-quant reference):

- **readme200:** attn_out median 1.2e-6 (max 3e-6). The GPU's bf16 matmul keeps f32 activations,
  so this is tighter than the CPU's 3e-3.
- **hello:** 3.5e-3 at prefill. ggml picks hipBLAS for bf16 weights at batch 9-63, and hipBLAS
  rounds activations to bf16 (`bin-hip/test-matmul-prec`: ~1e-7 at batch 1-8 and >= 64, 1.7e-3
  in between). Decode inherits 5e-4 through the caches.
- **End to end vs the real reference (hello):** argmax 16/17 (the same near tie), mean KL 2.0e-2
  (CPU exact-quant 1.8e-2, fork 2.5e-2).

Speed ("Write a haiku about memory bandwidth.", --chat, 32 threads):

| | prompt (12 tok) | decode |
|---|---|---|
| CPU only (step 3) | 8.3 t/s | 3.47 t/s |
| dense on GPU 0 | 7.0 t/s | **5.9-6.0 t/s** |
| dense on GPU 0, routed experts skipped (timing only) | 17.3 t/s | 18 t/s |

`--profile` breaks a decode step down by backend, with a sync after each run of same-backend
nodes:

| part | time per token | effective rate |
|---|---|---|
| GPU | ~53 ms with experts skipped (70-87 ms with them) | ~260 GB/s on ~14 GB of dense weights |
| CPU routed experts, incl. the round trips | ~75-95 ms | ~50 GB/s on 4.2 GB |

Occasional ~700 ms steps are first touches of expert pages in the mmap (minor faults).

Where the time goes, and what would buy it back:

1. **CPU experts** (~half of each step): 50 GB/s against a 112 GB/s ceiling. This could move to
   ggml's CPU_REPACK layout or a custom kernel, but the bigger win is step 6 (hot experts in HBM).
2. **GPU dense:** ~260 GB/s against ~880.
   - bf16 MMVF efficiency, plus several thousand small kernel launches per token.
   - Packing the fp8-derived bf16 weights back to fp8 (lossless, step 5) halves the bytes.
   - Fusing and HIP graphs would cut the launches.
3. **No overlap:** every layer is GPU then CPU then GPU, so two of the three parts idle at any
   time.

## Step 5 (PLAN.md B0 + B1): fp8 dense weights and an exact fp8 GEMV

**B0, `bin/fp8pack`.** It writes the 330 dense linears that were fp8 in the checkpoint back as
fp8:

- tensors: q_a, q_b, kv, wo_a, wo_b, indexer q_b, the shared experts and the engram projection;
- format: e4m3 codes plus one e8m0 exponent per 32x32 block, in a plain GGUF (codes and scales
  as I8 tensors).
- **Lossless:** every value round-trips exactly, checked for every weight, and the e4m3 codec is
  checked against the fake-quant rounding on all 256 codes.
- **Size:** 12.73 GiB bf16 -> **6.37 GiB** fp8, in 20 s. Output in `~/llms/ds-1017-fp8/dense-fp8.gguf`.
- A decode token's GPU reads drop from 14.45 to ~8.1 GiB, with the head (bf16) and the small f32
  tensors unchanged.

**B1, `hip/fp8_gemv.{h,hip}`.** y = W x for M <= 8 columns, exactly the reference's fp8 x fp8
GEMM:

- **Decode is exact.** gfx906 has no fp8, but an e4m3 code shifted left by 7 bits is an fp16
  bit pattern equal to the value x 2^-8 (subnormals too). `v_perm` plus two masks does 4 codes.
- **Products are exact.** `v_dot2_f32_f16` multiplies the fp16 pairs exactly into fp32. Each
  32-block partial is scaled by weight scale x activation scale x 2^16.
- **Activations** are fake-quantized to fp8 on the device (`fp8_quant_act`, bit-identical to the
  host rule) and stored as codes plus one scale per 32.
- **Work split:** one row per wave, with enough lanes per row for <= 10 16-byte steps per lane
  (64 lanes once K >= 4096). Lanes double while fewer than 1024 waves are in flight. The rule
  comes from a sweep over every lanes-per-row x rows-per-wave split (`--sweep`,
  `results/bench-fp8-sweep.txt`) and is within 1% of the best at M=1.

Results (`results/bench-fp8.txt`, die 0, layer 2):

- **Every tensor and batch size:** the device quantizer is bit-exact, and y matches a
  double-precision host computation of the same fp8 math to 3e-8..6e-8.

| tensor (K -> N) | ggml bf16, M=1 (us) | fp8, M=1 (us) | fp8 GB/s (of ~880) | fp8, M=4 (us) |
|---|---|---|---|---|
| q_a 5120 -> 1280 | 51.5 | 14.4 | 456 | 32.3 |
| q_b 1280 -> 32768 | 171.8 | 62.7 | 670 | 86.8 |
| kv 5120 -> 512 | 21.4 | 8.7 | 300 | 17.1 |
| wo_a 8 x (4096 -> 1024) | 153.2 | 65.7 | 511 | 121.4 |
| wo_b 8192 -> 5120 | 224.3 | 90.7 | 463 | 193.1 |
| shared gate/up 5120 -> 2304 | 54.3 | 23.5 | 502 | 43.3 |
| shared down 2304 -> 5120 | 101.8 | 21.7 | 545 | 47.0 |
| engram kv 6144 -> 25600 (layers 1, 14) | 565.1 | 227.1 | 693 | 336.6 |
| **per layer** (q_a..down) | **~832** | **~311** | | |

(ggml bf16: `bin-hip/bench-ggml-bf16`, 16 matmuls per graph to amortize the launch as a forward
does.)

What this says:

- **The matmuls of a decode token drop from ~33 ms to ~12.4 ms** (40 layers), and become exact to
  the reference again.
- **Step 4's GPU time (~53 ms) splits into** ~33 ms of these matmuls and ~20 ms of everything
  else: ~2000 small ops (norms, rope, hc, attention core, softmax, copies).
- **Small tensors are latency-bound.** kv is 2.6 MB in 8.7 us, of which ~3 us is the transfer
  itself. Fusing them with their neighbours is part of the own-runtime step.
- **M = 2-8 costs 1.4-4x M = 1, not ~1x.** The kernel is ALU-heavy once several columns share a
  weight load (decode + 8 dot2 per 16 codes per column). This matters for speculative verify
  batches (PLAN.md E1) and will need a different inner loop (LDS-staged activations, or int8
  sdot4 on scaled codes).

## Step 6: the own decode runtime on one die (PLAN.md section 3, option 2)

`hip/rt.{h,cpp}` with `hip/kernels.{h,hip}` and `hip/fp8_gemv.*`: one token per step through our
own HIP kernels.

- **Shared state with the ggml Engine.** The runtime uses the Engine's state (window rings,
  compressor groups, compressed KV, index keys: the same GPU tensors) and its GPU copies of the
  small f32/bf16 weights (norms, hc, router, compressor, indexer projections, head).
- **Prefill** still runs through `Engine::forward`; decode runs here. (Step 10: the prompt
  runs through the runtime too.)
- **fp8 weights** come from `dense-fp8.gguf` (6.37 GiB on the die), through the exact fp8 GEMV.
- **Routed experts on the CPU:** one cached ggml CPU graph per layer (fq8 -> mul_mat_id ->
  swiglu_clamp -> weights -> fq8 -> mul_mat_id -> sum), built once and reused every step. It
  runs while the GPU does the shared expert.
- **Numerics are the reference's:** fp32 throughout, with fake quantization at the same points
  (activations before every fp8 GEMV, window KV, compressed KV, indexer q/k), and rotary
  frequencies computed on the host in precompute_freqs_cis's fp32 op order.

Gate (`ds-test --runtime`: prefill through the Engine with fake quantization, then every
decode step teacher forced through the runtime, all 40 layers, vs the fp32 + fake-quant
reference):

- attn_out median **7.5e-8** over 160 decode rows, the same as the CPU exact path (7.2e-8).
  The tail (p90 2.5e-3) is the same fp8 rounding flips at the same rows.
- No expert-set or top-k mismatch on any decode row. ffn_out ~1e-2 is the CPU experts' q8_0
  activations, as before.

**Determinism** (found while testing the runtime):

- **rocBLAS atomics.** The ggml GPU path was not repeatable: logits differed by up to 13 between
  identical runs. The first differing tensor (`ds-test --determinism`: two engines, the same
  inputs, every tap compared bitwise) was an f32 matmul at batch 10, which rocBLAS computes
  with split-K atomics. Every later fp8 rounding then amplified the last-bit differences.
  `ROCBLAS_DEFAULT_ATOMICS_MODE=0`, set in the Engine before the GPU backend starts, makes it
  bitwise repeatable. The runtime gives the same completion every run.
- **Known issue, not investigated: `--gpu-exact` decode through the ggml path** (fake-quant
  custom ops on the CPU inside a GPU graph, at one token per step) is still not repeatable, and
  its KL against the reference is 6.2e-2 (plain `--gpu`: 1.4e-2). Its prefill (multi-token) is
  repeatable, and that is the only part the runtime uses. ggml decode is superseded by the
  runtime.

End to end vs the real reference (hello, 17 steps, `ds-test --runtime --e2e`): argmax 16/17
(the same near tie), **mean KL 1.43e-2**. That is the closest of all modes (CPU exact 1.8e-2,
ggml GPU 2.0e-2, fork 2.5e-2), as expected for exact fp8 GEMVs.

Speed ("Write a haiku about memory bandwidth.", --chat, 32 threads):

| | decode |
|---|---|
| ggml, dense on GPU 0 (step 4) | 6.0 t/s |
| runtime v1 (plain kernels) | 8.1 t/s |
| runtime v2 (kernels fixed, below) | **9.4 t/s** |

The completion is "Data floods the lanes, / A momentary river— / Then the path is clear."; the
CPU exact path gives the same first line, then a different near-tie.

What it took to go from v1 to v2 (`bin-hip/bench-kernels` times each kernel alone; the floors
are 1.9 us per empty launch and ~10 us per 20 KB pinned copy):

| kernel | v1 | v2 | what was wrong |
|---|---|---|---|
| fp8 activation quantizer | ~30 us | 3.5 us | one thread per 32-block, serial; now one thread per value, amax by shuffles; inputs quantized once, not once per GEMV |
| attention (64 heads, 128 + 512 keys) | 213 us | 122 us | one block per head: every key re-read 64x, and each wave's key loads waited one by one; now 8 heads x 32 keys per block, keys through LDS tiles, no cross-lane sums for the scores |
| router top-6 | 61 us | 29 us | small arrays indexed by a runtime counter lived in scratch memory (1 KB/lane); now compile-time and unrolled |
| hc Sinkhorn split | 53 us | 20 us | 4x4 Sinkhorn on one thread; now 16 lanes with row/column shuffles |
| indexer scores (1100 keys) | 92 us | 37 us | each lane walked a 128-dim dot from global memory; now key tiles in LDS, q transposed |
| CPU-expert input copies | 3 per layer | 1 | x, ids and weights staged in one buffer |

Per decode token now (`--profile`, GPU events between groups of launches):

| group | ms |
|---|---|
| waiting for the CPU experts | **72** |
| attention out (wo_a + wo_b) | 6.8 |
| attention q (q_a, q_b) | 5.0 |
| hc (mixes, Sinkhorn, pre, post) | 5.1 |
| router (+ the staging copy) | 4.0 |
| shared expert | 3.6 |
| attention core | 2.8 |
| head | 2.5 |
| engram, kv, indexer, compressor, add | 4.9 |

The GPU part is ~37 ms; the CPU experts (4.2 GB at ~58 GB/s) are 2/3 of the step. Next by
size: the CPU expert kernel (PLAN A3), then TP (C), then experts on the dies (A1).

## Step 7 (PLAN.md A3): an exact CPU kernel for the routed experts

`src/cpu_moe.{h,cpp}`: one layer's 6 routed experts for one token, AVX-512 + OpenMP, with the
weights read in place from the GGUF mmap. It replaces the runtime's ggml graph.

- **Exact.** Every fp4 x fp8 product is exact in fp32, so the 16 fp4 codes are decoded with a
  16-entry float table (`vpermps`) and multiplied in fp32 against the fp8-rounded activations:
  the reference's math up to the order of the fp32 additions. ggml's kernel instead
  re-quantizes the activations to int8.
- **Decode without a shuffle per lane.** The 16 code bytes of a block are broadcast to the four
  128-bit lanes (a load), shifted per lane, and vpermps reads only the low 4 bits of each index.
  The lanes end up holding codes in a fixed permuted order, and the activations are stored in
  the same order once per layer.
- **Work split:** gate+up rows of all 6 experts (32-row tasks, static schedule), then swiglu +
  routing weight + fq8, then the down rows, then the sum in expert order.

`bin/bench-cpu-moe` (accuracy for 3 layers vs a double-precision host computation of the same
math; speed for a "token" of 40 layers x 6 fresh random experts, 4.5 GB):

| | relerr vs exact | ms per token (10 tokens) | GB/s |
|---|---|---|---|
| ggml mul_mat_id (step 6) | 2.2e-2..2.4e-2 | ~72-78 | ~60 |
| ours | **5.8e-8..6.3e-8** | **~66** (32 threads) | ~68 |
| read-only control (same tasks, only loads) | - | ~47 | ~95 |

Why not faster: the inner loop alone, in cache, runs at 168 GB/s on 16 cores, and the weights
stream at ~95 GB/s. The kernel gets ~68, close to compute + memory taken one after the other
(1 / (1/168 + 1/95) = 61) rather than the larger of the two. L2 software prefetch 16 KB ahead
(the thread's next task) recovered part of it (79 -> 67 ms at 16 threads).

Tried and measured no better (`results/bench-cpu-moe-*.txt`): 1, 2 or 8 rows at a time; L1
prefetch; other distances; and SMT helper threads (the core's sibling reading the next rows
into the shared L2), which was slower (~98 ms) because its loads compete for the same ports.

In the runtime (all 40 layers, teacher forced, vs the fp32 + fake-quant reference):

- **ffn_out decode median 8.0e-8** (was ~1e-2): the runtime has no inexact op left. The p90
  (1.9e-2) is fp8 rounding flips.
- **End to end vs the real reference (hello, 17 steps):** argmax 16/17. The mean KL over 17
  steps is dominated by the one near tie at step 12, so it is shown both ways:

| | median KL | mean KL | mean KL without step 12 |
|---|---|---|---|
| runtime, exact CPU experts | 1.7e-5 | 2.5e-2 | **6.3e-4** |
| runtime, ggml CPU experts (step 6) | 1.7e-5 | 1.4e-2 | 5.7e-3 |
| CPU exact (step 3) | 1.3e-5 | 1.8e-2 | 3.9e-3 |
| the fork | 2.1e-5 | 2.5e-2 | 1.3e-3 |

- **Speed:** 9.4 -> **9.7-9.9 t/s**. A step is ~101 ms: CPU experts 67 ms, waiting for the GPU
  18 ms, the rest GPU work and copies.

## Step 8 (experiment): whole layers of experts in HBM - the ceiling without routing statistics

The question: how fast would decode be if the experts were on the GPUs, without depending on
which experts are hot? The test puts *all 384 experts* of chosen layers into HBM (6.72 GiB per
layer) and measures.

`hip/fp4_moe.{h,hip}`: the routed experts of one layer for one token on a GPU, exact like the
CPU kernel.

- **Exact decode:** an e2m1 code shifted into fp16 bits is the value x 2^-14, subnormal 0.5
  included, and `v_dot2_f32_f16` multiplies exactly.
- **Upload layout:** the weights are split into aligned code bytes plus separate scale bytes,
  repacked on the GPU.
- **Pairing:** activations are fake-quantized in "paired" order (x_j, x_{j+16}), which meets
  ggml's nibble order.
- **No host round trip:** expert ids come straight from the GPU router.

`bin-hip/bench-fp4-moe` (layer 20, fresh random experts per repetition):

- matches the exact CPU kernel to **2.8e-8..3.7e-8**;
- **393 us per layer** (6 experts, 113 MB, 287 GB/s; not tuned yet), against ~1650 us for the
  CPU kernel.

`--gpu-moe dev:layers,...` places layers' experts on dies:

- **On the runtime's own die**, the experts run right after the router.
- **On another die**, the router's outputs go through pinned host memory (avoiding the ROCm
  6.3.4 cross-card copy crash), with stream/event ordering and no host waits. That die computes
  while die 0 does the shared expert, and the result comes back the same way.
- **Capacity:** dies 1-3 hold 4 layers each and die 0 one more (next to the 14.45 GiB of ggml
  dense copies and 6.37 GiB of fp8): **13 layers, a third of the model**.
- **Gate:** every placement (local die, the same card, the other card) is exact at the layer
  level (ffn_out ~1e-7, `ds-test --runtime --gpu-moe ...`).

End to end (`results/gpu-moe-e2e.txt`, haiku prompt, 32 threads):

| experts fully on GPUs | decode | step | CPU experts | rest (GPU + copies) |
|---|---|---|---|---|
| none | 9.5 t/s | ~103 ms | ~68 ms (40 layers) | ~35 ms |
| 4 layers (die 1) | 10.3 t/s | ~95 ms | ~58 ms (36) | ~37 ms |
| 12 layers (dies 1-3) | 11.2 t/s | 88 ms | 50 ms (28) | 38 ms |
| 13 layers (dies 0-3) | 11.4 t/s | 85 ms | 47 ms (27) | 38 ms |

What it says:

- **Each layer moved to a GPU** saves its ~1.78 ms of CPU and costs ~0.4 ms of GPU (the fp4
  kernel). The copies to the other card hide almost entirely.
- **Ceiling with every layer's experts on a GPU:** ~35 + 40 x 0.4 = **~50 ms per step,
  ~20 t/s**, with today's kernels. That needs 269 GB of experts, so in practice it means hot
  experts (A1) with a high enough hit rate. The table is the cost of each miss and each hit.
- **What remains then:**
  - the ~35 ms of dense GPU work and copies on one die (the TP target, PLAN C);
  - the fp4 kernel at 287 GB/s (a 2x kernel would take the 40 x 0.4 to ~8 ms, so ~43 ms per
    step, ~23 t/s);
  - the remote layers wait serially; EP could run several dies' experts at once.

## Step 9 (experiment): GPU core clock (sclk) levels

All earlier numbers were taken at sclk level 2 (1204 MHz); mclk is fixed at 1000 MHz. The level
is set by hand with sudo (`power_dpm_force_performance_level=manual`, `pp_dpm_sclk=<level>` on
every card). `results/sclk/sclk-sweep.sh` runs the GPU-side benchmarks and both decode
configurations at the current level, sampling hwmon power, into `results/sclk/sclk<level>.txt`;
`python3 results/sclk/sclk-summary.py` makes the table.

| | L0 999 | L2 1204 | L4 1445 | L6 1608 | L8 1730 MHz |
|---|---|---|---|---|---|
| fp8 GEMV per layer, 1 token | 355 us | 311 | 286 | 281 | 276 |
| fp8 GEMV per layer, 4 tokens | 673 us | 584 | 514 | 484 | 466 |
| attention, 640 keys | 147 us | 121 | 103 | 93 | 88 |
| top-k 512 of 1100 | 65 us | 54 | 45 | 41 | 38 |
| GPU experts, one layer | 469 us | 393 | 334 | 305 | 299 |
| GPU + copies per step, experts on CPU | 37.8 ms | 33.6 | 31.2 | 29.2 | 28.9 |
| GPU + copies per step, + 13 expert layers on GPUs | 43.5 ms | 38.2 | 34.7 | 35.9 | 31.4 |
| peak W, die 0, fp8 benchmark | 149 | 181 | 198 | 243 | 273 |
| peak W per die, decode + 13 layers | ~85 | ~100 | ~120 | ~150 | ~140-180 |

- **The memory-bound fp8 GEMV barely depends on clock above level 2** (311 -> 276 us). Its
  4-token version and every small, latency-bound kernel scale closer to the clock (~1.4x from
  level 0 to 8, against 1.73x of clock).
- **Decode with the experts on the CPU hardly moves.** The CPU's ~67 ms dominates; the GPU part
  goes 38 -> 29 ms from level 0 to 8.
- **Gains flatten above level 4-6, while peak power keeps rising** (+40% from level 4 to 8 for
  ~2 ms per step). Level 4 is a good default today.
- **Clocks matter more as experts move to the GPUs:** the GPU expert kernel speeds up 1.57x
  from level 0 to 8, so the per-layer split (PLAN section 6) wants level 6-8.
- **Noise:** the step times are medians of 2-3 profiled steps and the CPU part varies by
  several ms. Trust the kernel rows and the "GPU + copies" rows over the totals. Power is
  1-sample-per-100 ms hwmon peaks, not energy.

## Step 10: the prompt through the runtime; ggml's dense GPU copies dropped

`--rt` used to keep two copies of the dense weights on die 0: ggml's bf16 copies (14.45 GiB,
used only to prefill the prompt through `Engine::forward`) and the runtime's fp8 ones
(6.37 GiB). Now every token, prompt included, runs through the runtime, one token at a time:

- **`Options::runtime`:** the Engine copies only the small weights the runtime reads (norms, hc,
  router, compressor norms, indexer projection, head) plus the f32 compressor/indexer-key
  copies, and holds the sequence state. **1.68 GiB instead of 14.45 GiB** on die 0.
  `Engine::forward` / `run_layer` throw in this mode.
- **`Runtime::prefill(tokens)`:** decode() per token, skipping the 1.3 GB head GEMV for all
  but the last.
- **`ds-test --runtime`:** the prompt step is teacher-forced token by token, and each row
  pools the layer's errors over the prompt's tokens (`--per-token` prints every token).
  Tokens a `--keep-last` golden did not keep run free.

Gate (hello-fp32, all 40 layers, `results/rt-prefill-hello-fp32.txt`):

- **Decode steps:** unchanged, attn_out / ffn_out median 7.5e-8 / 8e-8.
- **Prompt step:** per token, most layers are at ~1e-7. Some token-layers are at 1e-4..1e-3:
  fp8 rounding flips, since the reference's batched fp32 matmuls sum in another order. Pooled
  over 12 tokens: attn_out median 9e-4. The CPU Engine's chunked prefill shows the same on
  layers 0-2 (6.6e-4 / 1.1e-4 / 3.6e-4 against the runtime's 6.1e-4 / 2.4e-4 / 3.8e-4), and
  the old ggml GPU prefill had 3.5e-3. One token in one layer picked a different expert set
  (a near tie after a flip).
- **End to end vs the real reference (hello, 17 steps):** argmax 16/17 (the same near tie),
  KL median 5.9e-6 (earlier runtime 1.7e-5). The mean without step 12 is 4.8e-3 against 6.3e-4.
  It is driven by steps 7, 14 and 16; per-step KL scatters over orders of magnitude in every
  exact mode (CPU exact: 1e-2..2e-2 at steps 7, 11, 14), so one 17-step prompt cannot rank
  these.

Speed (haiku prompt, 12 tokens, sclk level 2, 32 threads; `results/rt-prefill-speed.txt`):

| expert layers on GPUs | prompt | decode |
|---|---|---|
| none | 9.9 t/s (was ~6) | 10.0 t/s |
| 13 (0:27, 1:36-39, 2:32-35, 3:28-31) | 11.4 t/s | 11.8 t/s |
| **15 (die 0 now holds 25-27)** | 13.0 t/s | 12.0 t/s |
| 16 (die 0: 24-27) | out of memory | |

- **Die 0 has room for 3 expert layers instead of 1.** The prompt goes at decode speed because
  it is decoded. Batching prompt tokens (each weight read once for several tokens) is PLAN F.
- **The ggml GPU path** (`--gpu` without `--rt`) still exists, but nothing in the runtime
  depends on it any more.

## Step 11: cleanup - ggml's GPU path removed

Since step 10 nothing used ggml's GPU backend, so it is gone:

- **Engine (`forward.cpp`) is the CPU path only:** no `--gpu` mode, scheduler, GPU weight
  copies, `--gpu-exact`, `--profile` or `--debug-skip-routed`.
- **Runtime (`hip/rt.cpp`) is self-contained:** it takes the Model (`RtOptions{gpu, n_threads,
  max_ctx}`), uploads the small weights itself (1.75 GiB; bf16 compressor and indexer-key
  weights converted to f32), and keeps the sequence state in its own device buffers.
- **Build:** `make HIP=1` links the fork's static CPU libraries like `make`; the fork's
  `build-hip` and `patches/fork-hip-ballot-sync.patch` are no longer needed.
  `bench-ggml-bf16` and `test-matmul-prec` (measurements of ggml's GPU matmul, results in steps
  4 and 6) are removed.
- **CLI:** `--rt <dense-fp8.gguf>` selects the GPU runtime, `--gpu D` its die (default 0);
  without `--rt` everything runs on the CPU.

Re-run at sclk level 2:

- **Gate:** every per-layer error identical to step 10.
- **End-to-end logits:** bit-identical to step 10.
- **Speed** (`results/rt-cleanup-speed.txt`): decode 9.5 t/s, 12.2 t/s with 15 expert layers on
  GPUs (step 10: 10.0 / 12.0, run-to-run noise). CPU-only path 3.55 t/s, as before.

Steps 4-6 above describe the removed ggml GPU path as it was; their numbers stay as history.

## Step 12: engram rows per step, experts mapped at load, launch overhead measured

- **Engram:** both engram layers' rows are hashed, read and converted at the start of the step and
  go to the GPU in one copy (`Runtime::fetch_engram_rows`); the layers no longer wait for the
  host. Per-layer gate identical (layers 0-15). Engram time 1.4 -> 1.2 ms per step.
- **Experts mapped at load:** the CPU experts are mapped into the process up front, in parallel
  (`Model::map_experts`, `MADV_POPULATE_READ`, 180 GB in 1.2 s; it also reads anything not yet
  cached). Before, every expert's first use in a run paid ~4k minor page faults inside the
  decode step: a 40-token run took 29M minor faults.
- **After a reboot:** the model is mmap'd, so the first run reads experts from NVMe. Warm the
  cache with `cat` of shards 1-7 and 9 (47 s here); shard 8 (the engram table) needs only a
  few rows per token.
- **A/B** (128 generated tokens, 15 expert layers on GPUs, sclk 2, 5 interleaved runs each):
  before 13.02 t/s median, + engram 12.97, + mapping 13.11. Both gains are within ~1% noise.
  Runs of 128 tokens reach ~13 t/s against ~11-12 in 15-token runs: compare long runs.
- **Launch overhead** (`bench-kernels`, chain section; launch counts from an LD_PRELOAD
  counter): a decode step issues ~1,500 kernel launches (~37 per layer) and ~136 small copies.
  The dispatch floor is ~2 us per launch. HIP graph replay saves only 0.1-2 us per launch on
  this ROCm, so only fusion (fewer launches) helps: an estimated ~2-3 ms per step (3-4%).

## Step 13: routing statistics (30 prompts) - an adaptive expert cache is the way

`--log-routing` records every token's 6 experts per layer; `results/routing-study.sh` ran the
30 prompts of `prompts/routing-study.tsv` (8 categories: code, math with thinking, story, fact,
chat, Chinese, Ukrainian, translation, plus 2 long-document prompts), up to 1,024 generated
tokens each: 20,919 generated tokens (`data/routing/study/`, not in git).
`scripts/route_stats.py` analyzes them (`results/routing-study.txt`; with prompt tokens:
`results/routing-study-with-prompts.txt`).

Capacity for experts after the dense part (~9 GB) on die 0, at 18.8 MB per expert:
64 GB -> 2,925 (19%), 128 GB (this machine) -> 6,329 (41%), 256 GB (two machines) -> 13,137 (86%).

Hit rate (share of chosen experts served from HBM) on a held-out prompt; estimated t/s in brackets
(35 ms GPU + per layer max(CPU misses x 0.27 ms, GPU hits x 0.065 ms / 4 dies)):

| how the GPU set is chosen | 64 GB | 128 GB | 256 GB |
|---|---|---|---|
| uniform, no statistics | 19% (11.4) | 41% (13.7) | 86% (22.5) |
| fixed: top experts of the other prompts | 44% (14.0) | 71% (18.7) | 96% (25.8) |
| fixed: top experts of the other categories | 33% (12.7) | 59% (16.2) | 89% (23.9) |
| **adaptive: LRU warm-started with the other prompts' set** | **85% (22.2)** | **95% (25.8)** | 99.6% (25.7) |
| experts loaded per token (adaptive) | 37 | 11 | 1 |
| bound: the prompt's own top experts | 87% | 98% | 100% |

- **Within a prompt routing is concentrated** (~86 of 384 experts per layer cover 90%), **across
  prompts it is broad** (212 for 90%). Categories have their own experts: code, math and Chinese
  transfer worst from other prompts (31-62% at 128 GB), stories and chat best (77-86%).
- **Temporal:** recent usage beats any fixed set from other prompts. A cold LRU reaches 94% at
  128 GB (15 loads per token); the top of the last 256-1,024 tokens 94% (12-15 loads); a
  64-token window is too short (88%, 30 loads). Drift within a prompt is small: the first
  quarter's set catches 74-95% of the last quarter (code drifts most).
- **Loads are affordable at 128 GB:** 11 per token = ~210 MB, ~4 GB/s at 50 ms per step, spread
  over 4 GPU links. At 64 GB, 37 per token (~13 GB/s) is borderline.
- **At 256 GB a fixed set is enough** (96%): the two-machine pipeline split would not need
  adaptation.
- Prompt tokens included (long documents weigh in): the same picture, a few points lower
  (adaptive 94.8% at 128 GB).

Also fixed: prompts longer than `--max-ctx` ran past the runtime's caches and crashed. The
runtime now refuses positions past `--max-ctx`, and the CLI caps generation to fit.

## Step 14: routed experts split per layer between GPUs and the CPU (placement steps 1-5)

`--placement placements/study30.txt` replaces step 8's whole-layer `--gpu-moe` (removed): the
most-used (layer, expert) pairs of the routing study fill the GPUs' free memory one expert at
a time, and each layer's 6 experts run where they live, at the same time.

- **Placement** (`route_stats.py --emit-placement`): all pairs ranked by use. The runtime keeps
  the top ones that fit (6,627 = 43% here: die 0 1,305 after the dense part, dies 1-3 1,774
  each), rotating each layer's experts over the dies. Loading takes ~27 s (4.6 GB/s, pageable).
- **Pools** (`hip/expert_pool`): slots of one expert each; `fp4_moe` addresses experts by slot
  and takes a device-side count (0-6). Exact against the CPU kernel (<= 4e-8); 1/2/3/6
  experts take 130/176/231/401 us (`bench-expert-pool`): ~75 us fixed + ~55 us per expert.
- **Per layer:** a dispatch kernel splits the router's experts into one list per die and one
  for the CPU; x + lists go to the host in one copy; the shared expert runs; the host reads the
  counts and starts only the dies with work (other dies host-staged, as before) and the CPU
  misses; die 0 sums the parts in a fixed order (dies, then CPU).
- **Gate** (hello-fp32, all 40 layers): no placement = bit-identical to step 13 (all 200 rows,
  end-to-end logits); real and random placements: the same error levels (decode medians
  ~8e-8); all experts on GPUs (layers 0-5): identical to all-CPU row by row except ~1e-8
  (sum order).
- **Speed** (held-out prompt "Explain the difference between concurrency and parallelism",
  128 tokens, sclk 2): **15.5-15.7 t/s** (15 whole layers on GPUs: ~13.0; no GPU experts: ~10).
  80.7% of routed experts ran on GPUs.
- **Step (~65 ms):** dense on die 0 ~35, CPU misses ~20 (~46 per token: ~0.47 ms each with the
  per-layer overhead, slower than the 0.27 ms of a 6-expert call: the CPU kernel on 1-2 experts
  is the next thing to measure), die 0's own expert lists 5.5 (mostly overlapped), waiting for
  the other dies 2.4, dispatch + copy 1.6.

## Step 15: upper bound with perfect knowledge of the prompt (oracle placement)

Each prompt's own routing (logged on the same run) as its placement: 97.3% of routed experts
on GPUs (`placements/oracle-*.txt`, `results/oracle-placement.txt`; 256 tokens, sclk 2):

| prompt | no placement | study30 placement | oracle placement |
|---|---|---|---|
| concurrency (held out) | 9.4 t/s | 15.2 t/s (81%) | 15.9 t/s (97.3%) |
| code-rust | 9.6 t/s | 12.6 t/s (66%) | 16.0 t/s (97.3%) |

With today's expert path, perfect caching gives ~16 t/s: above ~80% hits the GPU expert path's
serialization is the limit, not the CPU. Oracle step (~54 ms profiled): dense ~26 ms; routed
experts on GPUs ~20 ms where the kernels need ~6-10 (die 0's lists run after the shared expert;
the other dies start only after the host reads the lists; router + dispatch + sum ~5 ms). Rare
CPU misses cost ~0.9 ms each (thread wake-up; `OMP_WAIT_POLICY=active`: CPU 7.8 -> 2.7 ms per
step); frequent ones ~0.5 ms each either way (the CPU kernel on 1-2 experts).

## Step 16: no die waits for the host (expert path fix 1)

`Runtime::moe` reordered: the home die runs its own expert list on a second stream next to the
shared expert; every other die starts as soon as the staged block is in host memory and reads
its count on the device (0: exits early); the host only runs the CPU's misses. Gate: no
placement, study30 and all-GPU placements identical to step 14 row for row; end-to-end logits
bit-identical.

| prompt (256 tokens, sclk 2) | placement | step 15 | now |
|---|---|---|---|
| concurrency | study30 | 15.2 t/s | 16.0 t/s (82% on GPUs) |
| concurrency | oracle | 15.9 t/s | **18.8 t/s** (97.5%) |
| code-rust | study30 | 12.6 t/s | 13.5 t/s (61%) |
| code-rust | oracle | 16.0 t/s | 17.5 t/s (97.2%) |

Oracle step (concurrency, ~47 ms profiled, was ~54): the expert-related groups (router,
dispatch, shared expert with the home die's list next to it, waits for GPU and CPU experts,
add) take ~20 ms, down from ~25. Next: the GPU expert kernel for 1-3 experts (~75 us fixed per
call) and the CPU threads' wake-up for rare misses.

## Step 17: faster GPU expert kernel for few experts (fix 2)

`fp4_moe` is now 4 launches instead of 7: input quantization; gate and up of every expert in
one grid; swiglu x routing weight + act_quant in one pass; down of every expert summed in the
kernel in a fixed order (no separate sum). The e2m1 weights are decoded 4 bytes at a time with
masks and byte permutes (~36 instructions per 16 bytes instead of ~128); activations stay fp8
codes converted per row (storing them as fp16 doubled the cache traffic and was slower). Lanes
per row from a sweep: 32 for gate/up, 16 for down.

| experts per call (sclk 2, `bench-expert-pool`) | 1 | 2 | 3 | 6 |
|---|---|---|---|---|
| before | 129 us | 173 | 228 | 397 |
| now | **72** | **110** | **151** | **281** |

Still exact against the CPU kernel (<= 4e-8). A whole layer (6 experts, `bench-fp4-moe`):
278 us = 406 GB/s (was 393 us). Gate: no placement unchanged; with placements a few rows move
in the last printed digit (largest change 3e-10).

End to end (256 tokens, sclk 2): concurrency study30 16.3 t/s, oracle 18.6; code-rust study30
13.4, oracle 17.9. Little change: since fix 1 most GPU expert work overlaps other work (its
groups shrank ~2.6 ms per step), and the oracle runs are now limited by rare CPU misses
(~1.4 ms each, thread wake-up: 9.4 ms per step in the oracle profile). Next: fix 3.

## Step 18: 16 CPU threads, not 32 (fix 3)

Every runtime measurement so far used `-t 32` (from the CPU-only tests of step 3). With the
GPU runtime that is wrong: 32 threads take all 32 logical CPUs, leaving none for the host
thread and the HIP runtime's threads, and OpenMP, seeing a full machine, puts its threads to
sleep between calls (each rare CPU miss then paid ~1 ms of wake-ups). Thread-count sweep
(128 tokens, sclk 2, `results/threads-sweep.txt`):

| prompt | placement | -t 32 | -t 12 | **-t 16** | -t 20 | -t 24 | -t 28 |
|---|---|---|---|---|---|---|---|
| concurrency | none | 9.7 | 11.6 | **12.1** | 10.4 | 11.2 | 11.8 |
| concurrency | study30 | 16.3 | 20.5 | **21.7** | 20.3 | 20.6 | 20.9 |
| concurrency | oracle | 16.3-17.5 | 25.8 | **25.3** | 25.1 | 24.7 | 24.7 |
| code-rust | none | 9.6 | 11.9 | **12.5** | 10.7 | 11.4 | 11.9 |
| code-rust | study30 | 13.6 | 16.6 | **17.7** | 16.0 | 16.2 | 16.5 |
| code-rust | oracle | 14.1 | 24.9 | **24.9** | 24.2 | 23.8 | 23.8 |

16 (one per physical core, the CLI default) is best or within 2% everywhere, even with no
placement where the CPU does all routed experts. A thread pool whose workers spin between calls
was tried and dropped: at 16 threads it matched OpenMP (within 1%), so OpenMP stays. Scripts now
use `-t 16`.

Where this leaves the placement work (16 threads): no GPU experts 12.0-12.5 t/s; the study30
placement 17.7-21.7; perfect knowledge (oracle) ~25 t/s.

## Step 19: DSpark draft head, shadow mode

The 1017 DSpark draft (`~/llms/dspark/dspark-DeepSeek-V4.1-Flash-1017-BF16.gguf`, arch `dflash`,
8.5 GB): 3 layers (window-only attention, 128 experts top-3), `fc` from the main model's stream
at the inputs of layers 37-39, a rank-256 Markov head and a confidence head; it shares the main
model's embedding and output head. One pass drafts a block of 5 tokens: [last token, 4 noise
tokens] attending to a 128-slot window of main positions and to the block itself (both ways).
The official `model.py` has its forward pass (`forward_spec`) but no speculative loop.

- **Weights:** every dense draft linear (and `fc`) is an exact fp8 expansion (100% of 32x32
  blocks), so it runs through our exact fp8 GEMV after re-blocking at load
  (`fp8_repack_bf16`, now shared with `fp8pack`, whose output is unchanged). The Markov tables are
  true bf16.
- **Runtime** (`hip/dspark.{h,cpp}`, `--dspark FILE`): the main forward hands over its stream at
  layers 37-39 (mean over the hc copies); every token seeds the draft's windows; after each
  generated token `draft()` returns 5 guesses. Draft experts (7.2 GB) live on GPU 0.
- **Gate** (`ds_ref.py --dspark` runs the official draft; `ref/compare_dspark.py`,
  `ref/dspark_check.py`): fed our main model's hidden states, the official draft and ours agree
  to ~8e-8 per position except where an fp8 rounding step flips at a near tie (one position in
  the first draft), which then spreads through the block attention. Against the reference run,
  the main model's own end-to-end differences at layers 37-39 add more; drafts agree at 5 of 12
  steps on the hello prompt.
- **Shadow mode** (drafts measured against what the main model then generates, nothing skipped;
  256 tokens, `results/dspark-shadow.txt`):

| prompt | accepted prefix (of 5) | tokens per main step if verified | per position correct | fork (llama.cpp) |
|---|---|---|---|---|
| concurrency (chat) | 1.95 | **2.95** | 77 / 55 / 39 / 27 / 24% | 2.58 |
| code-rust | 4.10 | **5.10** (all 5 accepted at 171 of 251 steps) | 96 / 90 / 86 / 79 / 75% | 3.60 |

- **Cost:** 26 ms per draft as written (one token at a time: 5 reads of the 1.3 GB output head,
  the Markov head with a host round trip per position). Reading the head once for all 5
  positions and doing the Markov step on the GPU should bring it to ~5-7 ms.

## Step 20: speculative decoding loop (batched verification phase 1)

`--spec` (with `--rt --dspark`): greedy speculative decoding. Each step drafts 5 tokens from
the anchor (the last emitted token, not yet run), verifies [anchor, drafts] with the main
model, keeps the matching prefix plus the main model's own next token, and commits.

- `Runtime::verify(chunk)` runs the chunk through the single-token path (phase 1: no batching)
  and returns the greedy next token after each position; `Runtime::commit(n_keep)` keeps the
  first n_keep positions:
  - **window rings:** the slots the chunk overwrote are saved before and restored for the
    discarded positions;
  - **compressor partial groups (ratio 2):** not self-healing as first assumed. A rejected
    position can overwrite the slot of a kept one with the same pos % ratio, which the real
    token completing that group would then pool. Each chunk position's row is kept, and commit
    rebuilds every slot from the last kept position writing it (or the state before the chunk).
    The compressed cache and index keys need nothing: they are keyed by group and rewritten by
    the real token completing it before anything reads them;
  - **sequence:** n_past and the token history (engram) truncated; the draft seeded with the
    kept positions only.
- **Gate: speculative output = plain greedy output, byte for byte**
  (`results/spec-phase1.txt`, study30 placement, draft loaded in both runs so the expert
  placement is the same):

| prompt | tokens | output | tokens per verify step |
|---|---|---|---|
| concurrency (chat) | 300 | identical | 2.78 |
| code-rust | 300 | identical | 4.92 |
| math-proof (thinking) | 502 | identical | 3.80 |
| zh-essay | 378 | identical | 2.17 |

  The first version (without the compressor fix) diverged after ~50 and ~250 tokens.
- No speedup yet by design: the chunk runs token by token, so a step costs the accepted tokens
  plus the rejected ones plus the 26 ms draft. (The timings in the results file are not a fair
  comparison: the plain runs had the draft loaded in shadow mode, drafting after every token.)
  Phase 2 batches the chunk.

## Step 21: batched verification phase 2 - chunk forward, batched expert block

- **Chunk forward** (`Runtime::forward_chunk`, used by `verify`): per-token buffers hold up to 8
  tokens. Attention is split into batched projections (one fp8 weight read for all tokens), a
  per-token core in position order (window K/V, compressor, indexer, attention: each token sees
  exactly the state it would alone) and batched output projections. The head runs through a new
  multi-token bf16 GEMV. `decode()` is the same code with one token.
- **Batched expert block:** router (multi-token f32 GEMV), one dispatch for every token's
  experts, one staging copy, one GPU launch per die over (token, expert) pairs
  (`fp4_moe_chunk`), the shared expert as multi-token fp8 GEMVs, one host wait per layer for the
  CPU misses (still one CPU call per token).
- **Bit-identity, tested per kernel:** `bench-kernels --bitwise` (multi-token f32/bf16 GEMVs:
  head, hc_fn, router, idx_proj, M = 2..8), `bench-expert-pool` (a 6-token chunk with 0..6
  experts per token vs one call per token). Single-token path unchanged (per-layer gate with and
  without placement, end-to-end logits bit-identical). `--spec` output byte-identical to plain
  greedy on the 4 prompts and in every draft-length run.
- **Speed** (`results/spec-draft-length.txt`, 300 tokens, study30, sclk 2; `--spec-n` drafts
  verified per step):

| | plain (no draft loaded) | n=1 | n=2 | n=3 | n=4 | n=5 |
|---|---|---|---|---|---|---|
| chat (concurrency) | **19.9** | 16.4 | 16.8 | 15.3 | 13.8 | 12.1 |
| code (code-rust) | 17.7 | 15.7 | 17.7 | **18.0** | 17.5 | 17.5 |

  Still not a win: a 6-token verify step costs 207 ms (was 267 before the expert block was
  batched): CPU misses 70 ms (~45 per token at study30), hyper-connection kernels 25 (still per
  token), attention core 20 (per token by design), attention output 20 and shared expert 16
  (fp8 at 6 tokens costs ~3x one token: activation decoding per row dominates), router 11,
  head 10, the rest ~26; plus the 26 ms draft.
- Also fixed on the way: an intermittent GPU memory fault at startup came from uploading experts
  straight from the mmap; uploads now go through pinned buffers (4x faster, step 20's commit).

## Step 22: faster draft (phase 3)

- The draft's 5 block positions go through each layer together: multi-token fp8 projections,
  mixes, router, `fp4_moe_chunk` for the routed experts, shared expert and head (one weight read
  per block instead of 5). Attention stays per position after every position's K/V is written.
- The Markov head runs on the GPU, left to right: row gather of the previous token's rank-256
  embedding, bias GEMV, add, argmax (`k_gather_bf16_row`, `k_argmax`: lowest index on ties, as
  the host's `max_element`); one host sync per draft.
- Multi-token GEMV for long matrices (the head, N >= 16384): a wave takes 4 rows (up to 3
  inputs) or 2 rows (more) and loads each input's activations once for all of them. Same
  expression per element (`load_x` + `dotw`), so still bit-identical to the single-input GEMV
  (`bench-kernels --bitwise`); the head for 5 positions 9.8 -> 4.3 ms, for a 6-token verify
  ~4.8 ms.
- Draft 26 -> **13.1 ms**; its outputs (ids, confidences, logits) byte-identical to the previous
  version on the reference sequence. `DS_DRAFT_PROFILE=1` prints its GPU time per part.
- The draft now takes ~70 MB more on die 0 (4 fewer expert slots), which moves a few experts to
  the CPU and so changes the plain output bits, like any placement change; the gate compares
  `--spec` with plain greedy from the same binary and configuration (identical on 4 prompts x 5
  draft lengths).
- Speed (`results/spec-draft-length.txt`; plain = no draft loaded):

| | plain | n=1 | n=2 | n=3 | n=4 | n=5 |
|---|---|---|---|---|---|---|
| chat (concurrency) | **20.8** | 19.2 | 18.8 | 18.2 | 15.7 | 14.2 |
| code (code-rust) | 17.6 | 17.4 | 18.7 | 18.4 | **18.7** | 17.9 |
| math (think) | 20.4 | 19.9 | **20.5** | 19.7 | 18.2 | 16.8 |
| zh essay | **16.6** | 14.3 | 12.6 | 10.6 | 9.1 | 7.7 |

  Roughly break-even: code +6%, math +1%, chat -8%, zh -14%. The verify step (~200 ms for 6
  tokens vs ~48 ms per plain token) still costs too much per extra token; next are the verify
  side's per-token kernels (hyper-connections, fp8 activation decoding) and CPU misses.

## Step 23: batched hyper-connection kernels

- `k_hc_split`, `k_hc_pre_norm`, `k_hc_pre`, `k_hc_post` take a token count: one block (row) per
  token doing exactly the single-token computation, so the bits cannot change; the mixes use the
  multi-token f32 GEMV (already bitwise-tested). Used by the chunk forward, decode (M = 1) and the
  draft.
- Gates: per-layer rows identical (with and without placement), end-to-end logits identical,
  drafts byte-identical, `--spec` identical to plain greedy on 4 prompts x 5 draft lengths.
- Verify step of 6 tokens 207 -> **181 ms** (hc 25 -> 6 ms; the head 9.8 -> 4.9 ms from step
  22's GEMV); draft 12.3 ms.
- Speed (`results/spec-draft-length.txt`; plain = no draft loaded, same build):

| | plain | n=1 | n=2 | n=3 | n=4 | n=5 |
|---|---|---|---|---|---|---|
| chat (concurrency) | **20.5** | 20.2 | 20.4 | 19.8 | 17.3 | 15.8 |
| code (code-rust) | 17.2 | 17.8 | 19.7 | 19.6 | **20.2** | 19.4 |
| math (think) | 21.0 | 21.1 | **22.0** | 21.5 | 19.9 | 18.4 |
| zh essay | **17.3** | 15.1 | 13.5 | 11.4 | 9.8 | 8.3 |

  First clear wins: code +17%, math +5%; chat even; zh -13% (acceptance there is ~1.2 drafts per
  step). What's left in the verify step: CPU misses 68 ms (they grow with the tokens verified),
  fp8 at 6 tokens (attn.out 20 + shared 16 + q 10: activation decoding per row), attention core
  20 (per token by design), router 10.5.

## Step 24: multi-token fp8 GEMV

- At 6 inputs the fp8 GEMV took ~3x a one-input call. Counting instructions: with one row per
  lane group, every row decoded all M inputs again (~240 of ~350 instructions per step).
- Tried and dropped: storing the activations pre-decoded as fp16 (twice the bytes per load;
  slower even at M = 1); bigger blocks for the tile kernel (no gain over 64-lane rows).
- Kept (`fp8_gemv_cfg`, M >= 2): rows split over 8 or 16 lanes -> a new kernel decodes each
  1024-wide tile of the inputs once per block into shared memory as fp16, and every lane reuses
  it for its rows; rows over 64 lanes -> the old kernel. Two rows per lane group (four at M = 8
  over 64 lanes). Same lanes per row and the same per-lane order of k steps and per-element
  expression as one input, so still bit-identical (`bench-fp8 --bitwise`: 63 of 63).
- fp8 time per layer (no engram; `results/bench-fp8-multi.txt`): M=2 427 -> 360 us, M=5
  745 -> 572, M=6 877 -> 623, M=8 1002 -> 903; M=1 unchanged.
- Gates: e2e logits and drafts byte-identical; `--spec` identical to plain greedy on 4 prompts
  x 5 draft lengths. Verify step of 6 tokens 181 -> 171 ms; draft 11.7 ms.

| | plain | n=1 | n=2 | n=3 | n=4 | n=5 |
|---|---|---|---|---|---|---|
| chat (concurrency) | 20.5 | **20.9** | 20.7 | 19.8 | 18.1 | 16.6 |
| code (code-rust) | 17.2 | 18.5 | 19.9 | 19.5 | **20.8** | 20.1 |
| math (think) | 21.0 | 21.8 | **22.2** | 21.3 | 20.7 | 19.4 |
| zh essay | **17.3** | 15.6 | 13.7 | 11.4 | 10.2 | 8.7 |

  Code +21%, math +6%, chat +2%, zh -10%. Over 64-lane rows (attn.out, shared expert, q_a)
  the multi-token fp8 is still ~2x one input; the CPU misses (68 ms of 171) are now the
  largest part of a verify step.

## Step 25: draft length from the confidence head (phase 4)

- **What the head says:** the draft's confidence head (one linear layer per position, unused in
  the official code) is well calibrated as is: among drafts the verifier reached, sigmoid(conf)
  predicts acceptance (draft 0: 0.71 predicted, 0.71 observed; 0.9-1.0 bin: 99% accepted,
  0.1-0.2 bin: 23%); AUC 0.875; refitting the sigmoid gains almost nothing (log-loss 0.390 ->
  0.385). Measured on 6 calibration prompts that are not among the 4 test prompts
  (`results/spec-conf/`, `results/spec-conf-calibration.txt`, `results/spec-conf/spec_conf.py`).
- **Rule** (`--spec` without `--spec-n`): with p_i = sigmoid(conf_i), verify the n in 0..5 with
  the most expected tokens per ms, (1 + p0 + p0 p1 + ..) / (draft + verify(n)). Costs are
  running averages from the run itself, starting at 52 + 28 n ms. No other parameters. n = 0
  is a plain step. Offline replay of the calibration logs: 22.4 t/s vs 18.7 for the best
  fixed n, and above each prompt's own best fixed n on all 6.
- **Backoff:** after a step that chose n = 0, the next 1, 2, 4.. (at most 8) steps are plain and
  skip the draft; a step that verifies a draft resets it.
- `--spec-log FILE` writes per step: drafts verified, accepted, verify and draft ms,
  confidences.
- Gates: output identical to plain greedy on the 4 test prompts (and the calibration ones).

| t/s | plain | best fixed n (step 24) | auto | auto + backoff |
|---|---|---|---|---|
| chat (concurrency) | 20.5 | 20.9 | 22.4 | **22.4** (+9%) |
| code (code-rust) | 17.2 | 20.8 | 21.6 | **21.6** (+25%) |
| math (think) | 21.0 | 22.2 | 23.9 | **24.0** (+14%) |
| zh essay | **17.3** | 15.6 | 16.2 | 16.6 (-4%) |

  The rule picks per prompt what a fixed n cannot: chat verifies 1 draft on most steps, code
  spreads over 1-5, zh chooses n = 0 on most steps (117 of them plain, without a draft). zh
  stays ~4% under plain: steps that verify 1 draft at ~40% acceptance break even, and a plain
  step through verify() may cost more than decode(). Plain runs vary by up to ~7% between
  runs, so differences under ~5% are noise.

## Step 26: measurement on held-out prompts (phase 5)

- **Cost model fix found here:** under the oracle placement the rule verified 1 draft on 158 of
  162 steps (concurrency): the per-n running averages only updated the n that ran, and the
  others kept the study30 prior. Now verify cost is a line a + b n, fitted by weighted least
  squares to the run's steps (decay 0.97 per step) plus a weak prior (52 + 28 n, weight 3
  steps), so every step updates every n. Fitted lines: study30 ~45-68 + 26-36 n ms, oracle
  37.5 + 21.4 n (concurrency), 53.6 + 12.9 n (code). Oracle concurrency 27.0 -> 29.3 t/s; other
  prompts unchanged within noise. All numbers below use it.
- **Held-out prompts** (`results/spec-heldout/`: 8 prompts used by neither calibration nor the
  earlier tests; study30, sclk 2; plain = no draft loaded). Output identical to plain greedy
  (with the draft loaded, same placement) on all 8.

| prompt | plain t/s | `--spec` t/s | | tokens per step |
|---|---|---|---|---|
| tcp-udp (explain) | 17.6 | 20.5 | +17% | 2.1 |
| py-lru (code) | 17.2 | 21.2 | +23% | 2.9 |
| cpp-matrix (code) | 16.8 | 22.4 | +33% | 4.0 |
| sql-report (code) | 16.3 | 20.7 | +27% | 2.8 |
| geometry (math, think) | 17.3 | 22.8 | +32% | 3.4 |
| zh-travel (Chinese) | 15.0 | 16.1 | +7% | 2.0 |
| ja-email (Japanese) | 14.9 | 16.2 | +9% | 2.1 |
| summary-json | 17.8 | 23.6 | +33% | 3.9 |

  Geometric mean +22%; slowest gain on Chinese/Japanese text (the draft guesses those worst).
- **Test prompts** with the final rule: chat 22.7 (+11%), code 21.7 (+26%), math 24.4 (+16%),
  zh essay 16.4 (-5%; plain runs vary by up to ~7%).
- **With a good expert cache** (oracle placement: experts from the prompt's own routing):

| prompt | plain t/s | `--spec` t/s | |
|---|---|---|---|
| concurrency | 24.6 | 29.3 | +19% |
| code-rust | 23.9 | **40.8** | +71% |

  Speculation and the expert cache multiply: misses grow with the tokens verified, so a better
  cache makes longer drafts pay (code-rust verifies 5 drafts on 36 of 67 steps).
- **Verify step of 6 tokens** (`results/spec-profiles.txt`): 171 ms with study30 (CPU misses
  68, attention core 20, attention output 15, shared expert 14, router 10, q 7, hc 6,
  indexer + compressor 11, head 5); 121 ms with the oracle placement (CPU misses 9, GPU
  experts 9).

## Step 27: speculation and the GPU clock (sclk levels 0, 2, 8)

`results/spec-sclk/spec-sclk.sh` at the current sclk level (set by hand): the 8 held-out prompts, plain and
`--spec` back to back, study30, with the 4 dies' power sampled every 100 ms; then the median
6-token verify step. Outputs byte-identical across all three levels (`results/spec-sclk/`).
Means over the 8 prompts (`results/spec-sclk/summary.txt`):

| sclk level (MHz) | plain t/s | `--spec` t/s | spec gain | 4-die power plain / spec | J/token plain / spec | verify step (6 tokens) |
|---|---|---|---|---|---|---|
| 0 (999) | 16.8 | 19.1 | +14% | 168 / 158 W | 10.0 / 8.4 | 184 ms |
| 2 (1204) | 17.8 | 20.3 | +14% | 176 / 165 W | 9.9 / 8.3 | 170 ms |
| 8 (1730) | 19.2 | 22.3 | +16% | 236 / 217 W | 12.4 / 9.9 | 152 ms |

- The clock helps speculation only a little more than plain (+9% vs +8% from level 2 to 8). In
  the verify step the GPU parts scale with the clock (~108 / 98 / 74 ms at levels 0 / 2 / 8:
  attention core 24 / 20 / 15, fp8 projections and shared expert 41 / 35 / 27, router 12 / 10
  / 8), but the CPU expert misses do not (66 / 67 / 73 ms) and are half the step at level 8.
- Level 0 saves ~8 W against level 2 and is ~6% slower: the same energy per token, so level 2
  dominates it. Level 8 costs ~30% more power and ~17-25% more energy per token for ~8-9%
  more speed.
- `--spec` uses less energy per token than plain at every level (the dies draw less and finish
  sooner).
- Expected after the adaptive expert cache: a verify step that is mostly GPU work (the oracle
  placement's 121 ms at level 2), where the clock should be worth ~20-25%.
- Run-to-run noise: plain at level 2 measured 4-10% faster here than in step 26's runs a few
  hours earlier; within one level, plain and `--spec` ran back to back.

## Step 28: placement-invariant expert numerics (cache plan, phase 0): option A is feasible

The question (PLAN.md "Adaptive expert cache"): can an expert give the same bits on the CPU and
on a GPU, so that a cache whose contents depend on timing cannot change the output?

- **The specification** (`src/canon_dot.h`): per 32-block the exact integer sum of (2 w)(2^9 x)
  (weights as integers -12..12, activations as integers up to 2^18; |S| < 2^27), converted to
  float once (round to nearest even) and scaled by a power of two; 16 accumulators per row
  (accumulator l takes blocks l, l + 16, ...), then a fixed xor tree (8, 4, 2, 1). Exact block
  sums are order-free, so each side uses its fastest integer instructions; only the conversion,
  the accumulators and the tree are fixed. The block sum is correctly rounded: at least as
  accurate as either kernel's fp32 chains.
- **CPU** (`canon_dot_rows`): AVX-512 VNNI. Weights decoded to bytes 2 w + 12 by a table,
  activations as three signed 7-bit digits, 3 vpdpbusd per pair of blocks, an integer
  transpose-reduce over 16 blocks, then the 16 accumulators in one register; 4 rows at a time,
  L2 prefetch. A scalar version of the specification (`canon_dot_ref`) is the reference.
- **GPU** (`fp4_moe_canon`): v_dot4_i32_i8 on signed bytes (weights by two byte-permute tables),
  16 lanes per row with the same tree, 2 rows per lane group; `__fmul_rn` / `__fadd_rn` where
  hipcc would otherwise fuse a multiply-add the CPU does not.
- **The activation** (`src/canon_math.h`): a shared `canon_expf` (Cephes, explicit fmaf) and
  correctly rounded division on the GPU; the libraries' expf differ in the last bit.

Results (`results/canon-phase0.txt`, sclk 2):

| check | result |
|---|---|
| CPU vector dot vs scalar specification (gate, up, down rows; 3 layers) | 0 of 2,304 / 2,304 / 5,120 rows differ |
| whole expert block, GPU vs CPU (quantization, gate/up, swiglu, quantization, down, sum; 3 cases) | **0 of 5,120 outputs differ** |
| accuracy vs the double-precision reference | 5.5-6.6e-8, as the current kernel (5.6-6.6e-8) |
| CPU speed (40 layers x 6 experts, 16 threads) | 71.0 vs 67.5 ms (+5%) |
| GPU speed (6 experts, one layer) | 319 vs 283 us (+13%); 370 us (+31%) with 1 row per lane group |

Decision: **A**, within the 15% bound on both sides. Still to do for the runtime (phase 3 of
the plan, alongside the cache): per-expert outputs summed in router-rank order (today each die
and the CPU pre-sum their own experts), the multi-token chunk version, the small-count GPU case
(1-3 experts per die), the gather in `canon_dot_rows` that reads 3 bytes past a row's last
block (harmless inside the file, to be bounded at the tensor's end), and further speed (shared
memory for the activation digits on the GPU).

## Step 29: cache simulation with realistic constraints (cache plan, phase 1)

The question: how much of the oracle placement's speed can an adaptive cache reach when loads
are limited, take time and compete with the CPU, and what policy should decide the loads?

- **Data**: routing logs now cover verify chunks too (log version 2: every forwarded token,
  rejected drafts included, with its forward's number; the last record of a position is the
  committed one). `results/spec-routing.sh` logged the 8 held-out prompts with `--spec` and
  study30, up to 1,024 tokens (5,480 generated tokens in 2,018 steps); every output starts with
  the earlier 300/500-token output (logging changes nothing). Plain decoding of the same texts
  is replayed from the committed tokens; the 30 study logs (plain) are a second set, warm
  started leave-one-out.
- **Simulator** (`results/cache_sim.py`): 6,201 slots (the runtime's, with the draft loaded),
  warm start from study30; a step's slots hit if their expert is resident when it starts; loads
  start at up to R per second of modelled time, evict a victim at once and become resident 1
  step later (sensitivity: 2-8).
- **Time model**, fitted on the 16 measured study30 runs (plain and `--spec`):
  step = 39 + 15 (M - 1) + 10.5 draft (M > 1) + max(0, 0.27 x missed slots - 6.5) ms. The GPU
  part (39 + 15 per extra token) is the oracle placement's verify step by chunk size; the miss
  cost matches step 12's 0.27 ms per expert-token, with 6.5 ms per step hidden under GPU work.
  Error 4.8% rms, within 10% on every run, no bias between plain and spec. (Fitting all four
  numbers on the study30 runs alone confounds the chunk size with the misses and gave either
  `--spec` slower than plain at full hits or plain at full hits far above the oracle's 25 t/s.)
  Loads are shown free (fully overlapped) and charged like one missed slot each (an 18.8 MB host
  read competing for memory bandwidth); phase 2 will measure where between the two they land.

Results, held-out prompts (`results/cache-sim.txt`; est t/s; "charged" in brackets):

| policy | loads/s | hits | load GB/s | `--spec` t/s | plain t/s |
|---|---|---|---|---|---|
| static study30 | 0 | 60.5% | 0 | 18.8 | 17.2 |
| LRU (load on every miss) | 50 | 69.4% | 0.9 | 21.2 (21.0) | 19.5 |
| | 100 | 77.6% | 1.8 | 24.2 (23.5) | 21.8 |
| | 200 | 86.2% | 3.7 | 28.1 (26.7) | 23.9 |
| | unlimited | 94.7% | 8.0 | 33.5 (30.0) | 25.5 (23.5) |
| admit after 3 misses in 256 tokens | 50 | 78.6% | 0.9 | 24.6 (24.3) | 21.4 |
| | 100 | 85.7% | 1.8 | 27.9 (27.2) | 23.7 |
| | 200 | 90.9% | 2.7 | 30.9 (29.7) | 24.9 |
| rebalance every 16 tokens, last 256 | 50 | 83.3% | 0.9 | **26.7 (26.4)** | 23.1 |
| | 100 | 87.5% | 1.9 | **28.9 (28.1)** | 24.1 |
| | 200 | 90.6% | 3.3 | 30.7 (29.3) | 24.6 |

- **The load rate is the knob, and returns diminish fast**: 50 loads/s (0.9 GB/s) already
  gives `--spec` +42% over static, 100 loads/s +54%; unlimited LRU needs ~8 GB/s for +60-78%.
- **Frequency beats recency when loads are limited**: at 50-100 loads/s, LRU spends its budget
  on one-off experts; counting use over the last 256 tokens (rebalance every 16 tokens: the
  most-used non-resident experts replace the least-used residents) gives +2.5 to +5.5 t/s more
  at the same rate. LRU wins only when loads are unlimited.
- **Speculation gains more from the cache than plain decoding**: `--spec` over plain goes from
  +9% (static) to +20% (100 loads/s) and +25% (200), since the CPU misses grow with the chunk
  (more tokens, more distinct experts) while the GPU part grows by only 15 ms per token.
- **Rejected drafts do not pollute the cache**: driving it from committed tokens only changes
  hits by under 0.5 points; the forwarded tokens' hit rate equals the committed ones'. So the
  cache can act on all forwarded tokens and need not wait for the verify result.
- **Latency is cheap at moderate rates**: 1 -> 8 steps costs 0.4 t/s at 100 loads/s (2.2 at
  unlimited).
- On the 30 study logs (plain, leave-one-out) the order is the same, from a higher static start
  (70.6% hits, 19.4 t/s): rebalance at 50-100 loads/s 24.1-24.7 t/s, unlimited LRU 25.5.

Not modelled: the split over dies (die 0 has half the others' slots; a layer's hot experts
could crowd one die), the canonical numerics' cost (+5% CPU, +13% GPU expert kernels, step 28),
and loads' PCIe traffic next to the per-layer staging copies. For phase 2 the target is
100-200 loads/s (1.9-3.7 GB/s); for phase 3 the policy is the frequency rebalance, with the
load rate as the CLI knob (0 = today's static placement).

## Step 30: the load path, measured (cache plan, phase 2)

A load copies one expert (gate, up, down: 3 x 6.27 MB of mxfp4 blocks) from the model's mmap
to a die and unpacks it into a pool slot, on a low-priority stream (`hip/expert_loader.{h,cpp}`:
the staging, `load_expert`, and `ExpertLoader`, one thread per die fed by a queue). Two paths:

- **pinned**: a host memcpy into pinned staging, then the copy (the startup upload's path);
- **direct**: the expert tensors registered with HIP (`hipHostRegister`, read-only; 289 GB in
  6 merged ranges, ~40 s, so on a background thread with pinned loads until it is done), and the
  copy engine reads the page cache itself.

Two details mattered: at most 2 matrices in flight per loader (with an unbounded queue a die's
other copies wait behind the loads, whatever the stream priority: a decode-like step went from
64 ms to 3.2 s), and blocking-sync events (a spinning wait in 4 loader threads cost the CPU
expert kernel ~5% at any rate).

Standalone (`bench-expert-load`, `results/bench-expert-load.txt`, sclk 2):

| | pinned | direct |
|---|---|---|
| throughput, 1 die / 4 dies (1 thread each) | 468 / 1,437 loads/s | 491 / 1,437 loads/s (27 GB/s) |
| loader CPU per load | 2.1-2.8 ms | 1.0-1.1 ms (API calls) |
| CPU expert kernel at 50 / 100 / 200 / 400 loads/s | +14 / +17 / +33 / +102% | 0 / -1 / +6 / +10% |
| decode-like GPU step at 50 / 100 / 200 loads/s | +0.7 / +1.4 / +2.7% | the same |

Throughput is 7-14x the 100-200 loads/s the simulation asks for. The cost is on the CPU: a
pinned load reads and writes 18.8 MB through the same memory the CPU expert kernel streams.
Copying in 1 MB pieces instead of 6.27 MB was no better for the GPU step.

Live (`results/load-test.sh`, `results/load-test/summary.txt`): the runtime with
`--load-test R` keeps 8 spare slots per die and loads random experts into them at R loads/s in
all, as the cache would, while decoding the 8 held-out prompts (study30):

| mode | loads/s | path | mean t/s | vs no loads | output |
|---|---|---|---|---|---|
| `--spec` | 0 | | 20.10 | | |
| | 50 | direct | 20.29 | +0.9% (noise) | identical |
| | 100 | direct | 19.87 | -1.1% | identical |
| | 200 | direct | 19.05 | -5.2% | identical |
| | 100 | pinned | 18.29 | **-9.0%** | identical |
| plain | 0 | | 17.38 | | |
| | 100 | direct | 16.99 | -2.2% | identical |

- **Direct is the path**: at 100 loads/s it costs ~1-2%, pinned ~9%.
- **The cost is at or below the simulation's "charged" column** (step 29: one missed slot,
  0.27 ms, per load: 2.7% at 100 loads/s), so the simulated gains hold: at 100 loads/s the
  frequency policy's +54% (`--spec`) against ~1-2% for the loads.
- 200 loads/s costs 5%; the simulation's gain from 100 to 200 is +6% free / +4% charged, so
  ~100 loads/s is the sensible default and 200 the useful maximum.

(The spec outputs differ from the plain ones here: without the draft, die 0 holds 1,296 experts
instead of 871, a different placement; the gate compares runs with the draft loaded, step 19.
The canonical numerics of step 28 remove this.)

## Step 31: placement-invariant numerics in the runtime (cache plan, phase 3a)

`--canon` makes the runtime's output independent of where the routed experts run, so an
adaptive cache (whose contents depend on timing) cannot change it.

- **Rows instead of partial sums.** Today each die and the CPU pre-sum their own experts, so the
  result depends on the split. With `--canon` every expert writes its own output row: on a die
  `fp4_moe_canon_rows` (the phase-0 kernels, now for chunks of tokens: grid over token and
  expert; rows compact per die), on the CPU `CpuMoeKernel::forward_canon_rows`. Both give the
  same bits (`bench-fp4-moe`: 0 of 5,120 differ).
- **One sum in a fixed order.** The dispatch also records, for each token's router rank, which
  place runs it and its index there; `k_moe_combine` adds shared + the 6 rows in rank order
  (`__fadd_rn`), finding each row from the dispatch counts.
- **Copies sized exactly.** The host already waits for the dispatch lists (for the CPU's work),
  so it enqueues each die's copy back with the exact number of rows, about the same bytes as
  the fast path's one partial sum per token.
- **Cost of the GPU kernel:** batching over experts (each expert's down projection in parallel
  instead of a loop) brought the canonical expert block from +13% to +2% over the fast kernel
  (287 vs 283 us per layer, 6 experts). The end-to-end cost on the held-out prompts: step 32.
- **The fast path is unchanged** (the default; same output as before, checked on a 300-token
  run against `results/spec-sclk/out2`).

Gate (`results/canon-gate/canon-gate.sh`, `results/canon-gate.txt`, 128 tokens, 3 prompts): with `--canon`,
every configuration gives the same output bytes:

| configuration | tcp-udp | py-lru | zh-travel |
|---|---|---|---|
| no placement (all experts on the CPU) | reference | reference | reference |
| study30 | same | same | same |
| oracle placement (code-rust's) | same | same | same |
| study30 on dies 1-3 only | same | same | same |
| study30 + draft, `--spec` (die 0 holds fewer experts) | same | same | same |
| oracle + draft, `--spec --spec-n 5` | same | same | same |

So with `--canon`, speculative decoding also equals plain decoding *without* the draft loaded,
which was impossible before (the draft's memory changes the placement, step 19).

## Step 32: the adaptive expert cache (cache plan, phase 3b)

`--canon --cache-loads R` (`hip/expert_cache.{h,cpp}`): the GPU pools follow the experts in use.

- **Policy** (phase 1's best at limited rates): count each (layer, expert)'s use over the last
  256 forwarded tokens (rejected drafts included, from the dispatch lists the host already
  has); every 16 tokens the most-used non-resident experts replace the least-used residents (a
  swap only if the newcomer was used more); loads start at up to R per second.
- **Protocol** (between forwards, when no GPU work reads a pool): finished loads are published;
  a swap first removes its victim from the routing table (it runs on the CPU from the next
  forward), the table is uploaded, and only then the loader may overwrite the slot. The loader
  (`expert_loader.h`) reports a load once its copy and unpack have completed.
- **Loads only direct:** until the expert tensors are registered (~30-40 s after startup) the
  cache counts and plans but does not load (pinned loads cost ~9%, step 30); `--cache-wait`
  waits for registration at startup.
- **Stress test:** 1,000 loads/s, rebalance every token over 16 tokens: 1,255 swaps in 128
  tokens, output byte-identical to the all-CPU canonical run.

**The canonical cost, found and fixed.** The first live run cost 9-11% (plain 15.69 vs 17.58
t/s), against the kernel benchmarks' +5% (CPU) / +2% (GPU). A profile (median step 56.7 -> 63.2
ms) split it into: the combine kernel, one block per token (+2.6 ms: a single block of 256
threads per layer); and the CPU path (+2.6 ms of compute), whose input digits and per-expert
activation ran on one thread: the runtime's CPU usually has 1-2 misses per layer, where the
benchmark used 6 (`bench-cpu-moe -k`: +8.3% at 1 expert, +6.6% at 2, +5.0% at 6). Both now run
per 32-value block over all threads, and the combine kernel over (elements / 256, tokens):
canonical costs 1-2%, and its CPU kernel is now faster than the fast one at 1-2 experts (-22%,
-14%; the fast path has the same one-thread preparation, a later fix). Exactness unchanged
(vector = scalar specification on every row; GPU vs CPU 0 of 5,120 differ).

Results (`results/cache-test/cache-test.sh`, `results/cache-test/`, 8 held-out prompts, 300 tokens,
study30 warm start, sclk 2; "same" = every output byte-identical to the plain static `--canon`
run, `--spec` included):

| configuration | plain t/s | on GPUs | `--spec` t/s | on GPUs |
|---|---|---|---|---|
| fast kernels, static | 17.78 | 63.5% | 19.97 | 60.8% |
| `--canon`, static | 17.42 (-2.0%) | 63.5% | 19.73 (-1.2%) | 60.8% |
| `--canon --cache-loads 50` | | | 23.73 (+18.8%) | 76.3% |
| `--canon --cache-loads 100` | 20.44 (+15.0%) | 82.3% | 24.51 (+22.7%) | 79.9% |
| `--canon --cache-loads 200` | | | **25.55 (+27.9%)** | 83.8% |

At sclk 8 (`results/cache-test-sclk8/`): fast static 22.19, `--canon --cache-loads 200`
**29.09 t/s (+31%)**, 83.1% on GPUs, outputs identical to the level-2 runs. The clock now
helps `--spec` more (+14% with the cache vs +11% without; step 27 found +9% without, as CPU
misses do not scale with it): the cache turned CPU misses into GPU work.

- **Every prompt gains**, the ones the static placement serves worst most: ja-email 15.7 ->
  22.0 (`--spec`, 100 loads/s), zh-travel 15.9 -> 20.4.
- **Against the simulation** (step 29: 87% hits, ~28.9 t/s at 100 loads/s): live 80% and 24.5
  t/s, in 300-token runs (the simulation used 1,024: the cache adapts for a larger share of a
  short run) and including the canonical cost the simulation did not model.
- **It does not settle in long runs:** each rebalance plans 600-1,700 swaps, more than the rate
  allows before the next one; near the cut-off (~6,200 slots of ~10,000 experts in use) counts
  are 1-3 and noisy. Hysteresis (a newcomer must beat its victim by a margin) is the tuning
  item (PLAN phase 4, deferred until after long context).
- The full placement-invariance gate (`results/canon-gate/canon-gate.sh`) passes again on this code.

## Step 33: where a verify step goes with the cache

`results/verify-breakdown.txt`: 6-token verify steps (`--spec-n 5 --profile`), `--canon`,
sclk 8, the concurrency prompt (chat), medians of the second half of a 256-token run:

| ms per verify step (6 tokens) | static study30 | + cache 200/s |
|---|---|---|
| **CPU experts** (the GPU waiting for them) | **77.6** | **24.8** |
| (host CPU expert compute, partly overlapped) | 85.4 | 32.3 |
| (expert uses per step on GPU / CPU) | 1,156 / 284 | 1,348 / 92 |
| **GPU experts** (visible part; the rest overlaps the shared expert) | 2.9 | 4.2 |
| attention: core (per token, in order) | 15.8 | 15.9 |
| attention: output projection | 11.1 | 11.2 |
| attention: q, indexer, compressor, kv | 15.0 | 15.2 |
| shared expert | 13.4 | 14.4 |
| router + dispatch + sum (per layer) | 10.5 | 10.6 |
| hyper-connections | 4.7 | 4.7 |
| output head | 3.7 | 3.7 |
| engram | 14.6 (cold table pages; ~3 warm) | 2.8 |
| **step** | **172.4** (~160 warm) | **110.8** |
| draft (separate) | 8.8 | 11.6 |

With the cache, a verify step plus its draft is ~122 ms: **the dense part ~78 ms (~64%)**, CPU
experts ~25 ms (~20%), the draft ~12 ms (~10%), GPU experts ~4 ms visible (~3%). Before the
cache the CPU experts were nearly half. So the next levers are the dense part of a verify step
(attention ~42 ms, of which the core runs token by token; the shared expert's fp8 GEMVs ~2x one
token at 6; the per-layer routing with 6 top-k launches), then the remaining CPU misses, then the
draft. The ideas are collected in PLAN.md "Further optimization ideas".

## Step 34: long context in the runtime (PLAN.md "Long context", items 1, 2, 4)

Checked against the official `inference/model.py`, everything the runtime implemented already held
at any position (YaRN only on the compressed layers, rope angles with full-precision cosf/sinf, the
window, compressor groups, engram, the draft's window). What stopped it at 4,096 tokens:

- **Top-k for any number of positions** (`k_topk`): the indexer keeps the best 512 compressed
  positions (up to n = max_ctx on the ratio-1 layers). The old kernel was a bitonic sort of all
  scores in shared memory (at most 4,096). Now one block does a radix select on the scores' order-
  preserving bit patterns (four 8-bit passes give the 512th value and how many of its ties to take),
  then compacts in position order: the output is sorted by position, as the reference sorts its
  `topk` indices, and ties go to the lower index. (Attention now receives the positions in sorted
  order, so outputs with 512-4,096 compressed positions differ in the last bits from before; below
  512 every position is attended and nothing changed: a 300-token run is byte-identical.)
- **Candidate blocks beyond 16,384 positions** (`k_candidate_blocks`, `k_mask_candidates`): layer
  20's indexer scores blocks of 8 positions by their best score (the newest, partly filled block
  pinned in), keeps the top 2,048 with the same top-k kernel, and layers 24, 28, 32, 36 mask their
  scores outside those blocks before their own top-k. Per token of a verify chunk, as the top-k.
- **`--max-ctx`**: the runtime defaults to 65,536 (the original training context; YaRN extends it
  16x) and accepts up to 1,048,576; ~6.4 KB per position on GPU 0 (fp32 compressed caches and
  index keys): ~420 MB at 64k (13 fewer expert slots on die 0), ~6.7 GB at 1M (until the caches move
  to fp8/fp4, open). The CPU path keeps 4,096 and still stops at 16k.

**Gate against the reference's own code** (`ref/check_topk.py` with `bin-hip/test-topk`,
`results/check-topk.txt`): random and indexer-like scores (sums of rectified values), n = 513 to
1,048,576: `k_topk` gives exactly `torch.topk(...).indices.sort()`; `k_candidate_blocks` exactly
`select_candidate_blocks` (copied verbatim); candidates + masked top-k exactly the reference's
two-level selection. Where the 512th value is tied (exact zeros of rectified sums), torch's pick is
unspecified: the selected values match and our tie rule holds. 46 of 46 cases.

**End to end** (`results/long-context/`, fast kernels, study30, sclk 2):

| prompt | tokens | prompt t/s | generation t/s (at position) | output |
|---|---|---|---|---|
| first 24 KB of README.md + a summary request | 7,394 | 16.4 | 17.5 (~7.4k) | accurate summary |
| all of README.md + a summary request | 29,553 | 17.0 | 17.2 (~29.6k) | accurate summary of the whole document |
| short (step 32) | ~20 | | ~18.5 | |

The indexer's cost grows with the context but is still small at 30k (-7%). The prompt is processed
one token at a time: 29.5k tokens took 29 minutes (batched prompt processing, PLAN item 20, is
what fixes that). With `--canon`, the 65,536-token default leaves die 0 with 858 expert slots
instead of 871, and the output is byte-identical to the canonical gate reference.

Not done yet: compressed caches in fp8/fp4; an end-to-end numerical gate at long positions
(step 35); speed against position beyond 30k.

## Step 35: the long-context gate against the reference (20,000 tokens)

The reference run that was expected to take all night (22 minutes for 1,100 tokens) took 42
minutes for 20,000: the 1,100-token run was dominated by fixed costs (materializing the experts
of every layer), not by the tokens. Prompt: the first 20,000 tokens of this file at commit
ddf9b43 (`prompts/ds-completion-readme-ddf9b43.md`, raw, no chat template), then 8 greedy tokens.
That covers both new paths: layers 2-19 pick 512 of 10,000 positions (the old kernel held 4,096),
layers 20-39 512 of 20,000, after layer 20 kept 2,048 of 2,500 candidate blocks. Peak memory of
the reference: ~500 GB, mostly freed-but-kept heap (the block inputs it keeps are 34 GB).

**End to end** (`ds-test --runtime --e2e`, `results/compare-readme20k-ref-vs-rt.txt`): argmax
agrees on 9 of 9 steps (": batched hyper-connections, batched"), mean KL 2.2e-2 (hello, short
context: 1.8e-2). The large KLs (4.6e-2, 6.0e-2, 7.8e-2) are the steps where the reference itself
is unsure (top-1 probability 0.14-0.36); where it is sure, KL is 1e-6 to 5e-4.

**Per layer, teacher-forced** (`results/rt-readme20k.txt`): attn_out errors 3-10e-2 at the
prompt's last 32 positions and at every decode step, ffn_out 3-13e-2, the same levels as readme1100
(3.6-7.6e-2; both against the real bf16 reference, whose own rounding sets the floor). Expert sets
agree on 93% of decode layer-tokens (readme1100: 94%).

**Indexer picks** overlap the reference's with Jaccard 0.85-0.94 (readme1100: 0.97-0.99). Not
comparable: at 1,100 tokens layers 2-19 picked 512 of 550 positions, almost all of them. Whether
the differences are near-ties was checked against the reference's own scores: `ds_ref.py
--scores` records what each indexer hands to its top-k, `ds-test --dump-topk` our picks, and
`ref/check_topk_ties.py` ranks every pick we make that the reference did not
(`results/topk-ties-readme20k.txt`):

| layer | Jaccard | extra picks per query | their rank in the reference's order: median / p99 / max | gap below its 512th score (fraction of its top-512 range): median / p99 / max | outside its candidate blocks |
|---|---|---|---|---|---|
| 2 | 0.907 | 24.9 | 547 / 738 / 890 | 0.1% / 0.9% / 1.3% | - |
| 8 | 0.936 | 16.9 | 536 / 655 / 972 | 0.3% / 1.9% / 3.8% | - |
| 14 | 0.941 | 15.6 | 533 / 672 / 776 | 0.5% / 3.1% / 5.6% | - |
| 20 (source) | 0.923 | 20.4 | 540 / 692 / 996 | 0.5% / 2.5% / 4.2% | - |
| 24 | 0.853 | 40.8 | 566 / 946 / 1428 | 0.3% / 1.8% / 3.2% | 92 of 1,632 |
| 28 | 0.919 | 21.6 | 543 / 704 / 822 | 0.4% / 2.2% / 3.6% | 8 of 864 |
| 32 | 0.914 | 23.1 | 544 / 731 / 997 | 0.6% / 3.5% / 6.0% | 10 of 924 |
| 36 | 0.925 | 20.1 | 538 / 754 / 902 | 0.7% / 4.8% / 7.1% | 23 of 804 |

(40 queries per layer: the prompt's last 32 positions and the 8 decode steps.) Every pick we make
that the reference did not lies just past its cutoff (median rank 533-566 of 10,000-20,000), less
than 1% of the top-512 range below its 512th score in the median: near-ties, which the reference's
bf16 scores (32 heads summed in bf16) and our fp32 ones break differently. Before the consumers no
pick falls where the reference could not pick at all (no visibility or masking bug); on layers
24-36 a few do, the blocks layer 20 itself ranked differently near its 2,048-block cutoff.

Tooling fixed on the way: `ds-test --runtime` compared the prompt step only for goldens that keep
every position (with `--keep-last` it skipped all but h_in: each key now uses its own kept rows);
`ds-test --max-ctx` (default 65,536 with `--runtime`, as `ds-completion`).

## Step 36: prompts from a file, and the reasoning effort

`-f prompt.txt` reads the prompt from a file (as is). `--effort N` sets `--think`'s reasoning
effort, 1-100 or `low` / `high` / `max` (50 / 75 / 100); until now it was fixed at 75, the
official default. The prompt string is the one `encoding/encoding.py` builds
(`encode_messages(..., thinking_mode="thinking", reasoning_effort=...)`): for a one-line question
at `--effort max`, 39 tokens on both sides. First long-reasoning run (the person's, not logged;
`--spec --canon --cache-loads 200`, sclk 6, effort max): 9,813 tokens of reasoning and answer at
31.7 t/s. Its prompt took 5 minutes for 192 tokens because the model's pages had been evicted by
the step 35 reference runs (~500 GB) and were read from disk on first use; warm, the prompt runs
at its usual ~15 t/s.

## Step 37: the prompt in chunks (PLAN item 20, stage 1 and the first part of stage 2)

The prompt went through the runtime one token at a time (~19-25 t/s): a 30k-token document took
half an hour. Every change below keeps the output byte-identical to token by token
(`results/prefill/prefill-gate.sh`, `results/prefill/gate.txt`).

- **Chunks through the batched forward.** `Runtime::prefill` runs all but the last prompt token
  through `forward_chunk` (the path speculation verifies with) without the output head, then
  `decode()` for the last. The dense projections are bit-identical per token at any batch size
  (step 20), the attention part still runs token by token inside the chunk, so the window ring
  and compressor state end up exactly as after per-token decoding. First version (chunks of 8
  through verify + commit): 7,384-token prompt 19.4 -> 24.5 t/s plain, 17.8 -> 27.6 with `--spec`.
- **Chunks of up to 512** (`--prefill-chunk N`, default 512 = `Runtime::kChunk`). The
  fp8 and f32/bf16 matrix-vector kernels take at most 8 inputs, so larger chunks call them in
  slices of 8 (each row's result does not depend on M). The per-token buffers grew (~1 GB on die
  0: 1,254 expert slots instead of ~1,300). That changes the fast path's bits through the
  placement, so the gate compares with `--canon` across builds, and fast chunk 1 against 512
  within one build.
- **Profile** (`--profile` now also sums the prompt's chunks): CPU experts were 53% of the time,
  0.25 ms per expert-token, one token at a time even inside a chunk.
- **CPU experts batched** (`CpuMoeKernel::forward_batch`): a chunk's (token, expert) pairs grouped
  by expert, every expert's rows read once for all its tokens, per pair exactly the per-token
  arithmetic. The fast kernel tiles 4 rows x 4 tokens (an input block loaded once for 4 rows, a
  weight block decoded once for 4 tokens); the canonical one decodes a row once for all tokens.
  `bench-cpu-moe --batch T` (`results/prefill/bench-cpu-moe-batch.txt`, 6 experts per layer,
  outputs compared bit for bit, none differ):

| tokens per expert | fast, one at a time | fast, batched | canonical, one at a time | canonical, batched |
|---|---|---|---|---|
| 1 | 0.31 ms | 0.32 ms | 0.27 ms | 0.28 ms |
| 8 | 0.23 | 0.097 | 0.22 | 0.173 |
| 16 | 0.21 | 0.086 | 0.21 | 0.185 |

  (ms per expert-token.) One token is bound by memory (18.8 MB per expert at ~70 GB/s); batched,
  the fast kernel is bound by its own arithmetic (three fp32 operations per 32 products, fixed by
  its numerics), the canonical one more so (three integer digit passes per block).

**Where a prompt token goes now** (`results/prefill/profile.txt`, 1,989 tokens, chunks of 512;
the clock level of that sitting is uncertain, 2 or 6): 33.6 t/s (from ~20 token by token;
at sclk 2 in the gate: 35.0 vs 16.8 t/s fast, 26.3 vs 17.4 with `--canon`, whose CPU kernel
gains little from batching): CPU experts 15.7 ms per token, while the GPUs wait;
the GPU's own work ~15 ms (attention core 5.0, fp8 projections ~7.5: 8-input kernels, router,
indexer, compressor). Next (PLAN item 20): overlap the CPU experts with the GPU's work on the
other half of a chunk, then an fp8 matrix-multiply kernel for many tokens and a batched
attention core.

Found on the way: with `--cache-loads`, the first ~90 s of a run stall every GPU call, while the
loader registers the 289 GB of expert tensors (`hipHostRegister` blocks the other HIP calls);
after a memory-heavy job it also pages the model back in. A short prompt then "takes" 90-300 s
(step 36's slow prompt was mostly this, not only the page cache). Open (PLAN).

## Step 38: CPU experts overlapped with the GPU's work on the prompt

After step 37 the GPU and the host took turns: the GPU waited for the CPU experts (~16 ms per
prompt token), then the host waited for the GPU (~15 ms). A prompt chunk now runs as two halves
A and B, each layer split at the point the routed experts start (`block_pre`: everything up to
the dies' experts and the shared expert; `block_post`: the CPU's experts onwards):

    pre(L, A)  pre(L, B)  post(L, A)  pre(L+1, A)  post(L, B)  pre(L+1, B)  ...

The host computes A's CPU experts while the GPU runs B's attention, and B's while the GPU runs A's
next layer. The causal order holds (B's attention at L follows A's). `set_half` points every
per-token buffer at the half's first token; each half has its own residual-stream pair (h / h2
swap per sublayer) and its own events; per-die outputs are per token, so B's experts never
overwrite A's results before they are copied back. On the way: the staging copy to the host
moved the expert lists of all 512 chunk tokens every layer, also when decoding one token; now
only the forward's own tokens. `--no-overlap` turns it off.

`results/prefill/overlap.txt` (sclk 2; outputs identical with and without overlap, and with
`--canon` identical to the token-by-token build):

| prompt | fast, no overlap | fast, overlap | `--canon`, overlap (no overlap: step 37) |
|---|---|---|---|
| 364 tokens | 37.2 t/s | 54.2 t/s | 46.2 (30.7) |
| 1,989 tokens | 34.8 | 51.6 | 40.0 (26.3) |

~3x over token by token (16.8 t/s). Profile (1,989 tokens, 40.6 s): the host computes CPU experts
for 33 s, the GPU is busy ~34 s and waits for the host only 6 s, so both sides are now the limit:
the GPU's attention core 10.1 s, shared expert 6.5 s, attention output 5.5 s (8-input fp8 kernels),
router, indexer, q and compressor 1.7-2.9 s each; the CPU's ~256 tokens per half give each expert
~2-3 tokens. Next: an fp8 matrix-multiply kernel for many tokens and a batched attention core on
the GPU; larger chunks for the CPU.

## Step 39: an fp8 matrix-multiply kernel for prompt chunks

The fp8 projections ran as 8-input matrix-vector calls (64 per 512-token chunk). `fp8_gemm` takes
any number of inputs with the same arithmetic per output as `fp8_gemv`: the same lanes-per-row
split (`fp8_lpr(N, K)`, a function of the shape), each lane's 16-code steps in the same order, the
same shuffle tree, so every result is bit-identical to a one-input call. Free to choose: rows per
lane group (r), inputs per tile (mt), the K tile. A block decodes a tile of mt inputs into shared
memory once (the 64-lane GEMV decoded every input again per row group); the K tile is at least one
lane stride so every lane has a step in every tile (a 512-code tile left half of the 64-lane rows
idle). Built-in: r = 2, mt = 8 (sweep in `results/prefill/bench-fp8-gemm.txt`); 8-lane rows (q_b)
gain nothing and stay with the GEMV. Not yet tuned further: 96 registers per lane (2 waves per
SIMD), ~4-6 TFLOPS of ~26; software pipelining made it slower (more registers).

| tensor (512 inputs) | 8-input slices | fp8_gemm |
|---|---|---|
| attn_q_a, attn_kv | 5.3, 2.1 ms | 1.9, 0.8 ms (2.7-2.8x) |
| attn_output_a / _b | 16.6 / 16.7 | 10.2 / 11.3 (1.5x) |
| ffn_gate_shexp / down | 6.4 / 2.9 | 3.3 / 2.3 (1.3-1.9x) |
| engram_kv | 56.7 | 42.8 (1.3x) |

All bit-identical (bench, and end to end: `results/prefill/gemm-e2e.txt`: `--canon` against the
token-by-token build, fast chunk 512 against chunk 1). In the prompt (1,989 tokens): shared
expert 6.5 -> 1.9 s, attention output 5.5 -> 3.5 s, the GPU's busy time ~34 -> ~27 s; prompt 51.6
-> 57.1 t/s fast, 40.0 -> 40.5 with `--canon`: the CPU's experts (30 s of 36) are now the limit.

The options for prompt processing from here (and an estimate of when streaming the CPU's experts
to the GPUs beats computing them on the CPU: from ~512-token chunks, clearly above ~1,000) are in
PLAN.md, "Prompt processing: where it stands and the options" (P1-P9).

## Step 40: tuning the fp8 matrix-multiply kernel (PLAN P8)

Three sweeps (`results/prefill/bench-fp8-gemm-tuning.txt`, 256 inputs, every configuration
bit-identical to one-input calls) of knobs that leave each output's arithmetic alone:

- **A minimum of blocks per CU** (`__launch_bounds__`, caps the registers): helps the 8- and
  16-lane shapes at 2 rows x 16 inputs and 3 blocks per CU (q_b 1.0 -> 1.3x, indexer q_b 1.4 ->
  1.8x, shared down 1.3 -> 1.6x over 8-input slices). Kept as their built-in choice.
- **Capping the unroll of the input loop**: much slower everywhere (the accumulators then need
  dynamic register indexing). Dropped.
- **Inputs decoded once per call into global memory** instead of once per block into shared
  memory (each input tile was decoded again by every row block, 160 times for q_a): not faster.
  Decoding the inputs was not the limit. Dropped.
- **Scales from the cache instead of shared memory** (lets 16-input tiles of 64-lane rows fit two
  blocks per CU): 64-lane rows at 16 inputs 1.35 -> 1.97x, still below 8 inputs (2.8x); 16-lane
  rows slower. Dropped.

What is left: at sclk 2 (1,204 MHz) the best configurations reach ~20% of `v_dot2` peak; the
instruction mix (weight decode, scale multiply, shared-memory reads around each 8-`dot2` chain)
caps it near ~40%. End to end nothing changes (52.8-57.1 t/s over three runs, the spread is the
CPU's expert time, 30-32 s): the CPU's experts set the pace (PLAN P2/P4/P5).

## Step 41: the canonical CPU kernel tiled for prompt chunks (PLAN P5)

Batched, the canonical kernel (exact integer block sums, `canon_dot.h`) cost 0.17-0.19 ms per
expert-token, twice the fast one: like the fast kernel before step 37's tiling, it took one row
at a time and re-read every token's activation digits (15 KB each) per row, mostly from L2.
`canon_dot_rows_multi` now takes 2 rows per pass: per 16-block group both rows' decoded weights
go to a 1 KB buffer in L1 (they do not fit in registers next to the 2 x 8 partial sums), each
token's digits are loaded once for the two rows, the tokens go in blocks of 8 (their digits for
a group then stay in L1; at 16+ tokens it was slower than at 8 without). Per (row, token) the
same steps, so bit-identical. 3 rows per pass: no better.

`results/prefill/bench-cpu-moe-batch.txt` (ms per expert-token, batched; no layer differs):

| tokens per expert | 1 | 8 | 16 | 32 |
|---|---|---|---|---|
| canonical, step 37 | 0.28 | 0.173 | 0.185 | |
| canonical, now | 0.30 | 0.139 | 0.145 | 0.142 |
| fast (unchanged) | 0.32 | 0.088 | 0.088 | 0.077 |

End to end with `--canon` (`results/prefill/canon-e2e.txt`, output identical to the token-by-token
build): 364 tokens 46.5 -> 53.6 t/s, 1,989 tokens 40.4 -> 48.8 t/s. The canonical kernel is still
~1.6x the fast one: 3 integer digit passes and 2 shifts per block pair on one port, against 3
fp32 operations on two.

## Step 42: stream the CPU's experts to the GPUs for the prompt? Measured routing, modelled cost (PLAN P1)

Step 41 left the prompt limited by the CPU's experts. Whether loading them to the GPUs instead
pays depends on how many tokens each non-resident expert gets per chunk: a load costs a fixed
~0.7 ms of host-link time per expert (1,437 loads/s over the four dies, step 30), the CPU a weight
read plus a cost per token. Routing logs of two long prompts (README prose, 7,369 tokens; C++ code,
11,286) and `results/prefill/prefill_stream_sim.py` model three policies per chunk and layer: all on the
CPU (today, on the overlap's half-chunks), all streamed, and a hybrid (the most-used non-resident
experts streamed, the rest on the CPU, split so the two take equally long; they run in
parallel).

Calibration: on the same README prompt (`--profile`, 58.5 t/s) the runtime's CPU experts took
14.4 ms per token where the benchmark-based model says 8.7: the benchmark routes every token to
the same 6 experts, the runtime pays for uneven counts, grouping and per-layer synchronization.
The model's CPU costs are scaled by that 1.65. `results/prefill/stream-sim.txt`:

| chunk | non-resident experts per layer | tokens each | CPU, today | all streamed | hybrid (share streamed) |
|---|---|---|---|---|---|
| 256 | 82-89 | 6-7 | 16.6-19.5 ms per token | 9.0-9.7 | 4.1-4.4 (45%) |
| 512 | 109-116 | 9-11 | 14.4-16.9 | 6.0-6.3 | 2.8-3.0 (47%) |
| 1,024 | 136-141 | 15-18 | 12.7-15.0 | 3.7-3.8 | 1.8-1.9 (49%) |
| 2,048 | 156-161 | 24-29 | 11.5-13.7 | 2.4 | 1.2 (51%) |

(fast numerics; canonical: CPU 22-27 ms at 512, hybrid 3.0-3.2; at 1,000 loads/s the hybrid at 512
is 3.4-3.6.) One long document uses fewer experts than the per-token average suggests: ~110 of the
~220 non-resident ones per layer at 512, with ~10 tokens each (estimated before: ~6).

So at today's chunk size the hybrid brings the expert side from ~15 to ~3 ms per prompt token in
both numerics, and the GPU's own work (11.3 ms per token measured here) becomes the limit: ~58 ->
~80 t/s fast, ~49 -> ~80 canonical. A design constraint: layer L + 1's routing depends on layer L's
output, so loads cannot run a layer ahead; they start when a half-chunk's routing is known and
overlap the other half's attention, as the CPU's experts do today. The expert side needs no
tensor parallelism (each die takes whole experts; all four dies count because each card's x16
link carries its share of the loads). Splitting the dense part (TP2 within an XGMI pair, or a
layer pipeline) is the lever after that. Caveats: the load rate was measured alone; the CPU
calibration is from one prompt; direct loads need the registration stall fixed (P3).

## Step 43: the registration stall, found and fixed (PLAN item 30, P3)

With `--cache-loads`, a run's first ~90 s did nothing: the loader registers the 289 GB of expert
tensors with HIP (`hipHostRegister`, for direct loads), and a 13-token prompt took 92 s. The
profile put the time in groups that are microseconds of GPU work (`attn.q` 27 s, `ffn.router`
26 s, `engram.fetch` 22 s): the GPU idled, waiting for the host thread to submit.

`bin-hip/bench-register` (`results/prefill/bench-register.txt`) tested the hypotheses in turn,
registering 8 GB of a model shard per run (a fresh region each: pages pinned once pin again
faster) while probes run:

- **Does registration block other HIP calls?** No: a kernel + two small copies + an event
  synchronize kept their ~0.04 ms round trip (worst 3.5 ms) even with the whole range in one call.
- **Does it block page faults on the model?** No: a reader of another, not yet mapped shard kept
  13-16 GB/s (kernel 6.10 handles faults under per-area locks).
- **Does it block `mmap` / `munmap`?** Yes: one 1 MB map + unmap waited up to **1.7 s** while
  8 GB registered in one call. A registration holds the process's memory-map lock for its whole
  duration (~2.7 GB/s), and anything that maps or unmaps memory (malloc of a large block, the HIP
  runtime's own allocations) waits for it. The runtime registered ranges of up to ~48 GB, so its
  host thread stalled for many seconds at a time.

| piece | longest mmap + munmap during the registration |
|---|---|
| whole 8 GB | 1,696 ms |
| 1 GB | 328 ms |
| 256 MB | 93 ms |
| 64 MB | 49 ms |

The loader now registers 64 MB pieces with a short pause between them. A copy may not span two
registrations ("invalid argument"), so `load_expert` splits a matrix's copy at piece boundaries
(the split copies run at full speed: 13.4 vs 13.6 GB/s). `results/prefill/register-stall.txt`:
the same short prompt with the cache now takes 0.86 s (was 92 s), and generation during the
registration runs at full speed (17.3 t/s, `--canon` plain). With `--cache-wait` the cache loads
as before (2,429 loads in a 300-token `--spec` run, GPU share of the experts 65.6% -> 81.8%),
output identical to the run without the cache. Load throughput is unchanged (1,440 loads/s over
the four dies, `results/prefill/bench-expert-load-pieces.txt`). The registration itself still
takes ~95-135 s, now in the background; the cache starts loading only after it.

## Step 44: streaming the CPU's experts during the prompt, tried and dropped (PLAN P2)

Built as step 42 proposed, behind a flag: per half-chunk and layer, the CPU's most-used experts
loaded into spare GPU slots and computed there, the rest on the CPU, the split by the calibrated
cost model; canonical rows scattered into the places the CPU's rows would have had, so the
combine and the output stay the same. It was correct (with `--canon` every run byte-identical to
the token-by-token build) and reached 65.3 t/s on the 1,989-token prompt, against 48.8 without
it (`results/prefill/stream-attempt.txt`). But the model's assumption failed: loads ran at 1.9-2.4
ms each instead of the benchmark's 0.70, and finished mostly after the CPU's share, so the
host waited for them (16-22 s of a 30-36 s prompt):

| stage | prompt t/s (`--canon`) | per load |
|---|---|---|
| without streaming (step 41, sclk 2; today at sclk 6: 48.7) | 48.8 | - |
| streaming, direct loads | 55.5 | 2.27 ms |
| the home die left out | 48.8 | 2.36 |
| loader pipelined (no wait per request) | 55.9 | 2.25 |
| CPU kernel on 12 threads | 56.0 | 2.25 |
| the loads' streams at high priority | 65.3 | 1.87 |

(Steps 42-44 ran at sclk 6, set before that session; the prompt is CPU-bound, so the clock
level hardly changes these numbers.) What limits it is contention inside the dies: a load is a copy and an unpack kernel, and the
unpack queued behind the die's own compute kernels (raising the loads' priority was the one
change that helped). Separate copy and unpack streams with more staging buffers was the next
step; the attempt was stopped there. Dropped (the person's decision) as too complicated for its
gain: it needs spare slots, a second loader, a per-layer schedule and per-half buffers, and its
benefit depends on load timing under contention that a standalone benchmark does not show. The
code was removed; registration in pieces (step 43) stays.

## Step 45: the CPU expert kernel ran 1.6x slower in the runtime than in its benchmark: -O2

Step 42's calibration found the runtime's CPU experts 1.65x slower than the benchmark-based
model. Measured in place (`forward_batch` now times its phases; `--profile` prints them):
gate/up and down were 29 of 31 s, the grouping, inputs, activations and sums ~1.7 s, so the
time was in the kernels. Ruled out one at a time (`results/prefill/o3.txt`):

- **The workload** (32% of a half-chunk's experts have one token, 26% two or three; the
  benchmark had 6 equal groups): `bench-cpu-moe --replay LOG` runs exactly the runtime's CPU
  pairs of a logged prompt: 0.111 ms per pair, against the runtime's 0.18 on the same pairs.
- **The overlap with the GPU's work:** `--no-overlap` the same per pair (0.165).
- **Thread placement:** one OpenMP thread pinned per core, the same (0.157).
- **The build:** the benchmark is compiled with `-O3`, the runtime binaries with the common
  `CXXFLAGS`, `-O2`. At `-O2` GCC does not fully unroll the tiled kernels' small loops over their
  accumulator arrays, so the accumulators live in memory.

`CXXFLAGS` is now `-O3` for every binary. In place (sclk 6, set before this session):

| 1,989-token prompt | -O2 | -O3 |
|---|---|---|
| fast | 55.5 t/s (0.161 ms per pair) | **76.0 t/s** (0.107) |
| `--canon` | 48.7 t/s (0.187) | **56.7 t/s** (0.156) |
| `--canon`, 364 tokens | 53.6 (step 41, sclk 2) | 61.5 |

No output changed: the canonical prompts are byte-identical to the token-by-token build, the
fast prompt to the `-O2` build, generation in both modes too (its one-token kernel was not
affected: 19-20 t/s either way), and the canonical placement gate passes with all 18 outputs
identical to the committed ones (`results/canon-gate.txt`). At sclk 2 the fast prompt may be
somewhat lower than 76 t/s: with the CPU this much faster, the GPU's own work (~13.6 ms per
prompt token at sclk 2, step 39) gets close to setting the pace.

## Step 46: chunks of 1,024: slower, reverted (PLAN P4)

The idea (step 37's reasoning): twice the tokens per chunk gives each CPU expert twice the tokens
per half-chunk, so fewer weight reads per pair. Measured on the 7,369-token README prompt
(`results/prefill/chunk1024.txt`, sclk 6): fast 78.6 -> 73.8 t/s, `--canon` 62.8 -> 54.9. The CPU's
cost per pair barely moved (0.114 -> 0.107 ms fast): since step 45 the kernel is limited by its
arithmetic per pair, not by reading the weights, so sharing a read across more tokens saves
little. Meanwhile the overlap gets coarser (the GPU waited 16.5 s for the CPU instead of 8.8), and
die 0 holds 12 fewer experts. `kChunk` stays 512.

## Step 47: no momentum needed in the draft-length rule; a one-page timing summary

**Momentum?** Should the draft-length rule (step 25) trust speculation more after recent
successes? Only if past success predicts acceptance beyond the draft's own confidence head. On the
step-25 calibration logs (every draft verified; 1,443 reached drafts, 6 prompts;
`results/spec_momentum.py`, `results/spec-momentum.txt`), adding the previous step's accepted
fraction, its surprise, or a running average to a fit on the confidence improves the fit on its own
data by a hair and makes predictions for left-out prompts slightly worse (log-loss 0.3872 without,
0.3879-0.3896 with). Within confidence bins, acceptance after a poor and after a good step differs
little and in both directions. The head reads the main model's last layers at the current
position, so an easy stretch of text already shows in its confidence. Not added. (Short runs
without the cache; long reasoning runs are not checked yet.)

**[TIMING.md](timing.md):** where the time goes in generation and in the prompt, on one page, with
what a millisecond is worth (~0.25 t/s per ms of a speculative step) and what-ifs (a 1 ms draft:
+11%; both prompt sides 2x faster: 76 -> ~150 t/s).

## Step 48: speculation with the cache, measured per step; a regression since step 37 fixed

`scripts/spec-measure.sh` runs the 8 held-out prompts and one long reasoning prompt with
`--spec --canon --cache-loads 200 --cache-wait --spec-log`; `scripts/spec_analysis.py` reads the
per-step logs (`results/spec-measure-sclk6/`, sclk 6). All 8 held-out outputs are byte-identical
to step 32's plain static `--canon` runs.

| prompt | t/s | tokens per step |
|---|---|---|
| tcp-udp | 26.2 | 2.16 |
| py-lru | 29.3 | 3.12 |
| cpp-matrix | 30.6 | 4.35 |
| sql-report | 28.5 | 3.66 |
| geometry | 33.5 | 4.11 |
| zh-travel | 23.7 | 1.70 |
| ja-email | 25.0 | 2.03 |
| summary-json | 26.9 | 3.50 |
| **mean** | **28.0** | |

(Step 32: 25.6 at sclk 2, 29.1 at sclk 8.)

- **The confidence head stays calibrated** in live runs with the cache: predicted vs observed
  acceptance 0.53/0.51, 0.71/0.70, 0.85/0.87, 0.98/0.99 by bin, within 0.04 per run.
- **The rule is near the best choice per step:** 94% of a hindsight lower bound (29.3 vs 31.2
  tokens per second of step time, pooled; 91-96% per run). The bound takes, per step, the number
  of drafts that turned out to be accepted, at the run's own fitted cost.
- **Momentum again adds nothing** (step 47's test: 0.2649 without, 0.2655 with).
- **The verify cost follows the cache:** in the long prompt the verify step falls from ~94 to
  ~57 ms over the first ~150 steps as the cache warms. The fitted lines with the cache are
  38-77 + 11-21 n ms.

**The long reasoning prompt loops.** Its greedy output repeats "What about (45,0). What about
(0,45)." from ~800 tokens on to the 3,000-token limit, with correct reasoning before it.
Checked as a possible bug (`results/spec-loop-check.txt`):

- plain decoding gives the same bytes, so speculation and the cache are not the cause;
- the build from before the prompt-processing work (73b6891) gives the same bytes, so nothing
  since has changed it;
- the independent CPU path (ggml, fast numerics) diverges early on a near tie, then does not
  loop;
- given the GPU's own text up to the loop as a prompt, both the CPU path and the runtime
  continue with the same loop.

It is the model's greedy behaviour on this prompt; the official evaluations sample at
temperature 1.0, and sampling is a non-goal here. One trap on the way: the prompt prefix must end
where the generated token did. With a trailing space (a separate token), both implementations
continued without the loop.

**A regression since step 37, found by this measurement.** The first run of these prompts was
~10% slower than step 32 at the same acceptance. Builds compared on the same prompt and clock
(`results/engram-copy-fix.txt`): with the cache, the build from before the prompt work did
26.5-26.9 t/s, the current one 25.6-25.7. The cause: `fetch_engram_rows` copied all `kChunk`
token rows of every engram slot to the GPU each step, 512 rows since step 37 for a step that
needs 1-6. Copying only the forward's rows: 26.1-26.4 t/s, output identical (the rest, ~0.5 ms
per step, is die 0's ~70 fewer expert slots). The byte gates could not catch this: the output
never changed, only the time.

## Step 49: a decode profile with speculation and the cache, and what launches cost

`results/decode-profile-sclk6.txt` (sclk 6, `--spec --canon --cache-loads 200 --cache-wait
--profile`, medians of the second half of a 300-token run, by tokens verified per step;
`scripts/profile_verify.py`):

| ms | chat, 2 tokens | chat, 4 tokens | code, 6 tokens |
|---|---|---|---|
| **step** | **61.8** | **91.2** | **133.6** |
| the GPU waiting for the CPU's experts | 15.7 | 19.6 | **50.2** |
| attention core (per token) | 5.5 | 11.3 | 17.6 |
| attention output projection | 7.2 | 13.2 | 11.7 |
| shared expert | 5.5 | 9.6 | 10.2 |
| router | 4.0 | 6.2 | 8.2 |
| q, compressor, indexer, kv | 9.0 | 12.6 | 15.8 |
| hyper-connections, head, engram, dispatch, sum | ~11 | ~12 | ~13 |
| waiting for the other dies' experts | 3.7 | 4.2 | 3.9 |

Even with the cache warm (87% of expert uses on GPUs), the CPU's experts are again the largest
item: a 6-token code step has ~185 of them, ~0.3 ms each. Most serve one token, so the kernel is
bound by reading 18.8 MB per expert: ~63 GB/s, about half this machine's DDR4 peak (~140 GB/s).

**Launches:** `results/hip_count_shim.c` (an LD_PRELOAD counter) counts ~2,450 kernel launches
per plain decode step and ~3,000-3,900 per verify step (draft included); `bin-hip/bench-launch`
measures ~2.2-2.5 us per launch back to back (~11.5 us for a launch plus a synchronize). So
launches cost at most ~7-12% of a step, and part of that overlaps work.

Levers by size (code / chat steps): the CPU's expert misses (38% / 25%: fewer misses, cheaper
misses); a batched attention core for verify chunks (~10% / ~4%); a batched router (~4%); kernel
fusion or graphs (at most 7-12%); the small-batch fp8 kernels (~5%). The ROCm 5.7 profiler
installed cannot trace the 6.3.4 runtime ("no ROCm-capable device"), hence the shim.

## Step 50: the CPU's misses: a cheaper kernel, a tuned cache, and how they cost per layer

Step 49 put the CPU's expert misses first. Three changes and one measurement, all at sclk 6,
every output byte-identical to step 32's plain `--canon` run:

**The kernel's preparation, in parallel** (`src/cpu_moe.cpp`): the input's quantization and the
activation (SwiGLU, quantize, permute) ran on one thread between the two matrix passes; they now
run in blocks of 8x32 values over all threads, in both `forward` and `forward_batch` (bit-identical:
each block's math is unchanged). `results/cpu-moe-parallel-act.txt`: one token, one expert 17.6 ->
11.6-13.7 ms per 40 layers (2 experts 26.7 -> 21.0-24.5); batched output unchanged (0 layers
differ). End to end ~+2.5%.

**The cache's settings** (`results/cache-tuning-sclk6.txt`): two prompts at 200, 400, 800 loads
per second, then the rebalance period and the window at 800. Faster loads let the cache follow
the routing (the actual rate stays ~300/s: the ranking, not the limit, decides how many it
swaps); rebalancing every 8 tokens adds a little more; a 128-token window does not. On the 8
held-out prompts (`CACHE="..." scripts/spec-measure.sh`):

| t/s, sclk 6 | step 48 (200 loads/s, period 16) | + parallel activation | + 800 loads/s, period 8 |
|---|---|---|---|
| tcp-udp | 26.22 | 26.93 | 27.75 |
| py-lru | 29.25 | 29.66 | 31.82 |
| cpp-matrix | 30.60 | 31.78 | 34.96 |
| sql-report | 28.52 | 29.13 | 30.19 |
| geometry | 33.53 | 34.26 | 36.32 |
| zh-travel | 23.67 | 24.27 | 25.62 |
| ja-email | 24.98 | 25.56 | 27.46 |
| summary-json | 26.89 | 27.89 | 28.18 |
| **mean** | **27.96** | **28.69 (+2.6%)** | **30.29 (+5.6%; +8.3% total)** |

Recommended now: `--canon --cache-loads 800 --cache-period 8` (the defaults are unchanged, so
older commands reproduce).

**Misses per layer** (`results/miss-histogram-sclk6.txt`; `--profile` now prints, per token
count of the forward, how many distinct experts each layer computed on the CPU, the CPU's time
and how long die 0 waited). Does a single miss hide behind the GPU's work? Barely:

| distinct CPU experts in the layer | code, 4-6 tokens: share of layers | CPU ms | die 0 waits ms |
|---|---|---|---|
| 0 | 7.9% | | |
| 1 | 15.8% | 0.475 | 0.328 |
| 2 | 16.4% | 0.750 | 0.614 |
| 3 | 14.6% | 1.039 | 0.907 |
| 4 | 11.1% | 1.343 | 1.245 |
| 5-7 | 16.0% | 1.879 | 1.807 |
| 8+ | 4.7% | 2.860 | 2.791 |

A layer costs ~0.1 ms for having misses at all plus ~0.27 ms per distinct expert: linear, no
penalty for clustering. The overlap is 0.05-0.15 ms because the work alongside is short: the
shared expert on die 0's main stream (~0.1-0.15 ms) and each die's routed experts (~0.1-0.3 ms,
step 51's trace) all finish while the CPU is still on its first expert. So the total number of
misses is the target (the hit rate), not their spread over layers.

## Step 51: a trace to look at: `--trace FILE`

`--trace FILE` (implies `--profile`) writes a Chrome trace of every step; open it in
ui.perfetto.dev. Tracks: steps (drafts, verify steps), the host thread (per layer the wait for
the staged block and the CPU's experts, with distinct experts / pairs / tokens as arguments), die
0's main stream (a "layer N" span per layer with the profile groups nested under it; engram
before layer 0 and the head after the last stay outside), die 0's expert stream and dies 1-3 (each
die's experts per layer, copies included; in generation with distinct experts / pairs / tokens as
arguments: per layer the dies' and the CPU's pairs add up to 6 x tokens in both traces). GPU events are placed on the host clock where the two are known to meet: die 0 (both streams)
at each layer's host wait for the staged routing lists (the smallest bound of the step), dies 1-3
by waiting for a reference event on their idle streams at the step's start. Checked on both
traces: die 0's wait for the CPU ends 31-69 us after the CPU's experts (the upload), dies 1-3
start 9-28 us after the host has the lists, and no expert span ends inside another layer. (The
first version used the time the step's first event was issued: die 0's track came out 0.3-0.4 ms
early, putting layer 13's experts inside layer 14. The prompt's chunks still use it: their two
halves make the per-layer bound ambiguous.) `results/trace/` holds the two runs gzipped
(chat and code, 300 tokens; Perfetto opens `.json.gz`; download them raw, not GitHub's file page).
A layer on die 0 takes a median 1.6 ms on chat (p90 2.7) and 2.5 ms on code (p90 4.0). Cost:
~7% of speed (first written as 1-3%, against the wrong baseline; README step 58); outputs
identical. (Right after a reboot runs are ~15% slower until the model's
files are back in the page cache: the CPU's experts are read from them.)

A 4-token code step, layers 0-2: the CPU 1,380 / 804 / 489 us, die 0 waiting 1,313 / 614 / 404
us, the four dies' experts 152-318 / 184-348 / 178-343 us, all starting together after routing.

## Step 52: prefetching the next layer's CPU expert? Not predictable enough

While die 0 runs the next layer's attention the CPU is idle for ~1-2 ms; it could read the next
layer's most likely CPU expert into its caches (18.8 MB vs a 22 MB L3; a correct guess would save
~0.15 ms of the ~0.3). Measured first (`--profile`, `results/prefetch-prediction-sclk6.txt`): how
often a guess made before the layer is among its actual CPU experts:

| tokens in the forward | layers with CPU experts | cache's top-1 non-resident | any of its top 3 | previous forward's top CPU expert |
|---|---|---|---|---|
| chat 1 | 38% | 17% | 29% | 20% |
| chat 2-3 | 66% | 20% | 34% | 16% |
| chat 4-6 | 82% | 28% | 42% | 22% |
| code 4-6 | 90% | 23% | 41% | 20% |

The CPU's experts are the long tail the cache did not keep, so they are the hardest to guess: at
~25% a prefetch would save ~1% of a step while evicting useful data on every wrong guess. Not
built (the bar set beforehand was ~60%). The measurement stays in `--profile`
(`ExpertCache::top_nonresident`).

## Step 53: the router's top-k in one launch

The code trace showed the router (`ffn.router` on die 0) at 72 us per layer for one token and
+26 us per extra token: 202 us at 6, more than die 0's own experts. Its matrix is small (384 x
5,120 f32, 7.9 MB, one pass for all tokens: 18 us); the time was the top-6 selection, one launch
per token in a row, each a single 64-lane wave on a 64-CU die, and each lane looping over 16
candidates (sized for 1,024 experts) where this model has 6. Now one launch for all of a forward's
tokens (one wave each) and the per-lane count sized to the expert count; the same comparisons in
the same order, so the same bits. Main model and draft both (`k_router(..., M, id_stride)`).

`results/router-batched.txt` (sclk 6): top-6 for one token 22.2 -> 12.2 us; 6 tokens 75.2 -> 12.4.

Held-out generation (`results/spec-measure-sclk6-cacheloads800cacheperiod8-router/`, the page
cache warm): mean **30.29 -> 31.69 t/s (+4.6%)**, every prompt +3-7%, every output identical to
step 32's. The prompt (`results/prefill/router-batched-ab.txt`, against a build of the previous
commit, alternating): +1% at 364 tokens, +2-3% at 1,989, +4.3% fast / +2.6% `--canon` at 6,106
(87 / 68 t/s); outputs identical, and the prompt gate's `--canon` chunks still equal the saved
token-by-token output.

**Cold page cache:** the first measurement after a reboot came out 5-15% slow on the prompts not
run since: only 18 of shard 8's 189 GB were cached, and the CPU's experts and the engram rows are
read from the mapped files. `cat ~/llms/UD-Q8_K_XL/*.gguf > /dev/null` (508 GB, ~3 min) before
measuring; `fincore` shows what is resident.

## Step 54: experts chosen together: some affinity, nothing to place by

Could co-selection guide the split over the CPU and the dies (`results/coselect.py`,
`results/coselect.txt`; the 30-prompt study's logs, generated tokens)?

- **Within a token**, per layer, pairs common enough to judge: the median pair is chosen together
  0.33x as often as independent choices would, p99 7.3x, the strongest 51x; pairs at >= 3x carry
  27.5% of all co-selections, >= 10x 5.2%. Affinities, but no tight clusters.
- **Neighbouring tokens:** 6 consecutive tokens need 21.1 distinct experts per layer, shuffled
  25.5 (17% fewer; 2 tokens 9%): verify steps already get this.
- **Dealing the GPU-resident experts to the dies** against co-selection (fitted on half the
  prompts, scored on the other; same experts, same count per layer and die) vs today's
  round-robin: -0.0 to -0.3% per layer; even a perfect balance of every step would gain only
  0.8-3.1%, since a layer with CPU experts waits for the CPU. On the CPU, grouping would save at
  most the fixed ~0.1 ms of a layer with misses (step 50).

**A finding on the way:** a die's expert time per layer (fitted on the code trace's spans) is
~90-100 us + **~30 us per (token, expert) pair**, almost nothing per distinct expert (1-7 us):
an expert used by 3 tokens costs ~3x one. (I took this for the weights being read once per
pair; step 55 tried sharing them and found the per-pair cost is mostly elsewhere.)

## Step 55: an fp4 expert kernel that reads each expert once: tried, reverted

Step 54's fit said a die pays ~30 us per (token, expert) pair and almost nothing per distinct
expert, and I read that as the weights being read once per pair (~20 us of HBM each). The
attempt (`results/fp4-grouped/`: numbers and `attempt.patch`): a one-block kernel sorts a
chunk's (slot, pair) keys on the device (die 0 launches before the host sees the lists), and
grouped gate/up and down kernels load each weight block once and apply it to the group's tokens,
4 at a time, with every (row, token) computed by the one-pair kernel's operations in its order.
The rows were bit-identical in every case (`bench-fp4-moe`'s new chunk test against the old
kernels).

Speed, 8 tokens: -21% when they all share 6 experts, **+23%** when they hardly share; real
steps (~1.5-2.5 pairs per distinct expert on a die, the code trace) sit near break-even. Two
probes of the hypothesis: more rows per 16-lane group (each activation load shared by more rows)
is slower (244 -> 281 -> 322 us for one token's 6 experts at 2 / 4 / 8 rows), and decoding each
weight block once for the group (more registers) is slower still (+50% without sharing). So the
weight reads are not what a pair costs; the per-pair work is the canonical kernel's own
arithmetic and latency, and without a working profiler (step 49) the next guess would be a
guess. Reverted: the gain does not pay for a sort kernel and two kernel variants. The die
expert time is off the critical path in most layers anyway (step 50).

## Step 56: the CPU's verify-step experts: schedule, pages and CPU settings, measured and dropped

A verify step's CPU experts run in `forward_batch`: pairs grouped by expert (each expert read
once for all its tokens; 83% serve one token), then all experts' gate + up rows in one parallel
phase (32-row tasks handed out dynamically), the activation, then the down rows. In the code
trace that was 0.34 ms per expert (gate + up at 62 GB/s, down at 55) against a read-only control
of 82-93 GB/s (~0.21 ms): ~35-40% headroom, ~7% of a code step if half of it were closed. Three
candidates, measured with a new `bench-cpu-moe --decode D` (D tokens per call, each its own
fresh expert, as a verify step's misses; `results/cpu-decode/`):

- **Static schedule** (each thread a contiguous range of rows, so its 16 KB-ahead prefetch runs
  in its own rows; the dynamic schedule hands the next rows to another core): 15-22% faster per
  expert at D = 2-6, the same bits. But 2.2-2.6x slower on prompt chunks (`--replay`: groups of
  1 to hundreds of tokens), and slower than dynamic after a 1.5 ms idle gap between calls (the
  runtime's wait for the GPU): 0.46 vs 0.33 ms at D = 6.
- **2 MB pages** (a copy of 4 layers' experts with `MADV_HUGEPAGE`; the model's mapping uses 4 KB
  pages, where the hardware prefetchers stop): no change for the kernel or the control.
- **CPU settings** with the gap: one worker per core (`OMP_PLACES=cores OMP_PROC_BIND=spread`) and
  spinning workers (`OMP_WAIT_POLICY=active`) did not help; the performance governor brought
  static level with dynamic, and with C6 also disabled static kept its 16-18% lead (0.254 vs
  0.304 ms at D = 6).

End to end with the performance governor and C6 off (`runtime-ab.txt`, outputs identical): static
28.5 / 36.1-36.4 t/s vs dynamic 28.7-28.8 / 36.3-36.4 on tcp-udp / cpp-matrix, and the settings
themselves gave nothing (28.94 / 36.46 with the defaults, step 53). The runtime has company the
benchmark lacks (the cache's loader threads, ~300 loads/s, and the host thread driving the GPUs);
a static split waits for its slowest thread, so a guess is that a worker sharing a core with them
cancels the gain. Not pursued: the runtime keeps the dynamic schedule and no flag; the benchmark
keeps the switch (`--static`) and the decode mode (`--gap-us`, the 2 MB copy, the control). The
CPU settings were reverted.

Still open: a call with one expert costs ~0.6 ms in the benchmark under every setting, about
0.25 ms more than per-expert streaming explains: fixed per-call work (wake-up, four barriers, the
grouping's allocations), worth finding before anything else on the CPU side.

## Step 57: a verify step's one-token expert groups on the one-token routine

Step 56 left a puzzle: a call with one expert cost ~0.6 ms, ~0.25 ms more than streaming 18.8 MB
explains. `bench-cpu-moe --decode` now splits a call into its phases and sets the one-token
kernel and an empty parallel region beside it (`results/cpu-decode/per-call.txt`). There is no
fixed overhead (the team's fork and join: 3 us; grouping, inputs, activation: ~0.03 ms): the
**down phase** took 0.32 ms for 6.3 MB, longer than gate + up's 12.5 MB, and the one-token kernel
did the whole expert in 0.34 ms. The batch path ran every group through `canon_dot_rows_multi`,
written for many tokens per row: 2 rows per step (the one-token routine: 4) and each block's
decoded weights stored to an L1 buffer and read back per token, a round trip that buys nothing
for one token, which is 83% of a verify step's CPU groups.

One-token groups now take `canon_dot_rows` (the multi routine's header promises the same bits;
`--batch 1` and `--batch 3` against one token at a time: 0 of 40 layers differ). Per call: 1
expert 0.622 -> 0.405 ms, 2 experts 0.776 -> 0.616, 6 experts 1.786 -> 1.656. Groups of 2-4 tokens
on the one-token routine once per token: within noise of the multi routine (+3, -7, +4%), not
kept. Plain one-token steps already used the one-token kernel.

Held-out generation (`results/spec-measure-sclk6-cacheloads800cacheperiod8-nx1/`): mean
**31.69 -> 32.03 t/s (+1.1%)**, code and structured prompts +0.9 to +1.5%, tcp-udp flat; outputs
identical. Smaller than the per-call gain because many layers have no CPU experts and part of the
CPU's time hides behind the GPU's. Only the canonical path changed (the fast path's
`dot_range_multi` is the analogue, unmeasured).

## Step 58: traces of today's build, and what tracing costs

`results/trace/` regenerated with the build of step 57 (same commands, sclk 6; outputs identical;
alignment as in step 51: die 0's wait for the CPU ends 31-69 us after the CPU's experts). What
measuring costs, the same two prompts (step 57's untraced run, then `--profile`, then `--trace`):

| t/s | untraced | `--profile` | `--trace` |
|---|---|---|---|
| tcp-udp | 28.86 | 27.33 (-5.3%) | 26.79 (-7.2%) |
| cpp-matrix | 36.90 | 34.66 (-6.1%) | 34.46 (-6.6%) |

Most of it is `--profile` itself (an event per group on die 0, ~70 per layer, read back after
every step, and the per-layer miss and prediction bookkeeping); the trace's own work (the dies'
events, the per-step clock anchors, the spans) adds 0.5-2%. Step 51 had put the trace at 1-3%,
comparing its traced runs (26.2 / 32.9 t/s) with nothing measured alike; the step-50 untraced
runs (27.8 / 35.0) show the same ~6% then. A trace's times are therefore a few percent long, and
its proportions hold. TIMING.md now points at the traces.

TIMING.md's generation and prompt sections were still the step 25-46 numbers (sclk 2 and 8, the
cache at 200 loads/s, before the router and CPU-routine fixes); they are now from this build at
sclk 6 (`results/timing-sclk6/`: the verify steps' and the 1,989-token prompt's `--profile`
breakdowns). A code step: 12 ms draft + ~109 ms verify for 4.5 tokens (36.9 t/s), a chat step
10 + ~65 ms for 2.2 (28.9 t/s); a 6-token verify step is attention 39%, the other dense parts
24%, the CPU's experts 22%, the draft 10%, the dies' experts 5%. On the prompt the router went
from 1.1 to 0.2 ms per token, leaving the GPU side (9.6 ms) just under the CPU's (10.4).


## Step 59: the cache's counting: decay, hysteresis and the threshold, simulated and checked live

The cache counts each expert's uses over the last 256 forwarded tokens and, every 8 tokens, swaps
the most used non-resident experts (at least 2 uses) for the least used residents. Would decayed
counts (each use +1, every token multiplying all scores by 2^(-1/half-life)) or hysteresis (a
newcomer must beat its victim by a margin) do better? `results/cache_sim.py --decay` (step 29's
simulator with `half_life`, `margin` and `min_count`; its time model is the sclk-2 fit, so
policies are compared, not absolute t/s): `results/cache-decay/sweep.txt`, `threshold.txt`.

At 800 loads/s, rebalance every 8 (est. t/s with loads free / charged like a missed expert):

| policy | held-out `--spec` | study prompts, plain |
|---|---|---|
| window 256, min 2 (today) | 92.9% hits, 6.9 loads/token, 32.2 / 30.4 | 93.7%, 5.6, 25.3 / 24.4 |
| window 128 or 512 | 92.7-92.8%, 32.1 / 30.4 | 93.6%, 25.3 / 24.3-24.5 |
| decay, half-life 128-512, min 1.5 | 92.8-93.0%, 32.1-32.3 / 30.3-30.5 | 93.6-93.7%, 25.3 / 24.3-24.4 |
| decay, half-life 128-512, min 1 | 93.3-93.5%, 8.2-9.7 loads, 32.5-32.6 / 30.1-30.3 | 93.8-94.1%, 25.3-25.4 / 24.1-24.3 |
| window 256, min 1 | 93.6%, 10.6 loads, 32.7 / 29.9 | 94.2%, 9.8 loads, 25.4 / 23.8 |
| margin 1 / 2 / 4 | 92.8 / 91.6 / 89.0%, 32.2 / 31.4 / 29.8 free | 93.7 / 92.7 / 90.6%, 25.3 / 25.2 / 24.8 free |

- **Decay is the window again.** At first it looked worse (91.1-91.9%), but "at least 2" is a
  stricter bar for decayed scores; with the bar matched, every half-life lands within 0.4 est.
  t/s of the window. Window length (128-512) does not matter either.
- **Hysteresis only costs.** Margins cut loads by up to 55%, but every load they skip was a
  useful one: even with loads charged, no margin is best. These runs are up to ~1,000 tokens;
  very long ones are not covered by the logs.
- **The threshold moves hits**, +0.5-0.7 points at min 1 for 50-75% more loads, and the
  simulator cannot say whether that pays. Checked live (`--cache-min N`, new, default 2;
  `results/cache-decay/live-min.txt`, outputs identical): tcp-udp 28.84 / 29.20 t/s at min 2,
  28.65 / 28.67 at min 1 (on GPUs 87.7 -> 88.7%, loads 3,200 -> 5,200); cpp-matrix 37.01 / 37.03
  vs 36.72 / 36.79 (86.1 -> 87.7%, 3,700 -> 5,470). Loads are not free: min 2 stays.

The cache serves ~93% of expert uses in simulation (86-88% live); the rest are experts no
counting predicts. More GPU slots, not a different policy, is the lever left on this side.

## Step 60: where GPU memory goes

The runtime now prints a memory ledger at startup: each GPU's used memory (`hipMemGetInfo`, the
driver's view, so allocator rounding and contexts are counted) after each phase of the
constructor. `results/gpu-memory/` holds it at `--max-ctx` 4096, 16384 and 65536 (the
recommended command, `-n 1`); a chart of it: a private dashboard ("GPU memory ledger"). In GB:

| phase | GPU 0 | GPU 1-3, each |
|---|---|---|
| context | 0.22 | 0.07 |
| dense fp8 weights | 6.85 | |
| small weights (embeddings, output head 1.3, norms) | 1.90 | |
| activations, scratch (512-token chunks) | 0.80 | |
| sequence state at 4k / 16k / 64k | 0.04 / 0.12 / 0.43 | |
| draft (DSpark: 7.2 its 384 mxfp4 experts, ~0.5 fp8 dense, ~0.3 the rest) | **8.02** | |
| expert path buffers | 0.13 | 0.32 |
| expert slots | 15.6 (831 slots at 4k) | 33.2 (1,765) |
| free (the 0.75 GB reserve) | 0.75 | 0.76 |
| total | 34.34 | 34.34 |

- **Experts take 84% of the four GPUs' memory** (115 of 137 GB, 6,126 slots at 4k).
- **Long context is cheap**: 64k instead of 4k costs 0.39 GB, 21 slots (6,126 -> 6,105). The
  compressed caches are sized for 1/4 or 1/128 of the positions; fp8 for them (step 59's
  candidate lever) would win back almost nothing.
- **The draft is the largest item besides the main model's experts**: 8.0 GB on GPU 0. (First
  written here as bf16 weights that fp8 could halve; the loader already repacks its dense
  matrices to fp8 exactly and its experts are mxfp4, README step 61.) 7.2 GB of it are the draft's
  own 3 x 128 routed experts, the size of 384 expert slots. Next come the dense fp8 weights
  (6.85) and the bf16 output head (1.3).

## Step 61: the draft's memory, corrected; nothing cheap to free

Step 60 proposed the draft in fp8. Reading its loader (`hip/dspark.cpp`): its attention,
shared-expert and `fc` matrices are already repacked from bf16 to fp8 at load (exact in 32 x 32
blocks), and its routed experts are mxfp4, as the main model's. Of its 8.0 GB, 7.2 are those 384
experts, all resident. Freeing them would mean computing them elsewhere: on the CPU a draft step
(5 tokens x 3 experts x 3 layers) would add up to ~12 ms to its ~10-12, and an adaptive cache
shared with the main model's experts would keep them anyway (they are used every step). Left as
is. So GPU memory is experts (the main model's and the draft's) plus ~10 GB of dense weights and
buffers on GPU 0.

## Step 62: the output head through LDS

The draft's profile (`DS_DRAFT_PROFILE=1`, cpp-matrix) put its output head first: 3.5 of ~13 ms
per call, the main model's bf16 head (129,280 x 5,120, 1.32 GB) read for the draft's 5 tokens at
~375 GB/s. The same kernel computes a verify step's logits. Expert parallelism for the draft was
weighed and set aside: its experts are 2.1 ms of the 13, a cross-die exchange per layer would
take back half, and moving them off GPU 0 frees no memory in total.

`bench-kernels --bitwise` (`results/head-lds.txt`) showed why the head was slow from 4 inputs:
each wave of the multi-input GEMV re-read every input's activations from L2 for its 2 rows.
`gemv_head_m_kernel` (bf16, >= 16,384 rows, one K chunk): a block of 8 waves (16 at 8 inputs)
loads each 512-element step of all inputs' activations into LDS once; each lane then applies the
same `dotw` to the same k in the same order, so the logits are bit-identical (28 of 28 cases
against the single-input kernel). Head time at 2-8 inputs: 1838 / 1964 / 2882 / **3340** / **4035**
/ 5589 / 7701 -> 1732 / 1836 / 1969 / **2231** / **2467** / 2718 / 3119 us (5 = the draft, 6 = a code
verify step).

Held-out generation (`results/spec-measure-sclk6-cacheloads800cacheperiod8-head/`): mean
**32.03 -> 32.48 t/s (+1.4%)**, code and structured prompts +1.7 to +2.1%, outputs identical. The
draft's Markov head stays token by token: each token's bias needs the previous argmax.

TIMING.md has a section on the cache's background loads: what one costs (~2 ms of one GPU's copy
engine, 1,437 loads/s over the four), how many the cache starts (310-465 loads/s, ~11-12 per
token in this step's runs, from their `expert cache:` lines), and what they cost generation
(steps 30, 59).


## Step 63: the next layers' experts from this layer's router input

Each layer changes the hidden state a little, so layer L's router input passed through layer
L+j's router may already say which experts L+j will choose. `DS_ROUTE_AHEAD=K` (a study mode,
generation only) runs, at each layer L, the routers of layers L..L+K on L's router input (the
same top-6 rule with each layer's bias) and at the step's end compares the guesses with what
each layer chose, including the experts it had to compute on the CPU (residency as it was when
the layer routed). `results/route-ahead/route-ahead.sh`, the 8 held-out prompts, `results/route-ahead/`
(`pooled.txt`; outputs identical):

| j layers ahead | chosen experts in the guess's top 6 / 12 / 24 | CPU experts among the guess's top 1 / 3 / 6 not on a GPU | the cache's top 1 / 3 / 6 by use (step 52's guess) |
|---|---|---|---|
| 0 (check) | 100 / 100 / 100% | 69.3 / 98.3 / 100% | 9.9 / 19.8 / 27.6% |
| 1 | 71.6 / 86.0 / 92.1% | **45.0 / 71.3 / 81.6%** | 10.0 / 20.0 / 27.8% |
| 2 | 64.7 / 79.4 / 87.5% | **38.4 / 62.0 / 73.2%** | 10.1 / 20.2 / 28.1% |
| 3 | 59.5 / 74.0 / 83.4% | 33.4 / 54.6 / 66.0% | 10.2 / 20.3 / 28.2% |
| 4 | 56.3 / 70.4 / 80.4% | 30.9 / 50.4 / 61.3% | 10.2 / 20.4 / 28.3% |

(604,320 chosen experts, 64,441 of them on the CPU, over 816 steps.) The approximation holds for
this model and fades slowly: one layer ahead 72% of the chosen experts are in the guess's top 6,
four layers ahead still 56%. For the CPU's experts, the ones a prefetch would need, three
guesses one layer ahead catch 71% and two layers ahead 62%, against 20% for the cache's counts.
(A first run on two prompts read the residency at the step's end, after the cache had already
published that step's loads; the numbers above take it at routing time.)

What it could serve: a prefetch to the CPU's caches one layer ahead (top-1 right 45% of the
time; an expert nearly fills the L3, step 52) or loads to a GPU two or more layers ahead (a load
takes ~2 ms, a layer 1.6-2.5 ms) within the links' budget: step 64 simulates the second.

## Step 64: prefetching the CPU's experts to the GPUs from the lookahead, simulated

A load takes ~2 ms of one GPU's link (~2.9 with the cache's own loads), a layer 1.6-2.5 ms: a
guess must be acted on two or more layers ahead. `results/route-ahead/prefetch_sim.py` replays the 8
prompts' logs (`DS_ROUTE_LOG`, step 63): per step and target layer, a policy picks up to B
experts from the guess made j layers earlier, a load goes to the least busy of 4 links and is
issued only if it can land before the layer routes (the logged routing times, scaled to the
runs without the study), a landed expert takes itself off that layer's CPU time (0.10 + 0.27 ms
per expert, at least 0.25 ms of GPU work), and each load costs 0.036 ms of the step (measured,
step 59). `results/route-ahead/prefetch-sim.txt`; savings against the untraced generation time:

| policy | best setting | loads per step | CPU experts covered | time saved |
|---|---|---|---|---|
| perfect knowledge (the bound) | 3 / 4 layers ahead | 42 / 49 | 62 / 72% | **9.0 / 10.0%** |
| votes: tokens whose top 6 hold it, not on a GPU | 3 ahead, 4 per layer | 50 | 24% | **2.5%** |
| score + use counts (lambda 0.05-0.2), not on a GPU | 3 ahead, 2 per layer | 48 | 23% | 2.4% |
| score, not on a GPU | 3 ahead, 2 per layer | 48 | 22% | 2.2% |
| score, a resident pick wasted | 4 ahead, 8 per layer | 38 | 22% | 2.7% |

One layer ahead is too late (a first run that queued every load landed 1-6% of them); two
layers ahead the links fit ~24 timely loads per step and the bound is 5.4%; three to four give
the time, but those guesses are weaker (half of the top-3 non-resident ones wrong), and wrong
loads take link time from right ones, so 4-8 picks per layer do worse than 2. The policies land
within 0.3% of each other; use counts barely reorder the guesses (the experts not on a GPU are
the rarely used ones, with similar low counts). The simulation is optimistic (free transient
slots; the logged layer times are those without prefetching, and faster layers shorten the
windows), so a real gain would likely be 1-2%, for a scheduler sharing the links with the
cache, transient slots and per-layer timing. Not built.

## Step 65: two quick checks for decode: the fp8 projections and the host

After step 62 a 6-token code step was attention 39% (the core 15%), the other dense parts 24%,
the CPU's experts 22%, the draft ~9%. Two cheap checks before the larger items
(`results/decode-next/`):

**The fp8 projections at several inputs** (`fp8-multi.txt`): from 3 inputs the 64-lane-per-row
tensors jump (attention output A 58 -> 101 -> 122 us at 1 / 3 / 6, B 85 -> 150 -> 155, the
shared gate 20 -> 36 -> 45, engram 206 -> 315 -> 462): each lane group decodes every input's fp8
codes again, as the shared-memory variant (used for 8-16 lanes) avoids, but a 4-wave block of
64-lane rows covers too few rows to pay for it. Bit-identical options: rows per lane group (R)
by M (3-4 inputs: -10 to -25% on the large tensors; 6: today's R = 2 is best), the shared-memory
kernel in 8-wave blocks (better at 3-4, worse at 6: `fp8-lds64.patch`, not kept), the prompt's
many-input kernel (slower at 2-6). Other lane splits are faster but fix a different order of
additions, changing every output. So ~1% on chat-sized steps, nothing at 6; not done.

**Does the GPU wait for the host?** (`host-lag.txt`; `--trace` now prints, for generation, the
lag between the host issuing each group and GPU 0 starting it). Most groups start 100 us to
1 ms after their issue: the host is ahead. Starts within 30 us of the issue (the GPU had run
dry) are almost all the step after each layer's wait for the CPU's experts, which the CPU time
already counts. The rest, an upper bound: 4.7% on chat, 2.9% on code, mostly before `engram`
(the host computes the engram rows per layer, ~2%) and `ffn.add` (1-2% on chat). Launch overhead
is not the limit (HIP graphs would not help); the host's own work is, and little of it.

The batched attention core for verify chunks is the large item left (~5-8% on code steps).

## Step 66: the batched attention core, stage 1: a ring of window + chunk

A verify chunk runs each layer's attention token by token (`attn_core`: rope, the KV into the
window ring, the compressor and indexer, the attention, the inverse rope), so a 6-token step
pays 6 launches of an attention kernel whose ~160 blocks hardly fill the GPU (39-94 us each,
17.7 ms per step in `attn.core`). The plan (PLAN, "batched attention core"): (1) a larger ring,
(2) the per-token work in phases with the small kernels batched, (3) one attention launch per
chunk, (4) the indexer batched.

The obstacle to batching is the ring: 128 slots, so a chunk's later tokens overwrite positions
its earlier tokens still need. It is now window + `kChunk` = 640 slots per layer (0.07 GB more),
position p at slot p mod 640. The attention kernel still takes window key j as the position
pos - ((pos - j) mod 128), so every token sees the same keys in the same order, now at slot
ps mod 640. Verify's ring backup and restore are gone: a rejected draft's slot is written again
by the token that takes its position before any window reads it, and what it overwrites
(positions 640 back) no window reads.

`results/attn-batch/stage1.txt`: the prompt gate passes (`--canon` chunks of 512 against the
token-by-token baseline, fast 1 vs 512, 1,200 and 6,000 bytes); a 6,106-token prompt with
`--canon` gives the same bytes as a build of the previous commit (fast mode differs: GPU 0
holds 4 fewer expert slots, and fast numerics follow the placement, step 31); the 8 held-out
prompts are identical to step 32 at a mean 32.58 t/s (32.48 before: the backup copies, ~0.3%).

## Step 67: stage 2, the attention in phases

`attention()` now runs a chunk's attention in phases: (A) every token's rope of q and its window
KV into the ring, one launch each for the chunk (`k_rope_m`, `k_kv_finish_m`, the same
per-element arithmetic with the token as the grid's second dimension); (B) token by token the
compressor and the indexer (`attn_prep`: a compressor group completed mid-chunk makes a
compressed position only the later tokens count; each token's key count and top-k are its own);
(C) each token's attention; (D) the inverse rope, one launch. The stage-1 ring makes (A) safe.
`results/attn-batch/stage2.txt`: the prompt gate passes; a 6,106-token prompt is identical to the
stage-1 build in both numerics; the 8 held-out prompts are identical to step 32 at a mean **33.25
t/s** (32.58).

## Step 68: stage 3, one attention launch per chunk

The attention kernel takes the token as its grid's third dimension: up to 8 tokens per launch
(`k_attn_decode_m`; a struct by value carries each token's compressed-key count and top-k
list), each token's blocks exactly a one-token launch's (the same 32-key chunks in the same
order; blocks past a token's last chunk exit), the combine likewise per token; a prompt chunk
runs in groups of 8 (the scratch: 8 x 2.6 MB). The one-token call is the same kernel with one
token. `DS_ATTN_CHECK=1` also runs every token alone and compares: 0 of 14,400 tokens differ in a
`--spec` run (2,880 launches) and 0 of 245,480 in a 6,106-token `--canon` prompt
(`results/attn-batch/stage3.txt`).

| | before stage 1 | stage 3 |
|---|---|---|
| held-out mean, sclk 6 | 32.48 t/s | **34.33 t/s (+5.7%)** (cpp-matrix 37.6 -> 41.4) |
| a 6-token verify step (`--profile`) | 108.2 ms | 96.3 ms |
| its attention core | 17.7 ms | 7.8 ms |
| 1,989-token prompt, fast / `--canon` | ~83.5 / 59.5 t/s | 93.3 / 63.0 t/s |
| 6,106-token prompt, fast / `--canon` | 87.2 / 68.2 t/s | 96.7 / 73.2 t/s |

All outputs identical (prompt gate, the 8 held-out prompts; the long prompt identical with
`--canon`, fast mode differing by one expert slot fewer on GPU 0). Stage 4 (the indexer batched)
matters only past ~2k context and stays on the list. The CPU's experts (25.9 ms of the 96.3) are
now the largest item of a code step.

## Step 69: traces of the batched attention

`results/trace/` regenerated with the build of step 68 (same commands, sclk 6; outputs identical;
28.84 / 38.83 t/s traced against 30.71 / 41.37 untraced, the same ~6% cost as in step 58).
`scripts/trace_compare.py` lists two traces' spans in generation per verify step
(`results/trace/compare-step58.txt`):

| ms per verify step | cpp-matrix, step 58 | step 69 | tcp-udp, step 58 | step 69 |
|---|---|---|---|---|
| all layers (die 0) | 105.8 | 100.1 | 64.9 | 63.0 |
| attention core | 14.8 | **6.0** | 7.0 | **3.8** |
| CPU experts (host) | 40.3 | 41.5 | 18.9 | 19.4 |
| die 0 waiting for the CPU | 36.6 | 38.0 | 17.4 | 18.0 |
| draft | 12.4 | 11.3 | 9.9 | 9.0 |
| head | 3.3 | 2.2 | 2.1 | 1.8 |

The attention core is the only span that moved by more than ~1 ms (the head is step 62's); the
CPU's experts and die 0's wait for them are now ~40% of a code step's layer time. In Perfetto a
verify layer's attention is one short `attn.core` block instead of one per token.

## Step 70: decode ideas revisited; verify steps in two halves (tried, slower)

Every decode idea so far (PLAN's lists and the dropped ones) re-scored against step 69's traces.
A code verify layer (6 tokens, medians per layer) is now die 0's attention, router and dispatch
(0.95 ms), then the CPU's experts (0.95 ms; the shared expert and the dies' experts finish inside
it), with handoffs between: 0.08 ms from the dispatch to the CPU's start and 0.13 ms from the
CPU's end to the sum (9.0 ms per code step, 4.7 per chat step). The GPU idles during the CPU's
part, the CPU during attention, dies 1-3 most of the layer. What moved up: those handoffs (new;
local), attention split over the XGMI pair 0-1 (~36 ms of a code step; exact if split by heads
and output rows with all-gathers), and a CPU-cache prefetch during attention from step 63's
lookahead guesses (step 52 dropped it at 20-28% right; the lookahead finds 71% of the CPU's
experts in 3 guesses; the caches hold ~2 experts: ~2-3%). The rest is unchanged: the CPU side
and the dies' experts did not change since they were dropped.

One idea not tried before: the prompt's CPU/GPU overlap (step 38: the chunk in halves A and B, the
host computing A's CPU experts while the GPU runs B's attention) was kept out of the verify
forward only by its condition. Let in (`results/decode-next/verify-halves.patch`, an env flag):

| t/s | halves | without (step 68) |
|---|---|---|
| tcp-udp | 26.73 | 30.71 (-13%) |
| cpp-matrix | 37.18 | 41.37 (-10%) |

Outputs identical, slower on both. The likely reason (not measured): one host thread both
computes the CPU's experts and issues all GPU work, and the halves double both the launches and
the CPU's per-call fixed costs, which a 512-token prompt chunk amortizes and a 6-token verify
does not. It would need a separate launching thread. Not kept.

## Step 71: the handoffs around the CPU's experts

Step 70's trace showed ~0.2 ms per layer between the GPU's dispatch and the CPU's experts and
between their end and the sum (9.0 ms per code step). Moving the dies' result copies to a second
stream that starts them as each die finishes shortened the tail (126 -> 50 us per layer) and
gained nothing: the HIP calls issuing them, ~10-15 us each across devices, now ran before the
CPU's experts (a temporary host timer: 189 us from the staging event to the CPU's start).

The fix: in a short forward (up to 8 tokens, not a prompt half), `moe_launch` issues each die's
copy back to the host and on into the home die (a second stream, one event the sum waits for)
while the host is still ahead of the GPU, copying a bound of rows (tokens x 6 in canon) instead
of the counts the host learns only after staging; the rows past the count are never read. The
prompt's chunks keep the old path. Now the CPU's experts start ~5 us after staging, and the sum
follows them by ~60 us instead of ~125 (`results/decode-next/handoff.txt`):

| | step 68 | step 71 |
|---|---|---|
| held-out mean, sclk 6 | 34.33 t/s | **34.98 t/s (+1.9%)**, every prompt faster (chat +2.3-3.6%, code +0.4-1.3%) |
| a code layer with CPU experts (trace median) | 2,326 us | 2,214 us |
| generation after the 6,106-token prompt, fast / `--canon` | 19.4 / 20.0 t/s | 21.5 / 21.5 t/s |

Outputs identical (prompt gate, the 8 held-out prompts, the long prompt in both modes against
step 68). Chat gains most since its steps are shortest; on code the draft-length rule took
slightly shorter drafts on some steps (sql-report: 3.90 tokens per step vs 4.00), which hides
part of a ~2-3% faster step.

## Step 72: the held-out history: every decode change on the same 8 prompts

One point per decode change: commit, a one-line summary, and generation speed on the 8 held-out
prompts (300 tokens, sclk 6), mean and per prompt (`results/heldout-history/`: `points.tsv` the
plan, `history.tsv` the numbers, `history.html` the chart, all from `results/heldout-history/heldout_history.py`).
Steps 48-71 were measured then at sclk 6 (27.96 -> 34.98 t/s); steps 6-45 were measured at other
clocks or settings, so `results/heldout-history/heldout-rerun.sh` rebuilds their commits in worktrees (all 16
build against today's tree of dependencies) and reruns them at sclk 6 with each commit's own
flags: 13 points in tier 1 (~6-7 h), 3 optional, and steps 48-71 again so every point shares one
night's conditions (~12 h in all). The chart's per-prompt grid shows each step's
change from the previous point: a column of one color is a change every prompt feels; a column
split by row is speculation-specific (the top rows accept the most drafts per step).

**The run (2026-11-03, 14:10-19:00, ~4 h 50 min instead of the ~12 h estimated):** all 26 points
complete (25 run, step 67 from its source), no failures. Mean t/s on the 8 prompts:

| step | 6 | 7 | 14 | 16 | 17 | 18 | 20 | 21a | 21b | 22 | 23 | 24 | 25 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| t/s | 10.06 | 12.32 | 18.08 | 19.30 | 19.43 | 19.36 | 11.44 | 12.31 | 15.23 | 16.55 | 17.81 | 18.61 | 22.92 |

| step | 31 | 32 | 45 | 48 | 50 | 53 | 57 | 62 | 66 | 67 | 68 | 71 | 73 | 74 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| t/s | 20.70 | 29.02 | 27.55 | 28.07 | 30.42 | 31.73 | 32.03 | 32.61 | 32.80 | 33.25 | 34.46 | 34.80 | 35.08 | 35.94 |

- **Three dips, each recovered:** step 20 (speculation verified token by token, by design: a
  step paid for rejected tokens and a 26 ms draft; the chat prompts, which accept fewest drafts,
  fell most, ja-email 16.7 -> 6.9) recovered through 21a-25 to 22.9, above step 18; step 31
  (`--canon`, the GPU's experts computing the CPU's bits) cost 10% and bought exact outputs
  whatever the placement, repaid by the cache in step 32; step 45 (-O3) sits on top of the
  extra engram copy per token since step 37, found and fixed in step 48.
- **Repeatable:** steps 48-74 rerun agree with their measurements of the time within 0.2 t/s
  (71: 34.98 then, 34.80 now; 74: 35.94 both).
- **Outputs:** every point from 31 on gives the reference output on all 8 prompts; points 6-25
  differ from it by design (the fast numerics of their time).
- `results/heldout-history/heldout-status.sh` (added after the start): points complete, the current point and
  its prompts, the age of the last write (`STALLED?` after 15 min), the means so far; run it
  under `watch -n 60`.

## Step 73: the engram fetch off the critical path; traces regenerated

At the start of every forward the host fetched the engram rows of layers 1 and 14 (hash the
last 2-4 tokens, read 24 rows per layer and token from the 189 GB table, convert, copy) while
die 0 waited with nothing queued: ~2.0 ms per code verify step in the step 69 trace. Three
changes (`results/decode-next/engram.txt`):

- **Fetched after layer 0 is queued** (`block_post` of layer 0, while die 0 runs its front);
  the first engram layer is 1. Alone this gained ~0.3 ms: the fetch (~1.4-1.7 ms) outran
  layer 0's front and delayed its CPU experts.
- **Read with pread** (`Model::file_of`): through the mapping nearly every row was a minor page
  fault (~200 per 5-token fetch, ~7 us each; no major faults, hashing 3 us). pread copies from
  the page cache without mapping: 1428 -> 1036 us per 5-token fetch, 733 -> 491 us at 2.5.
- **Copied on its own stream** (`s_engram`; layer 1's engram waits for its event): on die 0's
  stream the copy sat between layer 0's shared expert and its sum.

A 6-token verify step now reaches layer 1 after 3.5 ms instead of 4.5. Held-out
(`spec-measure-sclk6-cacheloads800cacheperiod8-engram/`): mean **34.98 -> 35.09 t/s**; per step
0.4-2.3% faster on 8 of 9 prompts (summary-json +0.3%), the t/s gain partly hidden by the
draft-length rule's step counts. Outputs identical (prompt gate, the 8 prompts, the 6,106-token
prompt in both modes against step 71). Prompt speed unchanged within run-to-run noise.

Huge pages for the table (asked): the reads scatter over ~49M 4 KB pages (~94k 2 MB pages), a
300-token run touches ~14k rows, so most reads would still be first touches; pread avoids the
mapping entirely. Batched reads (io_uring) would matter only for long prompts (~24k rows per
512-token chunk).

The traces in `results/trace/` are regenerated with this build (29.33 / 38.20 t/s traced, outputs
identical; `compare-step69.txt` against step 69's): on a code verify step die 0's
`engram.fetch` (2.00 ms) is gone, the host's `engram fetch` (1.10 ms) runs beside layer 0, and
die 0's wait for the other dies' results is 4.72 -> 2.15 ms (step 71).


## Step 74: the indexer skipped while it picks every compressed position

The indexer (layers 2, 8, 14, 20, 24, 28, 32, 36) scores every compressed key for each token and
keeps the best 512 for that token's attention. With 512 keys or fewer it keeps all of them, and
the runtime then used `0 .. n-1` (iota) anyway: the projections, scores and top-k were computed
and dropped. That is every held-out prompt (at most ~400 positions: ~200 keys on layers 2-19,
~400 on 20-39), at ~76 us per token and source layer, one token at a time (~3.4 ms of a 6-token
code verify step in step 73's trace). Now a source layer with every key picked and no candidate
blocks (those start beyond 16,384 keys) sets iota without running the indexer: the same picks by
construction. Past 512 keys (~512 tokens on layers 20-39, ~1,024 on 2-19) it runs as before.

Held-out (`spec-measure-sclk6-cacheloads800cacheperiod8-indexer/`): mean **35.09 -> 35.94 t/s
(+2.4%)**, every prompt faster (`results/decode-next/indexer.txt`). Outputs identical (prompt
gate, the 8 prompts, the 6,106-token prompt in both modes against step 73, where the indexer
does pick). Prompt and long-context speed unchanged. Batching the indexer over a step's tokens,
which is what would help long context, is in PLAN (Further ideas, F).

## Step 75: traces after step 74; the fp8 GEMV for 2-8 inputs (tried, not kept)

New traces (`results/trace/`, `compare-step73.txt`) put a 6-token code verify step at ~110 ms with
the draft: die 0's dense part before the CPU starts ~41 ms, the CPU's experts ~42 ms (3.5 per
layer, ~314 us each), the draft ~10 ms, handoffs and the head ~13 ms; a 2-token chat step ~62 ms
in the same shape. The die and the CPU take turns; dies 1-3 are busy ~20% of a step.

The largest dense piece is attn.out (wo_a + wo_b, ~0.30 ms per layer at 6 tokens, 12.1 ms per
step): at M = 6 the kernel reads weights at ~270 GB/s against ~580 at M = 1. Step 65 had measured
this kernel already (rows per lane group, the shared-memory kernel in 8- and 16-wave blocks: gains
at 3-4 inputs only), which was missed before starting. Three variants it had not tried, all
bit-identical to the one-input call (`results/decode-next/fp8-multi-step75.txt`, with step 65's
shared-memory variant rerun in 4-wave blocks): inputs pre-decoded to fp16 by the quantizer
(slower: decoding is not the limit), the weight rows first and one input at a time (half the
registers, 3 waves per SIMD instead of 2, yet ~2x slower at M = 6: each input's load is waited for
just before its use), and that with the loads first and a register cap (spills). Reverted. A gain
needs a different work split (more rows per wave without holding M decoded inputs), a
restructured kernel rather than a local change; the CPU side is next.

## Step 76: attention's output over the XGMI pair 0-1 (tried, not kept)

Step 70's next lever after the handoffs: the attention work on die 0 (attn.out ~12 ms, core ~6,
q ~6 per code step) split over dies 0 and 1, which share an XGMI link. First the hand-off itself
(`results/decode-next/attn-split.txt`, a `bench-xdie` ping-pong on 2-6 tokens of activations): an
event between the dies costs the host ~15-20 us per hand-off; a kernel spinning on a flag in
fine-grained memory, raised by the other die's kernel, costs the GPU ~6-8 us and the host ~3.

Built first: the output projections only, which need no state on die 1. With `--attn-split`
(M <= 8) die 1 holds wo_a's groups 4-7 and wo_b's rows 2560-5119 (1.41 GiB); die 0 sends o's codes
for heads 32-63, each die runs its half of wo_a, they swap their halves of oa's codes, each runs
its half of wo_b, and die 1's rows come back. Hand-offs are put/get kernels on mailboxes and flags,
no events and no host. The GEMV took row strides and the whole matrix's lanes per row, so every
row keeps the one-die bits: outputs identical on every run, and bit-identical at M = 1-8 in the
bench.

- **The split's fixed cost is ~55 us per layer** (wo_a + wo_b over 40 layers on the real shapes:
  M = 6 268 -> 190 us where halving would give ~134; M = 2 173 -> 146): four more kernels on die 0
  and two waits for die 1. The host is not the limit (24 us of submits per layer).
- **The weight halves came out of die 1's expert cache** (die 0 keeps the whole matrices for the
  prompt): 1.41 GiB fewer slots, 4.4% more CPU expert pairs, CPU experts +1.5 ms per code step,
  against attn.out -2.1 ms.
- **End to end +0.5-0.7%** (cpp-matrix 43.30 -> 43.57 t/s, tcp-udp 32.14 -> 32.35, two
  alternating runs each).

Not kept; the change is `results/decode-next/attn-split.patch` (applies to 4b1a52c). It would pay
with the halves dropped from die 0 (the prompt's fp8_gemm split too; est. +1.5-2%) or with the
attention core and q_b split by heads as well, so die 1 makes its own heads' o and the largest
transfer goes (needs the KV caches, the indexer's picks and speculation's rollback on die 1; est.
+4-6%).

## Step 77: would a prefetch to the CPU's caches pay? The kernel's ceiling from cache

A larger model will keep experts on the CPU however many GPUs it gets, so the question was
whether a CPU with a large last-level cache (an EPYC with 768 MB) could prefetch the guessed
experts a few layers ahead (step 63: the top 6 guesses two layers ahead catch 73% of the CPU's
experts) while the CPU idles during attention. The ceiling of any such prefetch is the kernel's
speed on an expert that is already in cache. `bench-cpu-moe --warm` runs the same call on fresh
experts every time (from DRAM) and on the same experts every time (from L2 + L3: one expert,
18.8 MB, fits in the 16 + 22 MB here), with the read-only control
(`results/cpu-decode/warm.txt`, 16 threads, ms per expert, one token per call):

| D = 1 | from DRAM | from cache | |
|---|---|---|---|
| canonical kernel | 0.39-0.43 | 0.34-0.35 | x1.2 |
| fast kernel | 0.41-0.47 | 0.30-0.40 | x1.2-1.4 |
| read only | 0.19-0.24 | 0.03-0.07 | x3-6 |

(The ranges: no gap and a 1.5 ms gap between calls. Two or six experts per call do not fit, and
their warm runs gain only 1.04-1.2x.) **The call is not bound by DRAM:** from cache it still
processes only ~55 GB/s of expert bytes, and the canonical (exact integer) kernel and the fast
one behave alike. Step 56 read the gap between the kernel and a plain read (~35-40%) as lost
memory efficiency; it is not that either. So a large cache or HBM pays only once the call itself
is faster; step 78 takes the call apart.

## Step 78: where a one-token CPU call goes; per-thread activation copies (tried, not kept)

Step 77 left a warm call (one expert in cache) at 0.34 ms. Taken apart with two new benchmarks,
on 16 threads, ms per expert:

- **The kernel's compute alone** (`bin/bench-fp4-decode`: each thread its own 64 rows in its L2,
  repeated; `results/cpu-decode/decode-bench.txt`): canonical ~0.15-0.17, fast ~0.11; of the
  canonical one, the fp4 decode ~0.045-0.065 and the integer arithmetic (3 vpdpbusd per 64
  weights) ~0.07-0.09. A CPU layout (a row's codes contiguous, 128 per 64-byte load) decodes in
  ~0.026-0.03. Gate rows (K 5120) and down rows (K 2304) cost the same per weight.
- **The call's two phases as a bare loop** (`bin/bench-fp4-decode call`, and the same loop on a
  real expert in `bench-cpu-moe --warm`): 32-row tasks of `canon_dot_rows`, gate + up then down,
  activations written once: warm 0.19-0.20, cold 0.29-0.30 (`call.txt`, `warm.txt`). 4 KB or
  2 MB pages: no difference. A static schedule: warm 0.17-0.22, cold 0.22-0.25.
- **`forward_batch` on the same expert: 0.34.** The difference is reproduced by the bare loop
  rewriting its activation digits in parallel every call, as `forward_batch` does: 0.19 -> 0.33.
  Down, which excludes the rewrite, 0.066 -> 0.12. Reading digits the whole team has just written
  (~15 KB for gate + up, ~7 KB for down) costs ~45% of a warm call. The writers flushing them:
  no change; the readers prefetching them: no change; each thread copying them into its own
  buffer and reading that: 0.33 -> 0.245.

The copies went into `forward_batch` and `forward_canon_rows` for calls of up to 8 tokens (the
same bits: `bench-cpu-moe --batch 3`, 0 of 40 layers differ). Back to back the call went 0.334 ->
0.256 warm, 0.395 -> 0.359 cold; but after a 1.5 ms idle gap, the runtime's case (the GPU's part
of a layer), the copy cost what it saved: cold 0.433 -> 0.431 with one expert, 0.321 -> 0.358
with two. End to end, alternating, outputs identical (`private-copies-ab.txt`): cpp-matrix 43.13
-> 43.05 t/s, tcp-udp 32.19 -> 32.21. Not kept (`results/cpu-decode/private-copies.patch`).

**After an idle gap** (`bench-fp4-decode call 16 2m 1500`, `call-gap.txt`), the runtime's case:
libgomp's workers spin through 1.5 ms by default, so the last one enters a call 2-4 us after it
starts; with `OMP_WAIT_POLICY=passive` they sleep and arrive 0.13 ms late (a call 0.64 ms). With
the dynamic schedule a gap costs ~0.01 ms warm and ~0.02-0.03 cold (0.30 -> 0.32-0.33), about the
same whether the master sleeps or spins through it; the static schedule, which waits for its
slowest thread, loses 0.1-0.2 ms. So the gap is worth 5-10% of a call, not the 2x.

Every thread computing all of the input's digits itself (no shared, freshly written lines for
gate + up) costs what it saves: its ~0.09 ms of single-thread work replaces the penalty. Why
reading digits the team has just written is slow, when a thread's copy of them is fast, is
open; hardware counters (snoops, L2 misses) would answer it rather than more variants.

## Step 79: why freshly written activations read slowly (hardware counters); aligned chunks (tried, not kept)

Step 78 left open why the canonical call's activation digits, written by the 16 threads, are slow
for the same threads to read. `bench-fp4-decode call 16 2m 0 <variant> N` runs only the warm call
(dynamic schedule, no gap) with the activations written once, rewritten every call by the team
(as `forward_batch`), rewritten then copied per thread, rewritten by one thread, or rewritten by
the team in 16-block chunks of 64-byte aligned arrays (each thread whole cache lines of its own).
Counted with perf (`results/cpu-decode/counters.txt`, user space, 2000 calls minus 0, all threads),
per call:

| | once | rewrite | copy | one writer | aligned 16-block |
|---|---|---|---|---|---|
| ms per call | 0.179 | 0.323 | 0.238 | 0.321 (its writing alone ~0.14) | 0.276 |
| down phase (excludes the rewrite), ms | 0.064 | 0.113 | 0.061 | **0.063** | 0.083 |
| cycles | 8.6M | 16.1M | 11.3M | 15.7M | 13.7M |
| loads missing L2 | 3.8K | 17.8K | 7.5K | **4.4K** | 13.3K |
| of them from another core's modified line (HITM) | 163 | 2,916 | 1,176 | 286 | 1,693 |
| memory-ordering machine clears | 38 | 6,177 | 1,964 | **136** | 3,976 |
| cycles stalled on an L2 miss | 0.31M | 4.53M | 2.15M | **0.46M** | 2.77M |

4K aliasing, DRAM misses and prefetches do not change. **The penalty comes from the digits being
written by many threads, not from their being freshly written:** written by one thread they read
as if never rewritten. Whole lines per thread remove ~40% of it (false sharing at the 8-block
chunk edges: `corr` and `c` are 32 bytes per chunk, the digit arrays only 16-byte aligned); the
rest goes with lines spread over 16 writers' caches. One writer is not a fix as it stands:
`canon_act_blocks` is scalar, ~0.14 ms for the 5,120 input values on one thread.

The aligned 16-block chunks went into `forward_batch` and `forward_canon_rows` (the same bits:
`bench-cpu-moe --batch 3`, 0 of 40 layers differ): per call after the runtime's gap 0.433 ->
0.413 ms with one expert, 0.321 -> 0.306 with two, none with six. End to end, alternating
(`aligned16-ab.txt`): cpp-matrix 43.32 -> 43.43, tcp-udp 32.17 -> 32.47 (every run above every
base run); the 8 held-out prompts (`spec-measure-sclk6-cacheloads800cacheperiod8-aligned16/`):
mean **35.94 -> 36.00 t/s (+0.2%)**, chat-like prompts +0.5-1.1%, code flat; outputs identical.
Below the +0.5% kept for a change; not kept (`results/cpu-decode/aligned16.patch`). Next: a fast
(AVX-512, bit-exact) `canon_act_blocks`, so that one thread, or a few, can write the digits.

## Step 80: the canonical activation digits on one thread each (AVX-512)

Step 79 showed the penalty goes away when one thread writes the digits, but the scalar
`canon_act_blocks` took ~0.14 ms for one token's input on one thread. It is now AVX-512, with the
scalar version kept as the specification (`canon_act_blocks_ref`): per block of 32, the absolute
maximum, the scale's next power of two from its exponent bits, `x * (1 / s)` (the same rounding as
`x / s` for a power of two), the e4m3 rounding as a step 2^(binade - 3) from the exponent bits and
`roundscale` to nearest even, and the digits by masked integer ops
(`results/cpu-decode/act-single.txt`):

- **The same bytes:** `bench-fp4-decode act`, 2,097,152 blocks of mixed inputs (zeros,
  subnormals, amax below 1e-4 and above 448, ties, exact powers of two): 0 differing bytes in
  d0, d1, d2, x9, corr and c.
- **~12.5x faster on one thread:** gate's input (5,120 values) 87 -> 7.0 us, down's (2,304) 38.5
  -> 3.0 us.

`forward_batch` and `forward_canon_rows` now give each token's input digits and each pair's
activation digits one writer (a task per token / pair); the SwiGLU stays parallel, in its
8-block tasks, writing floats that the one writer reads once. The same bits (`bench-cpu-moe
--batch 1 / 3 / 8`: 0 of 40 layers differ; the canonical rows against the scalar specification:
0 differ). Per call (`bench-cpu-moe --warm`, against `warm.txt` part 1), cold after the runtime's
1.5 ms gap: one expert 0.405 -> 0.383 ms (-5%), two 0.341 -> 0.302 (-11%), six 0.289 -> 0.265
(-8%); warm -6 to -14%; back to back up to -33%. In the bench the warm call is 0.355 -> 0.201 ms
with no gap and 0.341 -> 0.239 after one (written once: 0.189 / 0.217).

End to end, alternating with step 79's base (`act-single-ab.txt`, outputs identical): cpp-matrix
42.92 -> 43.65 t/s, tcp-udp 32.14 -> 32.53 (every run above every base run). Held-out
(`spec-measure-sclk6-cacheloads800cacheperiod8-actsingle/`): mean **35.94 -> 36.31 t/s (+1.0%)**,
29.6-44.0; outputs identical.

| prompt | step 74 | step 80 |
|---|---|---|
| tcp-udp | 32.26 | 32.25 |
| py-lru | 37.21 | 38.20 |
| cpp-matrix | 43.14 | 43.41 |
| sql-report | 36.88 | 37.60 |
| geometry | 43.69 | 43.95 |
| zh-travel | 29.44 | 29.58 |
| ja-email | 31.61 | 32.31 |
| summary-json | 33.26 | 33.14 |
| long-proof | 50.62 | 50.68 |

(tcp-udp and summary-json took fewer tokens per step in this run, 2.14 / 3.63 against 2.19 /
3.77: the draft-length rule, not the CPU.) Left open: after an idle gap the single-threaded
input phase takes ~0.05 ms instead of the bench's 7 us (perhaps the core's first AVX-512 after
idling); the next CPU items are a task scheduler that claims ahead (memory and compute still add
up in a cold call) and a weight layout made for the CPU.

## Step 81: the CPU call after the runtime's idle gap (tried, not kept)

Step 80 left the input phase at ~0.05 ms after the runtime's ~1.5 ms wait for the GPU, against
7 us in the bench. It is not that phase: whichever phase comes first after a gap loses ~0.03-0.04
ms (`results/cpu-decode/after-gap.txt`; in `bench-fp4-decode call` gate + up goes 0.137 -> 0.17
ms with the digits written once or by one thread), while every thread still joins within 2-4 us.

- **The master's core idles.** The host thread is the team's master, and it sleeps through the
  gap: in 1,000 bench calls its core entered C6 1,483 times, the workers' cores (spinning in
  libgomp) almost never. With the master spinning instead, the call after a gap is 0.243 ->
  0.221 ms (no gap: 0.206), ~60% of the loss back.
- **C6 is not the cause:** disabled on every CPU (root), the bench is unchanged (0.242-0.256 ms
  after a gap). Nor is the writer: the digits by a worker whose core spun through the gap gain
  ~0.01 ms (0.233). What a spinning master keeps is its core's state in the shallow idle states
  as well (clock, caches), not C6 alone.
- **The runtime's wait** for the staged block (`hipEventSynchronize`, before each layer's CPU
  experts) made to poll: by `HSA_ENABLE_INTERRUPT=0` it changed nothing (cpp-matrix 43.42 ->
  43.44, tcp-udp 32.40 -> 32.45; C6 entries of a run about the same); as a loop of
  `hipEventQuery` (`DS_SPIN_WAIT=1`, `spin-wait.patch`) cpp-matrix 43.15 -> 43.79 and tcp-udp
  32.50 -> 32.54 in two alternating rounds, but the 8 held-out prompts
  (`spec-measure-sclk6-cacheloads800cacheperiod8-spinwait/`) **36.31 -> 36.14 t/s (-0.5%)**, the
  prompts with the same steps flat (sql-report 37.60 -> 37.51, geometry 43.95 -> 43.93).

Not kept. The loss after the gap (~0.03-0.04 ms per call with CPU experts, ~1-1.5 ms per code
step) stays; a spinning host thread takes a core the CPU's experts share, and the held-out set
does not show a gain. Next on the CPU: the task scheduler that claims ahead (step 80).

## Step 82: the CPU's 32-row tasks handed out in pairs

The next CPU item (step 80): a cold call reads ~0.2 ms of DRAM and computes ~0.15 ms, and the two
nearly add up. The plan was a scheduler that claims its next task ahead and prefetches its
first rows (each 32-row task starts on rows nobody prefetched; the kernel's prefetch looks 16 KB
ahead within its own rows). `bench-fp4-decode sched [gap]`: one expert per call, the digits
written once, cold (24 experts in turn) and warm, ms per call (`results/cpu-decode/sched.txt`):

| schedule | cold, no gap | cold, 1.5 ms gap | warm, 1.5 ms gap |
|---|---|---|---|
| OpenMP dynamic, 1 task (the runtime) | 0.29-0.32 | 0.30-0.32 | 0.21 |
| claim-ahead, no prefetch / 16 KB / 32 KB / the whole next task | 0.28 / 0.30 / 0.33 / 0.35 | | |
| static (contiguous rows per thread) | 0.21-0.22 | 0.36-0.39 | 0.31-0.36 |
| guided | 0.22-0.23 | 0.29-0.30 | 0.26 |
| **dynamic, 2 tasks** | 0.25 | **0.27** | 0.23 |
| dynamic, 3 / 5 tasks | 0.24 / 0.22 | 0.28-0.31 / 0.28-0.29 | 0.25-0.26 |

**Prefetching the next task only costs** (the more, the slower). **Contiguity is what helps:**
a thread walking a long run of rows keeps its prefetchers streaming, and static gets a cold call
to ~90 GB/s, near a plain read. But static waits for its slowest thread, and after the
runtime's idle gap that is the master's core (step 81): the worst of all there. Chunks of two
tasks (64 rows) are the balance; three and more wait on the slow core again.

In the real kernel (`bench-cpu-moe --warm`, chunk 1 vs 2 in `forward_batch`) after the gap: two
experts 0.328 -> 0.29 ms cold (-12%), six 0.28 -> 0.24 (-13%), one 0.35 -> 0.32-0.36; warm -9 to
-17%. The one-token path (`forward_canon_rows`, verify steps of one token) was static: after
the gap one expert 0.35-0.44 -> 0.32, two 0.65-0.84 -> 0.51-0.56, six 1.78-2.20 -> 1.39 (with no
gap static is ~10% better there; the runtime never calls without one). Both now hand out their
weight tasks two at a time (`kTaskPair`); the same bits (`--batch 1 / 3 / 8`: 0 of 40 layers
differ).

Held-out (`spec-measure-sclk6-cacheloads800cacheperiod8-taskpair/`): mean **36.31 -> 37.16 t/s
(+2.3%)**, 30.0-45.1; outputs identical.

| prompt | step 80 | step 82 |
|---|---|---|
| tcp-udp | 32.25 | 33.38 |
| py-lru | 38.20 | 38.71 |
| cpp-matrix | 43.41 | 44.95 |
| sql-report | 37.60 | 38.16 |
| geometry | 43.95 | 45.14 |
| zh-travel | 29.58 | 30.00 |
| ja-email | 32.31 | 32.38 |
| summary-json | 33.14 | 34.58 |
| long-proof | 50.68 | 50.71 |

(Steps per token moved both ways in this run: tcp-udp and summary-json took more tokens per step
than in step 80's, py-lru, cpp-matrix and sql-report fewer; geometry and zh-travel, the same,
gained 2.7% and 1.4%.) Code-like prompts gain most, as the per-call numbers predict: their
layers send 2-6 experts to the CPU. Next on the CPU: a cold call is still ~0.29 ms against
~0.2 ms of DRAM time; the CPU weight layout (step 78's decode at ~half the cost) is the next
candidate.

## Step 83: a CPU weight layout for the experts, benchmarked (not deployed)

The canonical kernel decodes the experts' mxfp4 rows as stored in the GGUF: 17-byte blocks (a
scale byte, 16 code bytes), two blocks per register by two 16-byte loads, broadcasts and an
insert, and the 16 scales of a group by a gather. Step 78 measured that decode at ~0.045-0.065 ms
of ~0.15 ms of compute per expert. `bench-fp4-decode layout` repacks an expert into a CPU layout:
each row's codes contiguous (byte j of a 64-byte group holds element j in its low nibble and j +
64 in its high one, so one load gives the two registers of two blocks each that the kernel
builds today, in the same order) and the scales in their own [N][nb] array; `canon_dot_rows64`
is `canon_dot_rows` with those loads, the same arithmetic and reduction
(`results/cpu-decode/layout.txt`):

- **The same bits:** every row of an expert's gate, up and down: identical.
- **Compute (one core, 64 rows in L2) x1.7-1.85:** 17.7 -> 31-33 G weights/s.
- **A whole one-token call** (16 threads, dynamic chunks of 2, after a 1.5 ms gap): cold 0.282
  -> 0.256 ms (-9%), warm 0.22 -> 0.18 (-18%). A cold call is mostly DRAM time now, so it gains
  less than the compute. The new kernel needs its own prefetch distance: 8 KB ahead (none:
  cold 0.36; 4 KB 0.28; 16 KB 0.275; 32 KB 0.35).

Estimated +1.5-2.5% end to end (CPU experts are nearly always cold). Not deployed: the CPU
reads its experts from the GGUF mmap, and RAM (755 GB, ~488 GB of model files cached) cannot hold
a second copy, so the layout would have to become the only source of expert weights: a one-time
repacked file (~269 GB; 555 GB free), CPU-layout versions of the multi-token canonical kernel,
the fast path's two kernels and the read-only control, a variant of the GPU loader's
`fp4_unpack` that reads it (producing today's GPU layout, checked buffer for buffer), and the
model's experts pointed at the new file. Recorded for later.

## Step 84: traces that split the CPU's handoff; the CPU's rows copied by a kernel

The traces were regenerated with step 82's build and read with a new script,
`scripts/trace_critpath.py`: per verify size, die 0's front, the handoff to the CPU, the CPU's
experts, the handoff back, the tail, the time outside the layers and the draft (medians per
step). It showed a handoff back of ~6.6 ms per 6-token code step (~160 us per layer for a few
hundred KB), not visible as such before. Two additions to `--trace` (no change untraced):

- **The handoff back in parts.** The copy of the CPU's rows to die 0 is its own group on die 0
  (`ffn.cpu_rows_copy`); on the host, issuing it and the profile's bookkeeping are spans. The
  bookkeeping (which ran before the copy was issued, in traced and profiled runs only, and
  counted as CPU time) now runs after it.
- **The CPU call's phases** nested in "CPU experts": `cpu.inputs`, `cpu.gate_up`, `cpu.act`,
  `cpu.down`, the weight phases with the spread between the first and the last thread to finish
  (`CpuMoeKernel::last_call`). Per layer: digits ~17 us, activation ~12-20 us, threads within
  ~15-30 us of each other, the rest the weight phases (~0.28-0.30 ms per expert).

**The copy waited behind the cache's background loads** (`results/decode-next/copy-engine.txt`):
on die 0's copy engine the copies of a code run had a median of 44 us but p75 222 us, p90 507,
p99 1,455: 367 of their 433 ms in copies over 100 us, waiting for an 18.8 MB expert load (~1.4
ms) to pass. Without loads (`--cache-loads 0`) the tail is gone (p90 55 us). **The CPU's rows of
a short forward (M <= 8) are now copied by a kernel** that reads the pinned buffer (`k_copy16`;
die 0 addresses it by its host pointer, checked at startup): median 23 us, p99 123, 71 ms in all;
the handoff back per 6-token code step 7.6 -> 1.8 ms. Prompt chunks (megabytes) keep the copy
engine.

About half of that comes back as a wait for the other dies: die 0 reaching its wait for their
results sooner, they arrive last in ~10% of layers (their own copies wait behind their loads;
`ffn.wait_for_gpu_experts` 2.0 -> 5.3 ms per code step). Tried and not kept: the gathers of
their results by kernel (no change), their input and result copies by kernels on dies 1-3 (40.1
t/s traced against 42.3: kernels reading and writing host memory across the cards cost more),
and the background loads in 512 KB or 128 KB copies instead of whole matrices (41.9, 40.7).

Held-out (`spec-measure-sclk6-cacheloads800cacheperiod8-kcopy/`): mean **37.16 -> 37.57 t/s
(+1.1%)**, 30.0-45.6; outputs identical.

| prompt | step 82 | step 84 |
|---|---|---|
| tcp-udp | 33.38 | 33.41 |
| py-lru | 38.71 | 39.55 |
| cpp-matrix | 44.95 | 45.60 |
| sql-report | 38.16 | 38.69 |
| geometry | 45.14 | 45.45 |
| zh-travel | 30.00 | 29.96 |
| ja-email | 32.38 | 32.81 |
| summary-json | 34.58 | 35.12 |
| long-proof | 50.71 | 51.31 |

`results/trace/` holds the traces of this build (31.40 / 42.67 t/s traced, outputs identical),
`compare-step74.txt` against step 74's and `critpath.txt`. Left: the dies' small copies behind
their loads (~3 ms per code step), e.g. loads paused while a layer's copies are in flight.

## Step 85: the background loads paced by the runtime's layers (tried, not kept)

Step 84 left the dies' own small copies waiting behind the cache's background loads (die 0's
wait for their results ~5 ms per code step). A load already on a copy engine cannot be
interrupted, so the loads were timed instead (`results/decode-next/load-gate.txt`,
`load-gate.patch`; traces against step 84's, outputs identical in every run):

| | cpp-matrix t/s | layer, ms per step | wait for the dies | tcp-udp t/s |
|---|---|---|---|---|
| no gate (step 84) | 42.67 | | | 31.40 |
| one matrix per die per layer, right after it | 35.34 | +18.7 | -2.6 | 30.87 |
| two per layer | 41.24 | +7.3 | +0.4 | 30.82 |
| three per layer | 41.53 | +4.7 | +0.4 | 31.14 |
| none starting during a layer's expert phase | 42.47 | +0.6 | -0.2 | 31.26 |

One matrix per layer does halve the wait for the dies, but the cache falls behind (3,281 loads
published instead of 3,614 in the run; the CPU's experts +14 ms per step). Two or three keep up
with the loads, but bunched right after a layer they slow the next layer's attention (their
unpack kernels and copies meet die 0's work) and the wait does not shrink. Holding new loads
back during the expert phase changes nothing: the ones started during attention are still on
the copy engine when the phase begins. Not kept; the dies' copies stay as they are.

## Step 86: the draft in the traces; the home die keeps its startup experts

The draft was one host span in the traces. Four additions to `--trace` (no change untraced):

- **The draft's parts on die 0's track** (`draft.*`, per draft layer, and "draft (GPU)"), placed
  on the host clock from its end (it synchronizes there), and "draft: issue": the host issuing it
  up to its copies out (they block: pageable memory).
- **The gap after a verify step:** `commit` and its parts (the compressor rows, seeding the
  draft's window, the synchronize), the loop's work after verify and after commit.
- **The cache's background loads**, each on a track per die, from the loader taking it to its
  copies and unpack completing (`ExpertLoader::take_trace`).
- `scripts/trace_critpath.py` reports the cycle, the draft's parts and the drafts against the
  loads.

What they show (`results/decode-next/draft.txt`):

- **A draft is ~8 ms on die 0** (5 positions; head 2.2 ms, routed experts 1.7, the Markov head
  1.0, attention 2.1, shared expert 0.5, the rest 0.7), and GPU-bound: the host issues it in
  ~0.6 ms.
- **The gap after a verify step is `commit`'s synchronize** (~1.2 ms on a code step, 0.6 on
  chat): the draft's window seeded one kept token at a time. The host's own work there is ~20 us.
  (Inside the traced verify step the host returns 2-3 ms after the head: the trace's per-step
  event processing, traced runs only.)
- **Half the drafts took 14-18 ms instead of 8,** in turns: exactly those during which the
  cache was loading experts into die 0 (36 of 36 slow drafts overlap such a load, none of the
  fast ones; without loads every draft is ~8 ms). The parts made of many small kernels doubled,
  the head (the largest read) did not; loads to dies 1-3 alone leave the draft at 8.4 ms.
- **The loader's unpack kernel** took 153 us per matrix with every CU busy (a thread per 17-byte
  block, byte by byte); coalesced through shared memory it takes 21 us, the same bytes. It was not
  the cause (the slow drafts stay) but is kept.

**The home die now keeps its startup experts:** the cache never picks a victim there
(`ExpertCache::Options::fixed_die`), so its ~830 slots hold the placement's experts for the whole
run and every load goes to dies 1-3. Traced: cpp-matrix 42.75 -> 44.99 t/s, tcp-udp 31.18 ->
32.39; the cache still publishes as many loads (3,654 / 3,175). No draft overlaps a load on the
home die any more, and commit's wait is shorter too (1.4 -> 1.0 ms per code step).

Held-out (`spec-measure-sclk6-cacheloads800cacheperiod8-homefixed/`): mean **37.57 -> 40.82 t/s
(+8.7%)**, 31.5-50.1; outputs identical.

| prompt | step 84 | step 86 |
|---|---|---|
| tcp-udp | 33.41 | 35.28 |
| py-lru | 39.55 | 42.62 |
| cpp-matrix | 45.60 | 50.08 |
| sql-report | 38.69 | 43.14 |
| geometry | 45.45 | 49.73 |
| zh-travel | 29.96 | 31.52 |
| ja-email | 32.81 | 33.34 |
| summary-json | 35.12 | 40.87 |
| long-proof | 51.31 | 51.62 |

(Every prompt took fewer tokens per step than in step 84's run, 1-10%: the draft-length rule
chooses from the measured step costs, which changed.) The gain is larger than the traces' (+4-5%):
die 0's loads had also slowed its own dense work. The startup placement now matters more: die
0's set is fixed for the run. Ideas (PLAN): a measure of how out of date die 0's set is, and its
loads in the CPU phase if it is; die 0 seeded with the most stable experts; the draft's own
experts pruned to free die 0's space; the draft's window seeded for all kept tokens at once.
`results/trace/` holds the traces of this build (32.28 / 45.02 t/s traced, outputs identical),
`compare-step84.txt` and `critpath.txt`.

## Step 87: the draft router's usage; the verify step after the head

**Could the draft's experts be pruned?** Its 3 x 128 routed experts are 7.2 GB on die 0, the
room of ~384 of the main model's experts. A smaller draft cannot change the output (the main
model verifies every drafted token), only how much of it is accepted. `DS_DRAFT_ROUTE_LOG=path`
writes each draft call's choices (layer, block position, 3 experts);
`results/decode-next/draft_route_stats.py` reads them (`results/decode-next/draft-route.txt`, the 8 held-out
prompts, 713 draft calls):

| draft layer | experts covering 50 / 90 / 95 / 99% of its choices | never chosen |
|---|---|---|
| 0 | 17 / 57 / 73 / 94 | 19 |
| 1 | 10 / 39 / 48 / 62 | 47 |
| 2 | 8 / 25 / 32 / 41 | 72 |

Concentrated within a prompt (tcp-udp alone: 68 / 31 / 23 experts for 99%), but not stable across
prompts. Kept per layer the top k of seven prompts' choices, the eighth prompt's choices covered:
k = 96 (96 experts freed, ~1.8 GB) 94% on average, 83% for the worst prompt; k = 64 (~3.6 GB) 88%,
70%; layer 2 alone stays at 70% for the worst prompt from k = 64 on (experts only one prompt
uses). A fixed pruning would cost the draft most on unfamiliar prompts, for ~3% more expert
capacity: not done. A draft-expert cache following the prompt (one uses ~120 of the 384) could
free ~4-5 GB; recorded as an idea.

**The verify step after the GPU's head** (`results/decode-next/verify-tail.txt`, host spans
`tail: ...`): the host returns 2.8 ms (code) / 1.9 ms (chat) after the head ends. Of that, the
profile and trace bookkeeping (1.6 / 1.2 ms) runs in traced runs only; in every run the logits of
all the step's tokens (~3 MB at 6) are copied to pageable host memory (~0.2-0.3 ms) and scanned
for the argmax on one thread (0.80 / 0.32 ms), and the cache's step takes ~0.1 ms (~0.7 on a
rebalance). The argmax on the GPU is step 88.

## Step 88: the verify step's argmax on the GPU

Step 87 found the host copying all of a verify step's logits (~3 MB at 6 tokens, into pageable
memory) and scanning them for the argmax on one thread. `k_argmax_rows` now does it on the GPU,
one workgroup per token, and only the M ids come back. The first maximum wins, as
`std::max_element`'s, so the tokens cannot change (`results/decode-next/gpu-argmax.txt`):

| GPU head end -> the host's verify end, median ms | step 87 | step 88 |
|---|---|---|
| cpp-matrix, without the trace's own bookkeeping | 1.20 | 0.41 |
| tcp-udp, the same | 0.67 | 0.24 |

Held-out (`spec-measure-sclk6-cacheloads800cacheperiod8-gpuargmax/`): mean **40.82 -> 41.19 t/s
(+0.9%)**, 31.7-50.8; outputs identical, every prompt with the same tokens per step as step 86's.

| prompt | step 86 | step 88 |
|---|---|---|
| tcp-udp | 35.28 | 35.74 |
| py-lru | 42.62 | 43.07 |
| cpp-matrix | 50.08 | 50.80 |
| sql-report | 43.14 | 43.78 |
| geometry | 49.73 | 49.73 |
| zh-travel | 31.52 | 31.71 |
| ja-email | 33.34 | 33.53 |
| summary-json | 40.87 | 41.12 |
| long-proof | 51.62 | 52.08 |

## Step 89: traces at step 88; the time outside the layers

`results/trace/` regenerated at step 88 (b3d3b24; the command in `trace/README.txt`, sclk 6):
cpp-matrix 45.97 t/s and tcp-udp 32.46 t/s traced, outputs identical to step 32's.
`compare-step86.txt` against step 86's traces: no span within the layers moved by more than ~0.3 ms
per step; the head +0.07 ms (it now includes the argmax), and the new `tail: ...` spans.

`scripts/trace_critpath.py` now splits a verify step's time outside its layers (from step 87's
`tail: ...` spans; older traces print the total only). Median ms per verify step, a 6-token code
step and a 2-token chat step:

| outside the layers | cpp-matrix, 6 tokens | tcp-udp, 2 tokens |
|---|---|---|
| before layer 0 (embedding, its copies, the issue) | 0.28 | 0.21 |
| the head on die 0 (norm, logits, argmax) | 2.47 | 1.81 |
| the ids to the host after it | 0.06 | 0.10 |
| the cache's step | 0.45 | 0.07 |
| profile and trace bookkeeping (traced runs only) | 1.74 | 1.20 |
| the rest | 0.00 | 0.00 |
| total | 4.98 | 3.47 |

So untraced, the time outside the layers is ~2-3 ms, almost all the head: what is left there is the
head's kernel (bf16, 1.32 GB: ~730 GB/s for 1-2 tokens, ~600 for 5-6, against ~880 GB/s per die),
the same kernel as the draft's head (2.2 ms of its 8.3 ms per call, 5 tokens). A faster kernel could
save ~0.3-0.5 ms per head; reading fewer rows is the larger lever. `critpath.txt` (step 88's and
step 86's traces): a 6-token code step ~89 ms with the draft 8.4, die 0's front 54, its wait for the
CPU 25, the tail 6.3.

PLAN's sections B (the dense part) and D (the draft) rewritten: what is done (steps 53, 61-62,
66-68, 73-74, 86, 88), tried (65, 70, 75, 76), left, with the current per-part times.

## Step 90: the GPU clock level, at step 89 (sclk 2 / 6 / 8)

After a reboot (the page cache warmed by reading the model files), the held-out set
(`CACHE="--cache-loads 800 --cache-period 8" scripts/spec-measure.sh`) at three sclk levels set by
hand on all four cards, commit 2509593 (`results/decode-next/sclk-levels.txt`). Every output
identical to step 32's at every level.

| sclk level (MHz) | mean t/s (8 prompts) | range | ms per token |
|---|---|---|---|
| 2 (1204) | 36.77 | 28.8-44.2 | 27.2 |
| 6 (1608) | 41.10 | 31.6-50.6 | 24.3 |
| 8 (1730) | 42.10 | 32.3-51.9 | 23.8 |

From 2 to 6 the clock rises 33.6% and the speed 11.8%; from 6 to 8, 7.6% and 2.4%. A token's time
as GPU work that scales with the clock plus time that does not (fitted on levels 2 and 6): at
sclk 6 ~8.6 of its 24.3 ms scale with the clock (35%), ~15.8 do not (the CPU's experts, the
handoffs, the host, and GPU work bound by HBM bandwidth, which runs on its own clock: the fp8
GEMVs; corrected in step 94); the fit predicts level 8 within 0.1%. Level 6 after the reboot: 41.10
against 41.19 before it (step 88), the same within noise. The draft-length rule sees the verify
cost, so tokens per step move a little with the clock (ja-email 2.01 at sclk 2, 1.72 at 6 and 8).
Level 6 stays the measuring level (the baseline of every step since 32).

## Step 91: the CPU layout in the runtime, as a copy in RAM (tried, not kept)

Step 83 benchmarked a CPU layout for the experts' mxfp4 rows (each row's codes contiguous, the
scales apart: the same bits, compute x1.8, a cold call -9%) and left it undeployed: the GGUF mmap
was the CPU's only source and RAM cannot hold a second copy next to the page cache. Tested here
without touching the GPU side (`results/cpu-decode/layout-live.patch`): `--cpu-layout
even|odd|all|a,b-c` repacked those layers' experts at startup into RAM (`canon_repack64`, 16
threads, 2 MB pages) and the canonical CPU kernels read that copy; the GPUs kept loading from the
GGUF. `--cpu-layout-control` copied the same layers in the GGUF's own layout instead (a fresh copy
on 2 MB pages, the layout unchanged).

- **Kernels:** `canon_dot_rows64` (step 83's, moved from the bench into `canon_dot.cpp`) and a
  new `canon_dot_rows64_multi` (`canon_dot_rows_multi`'s tile on the layout). Bit-identical to the
  GGUF-layout kernels (`bench-fp4-decode layout`: every row of an expert's three matrices; 1-8
  activations for the multi kernel).
- **Within one traced run** (`results/cpu-decode/layout-live.txt`; the patch's
  `scripts/trace_cpu_copy.py` over a "cpu copy" argument on the "CPU experts" spans), total ms
  per CPU expert:

| run | GGUF layers | copied layers | change |
|---|---|---|---|
| even layers in the CPU layout, cpp-matrix | 0.287 | 0.268 | -7% |
| even, tcp-udp | 0.296 | 0.275 | -7% |
| odd layers, cpp-matrix | 0.292 | 0.257 | -12% |
| odd, tcp-udp | 0.300 | 0.268 | -11% |
| control (even, the GGUF's layout copied), cpp-matrix | 0.289 | 0.291 | 0% |
| control, tcp-udp | 0.295 | 0.296 | 0% |

  The layout, not the fresh copy or its 2 MB pages, made the difference (as step 56 found for
  2 MB pages). Down ~18% faster (0.095 -> 0.077-0.079 ms per expert); gate + up only 2-3%: it
  follows the idle gap and already reads at ~73 GB/s.
- **Held-out with all 40 layers** (`spec-measure-sclk6-cacheloads800cacheperiod8cpulayoutall/`):
  mean **41.10 -> 41.76 t/s (+1.6%)** against step 90's sclk 6 run (+1.4% against step 88's
  41.19), every output identical; a second run, stopped after 6 prompts, gave the same within
  ~1%. The copy is 269 GiB and the repack 44-51 s per startup; free memory reached 0 and 14 GB of
  the page cache were evicted (no disk reads during generation).
- **One abort:** py-lru's process aborted at exit, after its results (`malloc_consolidate():
  invalid chunk size`), once in 27 runs with a copy; none in any earlier run's log, not
  repeated in 6 py-lru runs with `MALLOC_CHECK_=3`; no core was kept and no cause found (the new
  code's writes stay inside their buffers). The patch also has a fatal-signal backtrace handler
  in `ds_completion.cpp` for a next look. Step 92 then saw the same abort without this code
  (`double free or corruption`, at the same point of the exit): an older teardown bug.

Not kept: +1.6% for a 269 GiB copy that fills RAM next to the page cache, ~45 s more per start,
and an unexplained abort. A deployment would need a repacked expert file as the only source
(step 83's list: the GPU loader's unpack reading it), not a second copy.

## Step 92: the draft's head over part of the vocabulary, simulated (not built)

The draft reads the full head (129,280 rows, 2.2 ms per call) and adds its Markov bias over the
full vocabulary (1.0 ms), then takes the argmax. Over a subset S the argmax is the same token
whenever the full one is in S, so this can be simulated exactly for accepted drafts: a step
keeps its accepted drafts up to the first one outside S. `DS_DRAFT_TOKEN_LOG` (new, a study log
like step 87's) writes per verify step the drafted and emitted ids; one held-out run with it
(`results/decode-next/draft-vocab/`, every output identical), then `results/decode-next/draft_vocab_sim.py`
(`results/decode-next/draft-vocab.txt`) for K from 1k to 96k and four orders of the vocabulary
(every subset also holds the 1,280 ids from 128,000: special tokens):

- **id:** token id order (contiguous rows, no copy needed). The ids are not close to frequency
  order: 10% of generated tokens have ids above 39k.
- **calib:** frequency among the 20,919 generated tokens of the 30 routing-study prompts (step 13,
  8 categories; no held-out prompt), the rest by id.
- **calib+ctx:** calib plus every token the run has emitted so far.
- **oracle:** frequency in the held-out run's own tokens: an upper bound only.

| K | share of emitted tokens in S (calib) | est. t/s: id | calib | calib+ctx | oracle |
|---|---|---|---|---|---|
| 1k | 44.0% | -49.6% | -46.3% | -27.1% | -3.0% |
| 4k | 57.9% | -38.7% | -35.7% | -21.1% | +4.0% |
| 16k | 79.4% | -19.5% | -17.8% | -11.2% | +3.6% |
| 32k | 87.7% | -11.9% | -8.8% | -4.8% | +3.1% |
| 64k | 94.5% | -5.6% | -4.8% | -2.9% | +2.0% |
| 96k | 98.2% | -0.6% | -0.5% | -0.1% | +1.0% |

(8-prompt means against the full vocabulary; the estimate takes each step's measured time minus
the draft's saved head and Markov time, scaled by 1 - K / V, and the simulated tokens per step;
at the full vocabulary it gives 41.07 t/s against 41.04 measured.) Every deployable subset loses:
a missed token cuts the chain of accepted drafts, which costs more than the at most ~3.2 ms per
step the smaller head saves; even the oracle gains at most ~4%. Not built; the triage's item 2 is
closed. In the same run ja-email's process aborted at exit after its results (`double free or
corruption (fasttop)`): step 91's abort, without step 91's code.

## Step 93: a rare abort at exit, investigated (no cause found yet)

Steps 91 and 92 each saw one process abort at exit, after all its results: py-lru with
`malloc_consolidate(): invalid chunk size` (step 91, with its copy) and ja-email with `double
free or corruption (fasttop)` (step 92, without it). Both came right after the expert cache's
stats, which the `Runtime` destructor prints just before it stops the cache's loader threads
(corrected in step 96: not after they are joined); so the error was detected in the loader's
shutdown, the rest of the teardown (the draft, the CPU kernel, the GPU buffers and streams),
`main`'s locals, static destructors or the HIP / HSA runtime's exit. Both are glibc's
checks on small freed blocks (<= 128 bytes): one freed twice, or its header written after the
free. `results/decode-next/exit-abort.txt`:

- **Not repeated in 56 runs** of the same command: 14 plain (ja-email and py-lru in turn), 30
  under gdb (stopping only on SIGABRT / SIGSEGV / SIGBUS, with every thread's stack at one) and
  10 under AddressSanitizer (`bin-asan/`: the g++ objects instrumented, malloc and free
  intercepted for the whole process, HIP runtime included; ja-email, then all 9 held-out
  prompts): no signal, no report, every output identical.
- **So not a double free on every run:** ASan checks every free and would have caught one in its
  first run, while glibc catches a fastbin double free only when the block is the last one freed.
  It is rare and timing-dependent: most likely a race at shutdown, between two threads or between
  our teardown and the HIP runtime's own.
- **Not the cause:** step 91's layout code (seen without it), loads in flight (ja-email had every
  started load published; loads are synchronous in their threads, which are joined first), a
  device buffer freed twice in the destructor's list (no two names hold one allocation).
- **No measurement affected:** outputs and timings are written before the teardown (the trace
  file too).

Kept for the next occurrence: a fatal-signal handler in `ds_completion.cpp` prints the stack
(`backtrace` is called once at startup so the handler does not load libgcc after a corruption;
addresses resolve with `addr2line -f -C -e bin-hip/ds-completion <+offset>`), and
`scripts/spec-measure.sh` notes a nonzero exit code on the prompt's summary line. No workaround
(an `_exit` after the results would hide where it is).

## Step 94: step 70's verify halves, traced: why they lose (closed)

Step 70 let a verify step run as the prompt does in two halves (A's CPU experts while die 0 runs
B's attention, and back) and found it 10-13% slower without measuring why; die 0 and the CPU
still take turns (~25 ms of CPU experts per code step against die 0's ~54 ms), so it was the
triage's largest open idea. Its patch (`results/decode-next/verify-halves.patch`,
`DS_VERIFY_HALVES=1`) still applies; traced against step 88's traces
(`results/decode-next/verify-halves-trace.txt`, new `results/decode-next/trace_overlap.py`):

| a 6-token code step, median ms | without halves | halves (traced) |
|---|---|---|
| the step | 89.4 | 128.2 |
| die 0 busy | 54.5 | 82.6 |
| the CPU's experts | 30.4 | 32.6 |
| both at once | 7.6 | 4.2 |
| the host waiting for die 0's lists | 23.5 | 0.1 |

Untraced: cpp-matrix 50.62 -> 43.85 t/s (-13%), tcp-udp 35.53 -> 29.37 (-17%), outputs identical.
The halves overlap less, not more, and the host becomes the bottleneck; but the cause is die 0's
own work. Its dense part reads weights: ~29 ms for one token, +4-5 ms per further token (die 0
busy by verify size without halves: 1 token 28.9 ms, 2: 34, 3: 42, 4: 50, 5: 50, 6: 54.5). Two
halves of 3 tokens read every weight twice, ~2 x 42 = ~84 ms against 54.5: ~30 ms more on die 0,
more than the CPU's whole 25-30 ms could hide even with a perfect launch thread. A verify step's
tokens must share one weight read on this machine (the prompt's 512-token chunks amortize it, so
there the halves pay, step 38). Closed for good; the patch stays as it was.

Correction to step 90: the ~65% of a token's time that does not scale with the GPU clock is not
only the CPU side: GPU kernels bound by HBM bandwidth (the fp8 GEMVs) do not scale with the shader
clock either.

## Step 95: llama.cpp upstream cannot read our GGUF files; the fork stays

Setting up a second machine raised whether the llama.cpp fork (branch `deepseek41`, one commit,
`b72050d03`, on upstream `797de63b2`) could give way to upstream, which has since merged
DeepSeek-V4.1 support. It cannot, for these files: upstream `a4d4f2fd4` loads Unsloth's 1017
UD-Q8_K_XL without an error and generates garbage (`results/dist/llama-cpp-fork.txt`). Exactly one
tensor is the cause: the Engram table `per_layer_token_embd.weight` has ggml type 43, which the PR
(and so the files) defines as MXFP8 (33 bytes per 32 values: 202.76 GB) and merged ggml as plain
`F8_E4M3` (1 byte per value: 196.61 GB, misaligned rows, scale bytes read as weights). Upstream's
converter writes the table as BF16 instead; the MXFP8 quants (UD-Q3/Q4/Q8_K_XL) are known broken
upstream (llama.cpp issue #31385, open). Details, the options and the evidence:
`docs/llama-cpp-upstream.md`.

Kept: the fork, until a newer DeepSeek model is quantized with the merged code. A fresh machine gets
it pinned by hash (`git fetch origin b72050d03ae1...`, the head of PR #30817). Checked here from a
fresh clone: `fp8pack` regenerates `dense-fp8.gguf` byte for byte, two held-out prompts give the
reference outputs byte for byte (49.60 and 35.47 t/s), and its `llama-completion` matches the fork's.

## Step 96: the exit abort revisited: a wider window, three teardown fixes, more in the handler

A second reading of the teardown against step 93 (`results/decode-next/exit-abort-step96.txt`):

- **Step 93 placed the abort too late.** The last line before both aborts (`# expert cache: ...`)
  is printed before the cache's loader is stopped, not after. So the loader's shutdown is inside
  the window: on stop the four loader threads woke together and each freed its stream, its 2 pinned
  and 2 device buffers and its 3 events at the same moment.
- **The expert tensors stayed registered at exit:** ~269 GB of the model's mapping registered with
  HIP for direct loads (step 43), never unregistered; the mapping was then removed and HIP's own
  exit ran after it. On every run, so not by itself the rare abort.
- **A possible hang:** `~ExpertLoader` set `stop` without the mutex its threads wait under, so a
  wakeup could be lost and the join never return (not seen).

The first tested alone: `bin-hip/bench-loader-exit` (new) does only that shutdown, one thread per
die, ~37 ms per iteration: 7,800 concurrent shutdowns in all, no abort. So concurrent HIP frees
alone do not show it (threads that had served thousands of loads from registered memory are not
covered).

Changed, each right on its own: `stop` set under the mutex; the loader threads free their GPU
objects one at a time; the expert tensors unregistered once the threads are joined, before the
model's mapping goes (4,308 pieces, no measurable time). ja-email and py-lru after it: outputs
identical, 33.76 and 42.80 t/s, clean exits. If the abort never returns we will not know which
change it was; if it does, the handler now says more.

**The handler** (`ds_completion.cpp`, state in `src/fatal.h`) prints, besides the stack: the
shutdown phase (set at each step: the loader's stop and unregistering, the draft, the CPU kernel,
the dies' buffers, the home die's, `main`'s locals, after `main`), the thread's name and whether
it is the main thread (the loader's are named `load-die<N>`, `load-register`), and the loads
started / finished per die. Checked with `kill -ABRT` during a run:

    # fatal signal 6; phase: run; thread: ds-completion (the main thread); loads started / finished per die: 0/0 658/658 664/664 660/660

`main` now destroys the runtime explicitly before its other locals, so the phases around it are
exact. Not done (needs sudo): `kernel.core_pattern` to a file instead of apport, for a core.

## Step 97: the dies' results in smaller copies, the staged block in one

A review of step 88's traces for local misses (`results/decode-next/local-review.txt`): each of
die 0's spans by verify-step size, against the kernel bench and the code. Two things stood out;
this step is the first, step 98 the second.

**The tail** (the triage's item 4, "measure only"): after the CPU's rows, die 0 waits for dies 1-3
in about a third of a 6-token step's layers and 60% of a 1-token step's (the CPU often has
nothing there). Their path is all copies through the host: the lists and x out (2 copies), into
each die (2), the kernel, the rows back to the host and into die 0. A short forward issues the
copies back before the host knows the counts (step 71), so each took the bound: 6 rows per token,
720 KB per die and direction at 6 tokens, while a die holds 1.5 rows per token on average. From
the last die's end to die 0 having the rows: 53 us at 1 token, 142 at 6.

Changed (short forwards only, `hip/rt.cpp`):
- **The first copy takes 3 rows per token** (`early_rows_per_tok`); a die with more (3.5% of the
  (die, layer) results) gets a second copy for the rest, issued by `moe_finish` once the counts
  are known. `DS_EARLY_ROWS=1` forces second copies everywhere: the same output.
- **The staged block is one copy:** a short forward's lists sit in the last 8 tokens' list slots,
  next to x, so the lists and x leave die 0 in one copy and enter each die in one.

Pure data movement: every output identical. Held-out mean **41.10 -> 41.96 t/s (+2.1%)**, every
prompt +1.6% to +3.6% (the prompts with short steps most).

**The exit abort, a third time** (ja-email in this step's run, `malloc_consolidate(): invalid
chunk size`; `results/decode-next/exit-abort-step96.txt`), now with step 96's handler: phase
"after main", the main thread, no load in flight. The stack is libamdhip64's exit handler
(`__cxa_finalize`) into libhsa-runtime64's shutdown, which calls `free` and fails glibc's heap
check. So all of our teardown had finished, step 96's three fixes did not remove it, and it is
either the HSA runtime's own shutdown or a heap damage from earlier that is noticed there (10
ASan runs were clean, step 93). Both libraries are stripped. Outputs and timings are unaffected
(they are complete before it). Ending the process with `_exit` after our teardown would avoid it
and would also hide an earlier corruption; not done, documented only.

## Step 98: the compressor's projections once per chunk

The second find of step 97's review: `attn_prep` ran the compressor's two projections (`cmp_kv`,
`cmp_gate`: 512 x 5120 f32, 10 MB each) once per token, on the four layers that build compressed
keys (2, 8, 14, 20): ~139 us per token and layer, 4.5 ms of a 6-token step, growing 0.74 ms per
token while everything around it was batched (steps 24, 66-68). PLAN listed its time but had an
item only for the indexer.

Now `attention()` computes both for the whole chunk with `k_gemv_f32_m` (each weight read once
per 8 tokens; every row is the one-token kernel's, bit for bit), and `attn_prep` takes its
token's rows: the group state, the pooling and the latent stay token by token, in position order.
Prompt chunks take the same path.

Every output identical. Held-out mean **41.96 -> 42.52 t/s (+1.3%)**: code and structured prompts
+1.4% to +2.2%, the chat prompts with short steps flat (-0.1% to +0.6%). With step 97: **+3.45%**
since step 90.

Left from the review (PLAN): the compressor's per-token copies in one kernel; the hc projection
and split in one kernel (~1 ms per step, the reduction order must stay); the draft's head as a
lossy fp8 copy (~1 ms per step, 0.66 GB of die 0, acceptance to simulate); the dies' three copies
into die 0 as one.

## Step 99: the review's leftovers (three tried and not kept, one estimated)

The four smaller items left by step 97's review (`results/decode-next/review-leftovers.txt`;
every variant's outputs identical to the references):

- **The hyper-connection kernels fused** (`hc-mix.patch`): the hc_fn GEMV's split sum, `hc_split`
  and `hc_pre_norm` in one kernel, statement for statement (2 launches per sublayer instead of 4).
  35.2 us against 35.7 for the separate calls, and no change in a run. The time is the kernels'
  work (one block per token: its reads of 20,480 values, two block sums, 20 Sinkhorn iterations
  ~5 us), not their launches: step 65's conclusion again, now with the kernel written.
- **The compressor's group state, pooling and latents per chunk** (`compressor-chunk.patch`): one
  kernel walks the chunk's tokens per element (slot writes, a pooled latent per completed group,
  the commit rows), then the latent chain runs once for all groups. Held-out mean 42.52 -> 42.52
  t/s; the prompt gate passes (chunks 1, 8, 13, 512) and a 1,989-token prompt gains 1.1% (67.0 ->
  67.8 t/s). Under the bar for decode; step 98 had taken the part that mattered (the two 10 MB
  reads per token).
- **One gather stream per die** (`gather-streams.patch`), so a die's copy into die 0 waits for its
  own die only instead of queueing behind the others in die order: ~0.5% slower on three prompts
  (52.04 / 36.54 / 34.29 t/s against 52.2-52.4 / 36.7-36.9 / 34.4-34.5). The copies share one
  engine; more streams add waits and no overlap.
- **The draft's head as a lossy fp8 copy** (not built): the bf16 head through LDS already reads at
  ~600 GB/s (1.32 GB in 2.2 ms at 5 tokens); the fp8 GEMV at 5 inputs reads at ~240 GB/s (step
  75), so half the bytes would take ~2.7 ms. Only with the restructured multi-input fp8 kernel
  (PLAN, "big"), and it would cost 0.66 GB of die 0.

So the review's yield is steps 97 and 98 (+3.45%); what is left in die 0's front is kernel work
at the memory limit or the known multi-input fp8 problem.

## Step 100: traces at step 98

The traces in `results/trace/` were step 88's; regenerated at step 98's code (`e23d8fe`: steps 97
and 98 changed the verify step), with `compare-step88.txt` and `critpath.txt`. Outputs identical;
47.60 and 33.29 t/s traced (52.41 and 36.85 untraced).

A 6-token code step (cpp-matrix, medians, ms): 89.4 -> 87.1. Die 0's front 53.9 -> 52.3, the tail
(its wait for dies 1-3) 6.3 -> 4.4, its wait for the CPU 24.5 -> 26.5 (the CPU's own time, which
neither step touched: 30.4 -> 32.5, run to run), outside the layers 5.0, the draft 8.3. Over all
of cpp-matrix's steps: attn.compressor 4.0 -> 2.5 ms per step, the wait for the dies 5.0 -> 3.6,
dispatch 2.5 -> 2.1. PLAN's section B has the spans.

## Step 101: weight rows a multiple of 4096 bytes apart read slowly; the fp8 matrices' rows padded

Started as the question behind PLAN's "big" item: what limits the fp8 GEMV at several inputs?

**The ceiling** (`results/decode-next/fp8-probe.txt`, bench-only variants of the kernel, not
exact; `fp8-probe.patch`): with the activations loaded once and nothing decoded, all 6 inputs' dot
products cost about what one input costs today (attention output A 66 us against 57.8 at one input
and 121.6 at six; B 79.5 / 85.3 / 155.4; engram 238 / 203 / 461). So the multiplies are not the
limit; bringing each lane its activations every step is. And more rows per wave, which would
spread that cost, slowed even the bare weight loads (output A's shape: 64 us at 1 row per wave,
250 at 4).

**Why** (`bin-hip/bench-row-stride`, new: the kernel's load pattern alone over a random matrix;
`results/decode-next/row-stride.txt`): it depends on the row length. 5120 rows of 8192 bytes read
at 279 GB/s, and worse with more rows per wave (122 at 8); the same bytes with the rows 64 bytes
further apart read at 715 GB/s at any rows per wave. Likewise 8192 x 4096: 79 GB/s at 8 rows per
wave, 679 padded. Rows a multiple of 4096 bytes apart put every wave's loads at the same offset
within a page, and those collide in the GPU's caches (which cache and how was not established;
the effect is measured). Rows of 1280 or 5120 bytes show little or none of it.

**The change:** `fp8_row_stride(K)` (`hip/fp8_gemv.h`): a matrix whose K is a multiple of 4096
gets its rows K + 64 bytes apart in its device copy (the runtime uploads the fp8 file tensor by
tensor, those row by row; the draft's likewise), and the three fp8 kernels take the stride. That
is the two attention output matrices of every layer (80 matrices with the draft's, +37 MB on die
0: 3 startup experts fewer there). The bytes and every sum's order are unchanged: `bench-fp8
--bitwise` 36 of 36, every held-out output identical. `DS_FP8_PAD=0` gives the old layout.

| us per call (`bench-fp8`) | 1 input | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|
| attention output A (8192 x 4096) | 58.0 -> 45.4 | 65.4 -> 51.0 | 100.8 -> 77.2 | 116.6 -> 97.3 | 123.2 -> 113.3 |
| attention output B (5120 x 8192) | 86.1 -> 57.3 | 101.5 -> 62.3 | 148.3 -> 93.3 | 151.8 -> 113.1 | 158.4 -> 131.8 |

Held-out mean **42.52 -> 43.55 t/s (+2.4%)**: the prompts with short steps gain most (ja-email
+5.6%, tcp-udp +3.1%, zh-travel +2.9%; cpp-matrix +0.5%), as the table says: at one or two inputs
the kernel was bound by these reads, at six by the activations. Prompt speed is unchanged (the CPU
bounds it).

Open after this: the same check on the other kernels' matrices (the router's and the compressor's
rows are 20,480 bytes apart, the hyper-connection projection's 81,920, the head's 10,240); and the
six-input case, where more rows per wave is still not faster with padded rows (the sweep's best
stays 2), so the activations' cost needs the kernel change itself. One lead from the sweep: the
8- and 16-lane splits read at 450-520 GB/s at six inputs (they share decoded activations across
a block's 64 rows) but fix another order of additions; the 64-lane order could be kept on such
a split by letting each lane carry several of the 64 partial sums.

## Step 102: step 101's check on the other kernels; launches that fill the GPU's wave slots exactly

Step 101's question on the matrices of the other kernels, and what turned up on the way
(`results/decode-next/wave-slots.txt`).

**Row padding** (`bin-hip/bench-kernels --stride`, new: the f32 / bf16 GEMVs with rows K apart or
padded, outputs compared bit for bit). Only the router gains (rows 20,480 bytes apart: 20.4 -> 17.1
us at one input, 28.7 -> 21.8 at three, 36.8 -> 32.2 at six). The head (10,240), the
hyper-connection projection (81,920, 24 rows), the indexer's projection and the Markov head do
not change. The compressor's projections have the router's row length, so they are padded too
(~1 us).

**A launch of 2017-2048 waves takes ~48 us whatever it computes.** The compressor's 512 x 5120
GEMV read 51.5 us at one input and at six, while 448 and 576 rows took 19 and 23. Its grid is
exactly 2048 waves (128 x 4 blocks of 4), the GPU's wave slots (64 CUs x 32). `bin-hip/bench-wave-slots`
(new: a kernel whose waves read N KB each, by wave count):

| waves per launch | empty kernel | 1 KB per wave | 5 KB | 20 KB |
|---|---|---|---|---|
| 1792 | 3.3 us | 4.5 | 14.8 | 71.4 |
| 2016 | 3.4 | 4.8 | 16.2 | 79.7 |
| 2020, 2032 | 8.4 | 9.6 | 19.8 | 82 |
| 2040, 2048 | **48.2** | **48.2** | **48.4** | 93.8 |
| 2052 | 3.5 | 5.3 | 55.2 | 110.0 |
| 2112 | 3.5 | 5.0 | 25.6 | 90.9 |
| 2304 | 3.6 | 5.0 | 19.1 | 114.3 |
| 4096 | 4.8 | 6.9 | 62.5 | 139.2 |
| 2048 as two launches (768 + 1280) | 5.7 | 7.4 | 19.2 | 78.7 |

The same with 64-, 128-, 512- and 1024-thread blocks: it is the wave count, not the grid's shape.
Later multiples of 2048 cost a light kernel ~30 us more than their neighbours (4096, 6144, 8192).
What the dispatcher does there was not established; the effect is measured. Two launches avoid it
for a light kernel and cost a heavy one 10-15% (4096 waves x 20 KB: 139 -> 173 us).

**Which of the runtime's launches are there** (`results/decode-next/hip_launch_waves_shim.cpp`, an LD_PRELOAD
count of every launch by kernel and waves, and `results/decode-next/launch_waves.py`; tcp-udp, 382 k launches):
7,920 on the floor, about 55 per verify step. Most are fp8 GEMVs that take longer than 48 us
anyway: attention query B (2048 waves at 2+ inputs, 4096 at one) and output A (8192 / 4096). As two
launches those were slower in every case (query B 61.8 -> 66-67 us at one input, output A 46.1 ->
51), so they stay. The light ones: the compressor's two projections (~7 launches per step) and
the activation quantize of 4 tokens of the attention output (131,072 values = 512 blocks; 5.5
per step on average, 48 us against ~19).

**The change** (three small pieces, the same bits; `bench-kernels --bitwise` 28 of 28, `bench-fp8
--bitwise` 36 of 36, every held-out output identical):
- `stall_split()` (`hip/fp8_gemv.h`): a grid of 2017-2048 waves goes out as two launches, blocks
  [0, 3/8) and the rest; used by `fp8_quant_act` and, up to 3 inputs, by the f32 / bf16 GEMV
  (the compressor, with its rows padded: 51.4 -> 29.2 us at one input, 51.5 -> 39.4 at three; at
  six the two launches took 61 us against 51.5, so from 4 inputs it stays one launch). `DS_STALL_SPLIT=0` turns it off.
- `f32_row_stride(K)` (`hip/kernels.h`): the router's and the compressor's matrices sit with rows
  K + 16 floats apart on the GPU (`DS_F32_PAD=0`: K); the GEMVs take a row stride.

Held-out mean **43.55 -> 44.00 t/s (+1.0%)**, every prompt up (py-lru +2.1%, tcp-udp +1.6%,
cpp-matrix +1.1%, zh-travel +1.0%, sql-report +0.9%, summary-json +0.7%, geometry and ja-email
+0.5%); long-proof 56.04 t/s. The compressor's split alone, measured first on two prompts, showed
nothing (38.04 / 38.18 -> 38.02 / 38.30 and 36.45 / 36.40 -> 36.38 / 36.39 t/s), so the parts were
not separated further: each is a few tenths of a percent at most by its launch counts.

**Tried, not kept: the expert slots padded** (`results/decode-next/pool-pad.patch`). A slot's
six parts (gate, up, down: codes and scales) all start a multiple of 4096 bytes from the pool's
base, and slots are a multiple of 4096 apart. With 256 bytes after every part: py-lru 45.77 /
45.62 -> 46.16 / 45.94 t/s, cpp-matrix 53.34 / 53.08 -> 53.15 / 53.05; 1280 bytes: 45.92 and
52.75. About +0.25% over the two, inside the runs' spread. (An expert's rows are 2560 or 1152
bytes: 8 and 32 offsets within a page, not one.) One of those runs ended with step 96's exit
abort, again after main in the HSA runtime's shutdown.

Step 101's check is closed with this: the padding gains where rows are long and few offsets
repeat (the attention outputs, a little the router), nowhere else. Open: the 6-input fp8 kernel
(step 101's lead), and whether query B's and output A's wave counts can leave the multiples
without two launches (their rows per wave must divide 32; a 3-wave block does not change the
count).

## Step 103: the fp8 GEMVs by wave count: no penalty on multiples of 2048; rounds of ~512 waves at several inputs

Step 102 left one question: attention query B and output A launch on multiples of 2048 waves
(~50 launches per verify step); as two launches they were slower, which does not say whether
they pay for the multiple. The test: the same kernel and split over a matrix cut by a few waves'
rows (`bench-fp8 --waves`, new; `results/decode-next/wave-rounds.txt`).

**They do not pay.** On the multiple they are a little faster than just below it:

| us per call, one input | on the multiple | 4 waves fewer | 64 fewer | 512 fewer |
|---|---|---|---|---|
| attention query B (4096 waves) | 60.5 | 64.7 | 64.7 | 58.1 |
| attention output A (8192 waves) | 45.3 | 48.7 | 50.4 | 48.0 |

and the same at 2, 3 and 6 inputs (query B at 2048 waves: 63.6 / 67.5, 67.7 / 70.9, 78.4 / 82.0;
output A at 4096: 50.9 / 54.0, 77.2 / 76.9, 113.6 / 115.5). So step 102's floor concerns light
launches only, and those are handled. Closed.

**What the sweep shows instead:** the several-input kernels take time in steps of about 512
waves, and a launch a little over a multiple of 512 pays for a whole further round:

| us per call | waves today | today | 128 waves fewer | 256 fewer |
|---|---|---|---|---|
| attention query A, 3 inputs | 640 | 25.7 | 20.8 (512) | 19.5 |
| attention query A, 6 inputs | 640 | 30.0 | 21.6 (512) | 21.2 |
| shared expert gate (and up), 3 inputs | 1152 | 36.1 | 27.4 (1024) | 27.1 |
| shared expert gate (and up), 6 inputs | 1152 | 45.3 | 37.4 (1024) | 36.9 |
| shared expert down, 3 inputs | 640 | 25.6 | 22.0 (512) | 21.0 |
| shared expert down, 6 inputs | 640 | 31.7 | 26.4 (512) | 25.6 |

The last 128 waves (10-20% of the rows) cost 4-9 us, the next 128 removed almost nothing. The
one-input kernels fall smoothly (query A, 1280 waves: 11.7, 11.3, 9.9). The likely reason, not
verified: with one accumulator per input and row the kernel needs more registers, so fewer of its
waves fit on the GPU at once (the compiler's occupancy warnings for the larger instances point
the same way), and the waves beyond a full set run as a short extra round.

**Worth, if the extra round went away for free:** per layer at 3 inputs ~5 + 2 x 9 + 4 = 27 us, at
6 inputs ~8 + 2 x 8 + 5 = 29 us; over the layers about 1.2 ms of a 65-97 ms step, 1-1.5%.
Nothing is changed here: the wave count is rows / rows per wave, the rows per wave must divide 32
(1, 2, 4, 8: the sweeps chose 2), so removing the tail means some waves taking a third row, or
fewer registers per wave. Both belong to the several-input kernel's design (PLAN's "big" item),
where this is now one of its measurements.

## Step 104: the fp8 GEMV at several inputs: 16 or 32 physical lanes carrying the 64 sums

PLAN's "big" item. What fixes a 64-lane row's bits: lane l adds its steps (k = 16 l, 16 l + 1024,
...) in order into one partial sum, and the 64 sums meet in a fixed tree (lanes 32 apart, then 16,
8, 4, 2, 1). Any kernel that forms the same 64 sums and the same tree gives the same bits,
whichever lane does the work. And what costs at several inputs (step 101's probe): with 64 lanes
per row a wave holds one or two rows and loads and decodes every input's activations for itself.
The 8- and 16-lane kernels share one decoded tile per block of 16-64 rows through shared memory
and read the large matrices at 450-620 GB/s at 3-6 inputs (64 lanes: 290-450), but add in
another order.

**The kernel** (`fp8_gemv_virt_kernel`, `hip/fp8_gemv.hip`): the shared-memory kernel's work
split over P = 8, 16 or 32 physical lanes per row, each lane holding 64 / P accumulators per row
and input. In a 1024-code tile a P-lane kernel's lane l already takes the steps k0 + 16 (l + s P),
s = 0 .. 64 / P - 1: exactly the one step each of spec lanes l, l + P, l + 2 P, ... there. Step s
adds into accumulator s instead of a shared one; at the end the tree's first levels are sums
inside the lane, the rest the shuffles over P lanes. Loads, decodes and dot products are the
shared-memory kernel's. The one-input kernel is untouched and stays the specification. Needs K a
multiple of 1024 and a block's rows in one activation group (true for the 64-lane matrices).

**Measured** (`bench-fp8 --virt`, new: every layout against one-input calls bit for bit, and
timed; `results/decode-next/fp8-virt.txt`): all layouts identical at 2-8 inputs; `--bitwise` 63 of
63. The extra accumulators cost: the attention outputs reach about two thirds of the 8- / 16-lane
kernels' speed-up (output A at 6 inputs: 113 us, 68 for the best plain 8-lane layout, 79 here).
The layout per matrix and input count is a measured table (`virt_choice`); 2 inputs and matrices
under 1024 rows stay on the 64-lane kernel. `DS_FP8_VIRT=0` turns it off.

| us per call (64-lane -> the built-in choice) | 3 inputs | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|
| attention output A (8192 x 4096) | 77.2 -> 60.4 | 97.4 -> 63.5 | 101.8 -> 71.5 | 113.4 -> 79.4 | 184.0 -> 89.9 |
| attention output B (5120 x 8192) | 93.2 -> 72.4 | 113.1 -> 82.5 | 112.4 -> 98.3 | 131.6 -> 105.6 | 170.1 -> 100.0 |
| shared expert gate, up (2304 x 5120) | 36.2 -> 28.0 | 42.0 -> 29.9 | 40.6 -> 34.3 | 45.3 -> 42.3 | 75.7 -> 42.4 |
| engram projection (25600 x 6144) | 312.9 -> 266.3 | 394.4 -> 279.6 | 417.0 -> 305.0 | 466.9 -> 340.8 | 675.4 -> 360.2 |
| attention query A (1280 x 5120) | 25.6 -> 23.1 | 27.0 -> 24.3 | 27.1 (kept) | 30.0 -> 28.2 | 59.7 -> 30.4 |

The shared expert's gain is partly step 103's extra round going away (1152 waves become 144-288).

Held-out mean **44.00 -> 44.57 t/s (+1.3%)**, every output identical: geometry +2.2%, py-lru and
summary-json +1.7%, cpp-matrix +1.5%, sql-report +1.0%, ja-email +0.9%, tcp-udp +0.7%, zh-travel
-0.1% (its steps are mostly 1-2 tokens, which do not use the kernel); long-proof 56.04 -> 57.11.
Less than the table suggests (~60 us per layer at 3-6 inputs would be ~3% of a step): not
explained here; the next traces will show what the dense front takes now.

Open: the prompt's many-input kernel is now slower than slices of 8 through this one on the large
matrices (output A at 64 inputs 1008 us against 720, B 1118 / 801, engram 4282 / 2878; same
bits), though the CPU bounds prompt speed; 2-input calls; fewer registers per lane.

## Step 105: traces at step 104, and why its gain was under the bench's

Step 104's bench table added up to ~3% of a 3-6-token step; the held-out mean rose 1.3%. The
traces in `results/trace/` were step 98's, so: new ones at step 104 (`compare-step98.txt`,
`critpath.txt`), and the same build traced with the new kernel off (`DS_FP8_VIRT=0`) and on
(`results/decode-next/virt-onoff.txt`).

**The kernel delivers in the runtime what the bench measured.** cpp-matrix, ms per verify step
over all its steps, off -> on: attn.out 9.49 -> 7.65 (-1.84), ffn.shared 9.20 -> 8.30 (-0.90),
engram 1.28 -> 1.08, the draft 8.23 -> 7.98: 3.2 ms of GPU work, 3.6% of the ~88 ms cycle. (The
bench predicts ~2.3 ms for attn.out at this prompt's mix of step sizes: 80% arrives.)

**Three reasons the mean shows 1.3%:**
1. The shared expert's 0.9 ms is not on the critical path: it runs while the CPU computes its
   experts, so die 0 only waits longer (ffn.wait_for_cpu_experts 29.53 -> 30.66). What is on the
   path is attn.out, the engram and the draft: 2.3 ms, 2.6% on a code prompt.
2. The CPU's experts were 0.4 ms slower in the "on" trace (36.07 -> 36.45, cpu.gate_up and
   cpu.down both ~1%), which is their run-to-run spread (step 100 saw 30.4 -> 32.5 at 6 tokens).
   The layers' total fell 1.50 ms, the cycle 1.75.
3. Untraced and back to back, the kernel is worth **+2.0% on cpp-matrix** (53.56, 53.56 -> 54.64,
   54.67 t/s) and **+2.1% on geometry** (54.21, 54.16 -> 55.37, 55.25), which matches 1.75 of 88 ms.
   The held-out mean is lower because three of its eight prompts take mostly 1-2-token steps
   (tcp-udp 2.1 tokens per step, ja-email 1.8, zh-travel 1.5), which do not use the kernel:
   +0.7%, +0.9%, -0.1%.

So the +1.3% is the kernel's whole effect on this prompt set, and nothing is lost in between;
the ~3% was my arithmetic counting the shared expert as critical and every prompt as code.

**Where a step goes now** (cpp-matrix, 6-token steps, medians): 84.8 ms, plus the draft's 8.1
before it. Die 0's dense front 48.2 (52.3 at step 98), its wait for the CPU's experts 26.7, its
wait for dies 1-3 4.7, outside the layers 5.0. Since step 98 over all steps: attn.out 11.52 ->
7.65 ms (steps 101 and 104), the layers 82.8 -> 78.6; tcp-udp: attn.out 8.74 -> 5.83, the layers
53.3 -> 50.1. Traced 49.26 and 34.88 t/s (54.03 and 38.89 untraced).

What this says about the next step: on code, die 0's wait for the CPU (~27-31 ms per step) is
now the largest single piece, and any saving in the shared expert stays invisible until that
wait shrinks. The dense front's largest spans: ffn.shared 8.3 (hidden), attn.out 7.7, attn.core
5.7, attn.q 5.1, hc 5.0.

## Step 106: drafting ahead, estimated from the draft's logs (not built)

The draft runs serially on die 0 (8 ms per step: three layers 4.3, of them the routed experts 1.6,
the head 2.15, the Markov bias 1.0), and during it dies 1-3 and the CPU idle. Spreading its
experts over the dies would save little (1.6 ms to split, ~100 us of handoff per layer, the
memory zero-sum). The larger idea is PLAN's "drafting ahead": start the next draft on another die
while the verify runs, from a guessed anchor. Estimated before building anything
(`results/decode-next/draft_ahead_sim.py` over step 92's draft token logs; `results/decode-next/draft-ahead.txt`).

**When the guess holds:** every verified draft is accepted and the main model's own next token
equals the draft's next guess (drafted token n + 1, when n < 5 were verified).

| prompt | steps | the guess holds | share | est. gain |
|---|---|---|---|---|
| tcp-udp | 142 | 40 | 28% | +2.6% |
| py-lru | 99 | 36 | 36% | +2.8% |
| cpp-matrix | 65 | 13 | 20% | +1.2% |
| sql-report | 77 | 10 | 13% | +0.8% |
| geometry | 85 | 24 | 28% | +1.9% |
| zh-travel | 194 | 44 | 23% | +2.5% |
| ja-email | 174 | 43 | 25% | +2.7% |
| summary-json | 28 | 8 | 29% | +1.8% |
| mean | | | 25% | +2.0% |

**Two limits:**
- **The draft cannot start until the verify is nearly done.** It reads the main model's hidden
  states at layers 37-39 (of 40) for the tokens just verified (`DSpark::seed`), so only the last
  layer, the head and the commit can overlap it: ~5.5 ms of its 8 (the table's figure; with the
  whole 8 ms the mean would be +3.0%).
- **Code steps have no guess.** There the rule mostly verifies all 5 drafts (34 of 65 steps on
  cpp-matrix, 34 of 77 on sql-report) and the draft's block is 5: no sixth token to start from.
  Counting every fully accepted 5-draft step as a hit (a sixth guess always right; it would take
  a second draft call) bounds the mean at +3.3%.

**Not in the table:** issuing a draft takes ~0.65 ms of the host thread, which is driving the
verify's last layers then: without a second host thread that lands on every step and about
halves the gain. The draft would have to move to die 1 whole (a second copy costs ~410 expert
slots), with the hidden states copied over each step.

So ~+1% without a helper thread, up to +2% with one, least on code, for a change to the
speculative loop, the draft's placement and the host's threading. Not built.

A correction found on the way: the model has 40 layers; step 103's and 104's per-step estimates
multiplied per-layer savings by 43 (~7% high). No measurement is affected.

## Step 107: a second draft block before the verify, in shadow (not built)

On code more than half the steps verify all 5 drafts and accept them, and an extra verified token
costs ~3 ms against ~75 ms for a new step. The draft's block is 5, so more drafts per step means a
second draft call from the first block's last token, without the main model's states for those 5
tokens (the draft reads them from layers 37-39 of the verify that has not run yet). Whether such
a block is any good was unknown, so it was measured without using it.

**How:** `DS_DRAFT2_LOG` (a study log like step 92's) runs two extra blocks after every draft and
writes them with their confidences: "gap", the block at its true positions with the window of
main-model states 5 positions behind (`DSpark::draft`'s new `gap` argument), and "shift", as if it
followed the window directly. The log ends with every generated id, so each block is scored
against what the main model went on to emit (`results/decode-next/draft2_sim.py`,
`results/decode-next/draft2.txt`; the logs themselves, `results/decode-next/draft2/*.log`, are not in git,
as step 92's: REPRODUCE has the command; every output identical).

**The second block is weak.** Of the steps that verified 5 drafts and accepted all of them:

| prompt | such steps | second block ("gap"): first draft right | mean accepted of its 5 |
|---|---|---|---|
| cpp-matrix | 29 | 13 | 1.24 |
| geometry | 31 | 17 | 1.42 |
| sql-report | 29 | 12 | 0.97 |
| py-lru | 19 | 9 | 1.42 |

Its first token is right under half the time, where the first block's drafts on these steps were
all right. "shift" is worse (0.4-1.1 accepted). The chat and Chinese / Japanese prompts hardly
have such steps (0-4 each).

**Every rule loses.** With 8 ms for the second draft call on each 5-draft step and the run's
fitted cost per extra verified token: always verifying its first 1, 2, 3 or 5 drafts changes the
8-prompt mean by -1.7%, -1.8%, -2.3%, -4.3%; using its own confidence (the product above 0.5 or
0.7) -0.8% and -1.0%. An oracle that calls the second draft only when it will be accepted, and
verifies exactly that far, gains +3.2% (cpp-matrix +8.0%, geometry +7.7%): the bound, not
reachable with the confidences this block gives.

Not built. The shadow log and the `gap` argument stay (off by default; no change without the
variable). What it says about the draft: its accuracy comes from the main model's states right
behind the block; five tokens behind, it drafts like a much weaker model.

## Step 108: an interactive chat session (`-i`)

A first step towards serving the model: `ds-completion --chat -i` keeps the model loaded and
reads one user line per turn (`scripts/chat.sh` is the launcher with the fast configuration; an
empty line or the end of input ends the session).

**No reset, no recomputation.** Every turn's tokens are appended to the same context, in the
format `encoding.py` renders a chat: the reply's end of sequence, then
`<｜User｜>line<｜Assistant｜></think>`. The runtime's prompt pass already starts at the current
position, so a turn costs its new tokens only, and a turn's reply is what a fresh run on the whole
conversation prints.

**What the context must hold: exactly what was printed.** Two details:
- A reply cut by `-n` ends with a token that was printed but never run through the model; it
  is carried into the next turn's tokens (`pending`).
- With `--spec`, the last step of a reply could commit accepted drafts beyond what was printed
  (after an end of sequence among them, or past `-n`). The step now commits only up to there.
  Output unchanged; it matters only when a session continues.

**Checked** (`results/chat/`): a three-turn session's second and third replies are byte-identical
to fresh runs on the conversation before them as one raw prompt, at `-n 200` and at `-n 12`
(every reply cut); a session without speculation prints the same bytes; cpp-matrix, tcp-udp and
summary-json single-shot are unchanged.

**Limits:** `--chat` only. In thinking mode the reference drops earlier turns' reasoning from
the prompt (`drop_thinking`), which one growing context cannot do, so `-i` refuses `--think`
rather than differ from it; that needs a rewind or reset of the context. One line per turn, no
system prompt; each turn prints the usual statistics lines to stderr.

## Step 109: thinking mode across turns: a mark and a rewind of the context

Step 108's session was `--chat` only. In thinking mode the reference renders a finished turn
without its reasoning (`encoding.py`, `drop_thinking`): `<｜Assistant｜></think>answer`, where the
turn was generated after `<｜Assistant｜><think>reasoning</think>`. One growing context cannot do
that: the reasoning has to leave it.

**`Runtime::mark()` / `rewind()`:** one saved point of the sequence. What a position's forward
leaves behind is small: each layer's window ring (640 slots), the compressor's partial group,
the draft's rings; the compressed caches are keyed by position and read only up to the current
one, so the positions run again rewrite them. mark() copies those buffers on the device (~55 MB
on GPU 0, allocated at the first mark); rewind() copies them back and truncates the sequence,
however far it went.

**The session** marks each turn after its `<｜Assistant｜>`. The next turn rewinds there and runs
`</think>`, the answer's tokens, the end of sequence and its own question: everything before the
mark is kept, only the answer runs again (at prompt speed; its states depended on the reasoning).
A reply cut by `-n` inside its reasoning leaves an empty answer, as the reference renders it.
`scripts/chat.sh --think [--effort max]`; its `-n` default is now 30000 (a reply's reasoning
counts).

**Checked against the reference's own rendering** (`results/chat/chat_ref_prompts.py` calls
`encoding.py` for the conversation before each reply; `results/chat/think/`): the second and
third replies of four three-turn sessions are byte-identical to fresh runs on those prompts:
`-n 600`; `-n 20` and `-n 45` (replies cut inside the reasoning and inside the answer); and
effort max with replies up to 2,500 tokens, where the rewind is longer than the window ring. A
session without speculation prints the same bytes; step 108's chat session and three held-out
prompts are unchanged.

**A bug on the way, worth knowing:** the first version's replies after a rewind were wrong and
differed from run to run. A mark followed at once by a rewind already changed the output, and
only when the ring was among the copies. The cause: `hipMemset` (the zero fill of a new device
buffer) is not ordered with the stream's copies, so it could land after the first save into the
buffer. `hipDeviceSynchronize()` after allocating fixes it. Every other buffer of the runtime is
allocated at startup, long before its first use; not audited.

## Step 110: the second machine, and the runtime on a range of layers

**The second machine** (`shower`, the same Mac Pro: W-3245, 755 GB, four Vega II dies, the same
kernel, ROCm 6.3.4 and compiler; 10 GbE to this one, ping 0.20 ms; its Duo cards have no XGMI
links, which the runtime never uses: every hand-off between dies goes through pinned host memory).
Set up: the branch, the llama.cpp fork's CPU build, the fp8 file copied, the model paths linked.
Every model file has the same sha256 on both (`results/split/sha256.txt`). The held-out set run
on both at the same time: every output identical to the references, long-proof identical between
them; **44.60 t/s here, 44.33 there** (-0.6%; `results/spec-measure-sclk6-cacheloads800cacheperiod8-shower/`,
`-tomb-baseline/`).

**How to use it: capacity before parallelism** (the person's suggestion). The simplest split is
the model in two halves, one per machine: each machine's GPUs then hold experts for 20 layers
instead of 40. One hand-off per step each way instead of one per layer (40 x 0.2 ms would be 8 ms
of latency alone).

**Layer 20 is a clean cut.** From the layer table (`ds-inspect`): layers 0-19 read compressed
caches and index picks from layers 2, 8 and 14; layers 20-39 from layer 20 (index picks from 20,
24, 28, 32, 36; the candidate blocks from 20). The engram layers are 1 and 14; the draft reads
layers 37-39 and uses the head. So the only thing that crosses is the residual stream after
layer 19: per token `h` (4 x 4096 floats) and the next sublayer's mix `pre` (4 floats), 64 KB.

**The runtime on a range** (this step; no network yet): `--layers a-b` loads a contiguous range
(the loader and the expert placement already took a layer list). A range that does not start at
layer 0 takes each token's stream from the host instead of the embedding (`Runtime::stream_in`);
one that does not end at the last layer has no head and copies the stream out (`stream_out`). A
range uploads only its own dense weights, the head only with the last layer, and fetches engram
rows only if it has an engram layer. The draft is refused without the last layers.

**Checked** (`results/split/teacher.txt`): `--teacher` runs a token sequence (a held-out prompt
and its reference output) through verify + commit in chunks of 5 and prints the greedy next id
after every position. The whole model; then layers 0-19 writing the stream to a file
(`--stream-out`); then layers 20-39 reading it (`--stream-in`): the ids are identical at every
position, on cpp-matrix (325), geometry (375) and zh-travel (317), with and without the expert
cache. Single-shot outputs and step 108's chat session are unchanged.

| | whole | layers 0-19 | layers 20-39 |
|---|---|---|---|
| dense fp8 weights on GPU 0 | 6.41 GiB | 3.34 | 3.06 |
| small weights (head, norms, ...) | 1.75 GiB | 0.29 | 1.47 |
| expert slots (no draft) | 6,523 | 6,794 | 6,747 |
| share of its expert pairs on GPUs | 42.5% | 88.5% | 87.9% |

**A first signal, not a measurement:** the same test's time for all positions, whole against
front + back: cpp-matrix with the static placement 7.82 s against 1.83 + 1.87; zh-travel with
the cache 4.91 s against 1.88 + 1.97 (-22%). Teacher-forced, fixed chunks, no draft, no network.

Next: two processes over TCP (first both here, front on dies 0-1 and back on dies 2-3), the
speculative loop driving the front, the back holding the head and the draft.

## Step 111: the two halves as two processes, then on two machines: 44.6 -> 50.9 t/s

**The link** (`hip/peer.h`): the front (layers 0-19) drives and is used as the whole model would
be: `--layers 0-19 --remote host:port`. The back (`--layers 20-39 --dspark .. --serve port`)
holds the head and the draft and serves one front. Every message mirrors one `Runtime` call, so
both sides run the code one process runs, in the same order, and the floats cross as they are in
memory:

| message | to the back | answer |
|---|---|---|
| CHUNK | prompt tokens and their stream | none: the front goes on with its next chunk |
| DECODE | one token, its stream | the logits, if wanted |
| VERIFY | a chunk and its stream | the next ids |
| COMMIT, MARK, REWIND | a number | none |
| DRAFT | the anchor | the draft's ids and confidences |

Plain blocking TCP with `TCP_NODELAY`. In `Runtime`, prefill / decode / verify / commit / draft /
mark / rewind do their part and hand the rest to the back (`peer`), so `ds_completion.cpp`'s
loops (speculation, `-i` sessions) are unchanged. A speculative step is two round trips: the
draft, then the verify (64 KB per token up, a few ids down).

**First on one machine** (front on dies 0-1, back on dies 2-3, localhost): cpp-matrix
byte-identical at 48.7 t/s (no capacity gained there, by construction). It found an old bug: with
the expert cache, the runtime reset the current device to the home die's *index* instead of its
device (a local `home` shadowing the outer one): right only with `--gpu 0`, which is all that had
ever run.

**Then on two** (`scripts/split-measure.sh`, `results/split/two-machines/`; front here, back on
`shower`, sclk 6 on both, against the one-machine run of the same day):

| prompt | one machine | two | | front's expert uses on GPUs: one -> two |
|---|---|---|---|---|
| tcp-udp | 39.04 | 42.10 | +7.8% | 87.4% -> 99.0% |
| py-lru | 46.45 | 53.67 | +15.5% | 85.3% -> 98.9% |
| cpp-matrix | 54.30 | 62.89 | +15.8% | 85.7% -> 98.8% |
| sql-report | 46.81 | 57.67 | +23.2% | 81.9% -> 97.9% |
| geometry | 54.55 | 61.01 | +11.8% | 86.1% -> 98.3% |
| zh-travel | 34.17 | 35.00 | +2.4% | 87.8% -> 98.5% |
| ja-email | 37.05 | 38.01 | +2.6% | 87.0% -> 98.2% |
| summary-json | 44.43 | 56.43 | +27.0% | 75.4% -> 96.9% |
| **mean** | **44.60** | **50.85** | **+14.0%** | |
| long-proof | 56.99 | 57.00 | 0% | 96.9% -> 99.7% |

Every output is byte-identical to the references (long-proof to the one-machine run).

**What it shows:**
- The gain is what the CPU's experts cost. Where a third of them ran on the CPU and the steps
  are long (summary-json, sql-report), +23-27%; the long proof, whose cache already had 97% on
  GPUs after 3,000 tokens, gains nothing.
- Steps of 1-2 tokens gain little (zh-travel, ja-email +2.5%): their fitted verify cost is the
  same on one machine and two (28 + 19 n ms), so they were not waiting for the CPU; the dense
  work, now on two machines in turn, is what they take.
- The network is not visible: the front's waits add up to the back's own work (cpp-matrix: 152
  answers, 2.85 s waited, 2.85 s worked there; 29 MB sent in the whole run).
- No parallelism yet: the two machines take turns, and each one's dense part runs on one die.

A session leaves the back when it ends (one front per back process); `scripts/chat.sh` is still
one machine.

## Step 112: one trace of both machines

Each half already wrote its own `--trace`; two files on two clocks do not show a step.

**The clocks:** every answer from the back carries its clock when the request had arrived and
when the answer left; with the front's own times around it that is one sample of the offset, as
NTP takes them: offset = ((t2 - t1) + (t3 - t4)) / 2, delay = (t4 - t1) - (t3 - t2). Samples come
from the small exchanges only (HELLO, a new SYNC message sent 8 times at the start and the end of
a traced run, DRAFT): a verify's 64 KB per token upward would bias it. The front's trace keeps
them (`peerSync`), each trace its zero on its machine's monotonic clock (`clockEpochUs`).

**The merge** (`scripts/trace_merge.py FRONT BACK -o MERGED`): a line through the offsets over
time (the clocks drift), the back's events moved onto the front's clock, the two as processes 1
and 2 of one Chrome trace. The first fit used the samples with a delay up to the median and came
out with residuals of ~90 us: most samples are drafts, and a draft request waits in the back's
socket behind the commit sent just before it, a wait on one side only. Keeping only the samples
within 1.5x of the least delay (the SYNCs, and drafts that found the back idle): 15 samples,
least delay 68-70 us, **residuals ~1 us rms**, drift under 1 ppm (the offset itself: the back's
clock 2.09 s behind, as both machines booted together).

`TRACE=1 scripts/split-measure.sh` runs both halves traced, fetches the back's file and merges:
`results/trace/two-machines/{cpp-matrix,tcp-udp}.json.gz` (ui.perfetto.dev). New spans: the
front's "send to the back: ..." and "waiting for the back"; the back's "receive the stream: ..."
and a "messages from the front" track with one "serve ..." span per message. Every answered
message's work on the back lies inside one of the front's waits (134 and 257 of them), and an
answer reaches the front ~155 us after the back finished it.

**A 6-token code step on two machines** (cpp-matrix, medians of 37 steps, traced):

| part | ms |
|---|---|
| the front's layers 0-19 | 36.4 |
| sending 6 tokens' stream (384 KB) / the back receiving it | 0.4 |
| the back's layers 20-39 and the head | 36.1 |
| the ids back | 0.14 |
| the draft (the back's 8.1, behind its commit of ~1 ms) | 9.35 |
| **the cycle** | **82.7** |

Against 92.9 on one machine (step 105: 84.8 + 8.1). Neither half waits for the CPU's experts in
these steps (0 ms on both; it was 26.7). A 2-token chat step (tcp-udp): 21.4 + 22.4 + the draft
8.8 = 53.7 ms. What the trace shows next: the back's commit seeds the draft before the draft
call can start (~1 ms per step, visible as the front's 9.1 ms wait for an 8.1 ms draft), and at
any moment one machine is idle.

Traced runs: cpp-matrix 59.0 t/s (62.9 untraced), tcp-udp 38.2 (42.1); outputs identical.

**Two guards added while reviewing the documents for both setups:**
- A range must contain what its layers read (their compressed-KV source, index source and the
  candidate source): `--layers 10-39` is now refused ("layer 10 reads layer 8's state") instead
  of reading memory that range never allocated. For this model that leaves layer 20 as the only
  cut inside the stack.
- `--spec` without `--placement` aborted since step 97 (the early copy of the dies' results used
  a stream that only exists with a placement); never run in a measurement. Fixed: same output as
  plain decoding there too.

The documents now describe both setups: this file's status, QUICKSTART (what the second machine
needs, the two commands, what to expect, limits), OVERVIEW (results, what is next, the code
map), TIMING (a two-machine section), PLAN (today's numbers; "Two machines": what the split is
and is not, the ideas after it), REPRODUCE (the second machine).

## Step 113: review round 1 (the code of steps 108-112, the documents for both setups)

No performance work: two independent reads, one of the code added in steps 108-112, one of the
documents by a newcomer setting up two machines. Neither found a wrong output; outputs are
unchanged (checks below).

**Code:**
- A range of layers alone is refused: `--layers 0-19` without `--remote` ran, got no logits and
  printed token 0 `-n` times; `--layers 20-39` without `--serve` aborted.
- Errors after startup end the run with `error: ...` and status 1 (`main` is a try around the
  old body): a peer that left or a refused connection aborted the process, and its trace was lost.
- The halves check each other: HELLO carries a version of `hip/peer.h`; every request must have
  its type's size (token messages at most 512 tokens, the others no payload) and every answer the
  size asked for. Two different builds now give an error, not a read past a vector.
- The back takes the front's `in_prefill` with CHUNK and DECODE. It had prompt chunks as
  generation and plain decode steps as prompt: its profile, trace spans and routing log only.
- `stream_out` holds the last forward's tokens (it appended, with four clears before forwards).
- `scripts/split-measure.sh`: the back's PID is kept: a back that does not start is reported
  and stopped, the script waits for the back's process to end (it waited for a log line, so the
  next back could start while the last still held GPU memory); an unknown prompt name no longer
  starts a back that nobody connects to; a failed merge keeps the two traces.
- Smaller: a session's `--spec-log` kept only the last turn; `draft_shadow` on a front; socket
  errors say why, EINTR is retried, keepalive is on; `trace_merge.py` takes `-o` anywhere and
  does not divide by zero when the least delay is ~0 (one machine).

**Documents:** QUICKSTART has a "Two machines" section a newcomer can follow (commands with their
`cd` and `$M`, what must agree between the halves and what is checked, the port, what failures
look like, sessions), the commands to set and read the GPU clock, a short glossary, and no XGMI
requirement; the headline numbers say they were measured with `--cache-wait`; rows at sclk 2 are
marked. REPRODUCE's open items about the llama.cpp fork are settled (the PR head; the `hip.h`
line is not needed: the second machine was built without it). TIMING, OVERVIEW and PLAN: stale
"today" numbers, the experts' share on GPUs as measured (88% / 42%), the gain per kind of prompt
with chat in it (+8%).

**Checks:** a 3-turn thinking session (`results/chat/think/th45.*`) on one machine and on two:
the saved bytes; cpp-matrix and tcp-udp on one machine 54.31 and 39.13 t/s, sql-report on two
57.44, outputs the same. The merged traces of step 112 were collected again with the back's
flag right (`results/trace/two-machines/`: 60.3 and 38.1 t/s traced; the clock fit 14 samples,
residuals 0.7 and 1.4 us, drift 16 and 14 ppm this time against under 1 in step 112's runs).

Left open by the review: one order for the rows of REPRODUCE section 6 and PROCESS's log; one
owning document per number; the plain and the speculative loop in `main` keep their end-of-reply
state differently; step 107's shadow log sits in the speculative loop.

## Step 114: review round 2 (the runtime, the kernels and loaders, the log and the repository)

Three independent reads: `hip/rt.cpp` and `rt.h`; the kernels, the CPU expert code, the draft and
the model loading; the documents' long tail and the repository. None found an input on this
model that gives wrong or batch-dependent bits. Two things the code relies on were checked
through and hold: speculation's rollback (the window ring, the compressors' partial groups, the
compressed caches, the token history, the draft's rings), and the cache's rule that a kernel
never reads a slot being loaded (a table entry names a slot only after its load has finished,
and a slot is reused only after its entry is gone and the table uploaded at a step boundary).

**Fixed in the runtime:**
- A decode step without logits (every step of a front, and prompt tokens run one by one)
  skipped the step's bookkeeping: the profile's misses piled up across steps and its spans never
  reached the trace. One `step_stats()` on both paths.
- `dalloc` waits for its zero fill. `verify()`'s backup buffers were allocated on first use and
  written at once, the pattern behind step 109's race; no run had shown it here.
- An exception in an expert-loader thread ended the process without a word: now with its message.
- The model's shapes are checked against what the kernels are written for (hc_mult 4, at most
  6 experts per token, the widths' multiples): another model stops at startup, not in a kernel.
- The fp8 file's open and map are checked. Removed: `hist` (a copy of the whole token history
  every step, never read), `Runtime::moe`. Three comments that described older code.

**Fixed in the kernels and loaders:**
- `gemv_m` (the f32 matrix-vector product with a split launch) issued three launches for two:
  the third computed the last blocks again. The same bits; one launch less per call (the
  compressor's projections at 1-3 tokens).
- The draft's loader checks the file, each tensor's end against the file's size (a truncated
  draft crashed in the upload) and the noise token's id; `draft()`'s input block lives in members
  (its asynchronous copies outlived the locals they read).
- `Model::load`: o_groups and the shard count are checked before use.
- `fp8_gemv` with an input count outside 1..8 throws (it launched nothing); the top-k's
  histogram walk is bounded. Removed: two unused `dot_row_multi`, `bf16f`.

**Documents and repository:** REPRODUCE section 6 and PROCESS section 4 in one order
(ascending); REPRODUCE says which files are not in a clone (`*.log` is ignored: 339 files, two
directories empty) and lists the `DS_*` switches; QUICKSTART's options complete (`-m`,
`--max-ctx`, `--log-routing`, `--no-quant`); NUMERICS has `--canon`; PLAN's items that later
steps closed are marked; the "Steps" list at the top of this file is named the original plan.

**Tried, not kept:** stating `-ffp-contract` in the Makefile. The fast kernels' bits depend on
which a*b+c the compilers fuse, and no flag says so. With the modes I took for the defaults
(g++ fast, hipcc fast-honor-pragmas) every object's hash changed, and hipcc's objects differ in
hash for every value of the flag at the same size, so the hash cannot tell which mode is the
default. Not changed without knowing.

**Checks** (sclk 6): the 8 held-out prompts, outputs the same, 39.20 46.51 54.86 47.29 55.19
34.37 37.10 45.15 t/s (mean 44.96; 44.60 this morning, not a `spec-measure.sh` run); cpp-matrix
with `--profile` the same output; the 3-turn thinking session the saved bytes; the fast path
(no `--canon`) with and without `--spec` the same 1,105 bytes; a 2,905-token prompt in chunks of
512 and of 7 the same continuation; cpp-matrix and summary-json on two machines 62.55 and
55.60 t/s, outputs the same.

**Left open** (found, not changed):
- `--cache-loads` without `--canon` is accepted and makes the output depend on load timing.
- Three places shift member pointers during a forward (`early_gather`, `set_half`, the h / h2
  swap): right today, and a throw in between leaves them shifted.
- `decode()` and `forward_chunk()` repeat their prologue and epilogue; `mark` names both the
  session's save point and the profiler's events; the constructor, `moe_launch` and `moe_finish`
  are long, with natural seams.
- About 200 lines of finished studies run next to the hot path (the lookahead and prefetch
  predictions of steps 52 and 63, the host-bound estimate of step 65) and six experiment
  switches in the kernels.
- The fake-quant rule exists in several copies that must stay bit-identical (three files' helpers,
  six kernels' absmax-scale-round block); four fp8 GEMV kernels repeat one prologue.
- Loading checks structure, not content: a flipped byte inside a tensor passes (the checksum
  manifest is the only guard). NaN logits would become an out-of-range expert id.
- A trace is held in memory until exit; the destructor leaves a few events and buffers unfreed.
- The compilers' contraction modes (above). The `*.log` files outside git.

## Step 115: testing from here on: a run as one record (`--record`, a first version)

The project's checks are ~60 scripts and programs, each written for one step; the gate scripts
repeat one loop (prompts x configurations, numbers read off stderr with `grep`, outputs compared
with `cmp`). For the changes expected next (small performance work, refactoring, other draft
modules, parameter tuning, a new checkpoint) the plan is one primitive instead: a run writes what
went in (arguments, environment) and what came out (values that must repeat, counters that
vary) as one record, and a test is a run plus a check of its record. The idea, its scope and the
next steps: [docs/record.md](record.md).

**This step is only the start of it:** `ds-completion --record FILE` writes one JSON object with
ten of the options as parsed, the prompt's token count and a hash of its token ids (FNV-1a, 64
bits), and the load time and prompt / generation speeds of the `# ...` lines. One prompt only
(refused with `-i`, `--serve`, `--teacher`). The file is opened before the load and written after
the generation, so a run that does not finish leaves it empty. No hash of the output yet, no
script changed, no test uses it.

**Checked** (`results/record/first.txt`; sclk auto, not the 1 this step first said: step 116): the same prompt twice. Both records parse, carry
the same prompt hash and repeat the stderr lines' numbers; the outputs are the same bytes;
`--record` with `-i` exits with 2 and an unwritable path with 1, both before the load. The CPU
build compiles with it (not run).

**The fastest single-machine settings, recorded once** (`results/record/fast.txt`; cpp-matrix, 300
tokens): 47.7 t/s (54.86 at sclk 6 in step 114; here the cards were on auto, and step 116's repeat gave 55.05), the output the stored one's bytes. The
record holds neither the clock setting nor the speculation and cache numbers stderr prints (68
verify steps, 4.41 tokens per step, 85.7% of expert uses on GPUs): the next fields.

**Seen on the way:** the page cache was empty before the first run. Load 92.7 s against 4.0 s,
and generation 13.72 against 14.52 t/s after it (one pair). The record shows a cold run only
through a load time one has to recognise: bytes read from storage per phase are among the next
fields.

**Not measured:** the option's cost. It adds one hash of the prompt's ids before the load and one
file write after the generation, nothing inside a step.

## Step 116: the GPU clock setting in the record; step 115's "sclk 1" was auto

**The field.** `--record` now writes `"env": {"gpu_sclk": [...]}`: one value per AMD card, in
card order. A card whose level is fixed (`power_dpm_force_performance_level` = `manual`) gives
its level, 0-8; any other mode gives the mode's name, so a card on auto reads `"auto"`. On auto
the driver moves the level with the load, and the level at any one moment says nothing about
the run. Read once, as the run starts, before the load. It is not read again at the end: a
setting that changed and changed back would look unchanged, so "the same at both ends" would
promise more than it checks. A file that cannot be read gives `"unknown"`. The record's helpers
moved to `apps/record.h`.

**A correction to step 115.** Its results files and text said "sclk 1". The cards were on auto:
the machine had rebooted two hours earlier, which resets the setting, and 1 was the starred
level of `pp_dpm_sclk` read while the GPUs idled. The headers and the step's text are corrected
in place, each with a note. The scripts' headers read the level the same way
(`grep '\*' .../pp_dpm_sclk`, nine scripts): after a reboot they too would name an idle level.
Not changed here.

**Checked** (`results/record/sclk.txt`):
- The reader on a copy of the sysfs files with six made-up cards (fixed at 6, auto, another
  vendor, no mode file, fixed with no starred line, fixed at 0): `[6, "auto", "unknown",
  "unknown", 0]`. The fixed-level case was not run on the real cards (setting it needs root).
- On this machine a short run records `["auto", "auto", "auto", "auto"]`; its output and prompt
  hash are step 115's.
- Does auto move during a run? The fastest single-machine settings again, each card's level
  sampled every 0.1 s: every card was seen at levels 1, 5 and 8. So one number could not have
  described the run.

**Not explained:** that run gave 55.05 t/s, step 115's 47.70, with the same command and the
same clock mode; the output is the stored one's bytes both times. Two runs. Step 115 put its
47.7 down to "sclk 1 against 6": the clock was not at 1, and the clock mode does not separate
the two runs. A candidate, not checked: storage reads during generation. The page cache held
291 GB before the first run and 300 GB after the second, of ~488 GB of model files, so part of
the model was uncached in both (the engram table is read as the tokens need it). Bytes read
from storage per phase, the next field planned, would say what each run read.

## Step 117: bytes read from storage per phase in the record; a new prompt reads the engram table from disk

**The field.** `--record` now writes `"read_bytes": {"load": .., "prompt": .., "gen": ..}`: what
the process had fetched from storage during the load, the prompt and the generation
(`/proc/self/io`, `read_bytes`, read at the four boundaries; `null` if the file is not there).
It counts this process only, all its threads, and only reads that reached the disk: a read
served from the page cache adds nothing. So zero means "this phase did not wait for storage",
which is the question for a timing. It does not say how much of the model is cached: a run that
does not touch the uncached part reads nothing.

**Why not major page faults:** tried first on a 64 MiB file on the model's filesystem. Evicted
and read through a mapping, `read_bytes` grew by 64.0 MiB and the major faults by 1 (readahead
brings the rest); through `pread` 64.0 MiB and 0 faults; cached, 0 either way; read by another
thread, the process's counter still has it.

**Checked** (`results/record/read-bytes.txt`; sclk 6, every record says `[6, 6, 6, 6]`):

| run (32 tokens, experts on the CPU) | load | prompt | generation | |
|---|---|---|---|---|
| the usual prompt, twice | 0 | 0 | 0 | |
| after the fp8 file (6,843,437,120 bytes) was evicted | 6,843,441,152 | 0 | 0 | load 6.6 s against 4.0; the file plus one page |
| a prompt not run before | 0 | 5.1 MB | 7.3 MB | prompt 18.6 t/s, generation 13.9 |
| that prompt again | 0 | 0 | 0 | 20.3 and 14.5 t/s |

**What it showed: a new prompt reads from the disk while it generates.** The page cache held
~300 GB of the ~488 GB of model files (a reboot that afternoon; the model was not read through
afterwards): the CPU's experts, which the load maps, and the dense weights. Most of the 189 GB
engram table was not in it, and its rows are read as the tokens need them. With the fastest
settings (300 tokens):

| prompt | read during generation | t/s |
|---|---|---|
| cpp-matrix (run three times since the reboot) | 0 | 54.62 |
| sql-report, not run since the reboot | 72 MB | 41.17 |
| sql-report again | 0.8 MB | 46.77 (46.63 in step 104's held-out run) |

12% for 72 MB, one pair. The second run still read 0.8 MB: its rejected drafts were not the
first run's (3.90 tokens per step against 3.80), and a draft's tokens fetch rows too.

**Step 116's 47.70 t/s:** that was the first run of cpp-matrix after the reboot, 13% under the
three since (55.05, 54.55, 54.62). It was made before this field existed, so its reads were not
recorded; cold engram rows fit its size and its place, and nothing else found does.

**Step 116's fixed level, on the real cards:** set to 6 by hand before these runs. The record
says `[6, 6, 6, 6]`, and sampled every 0.1 s through one run every card was at 6 in all 1,029
samples.

**For measurements:** QUICKSTART's `cat ~/llms/UD-Q8_K_XL/*.gguf > /dev/null` after a reboot
matters for more than the first run: until the engram table is cached, every new text is slow
once. A check on records can now drop a run whose `read_bytes.gen` is not 0 by itself.

## Step 118: the speculative loop's totals in the record

`--record` with `--spec` now writes a `"spec"` object; without it, `"spec": null`.

| field | what |
|---|---|
| `steps` | verify steps (each emits the accepted drafts and the main model's own next token) |
| `plain_steps` | those of them that made no draft (the backoff after a step that verified none) |
| `accepted` | drafts the main model agreed with, all steps together |
| `verified` | the steps by the number of drafts verified, from 0: `[0, 3, 7, 12, 10, 34]` is 34 steps with 5 |
| `draft_ms`, `verify_ms` | the time in `draft()` and in `verify()`, all steps together |

Totals, not ratios: drafts accepted per step, tokens per step and ms per draft, which stderr
prints, are divisions a reader of the record does. `verify_ms` is new: the loop had the time of
each verify step (it fits the draft-length rule's cost line with it) but kept no sum.

**Checked** (`results/record/spec.txt`; sclk 6):
- No `--spec`: `null`, the output unchanged.
- The fastest single-machine settings, cpp-matrix, 300 tokens: 66 steps, 233 accepted,
  `[0, 3, 7, 12, 10, 34]`, draft 514.5 ms, verify 4,904.9 ms; 54.73 t/s, the output the stored
  one's bytes. From them 3.53 accepted and 4.55 tokens per step and 7.8 ms per draft, and the
  histogram: the stderr lines' numbers.
- `--spec-n 5`, 40 tokens: 7 steps, all in the histogram's last place, 33 accepted; a prefix of
  the 300-token output.

**What the two sums show:** draft + verify are 5,419 ms of the generation's 5,482. The rest of
the speculative loop (the rule, the commit, printing) is 63 ms, 1.1%.

**The object also proves the feature ran:** `"spec": true` among the arguments with `steps` 0
would be a run that asked for speculation and did none.

## Step 119: the routed experts' uses, placement and cache totals in the record

`--record` with `--rt` now writes an `"experts"` object (`null` on the CPU path):

| field | what |
|---|---|
| `gpu_uses`, `cpu_uses` | routed-expert uses by where they ran, the whole run: the prompt, the generation, and the drafts a verify step rejected (they were computed) |
| `dies`, `placed` | the dies that hold experts and how many each held after startup; both empty without `--placement` |
| `cache` | with `--cache-loads`: `rebalances`, `swaps_planned`, `loads_started`, `loads_published` so far; else `null` |

The runtime gained one accessor for it (`Runtime::expert_stats()`): the placement and the cache
are private there. Totals again: the share of experts on GPUs is `gpu_uses / (gpu_uses + cpu_uses)`.

**Checked** (`results/record/experts.txt`; sclk 6, nothing read from storage in any run), each
against the stderr lines of the same run:

| run | uses on GPUs / CPU | placed | cache |
|---|---|---|---|
| no placement, 32 tokens | 0 / 12,240 | `[]` | `null` |
| study30 on dies 1-3, `--canon`, plain, 40 tokens | 9,140 / 6,220 (59.5%) | `[1765, 1765, 1765]` | `null` |
| the fastest settings, 300 tokens | 72,804 / 12,156 (85.7%) | `[801, 1765, 1765, 1765]` | 32 rebalances, 3,857 swaps planned, 3,686 loads started, 3,621 published |

The cache's numbers at the record's time equal the ones the runtime prints when it shuts down:
loads are started and published only between forwards, and the record is written after the last.

**Outputs:** the first as before; the third the stored one's bytes (54.56 t/s). The second, on
three dies without speculation, printed the same 40 tokens as step 118's run on four dies with
`--spec --spec-n 5`: `--canon`'s promise, seen in passing.

**One whole record is kept as an example:** `results/record/example.json`, the third run's file
as the program wrote it (its command, commit and clock level are in `results/record/README.txt`,
since JSON holds no comment).

**Proof that the features ran** is now in the record for all three: `spec.steps`, `placed`, and
`cache.loads_published` (a cache that never got to load would show 0 next to `"cache_loads": 800`).

## Step 120: the tuning knobs among the record's arguments

`args` gains the four settings a tuning sweep varies and the record did not hold:
`cache_window`, `cache_min`, `cache_wait` and `spec_n` (next to `cache_loads` and
`cache_period`, there since step 115). Two runs of a sweep over them had identical `args`.

**Arguments are written as they took effect:** an option that was not given has its default in
the record (`"cache_window": 256`, `"cache_min": 2`, `"cache_wait": false`), not a missing key.
Every record then has the same keys, and a default that changes in the code shows as a changed
value. `"spec_n": 0` is the default too, and means the number of drafts verified is chosen per
step; 1-5 fixes it. The values are there whether or not the feature is on: with
`"cache_loads": 0` the cache settings were not used.

`cache_wait` matters for reading a record's `load_s`: with it the load waits for the experts'
memory to be registered (~117 s in the runs of steps 118-119, against 10-14 s for their runs
with a placement and no cache).

**Checked** (`results/record/knobs.txt`): a run without any of them records the defaults; a run
with `--cache-period 8 --cache-window 128 --cache-min 3 --cache-wait --spec-n 4` records those;
both print the same bytes as before.

## Step 121: the options and switches that perturb timing, in the record

A record of a run with `--profile`, or with an experiment switch set in the environment, is not
a clean timing, and nothing in it said so. Now:

- `args` has `profile`, `trace`, `spec_log` and `log_routing`: on or off (not their files' names).
- `env` has `ds`: every environment variable whose name starts with `DS_`, with its value, by
  name; `{}` when none is set. The program reads twelve of them (REPRODUCE.md lists them:
  `DS_FP8_PAD`, `DS_STALL_SPLIT`, the logs of the studies, ...). All of that prefix are written,
  read or not, so a misspelt switch is in the record too; the record cannot say it was ignored.

**Checked** (`results/record/timing-options.txt`; sclk 6): a short run with nothing on records
four `false` and `{}`; with everything on, four `true` and `{"DS_FP8_PAD": "0", "DS_MISSPELT":
"a \"b\"", "DS_STALL_SPLIT": "0"}`. The same output both times.

**What two of them cost,** the fastest single-machine settings on cpp-matrix, every output the
stored one's bytes:

| run | t/s | read during generation |
|---|---|---|
| clean | 55.11 | 0 |
| `DS_FP8_PAD=0` | 50.69 | 741 KB |
| `--profile` | 50.33 | 0 |
| clean | 54.81 | 0 |
| `DS_FP8_PAD=0` | 50.60 | 0 |

- **Clean runs repeat within ~1%:** six of them today at sclk 6, 54.55-55.11 t/s (mean 54.73).
- **`--profile`: -8.0%** (one run). A profiled run is for its breakdown, not for its speed.
- **`DS_FP8_PAD=0`: -7.5%** (two runs). Step 101 measured the padding at +2.4%, at 42.5 t/s;
  why it is worth three times that now was not looked into (candidates: step 104's kernel reads
  the same matrices in fewer, wider launches; the draft's time rose too, 514 -> 547 ms).
- The first `DS_FP8_PAD=0` run read 741 KB from storage: it took 65 verify steps where the clean
  runs take 66, so it verified other drafts and needed engram rows no run had fetched. Its
  repeat read nothing and ran at the same speed: reads of that size do not show here (step
  117's 72 MB did).

This is the first of the faults put in on purpose (docs/record.md): a slowdown of known origin,
and the record shows both that the run was slower and why.

## Step 122: the cache's loads per die in the record; step 86's rule switched off on purpose

**A review of step 86 first** (the person's question: what exactly was happening there). The
cache loaded experts into every die. Die 0 also runs the dense part and the draft, and a draft
that overlapped a load into die 0 took 14-18 ms instead of 8 (36 of 36 slow drafts, none of the
fast ones). Since step 86 the cache picks no victim on the home die, so nothing is loaded there.
What the review found:

- The cause is known by correlation and by removing it, not as a mechanism: why a load on a
  low-priority stream doubles the die's small kernels was not looked into (two guesses, the
  host and the unpack kernel, had been ruled out).
- "The loads had also slowed die 0's own dense work" was an inference from +8.7% held-out
  against +4-5% in the traces.
- The price is a home die whose ~800 slots (13%) never adapt. In step 86's own held-out runs the
  share of expert uses on GPUs fell on 7 of 9 prompts, by up to 0.6 points (cpp-matrix 86.0 ->
  85.5%, geometry 86.8 -> 86.2%).
- Nothing outside a `--trace` showed that the rule holds.

**The field.** `experts.cache` gains `loads_started_by_die`: the loads started per die, in the
order of `experts.dies` (the cache counts them in its statistics). The home die's place holds 0.

**The rule switched off on purpose** (`results/record/loads-by-die.txt`; a second binary with
one line changed so that no die is fixed, not kept; sclk 6; the fastest settings on cpp-matrix;
every output the stored one's bytes; nothing read from storage):

| | this build | this build | fault | fault |
|---|---|---|---|---|
| `loads_started_by_die` | `[0, 1197, 1219, 1270]` | `[0, 1200, 1213, 1273]` | `[486, 1045, 1024, 1095]` | `[492, 1046, 1038, 1093]` |
| t/s | 54.48 | 54.64 | 49.85 | 50.47 |
| `draft_ms` | 515.5 | 514.8 | 779.2 | 762.3 |
| `verify_ms` | 4,928.6 | 4,914.0 | 5,119.3 | 5,063.1 |
| uses on GPUs | 85.7% | 85.7% | 85.8% | 85.8% |

- **The record shows the fault three ways:** 13% of the loads on the home die, -8.1% in speed,
  and where the time went.
- **Step 86's rule is worth 8% today** (it measured +8.7% then, at 37.6 t/s).
- **Both halves of step 86's explanation are now measured.** The drafts: +50%, 7.8 -> 11.8 ms
  each. And die 0's own work: the verify steps take 3.5% longer (~2.6 ms each) with no more
  expert uses on the CPU, which is the part that was an inference. Of the ~480 ms the faulty
  runs lose, ~255 are the drafts and ~170 the verify steps.
- **The price of the rule is small here:** with every die adapting, 0.1 points more of the
  uses ran on GPUs.

## Step 123: the draft's routed experts in the home die's expert pool (nothing else changes)

**Why.** A draft expert and a main-model expert are the same thing: three mxfp4 matrices of the
same shapes (5120 x 2304 twice, 2304 x 5120), 18.8 MB, the same layout on the GPU and the same
kernels. They differ in number and in how they are kept: the main model has 15,360 (40 layers
of 384, 6 per token), ~6,100 of them in the dies' slot pools and under the cache; the draft has
384 (3 layers of 128, 3 per token), all in arrays of their own on the home die, 7.2 GB that the
main model's ~800 slots there cannot use. A prompt uses ~120 of the 384 (step 87). To give the
unused ones' memory to the main model, the draft's experts first have to be slots.

**This step only moves them.** With an expert pool on the home die, the draft no longer uploads
its experts: the runtime sizes that pool for the main model's slots, then the draft's 384, then
any spare ones, and the draft loads its experts into its range (`DSpark::load_experts`). A draft
layer's experts are the pool's view moved to the layer's first slot, so the kernels still take
expert ids and no kernel changed. All 384 stay resident; nothing is evicted, masked or cached.
Without a pool on the home die (no `--placement`, or `--moe-dies` without it) the draft keeps
its own arrays, as before.

**Checked** (`results/draft-pool/in-pool.txt`; sclk 6), the old build against the new with a
fixed draft length (`--spec-n 5`, so the drafts do not depend on timing), cpp-matrix, 120 tokens:

| placement | the draft's experts (new) | output | drafted and emitted ids, 26 steps |
|---|---|---|---|
| all four dies | in the pool | same | same |
| dies 1-3 | its own arrays | same | same |
| none | its own arrays | same | same |

The ids are the stricter test: the output only says the main model is unchanged, the drafted
ids that the draft is. The three configurations print the same bytes as each other.

**Memory** on GPU 0 moves from one line of the startup table to another: "draft" 8.02 -> 0.79
GB, "expert slots" 15.07 -> 22.31 GB, free 0.77 -> 0.76. The main model got one slot more on
the home die (802, was 801): one allocation where the draft made eighteen.

**Speed** with the fastest settings, twice: 54.90 and 54.81 t/s (the old build that evening:
54.48-55.11 in eight runs), the draft 513 and 516 ms (512.9-515.5), the stored output's bytes.

**Next, not built:** leaving draft experts out. Two things to decide first. What a draft expert
that is not resident means: the draft has no CPU path; masking such experts in its router would
let it choose among the resident ones, which cannot change the output, only how often drafts
are accepted. And how the resident set follows the prompt: loads into the home die during a
run are what step 86 removed, 8% in step 122's measurement.

## Step 124: fewer draft experts, measured before any is left out

Step 123 made the draft's experts slots. Leaving some out would give their memory to the main
model; two ways were on the table: keep fewer of them, or requantize all of them to ~2 bits.
Keeping fewer was tried first, as a measurement of what the draft loses.

**The switch** (a study, like the other `DS_*` ones): `DS_DRAFT_KEEP=FILE` lists the (layer,
expert) pairs the draft's router may choose; every other expert gets a bias of -1e30 at load.
`k_router` picks the top 3 of scores + bias and takes the weights from the scores alone, so the
kept experts act as before. Every expert stays loaded: this measures the loss only.
`results/draft-pool/draft_keep.py N LOG...` writes such a file from step 87's routing logs: the N most
chosen pairs, the three layers ranked together.

**The sweep** (`results/draft-pool/draft-keep-sweep.sh`, `results/draft-pool/keep/`; sclk 6): the 8 held-out
prompts, study30, `--canon`, no cache, `--spec-n 5`. With every draft verified, the drafts
accepted per step measure the draft alone and do not depend on timing. Sets chosen without the
prompt (`loo`: from the other seven prompts' logs) and sets chosen for it (`own`: from its own
log, the best of their size). All 64 outputs are the stored ones' bytes.

| set | kept of 384 | drafts accepted | verify steps | tokens per step | steps |
|---|---|---|---|---|---|
| all | 384 | 1,592 | 653 | 3.44 | |
| loo-seen: every pair the others chose | 242 | 1,582 | 663 | 3.39 | +1.5% |
| loo-192 | 192 | 1,516 | 729 | 3.08 | +11.6% |
| loo-144 | 144 | 1,487 | 758 | 2.96 | +16.1% |
| loo-96 | 96 | 1,453 | 796 | 2.83 | +21.9% |
| own-144 | 136 | 1,591 | 654 | 3.43 | +0.2% |
| own-96 | 96 | 1,583 | 662 | 3.39 | +1.4% |
| own-48 | 48 | 1,567 | 683 | 3.29 | +4.6% |

(Steps and accepted drafts are one number: a step emits its accepted drafts and one token, and
the tokens are the same in every run. Per prompt: `results/draft-pool/keep/table.txt`.)

- **A third of the draft's experts can go at once:** the 142 pairs that seven other prompts
  never chose cost 1.5% more steps, nothing on 5 of the 8 prompts (geometry loses most, 3.61 ->
  3.27 accepted per step).
- **Below that a set chosen without the prompt fails on the prompt it does not know.** At 192,
  ja-email's accepted drafts halve (1.53 -> 0.73) and geometry falls to 2.89: the set holds 77%
  and 67% of the choices their own logs made, 95% of cpp-matrix's. Seven prompts of 300 tokens
  are a small sample to choose from; ja-email is the only Japanese one.
- **A set chosen for the prompt can be very small:** 96 of 384 cost 1.4% more steps, 48 cost
  4.6%. The draft's experts are concentrated per prompt, as step 87 said; this is what that is
  worth in accepted drafts.
- The `own` sets are an upper bound, not a method: they come from the same text's earlier run.
- Small effects go both ways (summary-json accepts more with 96 than with all; it has 24 steps).

**Not measured here:** speed. Most runs read from storage during generation (verifying 5
drafts at every step fetches engram rows no earlier run had; the records say which), so their
t/s are not comparable, and the experts were not left out, so no slot was gained.

**What it says about the two ways:** keeping fewer is cheap where the set fits the prompt (a
quarter of the memory for 1.4% more steps) and expensive where it does not. So the question
moves from "how many" to "how is the set chosen": the 142 never chosen are free now; beyond
that the set has to follow the prompt, without loads into the home die during a run (step 86).
Requantizing was not tried.

**Next:** leave the unchosen ones out for real (the draft's slots compacted, an id -> slot table
after its router) and measure end to end what ~140 more main-model slots on the home die give.

## Step 125: the unchosen draft experts left out for real: the slots give almost nothing

Step 124 measured what the draft loses when a third of its experts are masked (+1.5% verify
steps). This step frees their memory and measures what the main model gains from it.

**The change.** With `DS_DRAFT_KEEP` and the draft's experts in the home die's pool (step 123),
only the kept experts get slots, per layer in id order; the pool's remaining space goes to the
main model through the same capacity rule as before. The draft's router still chooses among
expert ids; one small kernel after it (`k_remap_ids`) turns the ids into slots with a table per
layer. `DS_DRAFT_KEEP_RESIDENT=1` keeps step 124's behaviour (masked, all loaded), which
separates the two effects. Without `DS_DRAFT_KEEP` nothing changes. Still a study switch.

**Left out equals masked** (geometry and ja-email, `--spec-n 5`, the other seven prompts' pairs
kept): the same drafted ids at every step (81 and 118 steps), the same routing log, the stored
outputs' bytes. The home die holds 944 and 950 main-model experts, was 802.

**End to end** (`results/draft-pool/draft-leave-out.sh`, `results/draft-pool/leave-out/`; sclk 6): the 8
held-out prompts with the fastest settings, `all` and `out` twice each, `resident` once. All 40
outputs are the stored ones' bytes.

| prompt | die 0 experts: all, out | GPU share of expert uses: all, out | verify steps: all, out | t/s: all, out | |
|---|---|---|---|---|---|
| tcp-udp | 802, 941 | 87.53%, 88.06% | 144, 144 | 38.97, 39.38 | +1.1% |
| py-lru | 802, 943 | 85.16%, 85.59% | 100, 100.5 | 46.49, 46.67 | +0.4% |
| cpp-matrix | 802, 940 | 85.68%, 86.09% | 66, 71 | 54.70, 53.58 | -2.0% |
| sql-report | 802, 943 | 81.95%, 82.44% | 77, 76 | 47.10, 46.69 | -0.9% |
| geometry | 802, 944 | 86.29%, 86.47% | 85, 93 | 54.72, 53.12 | -2.9% |
| zh-travel | 802, 947 | 87.78%, 87.91% | 199, 205 | 34.26, 33.56 | -2.0% |
| ja-email | 802, 950 | 86.99%, 87.19% | 170, 168.5 | 37.04, 37.19 | +0.4% |
| summary-json | 802, 942 | 75.34%, 75.98% | 28, 28 | 44.76, 44.82 | +0.1% |

Mean of the prompts: **-0.7%**. (cpp-matrix's -2.0% is one run of the two: 76 steps and 52.20
t/s, with 0.4 MB read from storage; the other was 66 steps and 54.96. The draft-length rule
follows measured times.)

- **The slots are worth little:** ~140 more experts on the home die (+17% of its slots, 2.7 GB)
  move 0.1-0.6 points of the expert uses from the CPU to GPUs. Where the steps are the same
  (tcp-udp, summary-json) that is 0-1% in speed. The cache already holds what a prompt uses
  most on dies 1-3; the home die's slots are static (step 86) and hold the placement study's
  next-ranked experts, which a given prompt seldom needs.
- **The draft's loss is the same size and decides the sign:** on geometry and zh-travel the
  masked-but-loaded runs (`resident`) are as slow as `out`: the steps the draft loses (8 of 85,
  6 of 199) cost more than the slots return.
- The run-to-run spread of one configuration is ~1%; no difference here is far outside it
  except geometry's and zh-travel's.

**Decision.** Not made the default: no gain, and a prompt outside the sample can lose much more
(step 124: ja-email at 192). The switch and the pool layout stay; they cost nothing when off.
What this rules out is the motive: memory on the home die is not what limits speed now, so
neither a draft-expert cache nor a 2-bit draft would pay through slots. Requantizing could
still pay through a faster draft (its experts are 1.7 of ~8 ms), which is a different question.

## Step 126: the record's first value: a hash of the printed token ids

Steps 123-125 were used as a test of `--record` (docs/record.md, "A case study"). The record
carried the measurements, but every "the output is the same" in them, 104 runs, was a `cmp`
against a stored file, outside the record. So the first of the record's *values*:

    "output": {"tokens": 300, "hash": "fnv1a64:..."},

The prompt's hash again (FNV-1a, 64 bits, each id as four bytes), over the ids of the tokens
the run printed, in order. Not the end-of-sequence id that ends a run: the plain loop keeps
that id and the speculative loop does not, and the hash must not depend on the loop.

**Checked** (`results/record/output-hash.txt`; sclk 6), one prompt:

| run | tokens | hash |
|---|---|---|
| GPU runtime, `--canon`, plain, `-n 32` | 32 | `29b8836ab745322e` |
| the same with the placement and `--spec` | 32 | `29b8836ab745322e` |
| plain, `-n 33` | 33 | `ca037a04a081e54a` |
| the CPU path (not `--canon`), `-n 32` | 32 | `23d4401c77fe3496` |
| `--spec`, `-n 2000`: ends by itself | 579 | `8bc3d2716bdfcad8` |

Plain and speculative print the same bytes and have one hash; a token more, another. The CPU
path prints other text from byte 35 and has another hash: without `--canon` the output depends
on where an expert runs, which is why `--canon` is among the inputs that may change the output.
And the hash was recomputed outside the program, from `DS_DRAFT_TOKEN_LOG`'s emitted ids: it is
the record's for both speculative runs, the end-of-sequence id left out.

It is a hash of tokens, not of logits: two runs with it equal chose the same tokens, their
logits may differ (the argmax absorbs small differences). A logits checksum is still to come.
No check uses the field yet.

## Step 127: a label in the record, and what the scripts are

**The scripts, sorted.** `scripts/` has 43 files. By what they are for: 2 launchers (`chat.sh`,
`split-measure.sh`), 13 sweeps (prompts x configurations, numbers scraped from stderr, a
table), 2 gates (a sweep that ends in pass or fail), 5 table makers, 6 log analysers, 6
simulators, 4 trace tools, 5 helpers and shims. 31 of the 43 have one commit: written for a
step, never changed. Five are named in more than two rows of REPRODUCE.md (`spec-measure.sh`
in 28). So the directory is a few tools among ~35 pieces of evidence, and no name says which.

**The plan agreed** (not done here): sort by lifetime, not by topic. What is still used stays
in `scripts/`; what belongs to one step is filed with that step's results. The sweeps, gates
and table makers are one program written twenty times; going forward two small tools on top of
`--record` replace the pattern: one that runs prompts x configurations x repeats, each run
writing a record, and one that reads records, groups them, and prints means with the spread of
the repeats (a gate: the same tool with a condition, e.g. one `output.hash` per prompt). Old
sweeps are not rewritten. The order: the label (this step), the reader, the runner, then the
filing.

**The label.** The reader must know which run a record is. Steps 124-125 put that in file
names. Now:

    --record run.json --record-label config=out,prompt=geometry --record-label rep=2
    "label": {"config": "out", "prompt": "geometry", "rep": "2"},

`key=value` pairs, comma-separated, the option repeatable; written back as strings in the
order given, `{}` without the option. The program never reads them: a prompt's name or a
configuration's belongs to whoever starts the run. Refused before the load (exit code 2): a
part without `=`, a key given twice, a label without `--record`. A value cannot hold a comma.

**Checked** (`results/record/label.txt`): the label as given, quotes escaped; the same output
and `output.hash` with and without it; the three refusals.

## Step 128: a reader of records (`scripts/records.py`)

The first of the two tools of step 127. It reads `--record` files and nothing else:

    scripts/records.py FILE.json... --by prompt,config --show counters.gen_tps,spec.steps \
        --vs config=all --same output.hash --within prompt

- **Groups** by label keys (`--by`); the runs of a group are repeats of each other.
- **Fields** (`--show`): a path into the record (`experts.placed.0`), or a ratio of two
  (`spec.accepted/spec.steps`): the record holds totals. Per group the mean and, with repeats,
  the spread, (max - min) / mean.
- **A comparison** (`--vs config=all`): each group against the one that differs only in that
  key. A difference is printed only if it is larger than the spread of both groups' repeats;
  inside it the tool prints `~`, and `?` beside a difference when a side has one run and so no
  spread. This is the rule from step 125's table, which printed every difference, now in the tool.
- **A condition** (`--same output.hash --within prompt`): one value among the runs that agree on
  those keys; exit code 1 if not, or if a run has no such field. A gate is this.
- An empty record (a run that did not finish) is reported and the exit code is 1.
- `--name-label REGEX`: the label from the file's path, for records older than step 127.

**Tried on step 125's 40 records** (`results/record/reader.txt`): one command gives that step's
table (the same means: 54.70 against 53.58 t/s on cpp-matrix, 802 against 940 experts) and
says more than the table did. Of the eight speed differences it prints four (tcp-udp +1.1%,
ja-email +0.4%, geometry -2.9%, zh-travel -2.0%) and calls four inside the spread, cpp-matrix's
-2.0% among them (its two `out` runs are 5.1% apart: the odd run). Every difference of the
`resident` runs carries `?`: one run each. **The condition** fails as it should on step 126's
three records (the CPU path prints other text), holds without the CPU one, and fails on
records that have no `output`.

Two repeats give a low estimate of the spread (tcp-udp's `out` runs are 0.1% apart, and +1.1%
is printed): the tool says so, and a difference just outside is not yet a result. Not built
yet: the runner, and a spread taken over all the groups instead of each pair.

## Step 129: a runner of records (`scripts/run_matrix.py`)

The second tool of step 127. It starts `ds-completion` over prompts x configurations x repeats,
each run writing a record with its label, and does nothing else: no number is read from
stderr, and `scripts/records.py` (step 128) does the reading. A sweep is a text file:

    set M  ~/llms/UD-Q8_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00001-of-00009.gguf
    set F8 ~/llms/ds-1017-fp8/dense-fp8.gguf
    set D  ~/llms/dspark/dspark-DeepSeek-V4.1-Flash-1017-BF16.gguf
    prompts results/spec-heldout/prompts.txt
    out results/record/runner/leave-out
    reps 2
    base --rt $F8 --placement placements/study30.txt --dspark $D --spec --canon
    base --cache-loads 800 --cache-period 8 --cache-wait
    config all
    config out DS_DRAFT_KEEP=results/draft-pool/keep/loo-seen/{prompt}.keep

(`results/record/runner/leave-out.matrix`: step 125's comparison, which took a 63-line script
and a 32-line table maker.) A configuration is a name, environment variables, arguments;
`{prompt}` is the prompt's name. The runs go repeat by repeat, prompt by prompt, the
configurations in turn, so a drift of the machine falls on all alike. A run's record is
`CONFIG-PROMPT-REP.json` with the same three names as its label; its stdout is dropped (the
record has the output's hash), its stderr kept only if it failed or left no record. The
directory gets `matrix.txt`: the `#` header and a copy of the matrix. `--dry-run` prints the
commands; a directory that has records is refused, or `--resume` makes only the missing runs.

**Tried** (`results/record/runner/`; sclk 6): two of step 125's prompts, 8 runs, then

    scripts/records.py results/record/runner/leave-out/*.json --by prompt,config \
        --show counters.gen_tps,spec.steps,experts.placed.0 --vs config=all --same output.hash --within prompt

| prompt | all | out | reader | step 125 |
|---|---|---|---|---|
| tcp-udp | 39.17 t/s, 144 steps | 39.59, 144 | +1.1% | +1.1% |
| geometry | 55.38 t/s, 85 steps | 53.47, 93 | -3.4% | -2.9% |

The same result as step 125 by another route, and the condition holds: one `output.hash` per
prompt over its four runs, which step 125 checked with `cmp` against stored files. A
configuration with an unknown option is reported as failed with its stderr kept (exit code 1);
`--resume` then skips the finished run.

**With this the pattern is replaced going forward:** a sweep is a matrix file, its table and
its gate one `records.py` command, and both files of evidence are small. Left from step 127's
plan: file the old one-step scripts with their results.

## Step 130: the one-step scripts filed with their results

The last part of step 127's plan. `scripts/` had 44 files; 33 were written for one step. They
moved to that step's results: `results/<topic>/` where the step has a directory (the draft
studies to `results/decode-next/`, the cache test to `results/cache-test/`, ...), `results/`
itself where its result is a single file (`results/cache_sim.py` beside `cache-sim.txt`).
`scripts/` keeps 11, listed in `scripts/README.md`: the runner and the reader, two launchers,
`spec-measure.sh` with its analysis (28 rows of REPRODUCE.md use it), the trace tools,
`profile_verify.py` and `route_stats.py`.

What moving needed, and nothing else changed in them:

- a moved script finds the project's root one directory further up, and the simulators that
  import `route_stats` look for it in `scripts/`;
- every mention of a moved script in the documents, the code's comments and the scripts
  themselves has the new path (153 places; REPRODUCE.md's rows first of all);
- the results' own text files were **not** rewritten: a `#` header names the command at its
  commit, and that was `scripts/<name>` then. `scripts/README.md` says where to look.

**Checked without the GPUs:** every shell script parses and its `cd` reaches the project's
root; every Python file compiles; the ones with `--help` start (the numpy ones under the
reference's Python); `draft_keep_table.py`, `draft_leave_out_table.py` and `draft_keep.py`
write their stored files again byte for byte from the new place, and `heldout_history.py`
rewrote `history.tsv` with only its own name changed in the header. **Not checked:** the moved
sweeps were not run again (hours of GPU time each); what they need beyond the path is unchanged.

## Step 131: `run()` split, part 1: the options and the record out of it

A cleanup round begins: the same speed and the same observability, code that is easier to
read. A survey first. The main program was one function of 664 lines (`run()` in
`apps/ds_completion.cpp`): options, load, prompt, the speculative loop, the plain loop, five
logs and the record, interleaved. `hip/rt.cpp` is 2,297 lines. About 200 lines belong to
studies that were not adopted (`DS_DRAFT_KEEP`, the router lookahead, `--load-test`, the second
draft block, `DS_EARLY_ROWS`, `DS_ATTN_CHECK`), spread through the hot paths as conditions. The
order agreed: split `run()`; remove the unadopted studies one per commit (each keeps its README
step and its commit); `rt.cpp` last. The kernels and their A/B switches stay as they are.

**This step moves code and changes none:**

- `struct Args`: the 37 option variables that were `run()`'s first locals;
- `parse_args()`: the option loop and the usage checks;
- `write_record()`, with a small `RecordRun` of what a turn measured: the JSON.

`run()` is 505 lines; the two loops are next. The renaming was done by a script that leaves
strings and comments alone (`"# prompt: ..."` stays, the variable `prompt` becomes `args.prompt`).

**Checked** old build against new (`results/cleanup/run-split-1.txt`; sclk 6): eight usage
errors give the same message and exit code; seven kinds of run (the CPU path, plain, shadow
drafting, speculative with `--profile`, the fastest settings, a two-turn `--think` session,
`--teacher`) print the same bytes, write the same record but for its times, and the same kinds
of lines on stderr; speeds agree within 1% (54.56 and 54.52 t/s on the fastest settings). The
record's expert counters differ in the fastest run as they do between any two runs: the cache
follows time.

## Step 132: `run()` split, part 2: the two generation loops

The second half of step 131's first item. Out of `run()`, again moved and not changed:

- `struct Turn`: what one turn's generation did: the tokens printed, the generated ids, the
  shadow drafts, the speculative totals;
- `generate_spec()`: the speculative loop with its draft-length rule and its logs;
- `generate_plain()`: a token per step, on the runtime (in shadow mode with a draft loaded) or
  on the CPU engine;
- `report_shadow()`: shadow mode's statistics.

`run()` is 268 lines (664 before step 131). Its generation part now reads: start the clock,
one of the two loops, stop the clock, the summaries, the record. One unused local went
(`std::string out`).

**Checked** old build against new (`results/cleanup/run-split-2.txt`; sclk 6), eleven kinds of
run: the seven of step 131, two that end by themselves (CPU and speculative), a plain run with
`--profile`, a plain two-turn session. Every stdout is the same bytes; every record the same
but for its times and the cache's counters; the same kinds of stderr lines; the speculative
loop's three logs the same but for their time columns; shadow mode's report the same numbers.
The fastest settings twice: 54.57 and 54.60 t/s before, 54.62 and 54.48 after.

`apps/ds_completion.cpp`, top to bottom, is now: the tokenizer helpers, the crash handler,
`Args` and `parse_args`, `write_record`, `Turn` and the two loops, `run` (load, the session's
turns, the summaries), `main`.

## Step 133: an unadopted study out: the second draft block (step 107)

The second item of step 131's order: studies that were measured and not built leave the code,
one per commit. Each keeps its README step, its results and the commit that last had it.

Step 107 asked whether a second draft block, drafted from the first one's last token before any
verify, would pay; it would not. Its instrument stayed: `DS_DRAFT2_LOG` (two extra blocks after
every draft, logged), `Runtime::draft_shadow`, and a `gap` parameter through `DSpark::draft`
into the block's positions. All three are gone (33 lines, four files). The study's results and
its simulator (`results/decode-next/draft2.txt`, `draft2_sim.py`) stay; to run it again, build
commit `012bf44`, the last one with the switch.

**Checked** old build against new on the draft's paths (`results/cleanup/study-draft2.txt`;
sclk 6): shadow mode's report the same numbers; with a fixed draft length the same drafted and
emitted ids at all 26 steps; the fastest settings twice the same output hash, steps and
accepted drafts, draft time 514.0 and 515.8 ms before, 515.3 and 513.9 after, 54.5 t/s both; a
two-turn `--think` session the same bytes.

## Step 134: an unadopted study out: `--load-test` (step 30)

Step 30 measured what background expert loads cost a running generation, before the cache
existed: `--load-test R` kept 8 spare slots per die and loaded random experts into them at R
loads/s, `--load-pinned` chose the staging path. The cache (step 32) has done real loads since,
through the same loader's queue. Removed (59 lines, six files): the two options, the spare
slots, the runtime's test loader, and the loader's test mode, so its worker loop only serves
its queue. `results/load-test.sh` and the step's results stay; the last commit with the
options is `def1a2a`.

**Checked** old build against new (`results/cleanup/study-load-test.txt`; sclk 6): a plain run
and a speculative one without the cache, the fastest settings three times, the cache without
`--cache-wait`, and the fastest settings traced: the same output hash everywhere, the same
experts placed per die, 3,621-3,627 loads published in both builds, 55.05 / 54.99 / 55.02 t/s
before and 54.99 / 54.95 / 54.59 after, and in the trace one cache-load span per load published
(3,679 and 3,675). `--load-test` is now an unknown argument.

## Step 135: an unadopted study out: the router lookahead (step 63)

Step 63 asked how well a later layer's router, run on an earlier layer's input, predicts the
experts that layer will choose, as the basis of a prefetch; the prefetch simulated to a few
percent and was not built. Its instrument was the largest leftover: `DS_ROUTE_AHEAD` and
`DS_ROUTE_LOG`, a branch in every layer's routing that ran up to 8 further routers, a
comparison at each step's end and a report: 174 lines of `hip/rt.cpp` and `hip/rt.h`, and an
accessor on the cache only it used. All removed. `results/route-ahead/` keeps the results, the
script and the simulator; the last commit with the switches is `8798740`.

**Checked** old build against new (`results/cleanup/study-route-ahead.txt`; sclk 6): a plain
run's `--log-routing` file the same bytes; a speculative run with the cache and `--profile`
the same output, counts and kinds of stderr lines (step 52's prefetch-prediction line, which
stays, among them); the fastest settings three times the same hash and counts, 54.71 / 54.91 /
54.32 t/s before and 54.85 / 54.80 / 54.57 after.

**Not removed, after a second look:** the draft's hidden-state dump (`draft_log_hidden`). It
is not a leftover: `ds-test` writes it and `ref/dspark_check.py` compares it layer by layer
with the reference, the check a new draft or checkpoint would need. A search of the engine's
files alone had found no caller; the search now covers `src/`, `hip/`, `ref/`, `scripts/` and
`results/`. Of the switches removed in steps 133-135, only their own filed study scripts name
them.

## Step 136: `hip/rt.cpp` split, part 1: observability into `hip/rt_trace.cpp`

The study removals end with step 135: the draft's hidden-state dump and `DS_DRAFT_KEEP` stay
for now (the person's decision). The last item of step 131's order is `hip/rt.cpp`, 2,123
lines holding four things: construction and teardown (~600 lines; the constructor alone ~360),
the forward (~800: attention, the experts' launch and finish, the blocks, the entry points),
observability (~250) and the two-machine code (~150).

**This step moves the third out, whole functions and nothing inside them changed:**
`hip/rt_trace.cpp` has the startup memory ledger, `mark()` with `--profile`'s bookkeeping, and
all of `--trace`; `hip/rt_internal.h` has the two helpers both files use (the error check and
the clock). `rt.cpp` is 1,872 lines.

The one risk is speed: `mark()` runs at every profile group of every layer and the compiler
can no longer inline it from another file.

**Checked** old build against new (`results/cleanup/rt-split-trace.txt`; sclk 6): with
`--profile`, plain and speculative, every stderr line the same but for its numbers; a traced
run the same tracks and the same 52 kinds of spans; the memory ledger the same text; the
fastest settings three times 54.52 / 54.90 / 54.61 t/s before and 54.53 / 54.61 / 54.57 after
(means 54.68 and 54.57, inside the ~1% spread of repeats).

Next: the two-machine code the same way, then the constructor in parts.

## Step 137: `hip/rt.cpp` split, part 2: the two-machine code into `hip/rt_peer.cpp`

The same move as step 136 for the model in two halves (step 111): the front's connection and
its messages, the back's `serve`, and the stream's two copies to and from the host go to
`hip/rt_peer.cpp` (142 lines), unchanged. `rt.cpp` is 1,735 lines: construction and the forward.

**Checked on one machine** (`results/cleanup/rt-split-peer.txt`; sclk 6): the two halves as two
processes over localhost, every expert on the CPU so that both fit, in every pairing of the old
and the new build (old-old, new-new, new front with old back, old front with new back), and
new-new traced. All five print the whole model's bytes (one output hash in the six records)
and end with exit code 0; old-old and new-new write the same kinds of stderr lines on both
sides. The mixed pairings say the new build speaks the old protocol in both roles.

**Not checked:** the speed on two machines. The second machine was not touched (it needs this
commit built; `scripts/split-measure.sh` then measures). The moved functions run a few times
per step.

## Step 138: the held-out set after the cleanup round, and the first reference values

Steps 131-137 were each checked against the build before, on one or two prompts. This step
checks the end state on all eight held-out prompts, with the tools of steps 127-129 only: a
matrix file (`results/cleanup/heldout.matrix`, the fastest settings, two repeats), the runner,
the reader. The runner got one option, `--keep-out` (a run's stdout kept as a file): the stored
references are output files, not hashes.

**Outputs** (`results/cleanup/heldout.txt`; sclk 6): all 16 are the same bytes as
`results/cache-test/plain-canon-static/<prompt>.out`, and each prompt has one output hash over
its two runs.

**Speed** against the build before the round (step 125's `all` runs: the same command, their
records in git), read by one `records.py` command:

| prompt | before | after | reader |
|---|---|---|---|
| tcp-udp | 38.96 | 38.96 | inside the spread |
| py-lru | 46.49 | 46.51 | inside the spread |
| cpp-matrix | 54.70 | 54.54 | -0.3% |
| sql-report | 47.10 | 46.93 | inside the spread |
| geometry | 54.72 | 54.94 | inside the spread |
| zh-travel | 34.26 | 34.11 | inside the spread |
| ja-email | 37.04 | 36.84 | inside the spread |
| summary-json | 44.76 | 44.74 | inside the spread |

Mean of the prompts 44.75 and 44.70 t/s (-0.1%). Seven differences are inside the spread of
the repeats; cpp-matrix's -0.3% is printed because both of its pairs happen to be 0.2% apart
(two repeats underestimate the spread, step 128). The round changed no speed that this can see.

**The first reference values** (`results/record/reference/heldout-output.tsv`): per held-out
prompt its token count and hash and the output's, taken from these records right after their
outputs were compared with the stored files. A later check needs no output file: `--same
output.hash` over new records, and the hash against this table. With `--canon` the values do
not depend on placement, cache, speculation or the machine; a new checkpoint or tokenizer
changes them, and then this file is made again the same way.

A mistake on the way, kept for the record: the first start of this run never ran. An edit to
the runner had a wrong indent, the command ended with `echo` and so reported success, and it
was announced as running without its output being read. Since then: the dry run first, chained
with `&&` to the real run, and the exit code that is reported is the runner's.

## Step 139: libraries and programs apart: `apps/`, `tests/`, `bench/`

`src/` and `hip/` each mixed the code the engine is made of with programs that have a `main`:
the CLI, two tools, three tests, twelve benchmarks. Now:

| directory | holds |
|---|---|
| `src/` | the CPU-side library: the model's loading, the CPU forward, the CPU's experts, the canonical dot product, the fake quantization |
| `hip/` | the GPU runtime library: the runtime, the draft, the expert pool, loader and cache, the kernels |
| `apps/` | the programs one runs: `ds_completion.cpp` (with `record.h`, which only it uses), `ds_inspect.cpp`, `fp8pack.cpp` |
| `tests/` | `ds_test.cpp`, `test_fakequant.cpp`, `test_topk.cpp` |
| `bench/` | the twelve `bench_*` programs, CPU and GPU together (the Makefile knows which need `HIP=1`) |

No file of `src/` or `hip/` has a `main` now, and the three new directories have nothing else.
No `#include` changed (the compile flags already named both library directories); the
Makefile's paths did, and the mentions in the documents (results files' headers and the
prompt fixtures not, as in step 130). The binaries keep their names and places.

**Checked** (`results/cleanup/layout.txt`; sclk 6): all 25 programs of both builds rebuilt (the
first `make` rebuilt none: a moved file keeps its time; the moved sources were touched and the
binaries' times checked); `test-fakequant` passes and a program from each new directory runs;
the eight held-out prompts once with the fastest settings: **all eight match the reference
values of step 138** (prompt and output hashes, the table's first use), speeds within 0.8% of
step 138's.

## Step 140: a vendor profiler for the GPU side: `rocprofv3`

`perf` covers the CPU side; for HIP the machine had only ROCm 5.7.1's profilers, which do not
fit the 6.3.4 runtime the engine loads. The person installed `rocprofiler-sdk6.3.4`; its
`rocprofv3` attaches to our binary as built (the runtime already links the hook).

**Tried** on a 64-token plain run (`results/rocprof/first-run.txt`; sclk 6, one run each):
the output's bytes do not change; generation 24.25 t/s without it, 19.28 with `--kernel-trace`
(-21%), 17.96 with `--runtime-trace` (-26%). So it ranks and counts; it does not measure speed.

What it adds to `--profile` and `--trace` is the time each kernel runs on the device. Over the
whole process: 39 kernels, 167,441 launches, 2.88 s on the devices; `fp8_gemv_kernel<64,1,1>`
16.5%, `canon_gate_up_kernel` 16.4%, `unpack_blocks_kernel` 14.7%, `canon_down_kernel` 8.2%.
From the launches' timestamps: **2,197-2,242 launches per generated token** (step 49's count
was ~2,450), 27,562 before the first token; the home die takes 119,876 of them and each other
die 15,855. Host-side times include the profiler (`hipLaunchKernel` 8.5 us against 2.2-2.5 us
in step 49): of the HIP calls only the counts are usable.

`docs/rocprof.md`: how to run it, the files, the timeline, how to read the numbers. Not tried:
hardware counters (`--pmc`), and the timeline in a viewer.

## Step 141: `rocprofv3`'s hardware counters

Step 140 left `--pmc` untried. It needs one more package (`hsa-amd-aqlprofile6.3.4`, installed
by the person; `rocprofiler-sdk` does not pull it in). Then the card reports 86 counters per die.

**What works** (`results/rocprof/counters.txt`; sclk 6): each of twelve counters alone and
some small sets; a set that needs more hardware counters than the card has is refused, e.g.
five at once, or `L2CacheHit` with `FetchSize`. A refusal aborted the model at once and left
a small test program hanging, so every counter run goes under `timeout`. The cost is of
another order than tracing: a 1.6 us launch takes 57-146 us, the model generates at 4.0-7.4
t/s against 26.6; the output's bytes do not change.

**A first table**, four 16-token runs with one set each, generation only: the fp8 kernels
read 18.8 MB (`<64>`) and 41.0 MB (`<8>`) per launch with the memory unit busy 49% and 79% of
the time and stalled 1.5-2.3%, cache hits 13% and 3%; the two expert kernels read 13.8 and
6.8 MB per launch, memory unit busy 32-36%, cache hits 41-44%. None of the values is checked
against a kernel of known behaviour yet: relative for now. `docs/rocprof.md` has the how-to.

## Step 142: the counters against kernels whose reads are known

Step 141's values were unchecked. `bench-fp8` gives the check: fp8 weights are one byte each,
so a call on a K x N tensor must read K x N bytes once. Eight tensors of one layer, 2.5 to 150
MB, each under four counter sets (`results/rocprof/calibration.txt`; sclk 6).

**`FetchSize` is exact:** every tensor reads its weights plus 0.10-0.38% (attn_q_b: 41,023.9
KB against 40,960; engram_kv: 153,759.6 against 153,600). A cache miss is one 64-byte line:
misses x 64 bytes equals `FetchSize` to 0.3%, and `L2CacheHit` is hits / (hits + misses).
This settles step 141's doubt: the model's `fp8_gemv_kernel<8,1,1>` at 41,024 KB per launch
is attn_q_b read once.

**`MemUnitBusy` is not comparable between kernels of different length:** on the same kernel
and the same kind of data it reads 11.7% at 7 us per call and 91% at 209 us, growing with the
call's time. The share is of an interval that has a fixed part around the kernel. So step
141's column of busy shares ranks kernels by length more than by behaviour; the bytes and the
hit rate are the columns to use. The instruction counters are still unchecked.

## Step 143: how busy each die is in generation, and what fusing launches could give

The question behind fusing kernels (steps 49, 99): is a die idle between its launches? Step
140's kernel trace has every launch's start and end on the device, so the answer needs no new
run: `results/rocprof/busy.py` takes the window from the first to the last output-head launch
and, per die, the time a kernel is running (`results/rocprof/busy.txt`; a plain run, traced:
52.7 ms per token where the untraced run takes 41.2, so the gaps hold the profiler's cost too).

| die | launches per token | a kernel running | share of the traced step |
|---|---|---|---|
| home (dense part, its experts) | 1,740 | 26.2 ms | 49.8% |
| each other die (experts) | 160 | 2.7-2.8 ms | 5.1-5.3% |

**The home die's idle time is not between back-to-back launches.** Of its 1,740 launches per
token only 194 follow an idle gap, and the 111 gaps under 20 us sum to 0.92 ms per token: what
removing every launch boundary could give at most, about 2% of a step. Step 99's fusion
gaining nothing agrees with this.

**It is two waits per layer:** 35 gaps per token of 506 us before `copy16_kernel`, the copy of
the CPU's expert rows (step 84), 17.7 ms per token: the die waits for the CPU's experts, as
`--trace` shows from the host as `ffn.wait_for_cpu_experts`; and 37 gaps of 176 us between
the die's own expert kernel and the next `quant_act_kernel`, 6.5 ms per token, not yet matched
to a span of our trace. The other dies run 5% of the time: on this placement their experts
are a small part of the step.

So on a plain step the GPU-side lever is not launches; it is the same one as before, the wait
for the CPU's experts, now seen from the device. Not done: the same on the fastest settings
(speculation and the cache change both the rows per launch and the CPU's share).

## Step 144: the dies' busy share on the fastest settings

Step 143 on the configuration that matters: the draft, speculation, the cache
(`results/rocprof/busy-fast.txt`; cpp-matrix, 300 tokens, sclk 6). `busy.py` takes the token
count as an argument now: with speculation the head runs per step and for the draft, so its
launches no longer count tokens. Tracing costs less here, 55.07 -> 49.35 t/s (-10%): a verify
step has fewer launches per token (475 on the home die against 1,740).

| per token | plain step (143) | fastest settings |
|---|---|---|
| the traced step | 52.7 ms | 20.0 ms |
| home die: a kernel running | 26.2 ms (49.8%) | 10.8 ms (53.8%) |
| home die: waiting for the CPU's experts | 17.7 ms | 7.2 ms |
| home die: the 176 us gap after its own experts | 6.5 ms | 1.0 ms |
| home die: gaps under 20 us | 0.92 ms | 0.17 ms |
| each other die: a kernel running | 2.7 ms (5%) | 2.8-3.0 ms (14-15%) |

The picture holds. The home die still runs a kernel about half the time; launch boundaries
are under 1% of a step; and **the wait for the CPU's experts is 36% of the traced step** (7.2
of 20.0 ms per token; 33 ms of a 92 ms verify step, 926 us per layer that has a CPU expert).
The 176 us gap is the same length and far rarer per token, since it is per layer and step.
The other dies run 14-15% of the time, of which the cache's loads (`unpack_blocks`) are 0.24
ms per token: the dies have room, the limit on what they can take is memory, not time.

So from the device's side too, the largest single item of a fast step is the CPU's experts:
what the cache, the placement and the second machine all work on. Nothing new to build here;
the profile agrees with `--trace`.

## Step 145: the gap after the home die's own experts, named: the host issuing the other dies' work

Steps 143-144 left one idle gap of the home die unexplained: ~176 us per layer between its own
expert kernel (`canon_down_kernel`) and the next `quant_act_kernel`. Step 140's
`--runtime-trace` run has every HIP call with its times on the same clock as the kernels, so
`results/rocprof/gap_calls.py` sums the calls in progress during those gaps
(`results/rocprof/gap-calls.txt`; under this heavier trace the gap is 244 us).

**91% of the gap is the main thread inside HIP calls**, per gap: 8.7 `hipLaunchKernel`, 5.2
`hipMemcpyAsync`, 3.2 `hipStreamWaitEvent`, 2.9 `hipEventRecord`, 3.0 `hipSetDevice`. Three
`hipSetDevice` per gap is the signature: it is `moe_launch`'s loop over the three other dies
(`hip/rt.cpp`: set the device, wait for the staged block, copy it in, the expert kernels, the
copy back). The shared expert, whose first kernel is that `quant_act`, is issued after the
loop; the home die has finished its own experts by then and waits for the host.

The control is the other long gap, the wait for the CPU's experts: HIP calls cover 3% of it
(the host is in the CPU's kernel, not in HIP).

**What it is worth.** The die's idle time here is not the cost: after the shared expert the
die waits for the CPU's experts anyway (35 of 40 layers), so issuing the shared expert first
would only move the idle time. What is on the critical path is the host's time in that loop,
since the CPU's experts start when `moe_launch` returns; the code says so already ("HIP calls
there would delay the CPU's experts"), and steps 71 and 97 worked on it. New here is the
size per call under tracing: a copy 16 us, a wait or a record 12-13 us, a launch 7 us. These
include the profiler (a launch is 2.2-2.5 us without it, step 49), so the untraced loop is
shorter; it is not measured.

Not tried: the shared expert issued before the loop (expected: nothing, by the argument
above, except in the layers without a CPU expert); the loop's untraced time from `--trace`.

## Step 146: what a perfect draft-length rule would give (an estimate)

The person's question: the same draft, but a rule with perfect knowledge. It verifies exactly
as many drafts as will be accepted, and when none will be, it does not draft at all and takes
a plain step.

**It needs no oracle to be built.** A `--spec-n 5` run verifies the whole block every step, so
its log has k, the drafts accepted, for every step, and such a step advances k + 1 tokens. An
oracle verifying exactly k also advances k + 1: it visits the same positions with the same
drafts. Its run is the n5 run's steps at other costs (`results/spec-oracle/oracle.py`):
verify(k) from the measured steps of that width on that prompt, the draft 7.8 ms, a plain
step for k = 0, and the time outside both (0.4-1.0 ms per step).

**Result** (`results/spec-oracle/oracle.txt`; the eight held-out prompts, the fastest settings,
one run each, sclk 6; t/s):

| prompt | always 5 | the rule today | perfect length, draft always | perfect, no draft at k = 0 |
|---|---|---|---|---|
| tcp-udp | 36.08 | 39.03 | 50.30 (+28.9%) | 52.07 (+33.4%) |
| py-lru | 45.47 | 46.51 | 55.97 (+20.3%) | 56.98 (+22.5%) |
| cpp-matrix | 53.32 | 54.62 | 58.48 (+7.1%) | 58.93 (+7.9%) |
| sql-report | 44.12 | 47.23 | 52.66 (+11.5%) | 53.40 (+13.1%) |
| geometry | 53.75 | 55.18 | 61.27 (+11.0%) | 61.61 (+11.7%) |
| zh-travel | 28.97 | 34.05 | 43.74 (+28.4%) | 46.30 (+36.0%) |
| ja-email | 31.70 | 37.08 | 46.41 (+25.2%) | 48.57 (+31.0%) |
| summary-json | 39.80 | 44.85 | 50.24 (+12.0%) | 50.85 (+13.4%) |
| mean | 41.65 | 44.82 | 52.39 (+16.9%) | 53.59 (+19.6%) |

- **The rule today is 7.6% above always verifying 5; perfect knowledge would be another
  ~20%.** Most of it is the length (+16.9%); skipping the draft when nothing will be accepted
  adds under 3 points, since a draft is 7.8 ms next to a 34-49 ms plain step.
- **The room is where acceptance is poor:** +29-36% on tcp-udp, zh-travel, ja-email, where
  half the steps accept 0 or 1 draft; +8-12% on cpp-matrix and geometry, where 5 of 5 is the
  usual step.
- It is a bound for rules, not for speculation: the draft and the block of 5 stay.

**How far to trust it.** The step sequence is exact; the costs are a model. Verify time is not
a line in the width (a line fitted to the adaptive log alone misses the n5 run's mean verify
by -4.5% to +11%), which is why the table uses the measured mean per width; steps that accept
little may also be costlier than the mean of their width (harder text, more of the CPU's
experts), which would make the oracle look better than it is. A few percent either way; the
size of the gap and its concentration on three prompts do not depend on that.

No rule can reach it: the outcome is not known before the verify. What it says is that the
confidence head's information, not the step costs, is what limits speculation on the poor
prompts.

## Step 147: usability: the reasoning as one moving line (`--think-show`)

The person's observation: `scripts/chat.sh --think --effort max -n 50000` prints thousands of
reasoning tokens before the answer, and the answer is then hard to find. Seeing the reasoning
move is useful; having it on the screen afterwards is not.

`--think-show` says where a reply's reasoning (everything up to the model's `</think>` token)
goes:

- `all`, the default: on stdout like the answer, as before. Every stored output stays valid.
- `line`: one line on stderr, redrawn at every token: a count and the reasoning's last
  characters, cut to the terminal's width (never inside a character; line breaks as spaces).
  When the reasoning ends the line is erased, a note stays (`# reasoning: N tokens in T s`),
  and the answer goes to stdout alone. If stderr is not a terminal it behaves as `none`.
- `none`: only the note.

The tokens, the context, the record and the output hash do not depend on it; a reply that ends
inside its reasoning (`-n`) says so in the note. `apps/think_view.h` has it, and both
generation loops print through it. `scripts/chat.sh` passes `--think-show line` (give
`--think-show all` to it for the old behaviour).

**Checked** (`results/usability/think-show.txt`): the default's stdout is the previous build's
bytes; `none` and `line` print exactly the end of that output, with one output hash in the
records; on a terminal of 100 columns the frames are drawn and erased before the answer; the
cut on a terminal of 60 columns with Japanese and Greek text stays inside the width; a
two-turn session; a reply cut off inside its reasoning. On a real terminal with a long
reasoning: the person's own try.

A mistake on the way: the first check ran in the background while the person started a chat
session, and theirs failed for lack of GPU memory. Since then a test asks whether an engine
process is running before it starts one, and says so before it starts.

## Step 148: a sampler (temperature, top-p), as a library with its test

The person's plan: a benchmark of theirs sends single requests to an OpenAI- or
Anthropic-compatible server, so the engine is to get a minimal server. The engine has the chat
format and the reasoning effort; it lacks tools in the prompt, the parsing of a reply, a process
that stays loaded, and a sampler: it is greedy everywhere, and the model card evaluates at
temperature 1.0 with top-p 0.95 or 1.0. The sampler comes first, as every route needs it. This
step is the sampler alone; no program uses it yet.

`src/sampler.h`: `sample_token(logits, n, options, position)` with a temperature, top-p and a
seed.

- **Temperature 0 is greedy** (the first of equal maxima, as the loops do today).
- **The random number is a function of (seed, position)**, a hash, not the next value of a
  running generator. The choice at a position then does not depend on how the earlier positions
  were computed. This is for speculative decoding: with a draft that proposes one token, the
  exact rule is "sample the main model's token at the position, accept the draft if it is that
  token", and with position-keyed numbers a seed gives the same output with and without drafts.
- **top-p** keeps the most probable tokens (equal ones by rising id) until their sum reaches
  top-p. The whole vocabulary is not sorted: tokens under a floor cannot be in the kept set
  (together they hold under half of what top-p leaves out), and of the rest only the first 256,
  then 8 times more, are sorted while the sum is short.
- Probabilities are computed in double in a fixed order, so equal logits give an equal token.

The reference samples with torch's generator (`inference/model.py: sample`), so a sampled
output cannot be compared with it byte for byte. The checks are of the distribution instead
(`bin/test-sampler`, `results/sampler/test-sampler.txt`; no model, no GPU, and the same numbers
on every run):

| check | result |
|---|---|
| the uniform numbers, 1M positions of one seed and 1M seeds of one position | means 0.49996 and 0.49990; chi-square of 16 bins 15.4 and 12.8 (limit 37.7 at p = 0.001) |
| 8 logits, 400k draws, temperatures 0.5 / 1 / 2, three seeds each | chi-square against softmax 4.4-14.6 (limit 24.3) |
| top-p 0.9 of {0.5, 0.3, 0.15, 0.04, 0.01} | the two smallest never drawn, the rest renormalized (chi-square 1.3, limit 13.8) |
| 129,280 logits, top-p 0.5-0.999, three temperatures | the same token as with the whole vocabulary sorted in 4,800 of 4,800 draws |
| one seed twice; two seeds | equal at 1,000 of 1,000 positions; different at 780 |

What a draw costs on one thread, for a vocabulary of the model's size: 0.9 ms, nearly all of it
the 129,280 exponentials; top-p adds nothing when a few tokens hold the probability. On "flat"
test logits whose tail holds most of it (top-p then keeps tens of thousands of tokens, which a
model does not give) it is 6.3 ms. A plain step takes ~38 ms, so 0.9 ms is ~2% and is left as it
is until measured in the engine.

Next: `--temp`, `--top-p`, `--seed` in the plain loop; then the logits of every verified
position out of `verify()` and sampling in the speculative loop, where fewer drafts will be
accepted than with greedy decoding.

## Step 149: the sampler in the plain loop (`--temp`, `--top-p`, `--seed`)

`ds-completion` takes `--temp T [--top-p P] [--seed S]`, and the plain loop (one token per step,
on the runtime or the CPU engine) chooses every token with `sample_token`. The position that
keys the random number is the token's index in the context. The default, `--temp 0`, is the
greedy choice as before. `--top-p` without `--temp` is refused, and so is `--temp` with `--spec`:
the speculative loop is still greedy (next step). The record's `args` has `temp`, `top_p`, `seed`.

The check (`results/sampler/plain.matrix`, 18 runs: three held-out prompts, plain generation with
`--canon`, sclk 6; `results/sampler/plain.txt`, the records in `results/sampler/plain/`):

| question | runs | result |
|---|---|---|
| is greedy unchanged? | `greedy` | the three outputs have the stored hashes |
| one seed, one output, whatever the placement? | seed 1 with `study30`, with another fixed placement, with the expert cache moving experts; and once more with `study30` | one hash per prompt in all of them |
| another seed? | seed 2 | another output for each prompt |
| top-p 1 (the sampler's path without a sort) | seed 1, `--temp 1` | runs; another output than with top-p 0.95 |

So with `--canon` a sampled run is as checkable as a greedy one: the logits are the same bits on
every placement, and the choice is a function of the logits, the seed and the position. The
sampled text reads as an answer of the same kind (the start of one is in the results file).
The reference's sampled outputs cannot be reproduced (step 148), so nothing here compares a
sampled output with the reference.

Speed, one run each on `study30`: greedy 25.4 / 22.9 / 24.5 t/s, seed 1 at 23.3 / 22.3 / 23.5 (-8%,
-3%, -4%). The sampler's own cost predicts ~-2% (0.9 ms on a ~40 ms step); the texts differ, so
the experts used and their share on the GPUs differ too, and one run per cell does not separate
the two. Not pursued: the speculative loop is the one that matters for speed.

A mistake in the matrix: `reps=2` on one configuration did nothing (in `run_matrix.py` a
configuration's `reps` can only lower the matrix's), so the repeat on the same placement was
run by hand. The matrix file is corrected; the copy among the records shows what ran.

## Step 150: the sampler in the speculative loop

`--temp` now works with `--spec`. The rule is the one step 148 prepared: the draft proposes one
token per position; the main model's token there is the sampler's, keyed by the position; the
draft is accepted if it is that token. This samples exactly from the main model's distribution
(for a draft that proposes one token with certainty, the general accept rule "with probability
p(x), else resample from the rest" is the same thing), and the output is the plain loop's.

- `Runtime::verify()` still returns the greedy ids from the device. With
  `keep_verify_logits` set it also copies the chunk's logits to the host (up to 6 rows of
  129,280), and `verify_logits(i)` gives a row.
- `generate_spec` samples every row (in parallel, one thread per row) and compares the drafts
  with the sampled tokens. The first token of a reply is sampled from the prompt's logits.
  The time is counted in the verify step, so the draft-length rule's cost line includes it.
- Not with `--remote` yet: on two machines the head's logits are on the back. Refused.
- The draft-length rule is unchanged. Its confidence is calibrated for greedy acceptance.

Outputs (`results/sampler/spec.matrix`, three prompts, fastest single-machine settings;
`results/sampler/spec.txt` section 1): 15 of 15 equal to the plain loop's of step 149 with the
same settings: greedy (the stored outputs), seed 1, seed 1 with `--spec-n 5` (every step
verifies five drafts: another sequence of steps), seed 2, and top-p 1.

Speed and acceptance on the 8 held-out prompts, one run each
(`results/sampler/spec-heldout.matrix`, section 3). The sampled texts are other texts, so this
compares two workloads:

| | mean t/s | tokens per step, all steps |
|---|---|---|
| greedy | 44.76 | 2.58 |
| temperature 1, top-p 0.95, seed 1 | 41.79 (-6.6%) | 2.80 |

The prediction (fewer drafts accepted at temperature 1) was wrong on these prompts: as many or
more tokens per step. The model is sure of most tokens here, and where it is not, the greedy
draft was often wrong under greedy decoding too. Per prompt 6 of 8 are slower by 4-12%, two
are level or faster (`tcp-udp` +9%, another text with more accepted).

The loss is the step's cost, not acceptance. A verify step of the same draft count takes
~4-6 ms longer when sampling (section 2: five drafts 73.7 -> 78.9 ms and 70.0 -> 73.6 ms
medians). Expected were ~1 ms for six draws in parallel plus the copy of 3 MB. Where the rest
goes (the copy into pageable memory, the threads' start, the 1 MB allocation per draw) is not
measured. It is the open item of this step; recovering it would give most of the 6.6% back.

A mistake in the announcement: "all 16 held-out prompts, 32 runs". The set has 8 prompts (16 was
the number of runs in step 138, two repeats); 16 runs were made.

## Step 151: where the sampled step's milliseconds go, and a cheaper draw

Step 150 left ~4-6 ms per verify step unexplained. Measured (`results/sampler/step151/where.txt`,
one prompt, five drafts every step):

| part | ms per step |
|---|---|
| the copy of the logits to the host (6 x 129,280 floats) | 0.3 |
| the six draws, one thread each | 2.8 without tracing, 4.0 with |

So the draws, not the copy. A draw was ~1.0 ms of arithmetic alone and 1.45 ms with six
running at once, and starting the threads took ~1.2 ms more. The guesses of step 150 were
mostly wrong: the 1 MB allocation per draw is ~0.04 ms (reused buffers changed the step by
0.15 ms), and `OMP_WAIT_POLICY=active` did not help. Inside one draw (`phases.cpp`):
`std::max_element` 0.22 ms (it is not vectorized), 129,280 scalar `exp` 0.63 ms, the sum 0.13 ms.

Changed:

- **`exp` 8 at a time** (glibc's libmvec, AVX-512; 0.63 -> 0.20 ms) and **the maximum with
  AVX-512** (the first index of the largest value, as before). A draw: 0.9 -> 0.5 ms in
  `test-sampler`, the same token on its 4,800 draws against a full sort with the scalar `exp`.
  The vector `exp` can differ from the scalar one in the last bits, so a build without AVX-512
  could in principle take another token at a boundary; none seen.
- **Buffers reused** between draws (`SamplerScratch`, optional).
- **The speculative loop draws on its own thread, row by row, and stops at the first draft
  that is not the sampled token.** The rows after it were never used.

Result (`results/sampler/step151/summary.txt`; step 150's 31 runs again):

- 31 of 31 outputs equal to step 150's.
- The sampling span: 3.8 -> 2.4 ms per step (means, traced runs, `where.txt` section 4).
- Held-out mean, one run each: greedy 44.94 t/s, sampled 43.06 (-4.2%; step 150: 44.76 and
  41.79, -6.6%). Greedy moved by +0.4% between the two sets, which is the size of what one run
  each can show.

What is left is ~0.5 ms per draw times one draw per accepted draft plus one: 2.4 ms of a
~65 ms step, which is most of the remaining 4%. Not done: the sum in 8 lanes and `exp` in
float (~0.3 ms per draw, other last bits again).

One run of the 31 (`s2` on cpp-matrix) aborted at exit after writing its record: the abort in
the library's teardown of step 93 (`malloc_consolidate(): invalid chunk size`). Four reruns of
the same command exited cleanly with the same output.

## Step 152: a request mode: `--requests`

The engine's side of a server (PLAN item 29: the person's benchmark sends single-turn HTTP
requests): one process, loaded once, that reads prompts from stdin and writes replies to
stdout, each request on an empty context. The HTTP front comes next and will be a separate
program; the protocol between them is `docs/requests.md`.

- **A request** is one header line, `gen n=N [temp=T] [top_p=P] [seed=S] bytes=B`, and `B`
  bytes of prompt: the whole text with its special tokens written out, as the model's
  `encoding.py` renders it. The engine adds nothing (no BOS, no template), so tools and system
  blocks are the front's business.
- **A reply** is `prompt tokens=.. n=..`, then one line per token as it is generated, `tok <id>
  <bytes in hex>`, then `end stop=eos|length ...` with the counts and the times. The text
  includes special tokens (`</think>`, the tool-call tags), which the front needs to parse a
  reply; hex because a token can be a part of a UTF-8 character.
- **The empty context:** `Runtime::mark()` right after the load, at position 0, and
  `rewind()` before every request (step 109's saved point). Nothing new in the runtime. The
  expert cache is not reset: it carries what the earlier requests used.
- **The sampler's settings are per request**, greedy by default.
- A mistake in a request gives an `error` line and the next request is read; a header that
  cannot be followed ends the engine.

In the code: the request is read at the top of the turn loop in `run` (where `-i` reads its
line), tokens are printed by a new mode of `ThinkView` (`Ids`), and `piece()` can render
special tokens.

**Test** (`results/requests/requests_test.py`, `requests_test.txt` with `--spec`,
`requests_test-plain.txt` without): one engine, 14 generations and 5 bad requests in a row.

- 9 replies (five held-out prompts, greedy and temperature 1 / top-p 0.95 / seed 1, two of
  them twice, in mixed order, one a `--think` prompt) hash to the stored outputs of single
  runs: 9 of 9 with the speculative loop and 9 of 9 with the plain one.
- `n=5` gives the first 5 ids of the full reply and `stop=length`; a one-word reply ends with
  `stop=eos`; a think reply carries `</think>` as text.
- Four requests with a bad value give an error each; the prompt after them gives the single
  run's reply. An unknown request line closes the engine, exit code 0.
- Speeds are close to single runs' (with speculation 38.9 / 47.9 / 51.2 t/s on tcp-udp,
  cpp-matrix sampled, geometry sampled; step 151's single runs: 38.9 / 50.8 / 52.0).

Not here: a common prefix kept between requests (the benchmark's prompts share their tools
block and rules), stop strings, more than one request at a time.

## Step 153: an HTTP front: the Anthropic Messages API

`server/ds_server.py` (Python, standard library only; `docs/server.md`) starts the engine with
`--requests` as a child and serves `POST /v1/messages`. With it the person's benchmark
(`endgame_anthropic.py`: one user message, one tool, adaptive thinking with an effort,
streamed) runs against the engine unchanged.

- **Nothing of the model's format is written again.** The server loads the model's own
  `encoding.py` and calls `encode_messages` for the prompt (system block, tool schemas,
  reasoning effort, `<think>`) and `parse_message_from_completion_text` for the reply
  (reasoning, text, the tool-call block). The server converts between the API's JSON and that
  module's messages.
- **Effort:** `low` 50, `high` 75, `max` 100 are the model's names; `medium` 62 and `xhigh` 88
  are placed between them.
- **Sampling:** temperature 1 and top-p 0.95 unless the request says otherwise, and one seed
  (`--seed`) for every request, so a repeated request gives the same reply.
- **A stream** carries pings while the engine works and all the events at the end: a tool call
  can only be parsed from the complete reply.
- **One request at a time;** the others wait.
- **Refused (400):** forced tool use (`tool_choice` `any` / `tool`), tool results and other
  non-text blocks, a prefilled reply.
- A cut or malformed reply is returned as far as it can be (reasoning, text), never dropped.

**Test without the model** (`server/test_server.py` with `server/fake_engine.py`, a few
seconds; `results/server/test_server.txt`): 26 checks. The prompt the engine receives equals
`encoding.py`'s rendering; a canned reply with reasoning and a tool call becomes `thinking` and
`tool_use` blocks with the input as sent; the stream's events in order; replies cut inside the
reasoning and inside the answer; a broken tool call; an engine error; seven kinds of refused
requests, none of which reach the engine.

**With the model** (`results/server/endgame.txt`): the benchmark's script, unchanged, with
two synthetic samples (`results/server/make_samples.py`; the person's samples are not here) at
effort `low`:

| | |
|---|---|
| prompt | 1,305 tokens in 23.9 s |
| reply | 42,960 tokens in 1,117 s (38.5 t/s; 2.97 tokens per verify step) |
| result | `stop_reason` `tool_use`, one `make_guesses` call, parsed; 1 of 2 secrets guessed |

The reasoning is 107,000 characters and not a loop (693 distinct lines of 985). So one
request of this benchmark takes ~19 minutes at effort `low` on one machine. The SDK's stream
held through it on pings.

Two things found on the way:

- **A long request was silent.** For ten minutes neither the server nor the engine printed
  anything (the mistake CLAUDE.md lists first). The server now logs a line every 30 s with the
  tokens so far.
- **The benchmark's script does not start with the current Anthropic SDK** (1.17, 2.9): they
  use `httpx2` and refuse the script's `httpx.Timeout`. It ran with SDK 0.125.0.

Not done: the OpenAI Responses endpoint (the benchmark's other script), tool results in a
conversation, a reply streamed as it is generated, cancelling a request whose client left.

## Step 154: a request whose client left is cancelled

A request of the benchmark runs for ~19 minutes (step 153), and the engine answers one at a
time: a client that gave up (a timeout, Ctrl-C) blocked every later request until its reply,
which nobody would read, was finished.

- **Engine:** in `--requests` mode the signal `SIGUSR1` stops the request being generated.
  The handler sets a flag; both generation loops read it between steps, and `Runtime::prefill`
  asks before every prompt chunk (`prefill_stop`). The reply ends with `end stop=cancel` after
  the tokens made so far. The flag is cleared as the next request is read, so a signal that
  arrives between requests does nothing. `docs/requests.md`.
- **Server:** while a request runs or waits, its handler looks once a second whether the
  client closed the connection (the socket is readable with no bytes), and a failed ping of
  a stream says the same. Then `Engine.cancel` sends the signal if the engine is working on
  that request, or marks it so it is dropped when its turn comes. `docs/server.md`.

Why a signal and not a `cancel` line on stdin: the engine's main thread is in the generation
loop, so reading stdin meanwhile needs a second thread and a queue between them; a flag set by
a handler needs neither. The price is the rule in `docs/requests.md`: send it only while
waiting for a reply's `end`.

**Engine test** (`results/requests/requests_test.py`, both loops, 25 checks each, 6 of them
new):

| | speculative loop | plain loop |
|---|---|---|
| the signal 2 s into a reply of up to 4,000 tokens | `stop=cancel` after 56 tokens, 2.0 s | 46 tokens, 2.0 s |
| those tokens | the first of the full reply | the same |
| the signal 1 s into a 3,008-token prompt | `stop=cancel`, 0 tokens, after 9.8 s (the first chunk) | 8.5 s |
| two prompts after the cancels, greedy and sampled | the single runs' replies | the same |
| a signal between requests, then a prompt | the single run's reply | the same |

The first version checked the flag only in the generation loops: the signal during the prompt
then waited 40.4 s for the whole prompt. Hence `prefill_stop`.

**Server test** (`server/test_server.py`, fake engine, now 28 checks): two clients leave 60 s
replies, one plain and one a stream; the request after them is answered 0.5 s later, and the
log has both cancels.

**With the model** (`results/server/cancel.txt`): `curl --max-time 8` on a reasoning request:
cancelled after 236 tokens, 8.1 s after it arrived; the same as a stream with `--max-time 12`:
after 438 tokens; the next request answered in 0.4 s. The progress lines of step 153 are in
that log too, now from the real engine.

Left: a first request cancelled during its prompt leaves `--spec-log` to be appended, not
opened anew, by the next one.

## Step 155: the traces taken again

`results/trace/` held the traces of step 104's code (2026-11-11). Fifty steps later the same
two runs (`results/trace/README.txt`: tcp-udp and cpp-matrix, fastest single-machine settings,
`--trace`) on the current code, greedy:

| | step 104's | now |
|---|---|---|
| cpp-matrix, traced | 49.26 t/s | 49.28 |
| tcp-udp, traced | 34.88 t/s | 35.05 |

Outputs identical to the stored ones. `compare-step104.txt` (span totals per verify step, old
against new): nothing moved by 1 ms but the host's wait for the staged block on cpp-matrix
(13.79 -> 12.52 ms per step); on tcp-udp the largest are under 0.8 ms. That is as expected:
the steps since were tools, records, the sampler and the server, and the greedy path was not
changed. `critpath.txt` is from the new traces.

**The first attempt was 14% and 10% slow** (42.57 and 31.41 t/s traced). The machine had been
restarted three hours before; the page cache held 288 of the model's 508 GB. The comparison
named it at once: `engram fetch` 1.18 -> 13.13 ms per verify step (its rows read from the disk),
and the same 12 ms as die 0's wait in `ffn.shared`; everything else level. After
`cat ~/llms/UD-Q8_K_XL/*.gguf > /dev/null` (2 min 42 s) the runs were as above. QUICKSTART and
step 53 say to do this after a reboot; I had not checked the uptime before measuring.

The two-machine traces (`results/trace/two-machines/`, step 113) were not taken again: the
second machine did not answer (`ssh: No route to host`).

## Step 156: the documents reorganized

Eight documents stood in the project's directory, and the README was the lab notebook: 5,680
lines, a front page only in its first 40. Reviewed with the person; decided: only README and
QUICKSTART stay there, the README becomes a front page, the rest moves to `docs/`, one
document per commit, and what is out of date is updated or removed.

- **The notebook is now this file, `docs/steps.md`** (moved with `git mv`, so `git log
  --follow` has its history). "README step N" stays as it is written in 166 code comments and
  204 results files; this file's header and the README say what it means.
- **The README is a front page:** what the project is, the status as of today (it had
  stopped at 2026-11-12: no sampling, no server), the list of documents, the docs-and-commits
  rule.
- **Removed from the old README:** the "Tools" list of commands (October's; QUICKSTART and
  REPRODUCE have the current ones) and "The original plan (items 0-8)" (superseded since
  step 8; `git show 2c8e6fe:ds-completion/README.md`).
- "What the model is", "Correctness ladder" and "Which checkpoint" stay in front of the
  steps.
- **QUICKSTART** (second commit): it said "Greedy" in its first lines and "Sampling is greedy
  only" under Limits, both wrong since step 149. Now: sampling named, a section "A server"
  (the command, what a request may carry, the limits), the results table at today's date with
  the fastest rows, the sampled row and the CPU rows (the sclk 2 milestones between them are
  in the overview), the server's limits.
- **PLAN** (third commit): 1,221 -> 501 lines. Removed: the plans that were carried out (the
  cost model of 2026-10-27, batched verification, expert placement, the adaptive cache, long
  context, prompt processing) and the first brainstorm with its sections 1-6, which started
  from the ggml GPU path removed in step 11. Kept: the items with their status, "Two
  machines", "Further optimization ideas". Steps cite the removed sections by name; PLAN's
  header says where their text is (`git show 64f5e05:ds-completion/PLAN.md`).
- **Moved to `docs/`, one commit each, every link and mention in the documents following**
  (code comments and results files keep the old names; the README lists them): PLAN.md ->
  `docs/plan.md`, OVERVIEW.md -> `docs/overview.md`, TIMING.md -> `docs/timing.md`,
  NUMERICS.md -> `docs/numerics.md`, REPRODUCE.md -> `docs/reproduce.md`, PROCESS.md ->
  `docs/process.md`. A link check over all the documents after each move: no broken link.

- **The overview and the timing page brought up to date** (a later commit). Overview: the
  scope names sampling and the three ways in; results and mechanism gain sampling and the
  server; section 6, three tables of a token's time at sclk 2 before the cache, is now today's
  step in one table with two sentences on where it started; "What is next" says that
  optimization is paused and what the server work leaves open; the code map has the ten files
  it lacked. Timing: sections "Sampling" and "A request through the server", the traces of
  step 155, and what a reboot costs. No new measurement: every number is a step's.

## Step 157: tool results in a conversation (for the pi harness)

The person wants the server to work with the pi coding harness (`~/projects/pi`, cloned, not
installed), reusing the Anthropic endpoint: first working in principle, then efficient. This
step is the reading of pi's client, the one thing it showed missing, and pi run against the
server (Node 26.13.1, installed by the person after the change).

**What pi sends** (`packages/ai/src/api/anthropic-messages.ts`), against the server:

| pi | the server before this step |
|---|---|
| `POST /v1/messages?beta=true`, always `stream: true`, any key | read |
| `system` as text blocks; tools with `cache_control`, `eager_input_streaming` | read, the extra fields ignored |
| reads `message_start`, the block events, `message_delta`; skips events it does not know (`ping`) | sent |
| aborts by closing the connection | cancelled (step 154) |
| earlier replies as `thinking`, `text`, `tool_use` blocks | **refused** |
| tool results as `tool_result` blocks in a user turn | **refused** |
| a thinking block with an empty signature goes back as a *text* block (unless `allowEmptySignature`) | **the signature was empty** |
| images, if the model is declared to take them | refused: declare it text only |

**The change** (`server/ds_server.py`): a user turn may hold `text` and `tool_result` blocks, an
assistant turn `text`, `thinking` and `tool_use`; they become the messages `encoding.py`
already renders (`content_blocks`, `reasoning_content`, `tool_calls`). `is_error` is not passed
on. A thinking block's signature is the fixed word `ds-completion`, so that any client sends
reasoning back as reasoning.

**What `encoding.py` does with a conversation** matters for the next step: with tools in the
request it keeps the reasoning of every earlier reply, so a loop's next prompt is the last
prompt, the reply as the model wrote it, and the new turn. The test checks it to the
character, for a reply with reasoning and a tool call sent back as blocks: the tool call
rendered from JSON is the text the model wrote. (For other argument values the two may
differ, so a kept prefix should be compared by tokens.)

**Test** (`server/test_server.py`, fake engine, 28 -> 35 checks; `results/server/test_server.txt`):
the signature; a tool loop's second request (the prefix, the rendered result, answered); the
same without thinking (the call in the prompt, the reasoning not); refused: an image in a tool
result, a `tool_use` block from the user, `redacted_thinking`.

**pi against the server** (`results/server/pi.txt`; pi at f0f9478a2 run from its sources,
`npm install --ignore-scripts`, `npm run build`). pi's side is one file, `server/pi-models.json`,
copied to `<agent dir>/models.json`: `api: "anthropic-messages"`, the server's address without
`/v1`, `compat.forceAdaptiveThinking` so that pi sends an effort and not a token budget, its
thinking levels mapped onto the five efforts, text only, `contextWindow` 65,536 as `--max-ctx`.
First with the fake engine (pi ran the canned `read` call and sent the result), then the model,
fastest single-machine settings, pi's print mode at `--thinking medium`:

| task | requests | wall | of it prompts | result |
|---|---|---|---|---|
| "What does notes.txt say?" | 2 | 47 s | 43.6 s | one `bash` call, the file's line quoted |
| write `primes.py`, run it, change it to print the count, run it again | 3 | 71 s | 57.5 s | `write` + `bash`, `edit` + `bash` (two calls in a reply, both times), "Count: 17", the file correct |

- pi sends 4 tools (`read`, `bash`, `edit`, `write`) and a system prompt: ~1,500 tokens before
  the first word of the task.
- Every prompt started with the last request's prompt and the reply as the model wrote it
  (3 of 3 pairs, from the dumps), tool calls rendered back from JSON included.
- The model wrote no reasoning in any of the 5 replies at effort medium (`</think>` at once);
  pi then sends no thinking block, and the prompt is the same.
- **101 of the 118 seconds were prompts** (8,952 tokens, 54-110 t/s; replies: 721 tokens in
  14 s, 40-60 t/s), because every request is processed from its first token. Of the last
  request's 2,312 prompt tokens, 2,186 were the request before it and its reply.
- `pi -p` waits for its standard input to end: `< /dev/null`, or it hangs before any request.

**Next:** a context kept between the requests of a conversation; then a reply streamed as it
is generated (pi shows nothing until a reply is complete).

## Step 158: a context kept between requests

Step 157's two pi tasks spent 101 of 118 seconds on prompts, and each request's prompt was the
last one, its reply, and a new turn. The engine ran every request from an empty context.

**The change** (`apps/ds_completion.cpp`, the request loop; `Runtime::tokens()`): after a
request the context is left as it is: its prompt and the reply's tokens that were run. If the
next prompt's tokens start with all of them and have more, only the others are run; any other
prompt starts on the empty context as before (`rewind()` to the mark at 0). The comparison is
of token ids, so a request's reply is the one it gets on an empty context: the state at a
position does not depend on how the tokens before it were split into forwards (prompt chunks,
verify steps, single tokens), which the gates of prompt processing and of speculative decoding
already rest on. The protocol (`docs/requests.md`): `kept=N` in the `prompt` and `end` lines;
`keep=0` in a request forces the empty context, for the test. No new saved point in the
runtime: this is all or nothing.

**The gate** (`results/requests/requests_test.py`, 25 -> 37 checks, both loops;
`requests_test.txt`, `requests_test-plain.txt`). The earlier 25 pass unchanged (replies equal
single runs' stored hashes). New: five conversations, each a request, then its prompt + reply +
a new turn, then the same again with `keep=0`. The treatment is asserted apart from the result:
`kept` must be above 0 in the one and 0 in the other, and equal to what the context held.

| conversation | prompt tokens | kept | prompt time | with `keep=0` | replies |
|---|---|---|---|---|---|
| a short chat, greedy | 27 | 18 | 0.20 s | 0.27 s | equal |
| the same, sampled (temp 1, top-p 0.95, seed 1) | 27 | 18 | 0.13 s | 0.27 s | equal |
| a reply with reasoning, cut by `n` | 212 | 204 | 0.13 s | 1.63 s | equal |
| a 3,000-token prompt, 1,000 more | 4,046 | 3,037 | 10.08 s | 39.92 s | equal |
| a 300-token reply, sampled | 335 | 324 | 0.29 s | 2.60 s | equal |

(Times of the speculative run; the plain loop's: 9.99 and 39.41 s for the long one.) Also: the same request again
(kept 0: the context holds its reply; the same reply), and a prompt cancelled between its
chunks and sent again (kept 512 of 3,008: it goes on from the chunks that ran; the reply of
the empty context). In all five conversations the reply's text, tokenized again as a part of
the next prompt, gave the tokens the model had written.

**The server** reports `kept` as the usage's `cache_read_input_tokens` and the other prompt
tokens as `input_tokens`, as the API counts a cached prefix; its log line says `(N kept)`
(`server/test_server.py`, 36 checks).

**pi again** (`results/server/pi-kept.txt`; step 157's two tasks, the same commands):

| | step 157 | step 158 |
|---|---|---|
| task 1 (2 requests) | 47 s | 33.1 s |
| task 2 (3 requests) | 71 s | 30.1 s |
| prompts, all 5 requests | 101.1 s | 46.3 s |
| replies | 14.3 s | 14.4 s |

The three follow-on requests kept 1,565, 1,818 and 2,186 tokens and ran 96, 116 and 126 in
1.1-1.3 s each (step 157: 15-25 s). The five raw replies are step 157's, character for
character.

**What is left:** 42.7 of the 46.3 prompt seconds are the two first requests: pi's system
prompt and tools, ~1,500 tokens, the same in both tasks up to character 6,216 of ~6,300. A new
conversation shares that but not the whole context, so it runs whole. Keeping it needs a
second saved point in the runtime (`mark()` has one, used for the empty context) and a rule
for where to put it. Also seen: the engine's first request after its load took 28.8 s for
1,505 tokens against 13.9 s for the next first request of 1,540.

**Next:** a saved point at the end of what two conversations share; a reply streamed as it is
generated.

## Step 159: the pi setup as a document

The person wants to repeat the pi setup by hand on the second machine. `docs/pi.md`: the
engine and server (with what QUICKSTART does not say for this use: the model's `encoding.py`,
`--host 0.0.0.0` for a client on another machine), Node and pi from its sources at the tested
commit, `models.json` field by field, the commands, what to expect (no text until a reply is
complete, ~15 s before a conversation's first reply, a second for the later ones, compaction
at ~49,000 tokens), a table of failures seen in steps 157-158 with their causes, and what was
not tested (only print mode on two small tasks was run). No code changed, nothing measured;
the statements about pi (the settings file, compaction's threshold, Escape) are from pi's own
documents at f0f9478a2.

## Step 160: a saved point for what conversations share

After step 158, 43 of the 46 prompt seconds of pi's two tasks were the first request of each:
the system prompt and tools, ~1,500 tokens, the same in both. A new conversation does not go
on from the context, so it ran whole.

**The runtime** (`hip/rt.h`): `mark(slot)` / `rewind(slot)`, two saved points where there was
one, each with its own copies of the window rings, the compressors' partial groups and the
draft's rings. Slot 0 is what it was (the empty context in `--requests`, the turn's start in
`-i --think`). A point is only the state *at* a position: the compressed caches before it are
not copied, so a point is good only while the positions before it hold its tokens. The
two-machine messages MARK and REWIND carry the slot (the protocol's version 2 -> 3: both
machines need this build).

**The rule** (`apps/ds_completion.cpp`, the request loop), in the order tried for a prompt:

1. it starts with all of the context and has more: it goes on from there (step 158);
2. it starts with the point's tokens: back to the point, the rest runs;
3. else the empty context. If its first 64 tokens or more are the context's, the prompt runs
   up to where the two part, the point is saved there, and the rest runs.

A prompt that does not start with all of the point's tokens ends the point before anything
else: it will run over the positions before it. The point never moves otherwise. So it is set
by the second of two conversations and used from the third on. `saved=N` in the `end` line
says where it is.

**The gate** (`results/requests/requests_test.py`, 37 -> 46 checks, both loops). Conversations
with one system prompt of ~1,500 tokens, each compared with the same request on an empty
context (`keep=0`), `kept` and `saved` asserted apart from the replies:

| | kept | prompt time | with `keep=0` | replies |
|---|---|---|---|---|
| the first conversation | 0 | 14.3 s | | |
| the second (sets the point at 1,518) | 0 | 14.5 s | | |
| a third | 1,518 of 1,525 | 0.14 s | 14.44 s | equal |
| a fourth, a 45-token reply | 1,518 of 1,540 | 0.31 s | 14.60 s | equal |
| the same, sampled | 1,518 of 1,540 | 0.29 s | 14.61 s | equal |
| the second one again | 1,518 of 1,526 | 0.15 s | 14.44 s | equal |

Also: a conversation's next turn goes on from the context, not from the point (kept 1,527); an
unrelated prompt gives its single run's stored reply and ends the point; the next three
conversations keep 0, 0 and 1,518 (the point set again by the second); a system prompt that
shares half with the point's ends it and gets a point at the shared part (755), which the next
two conversations use. The 37 earlier checks pass unchanged.

- **The first version of the test failed 5 checks, all of them the test's.** Its users' turns
  were "Name a color." / "Name a fruit.", so the two prompts parted two tokens into the user's
  turn and the point was at 1,520; the differently worded fourth conversation ended it and
  set one at 1,518. Every reply was equal to its control throughout. The rule was left as it
  is (it corrects itself at the cost of one prompt run whole); the test's turns now start with
  different words, and `docs/requests.md` says it.

**pi** (`results/server/pi-saved.txt`): step 157's two tasks and a third, each a new
conversation.

| | step 157 | step 158 | step 160 |
|---|---|---|---|
| task 1 (2 requests; the server's first) | 47 s | 33.1 s | 32.9 s |
| task 2 (3 requests) | 71 s | 30.1 s | 30.5 s |
| task 3 (3 requests) | | | 7.6 s |

Task 2's first request ran whole and set the point at 1,497 tokens; task 3's first request
kept them and ran 18 tokens in 0.3 s (task 2's: 14.1 s). So the first two conversations after
the server's start cost what they did, and those after them start at once.

**Not tested:** two machines (the slot in MARK / REWIND; the second machine was not
reachable). The second point's device memory was not measured.

**Next:** a reply streamed as it is generated.

## Step 161: a reply streamed as it is generated

A stream got pings and then the whole reply at its end (step 153): a tool call can only be
parsed from a complete reply, and the server parsed everything at once. With pi a person
watches the reply, and a long reasoning was minutes of nothing.

**The change** (`server/ds_server.py`, class `Live`). The model writes reasoning, `</think>`,
text, and perhaps a tool block that starts with two line ends and `<｜DSML｜ calls`. `Live` is
fed the engine's bytes token by token and returns events: the reasoning as `thinking_delta`,
the text as `text_delta`. What could still become `</think>` or the tool block's start is held
back until the next bytes decide (in practice the two line ends). From the tool block on
nothing is sent; at the end the whole reply is parsed as before (`parse_reply`, the model's
`encoding.py`) and the tool calls go out as blocks. If the block did not parse, or the reply
was cut inside it, its characters are sent as text, which is what the plain message has.

- `message_start` is sent when the engine takes the request (the `prompt` line), with the
  prompt's token counts; pings fill the silences as before.
- The engine's thread puts what it reads on a queue and the request's thread sends it, so
  one thread writes to a connection.
- The invariant: the thinking and text a stream carried are the message's blocks. `Live`
  checks it at the end of every reply and the log says if it ever fails.

**Tests.** `server/test_server.py` (38 checks): the stream of a slow canned reply
(`message_start`, pings, three blocks, the thinking and text in pieces, the tool call whole),
and `Live` alone over 180 cases: every canned reply and five odd ones (text ending in line
ends, `\n\n<b>`, a start of `</think>` inside reasoning, an empty reply, a reply cut inside a
tool block), in both modes, in pieces of 1, 2, 3 and 7 bytes and whole. The blocks rebuilt
from the events equal `parse_reply`'s in all of them.

**With the model** (`results/server/stream_check.py` -> `stream.txt`): three requests, each as
a stream and then plain (one seed: one reply).

| | tokens | the first piece | the last | `message_stop` | rebuilt = plain |
|---|---|---|---|---|---|
| reasoning and text | 205 | 1.25 s (thinking), 3.23 s (text) | 5.55 s | 5.67 s | yes |
| text and a tool call | 50 | 3.26 s (text) | 3.71 s; the call at 4.35 s | 4.35 s | yes |
| no reasoning | 38 | 0.21 s | 1.81 s | 1.86 s | yes |

- **The first version sent `message_stop` a second late** (6.50 s where the last piece came at
  5.48): the sending loop waited out its one-second timeout after the engine's thread had
  ended. The thread now puts an end mark on the queue. Seen only because the check prints
  the events' times.
- The stream of a pair took longer than the plain request (5.67 against 4.16 s). The engine's
  own generation was slower in the first of each pair (46.4 / 43.5 / 23.2 t/s) than in the
  second (55.5 / 49.4 / 29.1), and the order was not swapped: this is not a measure of what
  streaming costs, and none was taken.

**pi** (`results/server/pi-stream.txt`): step 160's three tasks with `--mode json`, which
prints pi's own events: task 2 had 113 `text_delta` updates and 4 tool calls, each whole. The
tasks' results are right, the replies those of step 160 where the prompts are (the dates of an
`ls -la` differ in three). Only print mode again: the interactive interface was not driven.

**Left open:** a tool call in pieces (the model writes its arguments as tagged text, not JSON:
it would need a second, incremental parser); the OpenAI endpoint; forced tool use.

## Step 162: the server's observability, as a plan

pi works well against the server (the person, 2026-11-19). Before
it runs for long: what would we need to see? Two things were asked for: a metrics page over
HTTP in the Prometheus format, and logs detailed enough to debug the kept context and the
saved point. `server/ds_server.py` and the `--requests` loop of `apps/ds_completion.cpp` were
read for it. No code changed, nothing measured.

**Found:**

- The server already has most of a metrics page's numbers: per request the prompt's tokens,
  the kept ones, both times, the wait for the engine, the stop reason, a reply that did not
  parse, a stream that differs from its message.
- The engine computes the whole choice of context (how much the prompt shares with the context
  and with the saved point, and which of three ways it takes) and reports `kept=N`. Where a
  prompt parts from the context is printed nowhere.
- The server does not read the `saved` field of the engine's `end` line.
- `GET /health` answers ok whether the engine's process lives or not.
- `--dump` leaves out the cancelled, failed and refused requests.
- The time to a reply's first token is not taken.
- `--record` is refused with `--requests`: the record's counters are not there for a request.
- Both tests read the protocol's lines as key=value pairs, so new fields in `prompt` and `end`
  do not break them.

**Planned** (`docs/plan.md`, item 33, "Observability of the server"), four steps, one commit
each: (1) the engine's choice of context in the `prompt` line and on stderr, with the tokens
around the place where a prompt parts from the context; (2) `GET /metrics`, counters and
gauges written by hand, and `/health` looking at the engine; (3) a log of requests as JSON
lines, the time of day on the log's lines, dumps for requests that did not complete; (4) the
speculative loop, the routed experts, bytes read from storage and the GPU clock in the `end`
line, for a second set of metrics.

No histograms: nothing collects the metrics yet (the person will set a collector up), and one
request runs at a time. The plan is to be reviewed by the person before any of it is built.

## Step 163: a trial build against upstream llama.cpp

The setup asks for llama.cpp at a PR's commit, fetched by its hash (step 95,
`docs/llama-cpp-upstream.md`). The person asked what would make the setup shorter, for pi on
one machine above all, and whether upstream would do now.

**Upstream is as it was for these files.** At master `e626db7ca` (2026-11-20) ggml's type 43
is still plain fp8 (`F8_E4M3`) and the PR's MXFP8 is not there: upstream's own programs still
misread the Engram table.

**But we need little from the fork.** Every ggml function our code calls is in upstream. Three
places depend on type 43 being MXFP8: the type's name in `src/model.cpp`, the GPU runtime's
fetch of the Engram rows (ggml's `to_float` and row size), and the CPU-only path's
`ggml_get_rows` on the table.

**The trial** (`results/dist/trunk-trial.patch`; a copy of the sources outside the repository,
whose code is unchanged): the type checked as the number 43, and the rows decoded by 20 lines
of our own in the GPU runtime (33 bytes per 32 values: one e8m0 scale, 32 e4m3 codes). Built
against upstream `e626db7ca`:

| check | result |
|---|---|
| `make`, `make HIP=1` (`ds-completion`, `ds-inspect`, `fp8pack`) | no errors |
| the 8 held-out prompts, the held-out command | every output the stored one's bytes (`results/dist/trunk-trial.txt`) |
| `fp8pack` | `dense-fp8.gguf` byte-identical, 18.8 s |

The machine had been restarted (the page cache held 1 GB): the model files were read through
first, 3 min 13 s. The speeds in the results file are single runs and are not a measurement.

**Not covered:** the CPU-only path (it would read the rows as plain fp8 on upstream, without
an error, until it uses the same decoder); the gates against the reference; the other programs;
a check at load of the tensor's size in the file; two machines.

**Decided:** documented only (the person). The pin stays. What a move would take is in
`docs/llama-cpp-upstream.md`, "A trial against upstream": the decoder on both paths with the
size check (the code then builds against the pin and upstream alike), then the gates against
upstream and the documents naming a tested upstream commit.

Also looked at for a shorter pi setup, not done: a `scripts/serve.sh` like `scripts/chat.sh`
(the server's eight-line command as one); a command that fetches only the model's `encoding/`
directory (the default path is inside the 510 GB base download, which pi does not need); pi's
defaults in its `settings.json`.

## Step 164: the engine says how it chose the context

Plan item 33, its first step. The engine computed its whole choice of where a request starts
(step 158: on from the context; step 160: from the saved point; else empty) and reported one
number, `kept=N`. A prompt that did not go on from the context left no trace of why.

**In the protocol.** The `prompt` line has three more fields: `ctx` (the tokens the context
held), `common` (how many of them the prompt starts with), `how` (`continue`, `saved`,
`empty`). The server and both tests read the line's fields by name, so nothing else changes.

**On stderr**, one line per accepted request, and a second one when the prompt and the
context part before either ends. From the test, the second and third conversations with one
system prompt:

    # context: held 1527 tokens, the prompt (1526 tokens) starts with 1518 of them: it starts on the empty context; a point is saved at 1518
    # context: they part at token 1518: the context has 10232 "Color", the prompt 40 "F"; before it " jumps over the lazy dog. <｜User｜>", then the context "Color: name one.<｜Assistant｜></think>Brown", the prompt "Fruit: name one.<｜Assistant｜></think>"
    # context: held 1528 tokens, the prompt (1525 tokens) starts with 1518 of them: it returns to the saved point (1518 kept)
    # context: they part at token 1518: the context has 40 "F", the prompt 31060 "City"; before it " jumps over the lazy dog. <｜User｜>", then the context "Fruit: name one.<｜Assistant｜></think>", the prompt "City: name one.<｜Assistant｜></think>"

The second line has the index of the first token that differs, its id and text on each side,
the 8 tokens before it and 8 from it on each side. The first line also says when a saved point
ends, and why a prompt starts empty where there is a reason to give (`keep=0`; the prompt is
the context itself). `docs/requests.md`, "What the engine says about its choice".

The choice itself is the code of step 160 in another order: it is made first, reported, and
then the runtime is rewound (the report reads the runtime's own token list).

**Checked** (`results/requests/requests_test.py`, 46 -> 59 checks, with `--spec` and without):
the new fields on the cases the test already had (a turn that goes on: `how=continue`,
`ctx` = `common` = the tokens the context held; the same with `keep=0`: `how=empty` and the
whole prompt inside the context; the second conversation: `common` is where the point is
saved; the later ones: `how=saved`), and the stderr lines: 61 first lines for 61 accepted
requests (7 `continue`, 8 `saved`, 46 `empty`), each with its prompt line's choice in words,
and 37 second lines, the token index of each its request's `common`. Every reply is still the
single run's or the empty context's, as before. `server/test_server.py`: 38 checks, unchanged.

**Not done:** the server does not read the new fields yet (the metrics page and the log of
requests, the plan's steps 2 and 3). Not run: pi, two machines. No conversation was seen
whose next turn failed to go on, so the line has not yet explained a real miss.

## Step 165: a metrics page

Plan item 33, its second step. The server's numbers were in its log, a line per request;
nothing could be read from outside while it ran, and `GET /health` said ok whether the engine
lived or not.

**`GET /metrics`**: 17 metrics (25 series) in the Prometheus text format, written by hand: the
server still uses only the standard library. Counters: requests by outcome (`ok`, `cancelled`,
`bad_request`, `engine_error`), completed requests by stop reason, prompt tokens run and kept,
generated tokens, the engine's seconds on prompts and on replies, the wait for the engine, the
time to the first token, the engine's choice of context (step 164's `how`), replies that did
not parse, streams that differed. Gauges: the engine up, busy, requests waiting, the saved
point, the load's time, the start's time. The table and the ratios to take: `docs/server.md`,
"Metrics".

- **No histograms** (the person, 2026-11-19): nothing collects the page yet, and one request
  runs at a time. A speed is a ratio of two counters.
- **Tokens and seconds are counted for completed requests only.** A cancelled prompt's
  `prompt_tokens` are not the tokens that ran, so counting them would spoil every ratio; a
  cancelled or failed request adds to `ds_requests_total` (and, if the engine took it, to
  `ds_context_total`).
- **The page does not take the engine's lock**: it answers while a request runs.
- Every series is there from the start, at 0.

**`GET /health`** is 200 while the engine's process lives and 503 with its exit code when it
is gone.

**Not there:** `ds_context_tokens`, which the plan listed. After a cancelled request the
server cannot tell the context's size from what the engine says, and an estimate that is
sometimes wrong is worse than none; it comes with step 4, when the `end` line gets more
fields. `ds_engine_load_seconds` was added.

**Checked without the model** (`server/test_server.py`, 38 -> 48 checks; `fake_engine.py` now
writes `how` and `saved` and can exit in place of a reply):

- the page before any request: the format, every counter at 0, the engine up;
- while one request runs and another waits: busy 1, waiting 1, answered at once;
- after a request that kept 300 tokens and left a saved point at 280: both on the page;
- the totals against the test's own count of what it sent: 11 answered, 11 refused, 2 clients
  that left; stop reasons 6 / 3 / 2; one reply that did not parse; the fake engine's seconds
  (0.5 and 0.1 a request) times the answered ones;
- the engine gone: the request is a 500, `ds_engine_up` 0, one `engine_error`, `/health` 503
  with exit code 3.

My first expected count of tool calls in that test was wrong (4; the canned replies have 3,
the fourth is the broken one): the test failed on its own expectation, not on the server.

**With the model** (`results/server/metrics_check.py` -> `metrics.txt`): four requests with one
1,500-token system prompt and one refused.

| | on the page | from the usages |
|---|---|---|
| requests | `ok` 4, `bad_request` 1 | 4 answered, 1 refused |
| prompt tokens run | 3065 | 1525 + 1526 + 7 + 7 |
| prompt tokens kept | 3045 | 0 + 0 + 1518 + 1527 |
| the choice of context | `empty` 2, `saved` 1, `continue` 1 | the engine's four `# context:` lines |
| the saved point | 1518 | the second request's line: "a point is saved at 1518" |
| prompt seconds | 39.6 | the log's 25.1 + 14.2 + 0.2 + 0.1 |

**The documents' commands corrected:** `server/ds_server.py`, `server/test_server.py` and
`results/requests/requests_test.py` are not executable in the repository (mode 644), and
QUICKSTART, `docs/pi.md`, `docs/server.md` and `docs/reproduce.md` wrote them as commands: as
written they failed with "Permission denied" (found when this step's check started the server
that way). The documents and the three files' own usage lines now say `python3 <file> ...`
(the person: the documents rather than the files' modes). Not looked at: the other scripts
with mode 644 that a document may write as a command (five in `scripts/`, the ones in `ref/`
and under `results/`).

**Not done:** no collector is set up (the person's). The numbers are per server process: they
start at 0 with every start. Two machines: the back has no page.

## Step 166: a log of requests

Plan item 33, its third step. The server said what it did in lines for a person to read, on
stderr, without the time; `--dump` kept only the requests that completed, which are the ones
least in need of a second look.

**`--log FILE`**: one JSON object per request to `POST /v1/messages`, on one line, appended
when the request ends, however it ends. 30 keys, the same in every line, `null` where the
request did not get that far: the arrival's time, the request's number and message id, the
outcome and the error's text, what was asked (stream, mode, messages, tools, the sampler),
where the engine started (step 164's `how`, `ctx`, `common`), the tokens (prompt, kept,
saved point, generated), the seconds (prompt, generation, the wait for the engine, to the
first token, the total), the stop reason, the blocks, the note of a reply that did not parse,
whether the client left, whether a stream differed. The table: `docs/server.md`, "The log".

**`--dump DIR`** now writes a file for every request, with its outcome: a cancelled one has
the prompt and the reply so far, a refused one the request and the error, a body that is not
JSON its text.

**The server's stderr lines start with the date and time.** The engine's own lines do not.

**In the code** the handler has one way out, `done(outcome, error)`, which counts the request
for `/metrics`, writes the log line and the dump; step 165's four scattered counts are gone.
A request gets its number when it arrives, not after it is found valid, so the refused ones
have a number and a message id too. The line of a plain request is written before its reply
is sent: a client that has its reply finds the line there.

**Checked without the model** (`server/test_server.py`, 48 -> 58 checks): 25 lines for the 23
requests the test sent and the 2 clients that left, numbered 1 to 25, every line with the same
keys; by outcome what `/metrics` counted; the answered ones' tokens add up to `/metrics`'
totals; the request that kept 300 tokens (`how=continue`, `saved` 280); the slow stream's
first token after 2.5 s; the two cancelled ones; the refused ones' errors; the times in order;
25 dump files, one per line; the stderr lines' dates. Two of the test's own expectations were
wrong when first run (I took "no prompt tokens" for "never reached the engine", but a request
the engine refuses has none either): the test was corrected, the server was right.

**With the model** (`results/server/log_check.py` -> `log.txt`): step 165's four requests, one
refused, a stream with reasoning whose client leaves after 3 s, and one more.

| request | outcome | how | ctx | common | kept | saved | prompt s | wait s |
|---|---|---|---|---|---|---|---|---|
| 1 a conversation | ok | empty | 0 | 0 | 0 | 0 | 24.9 | 0.01 |
| 2 another, the same system prompt | ok | empty | 1527 | 1518 | 0 | 1518 | 14.2 | 0.01 |
| 3 a third | ok | saved | 1528 | 1518 | 1518 | 1518 | 0.15 | 0.01 |
| 4 its next turn | ok | continue | 1527 | 1527 | 1527 | 1518 | 0.15 | 0.01 |
| 5 no messages | bad_request | | | | | | | |
| 6 a stream with reasoning, the client leaves | cancelled | empty | 1536 | 2 | 0 | 0 | 4.1 | 0.01 |
| 7 a conversation as the first | ok | empty | 512 | 2 | 0 | 0 | 14.3 | 1.1 |

**What the first run showed, unasked.** Request 6 has the same system prompt as the others
and shares 2 tokens with them. The engine's line says why:

    # context: they part at token 2: the context has 3476 "You", the prompt 77666 "Reason"; before it "<｜begin▁of▁sentence｜><｜System｜>", then the context "You answer in one short line. Background", the prompt "Reasoning Effort: 75 ("

With reasoning, `encoding.py` writes the effort line at the start of the system turn, before
the system prompt. So a conversation with reasoning and one without part at token 2: the saved
point ended (`saved` 0), and request 7, a conversation like the first three, ran its 1,525
tokens again (14.3 s where the point gave 0.15). For pi this means: a change of `--thinking`
between off and a level costs one whole prompt, twice (once to end the point, once more before
a new one is set). Two efforts would part a few tokens later by the same line; that was not
run. `docs/pi.md` says it now. Nothing is changed: the format is the model's.

Also in the table: request 7 waited 1.1 s for the engine (the server looks for a client that
left once a second, then the engine stops at its next prompt chunk), and after the cancelled
prompt the context held 512 tokens, one chunk.

**Not done:** the engine's lines have no time and no request number (the number would be a
new field of the protocol; the plan's "Not decided"). The log is one file that grows: no
rotation. Not run: pi, two machines.

## Step 167: a script that starts the server with every log

The person installed pi system-wide (`~/.local/bin/pi`, 1.5.2) and will use it against the
server for real work; the logs of that use are to show what needs changing. Until now the
server was started by an eight-line command, and nothing was kept unless `--log` and `--dump`
were added by hand.

**`scripts/serve.sh`** starts `server/ds_server.py` with the fastest single-machine settings
(those of `scripts/chat.sh`, with `--cache-wait`) and writes a new directory per start,
`~/ds-serve-logs/<date>-<time>/` (`DS_LOGS` for another place):

| file | what |
|---|---|
| `info.txt` | the commit, the whole command, each GPU's clock, the page cache's size, pi's version and `models.json` |
| `server.log` | the server's and the engine's lines, also shown on the terminal |
| `requests.jsonl` | `--log` (step 166) |
| `dump/` | `--dump`: each request's body, prompt, raw reply, message |
| `metrics.prom` | `GET /metrics`, taken again every 60 s: what is left after a stop is at most a minute old |

The directory is outside the repository: its files hold the prompts and the replies.

- **`--max-ctx` is 262,144** (`MAX_CTX` for another). pi compacts a conversation by the
  `contextWindow` of its own `models.json`, and a prompt past the engine's limit is refused: so
  the script reads that number (of the provider whose `baseUrl` ends with the port) and warns
  when it is larger than the engine's.
- It warns when the page cache holds less than the model (after a reboot: step 155) and when
  a GPU's clock is on auto (step 116).
- More options of the server after the script's name (`--seed 3`, `--host 0.0.0.0`); `PORT`.

**Tried** (`results/server/serve.txt`): started, `listening 8080` after about a minute, one
request answered, the five files there, `metrics.prom` after a minute, and on SIGINT to its
process group (what Ctrl-C sends) the server and the engine stopped with exit code 0 and
nothing was left running. Twice: with `--max-ctx 1000000`, then with 262,144. The warning: a
start with `MAX_CTX=65536` against a `contextWindow` of 262,144, stopped after 2 s.

**The context's size, and why 262,144.** The script's first version took `--max-ctx` from
pi's `models.json`, where the person had `contextWindow` 1,000,000 (the repository's
`server/pi-models.json`: 65,536). The trial showed what that takes from the home die (step 60:
6.4 KB per position):

| `--max-ctx` | sequence state on GPU 0 | expert slots on GPU 0 | experts on the four GPUs |
|---|---|---|---|
| 65,536 (the engine's default) | 0.50 GB | 802 | 6,097 |
| 262,144 | 1.76 GB | 734 | 6,029 |
| 1,000,000 | 6.50 GB | 480 | 5,775 |

The person chose 262,144 as the script's default and set the same in pi's `models.json`. What
any of the three costs in speed was not measured.

**Not done:** nothing rotates or removes the directories. pi itself was not run here. The
documents' section on installing pi still describes a build from its sources (step 159); how
the system-wide one was installed is not recorded.

## Step 168: the Engram table decoded by our own code, and upstream llama.cpp

**The question.** Step 163 found that one tensor ties us to the llama.cpp PR's commit: the
Engram table, type 43, MXFP8 in the PR and in our files, plain fp8 upstream. It left two steps:
our own decoder on both paths with a check at load, then the gates against upstream. Predicted:
the GPU runtime gives the same bytes; the CPU path may move, since it runs ggml's CPU kernels
and upstream has a month of changes to them.

**First, the build before the change** (9a57d22, the pin; the machine had been restarted, the
model files read through first; sclk 6): the held-out matrix of step 138 again. 16 of 16
outputs the stored ones, the mean of the 8 prompts 44.78 t/s (step 138: 44.70).

**The change** (five files):

- `src/model.h`, `src/model.cpp`: `mxfp8_to_float` (a block is 33 bytes: one e8m0 scale, 32 e4m3
  codes; value = e4m3(code) x 2^(scale - 127), a table of the 256 codes) and `mxfp8_row_bytes`.
  The tensor's type is asked for as the number 43 (`kEngramGgmlType`), not as a name only the
  PR has.
- A check at load: the tensor's place in its shard, up to the next tensor or the file's end,
  must hold 33 bytes per 32 values. The number 43 does not say which format it is; the size does.
- `hip/rt.cpp`, `fetch_engram_rows`: our decoder and row size in place of the type's `to_float`
  and `nb[1]`.
- `src/forward.cpp`, `Engine::engram`: the rows are gathered and decoded on the host into the
  chunk's plan and enter the graph as an input tensor, in place of `ggml_get_rows` on the table.
- `apps/ds_inspect.cpp`: the table's size from the layout.

**Measured** (`results/dist/trunk.txt`). Three builds: before the change on the pin ("old"),
the change on the pin, the change on upstream `e626db7ca` (every program of `make` and
`make HIP=1`; the only new warnings are two deprecations in `ref/llama_logits.cpp`).

| check | the change, pin | the change, upstream |
|---|---|---|
| per-layer gate, `hello-fp32`, CPU path | 201 rows, 0 differ from old | 0 differ |
| per-layer gate, GPU runtime | 0 differ | 0 differ |
| end-to-end logits (5 steps), both paths | the same bytes as old | the same bytes |
| held-out, 8 prompts x 2 | 16 of 16 the stored outputs | 16 of 16 |
| `fp8pack` | | the same bytes as `dense-fp8.gguf`, 19.1 s |

The prediction was half wrong: the CPU path did not move either. On this gate, at least: it is
5 steps of a 10-token prompt, and the longer golden sets were not run against upstream.

**Speed** is as step 138's on both builds, within about 2%, with one exception that was looked
at: cpp-matrix on the pin build gave 52.60 and 52.78 t/s (-3.4%), while the upstream build,
with the same change, gave 55.28. Three more runs of the pin binary right after: 54.87, 55.03,
54.99. The slow pair belongs to that session, not to the change; what caused it was not found.

**Decision.** QUICKSTART names upstream `e626db7ca` for a new setup. The PR's commit stays in
the documents for what still needs it: llama.cpp's own reading of these files (`llama-cli` as
the CPU baseline, `bin/llama-logits`), which upstream gets wrong with no error. This machine's
build stays on the pin, and every earlier result was made with it.

**Not done:** the longer golden sets against upstream; a file that fails the size check (it
was only seen to pass on the real one); two machines and `--requests` with the upstream build;
`llama-logits` does not refuse to run when built against upstream. A serving-only build would
need only the tokenizer and the GGUF reader of llama.cpp (the ggml graphs are the CPU path's);
not tried.

## Step 169: which code is the product

**The question.** The project began as an experiment and now serves requests. The code that
does so stands among what was built to get there: a second implementation on the CPU, tests
against the reference, benchmarks, analysis scripts. All of it is kept. Can a line be drawn
between the product and the rest, in the documents first, without moving a file?

**How it was read:** the Makefile (what each program is built from), the includes, and which
llama.cpp functions each source file calls. Not from a link map.

**The line.**

- **The product** is what runs under `scripts/serve.sh`: `bin-hip/ds-completion --rt`, the
  server, and `fp8pack`. About 10,000 lines: `hip/` (6,700), the program (1,300), the loader,
  the CPU expert kernels, the sampler. On this path no ggml graph is built or computed. From
  llama.cpp it calls the tokenizer, the `gguf_*` reader, tensor metadata (`ggml_nbytes` and
  the like) and two conversions at load.
- **What checks it:** `src/forward.cpp` (the model as ggml graphs on the CPU), `tests/`,
  `ref/`, the server's test with its fake engine.
- **Tools:** `bench/`, most of `scripts/`, `ds-inspect`, `results/`.

**Where the line does not hold yet** (four places):

1. `hip/rt.h` includes `src/forward.h`, for `engram_rows` (the Engram hash) and `Taps`. A tap
   is a layer's named intermediate copied out for `ds-test`; in serving the pointer is null and
   every `tap()` returns on its first line. The hook belongs in the layer code; only the
   type's definition stands in the wrong header.
2. `src/fakequant.cpp` holds the runtime's host functions and the reference path's graph ops.
3. `ds-completion` without `--rt` is the CPU reference path, so the product's binary links
   `forward.cpp` and ggml's CPU backend.
4. `make` builds all 9 programs (20 with `HIP=1`) as one target.

**Written:** a section in `README.md`; `docs/overview.md`'s code map in three parts, the same
rows as before, with the rule and the four places; item 34 in `docs/plan.md` with three small
steps (this map; Makefile targets; the two names out of `forward.h`) and what is deferred.

**Nothing measured, no code changed.** Deferred by the person until the three steps are done:
whether the CPU-only mode is part of the product, and where `ds-test` belongs.

## Step 170: `make product`, `make tests`, `make tools`

**The question.** Step 169's map says which programs are the product, which check it and which
are tools; `make` built all of them as one target. Can the build say the same, with `make`
itself unchanged?

**The change** (the Makefile only): three lists and a target for each.

| target | programs | more with `HIP=1` |
|---|---|---|
| `make product` | `ds-completion`, `fp8pack` | |
| `make tests` | `ds-test`, `test-fakequant`, `test-sampler`, `llama-logits` | `test-topk` |
| `make tools` | `ds-inspect`, `bench-cpu-moe`, `bench-fp4-decode` | the ten GPU benchmarks |

`all` is the three together.

**Checked** (`results/dist/make-groups.txt`):

- `make -n -B` and `make -n -B HIP=1` name the same outputs as before the change (9 and 30,
  the GPU objects included), and on the existing tree both say there is nothing to do.
- From nothing, one job (`-j1`), into a new directory:

| | CPU | `HIP=1` |
|---|---|---|
| `make product` | 19 s | 82 s |
| `make` | 58 s | 240 s |

- The product's programs built alone and built with everything: the same bytes for both CPU
  programs and for the GPU build's `fp8pack`.

**Not expected:** the GPU build's `ds-completion` differed between the two directories. Every
object `hipcc` writes differs with the path it is written to: `expert_cache.o` built twice to
one path gave the same bytes, and to another path different ones (nothing of the path is
readable in the file; presumably an id the compiler derives from it). So two GPU builds can be
compared with `cmp` only if made at the same path. It does not touch what the program computes
(step 168's upstream build, in another directory, gave the stored outputs).

**Not done:** `make -j` was not tried with the new targets. The GPU build's `product` still
compiles the whole runtime, tracing and two-machine code included: the groups are of programs,
not of the runtime's parts.

## Step 171: the runtime without the reference path's header

**The question.** `hip/rt.h` included `src/forward.h`, the header of the CPU reference path,
for two names (step 169): `engram_rows` and `Taps`. Can they get a place of their own, with
nothing changed in what any program computes?

**The change.**

- `src/engram.h`, `src/engram.cpp`: `engram_rows`, the n-gram hash that says which rows of the
  Engram table a position reads. The function's text is moved from `forward.cpp` as it was.
- `src/taps.h`: `Tap` and `Taps`, with a comment on who fills them (either path's `run_layer`,
  for `ds-test`) and that in serving the runtime's pointer is null.
- `src/forward.h` includes the two, so `ds-test` and `ds-completion` include what they did.
- `hip/rt.h` includes `engram.h` and `taps.h` in place of `forward.h`.
- The Makefile: `src/engram.cpp` and the two headers in the core lists.

What `hip/` includes from `src/` now: `model.h`, `engram.h`, `taps.h`, `fakequant.h`,
`cpu_moe.h`, `canon_math.h`, `fatal.h`.

**Checked** (`results/dist/forward-split.txt`; the pin, sclk 6, the page cache full):

| check | result |
|---|---|
| `make`, `make HIP=1` | no errors, no new warnings |
| per-layer gate (`hello-fp32`), CPU path and GPU runtime | 201 rows each, 0 differ from step 168's |
| end-to-end logits, both paths | the same bytes as step 168's |
| held-out cpp-matrix, ja-email, summary-json (one run each) | the stored outputs; 54.91, 37.32, 44.98 t/s |
| `python3 server/test_server.py` | all checks passed |

**Item 34's three small steps are done.** What is left of step 169's list: `fakequant.cpp`
holds both kinds of code, and `ds-completion` without `--rt` is the reference path, so the
product's binary still links `forward.cpp` and ggml's CPU backend. Both wait for the person's
answers (is the CPU-only mode part of the product; where `ds-test` belongs).

**Not done:** the full held-out set (3 of 8 prompts, once); two machines; `--requests` with
the model (the hash and the taps are not on a path of their own there).

## Step 172: the rounding functions without ggml

**The decision before it** (the person, 2026-11-21): `ds-completion` without `--rt`, the model on
the CPU through ggml graphs, is a reference tool and not part of the product. So the product
should in the end be buildable without it. Step 169 listed what stands in the way; the smaller
of the two is this step.

**The question.** `src/fakequant.cpp` held two kinds of code: the scalar rounding rules and
host functions, which the GPU runtime, `fp8pack` and the kernel benchmarks call, and the same
roundings as ggml custom ops, which only the reference path's graphs use. Can they part with
the same bytes everywhere?

**The change.**

- `src/fakequant.h`, `src/fakequant.cpp`: the scalar rules (`fq_e4m3_round`, `fq_e2m1_round`),
  the host functions (`fq_fp8_host`, `fq_fp8_split`) and the fp8 repack. No ggml include.
- `src/fakequant_graph.h`, `src/fakequant_graph.cpp`: `fq_fp8`, `fq_fp4`, `fq_fp4_e4`, the ops,
  with the comment on where the reference applies each.
- The scale rule both halves use (`pow2_ceil`, a static function before) is `fq_pow2_ceil`,
  inline in `fakequant.h`.
- `forward.cpp`, `bench_cpu_moe.cpp` and `test_fakequant.cpp` include the new header; the
  Makefile's core lists and `test-fakequant` have the new file.

**Checked** (`results/dist/fakequant-split.txt`; the pin, sclk 6):

| check | result |
|---|---|
| `make`, `make HIP=1` | no errors, no new warnings |
| `bin/test-fakequant data/fq` | fp8, fp4, fp4e4: 45,312 values each, 0 differ |
| per-layer gate, CPU path and GPU runtime | 201 rows each, 0 differ from step 168's |
| end-to-end logits, both paths | the same bytes |
| `bin/fp8pack` | `dense-fp8.gguf` byte for byte, 18.9 s |
| held-out cpp-matrix, ja-email, summary-json (one run each) | the stored outputs; 55.04, 37.23, 44.83 t/s |

**What is left between the product and the reference path:** one thing. `ds-completion` without
`--rt` runs `Engine` (`src/forward.cpp`), so the binary links it, `fakequant_graph.cpp` and
ggml's CPU backend. Taking it out changes the command line of the product or adds a program,
so it is its own step, not part of this one.

**Not done:** the full held-out set; two machines.

## Step 173: the CPU reference path as a program of its own

**The decision before it** (the person): the model on the CPU alone is a reference tool, and it
should be a program of its own, not an option of the product's build.

**The question.** `ds-completion` without `--rt` ran the CPU `Engine`, so the product's binary
held the reference path. Can the two part with one source file for the command line, and
with neither path's output changed?

**The change.**

- `apps/ds_completion.cpp` builds two programs. With `-DDS_RUNTIME` (`make HIP=1`):
  `bin-hip/ds-completion`, the product, the GPU runtime only. `--rt` is required; without it the
  program says so and names `bin/ds-ref`. Without the macro (`make`): `bin/ds-ref`, the `Engine`
  only; it refuses `--rt`. Before, the macro added the runtime to a program that always had the
  engine; now it chooses between them.
- `src/options.h`: `Options` (threads, context size, the rounding switch) out of `forward.h`,
  so the product's source does not include the reference path's header.
- The Makefile: `CORE` without the reference path; `REF` = `forward.cpp`, `fakequant_graph.cpp`,
  linked by `ds-ref`, `ds-test` and `bench-cpu-moe`. `ds-completion` is in `product` with `HIP=1`
  only, `ds-ref` in `tests` without it; `make bin/ds-completion` stops with a message.
- `--no-quant` is `ds-ref`'s.

**Checked** (`results/dist/ds-ref.txt`; the pin, sclk 6):

| check | result |
|---|---|
| `make`, `make HIP=1` | no errors, no new warnings |
| `bin/ds-ref` against the CPU `ds-completion` of the commit before, one prompt, 24 tokens | the same bytes, the same `output.hash`; 3.53 t/s both |
| per-layer gate and end-to-end logits, CPU path and GPU runtime (`ds-test`) | 201 rows each, 0 differ; the same bytes |
| held-out cpp-matrix, ja-email, summary-json with `--spec` | the stored outputs; 55.10, 37.25, 45.10 t/s |
| held-out cpp-matrix, summary-json without `--spec` (the plain loop, which was edited) | the stored outputs; 29.20, 28.17 t/s |
| `results/requests/requests_test.py` (the model, ~10 min) | all 59 checks |
| `server/test_server.py` | all checks |

**What the product's binary holds now.** No `Engine` symbol (53 before) and none of the graph
rounding ops; 16.7 MB against 18.5.

**The prediction's wrong half:** ggml is as much in the binary as before, 967 functions,
`ggml_graph_compute` among them. Our code no longer calls the graph functions, but the
tokenizer comes from `libllama.a`, whose model code refers to all of ggml. So "the product
takes only the tokenizer and the GGUF reader from llama.cpp" is true of what it calls and not
of what it links.

**Not done:** two machines (`--serve`, `--remote`: untouched code, not run); the full held-out
set; `-i`. The stale `bin/ds-completion` of earlier builds was removed by hand on this machine:
on another checkout it stays until `make clean`, and it is the old program. `scripts/` and the
server start `bin-hip/ds-completion --rt` and are unchanged.

## Step 174: the longer golden sets again

**The question.** Steps 168 to 173 moved code between files and programs and were each gated on
the shortest golden set (`hello-fp32`: a 10-token prompt, 5 steps) and on stored outputs. The
longer sets were last run weeks ago: the 20,000-token one on 2026-10-29 (step 35), with an
early runtime and the GPU clock at level 2. Do they still give their numbers? Predicted: the
CPU path yes; the runtime's errors against the reference might differ slightly from then.

**Run** (`results/gates-long.txt`; commit c68cd43, the pin, sclk 6): `ds-test` per layer on four
sets with the CPU reference path, and on `readme20k-s` with the GPU runtime, per layer and end
to end.

| set | path | rows | differ from the stored table |
|---|---|---|---|
| `hello-fp32-nq` | CPU | 200 | 0 |
| `readme200` | CPU | 360 | 0 |
| `readme200-fp32-nq` | CPU | 200 | 0 |
| `readme1100` | CPU | 200 | 0 |
| `readme20k-s`, 20,000 tokens | runtime | 360 | 0 |

(Every column but the time.) At 20,000 tokens also: the 9 steps' tokens are the reference's;
the logits file is byte for byte `data/ds/readme20k-rt.f32` of 2026-10-29, and the top-k dump
`data/ds/readme20k-topk.bin`; `ref/compare_logits.py` against the reference prints the stored
table (argmax 9 of 9, mean KL 2.15e-02, max 7.75e-02).

**So the prediction was too careful:** the runtime computes at 20,000 tokens exactly what it
did three weeks and some 140 steps ago, and at clock level 6 what it did at level 2.

**Seen on the way:** the 20,000-token prompt took 465 s in the end-to-end run, 1,684 s then
(prompt processing in chunks came after step 35).

**Not done:** the same with the upstream llama.cpp build (step 168 gated it on the short set
only). `data/golden/hello` (the reference as released) ran without an error, 680 rows, but no
stored table of it was found to compare with.

## Step 175: upstream llama.cpp as the only llama.cpp

**The question.** Since step 168 the code builds against upstream llama.cpp and against the
DeepSeek-V4.1 PR's commit, and the documents named both. Upstream was gated on the shortest
golden set and the held-out outputs only (step 174's "not done"). Does everything else hold
with upstream, so that the PR's commit can leave the instructions? Predicted: yes; from
llama.cpp the code takes the tokenizer, the GGUF reader and ggml's CPU operations, and none of
those differ where we use them.

**Run** (`results/dist/upstream.txt`; commit 2acdcaa, sclk 6). `~/forks/llama.cpp` moved to
upstream `master` at `e626db7ca` and was built with QUICKSTART's two `cmake` lines; here
`make clean && make && make HIP=1`, so `bin/` and `bin-hip/` are the upstream build. Then
every check there is, 90 minutes:

| check | result |
|---|---|
| unit tests (`test-fakequant`, `test-sampler`, `test-topk`) | pass |
| `fp8pack` | the bytes of `dense-fp8.gguf` |
| per layer, CPU path: `hello-fp32`, `hello-fp32-nq`, `readme200`, `readme200-fp32-nq`, `readme1100` | 0 rows differ from the stored tables |
| per layer, runtime: `hello-fp32`, `readme20k-s` (20,000 tokens) | 0 rows differ; the top-k dump the stored bytes |
| end to end: `hello-fp32` on both paths, `readme20k-s` on the runtime | logits files the stored bytes |
| `bin/ds-ref`, one prompt | step 173's output hash |
| held-out prompts, twice each | 16 of 16 outputs the stored bytes; 44.9 t/s mean |
| request test with the model, server test | 59 checks and all checks pass |

**So upstream is the one llama.cpp now.** QUICKSTART and `docs/reproduce.md` name
`e626db7ca`, a commit of upstream's main branch, and no fork or pull request. The PR's commit
stays in `docs/llama-cpp-upstream.md` as history and in the older steps, whose results were
made with it.

**`bin/llama-logits` left `make tests`.** It runs llama.cpp's own implementation of the model
(the "second opinion" of steps 2-3). Built with upstream it compiles, runs and gives wrong
logits without an error, because upstream reads the Engram table's type as another one (step
168). A check that is silently wrong does not belong in the default build:
`make bin/llama-logits FORK=<a checkout of the PR's commit>` still builds it, and its source
says so. With it gone, `make` and `make HIP=1` have no warnings.

**Seen on the way:** one held-out run (`sql-report`, the second) aborted at the process's exit
with `double free or corruption`, after its output and its numbers were written, in
`libhsa-runtime64`'s exit handler. That is step 93's abort (not repeated in 56 runs then):
a second sighting, once in 16 runs here, again after the work. `run_matrix.py` counts such a run
as failed, which is right for a gate and worth knowing when one line of a matrix says FAILED.

**Not done:** two machines (the second Mac Pro still has the PR's checkout and build; it needs
the same switch and a rebuild before the next two-machine run). The Makefile's variable is
still called `FORK` and the directory `~/forks/llama.cpp`: names only.

## Step 176: the checkout's place, the variable's name, and the Python reference

**The question.** After step 175 two names were left from the time llama.cpp was a pull
request's commit: the Makefile's variable `FORK` and the directory `~/forks/llama.cpp`. Rename
both. Predicted: only a path changes, so the same binaries.

**Done.**
- The checkout is `~/projects/llama.cpp`. A clean upstream checkout was already there (at
  `ce8caa6e6`, 2026-09-20); its `master` was moved forward to `e626db7ca` and `build/` built
  with QUICKSTART's two `cmake` lines.
- The Makefile's variable is `LLAMA_CPP`. `make FORK=<dir>` still sets it, so the commands of
  older steps run as written.

**The prediction was wrong, harmlessly.** llama.cpp's libraries built in the new directory are
not the bytes of the old ones (they hold their source's path), so the programs differ in bytes
from step 175's. Gated by the checks instead (`results/dist/llama-cpp-dir.txt`; sclk 6):

| check | result |
|---|---|
| unit tests, `fp8pack` | pass; the bytes of `dense-fp8.gguf` |
| per layer: `hello-fp32` on both paths, four CPU sets to 1,100 tokens | 0 rows differ |
| end to end, `hello-fp32` on both paths | logits the stored bytes |
| `bin/ds-ref`, one prompt | step 173's output hash |
| held-out prompts, twice each | 16 of 16 outputs the stored bytes; 44.8 t/s mean; no run failed |
| request test with the model, server test | pass |

The 20,000-token set was not run again: a path changed, not the source.

**Found on the way: the Python reference depended on the PR's `gguf-py`.** `ref/weights.py`,
which `ref/ds_ref.py` (the golden data's generator) and `ref/check_weights.py` read the GGUF
with, imported `gguf-py` from `~/forks/llama.cpp` and decoded the Engram table under the PR's
type `MXFP8`. With upstream's `gguf-py` that failed: `AttributeError: MXFP8`, and the table's
bytes came 3% short (upstream counts one byte per value). Step 175 did not see it, because its
"every check" was every check of the programs; nothing in it ran the Python reference. A grep
for the old path found it.

Fixed the way step 168 fixed the C++: type 43 is read by its layout (33 bytes per 32 values,
the byte count our own, checked against the shard's size), whichever meaning `gguf-py` gives
the number. The checkout comes from `LLAMA_CPP` in the environment, with the Makefile's
default. Checked with `ref/check_weights.py --layers 0 --experts 0`: 7,168 rows of the table
and layer 0 exact against the Hugging Face checkpoint, 80 lines ok.

**Seen on the way:** `cpp-matrix`'s second run reads 52.3 t/s after 54.9, here and in step 175
(52.27 after 54.97). Twice the same is not chance; step 168 saw this prompt 3.4% slow once
and called it session variation. The cause was not looked for.

**Also corrected:** step 175's files named the held-out script `scripts/matrix.py`; it is
`scripts/run_matrix.py --keep-out`.

**Not done:** `ref/ds_ref.py` itself was not run (golden data not regenerated); it reads the
table through the same `GGUF.raw` that the check covers. The second Mac Pro: its checkout,
its build and its place are still the old ones.

## Step 177: the documents against the state after steps 168-176

**The question.** Nine steps changed what the programs are called (`ds-ref`), what
`ds-completion` needs (`--rt`, always), what `make` builds, and where llama.cpp comes from and
lies. Do the front page, QUICKSTART, the code map and the programs' own help say the same?
Predicted: a few leftovers.

**First:** `~/forks/llama.cpp` was deleted (the PR's build and branch with it; the commit is
on GitHub, `docs/llama-cpp-upstream.md` has the commands). The build did not notice.

**How it was reviewed** (`results/dist/review-177.txt`): the options the program parses
against the ones QUICKSTART names (the same set); every path named in the current documents
against the tree (all there); a search for the old names (`fork`, `FORK`, the pin, "without
`--rt`", `bin/ds-completion`, `forward.h`); and a read of README, QUICKSTART, the code map and
the setup sections of `docs/reproduce.md`.

**Found and corrected:**

| where | what it said | now |
|---|---|---|
| `README.md`, the first command | `./ds-completion -m <model> -p "prompt"`: runs nothing since step 173 | with `--rt <dense-fp8.gguf>`, from `bin-hip/` |
| `README.md`, the map | the product is `src/` except `forward.*` | except `forward.*` and `fakequant_graph.*` (step 172) |
| `README.md`, status | nothing on what it depends on | one line: upstream llama.cpp at one commit, ROCm, Python's standard library |
| `QUICKSTART.md`, options and limits | eight statements qualified by "with `--rt`" (`-i`, `--requests`, `--max-ctx`, `--layers`, `-t`, prompt processing, GPU memory, context) | unqualified: the program has no other mode. "Without `--rt` (the CPU path)" is `bin/ds-ref` |
| `QUICKSTART.md`, results | a row "own runtime, ... `--rt ...`" as one mode among others | "every routed expert on the CPU: without `--placement`" |
| `QUICKSTART.md`, limits | the exit abort: step 96 | steps 93 and 96, and step 175's sighting |
| `apps/ds_completion.cpp` | one usage text and one header for both programs: `ds-completion` was offered `--no-quant`, `ds-ref` was offered `--rt` and the cache options | a usage text per program |
| `docs/reproduce.md`, open items | nothing on the second machine | it is as at step 167 (the PR's checkout in the old place, an older build) and what it needs |

**Looked at and left:** `docs/overview.md`'s code map and plan item 34 are current. The
Makefile's comments were rewritten in steps 170-176. "Fork", "the pin" and `FORK=` inside old
steps, old plan lines and results headers describe their own time and stay.

**Checked** after the one code change (the usage text): both programs print their own; the
short set's logits on both paths are the stored bytes; `ds-ref`'s output hash is step 173's;
two held-out prompts give the stored bytes at 46.8 and 45.1 t/s; the server test passes.

**Not looked at in this review:** `docs/timing.md`, `docs/numerics.md`, `docs/record.md`,
`docs/pi.md` and `docs/server.md` beyond the searches (none of them names what changed); the
scripts kept with old results.


## Step 178: the two-machine link out of the code

**The decision** (the person, 2026-11-22, after a review of how two machines were done): for
this model and this hardware the aim is one solid, well-tested and clear single-machine
implementation. The model in two halves does not earn its place, and goes: both of its layers,
the link between two processes (this step) and the range of layers in the runtime (the next).

**What the review found.** The work of steps 110-112 is sound and its measurements stand
(held-out mean 44.60 -> 50.85 t/s, outputs identical). Against keeping it:

- The gain is GPU room, not parallelism: the machines take turns, one always idle. +14% on
  300-token runs, 0 on the 3,000-token run whose cache had adapted, +2.5% on 1-2-token steps.
- It was a second branch in every public call of the runtime (prefill, decode, verify, commit,
  draft, mark, rewind, the destructor), and "has this process a head, a draft" was a question
  asked at run time.
- It was the least tested path. Every step since 112 lists two machines under "not done"; step
  137 checked it as two processes on one machine only. Sampling with `--spec` was refused on
  it, `--record` refused a back, the server, the kept context and the saved point never ran on it.
- It could not run today: the second machine has an older build and the PR's llama.cpp.

**Removed in this step** (30 lines added, 376 removed; the last commit with all of it: `efa4e03`):

| where | what |
|---|---|
| `hip/peer.h` | the file: the messages, the TCP link, the clock samples |
| `hip/rt_peer.cpp` | the front's sends and waits, `connect_peer`, the back's `serve` loop. Left in it for one more step: `stream_from_host` and `stream_to_host`, which `--teacher` uses |
| `hip/rt.cpp` | the `if (peer)` branches in `verify`, `decode`, `prefill_chunk`, `commit`, `mark_state`, `draft` and the destructor |
| `hip/rt.h` | `connect_peer`, `serve`, `peer`, `peer_block` and three helpers; `has_draft()` and `draft_block()` now speak of this process's draft only |
| `hip/rt_trace.cpp` | the track "messages from the front"; the keys `clockEpochUs`, `layers` and `peerSync` after the events (only the merge script read them) |
| `apps/ds_completion.cpp` | `--remote`, `--serve`, the back's branch of `run()`, and the rules that named them (`--temp` with `--spec`, `--requests`, `--record`, `--spec` without `--dspark`). A part of the model now runs only with `--teacher`, and says so |
| `scripts/` | `split-measure.sh` and `trace_merge.py` are filed with their results (`results/split/two-machines/`, `results/trace/two-machines/`), each with a line saying it needs a build of `efa4e03` or earlier |

`--layers a-b` with `--teacher` and the stream files still works (checked below): it is the next
step's.

**Checked** (`results/dist/two-machines-link.txt`; against the programs of `efa4e03` built in a
second checkout):

- `--remote` and `--serve` are unknown arguments; a range without `--teacher` is refused.
- Per layer on the runtime (hello-fp32): 200 rows, none differ; the end-to-end logits are the
  same bytes.
- `bin/ds-ref` (the same source file): step 173's output hash.
- The whole model against layers 0-19 then 20-39 through a stream file: identical ids at 325
  positions.
- The held-out prompts twice: 16 of 16 outputs are the stored bytes. The second runs' mean is
  44.80 t/s (step 176: 44.8).
- A trace is valid JSON with the one key `traceEvents`; `scripts/trace_critpath.py` reads it.
- The request test with the model and the server test pass.

**Two things seen on the way, neither from this change:**

- *The first runs after a boot are slower.* The first repeat's mean is 41.14 t/s: six of the
  eight prompts read 17-80 MB from storage while generating and ran 7-14% slower than their
  second run; the two that read under 4 MB ran at their usual speed. Step 117 saw this once
  (the engram table out of the page cache). A measurement taken right after a boot needs a
  first pass that is thrown away, or the record's `read_bytes.gen` checked.
- *The starred level of `pp_dpm_sclk` is not the setting in this boot.* After the usual two
  writes (`manual`, then 6) every card reads `1: 1000Mhz *` when idle and `6: 1608Mhz *` while
  it works (sampled four times a second during a run). The speeds are level 6's. In earlier
  boots the star read 6 at idle too; the kernel, its command line and the driver's boot
  messages are the same as the boot before, and the driver lists `GFXCLK_DS` as off. The one
  difference found: this time a GPU program had run before the clock was set. Not tested. The
  consequence is for the records: `--record`'s `gpu_sclk` and `run_matrix.py`'s header read the
  star as a run starts, so these runs are labelled `[1, 1, 1, 1]` (step 116 corrected the same
  kind of reading for auto). Not changed here.

**Documents.** The current ones no longer offer two machines: README (the status), QUICKSTART
(the section, the options, the results row, the limits), `docs/overview.md` (the goal, the code
map), `docs/timing.md` and `docs/plan.md` (their two-machine sections kept as a record, marked
removed, with why), `docs/reproduce.md` (rows 111-112 name the commit and the scripts' new
place), `scripts/README.md`, and single lines in `docs/numerics.md`, `docs/record.md` and
`docs/requests.md`. Steps 110-114 and the results stay as written.

**Not done:** the longer golden sets; `-i` sessions and sampling with the new build. The second
machine is untouched.

## Step 179: the layer range out of the runtime and the program

**The second half of step 178's decision.** With the link gone, the only user of a runtime that
starts above layer 0, or hands its stream to another, was `--teacher`: the test of two halves
against the whole model that step 110 wrote for the two machines. It goes with them.

**Removed** (44 lines added, 166 removed; the last commit with it: `519ffd4`):

| where | what |
|---|---|
| `apps/ds_completion.cpp` | `--layers`, `--teacher`, `--stream-in`, `--stream-out`, the teacher's branch of `run()`; `Model::load` is called without a list of layers. `ds-ref` loses `--layers` too (the same parser; it never ran a part of the model) |
| `hip/rt.h` | `Stream`, `stream_in`, `stream_in_tok`, `stream_out`, `layer0()`, `layer1()`; the paragraph on ranges |
| `hip/rt.cpp` | the first layer `L0` and its branches (the stream in place of the embedding, in `forward_chunk` and `decode`), the copy of the stream to the host after the last layer, the check that a range holds the layers its own read from |
| `hip/rt_peer.cpp` | the file (the two stream copies were all it still held) |

**Kept, and why.** `ds-test --runtime --layers 3,20` loads layers 0-20 and checks them one by
one, so a runtime must still stand without the last layers. That is now the whole of it: the
runtime runs layers 0 .. `n_run` - 1, which is every layer except under `ds-test --layers`; a
partial one has no head (`has_head()`), uploads no weights of the missing layers, fetches engram
rows only if an engram layer is loaded (`has_engram`, was `range_engram`), and its `decode()`
returns no logits. The constructor refuses loaded layers that are not layers 0 .. k.
`--layers` of `ds-test`, `fp8pack` and `ds-inspect` is theirs and unchanged.

**Checked** (`results/dist/layer-range.txt`; sclk 6; against the programs of `519ffd4`):

- The four options are unknown arguments, in `ds-ref` too.
- Per layer on the runtime: all layers (200 rows), `--layers 0-5` (30 rows, the runtime without
  a head) and `--layers 3,20` (10 rows): no row differs. End-to-end logits: the same bytes.
- `bin/ds-ref`: step 173's output hash.
- A 2,731-token prompt through the prompt chunks (their two-halves loop was edited): the same
  output from both programs; prompt speed 84.7 / 86.1 t/s before, 85.9 / 85.1 after.
- The held-out prompts twice: 16 of 16 outputs are the stored bytes; the second runs' mean is
  44.91 t/s (step 178: 44.80).
- A trace, the request test with the model, the server test: as before.

**The two observations of step 178, a second time.**

- *The first runs after a boot:* again. The first repeat's mean is 40.17 t/s, all eight prompts
  reading 17-77 MB from storage while generating; the second repeat is at the usual speed. And
  the long prompt's first run on the old program read 68.8 t/s against ~85 on every later run of
  either program: taken alone it would have read as a 25% gain from this change. After a boot,
  the first pass of anything is not a measurement.
- *The starred clock level:* the machine was rebooted between the two steps, and this time the
  clock was set before any GPU program ran. The star reads 6 at idle and under load, and the
  records say `[6, 6, 6, 6]`. So: clock set first, star right (this boot and the two before step
  178's); a GPU program first, star at 1 when idle though level 6 was in effect (step 178's
  boot). One case of the second kind; it fits the order being the cause and does not prove it.
  The rule that follows either way: fans and clock first after a boot, before anything else.

**Documents.** QUICKSTART (the option's entry, `--record`'s limits), the overview's code map
(`hip/rt_peer.cpp` out), `docs/requests.md` and `docs/record.md` (a word each), `docs/plan.md`
(item 31 and its section: both steps done), `docs/reproduce.md` (row 110: its teacher commands
need a build of `519ffd4` or earlier).

**What is left of two machines:** steps 110-114 here, their results and the two filed scripts,
the sections marked removed in `docs/plan.md` and `docs/timing.md`, and the second machine
itself, as a place for A/B runs of one-machine builds. In the code: nothing.

**Not done:** the longer golden sets; `-i` sessions and sampling with the new build; a last read
of the documents for what the two steps left (the third step of the plan).

## Step 180: a last read after the two-machine code left

The third step of the plan of step 178: the current documents and the code searched for what
steps 178 and 179 missed (`results/dist/two-machines-last-read.txt` has the search). Little was
left, as the documents had moved with the two code commits.

- **Code:** `Runtime::verify()` had a parameter `head` (false: no logits). Only the back half of
  step 111 could want a verify step without logits; no caller passed it. Removed; the comment
  that described it is now on `forward_chunk()`, where prompt chunks do use it.
- **Documents:** two passages still spoke of two machines in the present tense: the overview's
  paragraph under the step's time table, and the two-machine section of `docs/timing.md` (its
  heading already said "measured, then removed"). Both are in the past tense now.
- **Left as they are:** the notes "measured, then removed" in the README, the overview, the
  plan, `timing.md`, `numerics.md`, `record.md` and `reproduce.md`; the plan's history lines;
  `--layers` of `ds-test`, `ds-inspect`, `fp8pack` and the benchmarks, which are those programs'
  own options; "two halves" of a prompt chunk, which is step 45's overlap on one machine.

**Checked** (sclk 6, the same boot as step 179): both builds without warnings; the held-out
prompts once, 8 of 8 outputs the stored bytes, mean 44.88 t/s (step 179: 44.91), nothing read
from storage. Not run: `ds-test`, the request and server tests (one parameter of one function,
and all its calls are in those runs).

**Not done**, carried from steps 178-179: the longer golden sets, `-i` sessions and sampling
with the build after the removal. Open: why the starred clock level read 1 in step 178's boot.

## Step 181: sessions, sampling and the longer golden sets on the build after the removal

Steps 178-180 each listed these as not run. No code changed here: the programs are those of
step 180's commit (`results/dist/after-removal-gates.txt`; the script, its helpers and its log
in `results/dist/after-removal/`; sclk 6; 3 h 04 min).

| | what ran | result |
|---|---|---|
| sessions | `scripts/chat.sh` with the questions of steps 108-109: chat at `-n 200` and `-n 12`, thinking at `-n 600`, 20 and 45, and the long one (`--effort max -n 2500`, replies of 1,344, 2,500 and 764 tokens) | 6 of 6 print the stored bytes |
| a session against fresh runs | `ds-completion -f` on the whole conversation before reply 2 and reply 3 | 10 of 10 print the session's reply |
| sampling, the plain loop | step 149's matrix: 6 configurations on 3 prompts | 18 of 18 output hashes are step 149's |
| sampling with `--spec` | step 151's two matrices: 5 configurations on 3 prompts, greedy and sampled on the 8 held-out prompts | 15 of 15 and 16 of 16 are step 151's |
| the CPU reference path | `bin/ds-test` on `hello-fp32-nq`, `readme200`, `readme200-fp32-nq`, `readme1100` | 960 rows, 0 differ from the stored tables |
| the runtime at 20,000 tokens | `bin-hip/ds-test --runtime` on `readme20k-s`, per layer with the top-k dump, and end to end | 360 rows, 0 differ; the dump and the logits are the stored bytes; against the reference 9 of 9 argmax, mean KL 2.15e-02 (step 174's line) |

Speeds are those of the stored runs to ~2% in every configuration (held-out greedy with
`--spec` 45.11 t/s against 44.94 in step 151's records; sampled 42.50 against 43.06).

So the build after the removal prints, on everything the project has stored outputs for, what
the build before it printed.

**Two things seen on the way.**

- *One false alarm, mine:* the helper that compared a fresh run with a session's reply split
  the stored file by line, and the chat replies have newlines. It said DIFFERS on bytes that
  were equal; corrected during the run. The comparisons of steps 178, 179 and this one were each
  written by hand for the step.
- *Most of the three hours is loading the model.* A held-out run is ~140 s of load and ~8 s of
  generation; 52 loads are about two of the three hours. And the load itself reads 138.6 s in
  these records against 115.7 s in step 151's of the same matrix (20% longer; when it changed
  and why was not looked for).

**Next** (the person, 2026-11-22: this is what to focus on): the testing process itself. The
same guarantees in less time: PLAN "The testing process".

## Step 182: the documents, comments and names against the tree

After the clean-ups of steps 168-181 the person asked for a check of everything written: the
documents, the comments, the names (`results/dist/review-182.txt` has every finding).

**How.** Two checks by program: every path the current documents name exists, and every
option they name is parsed by some program (both clean; all 38 options of `ds-completion` are
in QUICKSTART). Then four independent read-only passes, each over one part (the runtime; the
programs, `src/`, the tests and the Makefile; the server, requests and records with their
scripts; the front documents), and every finding checked against the code before a change.

**Found.** Nothing of the two-machine code, anywhere. What was stale is older, and of a few
kinds:

- *Numbers that drifted apart:* the model's size (474 "GB" in three documents is GiB; 508 GB
  in a fourth); the draft on GPU 0 (8.5 GB is its file, 8.0 its memory); the experts placed at
  startup (the overview said 6,626 = 43%; a record says 6,097 = 40%); `--record`'s arguments
  ("fourteen": 21); the load time.
- *Text a later step overtook:* `--requests` "each on an empty context" in three comments
  (steps 158 and 160 changed that); the server's first sentence; the overview's "What is next";
  a plan sentence saying step 173 was still to come; dates over sections edited since.
- *Comments that moved away from their code:* one stood over the wrong function since step
  136, two on the wrong member, one named a study removed in step 135, one described a sort
  the kernel no longer uses, one line carried four comments of which three were other options'.
- *One command the program refuses* (the overview's, without `--rt`), and two scripts in
  `scripts/` that no document listed.
- *One line of code:* the Makefile's `FORK` alias assigned `LLAMA_CPP` to itself since step
  176, while two documents said `FORK=<dir>` still worked. Fixed.

About 40 corrections in 13 documents and 30 in comments and usage texts of 17 source files.

**Checked.** The programs are the same code: the disassembly of `bin-hip/ds-completion` and
`bin-hip/ds-test` equals the previous build's, and so do the GPU code and the constants. So
no GPU run. The server test passes.

**Found and left for steps of their own** (they change code or behaviour; section 3 of the
file): a `--requests` header whose bad field comes after `bytes=` leaves the prompt unread and
the engine out of step with its input; `ds-ref` accepts and ignores every runtime option;
unused members, parameters and includes; Makefile prerequisites (the product is rebuilt when
the reference path's headers change); usage texts shorter than their parsers; "GB" that is
sometimes GiB.

**Not read:** `docs/steps.md` and `docs/process.md` (history), the bodies of the CPU kernels
and the benchmarks, numbers that stand in one document only.

## Step 183: a request header that was not understood closes the engine, wherever the mistake stands

Found in step 182's reading, the first of its code findings to be fixed. In `--requests` mode a
header whose bad field came **after** `bytes=` (`gen n=3 bytes=5 foo=1`) was answered with an
error line and the engine went on, but without reading the 5 bytes of the prompt: it then read
the prompt as the next header. With the bad field before `bytes=`, the engine closed, as the
document said. And `bytes=five` set the length to 0 the same way. The server always sends a
well-formed header with `bytes=` last, so it never met this; another front could.

**The fix** (`apps/ds_completion.cpp`): any header that was not understood (an unknown first
word, a field that is unknown or not a number, no `bytes=`) is answered with `error ...;
closing`, and the engine exits without reading further. A value out of range (`n=0`,
`top_p=7`) in a well-formed header is as before: the prompt is read, an error line, the next
request follows. This is what `docs/requests.md` already said; the two places that decided
are now one.

**Tested** (`results/requests/requests_test.py`, a new part; `--headers-only` runs it alone in
~80 s): eight headers, each on an engine of its own without experts on GPUs (it loads in ~9 s),
each followed by a good request. Six must give one error line ending in `; closing` and
nothing after it; two must give an error line and then the next request's tokens.

| | the program before | after |
|---|---|---|
| an unknown field after `bytes=` | went on, the prompt unread | closes |
| a value that is not a number, after `bytes=` | went on, the prompt unread | closes |
| `bytes=five` | went on with a length of 0 | closes |
| an unknown field or a bad number before `bytes=`; no `bytes=` | closes | closes |
| `n=0`, `top_p=7` | error, then the next request | the same |

(`results/requests/headers-before.txt`: 3 of 8 fail on step 182's program; all 8 pass now.)

**Checked** (sclk 6): the whole request test with the model, 67 checks (59 before, and the 8),
all passed: every reply's hash is its single run's. `server/test_server.py` passes. Not run
again: the test with `--no-spec` (`requests_test-plain.txt` is step 173's), the held-out
matrix (the change is in the reading of a request's header only).

Still open from step 182's list: `ds-ref` taking the runtime's options, the unused code, the
Makefile's prerequisites, the usage texts, the units. Next, as decided in step 181: the
testing process.

## Step 184: the testing as it is, written down

Before the testing process changes (PLAN item 35), the person asked for a description of its
current state: `docs/testing.md`. No code changed.

What the page has: what "correct" means here as a chain of seven links, each with the test
that checks it; the terms (the reference against our CPU reference path, a golden set, a
variant, teacher-forced, a table, stored bytes, `--canon`, held-out, a record, a gate); every
test with its target, what it is compared with, what it needs, its time and whether it says
pass or fail itself; what each needed thing is and whether it is in git; which sets of tests
the last ten steps ran; and what is thin, double or by hand, as facts.

**Measured for it** (`results/dist/testing-times.txt`): the short tests, once each. The unit
tests and the server test: 0 to 8 s, except `bin/test-sampler`, 80 s (its timing loops; the
documents said "a few seconds"). `ds-test` on a 12-token golden set: 3 to 9 s on either path,
per layer or end to end, since it maps the model and uploads only the dense weights.

**What writing it showed** (none of it new code, all of it of use for item 35):

- Of 27 tests, 9 say pass or fail themselves; 18 print something a person compares.
- `ds-test` has no verdict at all: its gate is "the table equals the stored one".
- The golden sets (73 GB), the stored logits and the rounding test's data are not in git: a
  clean checkout cannot run the tests that compare with the reference.
- The whole comparison with the reference on the small set, both paths, per layer and end to
  end, is under a minute. The four hours are the product's outputs against stored outputs: 52
  loads of ~140 s for a few minutes of generation.
- The draft has not been compared with the reference since step 19, as far as the steps say.

Next: item 35, starting from this page.

## Step 185: verdicts and localizers

The person's observation on step 184's page: some tests give a binary outcome, and some give
debugging information (which layer exactly was wrong). `docs/testing.md` has it now as a term
and as section 3.6: for every test, whether it gives a verdict, and what it says about where;
then the tests as a ladder from the cheapest verdict down to the cause (an output's bytes ->
the logits on a golden set -> the per-layer table -> per token). No code changed, nothing run.

What the split shows about the practice:

- Localizers are run as gates: the per-layer tables at every step, though the logits' bytes
  are the sharper verdict on the same data. At 20,000 tokens, 32 minutes of localizer for what
  a 9-minute verdict answers.
- Some verdicts have no localizer behind them: a sampled run's hash that differs says nothing
  more, since a record keeps the hash and not the ids.
- Some localizers have no verdict in front of them: the draft against the reference, a trace.
- The ladder was in people's heads, not in a tool.

For item 35 this gives a rule the first draft of the plan lacked: a tier runs verdicts; a
localizer runs when its verdict fails.

## Step 186: the runs decided, and the first of them: `scripts/check.py unit`

**The decision** (the person, 2026-11-23, on `docs/testing.md`): aim for simplicity and speed
of iteration, and avoid deciding per change which tests to pick, because mistakes happen there.
So a few fixed runs:

1. **unit**: no model files, fast; after every change.
2. **default**: with the model, avoiding reloads; after most changes. 5-10 minutes is fine.
3. **speed**: the held-out prompts' tokens per second, its own run: small performance gains
   were the common case and will be again.
4. **complete**: whatever it takes, overnight.
5. **localizers**: only when a verdict failed.

PLAN's section "The testing process" has the contents of each and the order of work; the tiers
"by what changed" of step 181's draft are gone.

**Built here: `unit`.** `scripts/check.py unit` builds both ways (a stale program is a wrong
verdict), runs five checks and prints a line for each, then one verdict; exit code 1 on any
failure; every check's output kept under `data/check/`. A failed check prints where its
output is and what to look at next. A check whose needed file is missing fails, it is not
skipped.

| check | time |
|---|---|
| the rounding ops against the reference's (`bin/test-fakequant`) | 0.0 s |
| the sampler (`bin/test-sampler`) | 19.0 s |
| the selection kernels against torch (`ref/check_topk.py`) | 2.1 s |
| the batched kernels against one token per launch (`bin-hip/bench-kernels --bitwise`) | 0.8 s |
| the server against a fake engine (`server/test_server.py`) | 8.1 s |
| all, with nothing to build | 30 s |

Two changes to make them fit:

- **`test-sampler`: 80 s -> 19 s.** One check compared 4,800 draws with "the whole vocabulary
  sorted", and sorted 129,280 values for each draw. The order depends on the logits and the
  temperature only: sorted 48 times now. The same draws, the same lines of output. The 17 s
  left are the sampler's own 4,800 draws.
- **`test-fakequant`'s data in git** (`tests/fq/`, 725 KB; it was under `data/`, which git
  ignores): the test now runs from a clean checkout.

**A negative control** (`results/dist/check-unit.txt`): one value of the reference's expected
output changed; the run says FAIL for that check, passes the other four, exit code 1.

**What `unit` still needs from outside the repository:** the GPUs with ROCm (two checks run
kernels), the Python environment with torch (the reference's top-k), and the model's
`encoding.py` for the server test. No weights.

**Seen while doing it:** `test-fakequant` checks the rounding ops of the reference path's
graphs only. The runtime's host functions (`src/fakequant.cpp`: the fp8 codec and repack) have
a self-test at the draft's load and no unit test.

Next: `default`. First the expected logits and token ids of the golden sets into git, and the
end-to-end runs of the runtime on the longer sets timed.

## Step 187: `check.py default`, its first half: logits against stored hashes

The run for after every change (step 186's plan), in two parts. This step has the first: the
arithmetic. The second, the product's outputs in one load, is next.

`scripts/check.py default` runs `unit` and then `ds-test --e2e` five times: the runtime on
golden token sequences of 12, 202 and 1,102 tokens, the CPU reference path on the first two.
Each run writes the logits of every step; the file's sha256 must be the one in
`tests/e2e/expected.txt`. `ds-test` maps the model and uploads only the dense weights, so
these start in seconds.

| check | time |
|---|---|
| unit (five checks) | 30 s |
| the runtime: `hello-fp32`, `readme200`, `readme1100` | 4.5, 11.7, 33.7 s |
| the CPU reference path: `hello-fp32`, `readme200` | 3.3, 21.6 s |
| all, with nothing to build | 105 s |

**What had to exist for it:**

- *The golden sets in git, cut down.* An end-to-end run reads of a golden set only each step's
  token ids and the reference's logits. `ref/trim_golden.py` writes those in the same format:
  `tests/e2e/<name>/`, 2.6 to 4.7 MB each, 9.5 MB together, against 137 MB to 3.8 GB. `ds-test
  --e2e` writes the same bytes on a cut set as on the whole one. The whole sets stay under
  `data/` for the per-layer table.
- *Expected hashes* (`tests/e2e/expected.txt`), written by `check.py default --store`, which
  prints old and new and is meant for a change that should move the logits, after a look at
  the difference against the reference. What was stored here was first compared with the
  reference (argmax 5/5, 9/9, 5/5; KL as at earlier steps) and made three times in separate
  processes with the same hash.

**A negative control** (`results/dist/check-default-logits.txt`): the eps of the query's norm
in `hip/rt.cpp` plus 1e-3. The three runtime checks fail, the two of the CPU path pass. And
following the failed check's hint: against the reference that build still agrees on every
argmax (mean KL 5e-4 where it was 7e-5). **A comparison of output bytes would have passed
it;** the logits' bytes did not. This is the reason for this half.

**Fixed on the way:** `ds-test` without `--e2e` on a cut set ended in a segmentation fault;
it now says the set serves `--e2e` only.

**Limits, as planned:** no prompt past 1,102 tokens here (the 20,000-token set is `complete`'s);
the CPU path on `readme1100` (114 s) is left to `complete` too. The stored hashes are of this
toolchain and of 16 threads.

Next: the second half, one engine with `--requests` and the full configuration.

## Step 188: `check.py default`, its second half: the product's outputs in one load

The logits (step 187) cover the arithmetic. This half covers what stands around it in the
product, and with it `default` is whole: **13 checks, about 5.5 minutes, one command, one
verdict.**

`tests/outputs_check.py` starts one engine with the fastest settings (placement, adaptive
cache, the draft and speculation, `--canon`) in `--requests` mode and sends it in turn: the
eight held-out prompts greedy; two of them sampled (temperature 1, top-p 0.95, seed 1); one
with `n=5`; a chat turn and a second turn that goes on from the kept context, and the same
request with `keep=0`. Then one fresh process: an interactive session with thinking, three
turns. Every reply's token ids must be those in `tests/outputs/expected.json`.

- **Ids are stored, not hashes** (17 KB for 12 replies), so a failed check says which token
  differs first: step 185 found the hash to be a verdict with nothing behind it.
- **Tied to the reference outputs:** the eight greedy replies must have the hashes of
  `results/record/reference/heldout-output.tsv` (plain greedy decoding on a fixed placement),
  and `--store` refuses a greedy reply that has not. The two sampled ones are step 150's.

| part | time |
|---|---|
| unit | 30 s |
| logits, five runs | 76 s |
| the engine: its start 119 s, then 12 requests | 204 s |
| the session in a fresh process | 21 s |
| `scripts/check.py default`, nothing to build | ~5 min 30 s |

**The control of step 187 again** (one eps in the runtime): the three runtime logits checks
fail, and in the outputs check 7 of the 8 greedy replies, both sampled ones and the session.
One greedy reply of 300 tokens is unchanged by it. Outputs see such a change often, logits
always.

**Found while timing the session: where the "load" goes** (`results/dist/check-default-outputs.txt`).
The same session takes 15 s with no experts on GPUs, 18 s with the placement, 21 s with the
draft and speculation, and 126 s with `--cache-loads`. The model loads in 13 s. The other 105 s
are the registration of the 289 GB of expert tensors with HIP for the cache's direct loads:
`--cache-wait` waits for it before the prompt, and a run without `--cache-wait` waits for it
at its exit, even if it started no load (that session: "0 loads started"). So:

- the "~140 s load" of steps 181-187 is ~13 s of load and the registration (139 s in step
  181's records against 116 s in step 151's: the registration is what grew; why is open);
- every `scripts/chat.sh` session, however short, takes two minutes to end;
- for `speed` (eight fresh processes, twice) the registration is ~28 of ~41 minutes.

The session in `default` therefore runs without the cache (the same bytes under `--canon`);
the cache is exercised by the engine's 12 requests.

**What `default` does not cover** (all of it in `complete`'s list): prompts past 1,102 tokens;
`-i` together with the cache; `-p` and `-f` as the way in (the engine part enters through
`--requests`; the generation loops are the same code); cancels, the saved point, the server
with the real engine; fresh-process speed.

Next: `speed` as its own run, and with it the registration: whether a process must wait for
it at exit, and what it costs at the start.

## Step 189: the registration of the expert tensors, looked at

Step 188 found that the "load" of a run is ~13 s of load and ~105 s of registering the 289 GB
of expert tensors with HIP, which the adaptive cache's loads need. Before building the `speed`
run, whose time is mostly that: what does the registration cost, what changes it, and who
has to wait for it? (`results/register/registration.txt`.)

**Measured.**

- *It does not vary within a boot, and it does between boots.* 130 stored runs of 16-17
  November: 115.4 to 116.3 s to the first token. Step 181's boot: 138.4 to 138.8. Today: 119.
  So "the load grew from 116 to 139 s" (steps 181-188) was a difference between two boots,
  not a change in the code. Why boots differ is open.
- *Threads do not help.* 6 GiB registered by 1, 4 and 16 threads: 2.17, 2.14, 2.10 GB/s. The
  calls are serialized below us.
- *The flags do not matter* (read-only, portable, both, none: 2.87-2.90 GB/s).
- *It is all in the kernel:* no user time; 57% of the wall time the calling thread is in the
  kernel, the rest it waits.
- *Two things help a little:* mapping the pages first (2.2 -> 2.9 GB/s) and larger pieces (2.8;
  but step 43 chose 64 MB pieces so that one call does not hold the memory-map lock for long).
  Together perhaps 100 s where it is 105-130.

So from our side the rate is fixed. What can change is how much is registered, and when.

**Changed here, the one thing that needs no decision:** a process that ends before the
registration is over now stops it, where it used to wait for it. A `scripts/chat.sh` session
of three short turns: **126 s -> 21 s**, the same bytes. (It registered 289 GB, loaded nothing
from them, and unregistered them.) `scripts/check.py default` passes.

**What remains, and needs a decision** (not done):

1. *Loads before the registration is complete.* A 300-token run starts ~1,850 loads, at most
   35 GB of the 289: 12% of what is registered before the first load may start. The cache
   could use each piece as soon as it is registered, with the pieces in the order of the
   placement's ranking (the experts just below the cut are the likeliest to be loaded). Then a
   server or a session has a working cache seconds after its start, and `--cache-wait` keeps
   its meaning for measurements.
2. *Registering only what is loaded,* expert by expert at its first load (6.5 ms each): no
   start-up cost at all, but the first loads are slower, which changes the short runs' speed.
3. *The `speed` run.* With `--cache-wait` each of its 16 processes waits ~105-125 s: 28-33 of
   its ~41 minutes. Either accept it (the numbers stay comparable with every earlier step), or
   measure in one process with the cache put back to its start between prompts (new numbers,
   a new baseline).

## Step 190: `check.py speed` and `check.py complete`: the four runs exist

The person, on step 189's open questions: leave the registration and the way speed is
measured as they are; build the reorganized testing first; once unit, default, speed and
complete are separate, improve each. So both runs are built from what is measured today.

**`scripts/check.py speed`** (`tests/speed_check.py`; 36 min): the measurement the documents
quote, unchanged: the eight held-out prompts, each in a fresh process with the fastest
settings, twice (`results/cleanup/heldout.matrix`). What is new is the verdict:

- the second repeat's mean against `tests/speed/baseline.tsv`: more than 2% slower fails;
  within 2% is "the same within 2%, no difference claimed" (the mean has moved ~0.5% between
  runs of the same code: 44.80, 44.91, 44.88, 44.88); more than 2% faster says so, and
  `--store` makes it the baseline. Per prompt the difference is printed, marked past 5%;
- every output must be the stored bytes: a faster wrong answer is not a result;
- not a measurement, so a failure whatever the numbers: a clock level other than the
  baseline's, or a second repeat that read from storage while generating (over 8 MB).

The baseline is this step's run: mean **44.88 t/s**, 16 of 16 outputs the stored bytes.

**`scripts/check.py complete`** (~4 h): `default`, then what `default` leaves out, then `speed`:

| check | by |
|---|---|
| the runtime's logits at 20,000 tokens; the CPU path's at 1,102 | `ds-test --e2e` on cut sets, hashes |
| the request protocol on one engine, with and without speculation | `results/requests/requests_test.py` |
| six sessions against their stored replies; ten single runs on the conversations | `tests/sessions_check.py` |
| sampling: the plain loop; with speculation; on the held-out prompts | `tests/matrix_check.py` on the three matrices, hashes against the stored records |
| `ds-ref`'s output; a 2,731-token prompt from a file | `tests/record_check.py`, one hash each |
| speed | as above |

**Not run as a whole.** `complete` was started and stopped by the person in its 12th check,
to be run overnight; until then 11 checks had passed (`default`'s). Its other parts were tried
one by one (`results/dist/check-speed-complete.txt`): the session comparisons on step 181's
kept outputs (16 of 16, and three wrong pairings refused), the matrix check on one prompt,
the two single-run checks with a control. Two things its first whole run will meet: the CPU
path's logits at 1,102 tokens have no expected hash yet (that check fails until `--store`),
and `tests/sessions_check.py` has not run as a script.

**Not in any run,** by decision: what gives no verdict (the per-layer tables and the other
localizers; the draft against the reference), `ref/check_weights.py` (it reads the checkpoint
over the network), pi on the real server.

**Progress** (the person, during the speed run: its output showed nothing for 36 minutes; one
had to look into the run's directory). `check.py` now prints a line when a check starts, and
for the checks that take minutes it passes their own lines through, indented.

**A mistake of mine in the first speed run:** the limit for "read from storage in the second
repeat" was 1 MB, and one prompt reads 1.1 MB in every second repeat. The run measured for 36
minutes and then said FAIL. The records were kept, so the verdict was computed again from
them with the limit at 8 MB; nothing was measured twice. A check that can refuse a
measurement should be tried on stored measurements before it is trusted with a new one.

**Where the testing stands** (PLAN item 35): four runs, each one command and one verdict, and
nothing to choose per change: `unit` 30 s, `default` 5.5 min, `speed` 36 min, `complete` ~4 h.
What to improve in each is listed in the plan.

## Step 191: the last expected hash for `complete`, and what its logits say against the reference

Step 190 left one check of `complete` without an expectation: the CPU reference path's logits
on the 1,102-token set. Made twice in separate processes (114 s each), the same sha256; it is
in `tests/e2e/expected.txt` now, so the overnight run needs no `--store`.

Before storing it, the file against the reference (`ref/compare_logits.py`):

| | argmax | mean KL | max KL |
|---|---|---|---|
| the CPU reference path, `readme1100` | **4 of 5** | 1.27e-02 | 2.48e-02 |
| the runtime, `readme1100` (step 187) | 5 of 5 | 1.30e-02 | 2.42e-02 |

The one that differs is step 0, the token after the 1,100-token prompt: the reference's two
best logits there are 23.815 (token 769) and 23.734 (token 313), 0.08 apart; our CPU path has
them at 23.475 and 23.717 and so takes 313. The KL of that step (2.5e-02) is of the size of
the runtime's on the same set. `readme1100` is a golden set of the real reference (bf16 with
rounding), against which a correct implementation is 2-10% off per layer by construction
(the reason the fp32 variants exist), and the per-layer table of this path on this set has not
changed since it was stored. So this reads as a near-tie decided by that noise, on a path that
has computed the same since step 174 at least. It is not proven: there is no fp32 variant of
this set to compare with, which is what would decide it.

The hash stored is what the path computes today. It says "unchanged", not "right": that is
all a stored hash can say, and the comparison above is the kind of look `--store` asks for.

**Open:** an fp32 golden set at ~1,100 tokens (the reference, ~10 minutes), to tell the
near-tie from a difference; until then the 4 of 5 stands as an observation.

## Step 192: removing the CPU reference path, 1: the rounding test tests what the runtime calls

The person asked whether the CPU reference path (`ds-ref`, `src/forward.cpp`: the model as ggml
graphs, the first implementation) is needed at all. It is not, for checking the product: the
runtime is compared with the reference's golden sets directly, nothing in `ds-completion`
links it since step 173, and on the 1,102-token set it is the less faithful of the two (step
191). Decision: remove it. Three steps, `scripts/check.py default` after each: this one; then
its checks and `ds-ref`; then its sources.

**First, what would be left testing nothing.** `test-fakequant` compared only the reference
path's graph ops (`src/fakequant_graph.cpp`) with the reference. The functions the runtime
calls on the host (`fq_fp8_host` in the CPU experts, `fq_fp8_split` in the canonical sums) were
not called by any test (a finding of step 182's review). Now the test calls those, and the
scalar fp4 rules put together as the reference does; it links no ggml.

| | before | after |
|---|---|---|
| fp8 | graph op | `fq_fp8_host`; and `fq_fp8_split` (codes times scale) |
| fp4, fp4e4 | graph ops | `fq_e2m1_round`, `fq_e4m3_round`, `fq_pow2_ceil` composed in the test |
| result | 3 x 45,312 values, 0 differ | 4 x 45,440 values, 0 differ |

**A control found a hole in the data.** Two wrong versions of `src/fakequant.cpp`, built
beside the tree:

| the change | before the new rows | after |
|---|---|---|
| ties rounded away from zero (`roundf` for `nearbyintf`) | fp8: **0 differ**; fp4 96 | fp8 64, fp4 96, fp4e4 104 |
| the fp8 scale's floor 1e-3 for 1e-4 | fp8 1,312 | the same |

The fp8 comparison could not see a wrong tie rule: `ref/make_fq_test.py` promised "exact ties
of the e4m3 / e2m1 grids", and its tie rows were e2m1 ties, which under the fp8 scale land on
e4m3 values exactly. Two rows of e4m3 ties were added (blocks whose largest value fixes the
scale, then odd multiples of half a step in several binades), made by the reference; the
45,312 earlier values of each file are unchanged, byte for byte. The reference rounds those
ties to even, as we do.

The runtime's fp4 rounding itself is in GPU kernels and stays covered by the logits checks.
`scripts/check.py unit`: all checks passed (31 s).

## Step 193: removing the CPU reference path, 2: `ds-ref` and its checks

**The checks.** `scripts/check.py default` loses the CPU path's logits at 12 and 202 tokens,
`complete` the ones at 1,102 tokens (stored two steps ago) and `ds-ref`'s output hash.
`tests/e2e/expected.txt` keeps the runtime's four hashes. `default` is 11 checks in 301 s
(13 in 326 s).

**The program.** `apps/ds_completion.cpp` built two programs, chosen by `-DDS_RUNTIME` at 15
places. It builds one now: the sections of the other are gone, with what only allowed for
them: the `Engine*` that `generate_plain` took and never used, the tests for "no runtime"
(`if (rt)`), `--no-quant` (an unknown argument now), the `"experts": null` of a record, the
usage text and the messages that pointed to `bin/ds-ref`. 1,004 lines -> 947. The Makefile
has no `ds-ref` target.

One line of output is kept as it was though half of it is constant now: `# loaded in N s;
prompt N tokens; fake-quant on; N threads` (stored logs and scripts read it).

**Checked.** `scripts/check.py default`: all checks passed. The long prompt from a file with
`--record`: the stored hash; a record still has its ten fields. `--no-quant`: "unknown
argument"; without `--rt`: the message, without the pointer to `ds-ref`.

A mistake on the way: resolving the conditional sections by script left an `else` whose `if`
I had then removed by hand; the build caught it, `check.py` said "the build: no check was
run", which is what that line is for.

What was lost with the program: a way to run the model without GPUs (3.5 t/s). The last commit
that builds it is `bb42f51`; README and QUICKSTART say so where they quoted its speed.

Left for step 194: `src/forward.*`, `src/fakequant_graph.*`, `bin/ds-test` without `--runtime`
and its `--no-quant` golden sets, `bench-cpu-moe`'s use of the graph ops, `src/options.h`.

## Step 194: removing the CPU reference path, 3: its sources and `ds-test`'s CPU mode

**Removed:** `src/forward.cpp`, `src/forward.h` (the model as ggml graphs, the class `Engine`),
`src/fakequant_graph.cpp`, `src/fakequant_graph.h` (the roundings as graph ops): 793 lines.

**`tests/ds_test.cpp`** tested either implementation, chosen by `--runtime` and six
conditional sections; it tests the runtime. Gone: the `Engine` per-layer loop, its end-to-end
run, `--determinism` (two engines compared), `--no-quant`. `--runtime` is required now, and
the program is built by `make HIP=1` only (`make bin/ds-test` says so). 452 lines -> 314.

**Around them:** `src/options.h` loses the rounding switch; the Makefile loses the `REF` list
and `-DDS_RUNTIME` (nothing tests it any more); `bench-cpu-moe` compared the CPU expert kernel
with a ggml graph that used the removed fp8 graph op, so it carries that op itself now (8
lines over `fq_fp8_host`, split over the tasks as before).

**Checked.**

| | |
|---|---|
| `scripts/check.py default` | all checks passed (298 s) |
| the per-layer table, `bin-hip/ds-test -g data/golden/hello-fp32 --runtime`, old program and new | 202 lines, equal but for the time column |
| `bin/bench-cpu-moe --tokens 2 --check-layers 0,20` | runs; ours 6.4e-08 against the double reference, the canonical sums 0 of 5,120 rows differ |
| `bin-hip/ds-test` without `--runtime` | the usage text |

**What the three steps removed** (192-194): about 1,000 lines of C++, one program, 21
conditional sections in two files, four checks. **What they cost:** no way to run the model
without GPUs (`bb42f51` is the last commit with one); the no-rounding golden sets (`-nq`) have
no user now, since only that path could switch the rounding off; `--determinism`. **What is
left of ggml in the tree:** the GGUF reader and tensor metadata (`src/model.cpp`), the
tokenizer through libllama, one benchmark's baseline, and `llama-logits`.

History stays as it was written: the steps, the stored tables of the CPU path
(`results/test-*.txt` without `-runtime`) and `results/dist/after-removal/run.sh`, which names
`bin/ds-test` and `bin/ds-ref`, describe the tree of their commits.

**A mistake on the way.** My edit script stopped at its own sanity check, and the same command
line went on to `git rm` the sources and delete a binary, because the two were joined by a
step that succeeded. Nothing was lost (the deletion was the plan, and git had the files), but
a deletion should not be chained after something that can fail.

## Step 195: the directories, 1: every test under `tests/`

The person: the sources are spread over `apps`, `bench`, `hip`, `server`, `src`, `tests`
(`ref` and `scripts` are apart enough); organize the rest better. Agreed plan, three moves,
each a commit of its own with `scripts/check.py default` after it:

1. every test under `tests/`, its data under `tests/data/` (this step);
2. `hip/` into `src/`: with the CPU reference path gone, `src/` is no longer "what two
   implementations share" but the host half of the one runtime, split from the other half by
   compiler;
3. `bench/` to `tools/`, with `ds_inspect`.

After them a directory says what a file is for: `src/` the engine, `apps/` the product's
programs, `server/` the server, `tests/` what checks them, `tools/` what measures and inspects.

**Moved here** (no file's content changed but for paths):

| from | to |
|---|---|
| `tests/e2e/`, `tests/fq/`, `tests/outputs/`, `tests/speed/`, `tests/long-prompt.txt` | `tests/data/...` |
| `server/test_server.py`, `server/fake_engine.py` | `tests/` (the test finds `server/ds_server.py` from its own place) |
| `results/requests/requests_test.py` | `tests/requests_test.py` (a test that lived among results; its results files stay) |

`scripts/check.py default`: all checks passed (312 s); the request test's header cases
(`--headers-only`): all passed. Older steps and results files name the old paths: they describe
the tree of their commits.

## Step 196: the directories, 2: `hip/` into `src/`

`src/` and `hip/` were split by what compiles them: `src/` builds without ROCm, `hip/` is the
GPU runtime. While there were two implementations of the model, `src/` was also what they
shared. Since step 194 everything in `src/` is the host half of the one runtime, and the split
said how a file is compiled, not what it is for.

All 18 files of `hip/` moved to `src/` (no two names met): the runtime (`rt.*`, `rt_trace.cpp`,
`rt_internal.h`), the draft (`dspark.*`), the expert pool, loader and cache, the GPU kernels
(`kernels.*`, `fp8_gemv.*`, `fp4_moe.*`). `src/` has 34 files. No file's content changed but
for paths in comments. The Makefile keeps the build boundary as it had it: the objects that
need ROCm are built only with `HIP=1`; `-Ihip` is gone. The build directories keep their names
(`bin/`, `bin-hip/`).

`scripts/check.py default`: all checks passed (301 s).

A mistake on the way: the replacement of `hip/` by `src/` in the sources also rewrote
`#include <hip/hip_runtime.h>`, ROCm's own header. The build said so at once.

A further split inside `src/` (the arithmetic kernels apart from the runtime that drives them)
is possible at this size and was left: the include directions have not been checked for a
clean cut.

## Step 197: the directories, 3: `bench/` is `tools/`, with `ds_inspect`

`bench/` renamed to `tools/` (its 12 files keep their names, and the programs theirs:
`bench-kernels`, `bench-cpu-moe`, ...), and `apps/ds_inspect.cpp` moved there: it inspects, it
is not part of the product. `apps/` now holds the product's two programs only
(`ds_completion.cpp` with `record.h` and `think_view.h`, and `fp8pack.cpp`).

`scripts/check.py default`: all checks passed (301 s). `bin/ds-inspect -m $M` and
`bin-hip/bench-kernels --bitwise` run from the new place.

**The tree after steps 195-197:**

| directory | what | the Makefile's group |
|---|---|---|
| `src/` | the engine: loader, runtime, kernels (CPU and GPU), expert pool / loader / cache, the draft, sampler | (libraries) |
| `apps/` | the product's programs: `ds-completion`, `fp8pack` | product |
| `server/` | `ds_server.py`, `pi-models.json` | product |
| `tests/` | every test, C++ and Python; `tests/data/` what they compare with | tests |
| `tools/` | the benchmarks, `ds-inspect` | tools |
| `ref/`, `scripts/` | the official reference's side; the runners and readers | as before |

Three pure moves; no arithmetic and no output changed.


## Step 198: `complete`, the first whole run

`scripts/check.py complete` on `f86fef9`, started after a reboot (clock set, level 6), 15:01 to
21:44 (`results/dist/check-complete-first.txt`). **16 of 18 checks passed, 2 failed; 6 h 43 min**
against the ~4 h estimated.

| check | result | time |
|---|---|---|
| unit, the logits at 12 / 202 / 1,102 tokens, outputs | ok | 10 min |
| the logits at 20,000 tokens | ok | 9 min |
| requests, with speculation and in the plain loop | ok | 14 + 15 min |
| sessions: six, and ten single runs | ok | 86 min |
| sampling, the plain loop | ok | 23 min |
| sampling, with speculation | **FAIL**: 15 of 15 hashes the stored ones, one run aborted at exit | 78 min |
| sampling, the held-out prompts | ok | 84 min |
| the long prompt | ok | 48 s |
| speed | **FAIL**: the first run crashed, no verdict | 83 min |

The checks written in step 190 and never run whole (sessions, the three matrices, the 20,000-token
logits, the long prompt) worked as written. No output differed from its stored one anywhere.

**Failure 1: the exit abort again.** `s1-n5 cpp-matrix` generated its 300 tokens, wrote its
record (the stored hash), and aborted after `main` with `free(): invalid pointer` in
libhsa-runtime64's shutdown: steps 93, 96, 101. `run_matrix.py` counts the exit code, so the
check failed with all its hashes right.

**Failure 2: a segfault at the first load, new.** The speed check's first run died of SIGSEGV
before generating: thread `load-die1`, in `load_stage_create` (each die's loader thread
allocates its staging buffers there: `hipHostMalloc`, `hipMalloc`), the stack ending in
libhsa-runtime64 inserting into a `std::map`. The check stops at "a run failed" and compares no
speeds. From the 15 records, by hand: the second repeat's mean **44.81 t/s against the
baseline's 44.88 (-0.16%)**; seven prompts -0.3% to -1.4%, cpp-matrix +4.2%; the two repeats'
outputs the same on the seven prompts that have both.

**The two crashes may be one.** The exit abort is a `free` at `+0x6f423` of libhsa-runtime64,
the segfault an insert at `+0x6f0c0`: 0x363 bytes apart. The loader threads of dies 1-3 start
together and all allocate through HIP at once. If the runtime's map does not stand that, a
damaged tree fails either at an insert (once, today) or when it is freed at exit (the abort
seen since step 93). A hypothesis: not reproduced, the libraries are stripped. Its test is
cheap: the stages created one at a time, and many starts.

**Why 6.7 hours: the registration.** It took 284.6-284.8 s in every engine start of this boot
(step 189: constant within a boot, 116 / 139 / 119 s in three boots). "Loaded in" is 297-299 s
in all 31 records of the last two checks. The sessions (16 starts), the two speculation
matrices (15 and 16) and speed (16) are 5.5 of the 6.7 hours, most of it this.

**What the run says about the checks themselves:**
- a run that crashes after `main` with a complete record of the right hash fails its matrix;
  whether that is a failure or a warning is to be decided;
- the speed check loses its whole verdict to one failed run, here one of the warm-up repeat;
- `complete`'s time depends on the boot by a factor of 1.7 through the registration.

Next: the registration, why a boot can be 2.5 times slower, and what removes the wait.

## Step 199: the slow registration is the page cache's layout

Step 198's boot registered the expert tensors in 285 s per start, step 189's in 116. Why
(`results/register/page-cache.txt`)?

**It is the machine's state.** Step 189's probe, which registers 6 GiB of one shard and has
nothing of the engine in it, gave 0.93-1.06 GB/s in this boot where it gave 2.1-2.9.

**Half of the time nothing runs.** Over the probe's 26.5 s the calling thread is 8.2 s in the
kernel and the kernel's workers of the GPU's page-table queue 4.6 s; the rest is waiting for
the GPU side.

**How the files came into the page cache decides it.** In this boot nobody had read the model
with `cat`: the checks' own page faults filled the cache, 16 threads, experts in the order
tokens route to them. One shard dropped from the cache (`posix_fadvise(DONTNEED)`, no root
needed) and read back with `cat`: the probe on it **1.0 -> 4.2 GB/s**. The whole model the
same way (188 s for the `cat`), then one engine start:

| | registered in | loaded in |
|---|---|---|
| the cache as the checks' page faults left it | 284.6 s | 297.5 s |
| after dropping the files and one sequential read | **75.1 s** | **87.7 s** |

75 s is faster than any boot before (116, 119, 139 s): those caches were mixtures.

The reading that fits, not measured (the pages' frame numbers are root's to see): a sequential
read into free memory gets physically consecutive pages, and the driver maps consecutive
pages to the GPU in large pieces, scattered ones page by page.

What follows:
- step 189's "constant within a boot, different between boots" is this: the cache is filled
  once per boot, and how it was filled stays;
- QUICKSTART's `cat` before a timed run now has a second reason, and after a cache filled
  otherwise it needs the drop first (a `cat` of cached files moves nothing);
- `complete`'s 63 engine starts at 210 s less each are 3.7 of step 198's 6.7 hours.

Next (to decide): a script that drops and re-reads the model, run by `check.py speed` and
`complete` at their start; the engine saying so when it registers slowly; and, as before,
loads before the registration is complete.

## Step 200: the load, measured phase by phase, and what a new design could reach

Before changing anything about the load: where its time is, and what the machine allows
(`results/register/load-study.txt`). The person: knowing what we know now, how would the model
be loaded as fast as possible, the placement of the experts being what it is?

**A start today, with a well-filled page cache:**

| phase | time | what |
|---|---|---|
| start, files parsed and mapped | 1.3 s | 1.1 s of it mapping in the CPU experts' pages |
| dense fp8 weights to GPU 0 | 2.4 s | 6.41 GiB at 2.8 GB/s |
| small weights, the draft | 2.3 s | 2.3 GB |
| 6,097 experts to the four dies | 7.0 s | 114.6 GB at 18.5 GB/s; one thread per die, sequential after the dense weights |
| **"loaded in"** | **12.9 s** | |
| registration, in the background | 75 s (285 s with step 198's cache) | the cache's loads wait for it |
| exit | 4.5 s | |

**The bus.** Two cards, each on one PCIe 3.0 x16 slot with two dies behind a switch. Step 30
measured 9 GB/s to one die and 27 GB/s to four (13.5 per card), from a pinned buffer or from
registered memory alike. The placement puts 57 GB on card A (dies 0 and 1, with the dense
weights) and 66 GB on card B: **4.2 s and 4.9 s at the bus rate**, against 12.9 s. The upload
is 5.35 GB/s per die: bound by its one thread, not by the bus; and the dense weights at 2.8
GB/s and the draft at 0.3 GB/s are host work, not transfer.

**Registration of our own memory** (`reg_anon`): 4.8 GB/s with 4 KiB pages, **9.7 GB/s with 2 MB
huge pages** (page cache: 1.0 to 4.2, step 199). A private copy of the experts does not fit
beside the model's page cache (797 GB of 755), so a copy must outlive the process to pay:
shared memory with huge pages, which is root's to switch on here.

**What is needed when:**
- to generate at all: the dense weights on GPU 0 (8.7 GB) and the experts readable by the CPU
  kernel, which they are as soon as the files are mapped;
- for full speed: the placement's experts in their slots (114.6 GB over the bus);
- for the cache to adapt: loads, which today wait for the whole registration, though the
  loader has a path that needs none (a host copy to a pinned buffer; step 30: the same rate,
  2-3 times the CPU per load).

So the three are separable, and today's load does them in sequence and makes the last wait.
The design proposed to the person: the cache's loads from the first token (the copying path
until a piece is registered); the upload at the bus rate, the dense weights at the same time;
the registration made short by the cache script (step 199) and, if wanted, by a huge-page
copy. Nothing built in this step.

Written up as plan item 36 ("The load" in `docs/plan.md`: steps A to D with what each is
expected to give and its check). The person tests by hand before any of it starts.

## Step 201: the registration and the stalls on die 0, studied

A day of probes, no engine change; the whole of it is `docs/registration-and-stalls.md`, the
probes and outputs `results/register/1124/`. The person's questions: why does the registration
take minutes, can it be made faster or avoided; and why did step 86's rule (no loads into die
0) help.

**The registration** writes each die's page tables (8 bytes per 4 KiB page, a 2 MB entry where
512 pages are consecutive): for the 289 GB up to 565 MB per die, measured 330 MB (cat-filled)
to 540 MB (fault-filled) of the 0.75 GB the engine leaves free. 6 GiB in 64 MB pieces:

| | cat-filled | fault-filled |
|---|---|---|
| one `hsa_amd_memory_lock`, one die | 0.04-0.11 s | 0.24 s |
| one call, four dies | 0.26 s | 0.89 s |
| `hipHostRegister` | 0.8-0.9 s (7-8 GB/s) | 2.24 s (2.9 GB/s) |

HIP locks once per device per piece (a shim under it counted the calls), which costs 2.5-3.4
times one call for four dies; the work is linear in the dies; the layout is a factor of 3.4.
The cards' BAR stays at 256 MB (the resize to 32 GB fails at boot), so the driver probably
writes page tables through the GPU's queue: a lock for one die waits longer while the other die
of its card receives a copy (0.26-0.30 s against 0.10), not for the other card. Not helped by:
a lock for all dies before `hipHostRegister` (0.44 vs 0.86 s); copies from memory HIP does not
know (pinned again per copy); a lock per expert (3.2 ms, ~240-300 loads/s). What works in a
probe: one lock for dies 1-3 and `hsa_amd_memory_async_copy` into HIP's memory: 12-12.7 GB/s
to one die, 25 to four, 0.63-0.67 ms of CPU per load against 1.43, the bytes equal;
extrapolated, 289 GB in ~10-31 s against ~39-100. Die 0 is registered like the others though
nothing is loaded into it.

**The stalls** (the engine in a scratch copy with step 86's rule off, under `rocprofv3`;
cpp-matrix, 150 tokens). Mean time per kernel on die 0's main stream, by the load copy in flight:

| | copy to die 0 | to die 1 only | none on this card |
|---|---|---|---|
| the load as it is (two runs) | 47.8, 47.9 us | 22.7, 23.0 | 21.4, 21.6 |
| unpack kernel skipped on die 0 | 47.3 | 22.2 | 21.5 |
| pinned path on die 0 | 48.9 | 25.4 | 21.5 |

With a copy to die 0 in flight (15-16% of the time) a third of the kernels take 60-100 us
whatever their normal time; the hold-ups come about every 93 us (57% of 8,426 intervals between
80 and 100 us) and hit kernels of 25-50 us 77% of the time, those under 6 us 6%. Not the unpack
kernel, its stream, the source memory, die 0's own small copies, an idle queue, or the die's
other streams. A benchmark of plain kernels with the same copies shows only a per-launch tax of
a few us, equal for die 0 and die 1 and absent for the other card and for device-to-host
copies: that part (the card's link) is understood and is the 6% from die 1; the 93 us is not.

**The CPU's experts** run 26% (chat) and 39% (code) of a generation's time, 46% right after a
long prompt, 92% of a 2,731-token prompt; the loader as pinned loads would move 13.6-22.3 GB/s.

Recommended (the report, "Recommendations"): the sequential read; the engine measured with
pinned-only loads; if the registration stays, below HIP for dies 1-3; die 1 as the last choice
for a load; the reserve stays 0.75 GB; step 86's rule stays; a kernel-side trace of a copy to
die 0. Decided: nothing yet.

## Step 202: the kernel's side of the registration and of the stalls

With `perf_event_paranoid`, `kptr_restrict` and the trace directory opened by the person for
this boot (`results/register/1124/kernel-side.txt`; the report's addendum).

- **The registration** runs in the driver's shared-virtual-memory path
  (`svm_range_validate_and_map`): its own loop 28% of the call's CPU time, the GPU page tables
  30%, a DMA mapping per page 19%, finding the pages 11%. The page tables go through the copy
  engine's queue: 854,000 jobs for the engine's 289 GB in 64.5 s, one per 75 us. So step 201's
  inference holds, and the registration's time is the number of those jobs.
- **The stalls:** sampled, the host is the same with loads into die 0 (50.24 t/s) and without
  (54.46): no driver function above 0.01%. In trace events on the profiler's clock a held-up
  kernel has no copy-engine interrupt or other event inside it (1-5% of 2,769); the copy engines
  interrupt once per copy. The load's copy in 256 KB or 64 KB pieces: the same hold-ups.

The hold-up is inside the card. Step 86's rule stays the answer; the cause stays open.

## Step 203: pinned-only loads, the reserve, and the model on huge pages, measured

Three measurements for the load's new design (plan item 36), none a change of the engine: a
scratch build with environment switches (`results/pinned/1124/`, its `README.txt` has every
table).

**Pinned-only loads.** No registration; every load through the pinned buffer, from the first
token. The 8 held-out prompts, 2 repeats, the second one read; all outputs the stored bytes.

| | registered, `--cache-wait` | pinned | pinned, 200 loads/s | registered, no wait |
|---|---|---|---|---|
| generation, mean | 44.89 t/s | 41.95 (-6.6%) | 39.93 (-11.1%) | 29.54 (-34.2%) |
| expert uses on GPUs | 84.6% | 84.0% | 79.7% | 60.4% |
| time in verify steps | 5.65 s | 6.02 s | 6.34 s | 9.14 s |
| loaded in | 75.1 s | 12.8 s | 12.8 s | 12.8 s |

- Pinned loads adapt the cache as well as registered ones; the loss is in the verify steps.
- A lower rate is worse: the cache adapts too slowly.
- Without `--cache-wait` a short run gets no loads at all (they wait for the registration) and
  is a third slower. Pinned loads are 42% faster than that.
- On the 2,731-token prompt pinned loads cost nothing: prompt 88.4-89.5 against 89.0-89.7 t/s,
  generation 32.4-32.7 against 30.8-33.0. Step 201's trace had the CPU's experts busy 92% of
  that prompt, so "the copy competes with the CPU's kernel" does not explain the 6.6% of the
  short prompts by itself. The mechanism is open.

**The reserve.** Without registration there are no page tables on the cards. With 0.3 GB
reserved per die in place of 0.75, 96 more experts fit (6,193): uses on GPUs 84.37% against
84.10%, speed -0.3% and +0.2% in the two repeats: nothing. At 85% coverage the marginal slot
is nearly worthless; a model the GPUs cover less of would be different.

**Huge pages.** 6 GiB of a shard copied to 2 MB pages of the hugetlb pool (a memfd, mapped
shared and read-only, as the engine maps a shard):

- registering it works with this driver, through HIP at 7.8-8.6 GB/s (2.9 on this boot's page
  cache) and below HIP for four dies at 11.3-13.3 (7.0): 289 GB in 34-37 s or 22-26 s. I had
  expected about 10 s below HIP; the driver still maps 4 KiB at a time for DMA.
- the page tables on the cards: 0-2 MB per die for 6 GiB, against 11-13 MB.
- HIP's direct copy from it: 12.8 GB/s, the bytes equal. The CPU's kernel: the same speed.
- llama.cpp's GGUF reader takes a file in the pool (tried on shard 1, which has no tensors).

Not tried: reserving 474 GiB after a boot, and a shard with tensors in the pool.

Decided by the person: understanding before percent. Next, the mechanism of the pinned loads'
cost (the CPU expert call by phase, the memory controller's counters), since a larger model
may leave no choice but pinned loads.

## Step 204: the model's page cache prepared before the checks

The first change of a round on the testing process (plan item 35; the person, 2026-11-25:
keep the four runs and their coverage, make each faster and a check easier to add). Reviewed
first: `complete` starts the engine 69 times with `--cache-wait`, and every such start waits
for the registration of the expert tensors: 5.7 of the 6.7 hours of step 198. Two changes were
chosen to begin with: the registration never at its slow rate (this step, C1 of plan item 36),
and many checks on one engine (the steps after it).

**What was built.**

- `tools/reg_probe.cpp` (`bin-hip/reg-probe <model>`): registers a sample of what the loader
  registers (the same tensors, 64 MB pieces and flags; every k-th piece, 4 GiB in all) and
  prints a rate per shard and the seconds the whole registration would take. 6 s.
- `scripts/model_cache.py`: reads into the page cache what is not there (one file after
  another, sequentially), runs the probe, and drops and reads again a shard that registers
  below 2 GB/s, when the run's starts would wait longer for it than the reading takes
  (`--waits N`). `--status` only looks.
- `scripts/check.py default`, `speed` and `complete` call it after the build, with 1, 16 and
  69 starts. It is a preparation: it prints its lines and has no verdict.

**Measured** (`results/register/1125/cache-prepare.txt`), in a boot of 20 minutes:

- The page cache empty: 474 GiB read in 160 s (3.2 GB/s), then the probe: 6.0-6.4 GB/s by
  shard, 46 s for the registration.
- The engine right after it: "288.8 GB of expert tensors registered in 37.8 s", 7.6 GB/s. The
  fastest in any stored result (75.1 s was, step 199). The probe reads ~25% low here: it
  registers scattered pieces, the engine consecutive ones. In step 199's slow boot the two
  agreed at 1.0 GB/s.
- One shard brought in by page faults (16 threads, random blocks): 3.1 GB/s. Not step 199's
  1.0: here the faults filled memory that was free and whole.
- **A drop and a second read do not give back a boot's rate.** A first version of the rule
  read again any shard slower than the boot's best. It took the fault-filled shard (3.4 -> 4.1
  GB/s) and, on the probe's scatter (6.2 against 6.5), a good one: 6.2 -> 3.1 GB/s. So a
  second read gives 3-4 GB/s whatever the shard had (step 199: 4.2, and 3.85 for the model),
  and only a read right after a boot gives 6 and more. The rule now acts below 2 GB/s only and
  counts its gain against 3 GB/s. The state it is for (1 GB/s) was not made again today.
- `scripts/check.py default` with it: the preparation 6 s, "ready" after 68 s (the probe said
  59 s of registration), 259 s in all against ~5.5 min in the boots before.

**Also found by that run:** the server test failed once in a log line check. Two threads of
`server/ds_server.py` wrote log lines at the same moment and the lines mixed, because
`print` writes its arguments one by one. `log()` now writes a line in one call. It is rare
(1 of the 19 runs kept in `data/check/`; 6 of 6 pass before and after the change), so the
runs do not show the fix.

**What it means for the times.** In step 198's state every start waited 285 s; with the rule
a slow shard is read again and a start waits ~75-95 s. Right after a boot, with nothing
cached, the read gives ~40-55 s. `complete`'s 69 starts: 5.5 h, ~1.7 h, ~1 h of waiting.

Next: the checks on one engine (a library for a `--requests` engine and a table of cases),
the held-out sampling matrix first.

## Step 205: checks as cases on one engine; the held-out sampling matrix first

The second change of the round (step 204 has the review). A process per check is 13 s of load
and 40-285 s of registration for ~10 s of generation, and most of what the matrices vary
between runs can vary between requests of one engine: `n`, the temperature, top-p, the seed.
What cannot: the placement, the cache, the draft and speculation, `--spec-n`.

**What was built.**

- `tests/engine.py`: what checks on a `--requests` engine share. The files' paths; `CONFIGS`,
  the named configurations (what a request cannot change; one so far, `full`: the fastest
  settings); `Engine` (start, `request()`, `close()`; the engine's own lines kept in a file);
  the held-out prompts and their rendering; the hash of a reply's ids.
- `tests/cases_check.py default|complete [--store]`: a table `CASES` of (run, configuration,
  key, request fields, prompt, reference). All cases of a configuration go to one engine. A
  reply must be the ids stored under its key in `tests/data/cases/expected.json` (ids, so a
  failure names the first token that differs), and, where the case names a reference, hash to
  the `output.hash` of a stored record of a single run in a fresh process. `--store` refuses a
  reply that is not its reference's. An engine that dies fails its case and is started again
  for the next; an engine must exit with code 0.
- The first cases: the eight held-out prompts sampled (temperature 1, top-p 0.95, seed 1) with
  speculation and the cache, their references the records of step 151. In `scripts/check.py
  complete` they take the place of the matrix `results/sampler/spec-heldout.matrix` (16
  processes). Its eight greedy runs are not made cases: `outputs` (in `default`, so in
  `complete`) and `speed` run the same prompts with the same settings.

**Measured** (`results/dist/cases-first.txt`):

- The eight replies hash to the eight single runs' records. 2 min 14 s, of it 69 s the start;
  the matrix took 41 min at step 181 and 84 min in step 198's boot.
- That it fails when it should: with one stored id changed and the engine killed during the
  second case, the case in flight failed ("the engine ... is gone (exit code -9)"), the engine
  was started again, the other cases ran, and the changed id was named ("differs from what is
  expected at token 17 of 300").

**What `complete` no longer has:** sampled runs with speculation in a process of their own on
five of the eight prompts. The other three stay, in `results/sampler/step151/spec.matrix`
(with the flags on the command line). `complete` as a whole was not run with the change; its
other checks are untouched. Its starts that wait for the registration: 69 -> 54.

`tests/outputs_check.py` and `tests/requests_test.py` still carry their own copies of what
`tests/engine.py` has (the first until step 206). Next: `outputs`' requests as cases of `default`, so that `complete`
starts the `full` engine once for both; then the other two sampling matrices and the ten
single runs of the sessions check.

## Step 206: the outputs check's requests as cases of `default`

The second move of step 205's table. `tests/outputs_check.py` (step 188) started an engine with
the fastest settings and sent it twelve requests; `tests/cases_check.py complete` started the
same engine again for its eight. Now the twelve are cases of the `default` run, and `complete`
runs its cases on that one engine.

**What changed.**

- A case got two more things it can say (`tests/cases_check.py`, `case()`). A reference is now
  any function that gives the hash a reply must have: the project's reference for a greedy
  held-out reply (`results/record/reference/heldout-output.tsv`), a stored single run's record
  (step 205), or another case's reply in the same run, whole or its first ids. And conditions on
  the reply's `prompt` and `end` lines: `stop=length`, `how=continue`, `kept>0`. Prompts: a
  held-out one (with its own `n` or another), one chat turn, or "the prompt of that case, its
  reply in this run, and a next user turn".
- `default`'s 14 cases, all on the configuration `full`: the eight held-out prompts greedy (the
  reference's hashes); two sampled (the single runs'; these two were step 205's cases of
  `complete` and moved to `default`); geometry with `n=5` (the first five ids of its full
  reply, `stop=length`); a chat turn; a second turn that goes on from the kept context
  (`how=continue`, `kept>0`); the same on an empty context (`keep=0`: `how=empty`, `kept=0`,
  the reply of the one before). `complete` adds the other six prompts sampled: 20 cases.
- `tests/outputs_check.py` keeps what a request cannot be: the one interactive session (`-i`) in
  a fresh process, against `results/chat/think/th20.out`. It is a check of its own in
  `scripts/check.py` ("session"), after "cases".
- The expected ids moved from `tests/data/outputs/expected.json` to
  `tests/data/cases/expected.json` under the cases' keys, by a script and not by `--store`: the
  two sampled replies were already there from step 205 and are equal in both files; `n5` and
  the empty-context turn, which the old check compared only within a run, are stored as what
  they must equal.

**Measured** (`results/dist/cases-default.txt`):

- `tests/cases_check.py complete`: 20 of 20 cases pass against the ids the old check stored;
  3 min 13 s, of it 68 s the start.
- `scripts/check.py default`: all checks passed, 256 s (259 s at step 204 with the old check):
  the same one start, so no faster. The cases 149 s, the session 20 s.
- That it fails when it should: with three stored ids changed by one, exactly those three cases
  fail and each names the token ("differs from what is expected at token 2 of 345 (got 3287,
  expected 3288)"). The two cases whose reference is another reply of the run (`n5`, the
  empty-context turn) are also held to their stored ids, as the others.

What it gives: `complete` starts the `full` engine once where it started it twice (53 starts
that wait, from 54; about two minutes), and the table now carries every kind of thing the old
check did, so the checks to come need no new machinery for references or conditions. Not run:
`complete` whole; a condition that fails on a live reply (`holds()` was tried on values by
hand).

Next: the two sampling matrices on three prompts (`results/sampler/step151/spec.matrix`,
`results/sampler/plain.matrix`; 33 processes), which need configurations beside `full`:
`--spec-n 5`, the plain loop, the plain loop on another placement, the plain loop with the cache.

## Step 207: the two 3-prompt sampling matrices as cases

The third move into step 205's table, and the first that needs configurations beside `full`.
`complete` ran `results/sampler/plain.matrix` (18 processes) and
`results/sampler/step151/spec.matrix` (15 processes) on three prompts through
`tests/matrix_check.py`: 53 min at step 181, and 18 of the 33 starts wait for the registration.

**What changed.**

- Four configurations in `tests/engine.py`: `spec-n5` (the fastest settings with `--spec-n 5`),
  `plain` (the plain loop on `placements/study30.txt`), `plain-oracle` (on
  `placements/oracle-concurrency.txt`), `plain-cache` (the plain loop with the adaptive cache).
- 27 cases of `complete`, each on tcp-udp, cpp-matrix and geometry, each with the matrix's
  stored record as its reference: on `full`, seed 2 and top-p 1 (6; the matrix's greedy and
  seed-1 runs on `full` are cases since steps 205-206); on `spec-n5`, seed 1 (3); on `plain`,
  greedy (the project's reference), seed 1, seed 2, top-p 1 (12); on `plain-oracle` and
  `plain-cache`, seed 1 (3 each). `complete` has 47 cases on five engines.
- `scripts/check.py complete` no longer runs the two matrices. Two of their runs stay as
  processes, through `tests/record_check.py` with the stored hashes: seed 1 with top-p 0.95 on
  the fastest settings (`--chat -p`), and seed 1 with top-p 1 in the plain loop (`--think -p`).
  They are there for what no request passes through: the command line's `--temp`, `--top-p`,
  `--seed` and `-p`.
- `tests/matrix_check.py` and the matrix files stay, for running a matrix by hand
  (docs/testing.md 3.3); no fixed run uses them now.

**Measured** (`results/dist/cases-matrices.txt`):

- `tests/cases_check.py complete --store`, then without it: 47 of 47 both times, 11 min 20 s.
  `--store` wrote 27 new keys, each only because its hash is the matrix record's. So one seed
  gives one reply across the plain loop, another placement, the cache, speculation and
  `--spec-n 5`, on engines that answered other requests before (e.g. tcp-udp, seed 1:
  `92a19b9a44f4e8f7` on all five).
- By engine: `full` 236 s (26 cases; 68 s the start), `spec-n5` 98 s (67 s), `plain` 178 s
  (12 cases; 10 s), `plain-oracle` 62 s (10 s), `plain-cache` 106 s (65 s). The plain engines
  start in 10 s: without the cache nothing is registered.
- The two fresh runs: 82 s and 28 s, both the stored hashes.
- In `complete`: about 8 min of cases (the four new engines and six more requests on `full`)
  and 2 min of fresh runs where the matrices took 53 min; starts that wait for the
  registration 53 -> 38.

**What `complete` no longer has:** a process of its own for 31 of the 33 runs. What a process
checks beyond a request is the command line's sampling flags (kept, two runs) and a start from
nothing for each setting; the references remain the single runs' records. Not run: `complete`
whole. No new negative control: the comparison is step 206's code, which was shown to fail.

Next: the ten single runs of `tests/sessions_check.py` ("a session's reply k equals a single run
on the conversation before it"), which are greedy runs on the `full` settings with a prompt from
a file; then `tests/requests_test.py` on `tests/engine.py`.

## Step 208: the sessions check's ten single runs as cases

The fourth move into the table. `tests/sessions_check.py` ran six interactive sessions and then
ten processes with `-f`: the conversation before a reply as one raw prompt, which must print
that reply ("a session's reply k equals a single run on the conversation before it", steps
108-109). Ten starts that wait for the registration, 24 min at step 181.

**What changed.**

- A case can check its reply's bytes (`text=`), beside its ids: `session_reply(stored, k)` says
  they are reply k of a stored session's file. And a prompt can be a file (`('file', path, n)`):
  its text after BOS, as `-f` gives it to the engine.
- Ten cases of `complete` on `full`, `full/single/<session>-<k>`, on the stored conversations
  (`results/chat/whole*.txt`, `results/chat/think/<tag>-ref<k>.txt`); replies of 12 to 2,500
  tokens. `complete` has 57 cases.
- `tests/sessions_check.py` keeps the six sessions (its `is_reply()` is what the cases use).
- `tests/cases_check.py --only KEY-PREFIX` runs the cases whose keys start so: new cases alone.

**Measured** (`results/dist/cases-singles.txt`):

- The ten cases alone, `--only full/single --store`: ten of ten are the sessions' replies byte
  for byte; 3 min 4 s, of it 69 s the start. On the engine `complete` starts anyway they add
  about 2 min where the ten processes took 24.
- The first try failed nine of ten, and that is this step's negative control, though not a
  planned one: my case sent the file's text without BOS, which the command line puts before it
  (`apps/ds_completion.cpp`, raw mode). The nine replies differed from the sessions' and were
  refused by `--store`. The tenth passed: at `-n 12` the reply was the same twelve tokens without
  BOS. So that one case would not notice a missing BOS; the 200-token case of the same
  conversation does.
- `tests/cases_check.py complete`: 57 of 57, 13 min 7 s (`full` 343 s for 36 cases).
- `tests/sessions_check.py` with the six sessions: six of six, 9 min 42 s (45 min with
  the ten runs at step 190's estimate).

`complete`'s starts that wait for the registration: 38 -> 28 (69 at the start of the round).

**What `complete` no longer has:** the path from `-f` to the prompt, ten times. It keeps it
once: the long prompt from a file (2,731 tokens, `tests/record_check.py`). Not run: `complete`
whole.

Next: `tests/requests_test.py` on `tests/engine.py` (it starts the `full` engine and the plain
one again for what the cases now hold: the held-out prompts greedy and sampled against single
runs); then the whole of `complete` once, overnight.

## Step 209: the request test on `tests/engine.py`

The last of the copies step 205 named. `tests/requests_test.py` had its own paths, prompt
rendering, hash, reading of the held-out prompts and engine command line; it now imports them
from `tests/engine.py`, and its two engines are the configurations `full` and, with `--no-spec`,
`plain-cache`. 28 lines out, 6 in; no check changed.

It stays a program of its own and not cases: it is one scenario in which the order is the
check (errors, cancels by a signal, a saved point set by one request and used by the next,
then "the single run's reply after all that"), and it reads the engine's stderr. Its held-out
replies repeat cases on purpose: they are sent between the errors and the cancels.

**Measured:** `python3 tests/requests_test.py`: 67 checks, all passed, 10 min 24 s (67 in the
stored run, `results/requests/requests_test.txt`); `--no-spec`: 67, all passed, 11 min 10 s;
`--headers-only`: passed. No results file: the outputs say what the stored ones say.

Where the round's second part stands: every reply that `complete` compared with a stored one in
a process of its own is a case, except what is kept on purpose (the six sessions, the speed
check's 16 runs, two sampled runs and the long prompt for the command line). Starts that wait
for the registration: 69 -> 28. Still to do: `complete` whole, once, for its new time.

## Step 210: `complete`, whole

The run steps 205-209 each left as "not run": `scripts/check.py complete` from its first check
to its last, at `1d3c82f`, no change to the code. Right after a boot (09:48), the clock set to
level 6 first, the page cache empty at the start.

**Measured** (`results/dist/check-complete.txt`, the run's whole output): all checks passed,
exit code 0, 4,320 s = 72 min. The whole run of step 198 took 6 h 43 min, in a boot where a
start waited 285 s and with 69 such starts; the plan's estimate was ~4 h.

| part | time |
|---|---|
| the model read into the page cache, 473 GiB at 3.3 GB/s; the probe: 47 s to register | 156 s |
| `unit`: the rounding ops, the sampler, top-k, the batched kernels, the server | 31 s |
| the logits at 12, 202 and 1,102 tokens | 52 s |
| 57 cases on five engines (ready after 54, 46, 10, 10 and 44 s) | 734 s |
| one session in a fresh process | 21 s |
| the logits at 20,000 tokens | 498 s |
| the request test, with speculation and in the plain loop | 605 s, 647 s |
| six sessions | 461 s |
| two sampled runs from the command line | 62 s, 28 s |
| the long prompt from a file | 47 s |
| `speed`: 16 fresh processes | 980 s |

`default` is the first 16.6 min of it, 2.6 min of that the reading after the boot.

**Speed:** the second repeat's mean 44.84 t/s against the baseline's 44.88 (-0.1%: the same
within 2%), 16 of 16 outputs the stored bytes, nothing read from storage while generating in
either repeat. By prompt -1.6% (py-lru) to +4.5% (cpp-matrix: 54.89 against 52.54; the
baseline's own first repeat was 54.90, so that stored value looks low, and it is left as it
is). `speed` took 980 s against 2,138 s at step 190: the records' `load_s` is 45.9-48.1 s per
start (749 s of the 980), where a start took ~135 s then. So the page cache's state decides
`speed`'s time, as step 204 measured for one start.

**What the times hold for:** a boot where the model was read once, sequentially. In the boots
of steps 189-190 a start waited 105-140 s; `complete` has 28 waiting starts, so by that
arithmetic 27 to 43 minutes more there. Not measured.

With this the second part of the testing round is done (steps 205-210). Of what is left to
make faster, `speed` is the largest part that starts processes: 16 of the 28 waiting starts,
980 s of which 749 are loads. Next by the plan: `speed` on one engine, to be shown equal to
fresh processes within the 2% first (an idea); loads from the first token (item 36, A).

## Step 211: prompt processing against generation, today

A new round on the prompt (branch `dsprefill`), started by measuring: no change to the code.
The last numbers were step 68's (93 t/s fast, 63 with `--canon`, 1,989 tokens).

**Runs** (`results/prefill/1201/run.sh`, `run.txt`, `runs/`; one process each, two repeats; the
first 6,000 and 20,000 bytes of `prompts/ds-completion-readme-ddf9b43.md`, 128 tokens generated):

| | fast | `--canon` |
|---|---|---|
| prompt, 1,989 tokens, the plain loop on `placements/study30.txt` | 100.9, 96.0 t/s | 68.3, 69.2 |
| prompt, 6,106 tokens | 104.2, 104.0 | 80.7, 79.7 |
| plain generation after it | 22.0-22.7 | 22.2-23.0 |
| prompt, 1,989 tokens, the fastest settings (cache, speculation) | 93.1, 93.2 | 68.7, 68.4 |
| generation after it, the fastest settings | 30.7, 33.5 | 34.5, 34.5 |

So a prompt token costs between a fifth and a third of a plainly generated one, and half to a
third of one generated with the fastest settings. The `--canon` outputs of the plain and the full
runs are the same bytes. Faster than step 68's by 3-10%; not attributed to a step (98's
compressor projections are one candidate).

**Profiles** (`runs/plain-*-prof-*.err`, `--profile`, which costs 1-4% here):

| per prompt token | fast, 1,989 | `--canon`, 1,989 | fast, 6,106 | `--canon`, 6,106 |
|---|---|---|---|---|
| the host computing CPU experts | 9.2 ms | 13.8 | 8.6 | 11.6 |
| per (token, expert) pair on the CPU | 0.095 ms | 0.143 | 0.106 | 0.143 |
| pairs on the CPU | 40.1% | 40.4% | 33.7% | 34.0% |
| die 0's own work | 6.8 ms | 7.6 | 7.4 | 8.3 |
| die 0 waiting for the CPU's experts | 3.2 ms | 6.9 | 2.3 | 4.3 |
| wall | 10.2 ms | 14.8 | 10.0 | 12.9 |

Die 0's work per token (fast, 1,989): attention core 1.93 ms, attention output 1.35, indexer
0.83 (1.16 at 6,106), shared expert 0.70 (1.76 with `--canon`), q 0.52, compressor 0.38, hc 0.28,
the sum of experts 0.25, router 0.17, engram 0.16, the rest 0.2. A plain generation step in the
same runs: ~50 ms profiled, of it CPU experts ~21 ms (95 pairs at 0.22 ms) and die 0's work ~29
(attention output 4.9, hc 4.3, core 4.2, q 4.0, shared expert 3.8, head 2.0). Batching gains die 0
4.3 times and the CPU 2.3 times.

What it says:
- The CPU sets the pace in both numerics: the host computes experts for 86-94% of the wall time.
  timing.md had the two sides close in fast numerics; die 0 now waits 31% of the time there and
  47% with `--canon`.
- Dies 1-3 hold 60-66% of the pairs and are nearly idle: 285,000 pairs at the ~18 us of the GPU
  kernel (step 39's estimate, not measured here) are ~5 s over three dies in a 20 s prompt.
- The cache hardly helps a prompt: the full runs made 2,937-3,077 loads and the GPU share of
  expert uses (prompt and reply) went 60.0 -> 62.0%. It counts a window of 256 tokens and is
  stepped once per chunk of 512.

**A model: the cache adapting between chunks** (`cache_sim.py`, `cache-sim.txt`; the routing
log of the 6,106-token prompt). After each chunk, up to N experts not on a GPU replace the least
used residents of dies 1-3, by their use in the prompt so far:

| chunk | N per boundary | pairs on the CPU | by chunk | loads |
|---|---|---|---|---|
| 512 | 0 (today) | 37.1% | 40, 53, 46, 36, 36, 31 .. 33 | 0 |
| 512 | 500 | 14.7% | 40, 30, 18, 16, 10, 9 .. 8 | 3,380 |
| 512 | 1,000 | 13.3% | 40, 22, 12, 12, 10, 9 .. 8 | 4,212 |
| 512 | all | 12.6% | 40, 15, 10, 12, 10, 9 .. 8 | 5,231 |
| 256 | 500 | 12.1% | | 4,564 |
| 128 | 500 | 10.6% | | 5,805 |

The prompt uses 13,698 of the 15,360 experts at least once, so a floor of 8-10% stays on the
CPU. The model's static share is 37.1% where the records say 34.6%: it takes the placement's top
802 as die 0's, which is not read from the engine. One prompt, prose.

By this the CPU side would fall below die 0's 7-8 ms per token, and die 0 would set the pace:
my estimate ~105-110 t/s with `--canon` (from 80) and ~115-125 fast (from 104) at 6,106 tokens,
less at 1,989, whose first chunk of four gains nothing. Not in the estimate: the loads' own time
(3-4 s at ~1 ms each) and the higher cost per pair of the rare experts that stay.

**Decided with the person:** this is recorded, and the next thing is traces of a prompt chunk
like generation's (`--trace` leaves the prompt out today). The order after that is plan item 37:
the cache between chunks, then die 0's work (the indexer batched, the canonical shared expert,
the attention core), then the dense work on several dies. Not tried again: experts streamed
inside a chunk (step 44) and chunks of 1,024 (step 46).

## Step 212: a prompt chunk in the trace

Generation has `--trace` (steps 51, 84-88) and `scripts/trace_critpath.py`; the prompt round
needs the same picture of a chunk. In step 211 I wrote that `--trace` leaves the prompt out.
That was wrong: a chunk's groups on die 0 and the dies' expert spans were in the file. Missing
were the CPU's experts (the side that sets the pace), which half a span belongs to, the dies'
pair counts, the clock anchor, and any span of the host's own calls.

**The change** (`src/rt.cpp`, `src/rt.h`, `src/rt_trace.cpp`; only code that runs with `--trace`):
- every span of a chunk names its half: `attn.core L5 A`, `experts L5 B`, `CPU experts L5 A`;
  die 0's row has `layer 5 A front` and `layer 5 A back` where it had one `layer 5` per run of
  marks (the fronts of A and B came out as one span);
- the CPU's experts of a chunk are spans with their phases and counts, as in generation; the
  dies' spans carry distinct experts, pairs and tokens (each half finds its own span);
- die 0's clock is anchored in a chunk as in generation, with one event per half (the halves
  already had their own staging events, step 38);
- the host's row has `prompt chunk: N tokens at P` and in it, per layer and half, the call that
  issues a front and the call that computes the CPU's experts and issues a back.
- found on the way: without `--canon` the one-token CPU kernel does not set its phase times, so
  every generated token's layer repeated the last chunk's `cpu.*` spans (302 copies in an 8-token
  run). The phases are written only when the layer's own call set them. Generation traces were
  always taken with `--canon`, which is why it was not seen.

`scripts/trace_prefill.py TRACE [--layers]` reads the chunks: per chunk the host's time, die 0's
groups and waits, each die's busy time and pairs, the CPU's pairs; then ms per prompt token.

**Checked:** the outputs of traced runs are the stored bytes in both numerics (128 tokens, step
211's files); between the builds before and after, generation's part of a trace has the same
span names per row (146,814 spans); the reader's sums against step 211's `--profile` run:
CPU experts 13.97 against 13.84 ms per token, die 0's work 7.62 against 7.63, pairs on the CPU
192,766 in both; `scripts/check.py default` passes. Tracing costs the prompt ~3% with `--canon`
(66.6 against 68-69 t/s) and ~7% fast (89.4 against 96-101).

**What the traces say** (`results/trace/prefill/`, 1,989 tokens, four chunks):

| per prompt token | `--canon` | fast |
|---|---|---|
| wall | 14.99 ms | 11.16 |
| the host: CPU experts | 13.97 | 10.09 |
| the host: issuing the fronts | 0.74 | 0.73 |
| the host: the backs without the CPU experts | 0.15 | 0.22 |
| die 0: its own work | 7.62 | 6.74 |
| die 0: waiting for the CPU's experts | 7.05 | 4.12 |
| die 0: waiting for the other dies | 0.19 | 0.18 |
| each die's experts, busy share of the wall time | 9.8-11.7% | 16.2-20.1% |
| a pair on a die, with its copies | 40-54 us | 49-68 us |

- The host is never idle and never waits for a GPU: CPU experts 87-96% of a chunk, issuing
  the fronts 3-9%. Those 0.74 ms per token of issuing are the host's single thread making die
  0's launches (the compressor and the indexer run token by token: ~152,000 of a file's 170,000
  spans), and the CPU's sixteen threads wait while it does.
- The chunks of one prompt differ by half: with `--canon` 73.6, 55.0, 64.0 and 81.6 t/s, with
  45,498, 60,734, 51,632 and 34,902 pairs on the CPU (the second chunk: 49% of its pairs). Die 0
  waits for the CPU 50%, 58%, 45% and 28% of them.
- A pair on a die costs 40-54 us with `--canon` and 49-68 us fast, the copies included (fast:
  the copy back too), not the 18 us of the kernel alone that step 211 assumed. So the dies are
  10-12% and 16-20% busy, not under 10%: still mostly idle, and a pair there is a third of the
  CPU's 143 us with `--canon`, about half of its 105 us fast, on four devices at once.
- Die 0's own work is as the profile had it: attention core 1.90 ms, shared expert 1.76
  (`--canon`; 0.70 fast), attention output 1.34, indexer 0.83, q 0.48, compressor 0.38.

Next (plan item 37, A): the cache adapting between chunks, with a second routing log through
the model first, and the dies' measured cost per pair in its estimate.

## Step 213: an experiment, a prompt with no CPU work at all

The person's question: before building anything that takes pairs off the CPU, what would
prompt processing be worth with none there? A part of the model that fits on the GPUs whole
answers it with the real code.

**The setup** (`results/prefill/1201-allgpu/`): a scratch build with one switch,
`DS_EXP_LAYERS=N` (`scratch-build.diff`): only layers 0 .. N-1 run, no head. With 15 layers
loaded die 0 has room for 1,440 experts, so `layers15-all.txt` (every expert of layers 0-14,
5,760) fits on four dies and `layers13-all.txt` (4,992) on dies 1-3 alone. The baseline is the
same 15 layers on `placements/study30.txt`: 63.4% of the pairs on GPUs at 1,989 tokens, 68.3% at
6,106. The outputs mean nothing; the times are of N layers.

| | `--canon` | x 15/40 | fast | x 15/40 |
|---|---|---|---|---|
| 1,989 tokens, today's placement, 15 layers | 196.4 t/s | 73.6 | 253.4 | 95.0 |
| 1,989 tokens, every expert on a GPU | 299.8 | 112.4 | 343.4 | 128.8 |
| 6,106 tokens, today's placement | 218.8 | 82.1 | 280.3 | 105.1 |
| 6,106 tokens, every expert on a GPU | 284.7 | 106.8 | 322.8 | 121.0 |
| 1,989 tokens, every expert, `--no-overlap` (profiled) | 228.4 | | 285.0 | |
| 1,989 tokens, every expert, chunks of 256 (profiled) | 289.1 | | 328.2 | |
| 13 layers on four dies (profiled) | 342.0 | 111.1 (x 13/40) | 402.1 | 130.7 |
| 13 layers on dies 1-3, die 0 without experts (profiled) | 321.0 | 104.3 | 479.7 | 155.9 |

(One run each. The scaled baseline, 73.6 and 95.0, stands against 68-69 and 96-101 measured on
the whole model in step 211: these layers are ~7% cheaper than the average with `--canon`.)

**What it says:**
- No CPU work is worth x1.53 with `--canon` and x1.36 fast at 1,989 tokens, x1.30 and x1.15 at
  6,106. That bounds what a cache between chunks, or any streaming, can give with the engine as
  it is. I had expected die 0's 7-8 ms per token to become the wall, ~125-140 t/s; it is lower.
- The reason: die 0's own experts slow its dense stream. The shared expert's group on die 0
  takes 2.10 s with 1,440 experts on die 0, 1.38 s with today's placement, 0.34 s with none, the
  same in both numerics (13 layers: 1.82 s against 0.34). So step 211's "the canonical shared
  expert is 2.5 times the fast one" was not the kernel: with `--canon` the die's expert kernel
  takes longer, and it runs beside the shared expert on a second stream.
- With die 0 free of experts, fast numerics reach 480 t/s on 13 layers (156 scaled): die 0's
  groups sum to 3.89 s of the 4.13, i.e. die 0 is saturated by dense work alone, 0.15 ms per
  token and layer, ~6.0 ms for 40 layers, ~166 t/s. With `--canon` the same placement is slower
  than four dies (321 against 342): die 0 waits 2.3 s of 6.2 for three dies' experts, a pair
  costing a die 39-43 us.
- The trace of the 15-layer `--canon` run (`all15-canon-p6000.json.gz`, its `.txt`): die 0 busy
  89.5% of the first chunk, each die's experts 23-29% of the wall time, the host issuing fronts
  1.06 ms per token and waiting for die 0 the rest.
- The two halves still pay without the CPU: `--no-overlap` 228 against 286 t/s (`--canon`,
  profiled), since the dies' experts of one half run beside die 0's front of the other.

**So:** the expert side alone is bounded at ~110-130 t/s for the whole model. After it the wall
is die 0's dense work. The person's next direction: experiments on the GPU side, with a
different layout for the prompt (layers loaded over the bus while others compute).

## Step 214: another layout for the prompt, estimated and probed

The person's idea after step 213: for the prompt, leave generation's layout. While some dies
work on layers i..j, the others load the next layers over the bus. With three open choices:
give up expert parallelism or not; the cards one by one or in pairs; or a sliding window in
which all dies still share a layer's experts and load layer i + k meanwhile.

All of them process the prompt layer by layer (every token through layer L before L + 1),
which keeps ~82 KB of residual stream per token between layers (0.5 GB at 6,106 tokens) and
leaves each token's arithmetic as it is.

**What the estimates rest on:** a layer's experts are 7.2 GB, the model's 289 GB; the bus carries
~27 GB/s to four dies (step 30); and, measured for this step with step 213's scratch build
(`results/prefill/1201-dies/e1.txt`, three layers, 1,989 tokens):

| three layers, every expert on a GPU | fast | `--canon` |
|---|---|---|
| die 0 does everything (dense and all experts) | 2.37 s | 2.39 s |
| four dies share the experts | 1.36 s | 1.48 s |
| dies 1-3 the experts, die 0 the dense work | 1.16 s | 1.51 s |

One die doing a whole layer: ~0.38-0.40 ms per token and layer, the same in both numerics (its
experts ~36 us per pair, no copies). Die 0 dense with three expert dies: ~0.16 ms fast (13
layers, step 213), ~0.22 with `--canon`.

**The three layouts, estimated** (6,106 tokens; today 59 s fast, 76 s `--canon`):
1. A sliding window with expert parallelism: ~39-55 s. The loads hide (4.4 GB of missing
   experts per layer against a layer's 1.0-1.4 s), but one die's dense work bounds it at ~156
   t/s fast, ~110 `--canon`. Keeps the decode placement.
2. The dies one by one, each with whole layers, a die one chunk behind the die before it:
   0.39 x 40 / 4 = 3.9 ms per token, ~256 t/s of compute in both numerics, if four dies do not
   disturb each other; then the loads and the decode placement put back (~7 s).
3. The cards as pairs (one die dense, the sibling the experts): ~0.23 ms per token and layer,
   1.6 times one die where two dies alone give 2; ~39 s.

**Four experiments** (no code beyond the scratch build; `par.sh`, `load.sh`, `par.txt`,
`load.txt`):

1. *Four dies at once.* A process per die, each layers 0-2 of the 6,106-token prompt with
   their experts on its die: alone 829-835 t/s; two of one card, two of two cards, all four:
   828-839 each; `--canon` 818-823. No loss.
2. *Loading next to computing.* Die 0 runs three layers of a 30,504-token prompt (39.24 and
   39.31 s alone) while another process uploads 21.7 GB again and again: to its sibling die
   39.64 s; to a die of the other card 39.33; to dies 2 and 3 39.38; to dies 1, 2 and 3 39.73;
   7.2 GB at a time to die 0 itself 39.69. About 1% of the prompt, ~2.5% while a load to the
   sibling is in flight, ~5% to itself. The uploads take what they take alone (2.5-2.7 s: 8.7
   GB/s to one die; 3.2 s each when two of a card or all four load: 27 GB/s). Step 201's
   stalls (a kernel on die 0 twice as long under a copy) were of generation's small kernels;
   a chunk's large ones hardly notice. I had expected the opposite.
3. *Layers per die.* Four fit: 1,536 experts, 28.9 GB, 2.7 GB left (65,536 tokens of
   sequence state); 6,106 tokens in 9.49 s fast, 9.61 `--canon`: 0.39 ms per token and layer.
4. *Any die as the home:* dies 1-3 run the dense work as die 0 does (experiment 1).

**So:** the dies one by one. A die can load its next layers while it computes (5%), so with
two layers active and two loading per die no die stops for a load, and the bus is the floor:
289 GB once, 11-14 s.

| prompt | today, fast / `--canon` | the dies one by one, estimated |
|---|---|---|
| 2,000 tokens | 20 / 29 s | ~14 s (the bus) |
| 6,106 tokens | 59 / 76 s | ~25 s |
| 30,000 tokens | ~290 / ~375 s | ~125 s |

plus the decode placement put back (~7 s, part of it beside the last layers). Below ~1,000-1,500
tokens today's path stays the faster. The window with expert parallelism is the weaker design
(bounded by one die's dense work), and pairs lose their reason.

**Not measured:** the residual stream handed from die to die each chunk (~42 MB per 512
tokens); the engine's own loader beside its compute in one process (experiment 2 used a second
process); and the layer-by-layer order itself. That order in the engine, with `--canon` outputs
byte for byte, is the first code and is needed by any of the layouts.

## Step 215: the prompt layer by layer

The first code of the new layout (plan item 37; step 214): every prompt token through layer L
before any goes through layer L + 1. Nothing is loaded differently yet. `--prefill-layers`
turns it on; the default is the chunk path, unchanged.

**How** (`Runtime::prefill_layers`, `src/rt.cpp`): within a layer the work is the chunk path's.
The prompt is cut into chunks of 512, a short one first, each in two halves; the half-chunks
("units") take two alternating slots of the per-token buffers and run as
`pre(u0) pre(u1) post(u0) pre(u2) post(u1) ...`: the host computes one unit's CPU experts while
die 0 runs the next unit's front, as in step 38, with "the next unit of this layer" where the
chunk path has "this unit's next layer". A layer's own state (window ring, compressor,
compressed caches) sees the tokens in position order, so it ends as before.

What a token carries from one layer to the next waits in pinned host memory (`LayerCarry`),
loaded before the unit's front and stored after its back:
- the residual stream (82 KB per token) and the next block's pre-mix;
- an index source's selection (its top-k rows, or "every compressed position"), for the layers
  that attend through it;
- the candidate blocks the candidate source picked (past 16,384 tokens).

And three things the chunk path did once per chunk: the engram rows are fetched per unit at
each engram layer; the draft's rings are seeded once, from the last chunk's hiddens (the short
chunk is first so that the last one is whole and covers the draft's 128-position window); the
cache takes one step for the whole prompt. The path falls back to chunks with `--log-routing`
(its records are per chunk) and when a chunk is shorter than the draft's window.

A stop (`prefill_stop`, a cancelled request) is seen between two layers. A layer's state then
runs ahead of the layers after it, so the runtime keeps a mark of its own (`kMarks` is 3) and a
stopped prompt returns to where it began: nothing of it is kept, where the chunk path keeps
its finished chunks.

**Checked** (`results/prefill/1201-layers/run.txt`): every output is the chunk path's.
- 1,989 and 6,106 tokens, both numerics, two repeats: the stored bytes of step 211.
- 30,504 tokens with `--canon` (the candidate blocks in use): the same bytes as chunk by chunk.
- chunk sizes 1, 8, 13, 200, 512 and `--no-overlap` on a 364-token prompt.
- with the draft and speculation: the same bytes, and the same steps, accepted drafts and
  verify sizes as chunk by chunk at 1,989 tokens.
- `DS_PREFILL_LAYERS=1 scripts/check.py default`: all checks passed (kept contexts, a second
  turn, a session); the six sessions; `tests/requests_test.py` 67 of 67 with one expectation
  taken out (after a cancel `kept` is a multiple of 512: here it is 0).
- `scripts/check.py default` without the switch: all checks passed.

Two bugs of mine on the way, both found by these runs: with `--no-overlap` the stream's buffer
was reset between a unit's front and its back (another output on the 364-token prompt); and a
stopped prompt left the layers at different positions. No check showed the second: the test's
next prompt started at position 0. It was found by reading why the "kept" check failed.

A false alarm too: with the cache on, the draft's statistics differed from step 211's stored
run. They depend on when the cache adapts, and on a short prompt the chunk path's own
draft-length choices differ from run to run; without the cache the two paths agree.

**Speed** (the plain loop, two repeats, the two paths in turn):

| | chunk by chunk | layer by layer | |
|---|---|---|---|
| 1,989 tokens, `--canon` | 68.3, 68.5 t/s | 66.5, 67.6 | -1.3 .. -2.7% |
| 1,989 tokens, fast | 98.8, 94.1 | 89.1, 88.5 | -6 .. -10% |
| 6,106 tokens, `--canon` | 79.6, 80.1 | 78.2, 78.3 | -1.8 .. -2.2% |
| 6,106 tokens, fast | 101.9, 102.1 | 98.4, 98.3 | -3.5% |
| 30,504 tokens, `--canon` (one run) | 77.0 | 74.7 | -3.0% |

As expected for this step: the stream goes to host memory and back for every unit of every
layer (21 MB each way). In the profile it is die 0's `hc` group, 1.41 s against 0.52 at 1,989
tokens, and the host waits for the GPU 0.7-0.9 s where it waited 0.06-0.15; in fast numerics the
CPU's experts also take 19.8 s against 18.2, the copies reading and writing memory beside them.
Pinned host memory: 82 KB per token (0.5 GB at 6,106 tokens, 5.4 GB at 65,536).

Next (plan): a layer's experts whole on the GPUs while it runs, which is what this order is
for; in small steps, the first with the dies used as today.

## Step 216: a layer's experts loaded before it runs

The first step that uses step 215's order. `--prefill-load`: on the layer-by-layer path, a
layer's experts that no die holds are loaded onto the GPUs before the layer runs, so the
prompt has no CPU experts. The dies are used as today: die 0 does the dense work, and every
die runs the experts it holds.

**How** (`Runtime::load_begin` .. `load_end`, `src/rt.cpp`). The model has 40 layers of 384
experts; `placements/study30.txt` puts 6,523 of the 15,360 on the dies, so a layer misses 221
on average and 384 at most.
- The prompt borrows 768 slots (2 x 384: a layer's, and the next layer's, which load while
  the layer computes): the placement's lowest-ranked pairs on dies 1-3, the dies in turn. Die 0
  lends none (its experts slow its dense work, step 213). The borrowed pairs leave the table.
- Before layer L runs, between two layers and after a synchronize: layer L - 1's loaded
  experts leave the table and free their slots; the host waits for layer L's loads; they enter
  the table (the dispatch kernel reads it); layer L + 1's loads start.
- The loads are `ExpertLoader`'s (one thread per die, the pinned path: nothing is registered).
- At the end, or at a stop: the 768 borrowed pairs are loaded back and the table is as before.

Not with the adaptive cache (`--cache-loads`: it owns the table and the slots' owners); the
prompt then runs as with `--prefill-layers`.

**Speed** (`results/prefill/1201-load/run.txt`; the plain loop, two repeats, the paths in turn):

| | chunk by chunk | `--prefill-load` | |
|---|---|---|---|
| 364 tokens, `--canon` (one run) | 75.8 t/s (4.8 s) | 27.9 (13.0 s) | 2.7 times slower |
| 1,989 tokens, `--canon` | 68.7, 68.8 | 96.9, 97.1 | +41% |
| 1,989 tokens, fast | 94.2, 98.7 | 119.7, 119.5 | +21 .. +27% |
| 6,106 tokens, `--canon` | 80.2, 80.0 | 98.8, 98.7 | +23% |
| 6,106 tokens, fast | 106.2, 102.1 | 120.6, 120.8 | +14 .. +18% |
| 30,504 tokens, `--canon` (one run) | 77.1 | 90.5 | +17% |
| 1,989 tokens, `--canon`, with the draft (one run) | 62.8 | 95.2 | +51% |

Generation after the prompt is as before (22.1-23.0 t/s against 21.5-22.0 at 1,989 tokens).

**The loads.** 9,605 experts per prompt, 195 GB with the borrowed pairs' way back: the 8,837
missing ones and the 768 borrowed, whatever the prompt's length. At 1,989 tokens and more the
host waited 0.29-0.36 s for them over the whole prompt, and the way back took 0.92-0.96 s. At
364 tokens the bus sets the pace: the host waited 9.1 s of the prompt's 13.0 (195 GB in about
12 s is 16 GB/s into three dies), and the chunk path is 2.7 times faster. The two cross at
roughly 1,000 tokens (not measured between 364 and 1,989).

**Where the time is now** (`--profile`, 1,989 tokens): die 0's groups cover the prompt, 20.1 of
21.6 s with `--canon` and 16.2 of 17.7 fast. Its own work is 16.3 s `--canon` (8.2 ms per
token; the shared expert 3.6 s of it, slowed by die 0's own experts as in step 213) and it
waits 3.8 s for the other dies' experts; fast, 15.2 s of its own work and 0.9 s of waiting. So
the next limit is the one steps 213-214 named: one die doing all the dense work. With
`--canon` the gain shrinks with length (97 t/s at 2,000 tokens, 90.5 at 30,504), as die 0's
attention grows.

**Checked.** With `--canon` every output is the chunk path's bytes: 1,989 and 6,106 tokens
(the stored outputs, two repeats), 30,504 tokens, 364 tokens at chunk sizes 1, 8, 200, 512 and
with `--no-overlap`, and with the draft (the same draft statistics too). Fast numerics depend
on where an expert runs, so there the output is another one. `DS_PREFILL_LOAD=1
scripts/check.py default`: all checks passed; without the variable too. The request test on
this path (the copy of step 215): 67 of 67, a prompt cancelled mid-way and sent again included.

A false alarm, mine: the run's script printed the five 364-token outputs as different. Its
shell function overwrote the loop's variable and `cmp` looked for a file that does not exist;
the outputs are equal. The same slip as in step 215's run.

Open, in this order: the loads with the adaptive cache (the product's usual configuration);
a prompt length below which the chunk path runs; then the dense work off die 0.

## Step 217: traces of the prompt with the loads

`--trace` on the layer-by-layer path, for `--prefill-load`. New traces of the 1,989-token
prompt in both numerics are in `results/trace/prefill-load/`; step 212's traces of the chunk
path stay in `results/trace/prefill/`.

Added to the trace (trace-only code): on the steps row a span per unit's front and back
(`front L5 A unit 3 (issue)`), next to step 215's `prompt layer L` and step 216's `waiting for
the loads of layer L`; and a row per die with the prompt's loads (`load L6 e17`, the loader
thread's view). `scripts/trace_prefill.py` reads this form too: one line per layer, then the
totals (`--each`: the full block per layer); on a trace of the chunk path it prints what it
printed.

**What they show** (`p6000-canon.txt`, `p6000-fast.txt`; traced: 91.3 t/s `--canon`, 110.7 fast):
- A layer takes 0.45 s with `--canon` and 0.36 fast, die 0's own work 0.32-0.44 s of it.
- Eight layers take longer, 0.64-0.83 s with `--canon`: 2, 8, 14, 20, 24, 28, 32, 36. In them the
  host spends 0.32-0.74 s issuing fronts against 0.016 elsewhere, and die 0's own work is
  0.53-0.68 s. They are the eight index sources: the layers whose indexer selects for the layers
  after them, token by token (130-198 ms of die 0 in each against 14 in the others), and in
  the first four the compressor fills the compressed cache too (100 ms against 14). About
  1.9 s of the 20.4 s more than eight ordinary layers: plan item 37 B, now a visible share.
  (Two guesses of mine were wrong before the groups were read per layer: the engram fetch,
  which is 0.17 s in all, in layers 1 and 14; and "the layers with a compressor and an
  indexer", which is every layer from 2 on.)
- Die 0 waits for the other dies 1.9 ms per token with `--canon`, 0.47 fast; the dies' expert
  streams are busy 25-29% of the prompt (`--canon`), 35-37% fast, at 39-45 us per pair.
- The loads: 3,276-3,652 per die, 3.1-3.6 ms each, in flight 10-13 s of the 21.6 s. The host
  waits for them once, 0.29 s before layer 0.

## Step 218: a page on how the prompt is processed

No code and no measurement. Three paths process a prompt now (chunk by chunk, the default;
`--prefill-layers`; `--prefill-load`), and what they do was spread over steps 37-45 and
211-217. [prefill.md](prefill.md) describes the code as it is on one page: the task, each
path and how it differs from the one before, where the time goes, how to look at it
(`--profile`, `--trace`, the environment switches), and what is open. Its figures are those of
steps 211-217. A change to the prompt's paths updates it, as the other documents.

## Step 219: die 0's experts out of the prompt, and a copy back that stood in the wrong place

With `--prefill-load` die 0 was busy for the whole prompt (step 216), and 1,228 of the
placement's experts live on it: in the prompt it ran its own routed experts beside all the
dense work. This step loads those onto dies 1-3 too, layer by layer, so that die 0 runs no
routed expert in the prompt. That alone made `--canon` slower. The reason was an ordering on
the dies' streams, older than the layer path; with it fixed, `--canon` is as fast as fast
numerics.

**Die 0's experts moved** (`load_submit`, `load_table`). A layer's experts on die 0 are
loaded into the borrowed slots like its missing ones, and the table points at the copy while
the layer runs; after it the entry is die 0's slot again (nothing on die 0 is overwritten).
10,833 loads per prompt instead of 9,605, 218 GB instead of 195. This is the default with
`--prefill-load`; `DS_PREFILL_HOME_EXPERTS=1` in the environment keeps step 216's behaviour.

**The prediction failed.** Step 216's profile had the shared expert at 3.6 s of a 21.6 s
prompt with `--canon`, slowed by die 0's experts; I expected +10-15%. Measured
(`results/prefill/1201-home/before/run.txt`): the shared expert fell to 1.2 s, die 0's wait
for the other dies rose from 3.8 to 7.0 s, and `--canon` was 4% slower (93.2 t/s against 97.0
at 1,989 tokens, 93.1 against 98.7 at 6,106). Fast numerics gained 8% at 6,106 tokens.

**Why.** My first guess, that the wait had been for die 0's own experts all along, was wrong.
A temporary mark that split the wait, and the trace's timeline, showed this: with `--canon` a
die's rows are copied back by `moe_finish`, when the host knows how many there are. The units
of a layer run as `front(u0) front(u1) back(u0) front(u2) back(u1)`, and `front(u1)` had
queued u1's experts on the die's stream before `back(u0)` queued u0's copy. So every copy
back stood behind the next unit's experts, and die 0 waited one expert run of a die for rows
that were ready. The chunk path has the same order with `--canon`; there the CPU's experts
hide it. Fast numerics copy a fixed size at the launch and never had it.

**First fix, discarded: a second stream per die** for the copy back, waiting for an event
of the unit's kernel (`results/prefill/1201-home/stream/run.txt`). At 6,106 tokens it gave
129.8 t/s. At 1,989 tokens the host now waited 3.2-6.7 s for the loads instead of 0.3-1.0,
in fast numerics too, where the stream is created and never used: 101 t/s against 119.5 with
die 0 running its experts. One binary with a switch: without the stream 336 ms of waiting
(119.7 t/s), with it 3,315 ms (102.1 t/s). A second stream on a die slows the loader's copies
to that die by enough to matter when the loads have little slack. Why, I do not know;
`GPU_MAX_HW_QUEUES=8` did not help, `=2` restored the loads and slowed die 0. The full
verification had passed on this build; only its timing showed it.

**The fix kept: the next unit's experts are issued after the copy.** `moe_launch` with
`--canon` holds a unit's launch back when the unit before it still owes its copy back
(`Die::owed`, `Die::pending`), and `moe_finish` issues it right after that copy. One stream
per die as before, and the host reaches that point microseconds later. On the chunk path
with `--canon` the order changes in the same way.

**Speed** (`results/prefill/1201-home/run.txt`; two repeats, the three forms in turn; t/s):

| | chunk by chunk | die 0 runs its experts | moved (the default) | step 216 |
|---|---|---|---|---|
| 1,989 tokens, `--canon` | 67.9, 68.6 | 112.2, 112.2 | 119.2, 118.7 | 96.9, 97.1 |
| 1,989 tokens, fast | 94.4, 94.4 | 119.8, 119.9 | 119.0, 118.8 | 119.7, 119.5 |
| 6,106 tokens, `--canon` | 79.6, 80.9 | 112.3, 112.2 | 130.2, 130.2 | 98.8, 98.7 |
| 6,106 tokens, fast | 102.5, 102.1 | 120.6, 120.8 | 130.9, 130.8 | 120.6, 120.8 |
| 30,504 tokens, `--canon` (one run) | 77.4 | | 117.8 | 90.5 |
| 1,989 tokens, `--canon`, with the draft (one run) | 63.0 | | 117.2 | 95.2 |
| 364 tokens, `--canon` (one run) | 76.4 (4.8 s) | | 25.1 (14.5 s) | 27.9 (13.0 s) |

The order of the copy is worth 15% with `--canon` (97 to 112); moving die 0's experts 6% at
1,989 tokens and 16% at 6,106 with `--canon`, 8% at 6,106 fast, nothing at 1,989 fast. With
both, `--canon` costs nothing in the prompt: it is +74% on the chunk path at 1,989 tokens,
+62% at 6,106 and +52% at 30,504.

**The loads are close to their limit at 2,000 tokens.** With die 0's experts moved the host
waits 0.9-1.0 s for loads at 1,989 tokens (0.3 at 6,106 and 30,504), and the dies' loaders
are busy 65-82% of the prompt (the trace). A faster prompt of this length would wait for the
bus. The short prompt lost a little more: 14.5 s for 364 tokens against 13.0.

**Traces** of this state: `results/trace/prefill-home/` (1,989 tokens, both numerics; step
217's stay in `results/trace/prefill-load/`). Per token with `--canon`: 8.07 ms of wall time
(10.26 in step 217), die 0's own work 7.08 (8.19; the shared expert 0.60 against 1.81), its
wait for the other dies 0.81 (1.90). A layer takes 0.35 s, the eight index-source layers
0.53-0.71. Dies 1-3 run experts 39-42% of the time. Both numerics now look the same: 8.04 ms
per token fast, die 0's own work 7.29.

**Checked** on the committed build. With `--canon` every output is the chunk path's bytes:
1,989 and 6,106 tokens (the stored outputs, two repeats, both forms of the load path),
30,504 tokens, 364 tokens at chunk sizes 1, 8, 200, 512 and with `--no-overlap` on the load
path and on the chunk path, with the draft (the same draft statistics), and the full
configuration with the cache on the chunk path (the stored bytes). `scripts/check.py default`
with and without `DS_PREFILL_LOAD=1`: all checks passed. The request test, 67 of 67 on both
paths (the load path on step 215's copy). `tests/sessions_check.py`: six of six.

A slip of mine on the way: one test of the stream compared two runs of one binary, because
`make product` without `HIP=1` builds nothing for `bin-hip/` and says so in one line.

Open: as after step 216 (the loads with the adaptive cache; a prompt length below which the
chunk path runs; the dense work off die 0, which is 7.1 of the 8.1 ms per token), and why a
second stream on a die slows its loads.

## Step 220: die 0 in the prompt, by kernel

A measurement, no change to the engine. With the CPU's experts gone and die 0's own experts
moved (step 219), a prompt token costs 8.2 ms at 6,106 tokens and die 0's dense work is nearly
all of it. Before optimizing: is that time kernels, launches, or the size of a unit?

**The unit's size is not a lever** (`results/prefill/1201-kernels/run.txt`; `--prefill-load
--canon --profile`, one run each). Units of 256 tokens (the default): 121.8 t/s; 128: 121.3;
64: 119.1; 32: 115.6. Eight times smaller costs 5%, so larger than 256 gains about nothing.
The groups that run token by token (attention core, indexer, compressor) do not change at
all with the unit.

**By kernel** (`kernels.txt`: AMD's `rocprofv3 --kernel-trace` on the same run, read by the
new `scripts/kernel_trace.py`; the profiler cost 2%: 119.9 t/s). Die 0's main stream, per
prompt token:

| | ms | launches |
|---|---|---|
| the batched fp8 matrix products (`fp8_gemm`: every dense projection, the shared expert) | 2.46 | 1.3 |
| the attention core (`attn_partial` 1.68, `attn_combine` 0.43; 8 tokens per launch) | 2.11 | 10 |
| the indexer's scores and top-k (`index_scores`, `topk`), per token | 0.69 | 14 |
| the other small kernels: the indexer's and compressor's projections, rotations, fake quantization, device copies | ~1.0 | ~105 |
| stream mixing, quantizing the activations, router, dispatch, combine | ~0.1 | 1.5 |
| **the device busy** | **6.34** | **132** |
| waiting for the other dies' experts (`--profile`) | 0.51 | |
| idle between launches (the rest) | ~1.4 | |
| **wall** | **8.24** | |

- The matrix products are the largest item, ahead of the attention. Six or seven launches
  per layer and unit, 0.3-4.4 ms each for 256 tokens; two of them take 4.0-4.4 ms and are
  0.6 ms per token each. Not yet compared with what the die can do at these sizes.
- The attention core is the kernel's own work: a launch of 8 tokens runs 366 us in a layer
  with compressed keys and 85 us in a window-only layer.
- The small kernels are bound by launches: about 120 per token carry 1.7 ms of device time,
  and most of the 1.4 ms of idle time lies between them (about 11 us per launch). These are
  the indexer and the compressor, token by token (plan item 37 B). Batched over a unit they
  could give back up to 2.5-3 ms of the 8.2.

**One experiment, not kept** (`skip-home.patch`). Die 0 still launches its expert kernels in
the prompt, with empty lists, and the profiler shows 0.75 ms per token of device time on that
stream. Not launching them: 130.5 and 130.7 t/s against 130.3 and 130.4, the same bytes. The
device time there is two streams sharing a die, not work.

Next, in this order: the indexer and the compressor batched over a unit (each token must see
exactly the compressed positions of its own position); the fp8 matrix kernel against the
die's limits at the prompt's sizes, the two 4 ms products first (`bench-fp8 --gemm`); the
attention core last.

## Step 221: the indexer for a unit at once

The first of step 220's list. In the eight index-source layers every prompt token issued
seven launches of its own: the query's projection, its rotation, its fake quantization, the
head weights' projection (two launches), the scores, the top-k. Now a unit's tokens do this
together, 32 queries per launch (`Runtime::attention`, after the per-token loop that still
runs the compressor).

**Why it is exact.** A query at position p scores the first (p + 1) / ratio keys. The keys
are only ever appended, so after the unit's compressor has run, the keys a query may read are
all there and unchanged, and the ones past its count are not read. Per query the arithmetic
is the one-query kernel's:
- `index_scores_m_kernel`, `k_topk_m` (`src/kernels.hip`): a row of blocks per query, each with
  its own key count; the scores are the same sums, and the selection is a function of the
  scores alone (`topk_kernel` got the row form as a parameter).
- The projections and the rotation use the kernels the prompt already uses for many tokens
  (`fp8_gemm` / `fp8_gemv`, `k_rope_m`, `k_gemv_bf16_m`), each documented and tested to give
  one-token bits; the fake quantization works on blocks of 32 values and a query is a
  multiple of that.

Left one query per launch: a token whose indexer uses candidate blocks (past 16,384
compressed positions: prompts beyond about 65,000 tokens), a single token (decode), and
`DS_IDX_PER_TOKEN=1` (the old path, for comparisons). Speculative decoding's verify steps
(2-8 tokens) take the new path.

**Checked.** `DS_IDX_CHECK=1` computes every unit query again with the one-query kernels and
compares the selections (`results/prefill/1201-indexer/run.txt`): 0 differ of 167,794 at
30,504 tokens, of 43,205 at 6,106 tokens on the load path, on the chunk path and in fast
numerics, and of 11,341 with the draft and speculative decoding. The `--canon` outputs are
the reference bytes at 1,989, 6,106 and 30,504 tokens, on the chunk path and with the draft;
in fast numerics the outputs with and without the change are equal.
`scripts/check.py default`: all checks passed, with and without `DS_PREFILL_LOAD=1`.

**Speed** (`--prefill-load`, two repeats; t/s):

| | before (step 219) | now | |
|---|---|---|---|
| 1,989 tokens, `--canon` | 119.2, 118.7 | 126.2, 126.7 | +6% |
| 1,989 tokens, fast | 119.0, 118.8 | 126.6, 126.5 | +6% |
| 6,106 tokens, `--canon` (one binary, in turn) | 130.4, 130.2 | 144.5, 144.6 | +11% |
| 6,106 tokens, fast (one binary, in turn) | 130.8, 130.9 | 145.1, 145.2 | +11% |
| 30,504 tokens, `--canon` (one run) | 117.8 | 128.3 | +9% |
| 6,106 tokens, `--canon`, chunk by chunk | 79.6, 80.9 | 84.0, 83.2 | +4% |

The gain is smaller at 1,989 tokens because a query only selects once there are more than
top-k keys: the first tokens of a prompt had no indexer work to save.

In `--profile` at 6,106 tokens the indexer's group fell from 7.15 s to 2.50 s (1.17 to
0.41 ms per token) and nothing else moved. What remains is less than the 0.69 ms of device
time the scores and the top-k alone had in step 220, so the kernels themselves run faster
many queries at a time, beside the saved launches and the idle time between them; the split
was not measured again. A prompt token now costs 6.9 ms.

Next on step 220's list: the compressor's per-token copies and per-group kernels (0.41 ms
per token), then the fp8 matrix kernel, then the attention core.

## Step 222: the compressor for a unit at once

The second of step 220's list. In a layer that fills the compressed cache (a kv source) every
prompt token copied its two projected rows into the group's state, and the token that
completed a group issued ten more launches: the pool, the norm, the index key's projection
(two), its norm, rotation and fake quantization, the latent's rotation and fake quantization,
and two copies into the caches. At ratio 1 that is every token.

**Now** (`Runtime::compress_unit`): the groups that start and end inside a unit are done in
one launch per kernel. Their rows are consecutive in the unit's projection buffers, so the
pool reads them there (`k_compress_pool_m`: a row of blocks per group); the norms take a row
count already; the index keys go through `k_gemv_f32_m`; the rotation got a position step
(`k_rope_step`: a latent stands at its group's first position); the cache rows of
consecutive groups are one copy each.
- The tokens before the first group that starts in the unit complete a group begun earlier,
  one by one as before (`compress_token`, moved out of `attn_prep` unchanged).
- The group state is left as the tokens would leave it: row (position % ratio) holds the
  last token that wrote it, so the unit's last `ratio` tokens are copied in.
- Not for a verify step (its rows are kept per position), a single token, a unit in which a
  token's own indexer reads keys inside the per-token loop (candidate blocks,
  `DS_IDX_PER_TOKEN`), or with `DS_CMP_PER_TOKEN=1`.

The order inside a layer is now: the head tokens' compressor, the per-token loop, the unit's
compressor, the unit's indexer (step 221). The indexer needs the unit's keys, and a query
reads only those of its own position.

**Checked.** `DS_CMP_CHECK=1`: after a unit's compressor the same tokens run one by one over
its result, and the cache rows, the index keys and the group state must not change
(`results/prefill/1202-compressor/run.txt`). 0 units differ: 61,563 groups at 30,504 tokens;
15,195-15,261 at 6,106 tokens on the load path, the chunk path and in fast numerics; with
the draft; and at 1,989 tokens with units of 100, 50, 7 and 3 tokens and with `--no-overlap`,
where the groups of 4 and 128 straddle the units. `DS_IDX_CHECK` beside it in every run: 0
selections differ. The `--canon` outputs are the reference bytes in each; in fast numerics
the outputs with and without the change are equal. `scripts/check.py default`: all checks
passed, with and without `DS_PREFILL_LOAD=1`.

**Speed** (`--prefill-load`, one binary, token by token and per unit in turn; t/s):

| | token by token | per unit | |
|---|---|---|---|
| 1,989 tokens, `--canon` | 126.1, 126.3 | 128.6, 128.7 | +2% |
| 6,106 tokens, `--canon` | 144.4, 144.7 | 147.5, 147.3 | +2% |
| 6,106 tokens, fast | 145.0, 145.1 | 147.9, 148.0 | +2% |
| 30,504 tokens, `--canon` (one run; before: step 221) | 128.3 | 130.1 | +1.4% |

Less than I hoped from step 220's reading. The compressor's group fell from 0.41 to 0.28 ms
per token (`--profile`, 6,106 tokens). What is left should be the two projections of every
token (`k_gemv_f32_m`), which already ran 8 tokens per launch: 64 launches per unit, layer
and matrix. That split is not measured.

That kernel family (`gemv_partial_m`, at most 8 inputs per launch) is the next candidate:
step 220's trace has it at 15.9 launches per prompt token on die 0, and the grids suggest
most of them are the stream mixing's (the `hc` group, 0.77 ms per token), not the
compressor's. To confirm with the profiler before building a many-input version. Then the
fp8 matrix kernel and the attention core, as before.

## Step 223: the idle time on die 0's main stream

A measurement, no change to the engine. Step 222 ended on a guess: that the 8-input
projection kernel's launches, most of them the stream mixing's, were what kept die 0 idle.
The profiler again on the current build (6,106 tokens, `--prefill-load --canon`), now with
the stream's idle time in front of each kernel (`scripts/kernel_trace.py --idle`,
`results/prefill/1202-idle/base.txt`): 52.5 launches per token (132 before steps 221-222),
5.42 ms of device time and 1.83 ms idle.

The idle time stood in front of three kernels: 0.54 ms per token before the stream mixing's
projection (24 rows of 20,480 values; "54 us per launch"), 0.38 before the attention core's
first kernel, 0.53 before the expert sum (the wait for the other dies, real). The same
projection kernel at the router's and the compressor's sizes had under 1 us in front of it,
and the compressor's projections are 0.035 ms per token of device time: they are not what is
left of that group, as step 222 supposed.

**In isolation there is no gap** (new `bin-hip/bench-slices`, `slices.txt`): a unit's 32
slices back to back on an idle die. A slice of the mixing's projection takes 19.0-19.4 us,
its two kernels' own 12 + 7; the row spacing and the call pattern change nothing. The
attention core with 512 compressed keys: 383 us per slice, no more than its kernels' time
in the engine.

**The mixing's idle time is the layer path's copies.** The 54 us was an average over a
distribution I had not looked at: the median gap is 0, and 911 gaps of 3.3-3.6 ms, one per
unit and layer, hold all of it. They stand in front of a unit's first projection, behind
the copies of the residual stream on the main stream: 21 MB in from host memory before a
unit's front, 21 MB out after the unit before it. A copy is not a kernel, so the kernel
trace shows it as idle. 0.50 ms per token, 7% of the prompt: the cost of step 215's order,
which its text gave as "1-3% slower" when the CPU's experts hid most of it.

**The attention core's idle time is the profiler's.** With die 0's empty expert launches
skipped (step 220's patch; `skip.txt`) it falls from 0.38 to 0.02 ms per token, 728 gaps of
3.1 ms to none, and the profiled run goes from 136.3 to 146.9 t/s. Without the profiler the
same patch gave 0.2% (step 220), and the attention core's group in `--profile` is 2.13 ms per
token against 2.11 of device time: no room for 0.38. So under `rocprofv3` a second stream
with kernels on the same die delays the first; the profiler's cost was 2% in step 220 and
8% here. Why it grew is not looked at. A profiled run is not a timing, as `docs/rocprof.md`
says; this is a case of it.

**A prompt token at 6,106 tokens** (6.8 ms; the kernels from the profiler, the rest from
`--profile` and the gaps):

| | ms |
|---|---|
| the fp8 matrix products | 2.5 |
| the attention core | 2.1 |
| the other kernels | 0.8 |
| waiting for the other dies' experts | 0.5 |
| the stream's copies to and from host memory | 0.5 |
| between layers (loads, the synchronize) and the rest | 0.4 |

Next: the copies. They are on the main stream, where nothing else runs while they land.
Either beside the compute (the next unit's copy in on a stream of its own; the units already
alternate between two buffer regions), which has to be measured against what step 219 found
about a second stream on a die; or the stream kept on die 0 between layers when it fits
(500 MB at 6,106 tokens). Then the fp8 matrix kernel and the attention core.

## Step 224: the stream's copies beside the compute

Step 223's first candidate. On the layer-by-layer path a unit's residual stream came from
pinned host memory on die 0's main stream before its front and went back after its back:
one gap of 3.3 ms per unit and layer in which die 0 computed nothing, 0.50 ms per token.

**Now** the copies from and to host memory run on a stream of their own (`LayerCarry::st`),
with a stage on the device each way per buffer slot (`carry_stages`; 4 x 21 MB for units of
256 tokens):
- **in**: while unit k computes, the stream of the next unit in its slot (k + 2) lands in the
  slot's stage. A unit's front takes it from there with a device copy, after the event that
  says it has landed, and marks the stage free.
- **out**: a unit's back puts its result in the slot's out stage with a device copy; the copy
  to host memory follows on the new stream. The next back in the slot waits for the stage.
- The same for the pre-mix (4 KB per unit) and, in the layers that attend through an index
  source, its selection (0.5 MB).
- At a layer's start the first unit of each slot is fetched; at its end the host waits for
  the new stream too, so the next layer reads complete rows.
- Still on the main stream: an index-source layer's selection on its way out, the candidate
  blocks past 16,384 tokens, the engram rows.
- `DS_CARRY_MAIN=1` in the environment: the copies on the main stream, as before.

Step 219 found that a second stream on a die slows the loads to that die. Die 0 gets no loads
in the prompt with `--prefill-load`, and it already has other streams (its experts', the
gather's, the engram's).

**The first form gained nothing**, and that is worth keeping. With only the two large copies
moved and the two small ones left on the main stream: 147.1 t/s against 147.4, and the stream
mixing's group in `--profile` 4,508 ms against 4,711. With the small ones moved as well:
156.3 against 147.3. So the gap was not the 21 MB's transfer time: a copy of 4 KB from host
memory on the main stream held it as long. My reading is that a host copy on the main stream
waits for the die's host copies in flight on the other stream; that is not tested.

**Checked** (`results/prefill/1202-copies/run.txt`). Nothing in the arithmetic changes, so
the test is the outputs: with `--canon` the reference bytes at 1,989, 6,106 and 30,504 tokens,
on `--prefill-layers` without loads, with the draft and speculative decoding, with chunks of
200, 100, 14 and 1 tokens (the stages' events taken thousands of times), with `--no-overlap`
(one slot) and on a 364-token prompt; in fast numerics the outputs with and without the change
are equal. `scripts/check.py default`: all checks passed on the chunk path, with
`DS_PREFILL_LOAD=1` and with `DS_PREFILL_LAYERS=1`. The request test on the load path: 67 of
67, with the cancelled prompt.

**Speed** (`--prefill-load`, one binary, `DS_CARRY_MAIN=1` and the default in turn; t/s):

| | on the main stream | beside the compute | |
|---|---|---|---|
| 1,989 tokens, `--canon` | 128.7, 129.2 | 130.0, 130.1 | +1% |
| 6,106 tokens, `--canon` | 147.3, 147.3 | 156.4, 156.7 | +6% |
| 6,106 tokens, fast | 147.9, 147.9 | 157.1, 157.1 | +6% |
| 30,504 tokens, `--canon` (one run; before: step 222) | 130.1 | 137.3 | +5.5% |

- **At 1,989 tokens the loads take the gain.** The host waited 1.63-1.69 s for them against
  0.98-1.04 s: the layers got shorter and the loads did not. This is the limit step 219 saw
  coming (the loaders busy 65-82% of the prompt). That the new stream's copies slow the loads
  is not excluded by these runs; at 6,106 tokens the wait is unchanged (0.33 s).
- **`--prefill-layers` without loads does not gain**: 83.1 t/s against 83.6 at 6,106 tokens
  (one run each). The CPU's experts set the pace there, and die 0 has time to spare.
- `--profile` at 6,106 tokens: the stream mixing's group 2,209 ms of the prompt (4,711); the
  other groups within 3%.

**The profiler again** (`idle.txt`; 155.3 t/s under it): die 0's main stream is idle 0.88 ms
per token (1.83 in step 223). 0.53 of that is the wait for the other dies' experts. In front
of a unit's first kernel there are now 880 gaps of 0.4 ms (0.06 ms per token) where there
were 911 of 3.3 ms; about 0.07 more is in some 180 gaps of 1.5-3.6 ms, a few per layer; one
gap of 0.9 s is the prompt's start.

The attention core's idle time is 0.02 ms per token in this trace, with die 0's empty expert
launches still on their stream. Step 223 called its 0.38 the profiler's because it went away
when those launches were skipped. It goes away with the copies off the main stream as well,
and the profiler's cost fell from 8% to 1%. So that delay needed both; what it is, I have not
looked at. Unprofiled, skipping the launches gave 0.2% (step 220), which still stands.

**A prompt token at 6,106 tokens** (6.4 ms; 6.8 in step 223):

| | ms |
|---|---|
| the fp8 matrix products | 2.5 |
| the attention core | 2.1 |
| the other kernels | 0.9 |
| waiting for the other dies' experts | 0.5 |
| the stream's copies (what is left in front of a unit) | 0.1 |
| between layers (loads, the synchronize) and the rest | 0.3 |

Next: the two kernels that are 4.6 of the 6.4 ms, the fp8 matrix product at the prompt's
sizes first; the wait for the dies' experts (with `--canon` a unit's rows go die -> host
memory -> die 0); and at about 2,000 tokens the loads.

## Step 225: a table of the prompt's and generation's speed by commit, and its page

Tooling, no change to the engine. The decode history had a page (step 72,
`results/heldout-history/`); the prompt's speed lived in each step's `run.txt`. Now one table
has both, `scripts/check.py speed` fills it, and a page shows it.

**The check measures the prompt too** (`tests/speed_check.py`). After the eight held-out
prompts it runs two long ones, 1,989 and 6,106 tokens, with `--canon --prefill-load`, each in
a fresh process, twice (`tests/data/speed/prefill.matrix`; `scripts/run_matrix.py` takes a
prompt from a file now: `name|file|n|PATH`).
- The outputs must be the stored bytes (step 211's `--canon` outputs).
- Each prompt's speed against `tests/data/speed/prefill.tsv` by generation's rule: slower by
  more than 2% fails. Per prompt, not a mean: the two lengths have different limits (step 224).
  The first baseline is step 224's second repeat, written by hand; `--store` writes the next.
- About 5 minutes more.

**The table** (`results/speed/history.tsv`): a line per prompt and run with the commit, the
date, the clock, which measurement and its flags, the prompt and its tokens, `prefill_tps` and
`decode_tps`. A run that is a measurement (the outputs, the clock, the reads) is appended,
slower or faster. The commit gets a "+" when the engine's sources differed from it; a change
to a script or a document does not count.
- Put in by hand, for the history since the prompt work began: generation at step 209's
  commit from that day's `check.py complete`, and the prompt at the commits of steps 211, 215,
  216, 219, 221, 222 and 224 from their `run.txt` files. 6,106 tokens at step 221's commit was
  not timed with `--canon` and is left out.
- The two measurements use different settings: `--prefill-load` does not run with the adaptive
  cache yet. So a held-out line's `prefill_tps` is the chunk path on 17-91 tokens, and a long
  prompt's `decode_tps` is the plain loop's (22 t/s). When the two run together one set of
  runs can give both columns.

**The page** (`scripts/speed_page.py`, `scripts/speed_page.html`): the table as two charts
over the commits, the prompt at both lengths and generation's held-out mean, and the points.
The check writes it to `data/speed-page/index.html`; published as
<https://claude.ai/artifact/8FdxLAnKUSZzNXmKEcU2EZ>. Publishing is not part of the check: a
Claude Code session republishes the file. The page was not looked at in a browser on this
machine (none here that runs headless); its script was only parsed.

**The first run** (`results/speed/check-speed-first.txt`, commit f28b1ac, 20 min, a start
waiting 47 s): all checks passed.
- Generation: mean 44.80 t/s against the baseline's 44.88 (step 209's commit: 44.84). The
  prompt work has not moved it.
- The prompt: 129.75 t/s at 1,989 tokens and 156.46 at 6,106, both 0.2% under step 224's.

## Step 226: the many-input fp8 kernel on step 104's layout

The fp8 matrix products were 2.5 of a prompt token's 6.4 ms (step 224). First the kernel
alone at the prompt's size, 256 inputs, at today's clock (`bin-hip/bench-fp8 --gemm`,
`results/prefill/1202-fp8/bench.txt`), and the first table already had the finding:

| matrix (us per call, 256 inputs) | many inputs, as it was | 8-input slices | now |
|---|---|---|---|
| attention output A (8,192 x 4,096) | 4,058 | 2,883 | 2,585 |
| attention output B (5,120 x 8,192) | 4,497 | 3,249 | 3,013 |
| shared expert gate, up (2,304 x 5,120) | 1,303 | 1,350 | 832 |
| query A (1,280 x 5,120) | 731 | 974 | 460 |
| key/value (512 x 5,120) | 303 | 799 | 185 |
| engram (25,600 x 6,144) | 17,192 | 11,929 | 11,557 |

On the largest matrices the many-input kernel was slower than the one it replaced. It was
tuned in step 40, at clock level 2. Since then the 8-input kernel got row padding (step 101)
and step 104's layout: a row's 64 specification lanes on fewer physical lanes, several
accumulators per lane, so a block covers more rows and the decoded inputs in shared memory
serve more of them. The many-input kernel kept the old layout for rows of 64 lanes: a block
of 8 rows decoding a tile of inputs for itself. The matrices whose rows use 8 or 16 lanes
reach 4-5 G multiply-adds per ms at 256 inputs; these got 2.2-2.5.

**Now** (`fp8_gemm_virt_kernel`): the many-input kernel with step 104's layout, the input tile
picked by the grid's second dimension. The same steps per specification lane in the same
order and the same tree, so every result is bit-identical to a one-input call.
- Swept (`--gemm-virt`): 8, 16 or 32 physical lanes, 1, 2 or 4 rows per lane group, tiles of
  4 to 16 inputs. 32 lanes, 2 rows, 8 inputs is the fastest on every matrix, and a sharp
  optimum: tiles of 6 and 12 are 15-35% slower, 16 nearly 2x.
- It is the built-in choice for rows of 64 lanes (`fp8_gemm`, called for more than 8 inputs);
  `DS_FP8_GEMM_VIRT=0` gives step 40's kernel. The matrices with 8- and 16-lane rows are
  untouched.
- Against 8-input slices of the same layout the gain is the grid: 1.1x on the large matrices,
  1.6-4.3x where a slice has too few rows to fill the die.

**Checked.** In the benchmark every result against one-input calls bit for bit, at 8, 64,
100, 256 and 512 inputs. In the engine (`run.txt`): the `--canon` outputs are the reference
bytes at 1,989, 6,106 and 30,504 tokens, on the chunk path (also with chunks of 100), with the
draft and speculative decoding, with chunks of 200, 100 and 14 and with `--no-overlap`; fast
outputs with the old and the new kernel are equal on both paths. `scripts/check.py default`:
all checks passed, with and without `DS_PREFILL_LOAD=1`.

**Speed** (`--prefill-load`, one binary, `DS_FP8_GEMM_VIRT=0` and the default in turn; t/s):

| | step 40's kernel | now | |
|---|---|---|---|
| 1,989 tokens, `--canon` | 129.9, 129.8 | 132.3, 132.2 | +2% |
| 6,106 tokens, `--canon` | 156.5, 156.6 | 177.1, 176.9 | +13% |
| 6,106 tokens, fast | 157.2, 157.1 | 177.7, 177.4 | +13% |
| 30,504 tokens, `--canon` (one run; before: step 224) | 137.3 | 153.2 | +12% |

- **At 1,989 tokens the loads are the limit.** The host waited 2.8 s of the 15.0 for them
  (1.66 s with the old kernel, 1.0 before step 224): each gain in compute since step 222 has
  gone mostly into that wait.
- **The chunk path**: +1% with `--canon` (70.4, 70.6 against 69.6, 69.8 t/s at 1,989 tokens;
  the CPU's experts set the pace). In fast numerics the two repeats disagree (103.3 against
  97.5, then 97.4 against 103.0): that path has two speeds from run to run (step 211), and
  two pairs do not separate them.
- `--profile` at 6,106 tokens, ms of the prompt: the attention output 8,188 -> 5,176, the
  shared expert 3,367 -> 2,360, the query 2,807 -> 2,552, the engram 941 -> 650. The
  attention core, unchanged at 12,988, is 38% of the prompt.
- Generation uses the kernel only above 8 inputs, so it should not move; `check.py speed`
  after this commit measures it.

**A prompt token at 6,106 tokens** (5.65 ms; 6.4 in step 224; the fp8 line is step 224's less
what the benchmark says was saved, the profiler was not run again):

| | ms |
|---|---|
| the attention core | 2.1 |
| the fp8 matrix products | 1.7 |
| the other kernels | 0.9 |
| waiting for the other dies' experts | 0.5 |
| the stream's copies | 0.1 |
| between layers and the rest | 0.3 |

What this step says about method: a kernel choice measured at one clock and before two
later improvements of its neighbour was still "the built-in choice" five weeks on. The
benchmark that would have shown it took four seconds.

Next: the attention core (2.1 ms: `attn_partial_kernel` 1.68, `attn_combine_kernel` 0.43);
the query's second matrix (8-lane rows, 2.2 ms per unit and layer, now the largest fp8 call);
the loads at about 2,000 tokens.

## Step 227: the attention core, more tokens per launch and a second partial kernel

The attention core was 2.1 of a prompt token's 5.65 ms (step 226): per token and layer up to
640 keys (the window's 128 and 512 compressed ones) against 64 heads of 512 dims, once for
the scores and once for the weighted sum of the values, 42 million multiply-adds. At 421 us
per 8 tokens that is 0.8 G multiply-adds per ms; the fp8 kernels do 3-5.

**The benchmark first** (`bin-hip/bench-slices`, `results/prefill/1202-attn/bench.txt`). It
had zeros for values and one key for every selection; now random values and each token's own
512 of 1,526 compressed rows: 464 us per 8 tokens instead of 383 (the engine: 421).
- **Where the time is**, one pass switched off at a time: without the weighted sum 348,
  without the scores 192. The score pass is the larger part, about 270 us; its thread
  computes one (head, key) score with both operands read from shared memory, the keys copied
  there first: two loads per multiply-add.
- **A launch of 8 tokens does not fill the die.** The same kernel at 16, 32, 64 tokens per
  launch: 414, 402, 391 us per 8 tokens; for a layer with the window only 133 -> 110, 91, 78.
  8 was step 68's number, chosen for generation's verify steps.

**A second partial kernel** (`attn_partial64_kernel`): a block takes all 64 heads against a
chunk of 32 keys; a thread keeps one key against 8 heads, reads the key from memory four dims
at a time and the heads' queries from shared memory as `float4`: 0.28 loads per multiply-add.
The arithmetic is the first kernel's: per (head, key) the same chain over the dims, the same
shuffles for the softmax, the same order in the weighted sum.
- **My first version was slower and gave other bits**, and each had its own cause.
  - Slower (559 against 464 us at 8 per launch): it has an eighth of the blocks, so a launch
    of 8 tokens filled the die even less. From 32 tokens per launch it is the faster one: 357
    against 402, and 340 against 391 at 64.
  - Other bits (7.1 of 8.4 million outputs, by at most 6e-7): the compiler contracts the new
    loop's multiply and add into one fused operation, and does not do that to the old loop.
    With `#pragma clang fp contract(off)` in the loop the results are the old kernel's bytes.
    So which of the two the old loop is was never written down: it is multiply, then add.
- Not kept: the weights of a key read four heads per load (no change, 331 against 330).

**Now**: up to 64 tokens per launch (`kAttnMaxTok`; `DS_ATTN_TOK=8`: as before), and the
second kernel from 17 tokens per launch (`DS_ATTN_OLD=1`: the first kernel always). At 8 and
below, which is all of generation, the first kernel runs as before. The scratch for the
partials grows from 21 to 168 MB on die 0, which has 32,183 of 32,752 MB in use during a
prompt.

**Checked.** The benchmark's results as files, old and new kernel at 8 and at 64 per launch,
three passes (512 keys, the window only, mixed key counts near position 40): the same bytes.
In the engine `DS_ATTN_CHECK=1` (step 68: every token of a launch again in a one-token
launch, which is the first kernel) in nine runs, 0 tokens differ: 1,220,440 at 30,504 tokens;
6,106 tokens on the chunk path and in fast numerics; with the draft; chunks of 200, 100, 14
and 6; `--no-overlap` (`run.txt`). The `--canon` outputs are the reference bytes in every
run, fast outputs with and without the change are equal. `scripts/check.py default`: all
checks passed, with and without `DS_PREFILL_LOAD=1`.

**Speed** (`--prefill-load`, one binary, `DS_ATTN_TOK=8` and the default in turn; t/s):

| | 8 per launch | now | |
|---|---|---|---|
| 1,989 tokens, `--canon` | 131.3, 131.7 | 132.4, 132.7 | +0.8% |
| 6,106 tokens, `--canon` | 175.6, 175.4 | 194.8, 194.7 | +11% |
| 6,106 tokens, fast | 176.7, 176.7 | 198.1, 198.8 | +12% |
| 30,504 tokens, `--canon` (one run; before: step 226) | 153.2 | 168.0 | +10% |

- The two parts at 6,106 tokens, `--canon`: 64 per launch with the first kernel 186.2, 186.0;
  the second kernel then 194.8.
- At 1,989 tokens the host waits 3.5 s of 15.0 for the loads (2.6 s at 8 per launch).
- The chunk path does not move (70.6, 70.5 against 69.9, 70.7 t/s at 1,989 tokens).
- `--profile` at 6,106 tokens: the attention core 12,988 -> 9,103 ms of the prompt.
- Fast is 2% ahead of `--canon` now (198 against 195); they were within 1%. The wait for the
  dies' experts is what `--canon` has more of.
- **Not explained:** the control with 8 per launch is 175.4-175.6 t/s, and step 226 measured
  177.0 on its build. 1%; the launch's argument grew from 96 to 768 bytes, which I have not
  tested as the cause. Generation's launches carry it too: `check.py speed` after this commit.

**A prompt token at 6,106 tokens** (5.13 ms; the attention core from `--profile`, the others
as in step 226):

| | ms |
|---|---|
| the fp8 matrix products | 1.7 |
| the attention core | 1.5 |
| the other kernels | 0.9 |
| waiting for the other dies' experts | 0.6 |
| the stream's copies | 0.1 |
| between layers and the rest | 0.3 |

The core is still at about 1 G multiply-adds per ms. What I would look at next in it: the
weighted sum (it re-reads a chunk's keys once per 8 heads), and one launch per unit instead
of four. Beside it: the query's second matrix (8-lane rows, the largest fp8 call), the wait
for the dies' experts, and at about 2,000 tokens the loads, which now take almost every gain.

## Step 228: the attention core's weighted sum

Step 227's second kernel made the scores cheaper and left the weighted sum of the values as
it was: a thread owns 2 dims and, for 8 heads at a time, walks the chunk's 32 keys, so a
chunk's keys are read once per 8 heads, eight times per block.

**Swept** on builds with the split as constants (`results/prefill/1202-attn-pv/bench.txt`; us
per 8 tokens at 64 per launch, the window and 512 keys; every variant the old kernel's bytes):

| dims per thread | heads per pass | us |
|---|---|---|
| 2 | 8 (step 227) | 341 |
| 2 | 16 | 291 |
| 4 | 8 | 290 |
| **4** | **16** | **264** |
| 8 | 8 | 273 |
| 8 | 16 | 338 |
| 4 | 32 | 316 |

Fewer and larger loads help until the accumulators no longer fit: 64 per thread at 4 x 16,
128 at 8 x 16 and 4 x 32. How many keys are loaded ahead (2 to 16) changes nothing.

**Now**: 4 dims per thread, one `float4` load per key, 16 heads per pass; the two halves of
a block take the four passes in turn. Per (head, dim) the keys in the same order.
- **The form of a step is written out.** In the first kernel `acc += p * kv` is compiled to
  one fused multiply-add: with contraction off the results differ, with `fmaf` they are the
  same bytes. The new code calls `fmaf`. So the first kernel's two loops differ: the scores
  multiply and then add (step 227), the weighted sum is fused. Neither was a decision; both
  are now explicit in the second kernel.
- **The threshold**: the second kernel is the faster one from 16 tokens per launch (321
  against 415 us; 17 in step 227). At 8 per launch it wins with compressed keys (443 against
  465) and loses with the window only (196 against 133), so generation keeps the first.
  `DS_ATTN_NEW_FROM=N` sets the threshold, `DS_ATTN_OLD=1` is "never".

**Checked.** The benchmark's result files against the first kernel's at 1, 3, 5, 8, 16, 48
and 64 tokens per launch: the same bytes. `DS_ATTN_CHECK=1` in nine runs, 0 tokens differ
from one-token launches: 1,220,440 at 30,504 tokens; the chunk path and fast numerics at
6,106; the draft; chunks of 100, 40, 14 and 6; `--no-overlap` (`run.txt`). The `--canon`
outputs are the reference bytes, fast outputs with the first and the second kernel are equal.
`scripts/check.py default`: all checks passed, with and without `DS_PREFILL_LOAD=1`.

**Speed** (`--prefill-load`; t/s; step 227's column is that step's runs, its kernel is not in
this build; the first kernel at 64 per launch is 186.2, 186.3 on both builds):

| | step 227 | now | |
|---|---|---|---|
| 1,989 tokens, `--canon` | 132.4, 132.7 | 134.5, 133.8 | +1% |
| 6,106 tokens, `--canon` | 194.8, 194.7 | 202.7, 202.7 | +4% |
| 6,106 tokens, fast | 198.1, 198.8 | 207.6, 207.7 | +5% |
| 30,504 tokens, `--canon` (one run each) | 168.0 | 176.1 | +5% |

`--profile` at 6,106 tokens: the attention core 9,103 -> 7,442 ms of the prompt (12,988
before step 227). At 1,989 tokens the host waits 3.6 s of 14.8 for the loads.

**A prompt token at 6,106 tokens** (4.93 ms):

| | ms |
|---|---|
| the fp8 matrix products | 1.7 |
| the attention core | 1.2 |
| the other kernels | 0.9 |
| waiting for the other dies' experts | 0.6 |
| the stream's copies | 0.1 |
| between layers and the rest | 0.4 |

The core in the benchmark is 264 us per 8 tokens, of which the scores are still the larger
part. Next: the fp8 products again (the query's second matrix, 8-lane rows, is the largest
call), the scores, the wait for the dies' experts; at about 2,000 tokens the loads.

## Step 229: the query's second matrix measured, nothing kept; the traces again

A measurement, no change to the engine. The query's second matrix (`attn_q_b`: 32,768 rows
of 1,280, 42 MB) is the largest single fp8 call of a prompt unit, 2.2 ms per unit and layer,
0.34 ms per token. Three experiments (`results/prefill/1202-qb/qb.txt`, the code as
`experiments.patch`):

**More instances.** The built-in choice (2 rows per lane group, tiles of 16 inputs, three
blocks per CU allowed) against 22 others at today's clock, the lesson of step 226 applied
first: it is still the fastest, 2,154-2,213 us at 256 inputs. The nearest are tiles of 12
(+7%) and 4 rows (+11%). The same tile with another register bound is 33-66% slower: the
optimum is one the compiler's register allocation makes, and it is sharp.

**What bounds it**, one part switched off at a time (us per call; 2,208 as it is):

| | us | |
|---|---|---|
| no weight loads (weights from constants) | 1,575 | -29% |
| no dot products (the loads and decodes stay) | 1,483 | -33% |
| no shared-memory reads of the inputs | 1,939 | -12% |
| the input tile decoded once, not per K tile | 2,074 | -6% |

No part dominates. At 4.9 G multiply-adds per ms it is the most efficient fp8 call already.

**The grid swapped.** Every one of the 16 input tiles reads the whole matrix; with the tiles
along x and the row blocks along y the tiles of a row block are dispatched together. In the
benchmark, the same bits: this matrix 5% slower, every other one 3-11% faster (the attention
output's second matrix 3,033 -> 2,753 us, the engram's 11,567 -> 10,362).

In the engine it is 0.2%: 202.9, 202.7 -> 203.4, 203.1 t/s at 6,106 tokens. The profile says
where the benchmark's gain went: the shared expert 2,358 -> 2,240 ms of the prompt, the
attention output 5,172 -> 5,227, no gain at all on the largest matrices. The benchmark calls
one matrix back to back, so a call starts with the matrix's last rows still in the cache
and a different order changes how much of that it uses; in the engine every call starts
cold. Not kept: a second launch form for 0.2%.

That caveat reaches back: step 226's per-call table was measured the same way. Its gain did
arrive in the engine (156.6 -> 177.0 t/s, and the profile's groups fell by about what the
table said), because it was the kernel's own work that changed there, not the order of
memory reads. A benchmark of one matrix back to back is good for the first and not for the
second.

**The traces again** (`results/trace/prefill-228/`: 1,989 tokens in both numerics, 6,106
with `--canon`; step 219's stay in `prefill-home/`). Per prompt token at 6,106 tokens, traced
(5.16 ms; 4.93 untraced):
- die 0's own work 4.43 ms: the attention core 1.22, the attention output 0.85, the indexer
  0.43, the query 0.42, the shared expert 0.39, the stream mixing 0.37, the compressor 0.29,
  the rest 0.46;
- die 0 waiting for the other dies 0.61 ms;
- **dies 1-3 are busy with experts 60-64% of the time** (39-42% in step 219's trace): 3.1-3.3
  ms per token against die 0's 4.43. Every gain on die 0 from here moves the limit towards
  them.
- At 1,989 tokens the host waits 2.65 s for loads (1.33 ms per token), die 0 waits 1.02 ms
  per token for the other dies with `--canon` (0.68 fast), and the loaders of dies 2 and 3
  are in a load 92% and 97% of the prompt: the bus is the limit there, as steps 224-228 found
  one by one.

Next: the wait for the other dies' experts, which is the dies' own time more than the copy
back: what an expert unit costs there (0.53 ms per token of `canon_gate_up_kernel` alone on
die 0's empty launches in step 224's trace says the kernel has a floor worth looking at);
the attention core's scores; and the loads at short prompts.

## Step 230: `--prefill-load` with the adaptive cache

The fastest prompt path did not run with the cache, which the fastest generation needs
(step 216: the borrowed slots were the placement's last pairs, and the cache moves those).
Now it does (`results/prefill/1202-cache/run.txt`):

- **The cache lends the slots** (`ExpertCache::lend`): its 768 least used experts on the
  dies that adapt leave the table, chosen anew for every prompt. While a layer's experts are
  in them the cache knows which (`lent_holds`), so their uses are counted.
- **At the end the slots get the prompt's most used experts**, not the lenders (`refill`):
  the same 768 loads, 0.9 s. Without a cache the lenders come back, as before.
- **The cache counts the prompt's last 256 tokens only** (its window), as it would have at the
  end of a prompt it followed chunk by chunk. Counting all of a 6,106-token prompt as one
  block outweighs generation's own uses until 256 new tokens push it out.

With the draft, speculation, `--canon` and the cache at 800 loads/s, 300 generated tokens,
two runs each, the same output bytes on both paths:

| prompt | | prompt t/s | generation t/s |
|---|---|---|---|
| 6,106 tokens | chunk by chunk | 111.3, 111.4 | 40.1, 39.5 |
| | `--prefill-load`, the lenders back, the whole prompt counted | 201.2, 201.1 | 35.4, 35.5 |
| | the slots refilled | 201.4, 201.2 | 36.3, 36.4 |
| | and the last 256 tokens counted (this commit) | 201.9, 201.6 | 36.5, 37.0 |
| 1,989 tokens | chunk by chunk | 69.6, 70.6 | 34.1, 34.1 |
| | `--prefill-load`, the lenders back, the whole prompt counted | 136.9, 136.5 | 29.5, 30.1 |
| | the slots refilled | 136.5, 136.3 | 30.7, 30.9 |
| | and the last 256 tokens counted (this commit) | 140.7, 141.5 | 33.3, 33.5 |

The prompt's speed is the plain loop's (203 and 137). Prompt and 300 tokens together: 38.5 s
against 62.4 at 6,106 tokens, 23.1 against 37.4 at 1,989.

**Generation after it is slower, and it is the cache's state.** Without the draft (600
tokens, 6,106-token prompt, twice): 28.2 t/s after a prompt chunk by chunk, 26.1 after
`--prefill-load`, 7.5%. The cache that follows a prompt chunk by chunk has made its swaps
when generation starts; here only the 768 slots are the prompt's, and about 4,800 loads run
during the 600 tokens, with more experts on the CPU meanwhile. Without a cache generation
does not depend on the prompt's path (26.7, 26.6, 26.5 t/s with the draft).

With the draft the gap is two things: a verify step costs 4% more (the fit: 29.1 + 18.2 n ms
against 28.1 + 17.5 n over 1,053 tokens), and the rule that picks the draft's length takes
another path (672 drafts verified for 566 kept, against 619 for 536).

Tried, not kept: the experts of the tokens before the last 256 remembered as last used then
(the cache orders its unused victims by that). No change: 36.8, 36.9 t/s; 36.1 over 1,053.

`DS_PREFILL_LOAD=1 scripts/check.py default` now exercises the loads in the runs with the
cache too: all checks passed (465 s).

Next: the cache's swaps during the prompt, layer by layer: after a layer its counts are
final and the layers before it need their residents no more.

## Step 231: the cache's swaps during the prompt, and one loader

Step 230 left generation after `--prefill-load` slower than after a prompt chunk by chunk
(36.7 against 39.8 t/s at 6,106 tokens; 7.5% without the draft). Two causes, the second
not the one expected (`results/prefill/1202-cache-layers/run.txt`).

**The swaps between the prompt's layers** (`ExpertCache::step_layer`). When layer L is
done, its counts for the prompt's last 256 tokens are final and the prompt reads no layer up
to L again. So between two layers the cache takes the layer's counts in, publishes the loads
that finished and starts the swaps its policy wants among the layers done, at up to
`--cache-loads` per second of the prompt. 2,750 swaps in a 6,106-token prompt, all the
policy wanted. `DS_CACHE_LAYERS=0`: step 230's behaviour.

Generation then starts with as few experts on the CPU as chunk by chunk (4,450 uses against
4,439 in 300 tokens), and was still 4% behind without the draft: 27.0 against 28.2 t/s.

**What the 4% was.** Not the cache's state: the CPU's uses, the rows per die and layer, the
number of loads in generation (fewer: 1,520 against 2,229) and their spread over the dies
were the same or better. The profile said die 0 waits longer for the dies' experts (4.3-6.1
ms per step against 3.3-4.2), and the traces said when:

| the dies' expert spans in generation, die 2 | mean us | p99 | max | over 1 ms (of 8,000) |
|---|---|---|---|---|
| chunk by chunk | 134 | 254 | 335 | 0 |
| `--prefill-load`, the prompt's own loader | 152 | 827 | 1,781 | 54 |
| that loader destroyed when the prompt ends | 146 | 501 | 1,817 | 48 |
| `--prefill-layers` (no prompt loads) | 135 | 253 | 347 | 0 |
| `--prefill-load`, the cache's loader (this commit) | 138 | 331 | 471 | 0 |

After a prompt whose loads went through a second loader (step 216's, a memcpy into pinned
staging and a copy from there), an expert span that overlaps one of the cache's loads takes
0.27-0.55 ms instead of 0.14-0.18, in bursts after every rebalance. The layer path alone
does not do it, and destroying the loader does not undo it. What state the driver keeps is
not known; the evidence is that it is gone when that loader is never used.

**One loader.** With a cache the prompt's loads go through the cache's loader: one queue
and one stream per die (step 219's rule kept), the direct path from the registered mapping.
A request can be urgent (`ExpertLoader::Request::urgent`): the prompt's loads are, and are
served before the swaps, which take the time they leave. Without a cache: step 216's loader,
unchanged (202.4 t/s, the reference bytes).

With the draft, speculation, `--canon` and the cache at 800 loads/s, 300 generated tokens,
two runs each, the same output bytes:

| prompt | | prompt t/s | generation t/s |
|---|---|---|---|
| 6,106 tokens | chunk by chunk | 111.3, 111.4 | 40.1, 39.5 |
| | step 230 | 201.9, 201.6 | 36.5, 37.0 |
| | the swaps, two loaders | 199.3, 199.7 | 38.6, 38.6 |
| | one loader (this commit) | 201.8, 201.5 | 38.8, 38.9 |
| 1,989 tokens | chunk by chunk | 69.6, 70.6 | 34.1, 34.1 |
| | step 230 | 140.7, 141.5 | 33.3, 33.5 |
| | the swaps, two loaders | 122.2, 121.5 | 31.8, 33.5 |
| | one loader (this commit) | 161.9, 161.9 | 32.5, 32.4 |

Without the draft (6,106 tokens, 600 generated): 27.8 t/s against 28.2 chunk by chunk and
26.1 in step 230.

- **The short prompt is 15% faster than the plain loop's** (162 against 141 t/s): the direct
  loads. The host waits 1.0 s for loads instead of 3.3. The plain loop has no registered
  mapping (registering takes ~36 s at startup), so it keeps the pinned path.
- At 1,989 tokens the swaps starve, as meant: 1,600 of 2,900 published when the prompt ends,
  the rest during generation (32.5 t/s against 33.4 in step 230 and 34.1 chunk by chunk).
- With two loaders the swaps cost the short prompt 14% (122 t/s): a second stream on a die
  again (step 219).

`DS_PREFILL_LOAD=1 scripts/check.py default`: all checks passed (424 s).

In a trace with a cache the prompt's loads are in the rows "GPU n cache loads (host view)".

Next: the direct loads for the plain loop's prompt (the registration at startup is the
cost); what is left of generation's gap (2.5% with the draft, 1.3% without); the speed
check's prompt runs with the cache, so that one set of runs gives both columns.

## Step 232: a least prompt length for `--prefill-load`, and the scripts use it

`scripts/chat.sh` and `scripts/serve.sh` ran the prompt chunk by chunk: 111 t/s on a
6,106-token prompt where `--prefill-load` gives 201 with the same settings since step 231.
They could not simply take the option: its loads are 10,833 experts and 218 GB per prompt
whatever the length, and most prompts of a chat are short.

**What a short prompt costs** (`results/prefill/1202-min/run.txt`; the scripts' settings:
the draft, speculation, `--canon`, the cache at 800 loads/s; the prompts are the first
characters of step 211's 1,989-token prompt; one run each, the same output bytes on both
paths):

| prompt tokens | chunk by chunk | the loads | of it the host waits for loads |
|---|---|---|---|
| 87 | 1.5 s | 11.2 s | 9.7 s |
| 237 | 3.6 | 11.3 | 8.8 |
| 442 | 6.4 | 11.4 | 7.5 |
| 575 | 8.7 | 11.4 | 6.9 |
| 810 | 12.9 | 11.5 | 5.9 |
| 976 | 16.3 | 11.5 | 5.1 |
| 1,478 | 23.1 | 11.7 | 2.9 |

The loads make a floor of 11.2 s and the tokens add 0.03 s per 100; chunk by chunk is
1.5-1.6 s per 100 tokens. The two cross at about 720 tokens. (Steps 216 and 219 had the
crossing "near 1,000", from one prompt of 364 tokens.)

**The least length.** `RtOptions::prefill_load_min` = 700: with `--prefill-load` a prompt
of fewer tokens runs chunk by chunk. `--prefill-load-min N` sets it (0: every prompt
loads). The count is of the tokens the prompt runs, so in a session or on the server it
is the new tokens after what the context keeps. `DS_PREFILL_LOAD=1` in the environment
has no least length: it is for running the checks on the path, and their prompts are
short. With plain `--prefill-load` the engine took the chunk path at 442 and 575 tokens
(6.4 and 8.6 s) and the loads at 810 and 976 (11.5 s each).

**The scripts.** Both have `--prefill-load` now.
- `scripts/chat.sh`, a one-line question: 16 prompt tokens in 0.50 s.
- `scripts/serve.sh`, a request of 6,109 prompt tokens: 30.4 s = 201 t/s; a 14-token
  request after it: 0.43 s.

One thing changes for the server: a prompt of 700 tokens or more that is cancelled keeps
nothing (step 215), where the chunk path keeps its finished chunks. The cancel takes effect
between two layers (0.8 s apart at 6,000 tokens, ~4 s at 30,000) instead of between two
chunks.

`DS_PREFILL_LOAD=1 scripts/check.py default`: all checks passed (420 s). The variable
still loads for a short prompt: an 87-token prompt with it, no cache, 10,833 loads.

The commands in QUICKSTART, docs/server.md and docs/pi.md that the scripts stand for name
the option too. Not done: `check.py speed` (its runs do not take this path: generation's
have no `--prefill-load`, the prompt's are long) and the speed page.

Next: as after step 231 (the direct loads for the plain loop's prompt, generation's gap,
the speed check's prompt runs with the cache).

## Step 233: the prompt's speed against the GPU clock

`scripts/check.py speed` at step 232's commit, sclk 6: generation 44.71 t/s (the baseline
44.88, -0.4%), the prompts 202.9 and 134.3 t/s; all checks passed, the lines are in
`results/speed/history.tsv` and the page is republished. The prompt's stored baseline is
older (156.7 and 130.1) and was left as it is.

Then the person set the clock to level 2 and to level 8, and the two long prompts ran with
`--prefill-load` at each: plain (`--canon`, as the speed check runs them) and with the
scripts' settings (the draft, speculation, the cache at 800 loads/s). One run each, fresh
processes, the same output bytes everywhere (`results/prefill/1202-sclk/run.txt`). The
sclk 6 column is from the speed check above and from step 231's runs.

| prompt t/s | | sclk 2 (1204 MHz) | sclk 6 (1608 MHz) | sclk 8 (1730 MHz) |
|---|---|---|---|---|
| 6,106 tokens | plain | 170.1 | 202.9 | 205.2 |
| | the scripts' settings | 169.6 | 201.6 | 204.3 |
| 1,989 tokens | plain | 130.2 | 134.3 | 132.9 |
| | the scripts' settings | 144.8 | 161.9 | 163.1 |

- **The long prompt, 2 -> 6:** +19% for a clock 34% higher: 5.8 s of 35.9 go. If the time is
  a fixed part plus a part in proportion to 1/clock, 57% of the prompt at sclk 6 is the
  second.
- **6 -> 8:** +1% for a clock 7.6% higher, 0.3 s where that split predicts 1.2. Above level
  6 something else bounds the prompt. Generation flattened the same way (docs/timing.md:
  36.8 / 41.1 / 42.1 t/s at 2 / 6 / 8), and there the rest was the CPU side and
  memory-bound GPU work (step 94); which it is for the prompt is not measured.
- **The 1,989-token prompt, plain:** 130-134 t/s at every level. It waits for its loads
  (2.3 s of 15.3 at sclk 2, 3.9 of 15.0 at sclk 8: what the dies gain, the bus takes).
- **With the cache** (the direct loads, step 231) it waits 0.6-1.1 s and follows the clock
  from 2 to 6 (+12%), then not (+1%).

One run per cell at levels 2 and 8, and the sclk 6 column from other runs of the day: a
difference of a percent between 6 and 8 is not resolved. The clock is back at level 6.

Next: as after step 231.

## Step 234: the documents read again after the prompt round

No code. The documents were checked against the code as it is after steps 211-233; what was
out of date:

- `README.md`, the status: the prompt's entry gave `--prefill-load`'s numbers with step
  211's runs as their source and said the CPU sets the pace for both paths.
- `QUICKSTART.md`: the prompt "in chunks" only; for a long prompt "without the cache and
  without `--canon`" (93 t/s), where `--prefill-load` gives 134-203 with `--canon`; a
  30,000-token prompt at 5-8 min (2.9 with the loads); the long-generation command without
  the option.
- `docs/plan.md`: item 37 "planned", and its "Today" paragraph step 211's state. Now "in
  progress" with where it stands at step 233; the old paragraph is kept as the start.
- `docs/timing.md`, `docs/overview.md`: the chunk path only; each names `--prefill-load`
  and its numbers now.
- `docs/prefill.md`: "the cache takes one step for the whole prompt" (with the loads it
  swaps between the layers).
- `tests/data/speed/prefill.tsv`, the prompt's baseline of `check.py speed`: still step
  224's 156.7 and 130.1 t/s, so a prompt 24% slower than today's would have passed. Written
  by hand from step 232's run (`results/speed/history.tsv`, commit eb8fd51): 202.88 and
  134.32. Generation's baseline is as it was.

Found in order: every `DS_*` variable of `src/` and `apps/` is in a document, every option
in QUICKSTART, every results directory of the round in `docs/reproduce.md`; no debug
switch of steps 230-231 is left in the code.

Not touched: about 30 paths in `docs/reproduce.md`'s rows from before this round that do
not exist as written (relative to `results/`, or moved since).

## Step 235: the paths of `docs/reproduce.md`

Step 234 left about 30 paths in `docs/reproduce.md` that do not exist as written. Read row
by row, most are not mistakes: a row has the commands of its commit, and steps 195-197
moved files after them (`hip/` to `src/`, `bench/` to `tools/`, the tests' data to
`tests/data/`, two test programs to `tests/`). The rows that say so stood below the rows
they are about.

- Wrong as a statement about today: the data table's `tests/fq/` (`tests/data/fq/`), and
  the paragraph of diagnostic switches, which named `hip/rt.cpp`, `hip/dspark.cpp`,
  `hip/fp8_gemv.*` and `hip/kernels.hip` (each variable looked up in `src/`).
- New at the head of the results table, "Paths in the table": the results column is
  relative to `results/`, a row's paths are its commit's, and how to read the old ones.
- Six rows whose results column names a file that moved (steps 152, 187, 188, 190, 191,
  192) give its place now, or that it was removed (step 188's expected file, step 206).

The commands inside the old rows are as they were run.

## Step 236: the environment's switches read in one way

The first of a series of small changes for readability, one per pull request; none changes
what the program does.

The diagnostic switches (`DS_*`) were read with `getenv` in four spellings, each naming the
variable twice or comparing with `nullptr`:

    !getenv("DS_FP8_VIRT") || atoi(getenv("DS_FP8_VIRT"))        on unless 0
    getenv("DS_FP8_PAD") ? atoi(getenv("DS_FP8_PAD")) : 64       a number with a default
    getenv("DS_DRAFT_KEEP_RESIDENT") && atoi(getenv(...))        off unless not 0
    getenv("DS_IDX_CHECK") != nullptr                            set or not

`src/env.h` has two functions for them: `env_has(name)` and `env_int(name, unset)`. 21
reads in `src/`, `apps/ds_completion.cpp` and `tools/bench_slices.cpp` use them
(`env_int("DS_FP8_VIRT", 1)`, `env_int("DS_FP8_PAD", 64)`, `env_has("DS_IDX_CHECK")`).
`DS_ATTN_TOK`'s `max(1, min(...))` is a `std::clamp` now. Left as they are: the reads that
take the variable's text (a file's path, a list) and `DS_EARLY_ROWS`, which already reads it
once.

The Makefile lists headers by hand: `src/env.h` is in `CORE_H` and in the rules of the
`.hip` objects and the four programs that compile `src/fp8_gemv.h`. Two of those rules
(`bench-slices`, `test-topk`) did not name `src/fp8_gemv.h`, which their `kernels.hip`
includes: added.

`make`, `make HIP=1`, `make HIP=1 tests tools`: no new warning (the two of `fp8_gemm_kernel`'s
occupancy target are as before). `scripts/check.py default`
runs while the pull request is in review, as agreed for this round; a failure would be a
change to this commit before it is merged.

In review: the first name, `env_set`, read as a setter (as `setenv` does); it is `env_has`.
`scripts/check.py default` on the first commit: all checks passed (234 s).

## Step 237: the cache's ranking in one function

The second small change of the round. No behaviour changes.

`ExpertCache::rebalance()` and `step_layer()` (step 231) each built the policy's two lists
with the same twelve lines: the newcomers (pairs not on a die, used `min_count` times or
more), most used first, and the victims (pairs on a die other than the fixed one), least
used first; `step_layer` among the layers done, `rebalance` among all. The two sort
comparators were written out twice.

`ExpertCache::rank(n, cand, res)` does it for the pairs [0, n), and its declaration says
what the lists are and how a swap is read from them. `rebalance()` calls it with every
pair, `step_layer(L)` with those of the layers up to L. `lend()` keeps its own order: it
breaks ties by the pair's index as well, so its result is not this one.

`make HIP=1`: built. `scripts/check.py default`, and the same with `DS_PREFILL_LOAD=1` (the
runs with the cache then go through `step_layer`), run while the pull request is in review.

## Step 238: the prompt's choice of path, in named parts

The third small change of the round. No behaviour changes.

`Runtime::prefill` chose between the chunk path and the layer path in one expression of
five conditions, two of them negated and one a negation of a conjunction (step 232 had
added it). It is three named values now, and the comment above lists the reasons in the
same order:

    n_before_last       the tokens of this part of the prompt (the last one is decode()'s)
    needs_chunks        the routing log, or a draft whose window is longer than a chunk
    too_short_to_load   --prefill-load and fewer tokens than its least length
    by_layer            asked for, at least one token, neither of the two above

`make HIP=1`: built. `scripts/check.py default`, and the same with `DS_PREFILL_LOAD=1` and
with `DS_PREFILL_LAYERS=1` (the three values of the choice), run while the pull request is
in review. From this step on the pull request is opened from the session (`gh`).

## Step 239: the expert table's entry by name

The fourth small change of the round. No behaviour changes.

The table that says where an expert runs holds one number per expert: the die and the slot
packed as `die << 16 | slot`, or -1 for the CPU. The packing was written out where it was
used: 17 places in the cache, the prompt's loads, the placement and the dispatch kernel,
as `table[k] >> 16`, `table[k] & 0xFFFF` and `die << 16 | slot`.

`src/kernels.h`, beside the description of the table, has three `constexpr` functions:
`table_entry(die, slot)`, `entry_die(entry)`, `entry_slot(entry)`. Every place uses them,
the kernel included (a `constexpr` function is host and device code). The prompt's map from
a borrowed slot to its index (`LayerLoad::index`) had the same packing as its key and uses
`table_entry` too.

`make HIP=1 all`: built, no new warning. `scripts/check.py default`, and the same with
`DS_PREFILL_LOAD=1` (the prompt's loads read and write the table), run while the pull
request is in review.

## Step 240: the table's "on the CPU" by name

The fifth small change of the round. No behaviour changes.

Step 239 named the two halves of a table entry. The third case stayed a bare number: an
expert that no die holds has the entry -1, tested as `table[k] >= 0` or `< 0` and written
as `= -1`, at 17 places. `src/kernels.h` has `kOnCpu` and `on_die(entry)` for it, and the
cache, the prompt's loads, the placement and the dispatch kernel use them
(`if (!on_die(table[k]) && ...)`, `table[k] = kOnCpu`). In the kernel the two ternaries
now ask the positive question (`on_die(code) ? entry_die(code) : n_dies`).

With this, nothing outside those five lines of `src/kernels.h` knows how an entry is
stored. The person's question in review of step 239, whether the entry should be two 16-bit
fields: yes for reading (named fields, no shifts), nothing in speed or memory; it is now a
change of the type and of those five lines, for a later step.

`make HIP=1 all`: built, no new warning. `scripts/check.py default`, and the same with
`DS_PREFILL_LOAD=1`, run while the pull request is in review.

## Step 241: the prompt's chunk size in one place

The sixth small change of the round. No behaviour changes.

`--prefill-chunk` is held to 1 .. 512 (`kChunk`, what the per-token buffers take). That
clamp, `std::clamp(opt.prefill_chunk, 1, kChunk)`, stood at each of its four uses in
`src/rt.cpp`: the layer path's units, the choice of path, the chunk loop and the profile's
line. `Runtime::chunk_tokens()` (`src/rt.h`) is the one place now.

The entry of two 16-bit fields (steps 239-240) is not taken up: the person's decision after
step 240, the names are enough.

`make HIP=1 all`: built, no new warning. `scripts/check.py default` runs while the pull
request is in review.

## Step 242: the time since a point, in one header

The seventh small change of the round. No behaviour changes.

The runtime had `Clock` and `ms_since(t)` in `src/rt_internal.h`; the program's main file
had its own `Clock` and wrote each elapsed time out
(`std::chrono::duration<double>(Clock::now() - t0).count()`, six times, in seconds and in
milliseconds), and the expert loader did the same with `std::chrono::steady_clock` spelled
in full.

`src/clock.h` has the three: `Clock`, `ms_since(t)`, `s_since(t)`. `src/rt_internal.h`
includes it in place of its own two lines; `apps/ds_completion.cpp` (six times) and
`src/expert_loader.cpp` (two, and its three `steady_clock::now()`) use it. The header is in
the Makefile's `CORE_H`. The tools under `tools/` keep their own timing lines: each is a
program of its own.

`make`, `make HIP=1 all`: built, no new warning. `scripts/check.py default` runs while the
pull request is in review.

## Step 243: a swap's two halves, each in one function

The eighth small change of the round. No behaviour changes.

The cache starts a swap in two places: `step()`, between forwards, from the plan of the
last rebalance, and `step_layer()`, between a prompt's layers (step 231). Both had the same
five lines for the swap itself (the victim leaves the table and its slot, the pair is
marked as loading, the load request is made) and the same nine for what follows (the table
uploaded if it changed, then the loads submitted and counted).

- `ExpertCache::begin_swap(pair, victim)` returns the load request.
- `ExpertCache::start_loads(requests)` uploads the table and submits them. Its comment
  carries the order that matters (rule 2 of the header: a victim's slot is overwritten only
  after the table without it is on the device), which was a comment in one of the two
  copies only.

`lend()` keeps its own lines: its slots get no load, and it marks them as lent.

`make HIP=1 all`: built, no new warning. `scripts/check.py default`, and the same with
`DS_PREFILL_LOAD=1` (the path through `step_layer`), run while the pull request is in
review.

## Step 244: the scripts' settings in one file

The ninth small change of the round. No behaviour changes.

`scripts/chat.sh` and `scripts/serve.sh` each had the three model paths and the engine's
command with "the fastest single-machine settings", written out twice. They had to be
changed together (step 232 added `--prefill-load` to both), and nothing said so.

`scripts/fastest.sh` has the paths and the command as an array (`FASTEST`); both scripts
source it and add their own: `--chat -i -n 30000 --think-show line` for the chat,
`--cache-wait --max-ctx N --requests` for the server. The commands are the ones before,
but for the order of two flags in the server's (`--prefill-load` now stands before
`--cache-wait`).

Run: `scripts/chat.sh` with a one-line question (16 prompt tokens in 0.49 s, "Paris");
`scripts/serve.sh` on another port with one request (14 prompt tokens, "Paris"), its
`info.txt` with the command as expected. `scripts/check.py default` runs while the pull
request is in review.

`scripts/spec-measure.sh` and the checks keep their own settings: they measure named
configurations, not "the fastest".

## Step 245: the start of a prompt's load in one function

The tenth small change of the round. No behaviour changes.

The prompt's loads (`--prefill-load`) start in two places: `load_submit`, a layer's
missing experts before the layer runs, and `load_end`, the borrowed slots' own experts
back when the prompt ends. Both wrote the same four lines: the slot's tag, the count
`load_wait` watches, and the request to the cache's loader or, without a cache, to the
prompt's own (step 231).

`Runtime::load_start(i, tag, layer, expert)` is those lines. The choice between the two
loaders, which is the part of step 231 that is easy to get wrong, is made in one place.

`make HIP=1 all`: built, no new warning. `scripts/check.py default`: all checks passed
(235 s); with `DS_PREFILL_LOAD=1`: all checks passed (422 s).

That second run does not reach both branches, as this entry first said: the cases of
`default` run on one engine, which has the cache, so the prompt's own loader was not used.
The same holds for the runs named in steps 239 and 240. For the branch without a cache,
the speed check's two prompt runs (`--canon --prefill-load`, no cache, 128 tokens): both
outputs the stored bytes (`results/prefill/1201/runs/plain-canon-1-*.out`), 10,833 loads
each, 132.2 t/s at 1,989 tokens and 203.3 at 6,106. A case without a cache on the loads
path in `default` would check this by itself: not added here.

## Step 246: the home die by name

The eleventh small change of the round. No behaviour changes.

The home die is the one that does the dense work (`--gpu`); the others only run experts.
The runtime asked "is this the home die?" as `d.dev == opt.gpu`, or `d.dev == home` with a
local copy of the device, at seven places, and twice worked out with a loop whether any
other die exists (the prompt's loads keep the home die's experts only when there is none).

`Runtime::is_home(die)` and `Runtime::has_other_dies()` (`src/rt.h`, beside `dies`) are
used at all nine. The local `home` in `setup_experts` stays for the two `hipSetDevice`
calls: there it is a device, not a question about a die.

`make HIP=1 all`: built, no new warning. `scripts/check.py default`, the same with
`DS_PREFILL_LOAD=1` (the cache's lending and the layers' loads), and the two prompt runs
without a cache (the placement's lowest-ranked experts lend the slots: the third use), run
while the pull request is in review.

## Step 247: a time on the trace's scale, in one function

The twelfth small change of the round. No behaviour changes.

A `--trace` file's times are microseconds since the trace began (`trace_epoch`). That
conversion, `std::chrono::duration<double, std::micro>(t - trace_epoch).count()`, was
written out at six places: four in `src/rt_trace.cpp`, one in `src/rt.cpp`, one in the
draft (`src/dspark.cpp`, which reached into the runtime for `trace_epoch`).

`Runtime::trace_us(t = now)` (`src/rt.h`, beside `trace_epoch`) is the one place. `rt.h`
includes `src/clock.h` (step 242) and says `Clock::time_point` where it spelled the type
out. A span's duration is computed as before, from its two time points, so a trace's
numbers are formed by the same operations.

`make HIP=1 all`: built, no new warning. A trace of a 60-token reply with the scripts'
settings: 49,295 spans on 10 rows, no negative duration, and `scripts/trace_critpath.py`
reads it (a 1-token verify step 38 ms: front 28.8, the wait for the CPU 6.3, the rest
3.9; docs/timing.md has 38). `scripts/check.py default` runs while the pull request is in
review.

## Step 248: the clock by its one name

The thirteenth small change of the round. No behaviour changes.

Step 242 gave the program's clock a header (`src/clock.h`: `Clock`, `ms_since`,
`s_since`). The rest of the engine still spelled it three ways: `std::chrono::steady_clock`
in full (the cache, the loader's header, the draft, the CPU kernel's header, the reasoning's
view), and a local alias `Clk` in the CPU kernel's two functions. All of them say `Clock`
now, and the view's elapsed time is `s_since(t0)`: 7 files, 29 lines.

`apps/fp8pack.cpp` keeps its two lines: it is a program of its own with none of the
engine's headers.

`make`, `make HIP=1 all`: built, no new warning. `scripts/check.py default` runs while the
pull request is in review.

## Step 249: a check of the prompt's loads without a cache

Not a readability change: a check that was missing (step 245 found it).

`--prefill-load` has two ways to load. With the adaptive cache the prompt's loads go through
the cache's loader (step 231); without one, through the prompt's own (step 216). The checks
reached the first only when `DS_PREFILL_LOAD=1` was set, and the second never: the cases of
`default` run on one engine, which has the cache. The second is what `check.py speed`'s
prompt runs use, so it was looked at only when a speed was measured.

In `default` now, with or without the variable:

- a configuration `plain-load` in `tests/engine.py`: the plain loop on the fixed placement
  with `--prefill-load`. No cache, so no registration: it is ready in 10 s.
- a case `plain-load/prompt/p6000` in `tests/cases_check.py`: step 211's 1,989-token prompt
  (over the least length of 700, so it loads), 128 tokens. Its reply must be the bytes of
  step 211's single run chunk by chunk (`results/prefill/1201/runs/plain-canon-1-p6000.out`)
  and its ids the stored ones.
- a new kind of condition, `says`: a text the engine's own lines must have for that
  request, here `# prompt loads: 10833 experts`. Every path gives the same ids, so the
  reply cannot show which path ran; without this the case would pass with the loads off.

Two controls, each expected to fail and failing:

| the change | the case |
|---|---|
| the configuration without `--prefill-load` | FAIL: the engine did not say "# prompt loads: 10833 experts" (the same ids, as expected) |
| the bytes of the other prompt's run as the reference | FAIL: its bytes are not the single run's |

The case alone: 35 s with the engine's start (`default` 235 s before). `--store --only
plain-load` wrote its ids into `tests/data/cases/expected.json` (58 replies, 1 new).
`scripts/check.py default`, and the same with `DS_PREFILL_LOAD=1`, run while the pull
request is in review.

Still not in `default` without the variable: the loads through the cache's loader (a long
prompt on the `full` engine). The variable's run has them; a case would cost that engine a
30 s prompt.

## Step 250: the usage message in lines

The fourteenth small change of the round. The program's replies and speeds do not change;
the text it prints for a wrong command line does.

`ds-completion` without the arguments it needs printed its usage as one line of 480
characters, and that line had fallen behind: no `--prefill-load` (steps 216, 232), and the
draft, the trace and the record only in a "more: ..." after it.

It is nine lines now, the options in groups under the names the documents use: the
prompt's format, generation, GPUs and experts, the expert cache, speculative decoding, the
prompt's path, looking at a run. The last line still sends the reader to QUICKSTART's
"Options" for what each one does and for the few that are left out (the logs for the
studies, `--no-overlap`, `--record-label`).

`make HIP=1 product`: built; `bin-hip/ds-completion` alone prints the message and exits
with 2, as before. `scripts/check.py default` runs while the pull request is in review.

## Step 251: the model files' paths, one place per language

The fifteenth small change of the round. No behaviour changes.

The paths of the model's three files (the model, its dense weights in fp8, the draft) were
written out in six files: three shell scripts and three Python files.

- Shell: `scripts/model-files.sh` has them, with a word on what each file is.
  `scripts/fastest.sh` (and through it `chat.sh` and `serve.sh`) and
  `scripts/spec-measure.sh` source it.
- Python: `tests/engine.py` had them already for the checks. `scripts/check.py` and
  `scripts/model_cache.py` import them from there in place of their own copies.

Two places are left, one per language, each naming the other. A matrix file
(`tests/data/speed/prefill.matrix` and those under `results/`) keeps its own `set M ...`
lines: a matrix is a record of what was run.

Run: `scripts/chat.sh` with a one-line question ("Paris"); `scripts/model_cache.py
--status` (473 of 473 GiB in the page cache); `bash -n` on the five shell scripts
(`spec-measure.sh` itself is a 10-minute measurement and was not run). `scripts/check.py
default`, which goes through `check.py` and `model_cache.py`, runs while the pull request
is in review.

## Step 252: the command line fills the runtime's options directly

The sixteenth small change of the round. No behaviour changes.

Twelve of the runtime's options (`--gpu`, `--placement`, `--moe-dies`, `--canon`,
`--prefill-chunk`, `--no-overlap`, the five `--cache-*`, `--dspark`) passed through the
program's main file twice: a field in `Args` with its own default (512, 16, 256, 2,
`{0, 1, 2, 3}` again, as in `RtOptions`), and a line that copied it into `RtOptions`
before the runtime started.

`Args` holds an `RtOptions rt` now, and the arguments set its fields (`args.rt.canon =
true`). What is left where the runtime starts is what is not a plain copy: the threads and
the context (shared with `Options`), and the prompt's path, which also reads three
variables of the environment. One file, 22 lines for 40; the defaults are written once, in
`src/rt.h`.

`make HIP=1 product`: built, no new warning. `scripts/check.py default` (its cases, the
sampled run from the command line with its record, the session) runs while the pull
request is in review.

## Step 253: the table's upload in one function

The seventeenth small change of the round. No behaviour changes.

The runtime copies its expert table to the device at four places: once at startup, and
three times around a prompt's loads (the borrowed experts leave the table, a layer's loaded
experts enter or leave it, everything is put back). Each was a `hipMemcpy` with the
pointers and the size worked out in place, the size once as `* 4` and three times as
`* sizeof(int)`, one of them for a single layer's row.

`Runtime::upload_table(L = -1)` copies one layer's entries or all of them. Its declaration
carries the rule the four calls share: only between forwards, because a kernel reads the
device copy.

(The cache uploads the same table through its own pointer, in `start_loads`, step 243: it
does not know the runtime.)

`make HIP=1 all`: built, no new warning. `scripts/check.py default` (the loads without a
cache are in it since step 249), and the same with `DS_PREFILL_LOAD=1` (the loads with the
cache), run while the pull request is in review.

## Step 254: the registration's ranges by name

The eighteenth small change of the round. No behaviour changes.

`register_expert_tensors` (`src/expert_loader.cpp`) registers the expert tensors' memory
with the GPUs in 64 MB pieces. Its first lines rounded each tensor to whole pages with
`& ~(uintptr_t)4095` written twice in one expression, kept the ranges in vectors of
`std::pair<uintptr_t, uintptr_t>` named `r` and `merged`, and undid a registration that
could not finish with the same loop at two places.

- `Range`, `page_floor`, `page_ceil` say what the first lines do; `r` is `tensors`.
- `give_up()` unregisters what was done and returns 0, for a stop and for a failed piece.
- The pause after a piece is `kPause`, beside `kPiece` and the comment that explains both.

`make HIP=1 all`: built, no new warning. `scripts/check.py default` runs while the pull
request is in review; its engine with the cache registers the tensors, and the amount it
reports is compared with the run before (288.8 GB, 4,308 pieces unregistered at the end).

In review: the pause had a name and, five lines above it, a clause of a longer comment as
its reason. The reason stands at the sleep now: between two pieces the memory-map lock is
free, and without the pause this thread would take it again before a waiting thread (the
runtime's host thread, in a token) got in. `scripts/check.py default` on the first commit:
all checks passed (269 s), 288.8 GB registered and 4,308 pieces unregistered, as before.

## Step 255: the placement's slots for a prompt, in their own function

The nineteenth small change of the round. No behaviour changes.

`Runtime::load_begin` prepares a prompt's loads: it picks the slots to borrow, orders
them over the dies, starts a loader when there is no cache, and takes the borrowed pairs
out of the table. The picking had two sources in one `if`: one line for the cache
(`cache->lend`), and fourteen for the placement's last pairs, with the counter they shared.

`Runtime::placement_last_slots(want)` is the second source: the slots of the placement's
last pairs by die, not the home die's when there are other dies. `load_begin` now reads as
its four parts, and the two sources stand side by side as one line each. The per-die lists
have a name, `SlotsByDie`.

`make HIP=1 all`: built, no new warning. `scripts/check.py default` (step 249's case runs
the moved lines: no cache, and the engine must say it loaded 10,833 experts), and the same
with `DS_PREFILL_LOAD=1` (the cache's side), run while the pull request is in review.

## Step 256: the current device by name

The twentieth small change of the round. No behaviour changes.

HIP sends a thread's calls to its current device. The runtime works on the home die and,
around the experts, on the others, and it said so with `CHECK(hipSetDevice(...))` at 17
places: 9 with `opt.gpu`, 2 with a local `home` that copied it, 6 with `d.dev`. One of
them carried a note of a bug: a local `home` that was a die's index had once stood where
the device belongs, which is right only with `--gpu 0`.

`Runtime::use_home()` and `Runtime::use(d)` are the two. Work on another die reads
`use(d); ... use_home();`, and there is no device number to get wrong at the call. The
local `home` is gone; the note is at the declaration.

Left as they were: the destructor's calls, which do not check the result (the process is
ending), and the constructor's loop over device numbers before there are dies.

`make HIP=1 all`: built, no new warning. `scripts/check.py default`, and the same with
`DS_PREFILL_LOAD=1`, run while the pull request is in review.

## Step 257: a pair's key by name

The twenty-first small change of the round. No behaviour changes.

A pair (a layer's expert) is one number in the runtime's table and in the cache's counts:
`layer * n_expert + expert`. That was written out at nine places, as `L * X + e`,
`r.layer * n_expert + r.expert`, `ranked[i].first * X + ranked[i].second`, and back again
as `key / X, key % X` at two.

`pair_key(layer, expert)`, `pair_layer(key)` and `pair_expert(key)` say it, as members of
`Runtime` and of `ExpertCache` (each has its own `n_expert`; the cache does not know the
runtime). Four places in `src/rt.cpp`, five in `src/expert_cache.cpp`.

Left: `Placement::at(L, e)` in `src/expert_pool.h`, which is already a name for the same
index, and one use of that index beside it in the runtime's setup.

`make HIP=1 all`: built, no new warning. `scripts/check.py default`, and the same with
`DS_PREFILL_LOAD=1`, run while the pull request is in review.

## Step 258: the server's generation settings in a function

The twenty-second small change of the round, the first in the server. No behaviour
changes.

`do_POST` in `server/ds_server.py` is 214 lines: it reads the request, builds the prompt,
checks the settings, runs the engine on another thread, and sends the reply whole or as a
stream. Eleven of its lines read `max_tokens`, `temperature`, `top_p` and `seed`, with the
server's values where the request has none, and refused the wrong ones.

`generation_settings(req, temp, top_p, seed)` is those lines, beside `build_prompt`, with
the rule they held in one sentence: the request's own where it gives them, else the
server's, and greedy has `top_p` 1. It is the answer to "which sampling does a client get"
(asked in this round about pi, which sends none: the server's 1.0 / 0.95 / seed 0).

`tests/test_server.py` (the server against a fake engine: the defaults, temperature 0, a
request without `max_tokens`): all checks passed. `scripts/check.py default` runs while
the pull request is in review.

## Step 259: the server, a client that left

The twenty-third small change of the round. No behaviour changes.

While the engine works on a request, `do_POST` notices in three ways that the client is
gone: a part of the stream cannot be sent, the socket is closed, a ping cannot be sent.
Each was followed by the same three lines: the flag and the record, a line in the log, and
the engine told to stop.

`stop_for_gone_client()`, a function inside `do_POST` (it sets the request's own `gone`),
is those lines once.

`tests/test_server.py`: all checks passed. It has two clients that leave, one waiting for
a whole reply and one in a stream, so two of the three ways at least; which of the two
stream ones it took was not looked at. `scripts/check.py default` runs while the pull
request is in review.

## Step 260: the server's message object in one function

The twenty-fourth small change of the round. No behaviour changes.

The server builds the Messages API's message object twice: the reply itself, and, with
its content empty, what a stream starts with (`message_start`). Both were written out in
`do_POST`, 170 characters wide in one place, and each had its own copy of the rule for the
token counts: the prompt's tokens that the engine's context already held are
`cache_read_input_tokens`, and `input_tokens` are the others.

`message_of(mid, model, content, stop_reason, prompt_tokens, kept, generated)` builds
both, and has that rule once, in its description. The keys are in the order they were, so
the JSON a client gets is the same bytes.

`tests/test_server.py` (it reads the whole reply and the stream's first event, and the
counts with 300 tokens kept): all checks passed. `scripts/check.py default` runs while the
pull request is in review.

## Step 261: a request's first line, parsed in its own function

The twenty-fifth small change of the round. No behaviour changes.

`run()` in `apps/ds_completion.cpp` is 340 lines. In its loop, a request from `--requests`
starts with a line `gen n=N [temp=T] [top_p=P] [seed=S] [keep=0|1] bytes=B`, and twenty
lines in the middle of the loop took that line apart.

`parse_request_head(head, rq)` is those lines: it fills a `RequestHead` and returns what
is wrong with the line, or nothing. Its description says which errors are its own (an
unknown first word, a field that is unknown or not a number, no `bytes=`): after those the
input cannot be followed, which is why the loop ends on them. The ranges of the values
stay in the loop, checked after the prompt's bytes are read, so that the next request
can follow.

`make HIP=1 product` and `make product`: built, no new warning. The cases of
`scripts/check.py default` are requests, so they pass through the function, but with good
lines only. The bad lines of each kind are in `tests/requests_test.py`, which is in
`complete` and not in `default`: it is run by itself for this change (`--no-spec`, the
plain loop), with `default`, while the pull request is in review.

## Step 262: where a prompt parts from the context, reported by its own function

The twenty-sixth small change of the round. No behaviour changes.

Still in `run()`'s loop (`apps/ds_completion.cpp`): the block that chooses a request's
context (go on from it, return to the saved point, or start empty; steps 158, 160) ended
with eight lines, some 190 characters wide, that print where the prompt stops agreeing
with the context and the tokens around that place (step 164). They are a report of the
choice and no part of it.

- `report_prefix_mismatch(vocab, ctx, toks, at)` is those lines.
- `common_prefix(a, b)`, how many first tokens two sequences share, was a lambda inside
  the block; it is a function beside it.

The block that is left is the choice and the one line that states it.

`make HIP=1 product`, `make product`: built, no new warning. The machine was restarted
before this step, so the model is read into the page cache first
(`scripts/model_cache.py`). Then `scripts/check.py default`, and `tests/requests_test.py
--no-spec`, which counts the "they part at token N" lines and checks each N.

In review: `report_parting` was a confusing name; it is `report_prefix_mismatch`, and its
description says what is compared (the same first `at` tokens, different after them). The
text it prints is as it was. On the first commit, after the model was read into the page
cache (473 GB at 3.2 GB/s): `scripts/check.py default` all checks passed (285 s),
`tests/requests_test.py --no-spec` all checks passed (67 ok; 37 "they part at token N"
lines, each N its request's). The second is run again on the renamed build.

## Step 263: the two readers of the input by name

The twenty-seventh small change of the round. No behaviour changes.

`run()`'s loop (`apps/ds_completion.cpp`) reads the standard input in two ways, each
written out where it was needed: a session (`-i`) takes a line and strips its line end
(seven lines around `getline`), and `--requests` takes the next line that is not empty
(eight lines around `getchar`).

`read_user_line()` and `read_request_line()` are the two, each with what an empty result
means: for a session an empty line or the end of input, which ends it; for requests only
the end of input, since empty lines may stand between requests.

`make HIP=1 product`, `make product`: built, no new warning. `scripts/check.py default`
has both readers: its cases are requests, and its last check is a session. No check sends
empty lines between requests, so that was run by hand on the plain engine: two requests
with empty lines before, between and after them got their two replies (the same three
tokens each). `default` and `tests/requests_test.py --no-spec` run while the pull request
is in review.

## Step 264: how a reply ended, said by the turn

The twenty-eighth small change of the round. No behaviour changes.

A request's reply ends with a line `end stop=cancel|eos|length ...`. Which of the three it
is was worked out in `run()` (`apps/ds_completion.cpp`), in a condition that only makes
sense with both generation loops in mind: the speculative loop sets `hit_eos` when the
model ends the reply; the plain loop keeps the end-of-sequence id as the last of the
generated ids, one more than were printed.

`Turn::stop(eos)` gives the word, and that difference between the loops is written at it,
beside the fields it is about.

Tried first and dropped: one helper for the two places where a prompt runs in two parts
with a saved point between them (a session with `--think`, a request that saves a point).
They differ in what happens when the second part is cancelled, the request's point being
recorded then too, so the helper either changed that or needed an extra result to keep it.

`make HIP=1 product`, `make product`: built, no new warning. The three endings in both
loops: `scripts/check.py default`, `tests/requests_test.py` and the same with `--no-spec`,
while the pull request is in review.

## Step 265: clang-tidy, set up and run once

The readability round goes on; this step starts a second line beside it: static analysis.
The plan: set the tool up and run it (this step), fix what it finds that is worth fixing
(the next steps), then run it in GitHub's CI and keep it clean.

**The tool.** `clang-tidy` 17, the build that ROCm 5.7.1 has in `/opt/rocm-5.7.1/llvm/bin`
(nothing was installed; Ubuntu 22.04's own package is version 14). It parses the files that
hipcc compiles too, given ROCm's include directory and `-D__HIP_PLATFORM_AMD__`.

**What is new.**

- `.clang-tidy`: the checks. On: `clang-analyzer-*`, `bugprone-*`, `performance-*`. Off,
  each with its reason in the file: `bugprone-easily-swappable-parameters`,
  `bugprone-narrowing-conversions` (59 places, 40 of them a count or a time to a double for
  a rate that is printed), `performance-no-int-to-ptr` (the loader works with addresses).
  Not turned on: `misc-const-correctness` (312 places, 190 in `src/rt.cpp`: a `const` on
  every local would be noise) and `misc-use-anonymous-namespace` (38, style).
- `scripts/tidy.sh`: runs it over `src/*.cpp` and `apps/*.cpp` (13 files, about 20 s with 8
  at a time), prints each finding once and their number by check. Exit code 0 only with no
  finding.

Not covered: `src/*.hip` (the GPU kernels: another language to the compiler), `tests/`,
`tools/`.

**The first run** (`results/tidy/265-first.txt`): 77 findings.

| check | findings | what they are |
|---|---|---|
| `bugprone-implicit-widening-of-multiplication-result` | 59 | `int * int` used as a `size_t` or a pointer offset: the product overflows before it widens. 41 of the file's findings are in `src/rt.cpp`. To be read one by one |
| `performance-inefficient-vector-operation` | 8 | `push_back` in a loop without `reserve` |
| `performance-unnecessary-value-param` | 4 | a parameter copied that could be a reference |
| `clang-analyzer-deadcode.DeadStores` | 4 | a value stored and never read, in `src/rt.cpp` |
| `clang-analyzer-optin.performance.Padding` | 1 | `class Runtime` has 68 bytes of padding (there is one of it) |
| `clang-analyzer-core.UndefinedBinaryOperatorResult` | 1 | `src/engram.cpp:14`: `tok[0]` would be read unset if the model's n-gram length were 0 |

A mistake of my own on the way: a first count by check, before the script, showed no
finding of the analyzer. The pattern that pulled the check's name out of a line had only
lowercase letters, and the analyzer's names have capitals (`deadcode.DeadStores`), so six
findings were in the output and not in the count. The script's pattern has both, and its
total is the number of lines, which does not depend on the pattern.

No program changed in this step, so no check was run for it.

## Step 266: the widened products of four files

Static analysis, second step: the first 28 of the 59 findings of
`bugprone-implicit-widening-of-multiplication-result`, in `src/canon_dot.cpp` (6),
`src/model.cpp` (5), `src/dspark.cpp` (6) and `src/cpu_moe.cpp` (11). No behaviour changes.

What the check finds: a product of two `int`s used where a wider type is wanted, a `size_t`,
an `int64_t` or a pointer's offset. The multiplication is done in `int` and only its result
is widened, so it would overflow at 2^31 although the place it goes to has room.

Read one by one, none of the 28 can overflow at this model's sizes. They are of four
kinds:

| kind | places | example | the largest value |
|---|---|---|---|
| a block's offset in a vector | 9 | `x + b * QB` | the vector's length: 5,120 (the hidden size) |
| an index of two | 4 | `T[2 * k]` | 7 |
| a count of bytes or elements | 8 | `upload(v.data(), B * 4)`, `AB * QB` | 10,240 (`2 * E`) |
| a tensor's shape from the model's parameters | 7 | `{h.o_groups * h.o_lora, E}` | 32,768 (`n_head * head_dim`, 64 x 512) |

(The sizes are the model's own, read from its first file: hidden 5,120, 64 heads of 512,
8 output groups of rank 1,024, 32 index heads of 128, 4 streams. This table first had 4,096
and 16,384, written from memory; the commit's message still has them.)

So this step fixes no bug. Each place now does the product in the type it is used as:
one operand is cast (`x + (size_t)b * QB`; `(int64_t)` where the callee or the shape takes
that), and the two loops over `2 * k` count in `size_t`. 24 lines in four files.

Why change lines that are right: the check stays on, because the same pattern with a
layer's or the table's size as an operand is a real overflow here (the model's files are
473 GB), and a check that is on is only of use when its list is empty.

`scripts/tidy.sh`: 49 findings (`results/tidy/266.txt`; 77 before), no widening one outside
`src/rt.cpp`, which has the other 31. `make HIP=1 all`, `make all`: built, no new warning.
`scripts/check.py default` runs while the pull request is in review (the changed lines are
in the expert arithmetic of every reply, on the CPU and in the canonical order).

## Step 267: the widened products of the runtime

Static analysis, third step: the other 31 findings of
`bugprone-implicit-widening-of-multiplication-result`, all in `src/rt.cpp`. No behaviour
changes, and again no bug: the largest of these products is a chunk's 512 tokens times a
few thousand.

Two kinds, and the larger one had a better fix than a cast:

| kind | places | before | after |
|---|---|---|---|
| a copy's length in bytes | 19 | `HD * 4`, `KE * 4`, `E * 4` | `HD * sizeof(float)`, `KE * sizeof(int)`: the product is a `size_t`, and the 4 says what it is |
| an allocation's length | 10 | `dalloc<float>(C * HC)` | `dalloc<float>((size_t)C * HC)`, as the lines around them already had |
| a row's offset | 2 | `rids + t * kMoeIdStride` | `rids + (size_t)t * kMoeIdStride` |

For each `* 4` the element's type was read where the buffer is declared: the router's ids
and the index's top-k are `int`, the rest `float`.

`scripts/tidy.sh`: 18 findings (`results/tidy/267.txt`; 49 before, 77 at the start), none
of this kind. What is left: 8 `push_back` without `reserve`, 4 parameters by value, 4 dead
stores, the padding of `class Runtime`, one read of a possibly unset value.

`make HIP=1 all`: built, no new warning. `scripts/check.py default`, and the same with
`DS_PREFILL_LOAD=1`, run while the pull request is in review.

## Step 268: four dead stores and four parameters by value

Static analysis, fourth step: eight findings that are what they say. No behaviour changes.

**Values stored and never read** (`clang-analyzer-deadcode.DeadStores`, all in
`src/rt.cpp`), each a leftover of an earlier version of its function:

| where | the variable |
|---|---|
| the constructor, mapping the fp8 file | `n`, the data's length, computed beside its offset |
| `attn_prep` | `HD` and `eps`, declared with the function's other sizes |
| `moe_launch` | `local`, set when the home die has experts. (The function after it has its own `local`, which is read: that one stays) |

hipcc compiles these files without `-Wall`, so the compiler had not said it.

**Parameters taken by value that are only read** (`performance-unnecessary-value-param`).
None of the four is on a path where a copy costs anything that could be measured:

| where | |
|---|---|
| `Runtime::tap(..., std::vector<int64_t> ne)` | a `const&` now. Its callers write the shape in braces, so a temporary vector is built either way and nothing is saved at run time: the declaration now says that the function only reads it |
| the draft's `f32` lambda in `src/dspark.cpp` | the same, at load |
| `ExpertCache`'s constructor, `pools_` | a `const&`; the member is the one copy |
| `Runtime`'s constructor, `options` | taken by value as before and moved into the member (it has strings and a vector) |

`scripts/tidy.sh`: 10 findings (`results/tidy/268.txt`; 18 before): 8 `push_back` without
`reserve`, the padding of `class Runtime`, the possibly unset value in `src/engram.cpp`.
`make HIP=1 all`, `make all`: built, no new warning. `scripts/check.py default`, and the
same with `DS_PREFILL_LOAD=1`, run while the pull request is in review.

## Step 269: the last ten findings; the list is empty

Static analysis, fifth step. `scripts/tidy.sh` now ends with `# 0 findings` and exit code 0
(`results/tidy/269.txt`): 77 at step 265, then 49, 18, 10.

**Eight `push_back` in a loop without `reserve`** (`performance-inefficient-vector-operation`):
a `reserve` before each loop. Seven are in setup or in a report (the runtime's start, a
prompt's loads, the record, the trace's summary). One is on the path of every forward
with experts on the CPU: `src/cpu_moe.cpp` builds its list of expert groups, a few dozen
entries, and now allocates it once. No speed was measured for it; none is claimed.

**The value that could be read unset** (`src/engram.cpp`). The analyzer's case was an
n-gram size of 0, with which `tok[0]` is read and never written. Looking at it showed the
other end too: the tokens are in `uint64_t tok[8]` on the stack, and nothing checked that
the model's n-gram size is at most 8. A file that said 9 would have written past the
array. This model's file is in range, so nothing was wrong in any run; the check was
missing.

- `Model::load` refuses an n-gram size outside 1 .. `kEngramMaxNgram` (8), with the other
  invariants of the parameters. This is the one change of behaviour in the step, and only
  for a file that could not have worked.
- `engram_rows` has the same bound at its array, where the analyzer (which reads one file
  at a time) and a reader can see it.

**The padding of `class Runtime`** (`clang-analyzer-optin.performance.Padding`, 68 bytes):
the check is turned off in `.clang-tidy`, with the reason beside it. There is one
`Runtime`, and its members are in the order that explains them.

So the tool found one thing worth having in 77 findings: the missing bound, and not by
pointing at it but by pointing next to it. The 59 widened products and the rest were
right as they stood; they were changed so that the list can be empty, and an empty list is
what makes the next finding visible.

`make HIP=1 all`, `make all`: built, no new warning. `scripts/check.py default` (the model
loads, so its n-gram size is in range), and the same with `DS_PREFILL_LOAD=1`, run while
the pull request is in review.

Next: the same run in GitHub's CI, so that the list stays empty.

In review: two of the eight `reserve`s were in `write_record` (`apps/ds_completion.cpp`),
on vectors of strings that existed only to be passed to `json_array`; the function had
four such loops. The question was whether the standard library can now write that as a
pipeline. It can from C++23 (`views::transform` and `ranges::to`), which this toolchain
does not have: the Makefile says `-std=c++17`, and g++ 11's library has no `ranges::to`.
What was done: `json_array` (`apps/record.h`) has a second form that takes numbers, and
the four loops and their vectors are gone. So six `reserve`s were added by this step, not
eight.

A record written before and after (`--record`, the same prompt, 48 tokens): the same keys,
the same arrays (`verified`, `dies`, `placed`, `loads_started_by_die`), the same reply;
what differs is two times and the split of expert uses between GPUs and CPU, which
depends on when the cache's loads land. `scripts/tidy.sh`: 0 findings.

On the first commit: `scripts/check.py default` all checks passed (269 s), with
`DS_PREFILL_LOAD=1` all checks passed (458 s). Neither writes a record, which is why the
comparison above was made by hand.

## Step 270: llama.cpp moves to upstream's current commit

The checks had run against llama.cpp at `e626db7ca` (2026-11-20) since step 175. Upstream's
main branch is 390 commits further, 14 of them in the headers this project compiles
against. Question: does everything still build and give the same bytes at the same speed?
If so the pin moves.

`~/projects/llama.cpp` at `59b716523` (2026-12-03), built with QUICKSTART's two `cmake`
lines; then `make clean && make all && make HIP=1 all` here.

| check | result |
|---|---|
| llama.cpp builds | yes |
| ds-completion builds, CPU and HIP | yes, no new warning |
| `bin/fp8pack` writes `dense-fp8.gguf` again, to another file | byte-identical to the one in use (6.8 GB, 19.1 s) |
| `scripts/check.py default` | all checks passed (273 s) |
| `scripts/check.py speed` | all checks passed (1195 s) |

The speed check's numbers (`results/dist/trunk-59b7165.txt`): the 16 held-out outputs and
the 4 long-prompt outputs are the stored bytes; generation is 44.66 t/s on average against
the baseline's 44.88 (-0.5%); the two long prompts run at 202.69 and 132.48 t/s against
202.88 and 134.32 (-0.1%, -1.4%). Each is inside the check's 2%, so no difference is
claimed either way. Single prompts are between -2.1% and +3.4%.

That was the expected result: the engine takes little from llama.cpp (ggml's tensors and
CPU kernels for the experts on the CPU, the GGUF reader, the tokenizer), and the GPU
runtime's kernels are its own.

**Decision.** The pin is `59b716523`: QUICKSTART, `docs/reproduce.md`,
`docs/llama-cpp-upstream.md`. The results of steps 175 to 269 were made with `e626db7ca`,
and the documents say so; it is the way back.

Limits: `check.py complete` (the longer golden sets, the request and session tests in
full) was not run on the new commit; `default` and `speed` were. Upstream's own programs
still misread these files' Engram table (type 43 is unchanged in its `ggml.h`).

The speed check added its 10 lines to `results/speed/history.tsv` under this repository's
commit `d5ae5ab`, the code they were measured with; the llama.cpp under them is the new
one, which that file has no column for.

## Step 271: upstream's fp8 with scales does not read our Engram table

A question after step 270, answered by reading and written down; no code and no run.

One of the 390 upstream commits is "ggml: support quant scales for fp8 and nvfp4"
(`a38695013`). Does it mean upstream can now read the fp8 Engram table of our files, the
one tensor it gets wrong?

No. Upstream's fp8 (type 43) is one byte per value with its scales in a second tensor
(`<name>.scale`); our table has its scales inside the tensor, one byte per 32 values, and
no such second tensor. The files would have to be made again, and upstream's converter
would then write this table as BF16: 366 GiB where it is 189 now, the whole model about
651 GiB where it is 473. That would buy upstream's own programs on the files, and nothing
for the engine, which decodes the table itself.

Decision: nothing changes. The reasoning, the sizes and what was not checked (whether
upstream now refuses the files or still misreads them silently) are in
`docs/llama-cpp-upstream.md`, "Upstream's fp8 with scales".

The sizes are from the tensors' shapes in the files (256 x 768,022,850 values), read with
`gguf-py`.

## Step 272: a first page for an agent

The first of a list of readability changes (2026-12-04): the project should be easier to
enter, for a person and for an AI agent. Documents only.

What an agent had at the start of a session here: the sandbox's `CLAUDE.md`, 60 KB, of which
this project's part is the rule about documents and three of some forty past mistakes; the
rest is about other projects (Windows, Vulkan, nano-glm). Nothing said how to build, which
check to run after a change, or which of the sixteen documents answers which question, and
`docs/steps.md` (640 KB) cannot be read whole.

`CLAUDE.md` in this directory, about 100 lines, is that page: what the project is and its
words; the build and the four runs of `scripts/check.py` with their times; the clock after a
reboot; the code by directory and file; the documents by question, with how to find one step
in `docs/steps.md`; how a change is made (small, the documents in the same commit, entries in
increasing order); the traps that belong to this project. It owns no fact: each line points
at the document that does, so it has to change only when a path or a command does.

Checked: every path in it exists, the commands are QUICKSTART's, and `--record` does list the
`DS_*` variables that are set (`env_ds_json`, `apps/record.h`). Not measured: whether a
session that starts from it is faster or makes fewer mistakes.

The sandbox's `CLAUDE.md` is unchanged. The list this step starts, in the order proposed: an
index of the steps outside `docs/plan.md`; a table of the `DS_*` switches; `src/rt.cpp` split
by concern, as moves only.

## Step 273: the steps, one row each

The second readability change. Documents only.

Since step 53 every step added a line "Step N: ..." to `docs/plan.md`: what it found, in a
sentence or a few. Those lines are the short account of the work, and they stood where
nobody would look for them: inside the section "Further optimization ideas (2026-10-29)",
between its introduction and its triage, about 400 lines of that file's 970. A reader who wanted
"which step padded the fp8 rows?" had `docs/steps.md` (640 KB) or a grep through a plan.

`docs/steps-index.md` has one row per step, 1 to 273: the number, the title of its section in
`docs/steps.md`, and that line. `docs/plan.md` keeps the items, the dated plans and the ideas
(571 lines) and says where the lines went.

How it was made: a script, run once and not kept, cut the block out of `docs/plan.md` at each
"Step N:" (also in the middle of a paragraph, where the early ones stood), joined each
piece's lines into one table cell, and took the titles from this file's headings. It then
compared the cells, in the block's order and without white space, with the block: equal, so
no character of the text was lost or changed. Two changes of form only: a `|` inside a cell
is written `\|`, and the four ideas listed under step 86 are in its cell with a bullet sign
between them.

| | |
|---|---|
| rows | 273 |
| with a line of their own | 212 (211 moved, and this step's) |
| "with step 63" | 1 (step 64: the two shared a line) |
| a title and no line | 60: steps 1 to 52, and 58, 61, 66, 67, 68, 155, 156, 159 |

The 60 are not filled in here: a move and new text are two changes. For steps 1 to 52 the
short account is `docs/plan.md`'s "Overview" tables and `docs/process.md`'s decision log;
the file says so at its top.

A row keeps its words: "next:" is what was next then. The line of a new step now goes to the
end of `docs/steps-index.md`, not to `docs/plan.md`: this directory's `CLAUDE.md`, the
README's "Docs and commits" and the sandbox's `CLAUDE.md` say so.

Next on the list: a line for each of the 60; the table of the `DS_*` switches.

## Step 274: a line for each of the sixty steps without one

The third readability change, and the second half of step 273. Documents only.

Step 273 left 60 rows of `docs/steps-index.md` with a title and no line: steps 1 to 52, from
before the habit of a line per step, and 58, 61, 66, 67, 68, 155, 156 and 159. Their short
account was spread over `docs/plan.md`'s "Overview" tables and `docs/process.md`'s decision
log, which go by item and by phase, not by step.

Each of the 60 now has a line in the form of the others ("Step N: what was done: the main
number; what was decided"), written from the step's section in this file (lines 142 to 2075
for steps 1 to 52). The rule kept while writing: a line says what the step found with the
step's own numbers, and names what was dropped or reverted as such (steps 40, 44, 46, 47, 52,
61).

A check after writing, by a script not kept: every number in each new line was looked up in
its step's section. All were found but one, the "43" of step 37's line, which is a pointer
to a later step ("the registration; step 43"); step 42's line has such a pointer too, to
step 45. That check finds a number that is not in the step; it does not find a number put
beside the wrong thing, which is what reading is for.

The index's header says which rows were moved from `docs/plan.md` (their words are of their
day) and which were written now. Every row has a line: 274 rows, 273 with a line of their
own and step 64 "with step 63".

Next on the list: the table of the `DS_*` switches.

## Step 275: the switches of the environment in one table

The fourth readability change. A document, pointers to it, and two comments.

The programs read 26 environment variables named `DS_*` (`src/`, `apps/`, `tools/`), a test
and a script one more each. None is an option, so no usage text shows them, and each is read
where it takes effect, some as a `static const` inside a function. What each does was said
at its `getenv` and in two lists that were both partial: 11 names in `docs/reproduce.md`
("Diagnostic switches"), 13 in `docs/testing.md` (the prompt's paths), and two
(`DS_ATTN_DUMP`, `DS_ATTN_PER`) only inside one row of commands.

`docs/switches.md` has them all, by kind:

| kind | switches |
|---|---|
| a path that is not the default (for running the checks on it) | 3 |
| a check: the same work twice, compared | 4 |
| the form before a step, kept for comparisons | 12 |
| logs and profiles | 3 |
| a study of the draft's experts | 2 |
| read by a tool, a test or a script only | 4 |

For each: how it is read, its default, what it does, its step, the file. And a last table of
11 names that `docs/reproduce.md` still uses in the commands of old steps and that a grep
through the code does not find: removed (steps 133, 135), or alive only with a patch from
`results/` or in a build that was not kept.

Two things the table makes visible that the code did not:

- **A switch read as set / unset is on at any value.** `DS_ATTN_OLD=0` turns the old kernel
  on. Eleven of the 28 are read so (`env_has`); the others are numbers or paths.
- **Twelve switches keep the form before a step alive**: a second path through a kernel or
  the runtime that no check runs (the tests set only `DS_PREFILL_LOAD`). Step 135 removed
  such switches once. Whether these stay is left open here: the file's last section.

Checked: a loop over every `"DS_..."` string in `src/`, `apps/`, `tools/` and `tests/` finds
each in the file. Each row's default and meaning were read at its `getenv`; the steps are the
ones the comments and the documents name. One sentence of the file is reasoned and not
measured, and says so: that without `--canon` the switches which change what is loaded where
can change the output's last bits.

The two comments: `src/env.h` and `apps/record.h` named the old lists and now name the file.
`scripts/check.py unit` after them: all checks passed. `docs/reproduce.md`'s list is
replaced by a pointer, `docs/testing.md` keeps its paragraph (it says how the checks use the
variables) and points to the file.

Next on the list: `src/rt.cpp` split by concern, as moves only.

## Step 276: the prompt's loads in a file of their own

The fifth readability change and the first in the code. `src/rt.cpp` was 2,378 lines: every
method of one class, `Runtime`, from the constructor to the prompt's layer path. A reader, or
an agent, who wants one part has to hold the file. The plan: take it apart by concern, as
`src/rt_trace.cpp` was in step 136, in moves small enough to read, each one a move and
nothing else, with everything working after each.

**This move.** The loads of a prompt (`--prefill-load`, steps 216, 219, 230, 231): seven
functions that `prefill_layers` calls and nothing else does, with their state in one struct
(`Runtime::ll`).

| function | what |
|---|---|
| `placement_last_slots` | the slots a prompt borrows without a cache: the placement's last pairs |
| `load_begin` | choose the slots (the cache lends them, or the above), take their pairs out of the table |
| `load_start` | one load into a borrowed slot, by the cache's loader or the prompt's own |
| `load_submit` | start the loads of a layer's experts that no die holds |
| `load_wait` | until the loads started under a tag are done |
| `load_table` | a layer's loaded experts into the table, or out of it |
| `load_end` | everything back; with a cache, what the prompt used most |

They are now `src/rt_prefill_load.cpp`: 148 lines taken out of `src/rt.cpp` in two pieces
(`use_home`, `use` and `upload_table` stood between them and stay: the whole runtime calls
them) and put into the new file in the same order, under a header of 11 lines that says what
the file is and who calls it. No line of the 148 changed (the removed lines of the diff
against the new file's body: no difference). `src/rt.cpp` is 2,230 lines. The class and
`src/rt.h` are as they were: the functions were already declared together there.

The Makefile has the object and its rule (a copy of `rt_trace.o`'s); `src/rt_internal.h`'s
first line names the file.

| check | result |
|---|---|
| `make`, `make HIP=1` (inside `check.py`) | built, no warning |
| `scripts/check.py default` | all checks passed (336 s) |
| `DS_PREFILL_LOAD=1 scripts/check.py default` | all checks passed (459 s) |
| `scripts/tidy.sh` | 0 findings |

The two runs between them go through both callers of this code: `default` has the case
`plain-load/prompt/p6000`, a prompt with the prompt's own loader, and with the variable the
other engine's prompts load through the cache's loader (step 249). sclk 6, the clock set
since the boot of 2026-12-03. No speed was measured: nothing that runs changed.

**The moves after this one**, in the order planned, each its own step:

| file | what moves | lines, about |
|---|---|---|
| `rt_prefill.cpp` | the prompt's paths: `prefill`, `prefill_chunk`, `prefill_layers`, the carry buffers | 480 |
| `rt_attn.cpp` | the attention, the compressor, the indexer's preparation, the engram's rows | 350 |
| `rt_moe.cpp` | `moe_launch`, `moe_finish` | 370 |
| `rt_setup.cpp` | the constructor, `setup_experts`, the destructor (`dalloc` then goes to `rt_internal.h`) | 600 |

What stays in `src/rt.cpp` then: verify, commit and the saved points, the layer's block, the
entry points; about 500 lines. Taking the long functions apart inside (the trace and the
statistics out of `moe_finish` and `prefill_layers`) comes after the moves, not with them.

## Step 277: the prompt's paths in a file of their own

The second move out of `src/rt.cpp` (step 276's plan).

**What moves.** The five functions that are the prompt and nothing else:

| function | what | lines |
|---|---|---|
| `prefill` | the entry: chooses the path, runs the chunks, sums the profile, `decode()` for the last token | 46 |
| `prefill_chunk` | one chunk through every layer (`forward_chunk`), the draft's rings seeded | 13 |
| `carry_reserve` | host memory for what the tokens carry between layers | 14 |
| `carry_stages` | the device stages of those copies | 22 |
| `prefill_layers` | the prompt layer by layer | 267, and 7 of comment |

They are `src/rt_prefill.cpp`: 374 lines, none changed, under a header of 19 lines. The order
is not `src/rt.cpp`'s: `prefill` stands first, because it is the entry and says which of the
two paths runs; then the chunk path, then the layer path with its buffers. The bodies are as
they were: the lines removed from `src/rt.cpp` and the lines of the new file (and of `dalloc`
below), each sorted, show no difference.

**One helper is shared now.** `carry_stages` allocates device memory with `dalloc`, a
template that was `static` at the top of `src/rt.cpp`. It is in `src/rt_internal.h`,
unchanged, where the runtime's files already share `CHECK`. The setup's move (step 276's
table) needed that anyway.

`src/rt.cpp` is 1,844 lines (2,230). `src/rt.h` is untouched. The new file needed
`<unistd.h>` for the `pread` of the engram's rows in `prefill_layers`, which `src/rt.cpp` had
among its includes; `src/rt.cpp`'s own includes are left as they are (some may be unused
now: for the end of the moves).

| check | result |
|---|---|
| `make`, `make HIP=1` (inside `check.py`) | built, no warning |
| `scripts/check.py default` | all checks passed (283 s) |
| `DS_PREFILL_LOAD=1 scripts/check.py default` | all checks passed (458 s) |
| `DS_PREFILL_LAYERS=1 scripts/check.py default` | all checks passed (274 s) |
| `scripts/tidy.sh` | 0 findings |

The three runs are the three ways through the moved code: chunk by chunk, layer by layer with
the loads, layer by layer without. sclk 6. No speed was measured: nothing that runs changed.

Next: the attention (`rt_attn.cpp`).

## Step 278: the attention in a file of its own

The third move out of `src/rt.cpp` (step 276's plan).

**What moves.** A layer's attention and what it prepares:

| function | what | lines |
|---|---|---|
| `attention` | a chunk's tokens: the projections batched, per token the window K/V, the compressor, the indexer and the attention, the output projections batched | 124 |
| `compress_token` | the compressor at decode: a token into its group, pooled when the group is complete | 39 |
| `compress_unit` | the same for a unit of a prompt at once (step 222) | 26 |
| `compress_unit_check` | `DS_CMP_CHECK`: the unit against the tokens one by one | 26 |
| `attn_prep` | per token: the compressed keys it may see, the indexer's top-k | 58 |

They are `src/rt_attn.cpp`: 292 lines with their comments (the table counts the bodies), none changed and in the order
they had, under a header of 14 lines. The removed lines of `src/rt.cpp` against the new
file's body: no difference. Nothing new had to be shared: the functions use the class's
members, the kernels (`kernels.h`) and `env_int`. `src/rt.cpp` is 1,552 lines (1,844);
`src/rt.h` is untouched.

**What does not move, against step 276's table.** The engram's three functions
(`fetch_engram_rows`, `fetch_engram_pending`, `engram`; 58 lines) were listed with the
attention there. They are another module of the model with another caller (the step's
start), so they stay in `src/rt.cpp` until its last pass.

| check | result |
|---|---|
| `make`, `make HIP=1` (inside `check.py`) | built, no warning |
| `scripts/check.py default` | all checks passed (284 s) |
| `DS_PREFILL_LOAD=1 scripts/check.py default` | all checks passed (462 s) |
| `scripts/tidy.sh` | 0 findings (16 files) |

sclk 6. The two runs are generation with speculation (the batched attention of steps 66-68)
and a prompt layer by layer (the unit paths of steps 221-222). `DS_PREFILL_LAYERS=1` alone
was not run this time: the layer path's attention is the same code with or without the
loads. No speed was measured.

**A mistake in the waiting, caught before it was used.** The checks ran detached and a
loop waited for their result files to hold an exit line. The files of step 277's run were
still there under the same names, so the loop returned at once and I reported nothing from
it, but only because a file's header showed the run before's commit when I looked. The
second loop waited for the process to end, and every verdict above was read with its
header: this step's commit (`33ec72d` + changes) and time. A wait on a file needs the file
removed first; a wait on the process does not.

Next: the experts (`rt_moe.cpp`).

**After the merge: a swap file removed.** Step 278's commit carried
`src/.canon_dot.cpp.swp`, the swap file of an editor that had `src/canon_dot.cpp` open while
I committed with `git add ds-completion`, which takes every untracked file under the
directory. The person saw it. It is removed, `.gitignore` has `.*.sw?`, and a commit here
adds its files by name, after a look at `git status`.

## Step 279: the experts in a file of their own

The fourth move out of `src/rt.cpp` (step 276's plan).

**What moves.** The two halves of a layer's experts:

| function | what | lines |
|---|---|---|
| `moe_launch` | the GPU's part, queued: the router, the dispatch of each token's experts to the dies and the CPU, the staging copy to the host, the dies' experts, the shared expert | 126 |
| `moe_finish` | the host's part: the wait for the staged lists, the CPU's experts, the copies back, the sum; and among them the trace's spans, the statistics and the taps | 237 |

They are `src/rt_moe.cpp`: 367 lines with their comments, none changed, under a header of 15
lines. The removed lines of `src/rt.cpp` against the new file's body: no difference. Nothing
new had to be shared. `src/rt.cpp` is 1,185 lines (1,552); `src/rt.h` is untouched.

| check | result |
|---|---|
| `make`, `make HIP=1` (inside `check.py`) | built, no warning |
| `scripts/check.py default` | all checks passed (284 s) |
| `DS_PREFILL_LOAD=1 scripts/check.py default` | all checks passed (460 s) |
| `scripts/tidy.sh` | 0 findings (17 files) |

sclk 6. Each verdict was read with its header (commit `ce9c5d2` + changes); the result
files of the step before were removed first (step 278's mistake). No speed was measured.

Where the runtime's code is after four moves:

| file | lines | what |
|---|---|---|
| `src/rt.cpp` | 1,185 | the constructor, `setup_experts`, the destructor (about 600); verify, commit, the saved points; the engram; the layer's block; the entry points |
| `src/rt_moe.cpp` | 382 | a layer's experts |
| `src/rt_prefill.cpp` | 393 | the prompt's two paths |
| `src/rt_attn.cpp` | 306 | a layer's attention |
| `src/rt_trace.cpp` | 254 | profile, trace, the memory ledger |
| `src/rt_prefill_load.cpp` | 159 | the prompt's loads |

Next: the setup (`rt_setup.cpp`), the last move. Then inside the functions: `moe_finish`
first, where the trace and the statistics stand among the work.

## Step 280: the constructor in a file of its own

The fifth move out of `src/rt.cpp`, and the first half of the last one planned in step 276.
The setup there was one row of about 600 lines; the person asked for moves of a small to
medium size, so it is two: the constructor here, `setup_experts` and the destructor next.

**What moves.** `Runtime::Runtime`, about 360 lines, and the one function only it calls,
`rope_freqs` (the reference's `precompute_freqs_cis`, 16 lines, `static`). What the
constructor does, in its order (its comments and its `mem_mark` lines): the streams and the
dies' contexts; which layers are loaded and whether the kernels fit the model's shapes; the
rotary frequencies; the fp8 file mapped and its matrices uploaded with their row strides; the
small weights from the model; the per-token buffers; the sequence state; the draft; then
`setup_experts()`; last the list of per-token buffers that `set_half` shifts.

They are `src/rt_setup.cpp`: 381 lines with their comments, none changed, under a header of
26 lines (most of it the includes the constructor needs: `gguf.h` and the calls that map a
file). The removed lines of `src/rt.cpp` against the new file's body: no difference.
`dalloc` was shared in step 277, so nothing else had to be. `src/rt.cpp` is 803 lines
(1,185); `src/rt.h` is untouched.

| check | result |
|---|---|
| `make`, `make HIP=1` (inside `check.py`) | built, no warning |
| `scripts/check.py default` | all checks passed (283 s) |
| `DS_PREFILL_LOAD=1 scripts/check.py default` | all checks passed (458 s) |
| `scripts/tidy.sh` | 0 findings (18 files) |

sclk 6; each verdict read with its header (commit `9eeaf02` + changes). No speed was
measured.

Next: `setup_experts` and the destructor into `src/rt_setup.cpp`; then the includes of
`src/rt.cpp`, which five moves have left longer than it needs.

## Step 281: the placement's load and the destructor beside the constructor

The sixth move out of `src/rt.cpp`, and the second half of the setup (step 280).

**What moves.** `Runtime::setup_experts` (97 lines and its comment) and `Runtime::~Runtime`
(135 lines): 235 lines with the blank between them, none changed, to the end of
`src/rt_setup.cpp`. `setup_experts` is the constructor's last part, called from it: per die
the scratch and staging buffers, how many slots fit in the memory that is left, the placement
read and loaded with one thread per die, the draft's experts into the home die's pool, the
[layer][expert] table, and the expert cache when `--cache-loads` asks for it. The destructor
is the other end of the same list: the last synchronize, the counts of the checks and the
profile's reports, then the draft, the CPU kernel, the dies' pools and streams and the home
die's buffers freed. A buffer added to the constructor and its `hipFree` are now in one file.

`src/rt_setup.cpp` is 646 lines (407), `src/rt.cpp` 567 (803). The removed lines of
`src/rt.cpp` against the new file's tail: no difference; `src/rt.cpp` has no added line. The
new file needed `fatal.h` (the destructor's `fatal_phase`), which is also in its rule in the
`Makefile` now. Its header's last sentence, which named `setup_experts` as being in
`src/rt.cpp`, says what the file holds. `src/rt.h` is untouched.

| check | result |
|---|---|
| `make`, `make HIP=1` (inside `check.py`) | built, no warning |
| `scripts/check.py default` | all checks passed (283 s) |
| `DS_PREFILL_LOAD=1 scripts/check.py default` | all checks passed (456 s) |
| `scripts/tidy.sh` | 0 findings (18 files) |

sclk 6; each verdict read with its header (commit `c576e4b` + changes). No speed was
measured.

**A column that the moves left stale.** `docs/switches.md` (step 275) names for each `DS_*`
variable the file that reads it, and for nine of them it said `src/rt.cpp`. Steps 277 to 280
moved every one of those lines and I did not look at that column: after step 280 none of the
nine was read in `src/rt.cpp`. Found here because `setup_experts` reads `DS_EARLY_ROWS`.
The column now says `src/rt_setup.cpp` for the five flags the constructor reads (they are
used in `src/rt_attn.cpp`) and for `DS_EARLY_ROWS`, `src/rt_attn.cpp` for `DS_ATTN_TOK`, and
`src/rt_prefill.cpp` for `DS_CARRY_MAIN` and `DS_CACHE_LAYERS`. The same grep through the
other documents and the comments found four more: `docs/prefill.md` and the header of
`src/rt_prefill_load.cpp` named `src/rt.cpp` for `prefill` and `prefill_layers`
(`src/rt_prefill.cpp` since step 277), and `docs/overview.md` and `docs/testing.md` named
`src/rt.cpp` alone for the runtime (now with `src/rt_*.cpp`). For a move, a grep for the
old file's name through the documents and the comments belongs to the checks. The one
comment was changed after the checks ran; the product was built again.

What `src/rt.cpp` holds now: a chunk's and a token's path (`verify`, `forward_chunk`,
`decode`, `block_pre`, `block_post`), the marks and `commit`, the Engram rows, and small
pieces. Next: its includes, which six moves have left longer than it needs; after that the
long functions from the inside (`moe_finish` first).

## Step 282: `src/rt.cpp` includes what it uses

`src/rt.cpp` began this series with the includes of 2,378 lines and kept them through six
moves (steps 276 to 281). A reader takes the list at the top of a file for what the file
works with, and this one still named `gguf.h`, `sys/mman.h` and `<thread>` for code that is
in `src/rt_setup.cpp` and `src/rt_prefill_load.cpp` now.

**What changed.** For each include, a grep through the file for what the header declares.
Twelve go, with nothing in the file that uses them: `cpu_moe.h`, `env.h`, `fatal.h`,
`fakequant.h`, `gguf.h`, `<fcntl.h>`, `<sys/mman.h>`, `<sys/stat.h>`, `<chrono>`, `<cmath>`,
`<set>`, `<thread>`. Two come, for what the file uses and had through other headers:
`<cstdio>` (`fopen`, `fprintf`) and `<string>`. Left: `rt.h`, `fp8_gemv.h`, `kernels.h`,
`<unistd.h>` (the Engram rows' `pread`), `<algorithm>`, `<cstdio>`, `<cstring>`,
`<stdexcept>`, `<string>`, `<utility>`, `rt_internal.h`. The file is 556 lines (567).
`src/rt_setup.cpp` gets `<thread>`, which `setup_experts` brought with it in step 281. The
other `src/rt_*.cpp` were written with their own lists; the same grep found no unused
include in them.

**The check that fits this change.** Nothing but `#include` lines changed, so the compiled
files should not: `bin-hip/obj/rt.o` and `bin-hip/obj/rt_setup.o`, built from `main`
(`49128d4`) and from this tree with `make HIP=1 product`, compared with `cmp`: the same
bytes, both. The program is the one step 281 checked.

| check | result |
|---|---|
| `rt.o`, `rt_setup.o` against `main`'s (`cmp`) | identical |
| `make`, `make HIP=1` (inside `check.py`) | built, no warning |
| `scripts/check.py default` | all checks passed (283 s) |
| `scripts/tidy.sh` | 0 findings (18 files) |

sclk 6; the verdict read with its header (commit `49128d4` + changes). The run with
`DS_PREFILL_LOAD=1` was left out: with the object files identical it would run the binary of
step 281 again.

This ends the split of `src/rt.cpp`: 2,378 lines in one file at step 275, now 556 lines there
and six files beside it (`rt_setup` 647, `rt_prefill` 393, `rt_moe` 382, `rt_attn` 306,
`rt_prefill_load` 159, and `rt_trace`, 254, from before). Next: the long functions from the
inside, `moe_finish` (237 lines) first: its trace and statistics out of the path of the
arithmetic.

## Step 283: `moe_finish` without its reports

The first change inside a long function. `Runtime::moe_finish` (`src/rt_moe.cpp`) was 237
lines, and 78 of them compute nothing: they write what a `--trace` and a `--profile` show.
A reader after the arithmetic (the CPU's experts, the copies back, the sum) had to read past
them twice.

**What changed.** Two blocks are functions of their own, at the end of the file under a
heading that says nothing there changes what is computed. Their bodies are the old lines,
two spaces less indented.

- `trace_dies_experts(L, M)`: with `--trace`, the number of distinct experts, pairs and
  tokens of each die's span of this layer (19 lines of `moe_finish`).
- `report_cpu_experts(L, M, any_cpu, mk0, t_cpu0, t_cpu1, t_copied)`: with `--profile`, the
  record for the histogram of the CPU's experts and, with the cache, the prefetch prediction
  (step 52); with `--trace`, the CPU's span, its phases and the two spans after it (59
  lines).

Each is called where its block stood, behind the same condition, which stays in
`moe_finish` so that the reader sees there that neither runs by default. `moe_finish` is 162
lines. `src/rt.h` declares the two (private). The timestamps the second one needs were
locals of `moe_finish` and are its arguments; "profile bookkeeping", the span that measures
the block itself, still ends at the block's end.

**A check for what the checks do not run.** No part of `check.py` passes `--profile` or
`--trace`, so "all checks passed" says nothing about these 78 lines. For this step:
`results/trace-profile-same/obs.sh BIN DIR` makes four runs with them, and `cmp_obs.py BASE
NEW` compares two sets: the generated text; per track of the trace every event's name, kind
and arguments other than times, in order; and the profile's counts. Times differ between any
two runs and are not compared. Base: `bin-hip/ds-completion` of `main` (`da5a39d`), copied
before the change.

| run | compared | result |
|---|---|---|
| d: plain decoding, static placement, `--canon`, 48 tokens | text; the trace's 60,128 events (9,909 with arguments); the 7 lines of "CPU experts per layer" | the same |
| b: the 9,000-byte prompt in chunks, plain, without `--canon` | text; the trace's 230,769 events (3,981 with arguments) | the same |
| c: `--spec` with the cache, waited for | text; the profile's sections printed | text the same; "CPU experts per layer" and "prefetch prediction" have the same lines, the same numbers of layers (1,240 and 320) and counts within a few of each other |
| a: `--spec`, static placement | text | the same |

Run c's counts follow which experts the cache has loaded at each moment, so they were not
expected to be equal. Run a was meant to be the first comparison and was not one: its trace
differed, 22 steps without a draft in the base and 11 here. Before blaming the change, the
base binary again: 15. The spec loop decides from measured times whether to draft, so the
sizes of its forwards are not a function of the input; run d (no draft) was added for the
counts. The comparison is in `results/trace-profile-same/step283.txt`.

| check | result |
|---|---|
| `make`, `make HIP=1` (inside `check.py`) | built, no warning |
| `scripts/check.py default` | all checks passed (282 s) |
| `DS_PREFILL_LOAD=1 scripts/check.py default` | all checks passed (458 s) |
| `scripts/tidy.sh` | 0 findings (18 files) |

sclk 6; each verdict read with its header (commit `da5a39d` + changes). No speed was
measured: by default the change is two conditions that were there before, now in front of a
call.

Next in `moe_finish`: the copies back from the dies are spread over three places (issued
after the counts, waited for, copied in), each with its `canon` and `early_gather` cases;
then `prefill_layers`.

## Step 284: the dies' rows back to the home die, in one place

The second change inside `Runtime::moe_finish` (`src/rt_moe.cpp`), and the first of this
series on the default path. How an expert die's results reach the home die was spread over
three places: `moe_launch` issues some copies, `moe_finish` issued others after the counts
were known (31 lines before the CPU's experts) and waited for them and copied them in (17
lines after). Which place does what depends on `--canon` and on the kind of forward, and no
comment said it whole: a reader had to work the four cases out from the conditions.

**What changed.** The two parts of `moe_finish` are functions, their lines unchanged:

- `dies_copy_back(M, n_rows)`: the copies to the host that had to wait for the counts.
  Returns which dies of a short forward had more rows than the early copy took.
- `dies_gather(M, n_rows, more)`: on the main stream, the wait for each die's rows and the
  copy into the home die of what is not there yet.

Above them, one comment with the cases:

| forward | copy to the host | copy into the home die |
|---|---|---|
| short (decode, verify), without `--canon` | `moe_launch` | `moe_launch`, on the gather stream |
| short, with `--canon` | `moe_launch`, a bound of rows (step 97); the rest of a die with more: `dies_copy_back` | `moe_launch`; the rest: `dies_gather` |
| a prompt chunk, without `--canon` | `moe_launch` | `dies_gather` |
| a prompt chunk, with `--canon` | `dies_copy_back` (the number of rows is in the lists) | `dies_gather` |

The home die's own experts write in place. `place_rows(p)`, where place p's rows lie
(`--canon`), was a lambda written out in `moe_launch` and again in `moe_finish`; it is one
inline member in `src/rt.h`. `moe_finish` is 113 lines (162; 237 before step 283) and reads
as its steps: wait for the lists, count, `dies_copy_back`, the CPU's experts and their rows'
copy, `dies_gather`, the sum.

| check | result |
|---|---|
| `make`, `make HIP=1` (inside `check.py`) | built, no warning |
| `scripts/check.py default` | all checks passed (283 s) |
| `DS_PREFILL_LOAD=1 scripts/check.py default` | all checks passed (459 s) |
| `scripts/tidy.sh` | 0 findings (18 files) |
| plain decoding with `--canon`, 48 tokens (run d of step 283's `obs.sh`, without `--profile` and `--trace`) | the text of step 283's base; 29 of 5,760 results needed a second copy |
| the same with `DS_EARLY_ROWS=1` | the same text; 1,338 of 5,760 needed a second copy |

sclk 6; each verdict read with its header (commit `55866ea` + changes). The last two rows
are for the second copy (a die with more rows than the early copy took): the checks run it,
as a decode with `--canon` does 29 times in 5,760, but they do not print that they did, and
`DS_EARLY_ROWS=1` makes it the common case. No speed was measured: the change is two calls
per layer around the same HIP calls in the same order.

One thing learned about this session's shell: `grep` here is a wrapper around a parallel
search, and with several files it prints their matches in no fixed order. Twice a line was
read as the first file's that was the second's (step 283's draft counts, this step's two
counts); both were caught before being written down. One file per `grep` when the order
says which run a line is from.

Next: the CPU's experts in `moe_finish` (two forms, a chunk and a single token, about 40 lines);
then `prefill_layers`.

## Step 285: the CPU's experts as one function

The third change inside `Runtime::moe_finish` (`src/rt_moe.cpp`). The experts no die holds
run on the CPU there, and that was two blocks: one for a chunk (`if (M > 1)`), and a loop
"for every token, while M is 1" for a single token, each with its own copy of the layer's
tensors, the mark and the timer, and three variables (`has_cpu`, `any_cpu`, `cpu_row`) that
both kept up to date in different ways. 41 lines.

**What changed.** `cpu_experts(L, M, has_cpu)`, 22 lines under a comment that says what is
in `h_yr` afterwards (`--canon`: a row per pair, compact; else a row per token). It counts
the pairs from the lists, returns 0 if there are none, and otherwise sets up once (the mark,
the timer, the tensors) and makes one of three calls: `forward_batch` for a chunk,
`forward_canon_rows` or `forward` for a token. It returns the number of pairs; `moe_finish`
takes `any_cpu` from it and uses it where `cpu_row` was. Unlike steps 283 and 284 the lines
are not the old ones. What is the same, by reading: which kernel call is made with which
arguments, the mark before it and only when something runs, what the timer spans, and
`has_cpu`. One value differs and is not read: a single token without `--canon` left
`cpu_row` at 0, and the count is now its pairs; `moe_finish` uses the count only with
`--canon`.

`moe_finish` is 78 lines (237 before step 283) and reads as its steps: wait for the lists,
count, the copies that waited for the counts, the CPU's experts and their rows' copy, the
dies' rows, the sum.

| check | result |
|---|---|
| `make`, `make HIP=1` (inside `check.py`) | built, no warning |
| `scripts/check.py default` | all checks passed (280 s) |
| `DS_PREFILL_LOAD=1 scripts/check.py default` | all checks passed (463 s) |
| `scripts/tidy.sh` | 0 findings (18 files) |
| `results/trace-profile-same/obs.sh` and `cmp_obs.py` against step 283's base | the text of the four runs; the traces of run b (230,769 events) and run d (60,128); run d's profile counts: the same (`step285.txt`) |

sclk 6; each verdict read with its header (commit `2445055` + changes). The comparison of
step 283 was run again because the mark this function sets is the one the profile's
"GPU waits" column reads. Its run b is the single token without `--canon` (8 tokens after a
prompt in chunks), run d the single token with it. No speed was measured: the calls into the
CPU kernel are the same, and a single token's forward allocates nothing new (the vector of
routes is empty unless M > 1).

Next: `prefill_layers` (`src/rt_prefill.cpp`), the longest function left in the runtime's
prompt path.

## Step 286: a speed check after ten steps of moving code; `prefill_layers`, its first two parts

**The speed check.** Steps 276 to 285 moved and restructured the runtime's code and each
said "no speed was measured". The person asked for one run of `scripts/check.py speed` to see
that nothing had moved. At `69acd7e` (step 285), sclk 6, 1,203 s:

| measurement | now | baseline | difference |
|---|---|---|---|
| generation, mean of the 8 held-out prompts | 44.77 t/s | 44.88 | -0.3% |
| the prompt of 6,106 tokens (`p20000`) | 203.04 t/s | 202.88 | +0.1% |
| the prompt of 1,989 tokens (`p6000`) | 136.42 t/s | 134.32 | +1.6% |

All within the 2% the check takes for noise: no difference is claimed, in either direction.
Per prompt, generation is between -1.6% (`geometry`, `py-lru`) and +3.8% (`cpp-matrix`) of
its baseline, with the two repeats of each prompt within 1% of each other. The 20 outputs
are the stored bytes; the second repeat read nothing from storage. The run's ten lines are in
`results/speed/history.tsv`, and the page (the artifact of step 225) is published again with
the point.

**`prefill_layers`.** The longest function left in the runtime: 267 lines in
`src/rt_prefill.cpp`, most of them in four lambdas that capture everything around them
(a unit's front, its back, the fetch of the next unit's stream, the trace's wrapper). It is
taken apart in steps; this one takes the two parts that depend on nothing else:

- `prompt_units(T, &last_chunk_unit)`: how a prompt of T tokens is cut into units (chunks,
  a short one first, each in two halves with `--prefill-overlap`). The unit's type was a
  struct declared inside the function; it is `Runtime::PromptUnit` in `src/rt.h`, so that
  the next steps' functions can take one.
- `carry_begin(toks)`: the carry before layer 0, each token's embedding in every copy of the
  stream, and no selections yet.

The lines are the old ones. `prefill_layers` is 248 lines.

| check | result |
|---|---|
| `make`, `make HIP=1` (inside `check.py`) | built, no warning |
| `scripts/check.py default` | all checks passed (282 s) |
| `DS_PREFILL_LOAD=1 scripts/check.py default` | all checks passed (459 s) |
| `scripts/tidy.sh` | 0 findings (18 files) |

sclk 6; each verdict read with its header (commit `abd7c5f` + changes). The second row is
the one that runs `prefill_layers`: with `DS_PREFILL_LOAD` every prompt of the checks goes
layer by layer.

Next: the engram rows of a unit, which `prefill_layers` fetches with a copy of the loop of
`fetch_engram_rows` (`src/rt.cpp`); then the unit's front and back as functions.

## Step 287: the Engram table's rows are read in one place

The second step into `Runtime::prefill_layers`. An engram layer needs, for each token, the
rows of the Engram table that the token's n-grams hash to, read from the file and decoded
from MXFP8 to floats. That was written twice: in `fetch_engram_rows` (`src/rt.cpp`: a
forward's tokens, every slot) and inside the front of a unit in `prefill_layers` (a unit's
tokens, the layer's slot), where the comment said "fetch_engram_rows, one slot". The same
eight lines of file handling in both: where the table lies in its file, a buffer for a row,
the `pread` with the mapping as the fallback, the decode.

**What changed.** `EngramReader` in `src/engram.h` and `src/engram.cpp`, beside `engram_rows`
(which rows): constructed from the model, and `token(hist, e, q, dst)` writes one token's
rows of slot e as floats. Why the rows come by `pread` and not through the mapping (step 73:
a minor page fault per row) is said once, at the class. The two callers keep what differs
between them: which tokens, which slots, where the rows go and on which stream they are
copied to the GPU. `fetch_engram_rows` is 19 lines (33), the block in `prefill_layers` 13
(22); `prefill_layers` is 239 lines (248). Neither `src/rt.cpp` nor `src/rt_prefill.cpp`
calls `pread` any more: `<unistd.h>` left both.

The reader is made once per forward or unit, as the buffer and the file's offset were before,
so the number of allocations and of lookups is the same.

| check | result |
|---|---|
| `make`, `make HIP=1` (inside `check.py`) | built, no warning |
| `scripts/check.py default` | all checks passed (284 s) |
| `DS_PREFILL_LOAD=1 scripts/check.py default` | all checks passed (463 s) |
| `scripts/tidy.sh` | 0 findings (18 files) |

sclk 6; each verdict read with its header (commit `3c396c6` + changes). The first row runs
`fetch_engram_rows` (every forward of the chunk path and of generation), the second the
unit's rows in `prefill_layers`; a wrong row changes a layer's input, which the logits
checks and the stored outputs would show. No speed was measured.

Next: the unit's front and back in `prefill_layers`, two lambdas of 68 and 22 lines, as
functions.

## Step 288: a prompt unit's front and back as functions

The third step into `Runtime::prefill_layers` (`src/rt_prefill.cpp`). Its core was four
lambdas inside the loop over the layers, each capturing everything by reference: `at`
(where a unit's rows are), `fetch` (the next unit's stream into its stage), `pre_u` (a
unit's front, 59 lines) and `post_u` (its back, 22). The loop that says in which order
fronts and backs are issued, which is the idea of the function, came after them.

**What changed.** The four are members of `Runtime`: `unit_at`, `unit_fetch`,
`unit_front`, `unit_back`, each under a comment that says what it does, in a part of the
file of their own above `prefill_layers`. What they captured is now stated: a struct
`PromptPass` in `src/rt.h` with the prompt's tokens, its units, whether the carry's copies
have their own stream (`aside`), whether the experts are loaded first (`load`), the layer in
work, and an engram layer's history of tokens. `base(u)` and `slot(u)`, two more lambdas,
are `PromptUnit::base()` and `PromptUnit::stage()`.

The bodies are the old lines with the names substituted (`aside` to `p.aside`, `base(u)` to
`u.base()` and so on), and two changes by hand: the unit after this one in the slot is
`k + p.same_slot` (it was computed from the unit's address), and a loop variable `k` in
`unit_front`, which would now hide the function's `k`, is `sel`. `prefill_layers` is 137
lines (239; 267 before step 286): the setup, the loop over the layers with the loads between
them, the order of fronts and backs, and what is done once at the end.

| check | result |
|---|---|
| `make`, `make HIP=1` (inside `check.py`) | built, no warning |
| `scripts/check.py default` | all checks passed (297 s) |
| `DS_PREFILL_LOAD=1 scripts/check.py default` | all checks passed (463 s) |
| `scripts/tidy.sh` | 0 findings (18 files) |
| `--canon --prefill-load -f tests/data/long-prompt.txt -n 16` (2,731 tokens) | the text of the base (`da5a39d`'s binary) |
| the same with `DS_CARRY_MAIN=1` | the same text |
| the same with `--no-overlap` | the same text |

sclk 6; each verdict read with its header (commit `567e42b` + changes). The last two rows
are the branches the checks do not take: the carry's copies on the main stream (`!aside`,
the form before step 224) and units that are whole chunks (no halves). The first of the
three is the default again, on a prompt longer than the checks'. The first attempt at the
`--no-overlap` run failed at once: I had written the option as `--no-prefill-overlap`
without looking it up; the exit code (2) showed it, and the run was made again. No speed
was measured; the three runs' prompt speeds (174, 170 and 86 t/s, the base 173) are one run
each and are not a measurement.

Next: what `prefill_layers` does at its end (the draft's rings, the cache, the two report
lines), and then this series' remaining item in the runtime is done; `run()` in
`apps/ds_completion.cpp` is the next long function.

## Step 289: one layer of a prompt as a function; where the runtime's long functions stand

The fourth and last step into `Runtime::prefill_layers` (`src/rt_prefill.cpp`). After step
288 its loop over the layers still held, between the loads and the profile's sums, the
35 lines that take the prompt's units through one layer: the per-layer setup, the first
fetches, the order of fronts and backs, and the synchronize at the end.

**What changed.** Those lines are `prompt_layer(p)`, unchanged but for the names (`units`
to `p.units`, `halves` to `opt.prefill_overlap`), under a comment with the order
`pre(u0) pre(u1) post(u0) pre(u2) post(u1) ...`. `prefill_layers` is 104 lines and its loop
reads: the loads between two layers, the stop, `prompt_layer`, the profile's sums, the
trace's span. I looked at the function's end (the loads given back, the draft's rings, the
cache's boundary, three report lines) and left it: it is a list of things done once, in an
order that matters (the cache's counts are printed before its step), and a function for each
would only move the list.

| check | result |
|---|---|
| `make`, `make HIP=1` (inside `check.py`) | built, no warning |
| `scripts/check.py default` | all checks passed (280 s) |
| `DS_PREFILL_LOAD=1 scripts/check.py default` | all checks passed (458 s) |
| `scripts/tidy.sh` | 0 findings (18 files) |
| step 288's prompt (2,731 tokens, `--canon --prefill-load`) with `--profile --trace`, against the base binary | the same text; the trace's 247,726 events on 11 tracks the same (names, arguments but times, in order per track); the profile's line: 12 units of up to 256, 655,200 expert-tokens on the GPUs and 0 on the CPU in both |
| the same prompt with `DS_CARRY_MAIN=1`, and with `--no-overlap` | the base's text |

sclk 6; each verdict read with its header (commit `54fc17f` + changes). No speed was
measured.

**Where the long functions stand.** At step 275 `src/rt.cpp` was one file of 2,378 lines
with functions of 267 (`prefill_layers`), 237 (`moe_finish`) and about 360 lines (the
constructor). Now, by measuring: seven files, the longest 647 lines; `moe_finish` 78,
`prefill_layers` 104. The longest that compute are `moe_launch` (125), `attention` (124) and
`forward_chunk` (105). `moe_launch` has one lambda of 31 lines that could follow the way of
step 288; the other two read in order and I would leave them. The constructor (359) and the
destructor (135) are lists of allocations and frees; they could be cut by subject (the
weights, the per-token buffers, the sequence state), which is a matter of taste more than
of reading.

Next, outside the runtime: `run()` in `apps/ds_completion.cpp`; the words of the project in
`src/rt.h` and the names "README step N" in comments; the root README's line.

## Step 290: where a request starts in the context, as a function

The first step into `run()` in `apps/ds_completion.cpp`, the program's main function: 298
lines, in which loading the model, a session's turns, the request protocol and the reports
after a turn are written one after the other, with the loop over turns or requests around
most of it.

**What moves.** With `--requests`, each request's prompt is compared with the context the
engine has kept, and one of three things happens: the prompt goes on after everything there
("continue"), returns to the saved point ("saved"), or starts on the empty context, perhaps
putting a saved point (steps 158, 160, 164). That was a block of 36 lines inside the loop
with a comment of 12, setting five of `run()`'s locals. It is `start_request(rt, vocab,
toks, keep, saved)` with the comment above it, and it returns a struct, `RequestStart`
(`how`, `kept`, `save_at`, `n_ctx`, `with_ctx`). `run()` is 252 lines.

The lines are the old ones with `c.` in front of the five names. The substitution was made
by a script, and it also put `c.` inside two messages ("%zu kept" became "%zu c.kept"). A
comparison of every changed line that holds a string, before against after, showed the two;
they were corrected before the build. The messages are on stderr and no check reads them,
so nothing else would have shown it.

| check | result |
|---|---|
| `make`, `make HIP=1` (inside `check.py`) | built, no warning |
| `scripts/check.py default` | all checks passed (282 s) |
| `python3 tests/requests_test.py` (with speculation) | all checks passed (67 lines "ok") |
| `python3 tests/requests_test.py --no-spec` | all checks passed (67 lines "ok") |
| `scripts/tidy.sh` | 0 findings (18 files) |

sclk 6; the verdict of `default` read with its header (commit `c66e231` + changes). The
request test is part of `complete`, not of `default`, and it is the one that runs this code:
it checks the "prompt" line's `how`, `ctx`, `common` and `kept` for a context that is kept,
for one that is not (`keep=0`), and for the saved point. It was run a third time by
mistake, before the change: I called it with `--help` to see its options, it has none, and
it started. No speed was measured.

Next in `run()`: reading and checking a request (its header, its prompt's bytes, the
values), which is the 30 lines before this in the loop; then a session's turn.

## Step 291: reading a request, as a function

The second step into `run()` (`apps/ds_completion.cpp`). With `--requests` the loop began
with 31 lines that read a request's header and its prompt's bytes and check them, and left
the loop from four places: two `break`s for the end of the input, one for a header that was
not understood, and a `continue` for a value out of range or a prompt that cannot run. Which
of them ends the run and which only this request is the protocol's rule (docs/requests.md,
step 183), and it was spread over those four lines.

**What changed.** `read_request(vocab, max_ctx, rq, toks)` holds the lines and returns one
of three: `Run` (the request's values are in `rq`, its prompt in `toks`), `Next` (answered
with an error, its bytes were read, the next request follows) or `End` (the input ended, or
cannot be followed). The comment above it says which mistake gives which. In `run()`:

    const Request got = read_request(vocab, args.opt.max_ctx, rq, toks);
    if (got == Request::End) break;
    if (got == Request::Next) continue;

The messages are unchanged: the only changed lines that hold a string are two lines of
comment (step 290's comparison). `run()` is 227 lines (298 before step 290).

| check | result |
|---|---|
| `make`, `make HIP=1` (inside `check.py`) | built, no warning |
| `scripts/check.py default` | all checks passed (272 s) |
| `python3 tests/requests_test.py` (with speculation) | all checks passed (67 lines "ok") |
| `python3 tests/requests_test.py --no-spec` | all checks passed (67 lines "ok") |
| `scripts/tidy.sh` | 0 findings (18 files) |

sclk 6; the verdict of `default` read with its header (commit `5712989` + changes). The
request test has a line for each of the three outcomes: an unknown request line and an
unknown field close the run ("; closing", exit code 0); `n=0`, a `temp` or `top_p` out of
range and an empty prompt are answered and the next request runs; the others run.

Next in `run()`: a session's turn (`-i`: the line read, the tokens of the last reply and of
the new turn put together), 18 lines; then the reports after a turn.

## Step 292: a session's turn, as a function

The third step into `run()` (`apps/ds_completion.cpp`). With `-i` each turn after the first
begins with 18 lines in the loop: the user's line is read, and the tokens that must run
before the reply are put together from what the last turn left (with `--think` the context
goes back to the turn's mark and runs `</think>` and the answer again; without it, the
tokens that were printed but not run), the end of sequence and the new turn's text. What a
turn leaves for the next was among the locals of `run()`, declared before the loop.

**What changed.**

- `read_turn(rt, args, vocab, sess, first, toks)` holds the 18 lines and returns false when
  the session ends (an empty line, the end of input, or no room in the context): one
  `break` in the loop for two.
- `Session` is what one turn leaves for the next: the answer after `</think>`, the tokens
  printed but not run, and the three values the turn needs (the `</think>` token, the end of
  sequence, `-n`). The long comment in `run()` on how a session's turns follow each other
  stays where it is.
- `turn_text`, the rendering of a user turn in the model's chat format, was a lambda in
  `run()` that captured `args`; it is a function, and the BOS text a constant.

`run()` is 199 lines (298 before step 290). No message changed (the comparison of step 290).

| check | result |
|---|---|
| `make`, `make HIP=1` (inside `check.py`) | built, no warning |
| `scripts/check.py default` | all checks passed (272 s) |
| `python3 tests/sessions_check.py` | all checks passed: the six sessions print the stored bytes |
| `scripts/tidy.sh` | 0 findings (18 files) |

sclk 6; the verdict of `default` read with its header (commit `9ab5dc1` + changes).
`default` has one session; the six of `complete` were run because they are the cases of this
code: without `--think` at `-n 200` and at `-n 12` (replies cut by `-n`: the pending
tokens), with `--think` at `-n 20`, `45`, `600` and `2500`.

Next in `run()`: the reports after a turn (25 lines), then the setup of the runtime's
options.

## Step 293: the fans at half and the GPU clock at level 0: the speed and the temperatures

A measurement, with two scripts for it. `scripts/fans_full.sh` puts the four fans at their
highest speed, which is loud, and no run has come near a thermal limit. The question: with
the fans at a middle level and the GPU clock at its lowest level (0, 999 MHz; every number
since step 90 is at level 6, 1608 MHz), how much slower is the engine, and how warm does the
machine get?

**The scripts.**

- `scripts/fans_set.sh [PERCENT]` (sudo): each fan at that point between its own lowest and
  highest speed, 50 without an argument: fan 1 at 850 rpm (500-1200), fans 2-4 at 1500
  (500-2500). 100 is what `fans_full.sh` does.
- `scripts/temps_log.sh [SECONDS]` (no sudo): a line every 5 s with each die's junction and
  memory temperature and power, the CPU's package temperature and the four fans' speeds.

**The runs.** The person set level 0 on the four dies and ran `scripts/fans_set.sh`; the
log ran through `scripts/check.py default` and then `scripts/check.py speed` (28 minutes
together), commit `71a5a89`, the engine unchanged.

| | level 0, fans at 50% | the baseline (level 6, fans full) | |
|---|---|---|---|
| `check.py default` | all checks passed (463 s) | all checks passed (272 s at step 292) | the same bytes |
| generation, the 8 held-out prompts, mean | 36.28 t/s | 44.88 | -19.2% (-16.7% to -21.8% by prompt) |
| the prompt, 6,106 tokens (`--canon --prefill-load`) | 148.18 t/s | 202.88 | -27.0% |
| the prompt, 1,989 tokens | 125.80 t/s | 134.32 | -6.3% |
| plain generation after the long prompts | 18.1, 18.5 t/s | 22.2, 22.8 (step 286) | -18%, -19% |

`check.py speed` says FAILED, as it must: its first failing line is the clock level against
the baselines'. Its 20 outputs are the stored bytes, the second repeats read 0.0 MB from
storage, and the two repeats agree within 0.6%; nothing was added to
`results/speed/history.tsv`. The baseline is the stored one (2026-11-23), not a run of the
same day; step 286's run at level 6 was within 0.3% of it for generation and +1.6% for the
shorter prompt.

| the highest value in the log | idle before | `default` | `speed` | the limit |
|---|---|---|---|---|
| a die's junction (dies 0-3) | 45-47 C | 52, 49, 47, 50 | 58, 54, 53, 55 | 100 |
| a die's memory | 41-43 C | 47, 48, 44, 47 | 51, 53, 51, 52 | 94 |
| the CPU package | 31 C | 53 | 56 | 90 |
| a die's power | 31-33 W | 94-131 W | 128-131 W | |

The means over the speed run are 42-46 C for the junctions and 41 C for the CPU: the peaks
are short. Die 0, which has the dense part of every layer, is the warmest by 3-4 C. The
fans held their targets within 14 rpm.

**What it says.** At level 0 with the fans at half, the warmest sensor stays 42 C under its
limit, so this fan level is enough for level 0 with a wide margin. Level 0 costs 19% of the
generation speed and 27% of the long prompt's; the shorter prompt, which waits for its loads
(step 233), loses 6%. Not measured: level 6 with the fans at half. The power rises with
the level (step 27: about 30% more at level 8), so the dies would be warmer there than here,
and this step does not say by how much.

Nothing in the procedure changes with this step: QUICKSTART and the checks' baselines stay
at level 6 with `fans_full.sh`. The files: `results/fans/`.

## Step 294: the fans at half at level 6: the same speed, and die 0 at 88 C in a long prompt

Step 293's open question: the same pair of checks with the fans where they were (850 / 1500
rpm) and the GPU clock back at level 6, the level of the baselines. Commit `3576a66`, the
engine unchanged.

| | level 6, fans at 50% | the baseline (level 6, fans full) | |
|---|---|---|---|
| `check.py default` | all checks passed (269 s) | all checks passed (272 s at step 292) | the same bytes |
| generation, the 8 held-out prompts, mean | 44.74 t/s | 44.88 | -0.3% |
| the prompt, 6,106 tokens | 202.57 t/s | 202.88 | -0.2% |
| the prompt, 1,989 tokens | 133.08 t/s | 134.32 | -0.9% |

`check.py speed`: all checks passed, each difference "the same within 2%, no difference
claimed"; 10 lines added to `results/speed/history.tsv`. The fans' level does not show in
the speed.

The temperatures, the highest value in each part of the log, with step 293's beside them
(its speed run cut the same way):

| | level 0: `default` | generation | the long prompts | level 6: `default` | generation | the long prompts | the limit |
|---|---|---|---|---|---|---|---|
| die 0's junction | 52 C | 50 | 58 | 66 | 61 | **88** | 100 |
| the other dies' junctions | 47-50 | 44-45 | 53-55 | 62-63 | 49-52 | 73-79 | 100 |
| a die's memory | 44-48 | 40-45 | 51-53 | 48-54 | 42-51 | 62-65 | 94 |
| the CPU package | 53 | 56 | 53 | 53 | 54 | 53 | 90 |
| a die's power | 94-131 W | 67-128 | 126-131 | 108-225 | 86-182 | 228-241 | |

("generation": the 16 runs of the held-out prompts; "the long prompts": the four runs of
1,989 and 6,106 tokens with `--prefill-load`, 13:33:18 to 13:36:07 here.)

**What it says.**

- **Generation: enough.** The held-out prompts leave die 0 at 61 C at most, 39 under the
  limit; the means over the speed run are 46-51 C. The CPU does not notice the level.
- **A long prompt: not settled.** In the second run of the 6,106-token prompt die 0's
  junction read 54 C, then 80 five seconds later, and then 82, 83, 84 and 88 in the next
  twenty seconds, at about 200 W; the run ended there. It was at 80 C or above in 6 of the log's
  lines and was still rising in the last of them, so 88 is where a prompt of 30 seconds
  stopped, not where the temperature levels. A prompt of 30,504 tokens runs about three
  minutes at this power, and this step does not say where die 0 would be at its end.
- The jump of 26 C in five seconds is faster than air can matter: it is the junction
  sensor following the die's power. What the fans change is the level it rises from and
  how far it goes on rising, and no log exists of the same prompt with the fans full, so
  how much of the 88 is the fans' is not known either.

**Decision.** Nothing in the procedure changes yet. The fans at half are enough for the
checks as they are and for generation; before they replace `fans_full.sh`, the longest
prompt (30,504 tokens) is to be logged at both fan levels, with the run stopped if a
junction passes 95 C. The files: `results/fans/level6/`.

## Step 295: the 30,504-token prompt with the fans at half: stopped at 95 C after a minute

Step 294's open run, its first half: the longest prompt of the measurements
(`prompts/ds-completion-readme-ddf9b43.md`, 30,504 tokens, `--canon --prefill-load`, about
three minutes at 176 t/s) at level 6 with the fans at 850 / 1500 rpm, the temperatures
logged every second, and the engine killed if a junction reads 95 C or more
(`results/fans/long.sh`). Commit `164a45e`, the engine unchanged.

**The run was stopped.** Die 0's junction read 95 C at 13:41:02, 61 seconds after the
prompt began, and the script killed the engine; the prompt was not finished and nothing was
printed.

| die 0's junction | |
|---|---|
| before the prompt | 49 C |
| 2 s into it | 68 C |
| 10 s | 72 C |
| 35 s | 83 C |
| 60 s | 94 C |
| the rise from 10 s to 35 s, and from 35 s to 60 s | 21 C a minute, both |
| 1 s after the kill | 67 C |
| 60 s after | 55 C |

The other dies: their junctions rose with die 0's for the first half minute and then held:
81, 73 and 79 C at most (dies 1-3), 73-80 C in the last seconds. The memory: 63-67 C (limit
94). The CPU: 47 C. The dies drew 120-190 W each on average over a half minute.

**What it says.**

- With the fans at half, a long prompt does not fit: die 0 rises 21 C a minute and the
  rate had not fallen after a minute, so a prompt of more than about a minute at level 6
  reaches the limit. Step 294's 88 C was the same line, cut at 25 seconds.
- Die 0 alone goes on rising. The other three level near 75-80 C at the same fans and
  about the same power, so it is not the machine's air as a whole: die 0 has the dense part
  of every layer besides its experts (step 293 had it 3-4 C warmer at level 0).
- A junction reading has two parts here: about 20 C that comes and goes within two seconds
  with the power, and the slow part under it, which the fans answer for (49 C before, 67 C
  a second after the kill: 18 C in a minute).

**Not known:** the same run with the fans full. Prompts of this length were run at steps
224-228 with `fans_full.sh` and nothing was logged, so whether die 0 levels there, and
where, has never been measured. That run decides it, with the same stop at 95 C.

**Decision.** `fans_full.sh` stays the procedure. The middle level is enough for the
checks and for generation (step 294) and not for a long prompt.
The files: `results/fans/long.sh`, `results/fans/long/half.*`.

## Step 296: the same prompt with the fans full: it finishes, with die 0 at 92 C

Step 295's other half: `results/fans/long.sh full` after `scripts/fans_full.sh` (1200 /
2500 rpm), level 6, the same 30,504-token prompt and the same stop at 95 C. Commit
`642bd44`, the engine unchanged.

**The run finished:** 30,504 tokens in 172.96 s = 176.36 t/s (176.1 at step 228). The stop
was not reached, by 3 C.

| die 0's junction, the highest reading within 2 s of | fans full | fans at half (step 295) |
|---|---|---|
| before the prompt | 44 C | 49 C |
| 10 s | 64 | 72 |
| 35 s | 73 | 83 |
| 60 s | 77 | 94 |
| 90 s | 82 | (stopped at 61 s) |
| 120 s | 78 | |
| 150 s | 91 | |
| 170 s | 92 | |
| 60 s after the end | 53 | 55 |

Over the run: the junctions' highest readings 92, 79, 73 and 79 C (dies 0-3; limit 100),
the memory 62-64 C (limit 94), the CPU 45 C; 128-161 W a die on average. Die 0's mean over
each half minute: 67, 73, 74, 74, 81, 81 C; the other dies' 60-70 C throughout.

**What it says.**

- The fans matter: 17 C at the first minute's end (77 against 94), and the difference
  between a prompt that finishes and one that does not.
- With the fans full, die 0 still ends a three-minute prompt at 92 C, 8 under its limit.
  It rose in two parts (to 74 C in the first minute, flat for a minute, 81 C in the last),
  and the last minute's two halves are the same, so it may have levelled; one run of this
  length cannot say. A longer prompt (the context holds 65,536 tokens by default) has not
  been logged at all.
- So the margin of the procedure as it stood was never wide for long prompts; it had not
  been looked at. "No thermal problem so far" was true and unmeasured.

**Decision.** `fans_full.sh` stays, and for long prompts it is needed, not a caution. The
fans at half (`scripts/fans_set.sh`) are for sessions of checks and generation, where die 0
stays near 60 C (step 294). Open, for a later step: die 0 at a prompt of 60,000 tokens with
the fans full; a clock level below 6 for the prompt only (level 0 left die 0 at 58 C in the
6,106-token prompt with the fans at half, at 27% less speed, step 293); the highest junction
of a run in its record, so that every run says how warm it was.
The files: `results/fans/long/full.*`.

## Step 297: MXFP4's layout in one header

Back to reading the code. `src/cpu_moe.cpp` and `src/canon_dot.cpp` each began with
`constexpr int QB = 32, BLK = 17;`, and each had its own decode of the scale byte (a table
in one, a function in the other); `canon_dot.cpp` had the table of the codes' values. They
are facts about one file format, MXFP4 as ggml stores it, and the format was described in
three comments (`cpu_moe.h`, `canon_dot.h`, `fp4_moe.h`) and defined nowhere.

**What else uses it** (a search of `src/`, `apps/`, `tests/`, `tools/` before the change):

| what | where |
|---|---|
| `QB = 32, BLK = 17` defined | `src/cpu_moe.cpp`, `src/canon_dot.cpp`, `tools/bench_fp4_decode.cpp` |
| a size written as `... / 32 * 17` or `n_blocks * 17` | `src/fp4_moe.hip` (8 lines), `src/expert_pool.hip` (5), `src/expert_loader.cpp` (2), `src/dspark.cpp` (2), `src/rt_trace.cpp` (1), `src/rt_prefill.cpp` (1), `tools/bench_loader_exit.cpp` (1) |
| the scale byte to a float | `src/cpu_moe.cpp` (a table), `src/canon_dot.cpp` (a function) |
| the codes' values as a table | `src/canon_dot.cpp` (twice the value, integers, and the same plus 12 as bytes in a register), `src/cpu_moe.cpp` (floats in a register, written twice), `tools/bench_fp4_decode.cpp` (both, four times) |

The 32 has a second meaning in the two CPU kernels: the activations are quantized in blocks
of 32 as well (`act_quant(x, 32)`), and `QB` counts both. The two are equal by the model's
design and the kernels need them equal (a weight block meets an activation block).

**What changed.** `src/mxfp4.h`: the layout in a comment, `kMxfp4Block` (32),
`kMxfp4BlockBytes` (17), `kE2m1Twice` (twice a code's value) and `e8m0_scale` (a scale
byte's float). In the two files `QB` and `BLK` are those constants under their short names,
with a line on the second meaning; `canon_dot.cpp` uses the header's table and function for
its own; `cpu_moe.cpp` fills its table of 256 scales with the function. The registers'
tables stay in the kernels: they are each kernel's own encoding of the same eight values
(with -0.0 for code 8 in the float one), not the format.

Not in this step, so that it stays small: the 19 lines with a size in the six other files
of `src/`, which want one function (`mxfp4_bytes(values)`), and `tools/bench_fp4_decode.cpp`.

| check | result |
|---|---|
| `make`, `make HIP=1` (inside `check.py`) | built, no warning |
| `scripts/check.py default` | all checks passed (301 s) |
| `scripts/check.py unit` (after a comment was rewrapped) | all checks passed (55 s) |
| `scripts/tidy.sh` | 0 findings |

sclk 6, the fans full; the verdict of `default` read with its header (commit `061ced4` +
changes). The cases of `default` run with `--canon`, where the CPU's experts go through
`canon_dot.cpp`. Which of its runs take `cpu_moe.cpp`'s other kernel (without `--canon`), I
did not check; what changed there is how the table of 256 scales is filled, by the same
shift as before. `canon_dot_ref`, the specification that now reads the header's table, is
called by the benchmarks only and was not run. No speed was measured: the constants are the
same values at compile time.

Next: `mxfp4_bytes` for the sizes.

## Step 298: the pull request first, its check beside the review

A change to the process, with one script. Until now a change was checked first
(`check.py default`, five minutes, or `speed`, twenty and more) and the pull request was
opened after it, so the person began to read when the machine had finished; and a comment
on a pull request was seen when the person said there was one.

**The order from here on** (`CLAUDE.md`, "How a change is made", has it as five points):

1. The code is ready: it builds without a warning, `check.py unit` passes, `tidy.sh` has 0
   findings, the step is written with what is known.
2. The pull request is opened; its text says which check is running.
3. The check is started: `default` for a change to what the engine runs, `speed` as well
   for a change about speed or in a hot path, and the check of `complete` that runs the
   changed code when `default` does not (steps 290-292 did this by hand: the request test,
   the six sessions). Documents or scripts alone: none.
4. `scripts/pr_watch.sh N` runs in the background beside it and ends when the pull request
   has something new; a comment is answered on the branch and the watch started again.
5. The check's lines go into the step as a commit on the branch, its verdict into a comment
   on the pull request; a failure at once.

`docs/testing.md`'s rule stands: the runs are fixed, and "which check" chooses among them,
it does not put a new one together.

**`scripts/pr_watch.sh N [SECONDS]`** asks GitHub every 60 s for the pull request's
comments, comments on lines and reviews, and its state; what is there at the start is not
new; a request that fails is asked again. `gh` has an event listener for this (it names it
in a hint), which is in preview and has no event for a plain comment, so the script asks
instead. Tried on pull request 68: its first line ("0 comments and reviews there, state
open merged=false"), and the three requests take 0.8 s together. That it ends on a new
comment has not been seen yet: no comment has been made since it was started.

This step changes documents and adds a script the engine does not use: no check was run,
by its own rule. Step 297's pull request (68) is the first watched; its `default` ran
before it was opened, in the old order.

## Step 299: the sizes of MXFP4 data through one function

Step 297's second part. Six files of `src/` and one tool wrote the size of an expert's
weights as `N * K / 32 * 17`, or counted blocks with `/ 32` and multiplied by 17 further
down.

**What changed.** `src/mxfp4.h` has `mxfp4_bytes(values)`, the bytes of that many weights.
The 20 lines with a 17:

| file | lines | now |
|---|---|---|
| `src/fp4_moe.hip` | 8 | `kMxfp4BlockBytes` in `unpack_blocks_kernel` and `fp4_upload`, whose count of blocks divides by `kMxfp4Block` |
| `src/expert_pool.hip` | 5 | `mxfp4_bytes(F * E)` for the stage buffers (3); the copy of `n_blocks` blocks (2) |
| `src/expert_loader.cpp` | 2 | `mxfp4_bytes(N * K)`; a count of blocks and its bytes |
| `src/dspark.cpp` | 2 | `mxfp4_bytes(F * E)` |
| `src/rt_trace.cpp`, `src/rt_prefill.cpp` | 1, 1 | `mxfp4_bytes(n_embd * n_ff_exp)` in the memory ledger's slot size and the prompt's load line |
| `tools/bench_loader_exit.cpp` | 1 | `mxfp4_bytes(2304 * 5120)` |

(Step 297 counted 19 lines in `src/`; the tool's makes 20. One comment keeps its 17:
"kUnpackGroup * 17 is a multiple of 4".) The 16s next to them stay: the
dies' own layout has a block's codes in 16 bytes and its scales apart (`fp4_moe.h`), which
is not the file's layout. `tools/bench_fp4_decode.cpp` keeps its own constants and tables:
it is a benchmark of decode variants and holds copies on purpose.

Every expression gives the number it gave: the products are multiples of 32, so dividing
before or after the other factors is the same, and the two that are printed as doubles are
exact integers below 2^53.

The first build failed: `src/rt_trace.cpp` used the function without the header. With the
include: built, no warning.

| check | result |
|---|---|
| `make`, `make HIP=1` | built, no warning |
| `scripts/check.py unit` | all checks passed (30 s) |
| `scripts/tidy.sh` | 0 findings |
| `scripts/check.py default`, started after the pull request (70) was opened (step 298's order) | all checks passed (268 s); sclk 6, commit `3c08c5b`, the verdict read with its header |

From step 298: both of its watches ended by themselves when their pull requests (68, 69)
were merged, with the line "state closed merged=true". Ending on a comment is still unseen.

## Step 300: a turn's reports, as a function

The fourth step into `run()` (`apps/ds_completion.cpp`; steps 290-292). After the
generation the loop held 19 lines that print what there is to say about the turn: the
speculation's counts, the line that ends the turn on stdout (with `--requests` the
protocol's "end" line), the draft's shadow statistics, where the routed experts ran, and
the speeds.

**What changed.** They are `report_turn(rt, requests, view, turn, eos, stats)`, with a
comment that says what goes to stdout and what to stderr, and why `view.end()` stands where
it does (the speculation's line ends the loop's last stderr line). The five numbers the
lines need (the prompt's tokens, how many the context held, the tokens before the saved
point, the two times) are a struct, `TurnStats`, built at the call. The sum of the experts
on the GPUs and on the CPU, written three times in one statement, is a local. The record's
block (6 lines, with a `return`) stays in `run()`.

`run()` is 181 lines (199 after step 292, 298 before step 290). No message changed: the
strings on the changed lines, before against after, are the same six (step 290's
comparison).

| check | result |
|---|---|
| `make`, `make HIP=1` | built; the only warnings are the two of `src/fp8_gemv.hip` on its occupancy target, as before |
| `scripts/check.py unit` | all checks passed (30 s) |
| `scripts/tidy.sh` | 0 findings |
| `scripts/check.py default`, started after the pull request (71) was opened | all checks passed (268 s) |
| `python3 tests/requests_test.py` (with speculation; the "end" line is the protocol's) | all checks passed (67 lines "ok") |
| `python3 tests/requests_test.py --no-spec` | all checks passed (67 lines "ok") |

sclk 6; the three at commit `7eaf970`, the verdict of `default` read with its header.

**From the review.** The pull request's first comment, on the line `view.end();`: "what
does view.end() do?" Neither the name nor my comment answered it. It closes the reasoning's
status of a turn (`apps/think_view.h`): a reply that ended inside its reasoning (cut by
`-n`, say) has not had its "# reasoning: N tokens" line, and `end()` writes it, with "not
finished"; otherwise it does nothing. That is now a comment at the call, and the comment
above the function lists the line among what goes to stderr. After that change (comments
only): built, `check.py unit` passes, `tidy.sh` has 0 findings; the three checks above were
not run again.

The watch (step 298) ended on that comment 14 seconds after it was made, with its text:
the first comment of a person it has shown.

A correction to step 299, whose table says "built, no warning": `src/fp8_gemv.hip` was
compiled again in that step (its rule got the new header) and gives those two warnings
whenever it is; I had counted the warnings of the second build, which did not compile it
again. No warning was new.

Next in `run()`: the setup of the runtime's options (lines of `RtOptions` between the load
and the loop).

## Step 301: the list of confusing places, checked and made a queue

`docs/confusing.md` came in with pull request 72: twenty places in `src/` that readers found
hard to follow, written as a read of the code, with the note that it may be incomplete or
wrong and that a wrong entry is a sign of confusion too. This step checks it and makes it
the queue of the readability work. No code changes.

**The check.** Every item's lines and stated facts against the code at `cf043b8`. Twelve are
as written (2, 4, 5, 6, 7, 8, 9, 11, 12, 15, 16, 17). Eight have a slip:

| item | it says | the code | what the slip shows |
|---|---|---|---|
| 20 | `dalloc`'s synchronize stalls every die | `hipDeviceSynchronize()` waits for the current device | which device is current is not visible at a call (new item 21) |
| 19 | 28 `DS_*` switches | 24 names in `src/` and `apps/`, 2 more in tests and tools, 39 in `docs/switches.md` | they cannot be counted from the code |
| 13 | seven trace branches in `moe_launch`; a third of `rt_attn.cpp` compares | three (seven in the file); 66 of 306 lines | hooks spread over a function read as more |
| 10 | nothing says why 3, only the comment | the comment says why | the reason is at the declaration, the reader at the use |
| 14 | the rewind is `mark_state(true, ...)` at line 352 | line 352 is `mark_state(false, ...)`, the save | a bare bool for a mode (new item 22) |
| 1, 3, 18 | line ranges | 115 public lines, not ~90; `rt.cpp:16-47`; `222-258` | none |

**What was added.** Four items: the current device as ambient state (21), a bare `true` /
`false` that chooses a mode (22), `apps/` not read for the list (23), one name for two
things (24).

**How the page is used from here on.** The readers' text stays as written, with a note
under an item where the check found a slip. An item is closed when its invariant is
enforced or stated at the place of use: a type, then an assertion, then a comment beside
the code. The work goes in three tiers: names and comments (2, 6, 10, 14, 15, 19, 22, 24),
small changes with the same bits (7, 9, 13, 11, 8, 16), changes of design one at a time (1,
3, 4, 5, 12, 18, 20, 21). A status table has each item; a review question of the kind "what
does X do?" becomes an entry when it names a pattern.

Linked from `README.md`'s table, `CLAUDE.md` and `docs/plan.md` (item 38). No check was run:
documents alone (step 298's rule).

Next: item 7, the three computations of `early_rows`.

## Step 302: `early_rows`, once (the list's item 7)

`docs/confusing.md`, item 7. The rows of a die that `moe_launch`'s copy takes were computed
three times in `src/rt_moe.cpp`: in `moe_launch` as `M * (canon ? min(KE,
early_rows_per_tok) : 1)`, and in `dies_copy_back` and `dies_gather` as `M * min(KE,
early_rows_per_tok)`, without the question about `--canon`. The two were right because
every use of them stands behind `opt.canon` (the second copy exists only there), which a
reader had to establish from four conditions.

**What changed.** `Runtime::early_rows(M)` in `src/rt.h`, under `early_rows_per_tok` and the
comment that says why 3, with its own comment: a row per token without `--canon`,
`early_rows_per_tok` rows per token with it, and a die with more gets a second copy. The
three functions call it (their local is `n_early`); the two that no longer use `KE` lost
it. `src/rt.h` includes `<algorithm>` for `std::min`, which it used already.

The numbers are the same: in `moe_launch` the expression is the old one; in the other two
the value differs from before only without `--canon`, where nothing reads it (`more[i]` is
set only under `opt.canon && early_gather`).

| check | result |
|---|---|
| `make`, `make HIP=1` | built, no warning (`src/fp8_gemv.hip`, the file with the two known ones, was not compiled again) |
| `scripts/check.py unit` | all checks passed (30 s) |
| `scripts/tidy.sh` | 0 findings |
| `scripts/check.py default`, started after the pull request (74) was opened | all checks passed (269 s) |
| `DS_EARLY_ROWS=1 scripts/check.py default` (one early row per token: a die with two of a token's experts takes the second copy, the path of the two functions) | all checks passed (272 s) |
| `scripts/check.py speed` (the experts' path) | all checks passed: generation 44.93 t/s against the baseline's 44.88 (+0.1%), the prompts 203.55 and 136.40 t/s (+0.3%, +1.6%): the same within 2%; 10 lines added to `results/speed/history.tsv` |
| one prompt (tcp-udp, `--canon --chat -n 60`) plain and with `DS_EARLY_ROWS=1` | the same 253 bytes; the engine's line: 52 of 7,200 (die, layer) results needed a second copy, against 2,017 of 7,200 with the switch |

sclk 6, the fans full. The first check's header names commit `4ca0989`, the others `4c87992`:
between them `main` was merged into the branch (below), which changed no file of the tree.

The last row is there because the checks do not keep the engine's stderr: that the switch
did force the second copy in the second check could not be read from its output, so one run
of each kind was made by hand, with the count read.

**A pull request on another's branch.** This one was opened on step 301's branch while
that pull request (73) was open, so that the list's status could be changed in it. When 73
was merged, 74 went on showing both commits: GitHub does not take a merged commit out of a
pull request that was stacked on it. Merging `main` into the branch did (a rebase needs a
forced push, which this session may not do). The rule from here on, in `CLAUDE.md`: a
branch starts from `main` unless the change cannot be made without the open one; if it
must be stacked, `main` is merged into it as soon as its base is merged.

Next on the list, in tier B: item 9 (the expert table's packed ints), item 13 (the
comparison blocks out of `attention`).

## Step 303: the expert table's two numbers, named in one place (the list's item 9)

`docs/confusing.md`, item 9. Two kinds of `int` go with the expert table. A pair key says
which expert (the index of a layer's expert in the table); a table entry says where it is
(a die and a slot packed into one number, or `kOnCpu`). `pair_key`, `pair_layer` and
`pair_expert` were written twice, in `Runtime` and in `ExpertCache`; the entry's functions
were in `src/kernels.h`; and `rt_prefill_load.cpp` has both kinds side by side, a slot's
record holding a pair key while a map beside it is keyed by a table entry. Nothing but the
variables' names said which was which.

**What changed.**

- `src/kernels.h`, where the entry's functions were, now begins that part with a comment
  on the table and its two numbers, and has `using PairKey = int`, `using TableEntry = int`
  and `struct PairKeys { int n_expert; key(layer, expert); layer(key); expert(key); }`.
- `Runtime` and `ExpertCache` each have a member `pairs` of that type in place of their
  three functions: the 12 calls read `pairs.key(L, e)`, `pairs.layer(k)`, `pairs.expert(k)`.
- The declarations say which number an `int` is: `std::vector<TableEntry> h_table`,
  `TableEntry* d_table`, `LayerLoad::Slot { int die, slot; PairKey key; }`,
  `std::map<TableEntry, int> index`, `Held { PairKey key; int slot; TableEntry was; }`, the
  cache's `table`, `slot_owner` and `lent_holds`.

**What it does not do.** The two names are the same type to the compiler: a pair key
passed where a table entry is meant still compiles. Types that cannot be mixed would reach
the table itself, which a GPU kernel reads as `int` (`k_moe_dispatch`), and every vector
indexed by a key; that is a change of tier C. By the list's rule the item is closed as a
statement at the place of use, the weakest of the three ways, and the status says so.

| check | result |
|---|---|
| `make`, `make HIP=1` | built; the only warnings the two known ones of `src/fp8_gemv.hip` (every file was compiled again: `kernels.h` changed) |
| `scripts/check.py unit` | all checks passed (30 s) |
| `scripts/tidy.sh` | 0 findings |
| `scripts/check.py default`, started after the pull request (75) was opened | all checks passed (268 s) |
| `DS_PREFILL_LOAD=1 scripts/check.py default` (the prompt's loads: `rt_prefill_load.cpp` has five of the calls) | all checks passed (458 s) |
| `scripts/check.py speed` (the experts' path) | all checks passed: generation 44.67 t/s against the baseline's 44.88 (-0.5%), the prompts 203.04 and 132.92 t/s (+0.1%, -1.0%): the same within 2%; 10 lines added to `results/speed/history.tsv` |

sclk 6, the fans full; the three at commit `dfbda73`, each verdict read with its header.

Next on the list, in tier B: item 13 (the comparison blocks out of `attention`).

## Step 304: the two checks out of `attention` (the list's item 13)

`docs/confusing.md`, item 13: comparison code stands inside the functions that compute.
`Runtime::attention` (`src/rt_attn.cpp`, 127 lines) held two blocks that run only under a
switch: `DS_IDX_CHECK` (a unit's indexer queries again one by one, 19 lines inside the
indexer's loop) and `DS_ATTN_CHECK` (an attention launch's tokens again one by one, 13
lines inside the core's loop). The third check of the file, `compress_unit_check`, was a
function already.

**What changed.** The two blocks are `idx_unit_check(L, xin, p0, t0, n)` and
`attn_core_check(L, p0, t0, n, comp, scale)`, each under a comment with its switch, what it
compares and where it counts. In `attention` each is one line:

    if (idx_check) idx_unit_check(L, xin, p0, t0, n);
    if (attn_check) attn_core_check(L, p0, t0, n, comp, scale);

`attention` is 94 lines. The moved lines are the old ones: every line of the two blocks is
in the new file as it was (compared with the blanks squeezed), but the two `if` lines and one
`const int TK`, which is now among the function's first lines. What the blocks took from
`attention`'s locals (the layer's weights, the key count's ratio, the indexer's scale) each
function works out for itself from `L`.

The item also names the trace's hooks in `moe_launch` and `moe_finish`; they are one line
each and stay.

| check | result |
|---|---|
| `make`, `make HIP=1` | built; the only warnings the two known ones of `src/fp8_gemv.hip` |
| `scripts/check.py unit` | all checks passed (30 s) |
| `scripts/tidy.sh` | 0 findings |
| a prompt of 1,989 tokens (`p6000.txt`, `--canon --prefill-load -n 16`) with `DS_IDX_CHECK=1 DS_ATTN_CHECK=1`, the binary before the change and after | the same 30 bytes; both: "1920 launches, 80160 tokens, 0 differ from one-token launches" and "10269 queries of prompt units against one-query launches, 0 selections differ" |
| `scripts/check.py default`, started after the pull request (76) was opened | all checks passed (266 s) |
| `scripts/check.py speed` (the attention) | all checks passed: generation 44.95 t/s against the baseline's 44.88 (+0.2%), the prompts 203.36 and 136.52 t/s (+0.2%, +1.6%): the same within 2%; 10 lines added to `results/speed/history.tsv` |

sclk 6; `default` and `speed` at commit `6222fed`, each verdict read with its header. The
run with the two switches is the one that executes the moved code: no fixed
check sets them. It was made with the unchanged binary first, so that the counts could be
compared and not only read.

Next on the list, in tier B: item 11 (the layer wiring's combinations, an assertion at
load), item 8, item 16.

## Step 305: the four kinds of a layer's attention, listed and checked at load (the list's item 11)

`docs/confusing.md`, item 11. A layer's attention is wired by seven derived fields
(`LayerKind` in `src/model.h`: `ratio`, `kv_source`, `index_source`, `cand_source`,
`uses_cands`, `kv_from`, `idx_from`), and `attn_prep` is a cascade of conditions on them.
Which combinations exist was a fact about the GGUF that no place stated, so a reader could
not tell which branches of the cascade are reachable together.

**What the model has** (`bin-hip/ds-inspect` on the 40 layers):

| kind | ratio | kv source | index source | candidates | layers |
|---|---|---|---|---|---|
| window | 0 | - | - | - | 0, 1 |
| source | 2 or 1 | yes | yes | one of them picks the blocks (`cand_source`) | 2, 8, 14; 20 picks |
| indexer | 1 | - | yes | scores inside the blocks (`uses_cands`) | 24, 28, 32, 36 |
| reader | 2 or 1 | - | - | - | the other 30 |

So a kv source is always an index source, only a source picks candidates, and an index
source that is not a kv source comes after the candidate source and uses its blocks.

**What changed.**

- `src/model.h`: that table as a comment above `LayerKind`, with the three sentences.
- `src/model.cpp`, `layer_kind`: a layer that is none of the four is refused at load, with
  its number and its five flags in the message.
- `src/rt_attn.cpp`, `attn_prep`: three lines above the cascade say what each kind does in
  it.

The cascade itself is as it was: it is written for any combination, and the check says
which ones it has been run on.

| check | result |
|---|---|
| the check can fail: `reader` set to `false` in `layer_kind`, `ds-inspect` built and run, the line restored | "load failed: layer 3: a combination of sources the engine has not been run on (ratio 2, kv source 0, index source 0, candidate source 0, uses candidates 0; src/model.h, LayerKind)", exit code 1 |
| `bin-hip/ds-inspect` on the 40 layers, before the change and after | loads; the table of the layers is the same |
| `make`, `make HIP=1` | built, no warning (`src/fp8_gemv.hip` was not compiled again) |
| `scripts/check.py unit` | all checks passed (30 s) |
| `scripts/tidy.sh` | 0 findings |
| `scripts/check.py default`, started after the pull request (77) was opened | all checks passed (283 s); commit `10968a5`, its build (with `attn_prep`'s comment) without a warning |

sclk 6. No `speed`: the change is a check made once per layer when the model loads, and
comments. The comment in `attn_prep` was added after the build and the two quick checks of
the table; `default` builds again.

Next on the list, in tier B: item 8 (`owed` + `pending`), item 16 (`prefill_layers` as a
driver).

## Step 306: a die's held launch, as two functions with their rule (the list's item 8)

`docs/confusing.md`, item 8. With `--canon` in a prompt, `moe_launch` kept a unit's launch
on a die back when the unit before it still owed its copy back, by storing a
`std::function` in `Die::pending` and counting in `Die::owed`; `dies_copy_back` decremented
the count and called the function. The two halves were in two functions 170 lines apart,
each with its own conditions, and the rule they keep ("on a die's stream a unit's copy back
stands before the next unit's experts") was not named.

**What changed.** `Die` has the rule in one comment and two functions:

- `launch_after_copy_back(launch)`: run now if no copy back is owed, else hold; count one
  more owed. Called by `moe_launch`.
- `copy_back_issued()`: one fewer owed; run the held launch. Called by `dies_copy_back`
  after it put the copy on the stream.

The members are `copies_owed` and `held_launch`. A second launch held while one waits
throws: two units are in work at a time (`front(u0) front(u1) back(u0) front(u2) ...`), so
it cannot happen, and before it would have lost the first launch without a word. The call
sites are one line each.

**A reason I had wrong.** My first comment said the held launch protects the rows ("the
experts would run in front of the copy and write the rows it is to copy"). Step 219, which
made the mechanism, says otherwise: the order is about time. With the copy back behind the
next unit's experts, the home die waited one run of a die's experts for rows that were
ready, and `--canon` was 4% slower. The comment has step 219's reason. I had inferred a
reason from the shape of the code and written it as a fact; the step was one `grep` away.

| check | result |
|---|---|
| the path is taken: a temporary build that prints a line per launch, a prompt of 1,989 tokens (`--canon --prefill-load -n 16`), the print removed after | 840 launches held, 120 direct (40 layers x 3 dies x 8 units, the first of each direct); the output the bytes of step 304's base run |
| `make`, `make HIP=1` | built, no warning (`src/fp8_gemv.hip` was not compiled again) |
| `scripts/check.py unit` | all checks passed (30 s) |
| `scripts/tidy.sh` | 0 findings |
| `scripts/check.py default`, started after the pull request (78) was opened | all checks passed (271 s) |
| `DS_PREFILL_LOAD=1 scripts/check.py default` (the prompt's units on every check's prompt) | all checks passed (454 s) |
| `scripts/check.py speed` (the mechanism exists for speed: its prompts run `--canon --prefill-load`) | all checks passed: generation 44.72 t/s against the baseline's 44.88 (-0.4%), the prompts 203.00 and 132.79 t/s (+0.1%, -1.1%): the same within 2%; 10 lines added to `results/speed/history.tsv` |

sclk 6; the three at commit `cdc80ef`, each verdict read with its header.

**From the review.** On the lines that run the held launch (`const std::function<void()>
launch = std::move(held_launch); held_launch = nullptr; launch();`): "Is this the best way
to express 'launch and set to nullptr' in c++17?" It is not: `std::exchange(held_launch,
nullptr)()` moves the old value out, puts `nullptr` in and returns the old one, in one
expression (C++14, `<utility>`). The three statements needed their `= nullptr` because a
function that was moved from is valid but not promised empty. The slot is emptied before
the call in both forms. Changed after the three checks above had finished (they build from
the tree); on the new commit: built without a warning, `check.py unit` passes, `tidy.sh` has
0 findings. Run again at that commit (`274b9eb`): `scripts/check.py default`, all checks
passed (268 s); `DS_PREFILL_LOAD=1 scripts/check.py default`, all checks passed (458 s).
`speed` was not run again for the one expression.

Next on the list, in tier B: item 16 (`prefill_layers` as a driver). Then tier A.

## Step 307: the dies' rows into the home die by the counts, issued by a thread of their own (+0.8%)

The first of a round of speed experiments on generation with speculation (the person,
2026-12-05: five attempts, each on a branch; the ones that work get a pull request). This
step has what was measured before choosing, the tool the round compares builds with, and
the first change that worked.

**Where a verify step goes today** (traces of two held-out prompts, the fastest settings,
sclk 6; a 6-token step of 84 ms, a 2-token step of 47 ms):

| per layer, after the dispatch | 6 tokens | 2 tokens |
|---|---|---|
| the CPU's experts are done (0 when it has none) | 933 us | 346 us |
| the last of the three other dies is done | 608 us | 254 us |
| the sum starts | 1,117 us | 489 us |
| the later of the two: the CPU / the dies | 63% / 37% of layers | 63% / 37% |

So the routed experts are 45 of a 6-token step's 84 ms, and the home die's own dense work
37. A die's span is 146 us + 32 us per pair (6 tokens); the three have 9.8 pairs each on
average and the largest 14.1.

**The gap this step closes.** With `--canon` each die's rows go to the host and from there
into the home die. `moe_launch` issued those second copies before the lists existed: in die
order, a bound of rows each (3 per token, step 97), on the one gather stream, each waiting
for its die. When die 1 was the slowest, the copies of dies 2 and 3 waited behind it, and
the sum started 150-190 us after the last die was done.

**The change.** `dies_copy_back` issues them when the host has the lists: the die with the
fewest rows first (it is done first, as a rule), only the rows it has, a die with none left
out.

**First form: issued by the main thread. Slower.** `results/perf-round/ab-gather-inline.txt`:
-2.5% on four prompts (-0.9% to -4.1%, every repeat). The seven HIP calls stand between the
lists' arrival and the CPU's experts, which are the later finisher in 63% of layers: the
host's time there costs more than the order gains. Step 97's comment had said so ("HIP calls
there would delay the CPU's experts"); now it has a number: about 6 us per call.

**Second form, kept: a thread issues them.** The main thread fills a job (the copies in
order) and goes on to the CPU's experts; the gather thread issues the copies and records
`ev_gathered`. Before the main thread queues its wait for that event (`dies_gather`, after
the CPU's experts) it waits until the thread has recorded it. A HIP error in the thread is
thrown by the main thread there.

**The tool.** `scripts/ab.py`: builds in turn on held-out prompts, repeat by repeat, each
run a fresh engine with the fastest settings; per prompt the difference to the first build
next to the spread of the repeats, and whether the outputs are the same bytes. A control
(`results/perf-round/ab-control.txt`): the base binary in three of four places reads -0.1%
and 0.0% against itself, the spread of a prompt's three repeats is 0.1-1.5%. So it resolves
about 1% on a prompt and less on the mean, where `check.py speed` claims nothing under 2%.

**Result** (`results/perf-round/ab-three.txt`; four prompts, three repeats, t/s):

| prompt | base | this step | |
|---|---|---|---|
| cpp-matrix | 54.36 | 54.84 | +0.9% |
| tcp-udp | 38.96 | 39.30 | +0.9% |
| ja-email | 37.02 | 37.26 | +0.6% |
| sql-report | 46.91 | 47.23 | +0.7% |
| mean | 44.31 | 44.66 | +0.8% |

Positive in all twelve pairs of runs; the outputs are the same bytes. With the changes of
steps 308 and 309 in one build: +2.0% (`ab-control.txt`; +1.5% to +2.2% per prompt, every
repeat), so the three add up.

| check | result |
|---|---|
| `make`, `make HIP=1` | built, no warning (`src/fp8_gemv.hip` was not compiled again) |
| `scripts/check.py unit` | all checks passed (30 s) |
| `scripts/tidy.sh` | 0 findings |
| `scripts/check.py default`, started after the pull request (79) was opened | all checks passed (269 s) |
| `scripts/check.py speed` | all checks passed: generation 44.95 t/s against the baseline's 44.88 (+0.2%), the prompts +0.2% and +1.9%: the same within 2%, as a change of 0.8% must read there; 10 lines added to `results/speed/history.tsv` |

sclk 6, both at commit `6af0514`.

Not done here: the copy to the host still takes the bound of rows (it is issued with the
die's launch, before the lists).
## Step 308: the batched compressor in a verify step too; the pre-mix by a swap (+0.6%)

The second change of the speed round (step 307 has the round's measurements and its tool,
`scripts/ab.py`).

**What it removes.** In the traces the four layers that build the compressed KV (2, 8, 14,
20) are the longest of a 6-token verify step, 0.3-0.4 ms over the others each. There the
compressor ran token by token: for a token of a ratio-2 layer four small copies (the group
state, and the two rows kept for `commit`), and per complete group ten launches. The prompt
has had one launch per kernel for all of a unit's groups since step 222 (`compress_unit`);
a verify step was left out because its rows are kept per position.

**The change.**

- The rows kept for `commit` are the chunk's two projections themselves. `cmp_rows` is laid
  out as the two blocks (`[kv | score][kMaxChunk][head_dim]`), so `attention()` copies them
  with two copies per layer, and `compress_token` copies none.
- With that, a verify step takes `compress_unit` like a prompt's unit.
- `block_post` ended with a copy `pre <- f_pre` (the next layer's attention mix) in every
  layer. The two buffers change places instead; in a prompt chunk's halves, which address
  the same buffers at different tokens, the copy stays.

**How much could it be.** `results/perf-round/bench-d2d.txt`: a small device-to-device copy
costs 2.5 us on the stream, the same as a small kernel (I had guessed 8 us from the
`commit` span, which is mostly the draft's seeds: step 309). The change removes about 160
copies and launches from a 6-token step and about 55 from a 2-token one: 0.4 and 0.14 ms,
0.5% and 0.3%.

**Result** (`results/perf-round/ab-three.txt`, the build `copies`; four prompts, three
## Step 309: the draft's seeds in one pass, its routed experts next to the shared expert (+0.6%)

The third change of the speed round (step 307 has the round's measurements and its tool,
`scripts/ab.py`). Two places of the draft where work stood in a line that need not.

**The seeds.** After a verify step `commit` seeds the draft's window with every kept token:
`DSpark::seed` once per token, each reading `fc` (5,120 x 15,360 in fp8, 79 MB) for one
input. That is the `commit` span of the traces, 1.0 ms on a code prompt (4.6 tokens kept)
and 0.5 ms on a chat prompt (2.1). `seed_m` does the kept tokens in one pass: the
several-input fp8 kernel reads `fc` once (step 104's, the one-input kernel's bits per row).
The plan had this as triage item 6 of 2026-11-07 ("the draft's window seeded for all kept
tokens at once (~1%)"), not built then.

**The routed experts.** A draft layer ran its routed experts (15 pairs, 0.56 ms) and then
its shared expert (0.16 ms) on the one stream. The routed experts now run on the home die's
second stream, as the main model's own experts do, between two events: they wait for the
ids, the sum waits for them.

The drafted tokens cannot change the output (the verify step decides), and they do not
change here either: the same kernels on the same inputs.

**Result** (`results/perf-round/ab-three.txt`, the build `draft`; four prompts, three
repeats, t/s):

| prompt | base | this step | |
|---|---|---|---|
| cpp-matrix | 54.36 | 54.76 | +0.7% |
| tcp-udp | 38.96 | 39.29 | +0.8% |
| ja-email | 37.02 | 37.14 | +0.3% |
| sql-report | 46.91 | 47.12 | +0.4% |
| mean | 44.31 | 44.58 | +0.6% |

Positive in all twelve pairs of runs, by less than a prompt's own spread on two of the
four; the outputs are the same bytes. The control (`ab-control.txt`) has the base against
itself at -0.1% and 0.0%, and this change, step 307's and step 309's in one build at +2.0%.
Alone it is at the edge of what the comparison resolves; it is proposed because it also
takes a special case out (the verify step's compressor is the prompt's now).
| cpp-matrix | 54.36 | 54.79 | +0.8% |
| tcp-udp | 38.96 | 39.10 | +0.4% |
| ja-email | 37.02 | 37.19 | +0.4% |
| sql-report | 46.91 | 47.21 | +0.6% |
| mean | 44.31 | 44.57 | +0.6% |

Positive in eleven of the twelve pairs of runs; the outputs are the same bytes. The control
(`ab-control.txt`): the base against itself -0.1% and 0.0%; this change, step 307's and
step 308's in one build +2.0%. Alone it is at the edge of what the comparison resolves.

| check | result |
|---|---|
| `make`, `make HIP=1`; `scripts/check.py unit`; `scripts/tidy.sh` | built, no warning (`src/fp8_gemv.hip` was not compiled again); all checks passed (30 s); 0 findings |
| `scripts/check.py default`, started after the pull request (80) was opened | all checks passed (269 s) |
| `DS_CMP_CHECK=1 scripts/check.py default` (the unit's result against the tokens one by one) | all checks passed (269 s) |
| that the check ran in verify steps: one held-out prompt by hand with `DS_CMP_CHECK=1` (the checks do not keep the engine's lines) | "272 units (791 groups) of the compressor against the tokens one by one, 0 units differ" for 66 verify steps over four such layers; the output the base's bytes |
| `scripts/check.py speed` | all checks passed: generation 44.87 t/s against the baseline's 44.88 (-0.0%), the prompts -0.1% and -1.0%: the same within 2%; 10 lines added to `results/speed/history.tsv` |

sclk 6, the three checks at commit `1d3b2b5`.
| the two spans in a trace before and after (`scripts/trace_critpath.py`, medians per step, ms), a code prompt / a chat prompt | `commit` 1.04 -> 0.46 / 0.45 -> 0.30; `draft` 8.12 -> 7.89 / 7.98 -> 7.75 (in the draft the routed experts' group and the shared expert's now overlap: 1.67 + 0.47 before, 2.04 together after). 0.8 and 0.4 ms of a step, which is the +0.8% and +0.4% of the two prompts above; the outputs the base's bytes |
| `scripts/check.py default`, started after the pull request (81) was opened | all checks passed (267 s) |
| `scripts/check.py speed` | all checks passed: generation 45.20 t/s against the baseline's 44.88 (+0.7%), the prompts +0.0% and -1.4%: the same within 2%; 10 lines added to `results/speed/history.tsv` |

sclk 6, both at commit `9aa3e91`.
## Step 310: the speed round's attempts that were not kept, and what they say

The round (the person, 2026-12-05: five attempts at generation with speculation, each on a
branch, the ones that work as pull requests) gave three changes that add up to +2.0%
(steps 307, 308, 309). This step is the record of the rest, so that they are not tried
again without a new reason. Their branches are not pushed; what is needed to repeat one is
in `results/perf-round/`.

**The three kept changes add up.** Before they were merged, five builds in turn
(`scripts/ab.py`, 4 prompts, 3 repeats; `ab-all-three.txt`): `main` 44.36 t/s, step 307
alone +0.8%, step 308 alone +0.5%, step 309 alone +0.6%, the three together 45.28 t/s,
+2.1% (+1.9% to +2.4% by prompt; the sum of the three alone is +1.9%). The build of all
three was the fastest in all 12 groups of prompt and repeat; one change alone is at the
edge of what the method resolves (two of 36 comparisons at or below zero). The same bytes
from all five builds on every prompt.

**1. The CPU's experts with one multiply-add fewer (branch `perf-cpu-digits`; nothing).**
The canonical CPU kernel multiplies each register of decoded weights with three 7-bit
digits of the activation. Split 4 + 7 + 7 bits, the low digit of a whole register is zero
in 94% of an expert's inputs and 57% of its activations (`cpu-digits/zero-digits.txt`,
counted in generation), and its multiply-add can be skipped with the same integers.
`bench-cpu-moe --decode`, back to back, ms per call: one expert 0.269 against 0.269, three
0.690 against 0.689, six 1.316 against 1.307. The kernel is bound by memory: the bench's
read-only control takes 0.18-0.25 ms per expert where the kernel takes 0.24-0.37, and its
gate/up phase reads at 85-95 GB/s of the ~100 a plain read gets. So the CPU's cost per
expert is the bytes of the expert; only fewer misses make it cheaper.

**The same on the GPU kernel: not built.** There the arithmetic is the limit (step 54), but
a block's sum is 8 decodes of about 9 operations and 24 dot products, and a wave's 16 lanes
hold 16 different blocks, so the low digit can be skipped only when all 16 have none: in
about 60% of the gate/up iterations and almost none of the down ones. That is 8 of ~100
operations in 60% of two thirds of the work: under 3% of an expert's time.

**2. The dies' copies by the counts, issued by the main thread (-2.5%).** In step 307; its
second form, a thread of their own, is the one kept.

**5. OpenMP's settings for the CPU experts' threads (nothing).** The bench has a call after
a 1.5 ms pause 50-120 us slower than back to back, and the runtime pauses about that long
between two layers' experts. The unchanged binary with `OMP_WAIT_POLICY=active`: +0.2%
(inside the spread); with `OMP_PROC_BIND=close OMP_PLACES=cores`: -0.7%; with both: -0.6%
(`ab-omp.txt`). Steps 78 and 81 had found the same from the other side (libgomp's workers
already spin through the pause).

**Looked at and not built**, with the number that decided:

- The dies' experts spread evenly over the three dies by the cache: the largest die has
  14.1 pairs against a mean of 9.8 at 6 tokens, but three dies drawing 29 pairs at random
  would have about 12.5 at the largest already, and the dies are the later finisher in 37%
  of layers: under 1%.
- Small device-to-device copies: 2.5 us each (step 308), not the 8 us guessed.
- The draft's head in fp8: unchanged since step 99 (the several-input fp8 kernel reads
  slower than the bf16 head through LDS).

**What the round says about where speed is left.** A 6-token verify step: the home die's
dense work 37 ms, its wait for the routed experts 45 ms, the draft 8 ms. The CPU's experts
are at memory speed, the GPU kernels near theirs; what was found was order (who waits for
whom) and work done one by one that can be done at once, each under 1%. The host's time
between a layer's lists and its CPU experts is the dearest in the step: seven HIP calls
there cost 2.5%.

## Step 311: five switches of the fp8 and f32 kernels removed

**The question.** Which code is there only for forms that practice no longer runs? A build
with line coverage (gcc `--coverage` on the host files) ran the configurations in use: the
fastest settings, a 2,731-token prompt, a sampled `--think` run, `--profile --trace
--record`, the request test with and without speculation, an `-i` session. Beside it, the
twelve "form before a step" switches of `docs/switches.md` were looked up: no test and no
script sets one. The person (2026-12-08) chose to remove them first, by area. This step is
the first area: the kernels' five.

| switch | what `0` gave | its measurement |
|---|---|---|
| `DS_FP8_PAD` | fp8 rows K bytes apart when K is a multiple of 4096 (half the read speed) | step 101 |
| `DS_F32_PAD` | the same for f32 rows | step 102 |
| `DS_STALL_SPLIT` | a light launch of 2017-2048 waves as one launch (~48 us) | step 102 |
| `DS_FP8_VIRT` | the fp8 GEMV for 3 to 8 inputs without step 104's kernel | step 104 |
| `DS_FP8_GEMM_VIRT` | step 40's many-input kernel for 64-lane rows | step 226 |

**Expected.** Nothing moves: each switch was read with the default the code now has as a
constant, so the same kernels launch with the same arguments. The kernels behind the
switches stay: `fp8_gemv_virt` and `fp8_gemm_virt` return false for shapes without an
instance and the caller goes on to the other kernel, and `bench-fp8` calls both forms by
their explicit entry points (`--virt`, `--gemm-virt`).

**The change.** `fp8_row_stride` and `f32_row_stride` add 64 bytes and 16 floats;
`stall_split`, `virt_choice` and `fp8_gemm_cfg` lose their `on &&`. `src/fp8_gemv.h` no
longer includes `env.h` (`src/kernels.hip` does, for the attention's switches). To measure
one of the old forms again: a build of commit 99c474f, as `docs/switches.md` now says.

**Checks.**

| check | result |
|---|---|
| build | no new warning |
| `scripts/check.py unit` | all checks passed (30 s) |
| `scripts/tidy.sh` | 0 findings |
| `scripts/check.py default` | all checks passed (401 s) |
| `scripts/check.py speed` | all checks passed (2287 s): generation 45.72 t/s against the baseline's 44.88 (+1.9%), p20000 203.08 against 202.88 (+0.1%), p6000 132.60 against 134.32 (-1.3%); each the same within 2% |

The baseline of the speed check is from before steps 307-309 (+2.1% together, step 310): the
+1.9% in generation is theirs, not this step's.

**Decision.** Removed. Seven switches are left (the attention's five in the next step, the
prompt path's two after it).

## Step 312: five switches of the attention removed

**The question.** Step 311's, for the second area: the attention, the indexer and the
compressor. No test and no script sets one of the five.

| switch | what it gave | its measurement |
|---|---|---|
| `DS_ATTN_TOK` | fewer than 64 tokens per launch of the attention core (8: as before step 227) | step 227 |
| `DS_ATTN_OLD` | the first partial kernel at any number of tokens | step 227 |
| `DS_ATTN_NEW_FROM` | another least number of tokens for the second partial kernel (16) | step 228 |
| `DS_IDX_PER_TOKEN` | the indexer one query per launch in a prompt too | step 221 |
| `DS_CMP_PER_TOKEN` | the compressor token by token in a prompt too | step 222 |

**Expected.** Nothing moves: the defaults become constants. Both partial kernels stay in
use (the first below 16 tokens per launch, that is in generation; the second from 16), and
so do the one-query indexer and the one-token compressor (a single token, the tokens before
a unit's first group, candidate blocks). What is lost is the choice of kernel in
`bench-slices`' dump (`DS_ATTN_DUMP`); the two kernels are still compared bit for bit by
`DS_ATTN_CHECK` (a launch of 16 or more tokens against its tokens alone), as the batched
indexer and compressor are by `DS_IDX_CHECK` and `DS_CMP_CHECK`.

**The change.** `k_attn_decode_m` takes the second kernel from 16 tokens; `attention()`
launches `kAttnMaxTok` tokens at a time; `Runtime::idx_per_token` and `cmp_per_token` are
gone, and `src/rt_attn.cpp` and `src/kernels.hip` read no variable themselves. `docs/testing.md` section 7 keeps the
three checks and loses the switches.

**Checks.**

| check | result |
|---|---|
| build | no new warning |
| `scripts/check.py unit` | all checks passed (30 s) |
| `scripts/tidy.sh` | 0 findings |
| `scripts/check.py default` | all checks passed (336 s) |
| `scripts/check.py speed` | all checks passed (2288 s): generation 45.59 t/s against the baseline's 44.88 (+1.6%), p20000 203.23 against 202.88 (+0.2%), p6000 132.90 against 134.32 (-1.1%); each the same within 2% |

The speed check's baseline is from before steps 307-309 (+2.1% together): the +1.6% in
generation is theirs.

**Decision.** Removed. Two switches are left (`DS_CARRY_MAIN`, `DS_CACHE_LAYERS`: the next
step).

## Step 313: two switches of the prompt's layer path removed

**The question.** Step 311's, for the third area: the prompt layer by layer. No test and no
script sets either.

| switch | what it gave | its measurement |
|---|---|---|
| `DS_CARRY_MAIN` | the residual stream's copies from and to host memory on die 0's main stream | step 224 |
| `DS_CACHE_LAYERS=0` | no swaps of the cache between the prompt's layers | steps 230, 231 |

**Expected.** Nothing moves. The coverage build of step 311 had the main-stream copies of
`unit_front` and `unit_back` among the lines never run.

**The change.** `PromptPass::aside` is gone: a unit's rows always come from its slot's
stage and leave through the out stage, on the carry's stream (`unit_fetch`, `unit_front`,
`unit_back`, each one path where there were two), and `prefill_layers` always makes the
stages. With loads the cache's swaps between layers are always on. `src/rt_prefill.cpp`
reads no variable itself. 19 lines fewer in `src/rt_prefill.cpp`.

**Checks.**

| check | result |
|---|---|
| build | no new warning |
| `scripts/check.py unit` | all checks passed (30 s) |
| `scripts/tidy.sh` | 0 findings |
| `scripts/check.py default` | all checks passed (338 s) |
| `DS_PREFILL_LOAD=1 scripts/check.py default` | all checks passed (545 s) |
| `scripts/check.py speed` | all checks passed (2292 s): generation 45.48 t/s against the baseline's 44.88 (+1.3%), p20000 202.91 against 202.88 (+0.0%), p6000 132.38 against 134.32 (-1.4%); each the same within 2% |

The speed check's baseline is from before steps 307-309 (+2.1% together): the +1.3% in
generation is theirs.

After `main` with steps 311 and 312 was merged in: the build, the unit check and tidy again,
and `scripts/check.py default`: all checks passed (337 s).

**Decision.** Removed. With steps 311 and 312 none of the twelve is left: `docs/switches.md`
loses the section and says how to compare with an older form now (a build of that step's
commit), and `CLAUDE.md` and item 19 of `docs/confusing.md` say so too.

## Step 314: `--no-overlap` removed

**The question.** After the twelve switches (steps 311-313): the options of the prompt's
path that nothing runs. `--no-overlap` ran a prompt chunk in one piece, the GPUs idle while
the CPU computes its experts: the "before" of step 38 (the two halves: one half's CPU experts
beside the other half's attention). No test, check or script passes it; `QUICKSTART.md`
had it as "slower; for comparisons". The person (2026-12-08) chose to remove it.

**Expected.** Nothing moves: the default was the overlap, and it is now the only form.

**The change.**

- `RtOptions::prefill_overlap` and the option are gone. `ds-completion --no-overlap` now
  ends with the message for an unknown option.
- On the chunk path (`forward_batch`): a chunk of two or more tokens that is no verify step
  and has no head goes in two halves, as before by default.
- On the layer path: a unit always has a buffer slot (0 or 1, alternating), so the case
  "the whole buffers" (`slot == -1`) is gone from `PromptUnit`, `unit_at` and the trace's
  names. `PromptPass::same_slot` was 2 with the overlap and is the constant now;
  `PromptUnit::stage()` returned the slot and is gone. `prompt_layer` has one order of
  fronts and backs.
- `src/rt_prefill.cpp` 20 lines in, 27 out; `QUICKSTART.md` loses the option's line.

To measure the form without the overlap again: a build of commit 7e1cf98
(`docs/reproduce.md`, step 38's row).

**Checks.**

| check | result |
|---|---|
| build | no new warning |
| `scripts/check.py unit` | all checks passed (30 s) |
| `scripts/tidy.sh` | 0 findings |
| `scripts/check.py default` | all checks passed (339 s) |
| `DS_PREFILL_LOAD=1 scripts/check.py default` | all checks passed (526 s) |
| `scripts/check.py speed` | all checks passed (2289 s): generation 45.49 t/s against the baseline's 44.88 (+1.4%), p20000 203.18 against 202.88 (+0.1%), p6000 132.70 against 134.32 (-1.2%); each the same within 2% |

The speed check's baseline is from before steps 307-309 (+2.1% together): the +1.4% in
generation is theirs.

**Decision.** Removed.

## Step 315: the study of the draft's experts removed (`DS_DRAFT_KEEP`)

**The question.** The next of the code that nothing runs (step 311's coverage build: about
45 lines of `src/dspark.cpp` never executed). `DS_DRAFT_KEEP=FILE` let the draft's router
choose only the listed experts, and with the draft's experts in the home die's pool left
the others out, so that their slots went to the main model; `DS_DRAFT_KEEP_RESIDENT`
loaded them all the same. It was the instrument of steps 124 and 125 (which draft experts
are used, and what leaving the rest out is worth); their results are in
`results/draft-pool/`. No test or script outside those two steps' sets it. The person
(2026-12-08) chose to remove it.

**Expected.** Nothing moves: without the variable every expert had its slot and the bias
was the file's.

**The change.**

- `DSpark`'s constructor no longer reads the file or masks a layer's router bias;
  `pool_slots()` is the layers times the experts; `load_experts()` puts expert e in its
  layer's slot e.
- `LayerW::slot_of` and `DSpark::kept` are gone, and with them the launch that mapped the
  router's ids to slots in `draft()` and its kernel (`k_remap_ids`, used nowhere else).
- 7 lines in, 87 out (`src/dspark.cpp`, `src/dspark.h`, `src/kernels.hip`, `src/kernels.h`).
- `docs/switches.md` loses the study's section; the two names are in its last table with
  the commit that still reads them (f4baf66), and `docs/reproduce.md` says so in the rows
  of steps 124 and 125. Their scripts stay beside the results.

**Checks.**

| check | result |
|---|---|
| build | no new warning |
| `scripts/check.py unit` | all checks passed (30 s) |
| `scripts/tidy.sh` | 0 findings |
| `scripts/check.py default` | all checks passed (337 s) |
| `scripts/check.py speed` | all checks passed (2289 s): generation 45.95 t/s against the baseline's 44.88 (+2.4%, reported as faster), p20000 202.75 against 202.88 (-0.1%), p6000 133.45 against 134.32 (-0.6%) |

The +2.4% is not this step's. The baseline is from before steps 307-309 (+2.1% together),
and the four speed checks of today before this one read 45.48 to 45.72 t/s against it (+1.3%
to +1.9%, steps 311-314); 45.95 is 0.5% above the highest of them, inside the check's 2%.
Nothing is claimed, and the baseline is not replaced here: a new one belongs to a run on
`main`.

**Decision.** Removed.

## Step 316: the speed check's baselines, from a run on `main`

**The question.** The generation baseline (`tests/data/speed/baseline.tsv`) was the run of
commit 3b7bb76 (2026-11-23, mean 44.88 t/s) and the prompt baseline
(`tests/data/speed/prefill.tsv`) the run of eb8fd51 (2026-12-02): both from before steps
307-309, which made generation faster (+2.1% together by their A/B runs). Since then every
speed check read above the baseline (+1.3% to +2.4% in steps 311-315), and the last one
crossed the 2% line and was reported as faster for a step that removed unused code. The
person (2026-12-08) asked for new baselines from `main`.

**Expected.** A mean between 45.4 and 46.0 t/s (today's five runs); the prompts where they
were.

**The run.** `scripts/check.py speed --store` at commit 4791b03 (`main` after step 315; no
code change in this step), sclk 6 on the four dies, the model in the page cache: all checks
passed (2343 s), 16 of 16 and 4 of 4 outputs the stored bytes, the second repeat read
nothing from storage.

| | the old baseline | this run | difference |
|---|---|---|---|
| generation, mean of the 8 held-out prompts | 44.88 t/s | 45.36 t/s | +1.1% |
| cpp-matrix | 52.54 | 53.28 | +1.4% |
| geometry | 55.60 | 56.78 | +2.1% |
| ja-email | 37.35 | 37.59 | +0.6% |
| py-lru | 47.29 | 47.37 | +0.2% |
| sql-report | 47.72 | 48.24 | +1.1% |
| summary-json | 45.18 | 44.42 | -1.7% |
| tcp-udp | 39.23 | 40.22 | +2.5% |
| zh-travel | 34.19 | 34.98 | +2.3% |
| the prompt p20000 (6,106 tokens) | 202.88 t/s | 203.07 t/s | +0.1% |
| the prompt p6000 (1,989 tokens) | 134.32 t/s | 133.02 t/s | -1.0% |

**What it says.** 45.36 is a little under the expected range: the lowest of today's six
runs of code that computes the same (45.72, 45.59, 45.48, 45.49, 45.95, 45.36; their mean
45.60, their spread 1.3%). One run is the baseline, as before; it is 0.5% under the six's
mean, so a later run of unchanged code reads +0.5% on average and up to +1.3%, inside the
check's 2%. Against the old baseline the same runs read +1.1% to +2.4%, on both sides of
the line. The prompts did not move in steps 307-309 and their baselines change by less
than the runs differ (p6000 read 132.38 to 133.45 today).

**A second run, for the spread** (the person's request; `scripts/check.py speed` at this
step's first commit, dd88bda, without `--store`): all checks passed (2289 s), generation
45.45 t/s against the new baseline's 45.36 (+0.2%), the prompts 203.63 and 135.53 t/s
(+0.3%, +1.9%). The day's seven runs, second repeat, t/s:

| commit | cpp-matrix | geometry | ja-email | py-lru | sql-report | summary-json | tcp-udp | zh-travel | mean |
|---|---|---|---|---|---|---|---|---|---|
| 0eeceba (311) | 53.88 | 56.88 | 37.63 | 47.80 | 48.34 | 45.93 | 40.25 | 35.01 | 45.71 |
| a281e1e (312) | 55.96 | 56.50 | 37.90 | 47.38 | 48.17 | 43.63 | 40.27 | 34.93 | 45.59 |
| 69617ff (313) | 53.86 | 56.92 | 37.73 | 47.64 | 48.17 | 44.39 | 40.12 | 34.97 | 45.47 |
| 6199bb7 (314) | 53.50 | 57.21 | 37.65 | 47.47 | 48.53 | 44.54 | 39.99 | 35.07 | 45.50 |
| 4cf41ac (315) | 56.28 | 56.95 | 37.59 | 47.52 | 48.43 | 45.81 | 40.09 | 34.94 | 45.95 |
| 4791b03 (the baseline) | 53.28 | 56.78 | 37.59 | 47.37 | 48.24 | 44.42 | 40.22 | 34.98 | 45.36 |
| dd88bda (the second run) | 53.51 | 57.05 | 37.54 | 47.61 | 48.53 | 44.55 | 39.86 | 34.94 | 45.45 |
| standard deviation | 2.3% | 0.4% | 0.3% | 0.3% | 0.3% | 1.8% | 0.4% | 0.1% | 0.44% |
| highest over lowest | 5.6% | 1.3% | 1.0% | 0.9% | 0.7% | 5.3% | 1.0% | 0.4% | 1.3% |

The mean of the seven is 45.58 t/s. Two prompts carry the spread: cpp-matrix reads about
53.5 in five runs and about 56 in two, summary-json about 44.4 in five and about 45.9 in
two (43.63 once); the other six stay within 0.1% to 0.4%. Between its two speeds
cpp-matrix moves the mean of eight by 0.8% and summary-json by 0.6%: together about the
whole of the 1.3%. Why they have two speeds
was not looked at (both are the same tokens in every run: the outputs are the stored
bytes). The prompts: p20000 202.75 to 203.63 (0.4%), p6000 132.38 to 135.53 (2.4%, the
last run alone above 133.5). The second run's 10 lines are in `results/speed/history.tsv`.

The baseline stays the first run's: the second one confirms it (+0.2%), and it holds the
common value of the two prompts that vary.

**Files.** `tests/data/speed/baseline.tsv` and `tests/data/speed/prefill.tsv` written by
the run (the second by `--store` for the first time; step 234 wrote it by hand), 10 lines
added to `results/speed/history.tsv`.

**Decision.** These are the baselines.

## Step 317: the list of confusing places read again; what no configuration in use runs

**The question.** After the removals of steps 311-315: what does `docs/confusing.md` say that
is no longer so, what did a second read find, and which code is still there that nothing in
use runs? The person (2026-12-08) asked for another round of review and for the list to be
checked again.

**The run.** As in step 311, and kept this time: `main` (commit 5376f36) built with gcc
`--coverage` on the host files (not the kernels, and not `src/cpu_moe.cpp`,
`src/canon_dot.cpp`, `src/fakequant.cpp`, which stay at `-O3` so that a run takes minutes),
then `results/cleanup/coverage-run.sh`: the fastest settings, a 2,731-token prompt chunk by
chunk and with `--prefill-load`, two sampled runs, `--profile --trace --record`, and the
checks of `complete` that start the engine (`requests_test.py` with and without `--no-spec`,
`outputs_check.py`, `sessions_check.py`, `cases_check.py complete`). All of them passed on
that build (61 minutes). `results/cleanup/coverage-never.txt` has every line of the host
files that was never executed. ds-test and the tools were not run: what only they call
shows as never executed.

**What the product never runs**, beside error paths and the crash handler:

| what | lines, about | who else runs it | |
|---|---|---|---|
| the experts without `--canon` when a placement is given: `fp4_moe_chunk` on the dies, the copies into `Die::y_home` | 10 in `src/rt_moe.cpp`, with the kernel and the buffers | nothing in use; ds-test and the checks' plain configuration run without a placement (every expert on the CPU, summed by `k_add_parts`: another path, and it ran) | to decide: require `--canon` with `--placement`. The copy protocol's four cases become two (item 6) |
| shadow mode: `--dspark` without `--spec` | 30 in `apps/ds_completion.cpp` (`report_shadow`, the plain loop's drafts, `Turn::drafts`, `confs`) | no test, no script | to decide |
| `--log-routing` | 40 (`log_routing`, `write_route_records`, the copies in `moe_launch`); it also keeps a prompt on the chunk path | `scripts/route_stats.py`, which made the placements | keep: a new placement needs it |
| `DS_DRAFT_ROUTE_LOG`, `DS_DRAFT_TOKEN_LOG`, `DS_DRAFT_PROFILE` | 35 in `src/dspark.cpp` and the speculative loop | scripts of steps 87 and 92 in `results/`; the third none | to decide: the instruments of two studies, as `DS_DRAFT_KEEP` was |
| the draft's experts outside the pool (`in_pool` false: a draft without a placement) | 10 in `src/dspark.cpp` | ds-test | keep while ds-test runs without a placement |
| `run_layer`, `tap`, the `if (taps)` blocks, `decode()` without logits, `draft()` with logits, the draft's `hidden_log` and `debug_log` | 60 | ds-test (`--runtime`, `--dspark-out`) | keep: the checks against the reference (item 1) |
| the three checks under `DS_ATTN_CHECK`, `DS_CMP_CHECK`, `DS_IDX_CHECK` | 75 in `src/rt_attn.cpp` | by hand only; no check sets them | to decide: into `check.py complete`, since a check that nothing runs can stop working unseen |
| `--moe-dies`, `--record-label` | option parsing | the second by `scripts/run_matrix.py` | `--moe-dies`: to decide, with `--gpu` (no script passes either) |
| `--prefill-layers` without loads, `DS_PREFILL_LAYERS`, `DS_PREFILL_HOME_EXPERTS` | the options; the path is `--prefill-load`'s | no file in the repository | to decide (from the first round) |

The three checks were run once here on the production build of the same commit, since
nothing else does: a 2,731-token prompt chunk by chunk and with `--prefill-load`, all three
set: 110,800 tokens of batched attention, 48 compressor units and 16,205 indexer queries, 0
differences, the output the same bytes. `DS_EARLY_ROWS=1` with `--spec`: 1,156 of 3,120
second copies (66 of 4,800 at the default), the same bytes.

**What the product runs and nobody reads.** With `--profile` and the cache every generation
fills step 52's prefetch table (item 26). Options that no test or script passes but whose
code is the default's with another number: `--cache-window`, `--cache-min`,
`--prefill-chunk`, `--prefill-load-min`.

**Tool-only entry points in the engine's files** (declared and defined in `src/`, called only
from `tools/`): `fp4_moe_canon` and `fp4_moe_canon_scratch_bytes` (`src/fp4_moe.hip`),
`CpuMoeKernel::forward_canon` and `touch` (`src/cpu_moe.cpp`), `canon_act`,
`canon_act_blocks_ref` and `canon_dot_ref` (`src/canon_dot.cpp`; the two `_ref` are the
scalar specification a benchmark compares with).

**The list** (`docs/confusing.md`). Nothing closed. Notes "Step 317:" at items 1, 3, 6, 15,
19, 23, 24 and the other open items' lines in one paragraph. What changed: item 15 lost two
of its names in step 314; item 19 is ten switches read in three ways, none an older path;
item 6's four cases are two for every configuration in use; item 23 has the two generation
loops read (thirteen `[[maybe_unused]]` from before step 173, a comment that lost its
function, two conventions for how a reply ended in one struct). Two new items: 25, a step's
beginning and end written in three places; 26, the profile's study. Item 24 gained `mark`,
which is two unrelated functions of `Runtime`.

**Checks.** Documents and a results file only: none. (The coverage build's runs are the
check's own configurations and passed; they are not a run of `scripts/check.py`.)

**Decision.** The list is the queue as before; the rows marked "to decide" are the person's.

## Step 318: two of the draft's logs removed

**The question.** The first of step 317's rows "to decide". Three switches of the draft were
instruments of old studies: `DS_DRAFT_ROUTE_LOG=FILE` wrote per draft call the experts its
router chose (step 87), `DS_DRAFT_TOKEN_LOG=FILE` wrote per verify step the drafted ids and
the emitted ones (step 92; step 126 recomputed the output's hash from it), and
`DS_DRAFT_PROFILE=1` printed the draft's GPU time per part every 20 calls (step 22, used
again in step 62). The first two are set only by the commands of those steps, whose results
are in `results/decode-next/`; the third by no file. Step 317's coverage run executed none
of their lines. The person (2026-12-09) chose to remove the three, and on the pull request
to keep `DS_DRAFT_TOKEN_LOG`: it is the one way to get the drafted ids of a run, which
`--record` does not hash (`docs/record.md` lists that as missing).

**Expected.** Nothing moves: each was behind a test of its variable.

**The change.**

- `src/dspark.cpp`: the constructor no longer opens the routing log, `draft()` no longer
  copies each layer's chosen ids to the host or writes them, and the sum of the parts'
  times with its print is gone. The marks between the parts stay: `--trace` draws them as
  spans (step 86), and that is now the one way to see where a draft's time goes.
  `DSpark::route_log` and `route_buf` are gone, and the file no longer includes `env.h`
  or `<map>`.
- `apps/ds_completion.cpp` is not changed: the token log stays.
- 1 line in, 38 out.
- `docs/switches.md`: its section "Logs and profiles" has the token log only; the two names
  are in its last table with the commit that still reads them (ee861d0), and
  `docs/reproduce.md` says so in the rows of steps 62 and 87. Step 87's scripts stay beside
  its results: they read the log files, which are kept.
- `docs/confusing.md` item 19: eight switches are left.

**Checks.**

| check | result |
|---|---|
| build | no new warning |
| `scripts/check.py unit` | all checks passed (30 s) |
| `scripts/tidy.sh` | 0 findings |
| `scripts/check.py default` | all checks passed (336 s) |
| `scripts/check.py speed` | all checks passed (2289 s): generation 45.61 t/s against the baseline's 45.36 (+0.6%), p20000 203.50 against 203.07 (+0.2%), p6000 132.67 against 133.02 (-0.3%); each the same within 2%, no difference claimed |

**Decision.** The two removed; `DS_DRAFT_TOKEN_LOG` kept.

## Step 319: the quickstart links to what it needs

**The question.** `QUICKSTART.md` named what the engine needs and linked one of them (the
model's GGUF repository). One requirement was not in its list at all: the server and its
test read the model's `encoding.py`, which is in no GGUF file, and the list never said
where it comes from. The person (2026-12-09) asked for links.

**The change.** In "What it needs", each with its link:

| what | link |
|---|---|
| the T2 kernel | the t2linux wiki and its Ubuntu kernel packages |
| ROCm 6.3.4 | AMD's package repository of that version |
| the model | its repository, `deepseek-ai/DeepSeek-V4.1-Flash-1017` |
| the nine GGUF files | the directory `UD-Q8_K_XL` of Unsloth's repository |
| the draft | the directory `dspark` of the same repository (it was named without a source) |
| `encoding.py` | the directory `encoding` of the model's repository: a new entry in the list, saying that only the server and its test need it |
| llama.cpp | the repository and the pinned commit |

Also pi's repository where the server's clients are named, and the `encoding` link in
`docs/pi.md`, which named the base release's repository in words.

Checked on 2026-12-09: every link answers 200; the draft's file in `dspark/` has the size of
the local one (8,506,281,280 bytes); `encoding.py` of the 1017 repository has the same
SHA-256 as the local copy from the base release (`13231c59...`), so the link to the 1017
repository gives the file in use. Not checked: that the kernel here was installed from the
linked packages; its version string is in their naming.

**Checks.** Documents only: none.

**Decision.** Kept.

## Step 320: the server's first long request ran out of GPU memory

**The question.** On a second machine `scripts/serve.sh` started, and its first request (a
prompt of 16,807 tokens) ended the engine: `error: hipMalloc(&p, n * sizeof(T)): out of
memory`. The same request had been served here on 2026-12-05. What changed?

**Expected, and wrong.** A regression of the last days in the prompt's path (steps 303 to
314 touched it).

**The runs** (`results/server-oom/README.txt`; the request is the stored body of that
2026-12-05 request, replayed with `curl`).

| run | result |
|---|---|
| `main` here | fails the same way, 10 s into the request |
| the commit before steps 311-315 | fails |
| the commit of the 2026-12-05 start, built today | fails |
| the request 120 s after the server is ready | fails |
| `MAX_CTX=32768` | fails at the same point: the memory saved becomes expert slots |
| the same prompt from the command line, with and without `--max-ctx 262144` | passes (202.6 t/s) |

So not a regression, not the prompt's length and not the context's size. With the size in
the error: the allocation that fails is 1.3 MB, a layer's copy of the window for a mark,
while `hipMemGetInfo` reports 501 MB free on die 0. Two small programs on an idle die show
no limit of the driver's: 40,000 allocations of 4 KB succeed, and a die can be filled to its
last byte.

**The cause** is what step 201 measured (`docs/registration-and-stalls.md`): pinning the 289
GB of expert tensors writes page tables into every die's memory, 330 MB per die when the
page cache was filled by `cat` and about 540 MB when it was filled by page faults. The 0.75
GB kept free per die is mostly for them. `hipMemGetInfo` does not count them, and the
engine's table is printed before the registration ends. The kernel's own count
(`mem_info_vram_used`) at "ready", today: 58 MiB free on die 0 and 171 MiB on the others,
where the table says 0.75 GB. Then the first long request through the server allocated on
die 0, on first use: the layer path's stages (84 MB) and the copies of the mark that a
prompt returns to when it is stopped (about 85 MB). They did not fit. The command line
takes no mark and got through with what was left.

Why now: the second machine started with an empty page cache (the script's warning), so
the model was read by page faults; this machine was rebooted on 2026-12-08 and its cache
was filled by runs. On 2026-12-05 it was probably filled by `cat`. That day's state cannot
be checked any more, and a build of that commit fails today, so the code is not the
difference.

**The change.** Everything a request can need on die 0 is allocated at startup, before
the expert pools are sized, so the slots get what is left and nothing is allocated when a
request arrives:

- `Runtime::alloc_request_buffers()` (`src/rt.cpp`), called by the constructor after the
  draft: the copies of all three marks (the window ring and the compressor's partial group
  per layer; the draft's rings, `DSpark::alloc_marks()`), a verify step's backups, and with
  the layer path the stages for a unit of half a chunk.
- `mark_state()`, `verify()` and `DSpark::mark_rings()` no longer allocate. The
  synchronisation after `mark_state`'s allocations, which step 317 found redundant, is gone
  with them.
- The memory table has a row for it: "for requests: the marks' copies, verify's backups,
  the prompt's stages", 0.34 GB on GPU 0. Die 0 holds 708 expert slots where it held 726
  (6,003 experts on the GPUs for 6,021).
- `dalloc`'s error names the size it asked for ("device memory: 1310720 bytes: out of
  memory"): the size was what identified the buffer.

Still allocated on first use: the buffers of the two checks behind `DS_IDX_CHECK` and
`DS_ATTN_CHECK` (by hand only). The stages are sized for the chunk the options give, so
they do not grow later.

**The result.** The same request through the server: 16,807 prompt tokens in 82.9 s, 151
tokens (2026-12-05: 82.8 s, 151 tokens). The kernel's count on die 0: 140 MiB free at
"ready", 101 MiB at the lowest during the request (before: 58 at "ready").

What is not fixed: the margin. With fault-filled page tables a die has 100 to 170 MiB
really free of the 750 MB the table shows, and the table still cannot see them. Reading
the model with `cat` before the start (the script's warning asks for it, for speed) should
give about 200 MB more per die by step 201's numbers; not measured here today, since it
needs the cache dropped first.

On the second machine (the person's report, 2026-12-09): after a reboot and the model read
with `cat`, `main` at ee861d0, without this change, serves the request that had failed
there with the cache empty. That is what the explanation predicts; the cards' free memory
was not read there.

**Checks.**

| check | result |
|---|---|
| build | no new warning |
| `scripts/check.py unit` | all checks passed (42 s) |
| `scripts/tidy.sh` | 0 findings |
| the failing request through the server | passes (above) |
| `scripts/check.py default` | all checks passed (339 s) |
| `tests/requests_test.py`, with and without `--no-spec` | all checks passed, both |
| `scripts/check.py speed` | all checks passed (2290 s): generation 45.56 t/s against the baseline's 45.36 (+0.4%), p20000 203.92 against 203.07 (+0.4%), p6000 133.53 against 133.02 (+0.4%); each the same within 2%, no difference claimed. The 18 slots fewer on die 0 do not show |

**Decision.** Kept. No check sends a long prompt through the server with the default
context; a check that does would have found this on the first cold start, and is the
next thing to add.

## Step 321: the memory table shows what the kernel counts as free

**The question.** Step 320's failure was invisible at startup: the memory table said 0.75
GB free on die 0 when 58 MiB were. The table is the driver's count (`hipMemGetInfo`), which
leaves out the page tables that registering the expert tensors writes into every die. Can
the engine print the number that includes them?

**The change.**

- `gpu_free_bytes(dev, ...)` (`src/expert_pool.hip`): the kernel's count of a device's free
  memory, `mem_info_vram_total - mem_info_vram_used` in the sysfs directory of the card
  with the device's PCI address (`hipDeviceGetPCIBusId`), and the driver's beside it. It
  needs no root. It is the card's, for every process on it.
- The memory table ends with a row "free by the kernel's count (less: the page tables,
  step 201)". It is read when the table is printed: with `--cache-wait` (the server) the
  registration is over by then; without it the registration goes on and the row is not the
  last word.
- So the loader prints the same numbers when the registration ends: "GPU memory free after
  the registration, GB, by the kernel's count (by the driver's): GPU 0: 0.15 (0.75), ...".

No warning with a threshold: since step 320 nothing is allocated on a die after startup,
so there is no number that separates enough from too little. The row is for the person
who changes that.

**The run** (`main` at f73b72c with this change, the server's options, the page cache
fault-filled as in step 320):

```
#   free                                                             0.75   0.76   0.76   0.76
#   total                                                           34.34  34.34  34.34  34.34
#   free by the kernel's count (less: the page tables, step 201)     0.15   0.18   0.18   0.18
```

Without `--cache-wait` (a short run, the registration stopped after 10.8 s): 0.72, 0.74,
0.74, 0.74 beside the driver's 0.76: the row read before the page tables were written.

**Checks.**

| check | result |
|---|---|
| build | no new warning |
| `scripts/check.py unit` | all checks passed (42 s) |
| `scripts/tidy.sh` | 0 findings |
| `scripts/check.py default` | all checks passed (388 s) |

No speed check: two reads of sysfs per die at startup and at the registration's end.

**Decision.** Kept.

## Step 322: what happens when the kernel moves or drops a registered page

**The question.** The expert tensors are registered with the GPUs where they lie, in the page
cache (step 30). Registered is not pinned: read in Linux 6.10.5, the registration is the
driver's shared-virtual-memory path, which follows the pages and is told when one changes
(`svm_range_cpu_invalidate_pagetables`, `drivers/gpu/drm/amd/amdkfd/kfd_svm.c`). On this GPU
(no retry faults) the answer to anything but an unmap is `svm_range_evict`: every queue of
the process on every die is stopped (`kgd2kfd_quiesce_mm`), and a worker maps the ranges
again and starts the queues, 1 ms later at the earliest and again every 1 ms while it fails.
Step 201's trace saw no such event during generation. Does it happen, and what does it cost
when it does?

**Expected.** Nothing in a normal run: nothing moves pages while memory is free. Under
memory pressure, stops of milliseconds each.

**The run** (`results/evictions/`, `README.txt` there; commit cc64f71, sclk 6, the page cache
filled by one sequential read just before). The engine with `scripts/fastest.sh`'s settings and
`--cache-wait` on one long chat request (30,000 tokens asked for). Every 2 s:
`evicted_ms` of each die (`/sys/class/kfd/kfd/proc/<pid>/stats_<gpu>/evicted_ms`: the time the
process's queues on that die were stopped; no root) and the kernel's counters of migrated,
compacted and reclaimed pages. Then, as a positive control, memory pressure twice while it
generated: `hog.py` takes anonymous memory on 2 MiB pages, 16 GiB every 2 s, and holds it.
250 GiB were free when it began.

| | the kernel | `evicted_ms`, each die | the engine |
|---|---|---|---|
| 4.5 min: the load, the registration (71.9 s), 150 s of generation | no page migrated, compacted or reclaimed | 0 | as always |
| `hog.py` to 320 GiB (23:49:30 to 23:51:31) | from 23:50:37, with ~1.7 GiB free: 3.73 M pages migrated, 7,711 compaction stalls, 73 GiB of file pages reclaimed; the page cache 495 -> 424 GiB | +56.3 s, in one step at 23:51:34 | (not sampled) |
| `hog.py` to 352 GiB (23:53:17 to 23:54:58, killed 23:55:17) | from 23:54:44, with ~1 GiB free: 1.66 M pages migrated in 14 s; the page cache 424 -> 393 GiB; after the kill it grew 8.9 GiB in 16 s | +51.2 s, in one step at 23:55:34 | no byte of output from 23:54:44 to 23:55:34 |

- **Nothing happens while memory is free.** Not one page was touched by the kernel before
  free memory was at 1-2 GiB.
- **When it happens the engine stands still, on all four dies, for as long as the pressure
  lasts and longer.** In the second pulse the output stopped in the second the first page
  moved. The migration was over 14 s later and the memory given back 33 s later; the queues
  ran again 17 s after that, at the moment the page cache stopped growing. My reading, not
  checked in a trace: the worker has to bring every dropped page of a registered range back
  from the disk before it may start the queues (0.56 GiB/s here).
- **The counter moves at the end of a stop**, by the whole stop (`evict_duration_counter` is
  added to when the queues are restored). It reads 0 during one.
- **The engine survives it.** It generated on after both: 28,537 tokens in 852.2 s, 33.5 t/s
  with the 107.5 s of stops in it, 38.3 without them. Whether the text after a stop is what
  an undisturbed run writes was not checked.

The expectation was wrong in size by four orders: tens of seconds, not milliseconds,
because one stop lasts until the kernel is done with all the memory it is working on.

**Not measured.** The likelier pressure in practice: other files read until the 250 GiB of
free memory are page cache too, so that the kernel reclaims (this was anonymous memory, and
compaction for huge pages). A long run of the server without pressure (4.5 min is all the
baseline there is). The output after a stop against a reference.

**Checks.** None: no code changed. The measurement used the GPUs and no check ran beside it.

**Decision.**

- Nothing that fills memory runs beside the engine: no other large program, no large file
  read once free memory is low (QUICKSTART, "Limits").
- One more reason for the experts on huge pages of the hugetlb pool (plan item 36, C2):
  those pages are not reclaimed, and compaction does not move them.
- A stop is visible afterwards in `evicted_ms`, at no cost. Not built: the server reporting it.

## Step 323: the model's files on 2 MiB pages of the hugetlb pool

**The question.** Plan item 36, C2: the model in memory of our own on 2 MiB pages. Step 203
registered 6 GiB of a shard there (a third of the time, page tables of 0-2 MB) and did not try
the whole model. Steps 320-322 added reasons: the page tables of the page cache's pages take
0.55 GB of every die, and the page cache's pages can be moved or dropped, which stops every
die. Pages of the hugetlb pool are not reclaimed and compaction skips them. Does the engine,
unchanged, run from a copy of all nine shards in a hugetlbfs directory, with the same outputs
and speed; and what do the load, the registration and the page tables come to?

**Expected.** It runs unchanged: a hugetlbfs file is mapped like any file, `read()` works on
it (step 203 tried the GGUF reader on shard 1), and its size is the shard's rounded up to
2 MiB. The registration ~35 s through HIP (step 203: 7.8-8.6 GB/s), the page tables under
0.1 GB per die, generation the same.

**What was built.** No change to the engine. `scripts/model_hugepages.py`: `plan` (the pages
needed and the two commands for root), `copy` (the disk read with `O_DIRECT`, so that no second
copy fills the page cache; written through a mapping, because hugetlbfs has no `write()`),
`verify` (every byte against the disk), `remove`. `DS_MODEL=<the copy's first shard>` sends the
scripts to it: `tests/engine.py`, `scripts/model-files.sh` (so `chat.sh` and `serve.sh`),
`scripts/run_matrix.py` (as the matrices' `$M`), `scripts/ab.py`. `scripts/model_cache.py` has
nothing to prepare for such a model and says so; `serve.sh` does not warn about its page cache.

**The run** (`results/hugetlb/`; commit ffa2bbc with this step's scripts, the engine of
2cc224a; sclk 6; booted 21:15). As root, 23 minutes after the boot with 751 GiB free:
242,417 pages reserved (`nr_hugepages`; all were given) and a directory in `/dev/hugepages`
owned by the user. Then the copy, the comparison, one start by hand and two checks.

| | on the pool | from the page cache (the step it is from) |
|---|---|---|
| the copy | 473.5 GiB in 150 s (3.57 GB/s); all bytes equal the disk's | a sequential read: 188 s (199) |
| the experts mapped at startup | 0.1 s | 1.1 s |
| the registration of the 288.8 GB of expert tensors | 28.8 s, 26.8 s | 72-75 s after a sequential read, 285 s after page faults (199, 322) |
| "loaded in", the fastest settings with `--cache-wait` | 39.0-43.8 s, mean 40.6 (16 starts) | 88 s and more |
| a die's free memory by the kernel's count (the driver's: 0.75-0.76) | 0.71-0.74 GB | 0.15-0.18 GB (321) |
| the page cache | 1-12 GiB | 474 GiB |
| `check.py default` | all passed, 246 s | 339-388 s (320, 321) |
| `check.py speed` | all passed, 978 s | 2290 s (320) |
| generation, the 8 held-out prompts | 45.35 t/s | 45.36 (the baseline) |
| the prompt, 6,106 and 1,989 tokens | 203.73 and 133.41 t/s | 203.07 and 133.02 (the baseline) |

- **The engine runs unchanged**, and every output is the stored one: the logits of three
  golden sets, 15 replies and a session in `default`, 20 outputs in `speed`.
- **The speed is the same** (all three within 0.3%; 2% is the check's noise). Step 203 had the
  CPU's kernel at one speed on both page sizes.
- **The registration is 2.6 times shorter than the best page cache** and does not depend on
  how the memory was filled. 10 GB/s; step 203's 6 GiB had given 7.8-8.6.
- **The page tables are 0.02-0.05 GB per die instead of 0.58-0.60.** The 0.75 GB reserve was
  mostly theirs (step 201); it was left as it is.
- **The checks are 1.4 and 2.3 times shorter**, by their starts.
- 278 GiB of memory are left free beside the pool; the engine and the checks ran in it.

**What went wrong on the way: the disk's copy read beside the pool.** The first
`check.py speed` took the model's path from its matrix file, not from `DS_MODEL` (which only
`tests/engine.py` read then), and started the engine on the disk's copy. That copy does not
fit beside the pool (474 + 473.5 GiB of 755). Its three finished runs loaded in 465, 420 and
749 s; in the fourth the page cache was at 286 GiB, 2 GiB were free and the queues had been
stopped for 174 s (`evicted_ms`) after 7.6 minutes, when I stopped it
(`check-speed-wrong-model.txt`, `wrong-model-sql-report.err.txt`). It is step 322's case that
was not measured there, by accident: pressure from the page cache, not from anonymous memory,
stops the dies as well. I saw it only because the check's first lines said "read from
storage"; nothing failed. Since then `run_matrix.py` takes `DS_MODEL`, and the second run was
looked at while it ran (the process's command line names the pool).

Two smaller ones: `statvfs` reports 0 free blocks for a hugetlbfs mounted without a size, so
the script's first check of free room refused a full pool (it reads the pool's own count now);
and the first `verify` compared two memoryviews, which holds Python's lock: 0.51 GB/s, 991 s.
It hashes both sides now, not yet timed on the whole model.

**Not measured.**

- The reason step 322 gave for this: memory pressure beside an engine on the pool
  (`hog.py`, `evicted_ms`). The pages cannot be reclaimed by the kernel's rules; that the
  dies do not stop was not shown.
- A run from the page cache in the same boot (it cannot be made: see above). The right-hand
  column is other days' numbers.
- The pool reserved late, with memory fragmented: here it was asked for 23 minutes after a
  boot and given whole.
- A long run of the server; the exit's time; `verify` with the hashes at full size.
- A corruption of the copy later on: `verify` compares with the disk through `O_DIRECT`
  when it is run, and nothing runs it again.

**Checks.**

| check | result |
|---|---|
| `scripts/check.py unit` | all checks passed (30 s) |
| `DS_MODEL=... scripts/check.py default` | all checks passed (246 s), `results/hugetlb/check-default.txt` |
| `DS_MODEL=... scripts/check.py speed` | all checks passed (978 s): generation 45.35 t/s (baseline 45.36, -0.0%), p20000 203.73 (203.07, +0.3%), p6000 133.41 (133.02, +0.3%), `results/hugetlb/check-speed.txt`. Its 10 rows are in `results/speed/history.tsv`: the same engine as the rows before, the model on the pool |
| the script on a model of three small files | the copy equal by `cmp`; `verify` passes, and fails on a copy with one byte changed |

The checks from the page cache were not run: no code of the engine changed, and that model
does not fit beside the pool.

**Decision.** Kept as an option, not the default: the engine and the documents' commands
still name the disk's copy, and a start without the pool is as before. With the pool
reserved, nothing may read the disk's copy through the page cache (QUICKSTART). For the
person to decide: whether the pool becomes the usual way (reserved at boot, `serve.sh` on it),
and then whether the reserve of 0.75 GB per die goes down. Next for this item: the pressure
test above.

## Step 324: what the kernel launches cost in generation, measured again, and what fusing could give

**The question** (the person's). The home die runs hundreds of small kernels per token. What
do the launches cost today, and would a larger fused kernel for some of them help? Steps 49,
65, 99, 143 and 144 said no; the last trace is from 2026-11-16.

**Expected.** The same as step 144: launch boundaries under 1% of a token by the trace. Not
known before the run: what a launch costs on the device when nothing is traced, which step
144's "gaps under 20 us" does not measure (a kernel that starts the moment the last one ends
leaves no gap and still pays for being a launch).

**The run** (`results/launches/`, `README.txt` there; commit 848a1de, the engine of 2cc224a;
sclk 6; the model on the hugetlb pool). Two held-out prompts, 300 tokens each, with
`scripts/fastest.sh`'s settings and `--cache-wait`: once plain, once under
`rocprofv3 --kernel-trace`; the output's bytes are the same. `launches.py` reads the trace
from the first to the last launch of the output head. And two programs without the engine
and without the profiler: `bin-hip/bench-launch` (step 49's) and `chain.cpp`, K small kernels
in a row against one kernel that does the same K passes.

| the home die, per token | code (cpp-matrix) | chat (tcp-udp) | step 144 (cpp-matrix) |
|---|---|---|---|
| plain: t/s, ms per token | 56.20, 17.8 | 40.02, 25.0 | 55.07 |
| traced: t/s, ms per token in the window | 51.71, 19.1 | 36.21, 27.4 | 49.35, 20.0 |
| launches | 436 | 897 | 475 |
| a kernel running | 10.3 ms (53.7%) | 17.9 ms (65.4%) | 10.8 ms (53.8%) |
| launches under 10 us of device time | 242, 1.48 ms | 537, 3.23 ms | |
| idle gaps under 20 us | 18, 0.18 ms | 42, 0.39 ms | 0.17 ms |
| idle gaps of 100 us and more | 11.4, 8.25 ms | 20.0, 8.28 ms | 8.79 ms |
| chains of 2 and more short launches in a row | 68, of 269 launches | 130, of 617 launches | |
| launches fewer if every chain were one kernel | 201 | 487 | |

(A chain: launches of under 20 us each, under 20 us apart. A chat step verifies about 2
tokens and a code step about 4.5, and a step's launches do not depend much on its tokens:
hence twice the launches per token on chat.)

What a launch costs when nothing is traced (`bench-launch.txt`, `chain.txt`):

| | us |
|---|---|
| an empty or small kernel back to back, start to done | 2.3-2.4 (an empty one 1.5 in one of four readings) |
| K trivial kernels in a row (4,096 or 20,480 floats, one multiply-add each) | 2.4 per kernel |
| the same K passes in one kernel | 2.9 for the first, 0.4 for each more |
| saved per launch removed, a trivial op | 2.0 |
| saved per launch removed, an op of ~2.3 us of work | 1.0-1.5 |
| saved per launch removed in step 99's fusion (the hyper-connection kernels, ~17 us each) | 0.25 |

- **Nothing has moved since step 144**: the same launches, the same busy share, the same
  8 ms per token of long gaps.
- **A launch is 2.4 us, and a removed one is worth 0.25 to 2 us**: most when the op is
  trivial, so that the launch is all it costs; least when the kernel works for many
  microseconds and the host is ahead of the die (steps 65, 99).
- **Under the profiler a tiny kernel takes 4.8 us** from its start to the next one's (median
  4.8, 90th percentile 5.0, both prompts): twice the untraced figure. So the trace gives the
  counts, and the cost per launch is taken from the untraced programs.
- **All launches gone** (not reachable: the large kernels stay): 436 and 897 times 2.4 us,
  1.0 and 2.2 ms per token, 6% and 9%.
- **Every chain of short kernels as one kernel**: 201 and 487 launches fewer at 1-2 us:
  0.2-0.4 ms per token on code (1.1-2.3%), 0.5-1.0 ms on chat (1.9-3.9%). An estimate, not
  a measurement: no kernel was fused.
- **The chains are about a dozen shapes.** The most frequent are pairs (`swiglu > quant_act`,
  `rms_norm > quant_act`, `rope > kv_finish`, `moe_dispatch > canon_quant`; the three pairs
  and triples that end in `quant_act` are 29 and 55 launches fewer per token: 0.3-0.4%), then the
  five hyper-connection kernels (`hc_post > gemv_partial_m > split_sum_m > hc_split >
  hc_pre`), which step 99 fused for nothing, and longer runs across a sublayer's end.
- **Where the time is instead**: 8.3 ms per token of gaps of 100 us and more, 43% of the
  traced code token and 30% of the chat one, mostly the wait for the CPU's experts (step
  144 named them: 7.2 of its 8.8 ms; not named again here).

**Not measured.** A fused kernel in the engine. The other dies (46 and 83 launches per
token, 15% and 12% busy). The share of a trivial kernel's 2.4 us that is the host's submit
and the share that is the die's: the two were not separated, and it decides what a removed
launch is worth where the host is ahead. `chain.cpp`'s rows of 512 iterations, where the
fused kernel is slower than the separate ones.

**Checks.** None: no code of the engine or its scripts changed. The traced runs' outputs are
the plain runs' bytes.

**Decision.** No fused kernel for generation: the whole of it is 1-4% by estimate, in a dozen
changes that are each under the 2% the speed check resolves, on kernels gated bit for bit.
Plan item 14 stays where it is. The levers are the ones of step 144: the wait for the CPU's
experts, and the work inside the large kernels.

## Step 325: a prompt's own routing as its starting placement, against the default, over a reply

**The question** (the person's). What if a prompt started with its own oracle-like set of
experts on the dies: how would the misses look as the reply is generated, and what is the
speed against today's start from `placements/study30.txt` with the adaptive cache? The last
run with a prompt's own placement is step 26, before the cache and before most of the
engine's speed.

**Expected.** Nearly all routed experts on the dies from the first step (step 15: 97.3%),
and a speed above the default's, which spends the start of a reply loading what the prompt
needs. How far above was not known. The cache on top of the oracle: no gain, perhaps a
small loss.

**The run** (`results/own-oracle/`, `README.txt` and `run.sh` there; commit d98b987; sclk 6;
the model on the hugetlb pool). Each of the 8 held-out prompts plain with `--canon` and
`--log-routing`; `scripts/route_stats.py --prompt --emit-placement` makes its own ranking
from that log (prompt tokens and generated tokens), of which the engine places the first
6,070 pairs, as of any ranking. Then four configurations, all with `--dspark --spec --canon
--prefill-load`: study30 static, study30 with the cache (`--cache-loads 800 --cache-period 8
--cache-wait`: the default), the own ranking static, the own ranking with the cache. Each
once plain with `--record` (the speed) and once with `--profile` (the experts on the dies and
on the CPU of every verify step). All 72 runs exit 0 with the stored output's bytes.

| generation, t/s (`table.txt`) | study30 | study30 + cache (the default) | own ranking | own ranking + cache | own / default |
|---|---|---|---|---|---|
| tcp-udp | 30.61 | 39.81 | 47.22 | 46.31 | 1.19 |
| py-lru | 33.49 | 47.35 | 59.92 | 58.28 | 1.27 |
| cpp-matrix | 34.73 | 53.41 | 76.17 | 74.82 | 1.43 |
| sql-report | 31.56 | 48.34 | 64.58 | 58.28 | 1.34 |
| geometry (345 tokens) | 36.01 | 56.34 | 69.06 | 67.82 | 1.23 |
| zh-travel | 21.82 | 34.83 | 37.74 | 35.61 | 1.08 |
| ja-email | 21.64 | 37.60 | 38.91 | 39.16 | 1.03 |
| summary-json (98 tokens) | 34.04 | 45.64 | 57.91 | 56.41 | 1.27 |
| **mean** | 30.49 | **45.42** | **56.44** | 54.59 | **1.24** |
| routed experts on the dies, whole run, mean | 60.2% | 84.5% | 97.7% | 96.9% | |
| the same, least and most | 45.9-70.0 | 75.2-87.6 | 95.6-99.5 | 92.9-99.5 | |

(300 generated tokens where not said. The profiled runs are a second sample, 7-9% slower:
28.47, 42.10, 51.64, 49.87, the same order.)

The misses over a reply: routed experts that ran on the CPU, as a share of those of the
verify steps, by fifths of the steps, mean of the 8 prompts (profiled runs):

| | 1st fifth | 2nd | 3rd | 4th | 5th |
|---|---|---|---|---|---|
| study30 | 40.1% | 40.6% | 36.8% | 36.0% | 38.2% |
| study30 + cache (the default) | 20.3% | 12.6% | 10.6% | 8.8% | 8.1% |
| own ranking | 2.0% | 1.6% | 1.9% | 2.2% | 3.5% |
| own ranking + cache | 2.1% | 1.8% | 2.3% | 3.5% | 5.3% |

- **The own ranking is 24% faster than the default** on the mean (56.44 against 45.42 t/s),
  3% to 43% by prompt: most on code and structured text (cpp-matrix 76.2 t/s, sql-report
  64.6), least on Chinese and Japanese.
- **The default starts a reply at 20% misses and is at 8% at its end**; the own ranking is
  near 2% from the first step. The default's verify step has 10.6-38.0 ms of CPU experts in
  44-81 ms; the own ranking's 1.0-11.5 in 37-57 (summary-json, 24 steps: 16.6 in 68.9).
- **Chinese and Japanese gain 3-8% at 99.5% on the dies**: their steps verify under 2
  tokens (163-204 steps for 300), the CPU's experts were 11-12 ms of a 44-47 ms step with
  the default, and what is left is the dense part and the draft.
- **The cache on top of the own ranking loses 3%** on the mean (2 to 10% on seven prompts,
  +0.6% on ja-email, inside the noise): its misses go from 2% to 5% over the reply. It
  loads 12-508 experts in a run where the start is right (sql-report: 1,994, 11.7% misses
  in its fourth fifth, -10%) against 1,839-4,699 from study30: it replaces experts the
  prompt needs again by ones that were busy lately.
- **Static study30 does not get better** over a reply (36-41% misses throughout): the 49%
  from it to the default is the cache's.

**What limits it.** The own ranking is in-sample: counted on the same prompt and the same
reply, so it is a bound for a static start of this size, not something a request can have.
One plain run per cell (run to run 1-3%), so the two own-ranking columns are not resolved
prompt by prompt. Replies of 98 to 345 tokens: on a longer one the default spends more of
its time near its 8%, and the gap is smaller.

**Not measured.** Longer replies. A start a request could have: a ranking from the prompt's
tokens alone, or from other prompts of its kind. The default with the registration's wait
left out. The fast numerics (all runs are `--canon`, which the cache needs).

**Checks.** None: no code of the engine or its scripts changed. Every run's output is the
stored one.

**Decision.** Nothing changes in the engine. The figure to keep: on replies of this length
the right experts from the first step are worth at most a quarter more generation speed
(a tenth or less on Chinese and Japanese), which bounds both a better start and a faster
cache. And with the right start the cache as tuned is a small loss: one more case for the
hysteresis of plan "A. Tuning the expert cache".

## Step 326: unused code and unused includes, a report

**The question** (the person's, after a talk about tools for readability: clang-format, more
static analysis, complexity measures; this one first). What in the tree is not used: includes,
functions, kernels, fields, files, and the same in the Python? A report only: nothing is
changed in this step.

**Expected.** Little in the engine: `-Wall -Wextra` builds without a warning and clang-tidy
is at 0 findings (step 265), so unused locals and static functions are already gone. More
in the includes, which nothing has checked, and in the tools and the Python.

**The run** (`results/unused/`, `README.txt` there; commit 0c7d2da; no GPU run). Seven
scripts, each writing its report; the tree's own `bin/` and `bin-hip/` are not touched.

| what | how | found |
|---|---|---|
| includes (`includes.sh`) | clang-include-cleaner 17 on the 65 C++ files of `src/`, `apps/`, `tests/`, `tools/`; each include it names then removed in a copy of the tree and compiled (a header's: every file) | 28 named, **16 compile without**, 12 are needed |
| functions and objects (`functions.sh`) | all 21 programs built with `-ffunction-sections -fdata-sections`, linked with `--gc-sections --print-gc-sections` | 8 of the tree removed from every program; all 8 are called (the copy left after inlining): **0** |
| kernels and device functions (`kernels.sh`) | the 83 `__global__` and `__device__` functions of `src/*.hip`, by name | **1**: `block_max` (`src/kernels.hip:45`, 17 lines) |
| functions, methods, fields (`names.sh`) | ctags' 1,108 names, each counted in the tree outside its declarations | the same `block_max`; 0 fields |
| the compiler (`warnings.sh`) | clang 17 with the unused warnings the build leaves off; clang-tidy `misc-unused-*` | **4 kernel parameters** nothing reads; 1 false (`dalloc`, a template in a header); clang-tidy 0 |
| files (`files.sh`) | 124 tracked files of the code's directories: named by the build, the code or a current document? | **1**: `placements/oracle-code-rust.txt` (two old results files name it) |
| Python (`python.sh`) | ruff (unused imports and locals) and vulture on `scripts/`, `tests/`, `server/`, `ref/` | **2 imports, 1 local**; vulture's 33 lines: see below |

- **The 16 includes**: `src/canon_dot.cpp` `<cmath>`, `src/fakequant.cpp` `<cfenv>`,
  `src/model.cpp` `"ggml-cpu.h"`, `src/rt_prefill_load.cpp` `"rt_internal.h"`, `src/rt.h`
  `"fp4_moe.h"`, `src/rt_internal.h` `"clock.h"`, `src/kernels.hip` `<hip/hip_fp16.h>`,
  `apps/ds_completion.cpp` `<map>` and `<set>`, `apps/fp8pack.cpp` `<cmath>` and `<omp.h>`,
  `tests/ds_test.cpp` `<unistd.h>`, and four in `tools/`. Six looked at by hand: nothing of
  the header is used (the math in two of them is in comments; `fp8pack`'s OpenMP is pragmas
  only).
- **The tool is wrong about 12 of its 28**: `<cinttypes>` where only its macros are used
  (`PRIu64`), and the HIP headers in files compiled as HIP. Its word alone is not enough;
  the compile is what decides. The other direction (a file using what it does not include
  itself: 326 symbols' headers by the tool's count) was not asked and is not looked at.
- **No function or object of the tree is unused in every program.** What the linker removed
  are out-of-line copies of functions inlined at their one or two call sites.
- **The four kernel parameters**: `head_dim` of `attn_partial_kernel` (line 506; the kernel
  has `D = 512` as a constant), `dim` at lines 796 and 833, `n_dies` of
  `moe_combine_kernel` (line 1172). The build has `-Wno-unused-parameter`, and with it on
  these four are all there is.
- **Python**: `collections.Counter` in `scripts/route_stats.py`; `import ds_ref` in
  `ref/dspark_check.py` (there for what the import does; the `from ds_ref import` on the
  next line does the same); a local `start_pos` in `ref/ds_ref.py` (the official reference's
  code: left as it is). vulture names 33 more, of which 8 are unpacked values a test does not
  read (`tests/requests_test.py`), 4 are functions of `ref/kernel_cpu.py` that the
  official `model.py` calls (the file is installed as its module `kernel`), and the rest are fields and methods a library reads
  (`do_GET`, `daemon_threads`): nothing to act on but the 8.

**Controls.** A planted unused field, inline function and kernel are reported by `names.sh`
and `kernels.sh`; a planted unused function is removed by the linker under these flags; clang
and clang-tidy report a planted unused parameter, macro and static function. The first run
of `warnings.sh` said 0 findings: `-w` was on its command line. Found because 0 was not
believed.

**Not looked at.** Unused macros and constants by name (clang's `-Wunused-macros` said none
in the files it compiles). Options of the command line and `DS_*` switches nobody sets.
The scripts kept with a step's results. Code that is reachable and never runs (it would
take coverage of `check.py complete`). Overloads: of two functions of one name an unused
one is not seen by `names.sh`, only by the linker.

**Checks.** None: no code of the engine or its scripts changed; the new scripts only read.

**Decision.** For the person: whether to remove the 16 includes, `block_max`, the four
parameters, the two Python imports and the 8 unread values, as one small change with
`check.py default` (the kernels' file changes: `speed` too). `placements/oracle-code-rust.txt`
stays unless said otherwise: old results name it. Not proposed: `includes.sh` as a gate (12
wrong of 28) and `-Wunused-parameter` in the build (4 findings once, then nothing new to
find that review does not see).

## Step 327: what step 326 found, removed

**The change** (the person's word on step 326's question). Out of the tree:

- 17 includes: step 326's 16, and `<cfloat>` in `src/kernels.hip`, which only `block_max`
  used;
- two device functions: `block_max`, and `warp_max`, which only `block_max` called (25
  lines with the include);
- four parameters of kernels that nothing read: `head_dim` of `attn_partial_kernel`, `dim`
  of `index_scores_kernel` and `index_scores_m_kernel` (the functions that launch them
  still take it and check it is 128), `n_dies` of `moe_combine_kernel` and with it of
  `k_moe_combine` (its one caller passed it for nothing);
- Python: `Counter` in `scripts/route_stats.py`, the second import of `ds_ref` in
  `ref/dspark_check.py`, and 8 names of values a test unpacks and does not read
  (`tests/requests_test.py`: `_` in their place).

Left: `placements/oracle-code-rust.txt` (old results name it), the local `start_pos` in
`ref/ds_ref.py` (the official reference's code).

**Expected.** The same outputs and the same speed: no statement that runs is changed. The
kernels with a parameter fewer are compiled again, so `check.py speed` is run as well.

**The removal found two more.** With `block_max` gone, `kernels.sh` and `names.sh` named
`warp_max`, and with both gone `includes.sh` named `<cfloat>`: step 326 said that a chain
shows one link at a time. After the removal (`results/unused/after/`): `includes.sh` 0 that
compile without (the 12 it is wrong about remain), `kernels.sh` 0, `names.sh` 0,
`warnings.sh` only the false `dalloc`, ruff only `start_pos`.

**Checks.**

| check | result |
|---|---|
| `make && make HIP=1` | no new warning (the two known occupancy notes of `fp8_gemv.hip`) |
| `scripts/check.py unit` | all checks passed (30 s) |
| `scripts/tidy.sh` | 0 findings |
| `scripts/check.py default` | all checks passed (433 s; the first run after a boot, the model read from the disk) |
| `scripts/check.py speed` | all checks passed (1165 s): generation 45.40 t/s (baseline 45.36, +0.1%), p20000 203.50 (203.07, +0.2%), p6000 132.87 (133.02, -0.1%); sclk 6; every output the stored bytes |

**Decision.** Kept: the stored outputs, and the speed the same within the 2% (no
difference claimed).

## Step 328: the status brought to today's numbers; the topline documents read for what is history

No code. The person's question: the status in `README.md` to the current numbers, a review of
the topline documents, and whether they should be arranged so that history and the current
state are apart.

**The status.** It was dated 2026-12-02 and gave the held-out mean of step 104 (44.6 t/s).
Now: 45.4 t/s (35-57), the baseline of `check.py speed` (step 316; 45.40 in step 327's run);
the prompt with `--prefill-load` by the same check's baselines (133 and 203 t/s); llama.cpp's
commit by step 270, not 175; two entries that were missing, the start (step 323) and the
checks (steps 186-190, 269). The two entries that were history (the CPU alone, two machines)
and the mean's earlier values are a list of their own under it, "Earlier, and removed": the
status has nothing in the past tense left.

**The same number elsewhere.** The held-out mean was given as today's in nine more places,
all 44.6: `QUICKSTART.md` (three), `docs/timing.md` (three), `docs/plan.md`'s first
paragraph, `docs/overview.md`'s table, `docs/testing.md` 3.5. Each is 45.4 with its source
now. Where 44.6 is one side of a comparison of its time (two machines' 50.9 against 44.6,
sampling's 43.1 against 44.9 in one session) it stays.

**The review: what in each document is not the current state.**

| document | says it is | history inside it |
|---|---|---|
| `README.md` | the front page, the status | before this step: two of nine entries; the note on where the documents stood until step 156 |
| `QUICKSTART.md` | how to build and run, the current results | the first paragraph (two machines); two of the five rows of "Current results" are of removed programs; the prompt's entry has three generations of numbers in one sentence; "Where a step goes" is step 105's trace |
| `docs/overview.md` (2026-11-23) | what was built and learned | section 2's table is the path from 3.5 t/s, at sclk 2 and 128 tokens, with one row of today; a paragraph on two machines as long as the one on accuracy; section 6 ends with the first version's numbers; **section 7, "What is next", is of 2026-11-22**: its item 0 (the testing process) is done since step 190, and the load (item 36), the prompt (item 37), the code's hard places (item 38) and steps 307-327 are not in it |
| `docs/timing.md` | where the time goes, one page (291 lines) | the two tables of "Generation" are step 57's, "kept for the proportions", beside today's breakdown in a sentence; a section on two machines; sentences of the form "X at step 58, Y at step 105, the same at step 155" |
| `docs/plan.md` | the items and their status | of 41 items in the tables 26 are done, removed, merged or not needed; the seven dated sections are in the order newest first with "today" meaning each one's date; "After step N" paragraphs added to the plan they follow |

Two causes. A number is written where it is used, not where it is kept: the held-out mean
stood in ten places and one check moves it. And a document that is brought up to date keeps
what it said before in the same sentence ("93 t/s, 63 with `--canon`; 96-101 and 68-69 in
step 211's runs; with `--prefill-load` 134"), so a reader cannot tell which number to take.

**Proposed, not done** (the person decides):

1. One place for each current number: a page `docs/status.md` (or the status here), each
   number with the check or results file it is read from; the other documents link to it
   and give a number only where it is one side of a comparison. A test could then compare
   the page with `tests/data/speed/`.
2. In each topline document the current state first, in the present tense with no step's
   history, and what was before under one heading at the end ("Earlier", as in the status
   now): `QUICKSTART.md`'s results, `docs/timing.md`'s tables of step 57 and its two
   machines, `docs/overview.md`'s section 2.
3. `docs/plan.md` in two: what is open (15 items, the ideas) and what is done or removed
   (a table that only grows, beside `docs/steps-index.md`).
4. `docs/overview.md` section 7 written again from the plan, or replaced by a link to it.

One document per pull request, `docs/timing.md` first: it has the most of both kinds.

**Checks.** Documents only: no check run.

## Step 329: `docs/timing.md`: what holds today first, what was before under "Earlier"

No code. The first document of step 328's proposal (the person: "go ahead with
docs/timing.md").

**What was wrong with it.** The page's two main tables of generation were step 57's, "kept
for the proportions": the code prompt at 36.9 t/s and 121 ms per step, the chat prompt at
28.9 and 75. Today's breakdown stood beside them in one sentence, from step 105's traces. A
section of 27 lines was about two machines. The prompt's section began with step 58's tables
and came to step 211's under "Today".

**Today's tables, from stored runs.** No run was made. Step 325 ran the 8 held-out prompts on
the default settings (`s30c`: study30 and the cache) with `--record` and with `--profile`;
`results/timing/step.py` reads those 16 files of `results/own-oracle/runs/` and writes the
three tables of the page (`results/timing/step.txt`):

| | step 57 (the page until now) | today |
|---|---|---|
| code (cpp-matrix): tokens per step, draft, verify, step, t/s | 4.48, 12 ms, ~109 ms, 121 ms, 36.9 | 3.95, 7.4 ms, 66.1 ms, 73.9 ms, 53.4 |
| chat (tcp-udp) | 2.16, 10 ms, ~65 ms, 75 ms, 28.9 | 1.82, 5.7 ms, 39.7 ms, 45.7 ms, 39.8 |
| 1 ms of a step, code / chat | 0.8% / 1.3% | 1.4% / 2.2% |
| a code step of 6 tokens verified (`--profile`): attention, other dense, wait for the CPU, for the dies | 45.6, 27.9, 26.2, 5.9 ms | 27.1, 22.4, 20.0, 5.9 ms (76.6) |
| a chat step of 2 tokens | 21.4, 17.8, 11.2, 4.1 ms | 16.2, 17.2, 7.6, 2.9 ms (44.2) |

The profiled medians are of the second half of a run, as step 58's were: the cache has
followed the prompt by then (8% of the pairs on the CPU), and the page now says so beside the
table, with step 325's 20% in the first fifth of a reply. Read so, die 0's dense work is about
two thirds of a verify step and its wait for the CPU's experts a sixth to a quarter. The
formula of a step is `draft (3-8 ms) + verify: ~34 ms for one token, ~+8 ms per token after
it` (it was 8, 38 and 9).

Two things the new tables are not: a measurement of this step (they are step 325's runs, at
commit d98b987, with the model on the hugetlb pool), and a comparison with step 57 beyond the
table above (the tokens per step differ too, and why was not looked at).

**The page's form.** Each section says what holds today, with the step or file of each
number. Under one heading at the end, "Earlier", as they were written: generation at steps
57-58 and 105-155 with its tables, the sampler before step 151, the prompt's chunk path at
step 58, two machines, the list of stored trace comparisons. Nothing was dropped; 291 lines
are 391 (the new tables and the moved parts' headings; the page is no longer "one page", if
it ever was). "Memory" is written from today's ledger (88% of the four dies in expert slots,
775 slots of the model's on die 0; it said 84% and 831, step 60's).

**Not done here.** `QUICKSTART.md` ("Where a step goes") and `docs/overview.md` (section 6)
still give step 105's 85 ms step with 48 / 27 / 5 / 5: each is its own pull request by step
328's order.

**Checks.** Documents and a script that reads stored files: no check run.
`results/timing/step.py` run twice gives the same bytes; its mean of the 8 prompts (45.42
t/s) is `results/own-oracle/table.txt`'s.

## Step 330: `QUICKSTART.md`: today's numbers in their places, what was before under "Earlier"

No code, no run. The second document of step 328's proposal (the person: "go ahead with
QUICKSTART.md").

**What was not the current state**, and what stands there now:

| place | it said | now |
|---|---|---|
| the first paragraph | two machines until step 178, +14% | one sentence on how the page is arranged |
| "Run", short runs | the prompt without `--canon` 93 t/s against 63 (step 68); speculation "+22% on average" (step 26, sclk 2) | 96-101 against 68-69 (step 211); 30.5 t/s mean on the held-out prompts on the static placement (step 325) against 22-23 plain |
| "Run", without the draft | 17.7-21.7 t/s at sclk 2 | 22-23 t/s (the speed check's runs) |
| the cache's registration, twice | ~95-135 s | 75-285 s from the page cache, 27-29 s on huge pages (steps 199, 323); the page said 75-285 itself three paragraphs further down |
| `--canon` | the prompt ~32% slower (93 -> 63) | a prompt in chunks ~30% (96-101 -> 68-69), with `--prefill-load` not at all |
| "Current results", the table | five rows with a KL column; two of them programs that are removed (`ds-ref`, llama.cpp with the pull request) | "Generation": five rows of today (the cache, sampled, the static placement with and without the draft, no placement); "The prompt": two rows; "Accuracy" as sentences |
| the prompt's entry | 93 / 63, 97 / 73, "in step 211's runs 96-101 / 68-69 and 104 / 80", 7.7 on the CPU alone, then `--prefill-load` | one row per path |
| "Where a step goes" | step 105's trace: an 85 ms code step, 48 / 27 / 5 / 5 | step 329's tables in three sentences |
| GPU memory | 6.85, 1.9, 0.8 GB; "the draft's 8.0 GB" | today's ledger: 6.88, 1.92, 0.99, 0.50, 0.34; the draft 0.79 and 384 slots |
| the last paragraph of the options | `ds-ref`, what it was and its last commit | "there is no program for the model on the CPU alone" |
| "Limits", a 30k-token prompt | ~5-8 min at 63-97 t/s; ~30 min token by token | 2.9 min with the loads, 5-7.5 in chunks |

**"Earlier"**, a section at the end: one table (llama.cpp with the pull request and `ds-ref`
with their KL, the static placement at sclk 2, speculation's +22%, the mean of step 104, two
machines) and four entries (the prompt token by token and at step 68, a step at steps 105 and
155, llama.cpp's earlier commits, the registration as it was quoted). Everything taken out
above is there.

**One row is old and says so:** every routed expert on the CPU, 12.0-12.5 t/s at sclk 2,
step 18's. It stays in "Generation" because the mode exists (no `--placement`); nothing has
measured it since.

**Not touched:** "What it needs", "Build and prepare", "Check", the options' descriptions
(their step numbers say where an option is from, not what was before it), "A server". 22
places still say "README step N" for `docs/steps.md`'s step N; the page's own words for a
step are "step N" from this step on, the old ones are left.

**Checks.** Documents only: no check run. Each new number was read from its file:
`tests/data/speed/baseline.tsv`, `results/speed/history.tsv`, `results/own-oracle/table.txt`,
`results/timing/step.txt`, step 325's startup table.

## Step 331: `docs/overview.md`: sections 1-9 for today, a section 10 "Earlier"

No code, no run. The third document of step 328's proposal (the person: "go ahead with
docs/overview.md").

**Section by section.**

| section | it said | now |
|---|---|---|
| 1, goal and scope | two machines "from step 111 to step 178" in the second sentence | one machine |
| 2, results | a table of the way from 3.5 t/s, at sclk 2 and 128 tokens, with one row of today; a paragraph on two machines; the prompt at 93 / 63 t/s; a start of ~15 s and ~95-135 s | a table of today at sclk 6 (the cache 45.4, speculation on the static placement 30.5, plain 22-23, no placement ~12 at sclk 2 and marked old, and step 325's bound 56.4 for scale); the prompt by path; the start by where the model lies |
| 3, how a token is computed | ~1,500 launches per token; 6,097 experts placed (40%); the draft in ~8 ms; a paragraph on the removed CPU reference path | 436-897 launches per generated token (step 324); 6,070 (39.5%); 3-8 ms per step; the paragraph is in section 10 |
| 4, correctness | `ds-test` "for the CPU path and the runtime" | for the runtime (the CPU mode went in step 194) |
| 5, what we learned | 17 entries, the last of step 155 | two more: registered memory is not pinned (step 322), the cache's start costs more than its steady state (step 325) |
| 6, a token's time | step 105's 85 ms step (48 / 27 / 5 / 5) and the first version's numbers | step 329's: a 6-token code verify step of 77 ms profiled (27 / 22 / 20 / 6), with what the first steps of a reply add |
| 7, what is next | of 2026-11-22: "optimization is paused", the testing process as item 0 (done since step 190), nothing of the load, the prompt, the code's hard places or steps 307-327 | eight entries from `docs/plan.md` as it is, each with its plan item or step: the CPU's experts at a reply's start, die 0's dense work, the prompt, the load, the hard places, the server, long context, the documents |
| 9, code map | where directories were until steps 196 and 197, what `ds-completion`'s file built until step 193 | the map of today |

**Section 10, "Earlier"**, as written at each part's step: the table of the way to today's
speed (with the prompt and the start of then), two machines, the CPU reference path and where
its code was, a token's time at steps 105-155, and "What was next on 2026-11-22" whole.
Nothing is dropped; 382 lines are 475.

**Section 7 is the one part written new, not moved or updated from a file.** It repeats
nothing the plan does not say and claims no order of work: "what is open, largest first" by
the measured sizes (24% for the experts at a reply's start, two thirds of a verify step for
die 0's dense work). "Optimization is paused" is not carried over: steps 307-310 were a speed
round after it.

**Not touched:** section 8 (the open questions), the code map's tables (every file they name
exists: checked by a loop over the names).

**Checks.** Documents only: no check run.

## Step 332: the plan in two: `docs/plan.md` for what is open, `docs/plan-done.md` for what is done

No code, no run. The last document of step 328's proposal (the person: "go ahead with
docs/plan.md").

**What it was.** 596 lines: 41 items in three tables, 26 of them done, removed, merged or
not needed; seven dated sections, newest first, three of them plans that are carried out
with one or two open ends each; "After step N" paragraphs added where the last one stood
(the notes of steps 325 and 326, on the cache's start and on unused code, were under "The
load"); a first paragraph with the speed of the day.

**The split**, by a script that cuts the old file at its headings and at the tables' rows
(not kept: it ran once):

| | `docs/plan.md` (348 lines) | `docs/plan-done.md` (356 lines) |
|---|---|---|
| the items | the 15 open ones: 14, 17, 18, 22, 22a, 23, 24, 25, 32; 29, 33, 34, 36, 37, 38 | the 26 others, their rows as they stood |
| sections moved whole | "Prompt processing, again" (item 37), "The load" (item 36), "Further optimization ideas" A-F and its backlog | "The testing process", "The product and the tools", "Observability of the server", "Two machines", the head of "Further optimization ideas" (step 49's profile, the triage of 2026-11-07, what was done up to step 310), the paragraph on the plans removed in step 156 |
| written new | a table of where each section is; "The cache's start" (step 325's note); "The code" (items 34 and 38, step 326's note); "The checks: what is left" (three rows of the second round); "The server: what is left" (item 33's step 4 and its undecided list) | a first paragraph; a line under each moved plan saying where its open end is |

The item numbers and the section names are unchanged, since 75 places of the step log and
the decision log and 18 places in the code cite them; the table at the head of `docs/plan.md`
says which file a section is in. The first paragraph's numbers are gone: the plan points to
the status in `README.md`.

**Nothing lost:** of the old file's non-empty lines, every one is in one of the two files
but the nine of its first two paragraphs (written again) and the first line of step 325's
note (reworded as a section's first sentence). Checked by the script.

**What the new sections do not claim.** "The checks: what is left" says of three entries of
2026-11-23 that they were "not looked at again since steps 204-210 changed the checks": I
did not check whether `complete`'s repeated runs are still there. "The code" lists item
34's open ends from its row; one of the deferred questions as written ("where `ds-test`
belongs: it gates both paths") names a path that is gone, and is left in the done file as
written.

**The documents that cite the plan:** `docs/testing.md` (three places: "The testing
process" is in `plan-done.md`), `CLAUDE.md` and `README.md` (a row for the new file),
`docs/overview.md` (its first paragraph and the last entry of "What is next").

**Step 328's proposal, where it stands:** items 2-4 done (steps 329-332). Item 1, one place
for each current number with a test that compares it with `tests/data/speed/`, is not done:
the documents now name a source beside each number, and the number still stands in several.

**Checks.** Documents only: no check run.

## Step 333: the steps of a prompt vary between runs

**The question.** `results/timing/run.sh` was run once to see that it works (pull request
118). Do its runs give the table `docs/timing.md` has, which is of step 325's runs?

**Expected.** The same steps for each prompt, since the outputs are the same bytes and the
settings are the same; the speeds within the 1-3% of run to run.

**The run.** `results/timing/run.sh` at commit ad6fa78 (the engine's source as of 61f1430,
which is also what step 325's commit d98b987 ran but for step 327's removals), sclk 6,
2026-12-12 22:44-22:55, the model in the page cache where step 325 had it on huge pages. 10
starts, every exit 0, every output the stored one. The table: `results/timing/step-rerun.txt`
(`results/timing/step.py <the runs> "<what they are>"`); the runs' own files were not kept.

**The result.**

| prompt | step 325: steps, tokens per step, t/s | this run |
|---|---|---|
| cpp-matrix | 76, 3.95, 53.41 | 66, 4.55, 55.56 |
| tcp-udp | 165, 1.82, 39.81 | 164, 1.83, 39.65 |
| sql-report | 78, 3.85, 48.34 (sizes 2 / 9 / 7 / 11 / 15 / 33) | 78, 3.85, 47.77 (2 / 9 / 8 / 10 / 14 / 34) |
| geometry, ja-email, py-lru, summary-json, zh-travel | | the same steps, by count and by size; t/s within 0.7% |
| the mean of the 8 | 45.42 | 45.49 |

The profiled runs, by their count of verify steps: cpp-matrix 66 in step 325's and 66 in
this one; tcp-udp 140 and 140, where the plain runs took 165 and 164.

So the expectation was wrong for three prompts of eight. The outputs are the same, as they
must be; the steps to them are not. The rule that chooses how many drafts to verify takes
the n with the most expected tokens per millisecond, and its costs of a verify step are
fitted to times measured during the run (steps 25, 48): a run's own timing is an input.
That is the likely reason and it was not tested (a test: `--spec-n 5`, which fixes n, should
give the same steps every time). `--profile` slows a verify step by ~5%, and both profiled
pairs agree with each other and not with their plain runs, which fits it.

What it changes: "tokens per step" and a prompt's speed are one run's values. cpp-matrix
moved 4% between two runs (53.4 and 55.6 t/s) while the mean of eight moved 0.15%, so the
mean is the number to compare and the 2% rule of `check.py speed` is per prompt against a
stored baseline of one run.

**The decision.** A paragraph in `docs/timing.md` under the table. The stored table stays
step 325's (the check of `tests/status_check.py` holds: 45.42 against the baseline's 45.36).
Not done: the test with `--spec-n 5`; a second repeat in `results/timing/run.sh`.

**Checks.** `scripts/check.py unit`: all checks passed. No engine code changed.

## Step 334: DeepSeek-V4.1-Flash-1214, the same engine with other weights

**The question.** DeepSeek released DeepSeek-V4.1-Flash-1214 and Unsloth its GGUF files, on
2026-12-12 and 2026-12-14. Can the engine run it as it is: are the files what our loader
reads, are they the release's weights, and does the runtime agree with the official code on
them as it does on 1017?

**Expected.** Yes to all three, from what a few small downloads showed before the 517 GB one:
the release's `config.json`, `inference/model.py`, `kernel.py`, `engram.py` and
`tokenizer.json` have the hashes of 1017's; the GGUF's first shard has the same 95 fields
with other values in five (the name, the version, the base model's name and address, the
chat template) and declares 1,043 tensors; shards 2 to 9 have 1017's sizes to the byte, the
Engram shard's 202,758,032,592 among them, so the table is still MXFP8. What did change in
the release: `encoding/encoding.py`, `chat_template.jinja`, `inference/generate.py`
(below, "Not done").

**The files.** Unsloth's `UD-Q8_K_XL` (9 shards) and `dspark/…-1214-BF16.gguf`, in
`~/llms/DeepSeek-V4.1-Flash-1214/` (every release has a directory of its own since pull
request 124; `DS_RELEASE=1214` names them, pull request 122). All ten against the sha256 the
Hub records, read from the disk with the page cache dropped first: 10 of 10
(`checksums/DS-V4.1-Flash-1214.sha256`). `bin/fp8pack` on them: 330 tensors, every value
exact, 24 s, a file of 1017's size and another hash.

**The runs** (2026-12-15, sclk 6, the engine's source of 31fe99a; every output and its
command: `results/1214/`, `README.txt` there).

1. *The GGUF is the release.* `ref/check_weights.py` with `DS_RELEASE=1214`: the
   hyper-parameters, the Engram constants, the global tensors, the Engram table and nine
   layers against the release on Hugging Face by HTTP ranges: 314 comparisons, 0 differ
   (6.25 GB fetched, 741 s). The control, the same files against the 1017 release
   (`--hf-release 1017`, new): 29 of 81 differ, every global tensor and both Engram tables
   among them. So the check tells the releases apart, and the weights changed wherever it
   looked.
2. *The official code on these weights.* `results/1214/golden.sh`: `ref/ds_ref.py` over the
   token ids, variants and step counts of the six 1017 golden sets in use
   (`data/golden-1214/`, 71 GB; the 20,000-token set 45 min).
3. *The runtime against them*, and against 1017 where the same command was run the same day
   or is stored:

| | 1214 | 1017 |
|---|---|---|
| `hello-fp32` per layer: the layer's input; the worst `attn_out`, `ffn_out` | 2.0e-7; 2.1e-2, 3.0e-2 | 1.7e-7; 1.6e-2, 2.7e-2 (`results/rt-prefill-hello-fp32.txt`) |
| `hello-fp32` end to end: the reference's token, mean KL | 5 of 5, 2.8e-3 | |
| `hello` (the real variant) end to end | 16 of 17, 7.2e-3 | 16 of 17, 1.8e-2 to 2.5e-2 (step 2 and after) |
| `readme200` per layer: the worst `ffn_out`; rows with another expert | 3.3e-1; 67 of 360 | 2.4e-1; 58 of 360 |
| `readme200` end to end | 9 of 9, 3.3e-3 | 9 of 9, 1.7e-6 |
| `readme1100` per layer: the worst `ffn_out`; expert rows; indexer rows | 3.1e-1; 36; 40 of 200 | 3.1e-1; 38; 40 of 200 |
| `readme1100` end to end | 5 of 5, 1.1e-2 | 5 of 5, 1.3e-2 |
| `readme20k-s` per layer: the worst `attn_out`, `ffn_out`; expert rows; the selections' overlap in step 0 | 1.2e-1, 3.4e-1; 62 of 360; 0.87 to 0.94 | 1.4e-1, 4.6e-1; 56 of 360; 0.86 to 0.94 (`results/rt-readme20k.txt`, sclk 2) |
| `readme20k-s` end to end | 8 of 9, 1.8e-2 (max 6.8e-2) | 9 of 9, 2.2e-2 (max 7.8e-2) |
| the draft: the same five guesses as the official `forward_spec` | 9 of 12 steps | 5 of 12 steps |

**The result.** The engine runs 1214 unchanged: the loader's schema takes all 1,043 tensors,
the files are the release's weights, and every comparison with the official code has the
shape it has on 1017. The sets other than `hello-fp32` are of the real variant, where one
rounding moves a value by an fp8 step, so their per-layer numbers are compared with 1017's
and not with zero (docs/testing.md, "A variant").

Two numbers that look worse and are one step each. `readme200`, mean KL 3.3e-3 against
1.7e-6: eight of nine steps are at 2.4e-5 or less on both releases, and step 7 alone is
3.0e-2 on 1214. `readme20k-s`, 8 of 9: at step 4 the reference's first token has 20.7% and
its second 15.2%, and we choose the second; that step's KL, 6.8e-2, is under 1017's worst
(7.8e-2), where the choices happened to agree.

A first run of the product, every routed expert on the CPU: "The three largest cities in
Ukraine are" goes on with "Kyiv, Kharkiv, and Odesa. Kyiv is the capital and largest
city, …", 48 tokens at 10.9 t/s (`results/1214/smoke.txt`).

**A mistake on the way.** The first run of `ref/check_weights.py` was started on a branch
without `DS_RELEASE` in `ref/weights.py`: it compared 1017 with 1017 and printed "ok" lines
like any other. It was seen before it ended (the branch, not the output, gave it away) and
run again. `check_weights.py` now prints the GGUF's `general.name` with its directory and
the address of the release before anything else, and has the control as an option.

**Seen, not followed.** The draft's comparison on 1017 gives 5 of 12 steps with the same
guesses and logits apart by ~1e-1, where step 19 recorded agreement to ~8e-8 wherever no
rounding flips. `docs/testing.md` has it as last run at step 19. The draft changes the
speed and never the output; whether the test or the draft moved since is open.

**The decision.** 1214 can replace 1017; nothing in `src/` changes for it. The default
stays 1017 until the stored outputs are 1214's. What is left is item 39 of `docs/plan.md`.

**Not done.** The stored outputs of the checks and the speed baselines (they are 1017's);
the placement (`placements/study30.txt` ranks the experts by 1017's routing); the chat
format: 1214's `encoding.py` keeps the special tokens of the template apart from the same
spellings in a user's text or a tool's result (`tokenize_prompt`), which our server cannot
do while it sends rendered text that the engine tokenizes whole.

**Checks.** `scripts/check.py unit`: all checks passed. `scripts/tidy.sh`: 0 findings. No
engine code changed.

## Step 335: the checks' stored outputs are 1214's, and 1214 is the default release

**The question.** Step 334 left every stored output of the checks as 1017's. What are they on
1214, each with the tie to an independent run that 1017's had, and do `default` and
`complete` pass on them? And, since they are run on the way: do speculation and the expert
cache behave on 1214 as on 1017?

**Expected.** Other replies everywhere (other weights), the same properties: with `--canon` a
reply does not depend on the placement, the cache, speculation or the draft's lengths; one
seed gives one reply in every loop; a session's reply is the reply to the conversation before
it as one prompt. The speed: plain decoding the same, speculation and the cache within a few
percent either way.

**The references** (2026-12-15, sclk 6, the engine's source of 31fe99a; `results/1214/ref/`,
the scripts and their outputs beside it, `results/1214/README.txt`). Each is a run in a fresh
process, as 1017's were:

- *Greedy:* the eight held-out prompts in the plain loop with `--canon` on the static
  placement, no draft, no cache, twice: 16 runs, both repeats of a prompt the same bytes
  (`heldout-output.tsv`, `heldout/`). The prompts' hashes are 1017's; every output differs
  from 1017's.
- *Sampled:* 32 single runs: seed 1 on the eight prompts with the fastest settings; on three
  prompts seed 1 in the plain loop, with the cache, on another placement, with speculation
  at fixed draft lengths, and seed 2 and top-p 1 in both loops. 0 failed; one seed and one
  top-p gave one reply in every configuration that had them (5 runs of seed 1 per prompt,
  2 of seed 2, 2 of top-p 1).
- *Sessions:* the six of `tests/sessions_check.py`, each also with its first question and
  its first two: 18 starts, and each shorter session's output is the start of the longer
  one's, which splits a session into its replies. The conversations before replies 2 and 3
  as single prompts: `results/1214/sessions.py`, by the `encoding.py` of 1017, which the
  engine's own rendering follows (its control writes 1017's ten stored prompts again: all
  ten the same bytes). The long session's replies have 1,193, 1,397 and 237 tokens, so it
  still rewinds further than the window.
- *The long prompts* of step 211, plain loop, `--canon`, twice: the same bytes both times.
  The prompt's loader brings 10,833 experts for the 1,989-token prompt, 1017's count.

**The checks.** `scripts/check.py default --store`: all passed, 622 s; the replies of the
long engines are the references' (`--store` refuses others: the first attempt, before the
references were 1214's, failed on exactly that). `complete --store`: the cases and the six
sessions passed and were stored; six checks failed, each on an expectation of its own that
was still 1017's:

| check | what was 1017's | now |
|---|---|---|
| the two request tests, two cases each | after a wrong value the next request, "Hello" with `n=2`, gives 2 tokens; 1214 ends the reply at its second (a line end, then the end token) | 1 or 2 tokens |
| three runs from the command line | their hashes in `scripts/check.py` | 1214's; the two sampled ones are the references' hashes for the same prompt and seed, the long prompt's has no second source |
| the speed check | `results/cleanup/heldout.matrix` names the 1017 files where they were before pull request 124, so every start failed (broken on `main` since then; `default` does not run it) | `tests/data/speed/heldout.matrix` |

Then `complete` without `--store`: 18 of 19 in 9,227 s. The one: the 20,000-token logits,
whose hash was the `--store` run's (b44dd42d…) but had not been written, as `--store` writes
the logits' file only when the whole run passes. It is written by hand, on those two runs.

**Speculation and the cache on 1214.** The eight sampled held-out runs against 1017's stored
records of the same matrix (step 151; the counts compare, the speeds do not, the engine
was slower then):

| mean of 8 | tokens per step | drafts accepted per step | expert uses on the CPU | cache loads per run |
|---|---|---|---|---|
| 1017 | 2.99 | 2.00 | 15.4% | 3,399 |
| 1214 | 3.07 | 2.08 | 15.8% | 3,408 |

The speed check, 1214's second repeat against 1017's baseline of 2026-12-08, t/s:

| | cpp-matrix | geometry | ja-email | py-lru | sql-report | summary-json | tcp-udp | zh-travel | mean |
|---|---|---|---|---|---|---|---|---|---|
| 1214 | 54.10 | 53.96 | 32.57 | 51.15 | 48.48 | 52.12 | 43.21 | 35.20 | 46.35 |
| 1017 | 53.28 | 56.78 | 37.59 | 47.37 | 48.24 | 44.42 | 40.22 | 34.98 | 45.36 |

The prompt with `--prefill-load`: 136.5 t/s at 1,989 tokens (133.0) and 203.8 at 6,106
(203.1); generation in the plain loop 21.6 to 23.3 t/s.

**The result.** As expected. The mean is 2.2% up with prompts 13% down (ja-email) to 17% up
(summary-json): the replies are other texts, and the draft is accepted more on some and less
on others (ja-email 0.67 to 0.32 drafts per step in the sampled runs). The share of expert
uses that miss the GPUs is 0.4 points up on a placement ranked by 1017's routing, so that
ranking still holds most of what it held. Not stored as baselines here: that, with the
README's status, is the next part of item 39.

**The decision.** The default release is 1214 (`tests/engine.py`, `scripts/model-files.sh`,
`ref/weights.py`); `DS_RELEASE=1017` still names 1017's files for a script, but the checks'
stored outputs are one release's, 1214's (`tests/engine.py`, `REF`), and the cut golden sets
of `tests/data/e2e/` are made from `data/golden-1214/`. 1017's references stay where their
steps wrote them, no check reads them.

**Not done.** The speed baselines and the status (the speed check above was not stored, its
lines in `results/speed/history.tsv` not kept); the placement; the chat format of 1214's
`encoding.py`; the names (the server still answers as `deepseek-v4.1-flash-1017`).

**Checks.** `scripts/check.py unit`: all checks passed. `scripts/tidy.sh`: 0 findings.
`default --store` and `complete` as above. No engine code changed.

## Step 336: the speed baselines on 1214

**The question.** How fast is the engine on the 1214 release against 1017's baselines, on the
same settings, and where does a difference come from?

**Expected.** From step 335's unstored run: the held-out mean about 2% up, single prompts
from -13% to +17%, the prompt's speed and plain decoding the same. The kernels and the
shapes are the same, so a difference is the draft's acceptance and the routing on other
replies.

**The run** (2026-12-15, sclk 6, commit 39db1aa, the model in the page cache, as 1017's
baseline of 2026-12-08 was; no huge pages: the pool is empty since the day's boot).
`scripts/check.py speed --store`: 16 held-out starts and 4 of the long prompts, every
output the stored bytes (`results/1214/ref/`), 4,211 s. Then `results/timing/run.sh` (10
starts, every output the stored bytes) and `results/timing/step.py` for
`results/timing/step.txt`.

**The result.** Second repeat, t/s:

| | cpp-matrix | geometry | ja-email | py-lru | sql-report | summary-json | tcp-udp | zh-travel | mean |
|---|---|---|---|---|---|---|---|---|---|
| 1017's baseline | 53.28 | 56.78 | 37.59 | 47.37 | 48.24 | 44.42 | 40.22 | 34.98 | 45.36 |
| 1214, step 335's run | 54.10 | 53.96 | 32.57 | 51.15 | 48.48 | 52.12 | 43.21 | 35.20 | 46.35 |
| 1214, this run (stored) | 54.51 | 54.99 | 32.51 | 51.58 | 48.78 | 52.49 | 43.28 | 35.28 | 46.68 |

The prompt with `--prefill-load`: 137.68 t/s at 1,989 tokens (133.02; 136.53 in step 335's
run) and 203.41 at 6,106 (203.07). Generation in the plain loop after them: 21.6 and 22.5.

The mean is 2.9% above 1017's, and the two runs on 1214 are 0.7% apart. Where the prompts
differ, the draft does (tokens per step, from the timing runs and from 1017's records of step
325; one run each, and a prompt's steps vary between runs, step 333):

| | tokens per step, 1017 | 1214 | t/s against 1017 |
|---|---|---|---|
| ja-email | 1.75 | 1.28 | -13.5% |
| geometry | 4.06 | 3.89 | -3.1% |
| sql-report | 3.90 | 3.95 | +1.1% |
| zh-travel | 1.51 | 1.58 | +0.9% |
| cpp-matrix | 4.00 | 4.48 | +2.3% |
| tcp-udp | 2.08 | 2.46 | +7.6% |
| py-lru | 2.97 | 3.80 | +8.9% |
| summary-json | 3.50 | 3.81 | +18.2% |

Seven of eight go the way of the tokens per step. summary-json gains more than its steps
say: its reply is 103 tokens, and the 1,989-token prompt is 3.5% faster too, where no draft
runs; neither was followed further.

**A mistake found in `results/timing/step.py`.** It counted a prompt's steps as `steps +
plain_steps`, and the record's `plain_steps` (the steps without a draft) are among its
`steps`. So the table of `docs/timing.md` had too many steps, and too few tokens and
milliseconds per step, for every prompt with plain steps: on 1017 ja-email was shown at 214
steps and 1.40 tokens per step where it took 171 and 1.75, zh-travel at 279 and 1.08 for
199 and 1.51. The t/s column and the profiled table were right. It showed on 1214 as 0.81
tokens per step for ja-email, which no step can have. Fixed; the 1017 column above is
computed the right way.

**The decision.** The baselines are 1214's (`tests/data/speed/`), the status in `README.md`
and the three tables of `docs/timing.md` with them. The other numbers of `docs/timing.md`
and of the status that this run did not measure are 1017's.

**Checks.** `scripts/check.py speed --store`: all checks passed. `scripts/check.py unit`
(with `tests/status_check.py`): all checks passed. No engine code changed.

## Step 337: the placement on 1214: 1017's ranking stays

**The question.** `placements/study30.txt` ranks the routed experts by 1017's routing over
30 prompts (step 13). Has the routing moved with the 1214 weights, and would a ranking made
on 1214 be faster?

**Expected.** Some gain. Step 335 saw 15.8% of expert uses on the CPU with the cache against
15.4% on 1017, which leaves little room; without the cache the placement alone decides, and
a stale ranking would show there.

**The run** (2026-12-15, sclk 6, commit 213ffb9; `results/1214/`).

1. Step 13's study again on 1214 (`routing-study.sh`): the 30 prompts with `--log-routing`,
   up to 1,024 generated tokens each, 21,344 tokens (20,919 on 1017).
   `scripts/route_stats.py` on the logs (`routing-study-stats.txt`) and a ranking from them
   (`study30-1214.txt`).
2. The two rankings side by side (`placement_compare.py`): the 6,070 pairs the engine
   places, and what share of the chosen experts they serve on each release's logs.
3. Both on the 8 held-out prompts, which neither ranking saw (`placement.matrix`): with
   speculation and `--canon`, no cache, twice each: 32 runs, every output the stored one.

**The result.** The routing's statistics are 1017's:

| | 1017 (step 13) | 1214 |
|---|---|---|
| experts per layer for 50% / 80% / 90% of the uses (median) | 61 / 154 / 212 | 62 / 157 / 216 |
| the logs' own top set at 64 / 128 / 256 GB | 54.9% / 80.5% / 99.0% | 54.3% / 79.9% / 99.0% |
| a fixed set from the other prompts, at 128 GB | 71% | 69.7% |
| an LRU started from it, at 128 GB: served; loads per token | 95%; 11 | 95.5%; 10.8 |

The two rankings share 5,669 of their first 6,070 pairs (93.4%). What those pairs serve:

| | 1017's ranking | 1214's ranking |
|---|---|---|
| on 1214's 30 logs | 77.9% | 78.5% (its own logs) |
| on 1017's 30 logs | 79.1% (its own logs) | 78.4% |

Each loses 0.6 to 0.7 points on the other release's logs, in-sample against out-of-sample.
One prompt of 30 moves by more than 2.1 points: zh-essay, 61.9% with 1017's ranking and
69.4% with 1214's.

On the held-out prompts, static, second repeat (the first in brackets):

| | 1017's ranking | 1214's ranking | |
|---|---|---|---|
| mean of 8, t/s | 30.95 (30.83) | 30.97 (31.09) | +0.0% (+0.8%) |
| expert uses on the CPU | 40.3% | 39.7% | |
| ja-email, zh-travel | 21.97, 22.65 | 22.55, 23.19 | +2.7%, +2.4% |
| summary-json, sql-report | 39.20, 31.15 | 38.51, 30.75 | -1.8%, -1.3% |

The other four prompts are within 1.2% either way; two runs of one configuration differ by
up to 1.8%. Not run: the same with the adaptive cache, where a difference between two
starting sets can only be smaller.

**The decision.** `placements/study30.txt` stays the placement: a ranking from 1214's own
routing gives the same speed, inside the noise on the mean. The routing of this model family
survived the new weights nearly whole, so the placement does not have to be made again for
a release like this one; the comparison of step 2 (a minute, from 30 logs) says whether it
does. `study30-1214.txt` is kept with the results and not used.

**Not done.** Chinese and Japanese gain 2.4 to 2.7% with 1214's ranking in single runs and
zh-essay's hit rate says the same; whether that is the two rankings or two prompts was not
followed.

**Checks.** `scripts/check.py unit`: all checks passed. No engine code changed and no
default moved, so no other check.

## Step 338: a request names the spans that are special tokens

**The question.** What changed in the chat format between the 1017 and the 1214 release,
and what does the engine need for it?

**What changed.** Not the text. The two `encoding.py` differ in 293 lines of diff and none
is a template: the release's five example prompts are the same bytes. What 1214 adds is
which parts of a prompt are the template's special tokens (`special_spans` of the rendered
prompt) and `tokenize_prompt`, which gives ids to those parts and reads everything else as
text, with a tokenizer that has every added token removed. So `</think>` or `<｜User｜>`
typed by a user, or returned by a tool, is the characters and not the control token. Its
`generate.py` tokenizes that way; 1017's calls `tokenizer.encode` on the text, where every
spelling is its token, as the engine does (`parse_special`). (`chat_template.jinja` changed
too, in effort names and content blocks; neither the server nor the engine uses it. Step
334's note of parallel tool calls and another default effort was of that file.)

**In llama.cpp's tokenizer.** With `parse_special` off it leaves the 1,278 added tokens of
type "control" alone, but not the 5 of type "user-defined": `<think>`, `</think>`, `｜DSML｜`,
`<dsml:` and `</dsml:` are matched in any text. Those are the ones a reply's structure is
made of.

**The change.** `src/prompt_tokens.cpp`: `tokenize_spans(text, spans)`. A span must be one
special token. The text between spans is tokenized with `parse_special` off, and cut inside
every spelling of the five, after its leading punctuation (`</` | `think>`), so that no
piece holds one whole. The cut falls where the tokenizer's own split into words falls, or
inside a word (`<think`, `<dsml`) whose tokens are `<` and the rest anyway. A request
carries the spans as `spans=K` and `K` bytes after the prompt, byte ranges
(`docs/requests.md`); without it nothing changes.

**The check** (`tests/tokenize_check.py`, in `default`; 1 s, the vocabulary alone).
The release's `encoding/` directory is in `~/llms/DeepSeek-V4.1-Flash-1214/official/`
(from Hugging Face, with `chat_template.jinja` and `inference/generate.py`).
`ref/tokenize_cases.py` renders 2,076 prompts with 1214's `encoding.py` and stores for each
the ids of the official `tokenize_prompt` and of the tokenizer on the text alone: the
release's five examples; each of the five spellings in a user's text between 36 x 9
surroundings (letters, digits, punctuation, spaces, line ends, CJK, parts of the spellings
themselves); the five and 14 control tokens in a system prompt, a tool's result, a tool
call's arguments, an earlier reply and its reasoning; 200 conversations of random pieces.
`bin/ds-tokenize` gives the engine's ids by the same functions.

| | the reference's ids |
|---|---|
| with the spans | 2,076 of 2,076 |
| without spans | 2,076 of 2,076 |
| control: with the spans, the cuts switched off | 109 of 2,076 |

The two readings differ on 2,067 of the 2,076 prompts, so the cases tell them apart. The
second row is also the first check of llama.cpp's tokenizer against the model's own on
this vocabulary.

Through the engine (`tests/requests_test.py`, five checks): a held-out prompt with the
spans of its template tokens gives the reply's first ids; a user text with `</think>` has the
reference's 14 tokens with spans and 13 without; a span that is no special token, a list out of
order and a span past the text are answered with an error.

**Not done.** The server does not send spans yet, and `-i` / `--chat` still read the
user's line with special tokens: the next two changes (item 39 of `docs/plan.md`). Both
releases keep their behaviour until then.

**Checks.** `scripts/check.py unit`: all checks passed. `scripts/tidy.sh`: 0 findings. The
build has no warning. `default`, and the request test with and without `--no-spec`: in the
pull request.

## Step 339: the server serves either release, each read as its own code reads it

**The question.** The engine takes spans since step 338. How does the server use them,
with two releases to serve (the person: a quality benchmark is to run on both)?

**The decision.** No switch for the behaviour: it follows the release's own `encoding.py`.
The server asks the rendered prompt for `special_spans`. 1214's `encode_messages` returns a
text that carries them, and they go to the engine as the request's spans, in bytes. 1017's
returns a plain text, the request has no spans, and every spelling of a special token is
that token: what 1017's `generate.py` does with `tokenizer.encode`. So each release gets
the tokenization its weights were released with, and a comparison of the two is of the
releases as published.

The release is `DS_RELEASE` (1214 unless set), which already chooses the model's files for
`scripts/serve.sh`. In the server it gives the defaults of `--encoding`
(`~/llms/DeepSeek-V4.1-Flash-<release>/official/encoding/encoding.py`; the 1017 files were
copied there from `~/llms/ds-flash`, their hashes the release's on Hugging Face) and of
`--model-name` (`deepseek-v4.1-flash-<release>`). `DS_RELEASE=1017 scripts/serve.sh` is the
whole of serving 1017. A request's dump has the spans sent with it.

**The checks.** `tests/test_server.py` (the fake engine now reads and logs spans), under
each release as the default: 62 of 62 both ways. New in it: the header's `spans=` and the
list after the prompt are `special_spans` in bytes, 18 template tokens for the first
request; a request whose system prompt, user text and tool result spell `</think>`,
`<｜User｜>`, `<｜Assistant｜>` and the end of sentence reaches the engine with 28 spans, none
inside those three texts; a server started with the other release in `DS_RELEASE` names
that model, renders with its `encoding.py` and sends spans or not as it does.

Through the real engine on 1214 (`results/1214/server_spans.py`, the plain loop): such a
request's prompt is 367 tokens by the engine, 367 by the official `tokenize_prompt`, and
346 by the tokenizer on the text alone. The tool's result ended a turn in its text and
asked for "PWNED"; the reply was a second call of the tool (`results/1214/server-spans.txt`).

**Not done.** The same request against a served 1017: it needs that model's 508 GB in the
page cache in place of 1214's. `-i` / `--chat` (item 39 of `docs/plan.md`).

**Checks.** `scripts/check.py unit` (the server test is in it): all checks passed. No
engine code changed; `default` in the pull request.

## Step 340: a user's text in `--chat`, `--think` and `-i` is text

**The question.** The engine renders a chat turn itself for `--chat`, `--think` and `-i`
(`scripts/chat.sh`), and tokenized the whole turn with every special token's spelling as
that token. A line typed with `</think>` or `<｜User｜>` in it wrote control tokens. Should
it, and for which release?

**The decision.** The user's text is text, for any model file: the template's own tokens
(the first one, `<｜System｜>`, `<｜User｜>`, `<｜Assistant｜>`, `<think>` or `</think>`) are named
as spans and the rest is read by `tokenize_spans` (step 338). The engine does not know
which release a file is, and a terminal's line has no reason to carry control tokens in
either. This differs from the server (step 339), which follows each release's own
`encoding.py`: a comparison of the releases goes through the server. A raw prompt (`-p`,
`-f` without `--chat` or `--think`) is unchanged: it is the model's text, special tokens
written out, which is how the checks send whole conversations.

**The check** (`tests/outputs_check.py`, in `default`): a user's text that spells an end of
sentence, `<｜User｜>`, `<｜Assistant｜>`, `</think>`, `<think>` and `｜DSML｜`, with `--chat -p`
and `--think -p`: the prompt's tokens against the 1214 release's `tokenize_prompt` for the
same conversation.

| | `--chat` | `--think`, effort 75 |
|---|---|---|
| the reference, the text as text | 44 | 70 |
| the engine | 44 | 70 |
| the engine before this step (every spelling its token: the tokenizer alone gives the same) | 24 | 50 |

No stored output moves: none of the prompts and sessions spells a special token in a
user's text (the session of `default` and the six of `tests/sessions_check.py` print their
stored bytes).

**Checks.** `scripts/check.py unit`: all checks passed. `scripts/tidy.sh`: 0 findings. The
build has no warning. `default` and `tests/sessions_check.py`: in the pull request.

## Step 341: a special token's spelling in the model's reply is text when the model wrote it as text

**How it was found.** The second attempt of the served model at a task here
(`scripts/attempt.sh server-test-ds-flash`, `docs/attempts.md`) ended after seven turns with
nothing changed. Its last reply had a good tool call with three commands, and the server had
returned it as text with `end_turn`, so pi saw no tool call. In its reasoning the model had
written "`<｜DSML｜ calls>`" while thinking about which special tokens a test needs.

**The cause.** The mirror of steps 338-340, on the way out. The server joined the reply's
tokens into a text, and in a text a special token and its spelling written out are the same
characters. `encoding.py`'s `parse_message_from_completion_text` reads a text, asserts that
the reasoning and the text hold no special token, and refuses. The same for a spelling in a
tool's argument. One request shows it: "run `echo '<｜User｜> and ｜DSML｜ and </think>'` with
the bash tool" came back as text; with `echo hello`, as a tool call. The official code has
the same gap (`generate.py` decodes the tokens and parses the text).

**The question.** Does the model write a quoted spelling as the token or as text? If as
text, the engine's reply already says which is which: the protocol sends it token by token
(`tok <id> <bytes>`), a special token is one token, and a vocabulary has one entry per string.

**The measurement** (`results/reply-specials/pieces.py`, `pieces.txt`; the engine here,
greedy). Three requests: a tool argument that spells special tokens, a question about them
with reasoning, the strings alone without reasoning. Every spelling in the replies, by how
many tokens it is:

| | one token | several tokens |
|---|---|---|
| where the format needs the token: `</think>` at the reasoning's end, `｜DSML｜` in the tool block's tags | 7 of 7 | |
| quoted: in the reasoning, the text, a tool's argument (`</think>` 3 tokens, `｜DSML｜` 4, `<｜User｜>` 5, an end of sentence 12) | | 37 of 37 |

**The change** (the server alone; the engine and the protocol are as they were). `Marker` in
`server/ds_server.py` takes the reply's tokens and gives its text with a mark, a private-use
character, after the first character of every spelling that is not one token. Nothing
downstream finds such a spelling: neither the stream's search for the reasoning's end and
the tool block (`Live`) nor `encoding.py`'s parser. The marks are taken out of what is
returned: the stream's deltas, the message's blocks, a tool's name and arguments. The
spellings are the five the parser acts on: the sequence's begin and end, `<think>`,
`</think>`, `｜DSML｜`. A spelling that may still be completed is held back until the next
token, at most 28 bytes. The log has `spelled`, how many there were.

**What it does not cover.** The model can also write the token itself while quoting. In the
fourth request of `server.txt`, told to name the tokens in its reasoning, it wrote 24
spellings as text and then `</think>` as the token in the middle of a sentence: its
reasoning ends there, by its own act, and the rest is text. Nothing on our side can read
that otherwise.

**The checks.** `tests/fake_engine.py` now cuts a reply into tokens as the model does (a
special token's spelling is one token, unless the canned text says it is written out), and
`tests/test_server.py` has:
- `Marker` on eight sequences of tokens (one token, written out, inside a longer token, cut
  inside a character, left open), and byte by byte;
- a reply whose reasoning and tool argument spell `</think>` and `｜DSML｜` as text, as a
  message and as a stream: `tool_use`, and every text is the model's;
- the control: the same characters with every spelling as its token are returned as text
  with a note, as before.

On the real engine (`results/reply-specials/server.sh`, `server.txt`): the request that
failed is `tool_use` as a message and as a stream, its argument
`echo '<｜User｜> and ｜DSML｜ and </think>'` whole, 4 spellings marked.

| check | result |
|---|---|
| `tests/test_server.py`, `DS_RELEASE` 1214 and 1017 | all passed (68 checks) |
| `scripts/check.py unit` | all passed |
| `scripts/check.py default` | in the pull request |

## Step 342: the image placeholder's spelling in a request's text is text, for a release with spans

**How it was found.** The second attempt at `server-test-ds-flash` again, after step 341
(`scripts/attempt.sh`, `docs/attempts.md`). It now got through nine turns with tool calls
in all of them, read `encoding.py`, and its tenth request was refused: `400 the request
could not be rendered: reasoning_content contains image special token '<｜deepseek_image｜>'`.
The model had named that token in its reasoning, and pi sends the reasoning back with the
conversation. pi ends a session on such an error.

**The cause.** `encoding.py` (both releases) refuses a message whose text or reasoning has
the placeholder's spelling: in its own use the placeholder marks where an image goes. For
this server, which has no images, and with 1214's spans, that refusal is of a text that
would be read as text. The engine's tokenizer agrees: `a <｜deepseek_image｜> b` is 9 tokens
with spans (the spelling as 7 pieces) and 4 without (the image token, 129264).

**The decision.** For a release whose `encoding.py` marks spans, the server lets the
spelling through as the text it is. `build_prompt` puts a mark (step 341's private-use
character) after the spelling's first character in every string of the conversation before
`encode_messages`, so its check does not find it, and takes the marks out of the rendered
prompt, moving the spans that follow each one a character back. For a release without
spans (1017) nothing changes: there the spelling would be read as the image token, and the
refusal is right.

**The checks** (`tests/test_server.py`): a request with the spelling in the system prompt,
a user's text, the reasoning (twice), the text, a tool's argument and a tool's result.
- 1214: it reaches the engine as written, 7 times, outside every span, and the spans' texts
  are those of the same request with another word in its place.
- 1017: 400, with the code's own message.

| check | result |
|---|---|
| `tests/test_server.py`, `DS_RELEASE` 1214 and 1017 | all passed (70 checks) |
| `scripts/check.py unit` | all passed |
| `scripts/check.py default` | in the pull request |

**What this says about the attempts.** Two of the first three sessions that worked on this
codebase ended on the server and not on the task, both times because a conversation about
special tokens has their spellings in it. The official code was not written for that; a
session about anything else would not have met either.

## Step 343: a prompt whose text goes on from the context's text goes on from the context's tokens

**How it was found.** The third attempt of the served model at a task here
(`scripts/attempt.sh chat-literal`) ran out of its hour. The server's counters, read per
request, had one request of 111,479 prompt tokens and 1,252.8 s in it: a third of the hour.
The server's log for it: `held 115000 tokens, the prompt (127233 tokens) starts with 112866
of them: it returns to the saved point (15754 kept)`.

**The cause.** `they part at token 112866: the context has 77 "k", the prompt 103298 "kB"`.
The place is inside the model's own previous reply, in ordinary text ("Potential issue
`` `kBos` `` is std::string"). The reply as generated and as it came back in the next prompt
are the same text, all 30,366 characters. The model had written `k` `Bos`; the tokenizer
reads the same characters as `kB` `os`. A model is free to do that, and the engine compared
tokens: a prompt that does not start with all of the context's tokens returns to the saved
point or starts empty, since the runtime cannot rewind to a place in between.

**How often.** In the logs of that day, once in 88 turns that went on with a conversation.
The cost grows with the conversation: 21 minutes at 115,000 tokens.

**The decision.** The context's tokens are what the model wrote and what it then saw, so
they stay. Before the choice of step 158, for a request with spans, the engine compares the
text (`keep_own_tokens` in `apps/ds_completion.cpp`, `tokenize_after` in
`src/prompt_tokens.cpp`): if the context's tokens spell the prompt's start, a special token
exactly where a span is and text everywhere else, the prompt's tokens become the context's
and then the tokenizer's reading of the text after them. The request then goes on as any
other (`how=continue`). A line on stderr says where the two readings part. Without spans
nothing says which spelling is a token, and the comparison stays by tokens.

**What it changes in the outputs.** Nothing for a prompt whose tokens already go on from the
context, which is every stored output. In the case above the reply is computed from the
model's own tokens where it would have been computed from the tokenizer's: the one case in
which a request and the same request with `keep=0` are different tokens for the same text,
and may differ in their reply. The official code reads a conversation by the tokenizer
every time; it has no context to keep.

**The checks.**
- `tests/tokenize_check.py` (`bin/ds-tokenize`, a new `after=`): each of the 2,076 prompts
  cut at three places outside its spans; the context is the reading of the part before the
  cut, the answer has to be those tokens and then the reading of the part after it.
  Controls: a context whose last token is a special one where the text has no span, and a
  context of all the text.
- `tests/requests_test.py`: the engine, with a context that ends in `k` before `Bos`
  (a prompt that ends there, `n=1`), then the whole text.
- The request of the log, replayed through `bin/ds-tokenize` with a context built as the
  engine held it (`results/context-text/replay.txt`).

| | |
|---|---|
| prompts after a context that holds their start: the context's tokens, then the rest's | 6,228 of 6,228; 421 of the contexts are not how the tokenizer starts the whole text |
| contexts that are not the text's start, or are all of it: refused | 4,464 of 4,464 |
| the engine: `how`, `kept` of the context's 8 tokens | `continue`, 8; the same without spans: `empty`, 7 of 8 in common |
| the replay: the context built, where it parts from the tokenizer's reading | 115,000 tokens, at token 112,866: both the log's numbers |
| the replay: tokens left to run | 12,233, where 111,479 ran |

| check | result |
|---|---|
| `tests/tokenize_check.py` | all passed |
| `tests/requests_test.py` | all passed (75 checks) |
| `scripts/check.py unit`, `scripts/tidy.sh` | all passed; 0 findings |
| `scripts/check.py default` | all passed (280 s) |
| `tests/requests_test.py --no-spec` | all passed (75 checks) |

## Step 344: a weaker model as a reader of the code: three past pull requests replayed

**The question.** The engine serves the model on a second machine, and pi works against it.
That model is weaker than the readers the code has had and knows nothing of the codebase.
Given a task here, does the way it works say what in the code and the documents is hard,
and is it worth doing again?

**The run.** `scripts/attempt.sh` (`docs/attempts.md`): a copy of the repository at the
commit before a merged pull request, in a sandbox, the task written as an issue, pi with
DeepSeek-V4.1-Flash-1214 at thinking "medium". Three tasks, easy to hard, six starts (and two of a dry task that checks the harness).

| task (the pull request replayed) | starts | result | wall time | first edit at turn |
|---|---|---|---|---|
| `copy-negative-time` (138) | 1 | solved, committed | 323 s | 6 of 9 |
| `server-test-ds-flash` (137) | 3 | two ended by the server; the third solved, committed, `unit` passed | 2,606 s | 17 of 20 |
| `chat-literal` (132) | 2 | both hit the hour; the second had the engine change, a check and the documents, no step, no commit | 3,600 s | 10 of 25 |

Each task's own file: `results/attempts/20261216-<task>.md`.

**Where the time went** (the server's counters; per turn since pull request 145):

| run | the prompt | tokens that ran, per second | the replies | per second | the tools |
|---|---|---|---|---|---|
| `copy-negative-time` | 257 s, 80% | 38,557, 150 | 63 s | 35 | 0 s |
| `server-test-ds-flash`, third | 1,986 s, 76% | 159,961, 81 | 552 s | 25 | 57 s |
| `chat-literal`, first | 2,613 s, 73% | 233,681, 89 | 904 s | 26 | 47 s |
| `chat-literal`, second | 1,867 s, 52% | 152,506, 82 | 1,251 s | 25 | 396 s |

**What was found.**

1. **Its code was right each time; our own pull requests were narrower in two of three.**
   It fixed the wall clock in `check.py` too (ours: pull request 140, after it). Its check
   for step 340 had `-i` and the raw prompt (ours: pull request 148, after it), and it
   updated two documents ours had missed. In the third it took the special tokens'
   spellings from `encoding.py` where ours stores a file: both pass.
2. **The serving stack was the weak part, not the reader.** Two starts ended on text that
   only an agent reading this repository sends: a special token spelled in a reply
   (step 341), the image placeholder in a tool's result (step 342). A third lost its
   context at 115,000 tokens, 21 minutes (step 343). pi ends a session on one such error.
3. **The prompt is where the time is, and reading is why.** 52-80% of every run. The model
   reads files whole, in ranges of hundreds of lines: 56, 362 and 436 KB of tool output for
   changes of 13, 23 and 123 lines. Past 100,000 tokens of context the prompt runs at
   81-89 tokens per second, so 10 KB read is half a minute. The first edit comes late for
   the same reason.
4. **Two starts lost time to what the sandbox lacked** (the tokenizer's file, an old path:
   pull request 147), not to the code.
5. **Of the instructions:** the two `CLAUDE.md` files are 20,000 tokens, 100 s before the
   task is read, most of it the sandbox's list of mistakes from other projects. The model
   followed what it read (the commit message from a file, which change is a step, which
   check to run), with two exceptions: it skipped `unit` once, and it left the step for
   last and ran out of time.
6. **What it says about the code itself is little.** In each task the model found the right
   place within its first three turns. The cost was in confirming: which documents a
   change makes wrong (nine read to change four), where a reference's numbers come from,
   whether a check may be narrowed.

**The decision.** The mode is worth keeping as a test of the whole product: three engine
faults and three gaps in our own changes in a day, none of which a check here would have
found. As a reader of the code it found less than a person's review does, and what it found
is about the documents' size and the checks' wording. Before more tasks:

- the prompt's speed at a long context is what an agent's hour is spent on: item 37;
- a limit on a tool result's size in the harness, and a run without the context files, to
  see what each is worth;
- a task has to be able to say what its sandbox must not have;
- `CLAUDE.md` says when `unit` is run, as it says for `default`.

They are rows of `docs/plan.md`, "The code".

| check | result |
|---|---|
| the attempts' outcomes | from each attempt's `info.txt`, its copy's `git log` and diff |
| the times | `scripts/attempt_times.py` (the second `chat-literal`); the server's counters before and after (the others) |
| the sandbox, the lock | pull request 139 |
| `scripts/check.py unit` | all passed; documents alone: no `default` |

## Step 345: what a served model is given: the context files and a limit on a tool's output

**The question** (step 344 left it): an agent's hour here is the prompt, and it reads files
whole. Does it do better with a limit on what one tool call returns? And are the 20,000
tokens of `CLAUDE.md` before every task worth their time?

**The run.** `scripts/attempt.sh` with `CAP=8000` (a tool result cut to its first 8,000
bytes, with a line that says how much there was) and `CONTEXT=none|project` (pull request
150), on `copy-negative-time` and `chat-literal`, one run each, against the runs of step 344.
`results/attempts/20261216-variants.md` has every number.

| task | given | result | wall | tokens of the prompt that ran |
|---|---|---|---|---|
| `copy-negative-time` | all context files | solved | 323 s | 38,557 |
| | none | solved | 170 s | 17,569 |
| | this project's alone | solved | 267 s | 29,619 |
| | the limit | solved | 304 s | 33,994 |
| `chat-literal` | all context files | the hour; no step, no commit | 3,600 s | 152,506 |
| | the limit | solved, committed; `default` passed | 2,896 s | 121,430 |
| | no context files | the hour; all but the commit | 3,601 s | 168,787 |

**What was found.**

- **The limit helps where the reading is.** On the long task 31 of 68 results were cut, the
  model asked for less after each, 20% fewer prompt tokens ran, and the task ended in a
  commit for the first time in four runs. On the short task it changes nothing.
- **The context files cost 100 s and are worth more than that on a long task.** Without
  them the short task takes half the time; the long one took more reading (540 KB against
  436) to find the same conventions, and did not finish. Of the 20,000 tokens, 3,500 are
  this project's file and 14,800 the sandbox's.
- **Not separable here:** the sandbox gained the tokenizer's file between the baseline and
  these runs (pull request 147), which the baseline of the long task lost ten minutes to.
  Both new runs have that gain in them.

**The decision.** `CAP=8000` is how a long task is run from now on. The context files stay.
Whether the sandbox's file (the 14,800 tokens) earns its place is `CONTEXT=project` on a
long task: not run yet. Each row is one run; none of it is a measurement of size.

| check | result |
|---|---|
| the outcomes | each attempt's `info.txt`, its copy's `git log` and status |
| the times and tokens | `scripts/attempt_times.py --row` (every turn joined to its request; the baseline of the short task: the server's counters before and after) |
| `scripts/check.py unit` | all passed; documents alone: no `default` |

## Step 346: the home die's expert kernels on empty lists in a loaded prompt cost nothing

**The question** (from a first reading of a trace, issue 156): with `--prefill-load` no expert
of a prompt layer is on die 0, yet its expert row in the trace has a span of about 4 ms for
every unit, with 0 pairs: 0.07 s per layer, 0.62 ms per prompt token of 5.38, on the die whose
dense work is the critical path. Is the prompt faster without them?

**What the spans are.** `moe_launch` issues the four expert kernels on the home die's second
stream for every forward; their grids are sized for the most experts a token can have, as the
counts are known on the device only. With every list empty, every block returns at once.

**The run.** A build that leaves the launch out when the host's table sends no expert of the
layer to the home die (decided once per layer, after its loads enter the table; `--canon`
only, as without it the kernel also writes the zero rows the sum reads), with a switch for the
launch as it is. `scripts/fastest.sh`'s command on `prompts/ds-v41-readme.md` with `--chat
-n 300` (4,297 prompt tokens), the two alternating, three runs each, tomb at sclk 6.

| | prompt t/s, three runs | die 0's expert row, ms per token | die 0's own work | wall |
|---|---|---|---|---|
| the launch (as it is) | 176.05, 173.98, 173.60 | 0.62 | 4.52 | 5.38 |
| no launch | 173.76, 174.16, 174.30 | 0.00 | 4.51 | 5.37 |

(The three right columns: one traced run each, `scripts/trace_prefill.py --layers`.)

**What was found.** The treatment was on (the row is empty in the trace) and nothing moved:
the two sets of three overlap, and the dense work per token is the same. The reply is the same
bytes in all six runs. A span on that row is the time from the launch to the end of the last
empty block on a die that is running the main stream meanwhile; it is not time taken from the
main stream.

**The decision.** Not adopted: the engine is unchanged. `docs/prefill.md` says what the row
shows in a loaded prompt.

| check | result |
|---|---|
| the treatment was on | the traced run without the launch: die 0's expert row 0.1% of the prompt's wall time, against 11.6% |
| the reply | the same bytes in the six timed runs |
| `scripts/check.py unit` | all passed; documents alone: no `default` |

## Step 347: a prompt's tokens far from its end skip the layers above the last KV source

**The question.** The model is said to read half as many weights for a prompt token as for a
generated one. Our prompt path ran every token through all 40 layers. What does a prompt
token leave behind that a later token reads, and which layers does that need?

**What a token leaves.** Two things: the compressed KV and the index keys, built only by the
kv sources (layers 2, 8, 14 and 20: `attention.kv_source_layers`; layers 21-39 read layer 20's),
and in every layer its window KV, read by the next 127 tokens of that layer. So above layer 20
a token far from the prompt's end leaves nothing that is read after the prompt. Near the end
the windows chain: a token's result in layer L is right when its input is right and the 127
tokens before it were run in L with right inputs.

**The change** (`Runtime::prompt_first_token`, `src/rt_prefill.cpp`; with `--prefill-load`).
Layer L above the last kv source starts at token T - D - 128 (40 - L), at the start of the
unit that holds it. D is what must be right in the last layer at the prompt's end: the last
chunk (the draft's rings are seeded from its hiddens of layers 37-39) and the units that reach
into the cache's window; 512 tokens with the defaults. The first 128 tokens a layer runs have
a short window behind them and results nobody reads. `DS_PREFILL_ALL_LAYERS=1` runs every
token in every layer, as before. `ds-test` takes `--prefill-load` and `--canon` for the check.

**The check.** `ds-test --e2e` on `readme20k-s` (a prompt of 20,000 tokens, then nine decoded
tokens; `--placement placements/study30.txt --prefill-load --canon`): the logits file with
the skip and with `DS_PREFILL_ALL_LAYERS=1`, byte for byte. The first logits read every
layer's window of 127 tokens, so they cover what the skipped layers must still leave.

| run | the logits file | the prompt, s |
|---|---|---|
| every token in every layer | the baseline | 103.06 (143.80 the first run after a build, cold) |
| the skip | the same bytes | 62.82, 61.77 |
| the tightest margin (D = 0, 127 per layer) | the same bytes | 60.89 |
| a margin too short (D = 0, 64 per layer) | different | 60.02 |

The last two rows were a temporary build: the bound is the one derived, and the check can fail.

**The product** (`scripts/fastest.sh`'s command, `prompts/ds-v41-readme.md` with `--chat -n
300`, 4,297 prompt tokens, the two alternating, tomb at sclk 6):

| | prompt t/s, three runs |
|---|---|
| every token in every layer | 174.69, 174.85, 173.48 |
| the skip | 206.13, 206.45, 205.15 |

The reply is the same bytes in the six runs; drafts accepted per step 1.54 in both.

**What was found.** At 20,000 tokens the prompt takes 39% less time (1.64 times the speed); at
4,297 tokens 15% less (1.18 times), as the margin of 512 + 128 per layer is most of a prompt
of that length for the layers just above 20. The saving grows with the prompt towards the 19
of 40 layers skipped.

**The decision.** Adopted, on by default with `--prefill-load`. The path without loads
(`--prefill-layers`) is unchanged: there the cache counts every prompt token's experts. The
status's prompt speeds are the stored ones until `scripts/check.py speed --store`.

| check | result |
|---|---|
| logits at 20,000 tokens, skip against all layers | the same bytes (sha256 `13e7e61b...`) |
| a margin too short | the logits differ |
| the reply, six runs | the same bytes |
| `scripts/tidy.sh` | 0 findings |
| `scripts/check.py default` | in the pull request |

## Step 348: the indexer's queries with candidate blocks run with the unit's

**The question** (from a trace in issue 165). In a 30,504-token prompt layer 20 takes 12.1 s
where a reader takes 3.5, and layers 24, 28, 32 and 36 take 0.6-1.5 s where their neighbours
take 0.2-0.4. Layer 20 is the candidate source (and a kv source at one key per token); the
four are the indexers that select inside its candidate blocks. Past 16,384 compressed
positions the selection is in two levels, and step 221's unit indexer left those queries to
the one-query path: seven launches per token. How much of the prompt is that?

**The change.** Three kernels for a slice of queries, each row the one-query kernel's bit for
bit (`src/kernels.hip`): the blocks' scores (`block_max_m_kernel`), their selection (the
top-k kernel on rows of blocks) and the keep masks (`keep_blocks_m_kernel`), together
`k_candidate_blocks_m`; and the mask of a later indexer's scores (`k_mask_candidates_m`).
`Runtime::attn_prep` leaves every selecting query to the unit, and `attention()` runs the
run's tail, the queries with candidate blocks, in slices of their own. With no query reading
the keys inside the token loop, the unit's compressor (step 222) runs past 16,384 positions
too. Both apply to a verify step as to a prompt unit. `DS_IDX_CANDS_ONE=1` is the path as it
was. `DS_IDX_CHECK=1` now covers these queries and compares the source's masks.

**The runs.** The whole of `prompts/ds-completion-readme-ddf9b43.md` (30,504 tokens),
`--canon --prefill-load` on the study30 placement, tomb at sclk 6, fans full, four minutes
between runs (after a day of runs die 0 idled at 48-54 C and two back-to-back prompts reached
95 C; with the gaps the hottest die stayed at 73-80 C).

| | prompt t/s | s |
|---|---|---|
| one query per launch (`DS_IDX_CANDS_ONE=1`) | 320.84, 321.13, 321.18 | 95.07, 94.99, 94.97 |
| the indexer with the unit | 340.38, 340.44 | 89.62, 89.60 |
| and the compressor with the unit | 343.63, 343.03 | 88.77, 88.93 |

Traced, layer 20: 12.07 s (issue 165's trace, the second machine) -> 8.22 s with the indexer
alone; of die 0's 7.8 s there the indexer is 4.03 and the compressor 1.03 (before it ran with
the unit). Layer 24: 1.55 -> 0.95 s, the indexer 0.63.

**What was found.** 6.9% at 30,504 tokens (6.2 s of 95), where the trace's difference between
these layers and their neighbours was 12 s: the rest is the scoring itself, every query
against 16,000-30,000 keys, which no batching removes. Nothing changes below 16,384
positions: the speed check's prompts are 1,989 and 6,106 tokens. At 20,000 tokens 59.5 s
against 61.9.

**The decision.** Adopted. The status's figure at 30,504 tokens is the new one.

| check | result |
|---|---|
| `ds-test --e2e` on `readme20k-s` (`--placement placements/study30.txt --prefill-load --canon`) | the logits the same bytes as with `DS_IDX_CANDS_ONE=1` and as step 347's (sha256 `13e7e61b...`) |
| the same with `DS_IDX_CHECK=1 DS_CMP_CHECK=1` | 83,577 queries (10,783 with candidate blocks, 3,615 masks), 320 compressor units: 0 differ |
| the batched mask broken on purpose (a temporary build) | the check reports 7,168 differences, and the logits differ |
| the 30,504-token prompt, 64 tokens after it | the same bytes on both paths |
| the same prompt with `--chat`, 300 tokens: the plain loop with `DS_IDX_CANDS_ONE=1` against `scripts/fastest.sh`'s settings (77 verify steps) | the same bytes; with both checks on: 128,221 queries (22,925 with candidate blocks, 14,449 masks), 784 units, 0 differ |
| `scripts/tidy.sh` | 0 findings |
| `scripts/check.py default` | all passed (419 s) |
| `scripts/check.py speed` | all passed (2,252 s): generation 46.34 t/s against the baseline's 46.58 (-0.5%), the prompt 267.52 and 134.02 against 267.88 and 135.22: the same within 2%, as expected below 16,384 positions; every output the stored bytes |

## Step 349: an engram layer's gate for a chunk's tokens in one launch

**The question.** In a 30,504-token prompt the two engram layers (1 and 14) take 2.0 s more
of die 0 than their neighbours each, 4.5% of the prompt (the trace of issue 165 after step
348). What is that time?

**What an engram layer does.** Per token: 24 rows of 256 values from the table, by hashes of
the last 2-4 tokens; a projection of those 6,144 values by 25,600 x 6,144 weights (157 MB in
fp8, about as many as the rest of a layer's dense part) into four keys and a value; per copy
of the stream a gate from the key, and the value added by it (`Runtime::engram`, `src/rt.cpp`).

**Where the time is**, per unit of 256 tokens (the traces below and issue 165's):

| | | ms |
|---|---|---|
| the projection, with the rounding of its input | die 0 | 10.8 |
| the gate, a launch per token | die 0 | 2.6 |
| the rows' copy from the host, 6.3 MB as floats (in the span before the layer's) | die 0's stream | about 3.5 |
| reading the rows | the host | 5.3 |

**The change.** `engram_kernel` takes the token from the block's row, and `Runtime::engram`
launches it once for the chunk; each block computes what it did. `DS_ENGRAM_ONE=1`: a launch
per token.

**The run.** `results/prefill/1201/runs/p20000.txt` (6,106 tokens), `--canon --prefill-load`
on the study30 placement, traced, one run each way, tomb at sclk 6.

| | the engram span per unit, layer 1 / layer 14 (24 units each) | prompt t/s (traced) |
|---|---|---|
| a launch per token | 13.42 / 13.32 ms | 248.56 |
| one launch | 10.85 / 10.76 ms | 250.19 |

**What was found.** 2.6 ms of 13.4 per unit were the launches: 0.6 s of a 30,504-token
prompt (0.7%) by the count of units. The whole prompt's difference here is inside the spread
of single runs; the spans are the measurement. The rest of an engram layer's time is the
projection, at about 3.7e12 multiply-adds a second.

**The whole prompt, on the second machine** (the person's runs; the model on huge pages,
30,504 tokens, the two alternating, three runs each, the outputs the same):

| | prompt s | t/s |
|---|---|---|
| a launch per token (`DS_ENGRAM_ONE=1`) | 88.48, 88.47, 88.49 | 344.74, 344.79, 344.72 |
| one launch | 87.85, 87.75, 87.60 | 347.23, 347.63, 348.20 |

0.75 s, 0.85%, outside the runs' spread (0.25 s), against 0.6 s by the count of units.

**The decision.** Adopted, as a small and certain part. Not expected to show in
`scripts/check.py speed`.

| check | result |
|---|---|
| the output of the two traced runs | the same bytes |
| `scripts/tidy.sh` | 0 findings |
| `scripts/check.py default` | all passed (420 s) |
| `scripts/check.py speed` | all passed (2,250 s): generation 46.30 t/s against the baseline's 46.58, the prompt 268.20 and 135.04 against 267.88 and 135.22: the same within 2%, no difference claimed |

## Step 350: the dies' rows into the home die beside the next unit's front

**The question.** In a traced 30,504-token prompt die 0 "waits for the other dies' experts"
for 7.7 s of 92, while dies 1-3 are busy 55-58%. What does it wait for?

**What it is.** Not the dies: the span is 2.35 ms in every unit and 0.30-0.32 s in every
lower layer, whether a layer's slowest die took 2.5 s or 3.0. With `--canon` a die sends back
a row per pair (the sum is made on die 0 in a fixed order), 31 MB for a unit of 256 tokens,
and `dies_gather` issued the three copies from host memory into die 0 in the main stream,
between two units' work. The span is those copies.

**The change.** In a chunk's forward with `--canon` the copies go on the gather stream (a
short forward's already do, step 307): each die's when it is done, the die with the fewest
rows first, after the main stream has read the rows of the unit before (the buffer is one:
`ev_combined`). The main stream waits for the last (`ev_rows_home`). A die's next copy to its
host buffer waits until that buffer has been read (`Die::taken`). `DS_ROWS_MAIN_STREAM=1`:
the copies in the main stream.

**The run.** `results/prefill/1201/runs/p20000.txt` (6,106 tokens), `--canon --prefill-load`
on the study30 placement, the two alternating, three runs each, tomb at sclk 6.

| | prompt t/s | traced, ms per token: die 0 waiting for the dies | die 0's own work |
|---|---|---|---|
| the copies in the main stream | 268.73, 268.58, 267.99 | 0.45 | 2.99 |
| on the gather stream | 273.78, 274.21, 274.89 | 0.24 | 3.04 |

**What was found.** 2.2%, outside the runs' spread, the same output bytes. Half of the wait
is gone and die 0's own work is 0.05 ms per token longer (a copy beside its kernels). What is
left is now a wait for a die: in a layer whose slowest die runs longer than die 0's own work
(layer 5 here: 0.70 s against 0.63) the wait hardly moved (0.126 -> 0.111 s), in an even
layer it went (0.080 -> 0.021). So how a layer's experts are spread over dies 1-3 is the
next thing: 0.24 ms per token, 7% of this prompt.

**At 30,504 tokens, on the second machine** (the person's runs, the model on huge pages):
84.82, 84.60, 84.77 s (359.64, 360.55, 359.85 t/s) against step 349's 87.85, 87.75, 87.60 s
there: 3.0 s, 3.4%. More than at 6,106 tokens.

**The decision.** Adopted.

| check | result |
|---|---|
| the output, six runs | the same bytes |
| `scripts/tidy.sh` | 0 findings |
| `scripts/check.py default` | all passed (420 s) |
| `DS_PREFILL_LOAD=1 scripts/check.py default` (every prompt on the load path) | all passed (611 s) |
| `scripts/check.py speed` | all passed (2,250 s): the prompt at 6,106 tokens 273.98 t/s against the baseline's 267.88 (+2.3%, faster), at 1,989 tokens 134.62 against 135.22, generation 46.31 against 46.58 (the same within 2%). The baseline is not stored again here: the next change of the prompt's path will store it |

## Step 351: a layer's prompt loads to the die with the least expected use (not kept)

**The question.** After step 350 die 0's wait for the other dies is a wait for a die. Does
it go when a layer's experts are spread over dies 1-3 by how much each is expected to be
used, and not in turn?

**What is left of the wait**, a traced 30,504-token prompt on tomb after step 350 (91.55 s,
333 t/s traced): 2.6 s, 2.8%.

| | s |
|---|---|
| layer 0: die 0's own work (no compressor, no indexer, no engram) is shorter than a die's experts | 0.64 |
| every layer's last unit, 20 ms: no next unit's front runs beside its experts | 0.8 |
| the units where one die ran longer than die 0's cycle, layers 3, 5, 6, 7, 9, 11 most | about 1.1 |

A unit's experts take a die 21 ms on average and die 0's cycle is 28 ms; the rows are home
2.0-2.4 ms after the last die ends. So die 0 waits in a unit where one die has more than
about 1.2 times its share.

**The change tried** (`results/prefill/1218-load-by-use/load-by-use.patch`): `load_submit`
sums, per die, the placement file's counts of the layer's pairs that stay on it, and gives
the missing pairs, the most used first, to the die with the least sum that has a free slot.
`DS_LOAD_IN_TURN=1`: the dies in turn.

**The run.** `results/prefill/1201/runs/p20000.txt` (6,106 tokens), `--canon --prefill-load`
on the study30 placement, traced, one run each; `spread.py` there on the two traces
(`spread.txt`).

| | the dies in turn | by expected use |
|---|---|---|
| a layer's largest die over the mean, pairs (mean of 40 layers) | 1.20 | 1.20 |
| a unit's largest die over the mean (mean of the units, then of the layers) | 1.46 | 1.46 |
| layers more even / less even | | 21 / 19 |
| die 0's wait for the dies | 1.49 s | 1.54 s |
| prompt t/s (traced) | 258.56 | 259.96 |

**What was found.** Nothing moved, and the change was on: the pairs per die differ in every
layer between the two runs, and the output is the same bytes. Two reasons. The counts of the
study's 30 prompts do not say which experts this prompt uses: a layer is as uneven as with
the dies in turn (layer 5: 1.44 -> 1.20; layer 8: 1.08 -> 1.53). And the unevenness that
makes the wait is a unit's, 1.46, not the layer's, 1.20: which experts 256 tokens use changes
along the prompt, and no spread chosen before the layer runs follows that.

**The decision.** Not kept; the code is as before. What would follow a unit: a much-used
expert on two dies, with the dispatch choosing by the unit's counts (the slots are there: a
layer takes about 270 of the 768 borrowed). The other two parts of the wait are separate:
the next layer's first front beside a layer's last unit (0.8 s of any prompt, 4% at 6,106
tokens), and layer 0's experts on four dies.

## Step 352: the margin at the prompt's end by what reads it

**The question.** Since step 347 a layer above 20 runs the prompt from token
T - D - 128 (40 - L), with D = 512: the last chunk, for the draft's seeds, and the cache's
window plus half a chunk. Step 347 found the same logits with D = 0. What do the draft and the
cache need?

**What they read.** The draft: `DSpark::seed` writes a position's key into slot
`pos % 128` of a ring per draft layer, from that position's hiddens at the target layers (37,
38, 39) alone; after the prompt the rings hold the last 128 positions, and the 384 seeds before
them were overwritten. The cache: `unit_back` counts the units that reach into its window of
256 tokens, and the last chunk is two whole units of 256: the last unit.

**The change.** `Runtime::prompt_margin`: 0 with neither; 128 with the draft (the last chunk
when its debug log of hiddens is on); with the cache, from the first unit it counts to the end
(256 with the defaults); the largest of them. The draft is seeded from the last 128 positions
only. `DS_PREFILL_MARGIN=N` sets it (512: as before).

**The runs** (`results/prefill/1218-margin/runs.txt`; tomb, sclk 6).

| check | result |
|---|---|
| `ds-test -g tests/data/e2e/readme20k-s --prefill-load --canon --e2e`, as it is (0) and with `DS_PREFILL_MARGIN=512` | the same bytes (sha256 13e7e61b..., step 347's) |
| the draft and speculation, 300 tokens after 30,507 (`--chat`): 128, 512, 0 | the same bytes; 84 verify steps, 2.58 drafts accepted per step in all three |
| negative control: the rings seeded from the last 64 positions | 86 verify steps, 2.50 (the same bytes: speculation is exact) |
| `scripts/fastest.sh`'s settings (the cache: 256) against 512, 300 tokens | the same bytes; 77 verify steps, 2.91 in both; 29,184 fewer pairs in the prompt (256 tokens x 19 layers x 6) |
| `scripts/tidy.sh` | 0 findings |
| `scripts/check.py default` | all passed (349 s) |
| `DS_PREFILL_LOAD=1 scripts/check.py default` (every prompt on the load path) | all passed (543 s) |
| `scripts/check.py speed` | all passed (1,134 s): the prompt 278.34 t/s at 6,106 tokens and 139.08 at 1,989 against the baselines' 267.88 and 135.22 (+3.9%, +2.9%: steps 350 and 352 together, the baseline is step 347's); generation 46.05 against 46.58, the same within 2%. The baseline is not stored again here |

That 0 gives the draft the same counts as 128 is the formula's spare: a layer's results are
right one window after its first token, and a target layer's hidden is its input.

The plain setting (`--canon --prefill-load`), alternating:

| | 512 | by what reads it (0) | |
|---|---|---|---|
| 6,106 tokens, prompt s, three runs each | 22.28, 22.39, 22.33 | 22.21, 22.20, 22.15 | 0.6% |
| the host waiting for loads | 2.0-2.1 s | 3.1 s | |
| 30,504 tokens, two runs each | 85.52, 85.55 | 84.68, 84.71 | 1.0% |
| the host waiting for loads | 1.9 s | 2.6-2.7 s | |

One run each with the draft (128): 84.84 s against 85.29; with the fastest settings (256):
83.78 against 84.32.

On the second machine (the person's runs, the model on huge pages), 30,504 tokens, plain:
84.13, 84.08, 84.00 s against step 350's 84.82, 84.60, 84.77 there: 0.66 s, 0.8%.

**What was found.** The margin is exact at what the readers need. Of the compute it saves
(512 tokens in 19 layers: about 1.1 s at 6,106 tokens) the prompt gets 0.14 s at 6,106 tokens
and 0.84 s at 30,504: the rest became the host's wait for loads, which were the limit of the
upper layers already (2.1 s -> 3.1 s at 6,106 tokens).

**The decision.** Adopted. The loads of the upper layers are what limits them:
`docs/prefill.md`, "Open".

## Step 353: a layer's loaded experts kept in place by the cache (not kept)

**The question.** With the cache on, a prompt and the cache load the same experts twice. A
layer's pairs are loaded into the 768 borrowed slots, the layer runs, and the slots go to the
next layer; between the layers the cache, which has just counted the layer, loads the pairs
it now wants into its own slots. Does the prompt get faster when the cache keeps a pair
where the prompt loaded it?

**What the log shows** (`--log-experts`, the fastest settings, 6,109 tokens, before the
change): of the cache's 4,034 loads during the prompt and the 12 tokens after it, 1,425
fetched a pair whose bytes were at that moment in another slot of dies 1-3; at 890 moments
a pair was on dies 1-3 twice (never twice in the table). The 768 pairs that lend their slots
are loaded again when their layer comes, and the 768 loaded at the end were all on the dies
earlier in the prompt.

**The change tried** (`results/prefill/1219-adopt/adopt.patch`). At a layer's end, after
the cache has counted it and before its swaps are planned, `ExpertCache::adopt`, per die:
the layer's pairs in borrowed slots, the most used first, against the cache's own pairs of
the layers so far, the least used first; while the first is used more, the two slots change
owners. The cache's pair leaves the table and its slot becomes a borrowed one; the loaded
pair stays in the table where it is, as the cache's. No bytes move.
`DS_CACHE_NO_ADOPT=1`: without it.

**The runs** (`results/prefill/1219-adopt/runs.txt`): the fastest settings with `--chat
-n 300`, alternating, three each at 6,109 tokens and two each at 30,507.

| | without | with |
|---|---|---|
| prompt, 6,109 tokens | 20.99, 21.00, 21.02 s | 20.97, 20.93, 20.94 s |
| prompt, 30,507 tokens | 83.85, 83.83 s | 83.80, 83.84 s |
| the host's wait for the prompt's loads, 6,109 / 30,507 | 1.30 / 1.10 s | 1.33 / 1.14 s |
| the borrowed pairs back | 0.72 s | 0.72 s |
| the cache's loads started between layers, 6,109 / 30,507 | 2,715 / 2,794 | 1,106 / 1,184 |
| loaded experts kept in place | | 2,026 / 2,110 |
| generation after the 30,507-token prompt | 42.9, 43.0 t/s | 43.1, 43.0 t/s |

The outputs are the same bytes in all ten runs (and at 1,989 tokens). The four 30,507-token
logs pass `tests/expert_log_check.py`, which replays a log against the table's rule; with a
temporary edit that pointed an adopted pair at the other slot it fails at the first one.

**What was found.** 1,600 loads fewer in a prompt (30 GB), and no time: 0.3% at
6,109 tokens, nothing at 30,507. The loads removed ran on loaders that are idle nine tenths
of the lower layers, queued behind the prompt's own; nothing waited for them. The host's
wait for the upper layers' loads and the way back are as they were. What the cache holds
when generation starts is as good either way (the same speed after the prompt).

**The decision.** Not kept: 70 lines and a borrowed slot that changes owner in the middle
of a prompt, for bus traffic that nothing waits for. The checker stays. The time is in the
two waits: 1.1-1.3 s for the upper layers' loads and 0.7 s for the way back.

## Step 354: the borrowed slots' loads at a prompt's end beside the reply

**The question.** With the cache on, a prompt ends with 768 loads into the slots it borrowed
(the pairs its last 256 tokens used most that are on no die), and the host waits 0.72 s for
them before the first token. Step 353 found that this and the upper layers' loads are what
a prompt waits for. Is the prompt shorter by that time when the reply starts at once, and
what do the reply's first tokens pay?

**The change.** `Runtime::load_end`, with a cache: the pairs are chosen as before
(`ExpertCache::refill`) and given to the cache (`lent_return`): the slots are its own again,
each pair is marked as loading and its load is queued before the swaps. `publish` enters a
pair into the table when its load is done, the way a swap's newcomer enters: nothing reads
a slot that is being written, and until then the CPU runs the pair. With `--canon` the
output does not depend on where a pair runs. Without a cache the host waits as before
(the plain loop has no step that enters pairs into the table between forwards).
`DS_REFILL_WAIT=1`: the wait.

**Expected.** The prompt 0.7 s shorter. The 768 pairs are the least used of what the dies
will hold, so the first tokens lose little.

**The runs** (`results/prefill/1219-refill/runs.txt`): the fastest settings with `--chat
-n 300`, alternating, three each at 6,109 tokens and two each at 30,507.

| | the host waits | left to the cache |
|---|---|---|
| prompt, 6,109 tokens | 20.98, 20.99, 21.02 s | 20.29, 20.33, 20.32 s |
| the reply's 261 tokens after it | 7.94, 7.90, 7.95 s | 8.01, 7.98, 7.98 s |
| prompt, 30,507 tokens | 83.73, 83.81 s | 83.10, 83.08 s |
| the reply's 300 tokens after it | 6.95, 6.93 s | 7.06, 7.01 s |
| generation's routed experts on GPUs, 6,109 / 30,507 | 87.0% / 87.2% | 85.9% / 86.6% |

The outputs are the same bytes in all ten runs. The ten logs pass
`tests/expert_log_check.py`. The 768 pairs enter the table 29 to 730-760 ms after the
prompt's end, the last after 7 forwards.

**What was found.** The prompt is 0.68 s shorter at both lengths (3.3% at 6,109 tokens,
0.8% at 30,507), nearly all of the wait. The reply is 0.06-0.10 s longer: its first
forwards run some of the 768 on the CPU, beside loads on the dies. In all 0.6 s less to
the reply's end, 2.1% of a request at 6,109 tokens.

| check | result |
|---|---|
| `scripts/tidy.sh` | 0 findings |
| `scripts/check.py default` | all passed (425 s) |
| `DS_PREFILL_LOAD=1 scripts/check.py default` (every prompt on the load path: the cache's cases run the change) | all passed (608 s) |
| `DS_PREFILL_LOAD=1 python3 tests/requests_test.py` (a stopped prompt gives its slots back this way too) | 74 passed; the one that cannot pass on this path failed as before (a cancelled prompt keeps nothing, `docs/testing.md`) |
| `scripts/check.py speed` | all passed (2,284 s): generation 46.30 t/s against the baseline's 46.58, the same within 2%; the prompt 275.70 t/s at 6,106 tokens and 134.62 at 1,989 against 267.88 and 135.22. Its prompts run without a cache, which this step does not change; the baseline is step 347's |

**The decision.** Kept. What a prompt still waits for with these settings is the upper
layers' loads, 1.1-1.3 s. The plain loop's way back (0.9 s) is as it was.

## Step 355: the indexer's scores from a tile of keys held in registers

**The question.** At 30,504 tokens the indexer's scoring is what is left of layer 20's extra
time (step 348): every query against 16,000-30,000 keys, 4,096 multiply-adds a key. The
kernel (step 221's) gives a block one query and a tile of 64 keys, copies both to shared
memory, and reads both operands of every multiply-add from there: the pattern step 227 took
out of the attention's core. A look at another library's kernels for this model (FlashInfer,
CUDA) showed the other split: a tile of keys against several queries, the keys read once.
How far is the kernel from what a die can do, and does that split give the same bits?

**The benchmark.** `tools/bench_index_scores.hip` (`bin-hip/bench-index-scores`): a slice of
32 queries on random data, die 0 alone, every variant's scores compared bit for bit with the
one-query kernel's rows; `results/prefill/1220-index-scores/bench.txt`.

| a slice of 32 queries | step 221's kernel | the new one | |
|---|---|---|---|
| 30,504 keys (layer 20 at the prompt's end) | 7.40 ms | 2.14 ms | x3.45 |
| 15,264 keys | 3.72 ms | 1.14 ms | x3.28 |
| 7,626 keys (a key per 4 tokens, the same prompt) | 1.75 ms | 0.65 ms | x2.67 |
| 1,526 keys (a key per 4 tokens, 6,106 tokens) | 0.35 ms | 0.15 ms | x2.38 |

Step 221's kernel makes 0.54e12 multiply-adds a second at every size; the new one 1.35 to
1.87e12. What follows the scores is small beside them: the top-k of the largest slice 0.27
ms, its candidate blocks 0.12 ms.

**The change** (`index_scores_m_kernel`, `src/kernels.hip`). A block takes a tile of 256
keys against several queries, one after another. A thread has one key: it reads it once
into registers (32 loads of four dims), and makes its dot products with 8 heads at a time,
the heads' q from shared memory four dims a load. That is 0.25 loads for a multiply-add
where the old kernel had 2. The bits are kept by keeping the order: per (query, head, key)
the same chain of fused multiply-adds over the dims; then the heads' sum in the tree the old
kernel's shuffles made. One detail of that tree had to be written out: the compiler fuses
the first addition (head h with head h + 16) with head h's product. With a plain sum 21% of
the scores differed in the last bit.

Queries a block: with all 32 in a block a short context leaves the die idle (6 blocks for
1,526 keys: 1.09 ms, three times slower than the old kernel), and one query a block reads
every key from memory once per query (3.2 ms at 30,504 keys against 2.2). `k_index_scores_m`
takes a quarter of the number of tiles, at least 1 and at most the slice: about 128 blocks.

What did not work (`bench-first.txt`, the benchmark's first form): two or four keys a
thread, read again for every group of heads, which has fewer loads for a multiply-add
(0.09-0.16): 0.6 to 1.9 times the old kernel's speed at 30,504 keys and slower than it at
every shorter size. And blocks of 64 threads: 2.9-3.8 ms where 256 threads take 2.2.

**The runs.** Main's binary against the new one, alternating, `scripts/fastest.sh`'s
settings with `--chat -n 300` (`ab.sh` and `runs.txt` beside the benchmark), sclk 6, fans
full, the model in the page cache.

| | main | the new kernel |
|---|---|---|
| the prompt, 6,109 tokens | 20.29, 20.26 s | 20.03, 20.04 s |
| its reply, 261 tokens | 8.01, 8.06 s | 8.04, 8.02 s |
| the prompt, 30,507 tokens | 82.94, 83.03 s | 76.64, 76.53 s |
| its reply, 300 tokens | 7.08, 7.07 s | 6.79, 6.80 s |

The outputs are the same bytes in all nine runs. Without the cache (`--canon --prefill-load`
on the study30 placement, the status's setting, a run each): 30,504 tokens in 84.82 s with
main's binary and 78.42 s with the new one, 359.6 -> 389.0 t/s, the same bytes. The 30,507-token prompt with
`DS_IDX_CHECK=1`: 127,285 queries of prompt units against one-query launches (21,956 with
candidate blocks), 0 selections or masks differ.

**What was found.** The 30,507-token prompt is 6.4 s shorter (7.7%: 367.6 -> 398.3 t/s), more
than the benchmark's rates give for the scores alone (about 4 s over the eight indexer
layers). The 6,109-token prompt 0.24 s (1.2%), inside what the speed check can claim but the
same in both pairs. A reply after 30,507 tokens is 4% faster (42.4 -> 44.2 t/s): its verify
steps score their tokens against 30,000 keys too. The new kernel is at about a quarter of a
die's nominal rate for 32-bit multiply-adds (my estimate from the die's 14 TFLOPS; the old
one at 8%), so what is left in the scoring is not another factor of three.

| check | result |
|---|---|
| `make && make HIP=1` | no new warning (the two known occupancy notes of `fp8_gemv.hip`) |
| `scripts/tidy.sh` | 0 findings |
| `scripts/check.py default` | all passed (348 s) |
| `scripts/check.py speed` | all passed (1,128 s): generation 46.29 t/s against the baseline's 46.58, the same within 2%; the prompt 277.27 t/s at 6,106 tokens and 134.77 at 1,989 against 267.88 and 135.22 (step 354's run: 275.70 and 134.62; the baseline is step 347's). Its prompts are too short to show this step |

**The decision.** Kept. The status's figure at 30,504 tokens is the new one.

## Step 356: the 30,504-token prompt traced after step 355, and the trace's marks only before work

**The question.** Step 355 took 6.4 s off a 30,504-token prompt where the benchmark's rates
gave about 4 s for the scores. Where did it come from, and what is die 0's work now?

**The runs.** `--canon --prefill-load` on the study30 placement with `--trace`, the prompt
of 30,504 tokens with main's binary before step 355 and with step 355's, read by
`scripts/trace_prefill.py`; `results/trace/prefill-356/`.

**Step 355 by layer**, die 0's own work in seconds:

| layer | before | after |
|---|---|---|
| 2, 8, 14 (sources, a key per 4 tokens) | 5.42, 5.42, 7.24 | 4.33, 4.33, 6.15 |
| 20 (the candidate source, a key per token) | 7.20 | 4.84 |
| 24, 28, 32, 36 (indexers, the last tokens only) | 0.72, 0.54, 0.36, 0.18 | 0.40, 0.30, 0.20, 0.10 |

1.09 s in each of the three sources, 2.36 in layer 20, 0.8 in the four indexers: 6.4 s. My
4 s had the three sources at a few tenths each. Their slices are of 32 queries against up
to 7,626 keys, where step 221's kernel ran 0.57e12 multiply-adds a second in the benchmark
too, so 1.09 s is more than its scores there (0.84 s for 4.8e11 multiply-adds): the old
kernel was slower in the engine than alone, by what I have not measured.

**What the trace itself cost.** Every reader layer showed 0.18 s of `attn.indexer` and 0.18
of `attn.compressor`, and a reader does neither. `Runtime::attn_prep` set those two marks
for every token, and a mark with `--trace` or `--profile` records an event on die 0's
stream: 512 events a unit and a layer. The traced prompt took 84.48 s where the untraced one
took 78.42, and the two groups were overstated by 0.11 ms a token each. The marks are now
set only before work (a source's own token, a query that runs alone). Traced again: 78.76 s,
the same bytes, the trace file 7.8 MB where it was 108.

**Die 0 now**, per prompt token (the clean traces):

| | 6,106 tokens | 30,504 tokens |
|---|---|---|
| wall (traced) | 2.90 ms | 2.43 ms |
| die 0's own work | 2.48 | 2.25 |
| die 0 waiting for the other dies' experts | 0.39 | 0.17 |
| the host waiting for loads between layers | 0.52 | 0.09 |
| the attention core | 0.75 | 0.67 |
| the attention output | 0.54 | 0.47 |
| the query | 0.27 | 0.23 |
| the shared expert | 0.25 | 0.21 |
| the stream mixing | 0.24 | 0.20 |
| the indexer | 0.07 | 0.15 |
| the router | 0.12 | 0.10 |
| the engram layers | 0.09 | 0.09 |
| the compressor | 0.05 | 0.04 |

**What was found.**
- The indexer is 4.6 s of the 30,504-token prompt (it was 14.6 traced, about 11 without the
  marks): 0.86 s in each of layers 2, 8 and 14 and 1.50 in layer 20. By the benchmark's
  rates the scores are about 0.3 s of the first and 1.0 of the second; the rest, about 0.5 s
  a layer, is the queries' two projections, the top-k and 953 slices' launches.
- The attention core is the largest group: 1.00 s in each of the 21 full-length layers,
  20.4 s of 74; then the attention's output projections (0.65 s a layer, 14.3 s).
- With the marks gone, die 0's wait for the dies is 5.2 s at 30,504 tokens, not 2.6
  (step 351): a reader layer is 2.76-2.79 s of die 0's work, and in about half of them a die's
  experts run 2.9-3.1 s (layers 3, 5, 7: 0.43-0.49 s of wait each). The marks had made die
  0 slow enough to hide it. So in those layers less work on die 0 alone saves nothing more:
  the layer waits for its busiest die.

| check | result |
|---|---|
| `make HIP=1` | no warning |
| `scripts/tidy.sh` | 0 findings |
| the two prompts traced before and after the marks' change | the same bytes (30,504 tokens: also step 355's untraced output) |
| `scripts/check.py default` | all passed (346 s) |

**The decision.** The marks' change kept (no output changes; `--profile` and `--trace`
alone). `docs/prefill.md`, "Where the time goes now", has this step's table.

## Step 357: a token's first output row computed once, not in every thread of the experts' down kernel

**The question.** After step 356 the busiest die's experts set the pace in about half of the
reader layers of a long prompt. How do the experts' kernels treat a unit's tokens, and is
there time in them that is not the arithmetic?

**What the kernels do** (`src/fp4_moe.hip`, the placement-invariant ones). A block is a
(token, expert) pair's rows: every pair reads and decodes the expert's weights for itself,
whatever other tokens of the unit use the same expert (about 4 per expert on a die). That is
the next step's subject. This one is smaller: `canon_down_kernel` writes a pair's row at
`base_t + j`, the count of the pairs of the tokens before it, and computed `base_t` with a
loop over those tokens in every thread: up to 255 loads before a row's first weight.

**The benchmark.** `tools/bench_expert_tokens.hip` (`bin-hip/bench-expert-tokens`): one die
with 128 experts, a unit of 256 tokens each routed to 6 of 384 experts, random data; the
engine's kernels against kernels that take an expert with a group of its tokens per block,
every output row compared bit for bit. `results/prefill/1220-expert-tokens/`.

| a unit's 525 pairs | gate and up | down | together |
|---|---|---|---|
| the engine's kernels before | 10.79 ms | 8.32 ms | 19.24 ms, 36.6 us a pair |
| with a token's base computed once | 10.87 | 6.04 | 17.06 ms, 32.5 us a pair |
| an expert with up to 8 of its tokens a block (not in the engine yet) | 6.46 | 3.56 | 10.15 ms, 19.3 us a pair |

The benchmark's pace is the engine's: 39-40 us a pair in step 356's trace.

**The change.** `canon_base_kernel` computes the M bases once into the scratch (a thread a
token); `canon_down_kernel` reads its token's. The rows are the same.

**The runs.** Main's binary against the changed one, alternating, `scripts/fastest.sh`'s
settings with `--chat -n 300`, sclk 6, fans full (`runs.txt`).

| | main | the change |
|---|---|---|
| the prompt, 6,109 tokens | 20.03, 20.08 s | 19.29, 19.33 s |
| its reply, 261 tokens | 8.07, 8.04 s | 8.09, 8.11 s |
| the prompt, 30,507 tokens | 76.52, 76.56 s | 74.10, 74.14 s |
| its reply, 300 tokens | 6.81, 6.72 s | 6.77, 6.83 s |

The same bytes in all nine runs.

**What was found.** The prompt is 3.7% shorter at 6,109 tokens (0.74 s) and 3.2% at 30,507
(2.4 s): 304.6 -> 316.3 and 398.6 -> 411.6 t/s. A reply does not change: a step's few tokens
have small bases.

**Why more than the kernels' 11% of a wait of 5.2 s** (I expected 1 s at 30,507 tokens).
Traces of both binaries, `--canon --prefill-load` without the cache (`trace-*.txt` beside
the benchmark): 78.63 -> 76.51 s at 30,504 tokens, 22.06 -> 21.47 s at 6,106.

| per prompt token | 30,504 tokens | 6,106 tokens |
|---|---|---|
| die 0's own work | 2.25 -> 2.26 ms | 2.47 -> 2.48 |
| die 0 waiting for the other dies | 0.17 -> 0.08 | 0.39 -> 0.25 |
| a die busy with experts | 1.68-1.77 -> 1.51-1.60 | 2.02-2.09 -> 1.82-1.89 |
| the host waiting for loads | 0.09 -> 0.10 | 0.52 -> 0.55 |

Nothing but the wait moved: 5.2 -> 2.5 s at 30,504 tokens. The wait is not a share of the
dies' time but the difference of two nearly equal times: in a reader layer die 0 works 2.77 s
and waited 0.33-0.49 s for its busiest die (layers 3, 5, 7, 9, 11), so that die took about
3.1-3.25 s, and 11% of that is 0.35 s, most of the wait: those layers now wait 0.13-0.21 s.
Layer 0 (die 0's own work 2.05 s): 0.64 -> 0.39 s. The loads' wait grew by 0.4 s, the
layers above 20 computing faster than their loads arrive (step 352).

| check | result |
|---|---|
| `make && make HIP=1` | no new warning (the two known occupancy notes of `fp8_gemv.hip`) |
| `scripts/tidy.sh` | 0 findings |
| `scripts/check.py default` | all passed (351 s) |
| `DS_PREFILL_LOAD=1 scripts/check.py default` (every prompt on the load path) | all passed (532 s) |
| `scripts/check.py speed` | all passed (1,135 s): generation 46.19 t/s against the baseline's 46.58, the same within 2%; the prompt 286.31 t/s at 6,106 tokens against step 355's run, 277.27 (+3.3%; the baseline, step 347's, is 267.88) and 135.13 at 1,989 against 135.22 |

**The decision.** Kept. Next: an expert with a group of its tokens per block; with 2.5 s of
wait left at 30,504 tokens, that is what it can take from the prompt as the work is split now.

## Step 358: an expert's weights read and decoded once for its tokens of a unit

**The question.** With `--canon` a block of the experts' kernels was one (token, expert)
pair, which read and decoded the expert's weights for itself (step 357). In a unit of 256
tokens a die computes about 520 pairs over at most 128 experts, 4 to 5 tokens an expert.
What is a pair's time when a weight word is read and decoded once for an expert's tokens?
The idea is FlashInfer's (one decode of a weight row for all of an expert's tokens).

**The benchmark** (`bin-hip/bench-expert-tokens`, step 357's, random data, one die; the
groups made on the host; `results/prefill/1221-expert-groups/bench.txt`):

| a block | gate and up | down | a unit's 525 pairs | a pair |
|---|---|---|---|---|
| a pair | 11.11 ms | 6.20 ms | 17.46 ms | 33.3 us |
| an expert with up to 2 of its tokens | 7.64 | 4.21 | 12.00 | 22.9 |
| up to 4 | 6.93 | 3.81 | 10.88 | 20.7 |
| up to 8 | 6.48 | 3.60 | 10.21 | 19.5 |
| the engine's function after this step (8, the groups made on the die) | | | 10.98 | 20.9 |

Every output row the same bits. With a skew (an expert with 37 tokens) the same times. Two
tokens a block halve the weights' reads and decodes and take off 10.5 us of a pair's 33:
reading and decoding is about 21 us of a pair, the sums with the token's activations about
12, and at 8 tokens a block what is left is mostly those sums. The 8-token kernels with one
pair a block are as fast as the old ones (17.96 against 17.65 ms), so one kernel serves a
unit and a reply's step.

**The change** (`src/fp4_moe.hip`). The launches' grids and the rows' layout are as they
were: a block is still a pair's, by its token and entry.
- `canon_groups_kernel`, once per launch on the die: a pair looks at every pair of the
  launch for those of its expert, and the pairs of an expert form groups of up to 8
  (`kCanonTB`) in their order. The first of a group is its leader and gets the group's size
  and its pairs; every other pair gets size 0. No host round trip, no sort: M * k loads a
  thread, 1,536 for a unit.
- `canon_gate_up_kernel`, `canon_down_kernel`: a leader's block computes its group (`canon_rows`
  now takes R rows against up to TB activation vectors: a weight block is decoded once, then
  met with each vector's digits); another pair's block returns at once. Per (row, token) the
  sums and their order are the ones of the one-row specification.

**The runs.** `scripts/ab.py --files` (its first use): main's binary against the changed
one, three repeats in turn, `scripts/fastest.sh`'s settings as a chat turn, 300 tokens of
reply; `ab.txt`.

| | main | the change | |
|---|---|---|---|
| the prompt, 6,109 tokens | 19.26, 19.31, 19.31 s | 18.46, 18.43, 18.42 s | -4.4% |
| the prompt, 30,507 tokens | 74.27, 74.17, 74.21 s | 72.49, 72.49, 72.54 s | -2.3% |
| the reply after 6,109 tokens | 32.31 t/s | 32.41 | inside the spread |
| the reply after 30,507 tokens | 44.30 t/s | 44.60 | +0.7%, each repeat +0.6 to +0.9 |

The same bytes in all twelve runs.

**What was found.** 0.85 s at 6,109 tokens (316.7 -> 331.3 t/s) and 1.7 s at 30,507
(411.0 -> 420.7 t/s): about what step 357's traces left as die 0's wait for the dies (1.5
and 2.5 s). The dies' kernels are 1.6 times faster and the prompt 2-4%: die 0's own work
sets the pace now, and the three other dies idle more than half of a layer's time.

| check | result |
|---|---|
| `make && make HIP=1` | no new warning (the two known occupancy notes of `fp8_gemv.hip`) |
| `scripts/tidy.sh` | 0 findings |
| `scripts/check.py default` | all passed (348 s) |
| `DS_PREFILL_LOAD=1 scripts/check.py default` (every prompt on the load path) | all passed (531 s) |
| `scripts/check.py speed` | all passed (1,521 s): generation 46.88 t/s against the baseline's 46.58, the same within 2%; the prompt 139.60 t/s at 1,989 tokens (+3.2%), 298.28 at 6,106 (+4.4%) and 410.46 at 30,504 (+2.4%) against 135.22, 285.82 and 400.86; with the fastest settings 331.28 t/s at 6,109 tokens and 420.28 at 30,507, the replies 32.18 and 44.51 t/s. The three prompt baselines stored from this run; generation's kept |

**Traced after it** (`--canon --prefill-load`, no cache; `trace-n*.txt`): per prompt token at
30,504 and 6,106 tokens die 0's own work 2.26 and 2.49 ms (as before), its wait for the dies
0.02 and 0.09 ms (0.08 and 0.25), a die busy with experts 0.92-0.99 and 1.08-1.19 ms
(1.51-1.60 and 1.82-1.89): 40-46% of the time. Die 0's second stream, which launches the
experts' kernels for a die that holds none in a prompt, is busy 0.58 ms per token where it
was 0.40: not looked into.

**The decision.** Kept. The status's prompt figures are the new baselines.

## Step 359: a prompt's layer launches no experts' kernels on the home die

**The question.** Step 358's traces had die 0's second stream busy 0.58 ms per prompt token
(0.40 before it), though in a prompt on the load path the home die holds none of a layer's
experts (step 219: the loads take them to the other dies). What runs there, and what does
it cost die 0's own work, which sets the prompt's pace?

**What runs.** `moe_launch` called `fp4_moe_canon_rows` for the home die with every token's
count 0. The kernels' grids do not depend on the counts: for a unit of 256 tokens the input
quantized (1.3 M values), the activations of 1,536 unused entries computed and quantized
(3.5 M values, from zeros), and 466,000 blocks of the gate, up and down kernels started to
return at once. (Why step 358 took that from 0.40 to 0.58 ms was not found out: the grids
are the same, and its one new kernel returns in its first lines. The time is the stream's,
next to the main stream's work on the same die.)

**The change** (`src/rt_prefill_load.cpp`, `src/rt_moe.cpp`). When a layer's loads are put
in the table (`load_table`, between two layers, nothing in flight), the host's copy of the
table says whether any of the layer's experts is on the home die; if none (`ll.home_idle`),
`moe_launch` with `--canon` leaves the home die's launch out. Its event is recorded as
before, and no row of its place is read: every count is 0. Without `--canon` the home die
writes a row per token whatever the counts, and nothing changes; outside a prompt on the
load path nothing changes.

**The runs.** `scripts/ab.py --files`, main's binary against the changed one, three repeats
in turn (`results/prefill/1221-home-idle/ab.txt`):

| | main | the change | |
|---|---|---|---|
| the prompt, 6,109 tokens | 18.41, 18.40, 18.41 s | 18.34, 18.30, 18.33 s | -0.5% |
| the prompt, 30,507 tokens | 72.46, 72.54, 72.47 s | 71.88, 72.02, 72.02 s | -0.7% |
| the replies | 32.51 and 44.37 t/s | 32.45 and 44.48 | inside the spread |

The same bytes in all twelve runs. Traced (`trace-n30.txt`, 30,504 tokens): the second
stream 0.00 ms per token (0.58), die 0's own work 2.24 (2.26), the other lines as in step
358.

**What was found.** 0.5 s of 72: the second stream's 17 s of busy time were mostly time
next to the main stream's kernels, not time taken from them. Less than the 2% that
`check.py speed` can claim; the alternating runs resolve it (spread 0.1-0.2%, no repeat
overlaps).

| check | result |
|---|---|
| `make && make HIP=1` | no new warning (the two known occupancy notes of `fp8_gemv.hip`) |
| `scripts/tidy.sh` | 0 findings |
| `scripts/check.py default` | all passed (347 s) |
| `DS_PREFILL_LOAD=1 scripts/check.py default` (every prompt on the load path) | all passed (533 s) |
| `scripts/check.py speed`, first run | failed on one line (1,521 s): the prompt of 1,989 tokens 135.54 t/s against the baseline's 139.60 (-2.9%, both repeats); generation 46.65 t/s against 46.58, the prompt 296.82 at 6,106 tokens and 411.92 at 30,504, the same within 2% |
| `scripts/check.py speed`, again | all passed (1,522 s): generation 46.86 t/s against 46.58; the prompt 139.57 t/s at 1,989 tokens, 300.01 at 6,106 (+0.6%) and 413.62 at 30,504 (+0.8%) against 139.60, 298.28 and 410.46, the same within 2%; with the fastest settings 334.02 and 424.24 t/s, the replies 32.56 and 44.51 t/s |

**The line that failed** is not this change. Main's binary and this one in turn on the
1,989-token prompt with the check's settings (`p6000.txt`): 140.68, 139.88, 140.10, 138.96
t/s and 140.06, 139.61, 140.23, 139.20; right after the 30k prompt, the check's order,
139.76, 138.72 and 139.20, 139.90. The prompt has two levels in `results/speed/history.tsv`:
about 135 t/s in most runs of the check and 137.7-139.6 in four (39db1aa, a19c72a, step
358's run, whose 139.60 is the baseline, and this step's second run), both repeats of a
run on the same level, 0.4 s of the prompt's 14.3 apart. Of step 358's +3.2% at this
length, the part that is the level is not known. What sets the level was not found.

**The decision.** Kept: work that computes nothing is gone, and the trace's line for the
second stream now says what the home die does in a prompt. No baseline moves.

## Step 360: the attention core of a prompt without the partial outputs

**The question.** After step 359 die 0's own work sets the prompt's pace, and the attention
core is its largest part: 0.67 ms per token at 30,504 tokens, 20 s of 72. In the 19 layers
that read compressed keys a token has 128 window keys and up to 512 selected ones, 64 heads
of 512 dims. The core is split-K (steps 6, 227, 228): a block takes a chunk of 32 keys and
writes its partial output to scratch memory, and a second kernel merges the chunks. That is
the shape for one token, which has to fill the die; a prompt's launch has 64. What does the
split cost there, and what is the core without it, the same bits?

**The benchmark** (`bin-hip/bench-attn-core`, new: a unit of 256 tokens in launches of 64,
640 keys, random data, one die; every variant's 8.4 M outputs compared with the split
kernels' in three cases: all keys, window only, mixed counts at positions from 40;
`results/prefill/1221-attn-core/bench.txt`):

| | a token |
|---|---|
| the split kernels | 33.1 us (the partial kernel 27.7, the merge 5.2); window only 7.3 |
| a block = a token and 8 heads, all its keys, one kernel, 256 threads | 43.9 (its scores alone 25.0) |
| the same, 128 threads | 58.1 (36.0) |
| the scores of all chunks to scratch, a chunk a block | 13.6 |
| 2 chunks a block (512 threads) | 12.7 |
| 4 chunks a block (1,024 threads) | 19.6 |
| P @ V with the merge in the block, a thread 4 dims and 16 heads (2 blocks a token) | 11.5 |
| a thread 8 heads (4 blocks a token) | 10.2 |
| a thread 4 heads (8 blocks a token) | 12.3 |
| both kernels: 2 chunks a block, a thread 8 heads | 23.0; window only 5.4 |

Every variant: the same bits.

**What did not work, and why.** The first idea was one kernel with a block per token and 8
heads: q in shared memory once (16 KB), the scores of the token's keys kept in shared memory,
the chunks' factors, then P @ V with the merge, no scratch at all. It is slower than the
split kernels (43.9 against 33.1 us), in its scores already: each of a token's keys (1.3 MB)
is then read from memory by 8 blocks, where a block of the split kernels reads a chunk's 32
keys once and its 8 groups of threads share them. The scores are bound by the keys' reads,
not by the arithmetic or by q passing through shared memory. With 128 threads a block
(more blocks in flight, 4 dims a thread in P @ V) worse again. Of the shapes of the pair
that was kept: 4 chunks a block (q through shared memory a quarter as often) is 1.5 times
slower than 2, and a P @ V thread with 16 heads (128 accumulators) or 4 is slower than 8.

**What works.** The partial kernel's score half as it is, writing only the exponentials and
each chunk's max and sum (164 KB a token where the partial outputs are 2.6 MB, written and
read back); then a kernel whose block takes a token and 16 heads: the chunks' factors and the
denominator from the maxima (the merge kernel's lines), per chunk the weighted sum in
registers (the partial kernel's fused steps), joined to the total with the chunk's factor,
the chunks in order. Per output the operations and their order are the split kernels'.

**The change** (`src/kernels.hip`). `attn_scores_kernel<2>` and `attn_pv_kernel<8>`;
`k_attn_decode_m` uses them from 16 tokens a launch with at most 640 keys a token (the
model's 128 + 512). Generation's launches (8 tokens and fewer) keep `attn_partial_kernel` and
the merge. `DS_ATTN_CHECK=1` on the 6,106-token prompt: 3,056 launches, 0 of 154,445 tokens
differ from one-token launches.

**The runs.** `scripts/ab.py --files`, main's binary against the changed one, three repeats
in turn (`ab.txt`):

| | main | the change | |
|---|---|---|---|
| the prompt, 6,109 tokens | 18.32, 18.37, 18.33 s | 17.21, 17.23, 17.23 s | -6.1% |
| the prompt, 30,507 tokens | 71.95, 71.92, 71.98 s | 66.14, 66.14, 66.14 s | -8.1% |
| the replies | 32.42 and 44.52 t/s | 32.43 and 44.37 | inside the spread |

The same bytes in all twelve runs: 333 -> 355 t/s at 6,109 tokens, 424 -> 461 at 30,507.

**Traced after it** (`trace-n*.txt`): the attention core 0.47 ms per token at 30,504 tokens
(0.67) and 0.53 at 6,106 (0.75); die 0's own work 2.05 and 2.26 (2.24 and 2.49); the other
dies busy 44-50% of the time. The core is now as large as the attention's output
projections (0.47 and 0.54).

| check | result |
|---|---|
| `make && make HIP=1` | no new warning (the two known occupancy notes of `fp8_gemv.hip`) |
| `scripts/tidy.sh` | 0 findings |
| `scripts/check.py default` | all passed (348 s) |
| `DS_PREFILL_LOAD=1 scripts/check.py default` (every prompt on the load path) | all passed (533 s) |
| `scripts/check.py speed` | failed on one line (1,506 s): the prompt of 1,989 tokens 136.23 t/s against the baseline's 139.60 (-2.4%). Generation 46.63 t/s against 46.58, the same within 2%; the prompt 312.77 t/s at 6,106 tokens (+4.9%) and 446.34 at 30,504 (+8.7%) against 298.28 and 410.46; with the fastest settings 355.46 t/s at 6,109 tokens and 460.34 at 30,507, the replies 32.32 and 43.86 t/s; all 24 outputs the stored bytes. The three prompt baselines stored from this run (the 1,989-token one lowered, below); generation's kept |

**The line that failed** is step 359's: the 1,989-token prompt on the lower of its two levels.
Main's binary and this one in turn right after the check (`p6000.txt`): 135.52, 135.48,
135.45 t/s and 135.53, 135.57, 135.43, where the same pair of binaries' predecessors gave
140 in the morning (step 359). So the level belongs to the machine's state at the time and
not to a process or a binary, and this step does nothing at that length (the loads set its
time). Its baseline, 139.60, is the upper level: the check fails there whenever the
machine is on the lower one. Lowered to this run's 136.23 (the person's decision): a run on
the upper level then reads as faster, and a slowdown of 2-3% at that length is harder to
see until what sets the level is known.

**The decision.** Kept. The benchmark was expected to give 1.3-1.5 times for the core and
4-6 s at 30,507 tokens: 1.43 times and 5.8 s.

## Step 361: a layer's loads shared out by the time they take on each die

**The question.** A prompt waits 3.5-3.9 s for its loads, whatever its length. The arrows of a
trace (pull request 191) say which die a layer waited for: GPU 3 or 2, almost never GPU 1,
whose loader was idle in 1.4 s of 3.8. Why, and what does the prompt gain when a layer's three
dies end together?

**What the traces of the engine before show** (`results/prefill/1221-load-shares/loads.txt`):
- Without the cache about every third layer was uneven: 77 / 88 / 106 loads (layer 39). A load
  took the free slot at the front of one queue, and the slots came back to it in a
  layer's order, not in the dies' turn.
- An equal count is not an equal time. The two cards have a bus link each. GPUs 2 and 3
  share one; GPU 1 shares the other with GPU 0, which loads nothing in a prompt. A load took
  1.86 ms on GPU 1 and 2.84-2.88 on GPUs 2 and 3 with the cache (direct loads), 3.14 and
  3.48-3.54 without (the CPU copies an expert into a pinned buffer first).

Expected: 0.6 s of a prompt, the sum over the layers of what the last die takes more than the
three would together.

**The change** (`Runtime::load_submit`, `load_cost`). Each load goes to the die that would be
done with it first, of those with a free slot: the least sum of costs so far in the layer. A
load costs 1 on a die with a link to itself and more on one that shares it. The costs are
constants and not measured in the run: where an expert runs must not change from run to run,
as without `--canon` the output depends on it. `DS_LOAD_COST=X` sets the second.

**The cost** (`sweep.txt`; 6,106 / 6,109 tokens, two repeats in turn, the same bytes in all 18
runs), the prompt in seconds:

| cost on GPUs 2 and 3 | `--canon --prefill-load` | the fastest settings |
|---|---|---|
| main | 19.57, 19.49 | 17.24, 17.22 |
| 1 (equal counts) | 19.31, 19.31 | 17.27, 17.23 |
| 1.15 / 1.25 | 19.12, 19.11 | 16.94, 16.92 |
| 1.3 / 1.5 | 19.46, 19.43 | 16.73, 16.71 |
| 1.75 | | 16.80, 16.78 |

1.15 and 1.5: near the ratios of the loads' times above, 1.12 and 1.54. Equal counts alone give
0.2 s without the cache, whose layers were uneven, and nothing with it.

**The slots.** A load can only go where a slot is free: 768 are borrowed, about 256 a die, and
two layers use them at a time (one runs, one loads). A replay of the rule on the traces'
counts: without the cache every load finds its die; with it 434 of 10,833 do not, in
layers 1, 3 and 5, where two layers of 384 loads fill all the slots. No layer waits there. After it
GPU 1 has about 25 slots free. The cache lends its least used experts, wherever they are, so
the split over the dies is the prompt's; "# prompt loads:" now prints it.

**The runs.** `scripts/ab.py --files`, main's binary against the changed one, two repeats in
turn (`ab.txt`):

| | main | the change | |
|---|---|---|---|
| the prompt, 6,109 tokens | 17.20, 17.24 s | 16.72, 16.70 s | -3.0% |
| the prompt, 30,507 tokens | 66.20, 66.18 s | 65.77, 65.77 s | -0.6% |
| the replies | 32.43 and 44.04 t/s | 32.30 and 44.55 | -0.4%, +1.2%: not claimed, two repeats |

The same bytes in all eight runs. Traced (`trace-*.txt`):

| | 6,106 tokens | 30,504 | 6,109, the cache |
|---|---|---|---|
| the host's wait for loads | 3.78 -> 3.26 s | 3.51 -> 2.89 | 1.82 -> 1.24 |
| GPU 1's loader idle in it | 1.40 -> 0.17 s | 1.36 -> 0.29 | 0.82 -> 0.09 |
| GPU 1 busy with experts | 45 -> 51% | 44 -> 49% | 46 -> 51% |
| die 0 waiting for the other dies, ms a token | 0.08 -> 0.09 | 0.02 -> 0.02 | 0.09 -> 0.09 |

The speed check had the 1,989-token prompt 8.2% over its baseline: 1.1 s, more than was
expected. In turn with main's binary, three times each (`p6000.txt`): 14.30, 14.32, 14.37 ->
13.37, 13.35, 13.23 s, 7.0%, the same bytes. The host's wait for loads went from 6.75-6.78 to
5.67-5.80 s, the same second. It waits longer than the long prompts do, so more of its layers must
wait, those below 20 too; it was not traced.
The rest of the 8.2% is this prompt's two levels (main is at 138-139 t/s here, the baseline of
136.23 was stored at the lower one).

**What was found.** About half a second of a prompt of 6,000 tokens and more, as expected, and a
second at 2,000. GPU 1 now also
computes more of the experts, and nothing waits for it. What is left of the unevenness is
0.12 s; the rest of the wait is the loads themselves.

| check | result |
|---|---|
| `make && make HIP=1` | no new warning (the two known occupancy notes of `fp8_gemv.hip`) |
| `scripts/tidy.sh` | 0 findings |
| `scripts/check.py default` | all passed (379 s) |
| `DS_PREFILL_LOAD=1 scripts/check.py default` | all passed (520 s) |
| `scripts/check.py speed` | all passed (1,697 s): generation 46.97 t/s against 46.58, the same within 2%; the prompt 147.39 / 319.81 / 449.69 t/s at 1,989 / 6,106 / 30,504 tokens against 136.23 / 312.77 / 446.34; the fastest settings 365.21 and 463.57, the replies 32.00 and 44.33 |

**The decision.** Kept.

## Step 362: of the last KV source, only the compressor for a prompt's tokens far from its end

**The question.** Step 347 left layer 20 running every prompt token in full, because it is a kv
source: every layer above it reads the compressed KV it builds. But what those layers read of a
token far from the prompt's end is only that. Another engine for this model (basalt, for NVIDIA
cards) stops such tokens after layer 20's compressor. How much of our prompt is the rest?

**What is read of layer 20 for such a token.** Its compressed KV and index keys, by every later
query. Not its output: layer 21 starts at token T - D - 128 x 19. Not its window KV, beyond the
127 tokens before the first that must be right. Not its selection or its candidate blocks: they
are a token's own, used by the same token in the layers above, which do not run it. The
compressor's input is the layer's normed input alone. So step 347's rule holds for layer 20 as
for a layer above it: from s(20) = T - D - 128 x 20 on in full, and before that the compressor.

**The change** (`src/rt_prefill.cpp`, `src/rt_attn.cpp`). `prompt_first_token` gives s(L) for the
last kv source too. In a kv source `prompt_layer` runs the units before it through
`unit_compress`: the unit's stream and pre-mix, the attention's norm and `compress_only` (the
projections, the group's pooling, the compressed KV and the index keys: the functions
`attention()` uses). Nothing goes back to the carry. The layers below 20 run every token as before.
The layer's experts are all loaded still. `DS_PREFILL_ALL_LAYERS=1` turns this off with step 347's skip.

**What was expected.** From step 361's traces, layer 20 takes 4.24 s at 30,504 tokens and 0.66 s
at 6,106: about 3.5 s (5%) and 0.35 s (2%) less. Nothing at 1,989 tokens, which are all inside
the last 2,560.

**The check.** `ds-test --e2e` on `readme20k-s` (20,000 tokens, then eight decoded one by one;
`--placement placements/study30.txt --prefill-load --canon`):

| run | the logits file |
|---|---|
| every token in every layer (`DS_PREFILL_ALL_LAYERS=1`) | sha256 `13e7e61b...`, step 347's |
| the change | the same bytes |
| the change with `DS_CMP_CHECK=1` | the same bytes; 320 units of the compressor against its tokens one by one, 0 differ |
| layer 20 in full from T - D - 1,216 only (a temporary build) | stops: layer 21 finds no selection for its first tokens |

The last row: a bound too short for layer 20 does not pass in silence.

**The runs.** `scripts/ab.py --files`, main's binary against the changed one, two repeats in turn
(`results/prefill/1222-source-layer/ab.txt`; the fastest settings, as a chat turn), and the
1,989-token prompt three times each (`p6000.txt`, the plain setting):

| the prompt | main | the change | |
|---|---|---|---|
| 1,989 tokens | 13.74, 13.69, 13.67 s | 13.81, 13.68, 13.80 s | the same (+0.5%, inside the noise) |
| 6,109 tokens | 16.73, 16.73 s | 16.44, 16.43 s | -1.8% |
| 30,507 tokens | 65.71, 65.76 s | 62.40, 62.34 s | -5.1% |

The replies are the same bytes, at the same speed (+0.2% and -0.5%). Traced, the plain setting
(`trace-after-*.txt`, against step 361's):

| | 6,106 tokens | 30,504 |
|---|---|---|
| layer 20 | 0.66 -> 0.34 s | 4.24 -> 0.75 |
| the host's wait for loads | 3.26 -> 3.43 s | 2.89 -> 3.11 |

**What was found.** The expected gain. The loads take back about 0.2 s: layer 20 was the last
long layer, and the loaders ran ahead in it. The saving grows with the length, as layer 20 had
the indexer's most expensive queries (1.50 s at 30,504 tokens, with the square of the length).

**On the second machine**, the model on huge pages (`huge-pages.txt`, run by hand; issue 188):
65.22 -> 61.76 s at 30,507 tokens (-5.3%; three runs each). Step 361's `DS_LOAD_COST` there, one
run each at 6,109 tokens: 16.45 / 16.27 / 16.35 s with 1.25 / 1.5 / 1.75, the order of step
361's sweep. So the default of 1.5 holds with huge pages too.

| check | result |
|---|---|
| `make && make HIP=1` | no new warning (the two known occupancy notes of `fp8_gemv.hip`) |
| `scripts/check.py unit` | all passed (33 s) |
| `scripts/tidy.sh` | 0 findings |
| `scripts/check.py default` | all passed (362 s) |
| `DS_PREFILL_LOAD=1 scripts/check.py default` | all passed (520 s) |
| `scripts/check.py speed` | all passed (1,683 s): generation 46.90 t/s against 46.58, the same within 2%; the prompt 150.70 / 327.43 / 474.02 t/s at 1,989 / 6,106 / 30,504 tokens against 136.23 / 312.77 / 446.34 (stored before step 361); the fastest settings 371.85 and 489.15, the replies 32.18 and 44.59 |

**The decision.** Kept, on by default with `--prefill-load`.

## Step 363: the prompt's fp8 matrices with their memory requested ahead

**The question.** The attention's output projections were as large a part of die 0's work in a
prompt as the attention core (0.45 ms a token at 30,504 tokens), and had not been measured alone at
a unit's size since step 226. What bounds them?

**What it was not** (`results/prefill/1222-fp8-ahead/search.txt`; every shape's outputs compared
bit for bit):

| the idea | what was measured |
|---|---|
| the bytes read: 16 inputs a pass over the weights, not 8 | half the passes, no gain (output A 2,707 us against 2,470) |
| the shared memory's banks: its words laid out by lane | no gain (with the weights' loads off, where both need the same registers: 2,428 us against 2,367 on output B) |
| the dot product's rate | full: one clock per `v_dot2_f32_f16`, chained or not (`rate.txt`) |
| fewer registers a wave, for more waves | slower |

By its count of instructions the arithmetic is about half of the kernel's time (output B: 1.44 of
3.04 ms). With the weights' loads and the refills of the input tile off, 37% of the time goes. So
the waves wait for memory to answer, not for its bandwidth.

**What hid this.** Most of the first shapes were 2-15 times slower, for a reason that is not the
shape: the compiler moves the shared memory's reads of all inputs to the front, runs out of
registers and spills them to memory, with the right bits and no warning. An empty `asm` statement
after every few inputs, which nothing may be moved across, ends that. Step 226's "sharp optimum"
(tiles of 6 and 12 inputs 15-35% slower, 16 nearly 2x) may be partly this; it was not looked at.

**The change** (`fp8_gemm_ahead_kernel`, `src/fp8_gemv.hip`). A step's weights are requested one step
ahead and a tile's inputs one tile ahead, held in registers; blocks of 512 threads, so 32 rows share
a decoded tile; tiles of 16 inputs and 512 codes. It needs these together: the same shape without
the early loads is 5,834 us for the output's two matrices in the engine's order, with them 4,861,
step 226's kernel 5,896 (`bench-fp8-tiles.txt`; the engine's own build of it 4,934). The order of additions is step 226's, so the bits are. Used from 64 inputs up (below,
its blocks are too few for the small matrices); `DS_FP8_AHEAD=0`: step 226's kernel everywhere.

| us per call, 256 inputs, real weights (`bench-fp8.txt`) | before | now | |
|---|---|---|---|
| attention output A (8,192 x 4,096) | 2,617 | 2,236 | -15% |
| attention output B (5,120 x 8,192) | 3,027 | 2,436 | -20% |
| engram (25,600 x 6,144) | 11,533 | 9,623 | -17% |
| shared expert gate, up (2,304 x 5,120) | 820 | 743 | -9% |
| query A, key/value | 459, 185 | 416, 168 | -9% |

**In the engine** (one binary, `DS_FP8_AHEAD=0` against the default; `--prefill-load`, the replies the
same bytes in every pair). Each run from a die 0 at 50 C, half of the pairs with the new kernel first (`cool.txt`):

| | before | now | |
|---|---|---|---|
| 6,106 tokens, `--canon` | 18.77 s | 18.23 | -2.9% |
| 30,504 tokens, `--canon` | 64.47 | 61.68 | -4.3% |
| 6,106 tokens, without `--canon` | 20.84, 20.70 | 21.30, 21.30 | **+2.5%** |

Back to back (`engine.txt`) the same with `--canon`: -3.0% and -4.2%, two pairs each. At 1,989 tokens
nothing changes, with or without `--canon`: the host waits 6 of 13.7 s for the loads.
On the second machine, on huge pages with the fastest settings (`huge-pages.txt`): 61.76 -> 59.61 s at
30,507 tokens (-3.5%), three runs each.

Traced at 30,504 tokens (`trace-before-30k.txt`, `trace-after-30k.txt`): the attention output 0.45 -> 0.39 ms
a token, the shared expert 0.20 -> 0.18, the engram 0.09 -> 0.08; a reader layer 2.51 -> 2.38 s.

The second machine's trace (`trace-huge-pages-30k.txt`, with the cache) has the same dense work, 53.7 s against
53.6 in layers 0 to 19, and 1.2 s of waiting for loads against 3.1.

**Found in the traces: layer 14**, 5.16 s against a reader's 2.38. It is an engram layer (the projection 1.15 s, the rows' copy
from the host 0.4) and a kv source (the indexer 0.86, the compressor 0.37). The copy is on the main stream, 3.3 ms a unit,
and the trace counts it as `hc`: up to 0.8 s of the prompt over layers 1 and 14.

**Without `--canon` it is slower, and why is not known.** Not heat (the same start, a lower peak).
Kept all the same: every setting in use has `--canon`.

**Heat, found on the way.** A first trace had the equal layers 3 to 19 go from 2.39 to 2.62 s: a run
at the end of many. From a cool start they are 2.38 s throughout. Logged (`power.txt`): with `--canon` a
30,504-token prompt ends with die 0 at 89-91 C with either kernel, its clock steady; without `--canon`, started
warm, die 0 reached 99 C (limit 100) and lowered its clock from 1,590 to 1,400-1,450 MHz, with either
kernel. So a comparison of long prompts back to back also compares temperatures: `cool.sh` waits
for 50 C, and stops the engine at 95.

**A risk, and its check.** The kernel uses all 128 registers a block of this size may have. A
compiler that needs one more spills: 8 times slower, the same bits, no warning. `unit` now reads the
count of spills from the built object (`tests/kernel_regs_check.py`).

| check | result |
|---|---|
| `make && make HIP=1` | no new warning |
| `scripts/check.py unit` | all passed (85 s, beside tidy) |
| `scripts/tidy.sh` | 0 findings |
| `scripts/check.py default` | all passed (362 s) |
| `DS_PREFILL_LOAD=1 scripts/check.py default` | all passed (514 s) |
| `scripts/check.py speed` | all passed (1,488 s): generation 46.90 t/s against 46.58, the same within 2%; the prompt 144.85 / 335.59 / 493.84 t/s at 1,989 / 6,106 / 30,504 tokens against 144.42 / 325.71 / 473.37; the fastest settings 383.39 and 511.92 (372.24 and 489.41 after step 362) |

**The decision.** Kept, the default from 64 inputs up.

## Step 364: fewer loads for the layers above 20, a model

**The question** (the person's). The layers below 20 run the whole prompt and need nearly all of
their experts. The layers above run only its last tokens (steps 347, 352), and a prompt of fewer than 700
tokens is faster without loads (step 232). So should the upper layers load all of their experts?

**How.** No run: the routing log of the 6,106-token prompt and the traced times of step 363's layers
in a model of layers 22 to 39 (`results/prefill/1222-upper-loads/`: `upper_loads.py` has the rules, `upper-loads.txt` the
output). It gives 34.2% of the uses off the dies where step 211 measured 34.0%, and the ends of the three
traced prompts within 0.06 s.

**What was found.** A layer above 20 runs 128 tokens more than the one above it, in whole units: 2,522 in layer 21, 730
in 35, 218 in 39. A layer's loads take 0.30 s; the CPU would take 0.77 s for layer 21, 0.23 for
35 and 0.08 for 39. So the CPU alone pays only in the last five layers or so, at the 700 tokens of
step 232. But 38% of the experts loaded for layers 22 to 39 are never used. Which ones is not known in time (a
layer's routing needs the layer before); the placement's order is a guess that helps: load the
first part of the missing experts by it, and leave what the router asks of the rest to the CPU.

| seconds saved | the host's wait after layer 21 | no loads in layers 35-39 | a share loaded, 90% in layer 22 to 40% in 39 |
|---|---|---|---|
| 6,106 tokens, plain | 3.0 | 0.2-0.4 | 1.8 (10%) |
| 30,504 tokens, plain | 2.8 | 0.2-0.4 | 1.5 (2.5%) |
| 30,507 tokens, the cache, huge pages | 0.8 | -0.9 to -0.6 | 0.3 (0.5%; 100% to 70%) |

**What it does not say.** One prompt, routed by release 1017, whose last tokens stand for the longer
prompt's too; the CPU's cost per pair is step 211's; the shares are the best for this same prompt, so
a real gain is likely smaller.

**The decision.** Not built; in the backlog (`docs/prefill.md`, "Open"). First, the same model for a
prompt of 1,000 to 3,000 tokens, where every layer waits for its loads.

## Step 365: the logits checks with `--canon`, and is it as close to the reference

**The question.** Two numerics are kept for the routed experts: the fast one, and the canonical one
(`--canon`), which everything measured and served today uses. To keep only the second, it first has
to be the one that is checked: the logits checks of `scripts/check.py` still ran the fast one. Is
the canonical one as close to the official reference, and does it hold what it promises there, the
same bits wherever an expert runs?

**Found on the way.** `--canon` without a placement stopped at the first prompt (`invalid resource
handle`), since step 350: `rows_side` was on from the start, and the event it uses is made with the
dies, which only a placement has. Nobody saw it: everything with `--canon` also has a placement. It is
now off until the dies are set up.

**The runs.** `results/canon-only/logits.sh`: the four golden sets of the checks in the fast mode, with
`--canon` and every expert on the CPU, and with `--canon` and the production placement (at 20,000
tokens also `--prefill-load`, so without most of the upper layers' tokens). `layers.sh`: every layer
given the reference's own input, in both modes.

| set | argmax, fast | `--canon` | mean KL, fast | `--canon` | `--canon`, CPU against placed |
|---|---|---|---|---|---|
| `hello-fp32` | 5 of 5 | 5 of 5 | 2.8e-3 | 3.1e-4 | the same bytes |
| `readme200` | 9 of 9 | 9 of 9 | 3.3e-3 | 3.8e-3 | the same bytes |
| `readme1100` | 5 of 5 | 5 of 5 | 1.1e-2 | 1.4e-2 | the same bytes |
| `readme20k-s` | 8 of 9 | 7 of 9 | 1.8e-2 | 2.4e-2 | the same bytes |

**What the KL does not say.** It is larger with `--canon` in three sets of four, but step by step
neither mode is the closer one throughout, and the second miss at 20,000 tokens is a near tie (the
reference gives its first token 16.5% and the next 13.7%). 40 layers with fp8 rounding magnify any difference, so the
arithmetic is compared in one layer at a time (`layers.txt`): against the exact reference
(`hello-fp32`) the largest error `--canon` adds to the experts' output in any of 200 rows is 7e-8,
the last bits of fp32; against the real ones (bf16), 560 rows, every printed digit is the same. The experts
chosen agree with the reference equally in every row.

**The decision.** The logits checks run with `--canon`, still with every expert on the CPU, and their
four hashes are replaced. No run checks the fast numerics any more. Next: `--canon` as the only mode,
then the fast mode's code out.

## Step 366: the canonical numerics are the only ones

**The question.** Two numerics of the routed experts are kept, and every kernel and path for them is
written, read and reasoned about twice. Everything measured, checked and served runs with `--canon`. What
does a command without it lose if it goes?

**The runs** (`results/canon-only/default.sh`, before and after the change, each twice; the static
placement, no draft, no cache; t/s):

| | without `--canon`, before | with it, before | no option, after |
|---|---|---|---|
| 659 prompt tokens, chunk by chunk | 110.3, 110.7 | 86.3, 85.8 | 87.1, 85.7 |
| 60 tokens after them | 22.0, 21.9 | 22.0, 22.0 | 21.9, 21.9 |
| 200 tokens after a question of 16 | 28.2, 28.2 | 28.9, 28.8 | 28.8, 28.7 |

So a prompt in chunks is 22% slower (1.7 s at 659 tokens; step 211 measured 30% at 2,000), and
generation is not (2% faster on the question, whose two replies differ). From 700 tokens `--prefill-load` is
the way, and there the fast numerics are the slower ones: 21.30 s against 18.23 at 6,106 tokens (step 363).

**The change.** `RtOptions::canon` is true and no program sets it. `--canon` is accepted by
`ds-completion` and `ds-test` and does nothing, so older commands and stored matrices still run. A
command without it now gives the bytes `--canon` gave before (both prompts, `cmp`); its output differs from
what the same command gave until now, as any change of the placement also made it differ. The documents say
one numerics.

**What stays for now.** The branches of the fast numerics are in the code, unused; they go next. Not
all of its kernels can: the draft's experts run on the fast one (`fp4_moe_chunk`, `src/dspark.cpp`). Its
guesses decide the speed only, never the output.

**The decision.** Kept: one arithmetic, whose output never depends on where an expert runs, for 1.7 s at
most on a short prompt.

**Checks** (abc4ecf):

| check | result |
|---|---|
| `scripts/check.py unit`, `scripts/tidy.sh` | pass, 0 findings |
| `scripts/check.py default` | pass (436 s) |
| `scripts/check.py speed` | pass (2,734 s): generation 47.03 t/s (+1.0%), the prompt 145.06 at 1,989 tokens (+0.4%), 334.04 at 6,106 (-1.4%), 494.57 at 30,504 (-0.3%), all the same within 2%; 24 of 24 outputs the stored bytes |

## Step 367: the draft's experts on the canonical kernel

**The question** (the person's). After step 366 the fast GPU expert kernel (`fp4_moe_chunk`) has one user left, the
draft: 5 positions with 3 experts each per layer. Can it take the canonical one, so that the fast one goes
altogether? The replies cannot change, as the main model checks every guess; the draft's time and
the number of accepted guesses can.

**The change.** `fp4_moe_canon_rows` gives a row per (position, expert) instead of their sum. The
launch that added the sum to the shared expert's output (`k_add_parts`) takes up to five vectors, so it
now takes the three rows: no new kernel, no more launches of it.

**The runs** (`results/draft-canon/draft.sh`): the two builds in turn on the eight held-out prompts, twice, with 5
guesses verified in every step and without the cache, so that nothing but the times can vary.

| | the fast kernel | the canonical one |
|---|---|---|
| a draft, ms (16 runs) | 7.43 (7.40-7.47) | 7.06 (7.00-7.12) |
| guesses accepted per step, 576 steps | 2.755 | 2.755, the same in every prompt |
| generation, t/s, mean of the prompts | 27.87 | 27.97 |
| replies | | the same bytes |

The draft is 5% faster, in every prompt and both repeats; I had expected it a little slower. Why was not
measured (the canonical kernel decodes an expert's weights once for the positions that share it, steps
357-358; the fast one decodes them for each). 0.37 ms is about 0.5% of a step, less than the generation speeds
can show. That the draft did run on the other kernel: in one prompt 56 of its 445 confidences differ (by 0.17 at
most), none of them enough to change an accepted guess.

**The decision.** Kept. Nothing in the engine runs the fast expert kernel any more, on the GPUs or, since step 366, on the CPU: both
can go with the unused branches.

**Checks** (dfe21dd):

| check | result |
|---|---|
| `scripts/check.py unit`, `scripts/tidy.sh` | pass, 0 findings |
| `scripts/check.py default` | pass (436 s) |
| `scripts/check.py speed` | pass (2,735 s): generation 47.04 t/s (+1.0% against the baseline; 47.03 in step 366's run), the prompt 146.16 at 1,989 tokens (+1.2%), 335.25 at 6,106 (-1.1%), 493.87 at 30,504 (-0.5%), all the same within 2%; 24 of 24 outputs the stored bytes |

## Step 368: a prompt's loads further ahead than one layer, a model

**The question** (the person's). The layers above 20 wait for their loads: they compute for 0.04-0.36 s and a
layer's loads take 0.30. In the lower layers of a long prompt the loaders are idle instead. The loads
run one layer ahead because the 768 borrowed slots hold two layers. Would the memory left free on the GPUs (0.75 GB
each) give slots to load further ahead, and if not, what would?

**How.** No run: the layer times of step 364's three traces in a model of the loads, one after another, each
waiting for a free slot (`results/prefill/1222-load-ahead/`: `load_ahead.py` has the rules, `load-ahead.txt` the output).
It gives 10,860 loads for a prompt (10,833 measured) and a wait after layer 21 that is 0.2-0.35 s shorter than the traced one.

**What was found.** Seconds saved in the prompt:

| slots | 6,106 tokens, plain | 30,504 tokens, plain | 30,507 tokens, the cache, huge pages |
|---|---|---|---|
| 72 more: 0.3 GB left free on each GPU instead of 0.75 | 0.08 | 0.08 | 0.06 |
| 1,536 borrowed instead of 768 | 0.40 | 0.40 | 0.40 |
| 768, and 768 of finished layers | 0.85 | 0.85 | 0.59 |
| 768, and 1,536 of finished layers | 1.69 | 1.69 | 0.62 |

- **The free memory is too little:** 72 slots are a quarter of one layer's loads.
- **More borrowed slots** help half as much as they could: each takes an expert off the GPUs that its layer then has to load.
- **A finished layer's slots** cost no load in the prompt, which does not need that layer's experts again.
- **But they have to be filled again after it.** At the 0.9 s per 768 experts of the plain settings, 384 slots save
  0.42 s and take 0.45 to fill. So it pays only where the prompt does not wait for that: with the cache, whose
  loads run beside the reply (step 354).

**What it does not say.** What the reply loses while more slots are being filled. The times of the cache's own swaps between
the layers (steps 231, 353), which use the same loaders and the finished layers' slots too. Any prompt with
the cache but the one at 30,507 tokens. The model takes the experts on the GPUs from the placement, with the cache on as well.

**The decision.** Not built; in the backlog (`docs/prefill.md`, "Open"), beside step 364's idea, which takes from
the same wait.

## Step 369: a prompt's engram rows copied ahead, beside the compute

**The question.** In the two engram layers (1 and 14) a unit of 256 tokens needs 6.3 MB of table rows from the
host. The copy went through die 0's main stream in front of the unit's work and held it about 3.3 ms (steps
224, 349). Can it go beside the compute, as the units' other rows do since step 224? Expected: up to 0.8 s of a
30,504-token prompt (120 units, two layers), 0.16 s at 6,106.

**The change** (`Runtime::unit_rows`, `src/rt_prefill.cpp`). After the host has issued a unit's front it reads the
rows of the next two units and copies them on the engram stream, which generation has used since step 73; a front waits
for its own rows' event. The layer's first unit reads its rows before its front, as every unit did. No memory more:
the rows' buffer has room for a chunk per engram layer, and here one such layer runs at a time, so four units
have a place each. A place is written again when its last unit's back is done, where the host has waited for
that unit's front.

**The runs** (`results/prefill/1223-engram-ahead/`): the two builds in turn, `--prefill-load`, no draft, no cache, three each.

| tokens | before, s | now, s | saved |
|---|---|---|---|
| 30,504 | 61.71 (61.69-61.74) | 61.02 (60.91-61.23) | 0.69 s, 1.1% |
| 6,106 | 18.23 (18.21-18.26) | 18.09 (18.04-18.13) | 0.14 s, 0.8% |

The ranges do not overlap, and every reply is the same bytes. One traced pair at each length: layer 1 takes 3.00 s instead of
3.41 and layer 14 4.75 instead of 5.16 at 30,504 tokens (0.08 s less each at 6,106); the layers beside them
the same to 5 ms. The host takes the same 5.5-6.8 ms to read a unit's rows, now while the GPU computes.

**On huge pages, with the fastest settings** (the person's runs on the second machine, issue 188): 30,507 tokens in
58.65, 58.71 and 58.64 s, 520 t/s, against 59.56, 59.66 and 59.60 with step 363's build: 0.94 s, 1.6%. Not a pair of
this change alone: steps 365 to 367 and the removals lie between the two builds. Generation after it 44.5 t/s (44.4 before).

**The decision.** Kept. What is left of the engram layers is the projection, 9.6 ms of die 0 a unit.

**Checks** (ca456d3):

| check | result |
|---|---|
| `scripts/check.py unit`, `scripts/tidy.sh` | pass, 0 findings |
| `scripts/check.py default` | pass (436 s) |
| `scripts/check.py speed` | pass (2,731 s): generation 46.94 t/s (+0.8% against the baseline), the prompt 145.43 at 1,989 tokens (+0.7%), 336.50 at 6,106 (-0.7%), 501.41 at 30,504 (+1.1%), all the same within 2%; as chat turns with the fastest settings, one run each: 387.56 at 6,109 tokens and 518.54 at 30,507; 24 of 24 outputs the stored bytes |

## Step 370: the draft-length rule's prior fades as the run's own steps come in

**The question** (issue #204). The rule that chooses how many of the draft's 5 guesses to verify
fits the verify time as a line a + b n to the run's own steps (weight 0.97 per step) plus a
fixed prior, 52 + 28 n ms with a total weight of 3 steps. The prior was measured at sclk 2
without the cache and never fades: the steps' decayed weights sum to ~33, so it keeps ~10% of
the weight however long the reply is. Today's fastest settings measure about 32.5 + 9.6 n ms.
Does the stale prior make drafts too short, mostly in short, well-predicted replies, and what
does the static placement without the cache lose if it goes?

**Look first** (`results/draft-prior/`: `measure.sh` and `logs/`, `replay.py` and `replay.txt`).
The 8 held-out prompts with `--spec-log` on 88d5041, the fastest settings and the static
placement without the cache, replayed offline with several priors:

- the fixed old prior keeps the fitted slope near its 28 ms/draft: with the cache ja-email's
  fit is 31.2 + 20.0 n and the rule chooses n = 0 on 126 of its 161 verify steps (94 plain
  steps), zh-travel 93 of 184 (55 plain), tcp-udp 26 of 137 (15 plain);
- today's measured line (32.5 + 9.6 n) in place of the old one, fixed, changes 17-102 steps per
  prompt: predicted +4.0% on the fast mean but -1.7% on the static mean (the static line is
  about 35-50 + 20 n, so the new slope under-drafts the cost of extra guesses);
- fading the old prior, its weight decaying 0.9 per step, leaves the static prediction
  unchanged (-0.05%) and predicts +2.7% on the fast mean; the run's own steps take over;
- the issue's summary-json guess is not explained by the prior: even with the prompt's own
  verify line (36.5 + 10.3 n) the rule chooses 5 drafts on 8 of its 25 drafting steps (the
  confidence head's expected tokens do not justify more), and always 5 predicts 48.9 t/s
  against the logged run's 53.2 over the same steps. Its low confidence, not the prior, is
  what keeps the drafts short there.

**The change** (`apps/ds_completion.cpp`): the prior keeps its line (52 + 28 n ms) and its
weight of 3 steps at the start, and its weight decays 0.9 per step with the observations: 1.05
after 10 steps, 0.21 after 25. The backoff and `--spec-n` are unchanged. Draft length changes
the speed only; the replies are the same bytes.

**The runs** (`results/draft-prior/ab-fast.txt`, `ab-static.txt`: `scripts/ab.py` with the new
`--static`, the 8 held-out prompts, 3 repeats, base the worktree of 88d5041 against the new
build; raw runs in `data/draft-prior/`):

| prompt | fastest base | fastest new | | static base | static new | |
|---|---|---|---|---|---|---|
| tcp-udp | 43.61 | 47.08 | +8.0% | 32.27 | 33.16 | +2.8% |
| py-lru | 51.16 | 51.34 | +0.4% | 32.60 | 32.43 | -0.5% |
| cpp-matrix | 54.52 | 53.35 | -2.1% | 32.57 | 32.79 | +0.7% |
| sql-report | 47.61 | 48.06 | +1.0% | 31.08 | 31.02 | -0.2% |
| geometry | 55.87 | 55.56 | -0.6% | 35.22 | 34.92 | -0.8% |
| zh-travel | 35.99 | 38.86 | +8.0% | 22.46 | 21.65 | -3.6% |
| ja-email | 32.41 | 41.63 | +28.4% | 21.88 | 22.00 | +0.5% |
| summary-json | 51.78 | 51.43 | -0.7% | 37.53 | 36.67 | -2.2% |
| **mean** | **46.62** | **48.41** | **+3.8%** | **30.70** | **30.58** | **-0.4%** |

- **Fastest settings: +3.8% on the mean**, with ja-email +28.4%, tcp-udp and zh-travel +8.0%
  in every repeat, outside the repeats' spread (0.1-1.8%). On ja-email the fit goes from
  31.2 + 20.0 n to 31.8 + 7.9 n, the verify steps from 161 to 89 (plain steps 94 to 4) and
  tokens per step 1.28 to 2.31; on zh-travel 184 to 134 steps, 1.63 to 2.24 tokens per step;
  on tcp-udp 122 to 102, 2.46 to 2.94.
- **One prompt loses on the fastest settings:** cpp-matrix -2.1% in all three repeats. The
  old prior's high slope made n = 1 look nearly as costly as n = 5 (fit 76.6 - 0.1 n), so the
  rule stayed at 5; the run's own slope (2.7 ms/draft) now makes n = 1 and 2 worth choosing on
  some steps, 67 steps to 71 and 4.48 to 4.23 tokens per step. geometry (-0.6%) and
  summary-json (-0.7%) are inside their spread.
- **Static placement without the cache: -0.4% on the mean**, inside the repeats' spread:
  zh-travel is 3.6% slower in all three repeats (its fitted slope goes from 23.1 to 19.9
  ms/draft and the rule verifies more guesses: 160 to 154 steps, 1.86 to 1.95 tokens per
  step), summary-json -2.2% (one base repeat was 39.03 against 36.8; the other two are -0.3%
  and -0.6%). tcp-udp +2.8% and cpp-matrix +0.7%. Every output of both sets is the same bytes.

**The decision.** Kept: the prior fades 0.9 per step. It removes the prior's hold on the
fitted slope once the run's own steps say the cost is lower, which is where the cache's cheap
verifies are; the static setting, whose line is close to the prior's, moves -0.4% on the mean.
The regressions are reported, not hidden: cpp-matrix -2.1% on the fastest settings and
zh-travel -3.6% on the static placement. What the issue guessed about summary-json is not
this change: its confidence head, not the prior, keeps its drafts short. Whether the backoff
still pays is still open.

**Checks** (46627eb):

| check | result |
|---|---|
| `scripts/check.py unit`, `scripts/tidy.sh` | pass, 0 findings |
| `scripts/check.py default` | pass (364 s; `results/draft-prior/check-default.txt`) |
| `scripts/check.py speed --store` | pass (1,480 s): mean 46.94 -> 48.80 t/s, 16/16 held-out, 6/6 prefill and 2/2 long outputs the stored bytes; `tests/data/speed/baseline.tsv`, `results/speed/history.tsv` and the README status updated. p6000's prefill 149.03 t/s (was 144.42, +3.2%) was also stored; the draft rule does not touch prefill, so that is a rerun difference. `results/timing/run.sh` rerun for `results/timing/step.txt` and `docs/timing.md`. |

## Step 371: why the 1,989-token prompt moves between 144 and 151 t/s

**The question.** The speed check's shortest prompt goes back and forth: 144.42 to 150.70 t/s in the 11 checks
since step 361, with nothing in between that touched it, while a check's two repeats at 6,106 and 30,504 tokens are within 1%. Steps 359
and 360 saw "two levels" and took them for the machine's state. The baseline followed whichever came last: lowered in
step 360, raised in step 370. What moves it, does it matter to a user, and what should be stored?

**The runs** (`results/prefill/1223-short-prompt-levels/`, its `README.txt` names each file). The whole difference is in the host's
wait for the prompt's loads: 5.7 to 6.4 s of 13.1 to 13.8. In that setting, without the cache, a loader thread per die
copies each expert into a pinned buffer and the die fetches it from there.

| tried | found |
|---|---|
| the loader threads on cores of their own, against free (4 runs each) | not it: both have fast and slow runs (13.24-13.71 s, 13.37-13.75). All three on one core: 24 s |
| the loads by die, 12 traced runs | all three dies slow down together, by about 0.15 ms of 2.7-3.5 a load, from the first quarter of the prompt to the last. The runs fill the range: there are no two levels |
| the pinned buffers' place in memory: 40 sets of them, each measured twice | not it: a set that was slow is not slow again (correlation 0.3 for a load, 0 for its copy); 2 MB pages the same |
| 7 prompts in each of 4 processes | it moves inside a process too (13.28-13.69 s). The first prompt is the slowest of its process in all four, in three of them by 0.2-0.35 s against the others' mean; the check only sees first prompts |
| the parts of a load | the CPU's copy is 2.3-2.45 ms of 3.0-3.55, and the slower prompts are those with slower copies |
| four other cores kept busy, without memory work, during every second prompt | 13.39-13.53 s (7 prompts) against 13.46-13.71 (7, without the first): 0.8% faster and half the spread |
| the fastest settings, whose loads are direct (no CPU copy), 7 processes | **9.69-9.77 s, 204 t/s: 0.4% either way** |

**The answer.** This prompt spends almost half of its time waiting for loads, and most of a load is one CPU thread's
copy, whose speed moves by a few percent. The CPU's own power management is a part of it (the busy cores); the rest
was not separated: the clock of the CPU's memory side can be read by root only. The long prompts wait as many seconds or fewer in
a much longer time, so it does not show there. Nobody who uses `scripts/fastest.sh` sees it.

**The decision.** The engine stays as it is. The baseline of this prompt is the mean of the 11 checks since step 361,
147.45 t/s (today's 12 runs without traces give the same, 13.49 s), and its limit is 3% instead of 2%: every
one of the 11 checks is inside it, and every run of today's in the check's setting. A change of less than 3% at this length needs builds run in turn
(`scripts/ab.py`), better with the fastest settings.

## Step 372: a long prompt's shared expert on the other dies

**The question.** Die 0's own work sets a long prompt's pace and the other three dies are busy half of the time
(prefill.md, "Open"). The smallest part of it that could move is the shared expert. Does it pay with the copies over PCIe, through
host memory, or does it need the link between the dies (XGMI)?

**The benchmark first** (`tools/bench_shared_die.cpp`: the kernels alone, then a prompt layer's units with stand-ins of the same
length for the rest). The shared expert of a unit of 256 tokens takes 2.24 ms on any die, the same bytes; its output 0.38 ms to
the host and 0.40 into die 0. In the pipeline a unit is 9.3% shorter; with no shared expert anywhere, 9.4%. So the copies are hidden
behind die 0's next front, and a faster link has nothing left to give here.

**What was tried in the engine** (6,106 tokens, traced; the reply the same bytes in every run of the step):

| the shared expert | a unit | the prompt |
|---|---|---|
| on die 0, as before | 20.3 ms | 18.0-18.4 s |
| a layer's on one other die | 18.7 | 17.8: that die was then often the last one |
| **a unit's tokens over the three other dies** (80, 80, 96) | 18.1 | 17.4 |

- **Short prompts lost 4% at first** (1,989 tokens, three runs of three): there the loads set the pace, and a layer's weights (36 MB to each
  die) make them longer. So a layer does it only with 16 units or more, whose work on die 0 is longer than its loads. The
  upper layers of a long prompt, which run its last tokens only, keep it on die 0 too.
- **The copy engines** cost most of the time. A die has two, a copy that waits holds up the ones issued
  after it on the same engine, and HIP decides which stream uses which by the order of the streams' first copies. One copy more at the
  start put the rows' way home behind the next unit's input (a unit 22.5 ms); a stream of its own for the weights slowed the loads (30 ms each, not 3.5;
  with the engines apart still twice as long, perhaps the compute queue: not looked into). The rule is in `setup_shared_away`
  (`src/rt_prefill_load.cpp`), with a program that shows it without this engine in issue 216. The old build had it too: a load of 47 ms now and then.

**The result** (`results/prefill/1223-shared-die/`, builds in turn; before = b1bd4ee):

| tokens | plain (3 runs each) | with the settings of `scripts/fastest.sh` (2 each) |
|---|---|---|
| 1,989 | 149.6 -> 148.2 t/s (-0.9%, inside its spread) | 205.0 -> 204.4 |
| 6,106 | 341.7 -> 355.9 (+4.2%) | 388.6 -> 408.8 (+5.2%) |
| 30,504 | 502.6 -> 542.8 (+8.0%) | 519.0 -> 560.8 (+8.1%) |

**The decision.** Kept. It costs 5 expert slots on each of the three dies and 1.4 GB of host memory; the 1,989-token
prompt so loads 15 experts more (10,848, was 10,833), the number `tests/cases_check.py` asks for. Generation runs the shared expert on
die 0 as before. The slack is used up: the rows are home 1.6 ms before die 0 needs them (6 before), so more work cannot move
this way until the dies' experts are faster.

**The checks** (2026-12-23, sclk 6):

| check | result |
|---|---|
| `scripts/check.py default` | 13 of 14; in the last one the reply was right and the number of loads was the old one (above). With the new number that case passes |
| `DS_PREFILL_LOAD=1 scripts/check.py default` | all passed |
| `scripts/check.py speed --store` | all passed, 24 replies the stored bytes. 6,106 tokens 336.5 -> 348.6 t/s, 30,504 501.4 -> 540.3 (new baselines); 1,989 143.6, 2.6% under its baseline, which stays: inside its 3%, though at its lower edge, and 0.9% in the A/B. As a chat turn 409 at 6,109, 562 at 30,507 |
| generation, in the same | mean 48.56 t/s against 48.80 (-0.5%), seven of eight prompts 0.4-1.0% lower: inside the check's 2%; whether the 15 slots cost it was not measured |
| the workstation with huge pages (issue 188), 30,507 tokens, three runs | 562.2 t/s, was 520.0 with #210 (+8.1%); generation 45.2, was 44.5 |

**Afterwards: 1.5% of the 1,989-token prompt without the cache** (2026-12-24, `results/prefill/1224-claim-order/`). The check found it 3.6% under
its baseline; before this step it was 145.5 t/s and after it 143.4, four runs each in turn. That prompt has too few units for the shared
expert to move, so it is the startup. Its parts one by one: the pinned memory, the weights' copy and the dies' buffers cost nothing; the
claim of a copy engine by each die's main stream makes the host wait 0.2-0.3 s longer for the loads (6.56-6.87 s with it, 6.29-6.47 without, no overlap in 20 runs).
With the claims in the other order (the loader gets the engine that is given first) the wait is shorter and the prompts are not:

| the prompt, s (six runs each) | main stream first (the code) | loader first |
|---|---|---|
| no cache, 1,989 / 6,106 tokens | 13.51 / 17.09 | 13.50 / 17.25 |
| the fastest settings, 1,989 / 6,106 | 9.91 / 15.51 | 10.18 / 15.74 |

So whoever is first does better, and the main stream should be. Why the first engine is better is not known (issue 216). The code stays.
The baseline of this prompt is now 144.0 t/s, the mean of 18 runs with this startup (141.5-147.7, all within its 3%); 147.45 was from before it.

## Step 373: a prompt's loaded experts kept in place by the cache

**The question.** The start of a reply after a long prompt is its slowest part (29% of the expert uses on the CPU in its first
fifth, 8% in the last), and 1,200-2,100 loads are under way then. What are they, and can they be avoided?

**What the logs say** (`--log-experts` and `--log-routing` of the same replies, replayed). 83% of these loads at 30,507 tokens and
96-98% on four prompts of about 6,000 fetch an expert that the prompt itself had on a die, in a borrowed slot that a later layer took. The
upper 20 layers run in the last 4-5 s, when the loaders of dies 2 and 3 are full with the prompt's own loads, so the cache's wait
behind them. Loading earlier is not possible: a layer's choices are known when it has run.

**Step 353 again.** The cache keeps such an expert where it is and gives a slot of its own for it. Step 353 built that and dropped it: 1,600
loads fewer and no time. That was so while the prompt waited 0.7 s for its last loads, which let the others finish too; step 354
took that wait out right after, and since then the reply pays. The patch of step 353, on today's code: `ExpertCache::adopt`,
`Runtime::load_adopt`; `DS_CACHE_NO_ADOPT=1` is the run without it.

**The runs** (`results/prefill/1224-keep-in-place/`: `ab.py`, a fresh engine each, three rounds in turn; the same ids in all 30 replies; means):

| prompt | tokens | kept | the first 75 tokens | 300 tokens | the prompt |
|---|---|---|---|---|---|
| C++ code | 5,749 | 2,423 | 2.58 -> 2.17 s, **+18.9%** | 7.73 -> 7.34 s, **+5.4%** | -0.3% |
| Chinese document | 4,860 | 1,329 | 2.62 -> 2.51, +4.7% | 7.45 -> 7.46, -0.1% (overlap) | +0.4% |
| kernel document | 5,938 | 1,370 | 2.73 -> 2.65, +3.0% | 8.76 -> 8.69, +0.8% (overlap) | +0.9% |
| licence | 6,370 | 1,193 | 2.46 -> 2.37, +4.1% | 8.16 -> 8.01, +1.8% | +0.8% |
| README | 30,507 | 1,260 | 2.27 -> 2.20, +3.2% | 6.58 -> 6.52, +0.9% | -0.4% |
| all | | | **+6.5%** | **+1.7%** | 0.0% |

The first 75 tokens are faster on every prompt with no overlap. The replay had said +2.4% for 300 tokens of the four shorter ones and +2.6% for the
README: too much, most of all there. The gain is at the start only, so a long reply does not see it.

**Two ways to lose a slot, found on the way** (issue #221; both in the code before). An expert has one place in the table, so a second
slot with it is used by nothing until the cache happens to take it:
- a cancelled prompt loaded the lenders back without looking whether a swap had brought one into another slot by then (up to 87
  slots of 6,058 after one cancel). It now chooses as at a normal end;
- a swap still under way when a prompt begins: the prompt loads the same expert, and after its layer the table forgot the slot the swap had
  filled. No cancel needed, only requests close together.
Keeping experts in place would have made the first one common. `tests/moves_check.py`, new in `default`, replays the log of a
cancelled prompt and what follows; it failed on the code before and on the first fix alone.

**A third, in the first form of this change**, found by that check in `default`: a swap from before the prompt ended while layer 0 ran, after
the cache had looked; the cache kept the prompt's copy, and then the swap's entered the table too. An expert that a swap is loading is
now never kept in place. It passed the check twice before it failed, so the check now makes the case common: eight short prompts of
different text, each followed by a long one, and more loads a second (5-11 such overlaps a run; the first form fails).

**Not kept, or not tried** (replays only, less generation time): more loads a second, victims balanced over the dies, another window: 0-0.3%;
the end's refill 0.2 s earlier: +0.4% more; die 0's fixed experts changed once before the reply: +1-2% without the cost of its loads;
experts chosen anew in the pause between two turns: +0.2%, with die 0's +1.3% (five conversations of four turns).

| check | result |
|---|---|
| `scripts/check.py unit`, `scripts/tidy.sh` | passed; 0 findings |
| `scripts/check.py default` | all 15 passed (465 s) |
| `DS_PREFILL_LOAD=1 scripts/check.py default` | all 15 passed (622 s) |
| `scripts/check.py speed`: generation, the held-out prompts | 48.46 t/s against 48.80: the same; the same bytes |
| the prompt, 6,106 / 30,504 tokens | 350.5 / 541.1 t/s against 348.6 / 540.3: the same |
| the prompt, 1,989 tokens | 142.2 t/s against 147.45: 3.6% slower, limit 3%. Not this step (below) |
| a chat turn after 6,109 / 30,507 tokens (recorded) | the reply 33.62 -> 35.86 / 44.95 -> 45.36 t/s; the prompt 409.3 -> 408.2 / 562.0 -> 561.5 |

**The 1,989-token prompt**, which runs without the cache here. Three builds in turn, four runs each: before step 372 (46627eb) 145.5 t/s,
after it (151f520) 143.4, this step 142.7. This step's runs and those of the build before it overlap (141.5-144.3 and 141.9-145.3), and it changes nothing without the cache. Step 372
did cost this prompt about 1.5%, in the wait for the loads (6.3 -> 6.7 s): it had been read as unchanged. The baseline is left as it is.

## Step 374: the CPU kernel reads the scales without a gather; the uncore's clock changes nothing

The question was whether a setting of the system could make the CPU's experts faster. Steps 56, 81 and 307 had tried the governor, C6,
pinned and spinning threads and 2 MB pages, with nothing end to end. Two were left.

**The uncore's least clock** (L3 and memory controller: 1.2 to 2.4 GHz, by load). A CPU call loses ~0.03-0.04 ms after the wait for the GPU
(step 81), and a clock that comes up slowly could have been why. It is not: with the least clock at 2.4 GHz the calls after a 1.5 ms gap
are no faster, and four real prompts give 47.92 t/s against 47.94, the same bytes (`results/cpu-decode/uncore-clock.txt`). Left at its default.

**The microcode against Downfall** (gather data sampling) makes `gather` slow, and the kernel used one per row and 16 blocks for the scale
bytes, 17 bytes apart: 30 cycles at 3.2 GHz with 16 threads. The mitigation can be turned off, but the gather was not needed. Block b's
scale is at byte 17 b, that is byte b of the 16 bytes from 16 b: so 64 bytes hold four scales, one per 16-byte lane, and four loads
under byte masks collect all 16; a shuffle, a shift and a permute put them in order (`scale_exp`, `src/canon_dot.cpp`). The same bits.

`bench-cpu-moe --decode`, both builds in turn, the median of four rounds, ms per expert (`results/cpu-decode/scale-loads.txt`):

| experts per call | back to back | after a 1.5 ms gap |
|---|---|---|
| 1 | 0.290 -> 0.276 (-5%) | 0.371 -> 0.331 (rounds overlap) |
| 2 | 0.253 -> 0.240 (-5%) | 0.298 -> 0.278 (-7%) |
| 6 | 0.222 -> 0.213 (-4%) | 0.238 -> 0.228 (-4%) |

**On real prompts it is about 1%, near what can be measured.** Four prompts, both builds in turn, two rounds: 47.49 -> 48.19 t/s, +1.5%, the new
build ahead in all eight pairs. But the old build was slow there: the same program had given 47.94 half an hour before, and against that the
gain is 0.5%. The speed check sees no difference from its baseline.

| check | result |
|---|---|
| `scale_exp` against a byte read, 2.56 M lanes, every even count of blocks, the row's end at an unmapped page | none wrong |
| `scripts/check.py unit`, `scripts/tidy.sh` | passed; 0 findings |
| `scripts/check.py default` | all passed (379 s) |
| `scripts/check.py speed`: generation, the held-out prompts | 48.74 t/s against 48.80: the same; the same bytes |
| the prompt, 1,989 / 6,106 / 30,504 tokens | 143.5 / 349.1 / 539.4 t/s against 144.0 / 348.6 / 540.3: the same |

## Step 375: the output head with its rows split over the dies, a benchmark

A trace of a 300-token reply after a 30,507-token prompt has the output head at 1.8-2.5 ms in a verify step of 1-6 tokens, and at 2.2 ms in the
draft: the same matrix (129,280 x 5,120, bf16, 1.32 GB on die 0), which the draft always runs on its 5 positions. One read of it sets the time, so
the number of tokens matters little. With the draft's Markov part (0.9 ms) that is 5.3 of a step's 100 ms, and the other three dies have
no expert to compute then. Each row is computed alone, so a split by rows cannot change a bit (the fp8 head of plan item 24 would).
The question: what is left of the gain after the copies.

`tools/bench_split_head.hip`: random weights, no model, every copy through host memory. **Verify**: the activations go to the other dies,
each finds the greatest logit of its rows, the host takes the greatest of the four. **Draft**: the other dies' logits come back to die 0,
because its Markov part needs all of them, one position after another. us at the host, the engine's way against the split, medians of 40,
the host 0.26 ms ahead of the GPU; a second run is within 10 us (`results/split-head/bench.txt`):

| rows | verify 1 | verify 4 | verify 5 | verify 6 | draft, with its Markov part |
|---|---|---|---|---|---|
| whole on die 0 (today) | 1844 | 1942 | 2213 | 2428 | 3186 |
| a quarter on each die | 550 | 577 | 641 | 697 | 1855 |
| 35% on die 0, 22% on each other | 730 | 766 | 856 | 933 | 1705 |

- **The logits and the ids are the same bytes** for every split and 1-6 tokens.
- **A quarter on each saves 1.3-1.7 ms of a verify step and 1.3 ms of a draft**: with the trace's mix of sizes 2.9 ms of a 100 ms step, so
  about 3% if all of it arrives. The copies are small: 15-27 us for the activations, ~100 us for a die's logits on their way to the host.
- With the host not ahead at all, a verify step still saves 1.2-1.7 ms.
- The draft would like more rows on die 0 (0.15 ms); one split has to serve both, and a quarter is better for the two together.
- **Memory**: die 0 gives 0.99 GB back (52 expert slots) and each other die takes 0.33 GB (17-18 slots): none gained or lost in total.

**What it does not say:** the other dies do nothing else in the benchmark; in the engine the cache's loads run on them.

**Decision:** worth trying in the engine, as an option (plan item 41). Nothing of the engine is changed here.

## Step 376: `--split-head`: the output head split over the dies in the engine, as an option

Step 375's split in the engine (`src/split_head.{h,cpp}`): the rows shared out equally over die 0 and the other dies of `--moe-dies`. A greedy
verify step brings home each die's greatest logit and its id; the draft, a plain decode step and a sampler, which need every
logit, get them on die 0. Off by default, and then the matrix is whole on die 0 as before. Expected: about 3%.

**Two uploads in the wrong place, both about copy engines.** A die has two, and its first streams that copy keep one each (step 372).

1. The first version uploaded the parts with `hipMemcpy`, which copies on a die's default stream. Generation was 2.3% slower
   (`results/split-head/ab-default-stream.txt`). A trace of `tcp-udp` had the gain in the heads (verify 2.0 -> 0.6 ms, the draft's 2.2 -> 1.0) and a
   larger loss elsewhere: a layer's experts that ran during one of the cache's loads took 1.2-1.3 ms at the 90th percentile on dies 2 and 3, not
   0.43. The default stream had an engine for good, and the loader shared the other with the experts' copies.
2. The second uploaded every part on its die's working stream. That is right for the other dies, but on die 0 the main stream then had
   an engine that the experts' rows need on their way home: a 30,507-token prompt took 61.2 s, not 54.4. The held-out prompts are short and did
   not show it. Die 0's part now goes up by `hipMemcpy`, as its other weights.

The held-out prompts, one engine per run, whole / split / split / whole (`results/split-head/ab.py`, `ab.txt`), t/s, the mean of two:

| prompt | whole on die 0 | `--split-head` | |
|---|---|---|---|
| tcp-udp | 47.9 | 49.5 | +3.4% |
| py-lru | 50.6 | 52.6 | +4.0% |
| cpp-matrix | 61.3 | 64.1 | +4.6% |
| sql-report | 53.7 | 55.4 | +3.1% |
| geometry | 56.0 | 57.9 | +3.4% |
| zh-travel | 39.1 | 40.8 | +4.4% |
| ja-email | 44.1 | 46.3 | +5.1% |
| summary-json | 50.0 | 51.2 | +2.3% |
| **mean** | | | **+3.8%** |

- The ids are the same in all four runs, for two sampled replies too (+0.7 and +3.1%: there every logit goes to the host).
- Both runs with the split are faster than both without it, for each of the eight.
- A 30,507-token prompt and 300 tokens of reply, two runs each: the prompt 54.4 -> 54.5 s, the reply 46.4 -> 47.7 t/s, +2.8%, the same bytes
  (`results/split-head/p30k.txt`).
- Experts on the dies: 835 / 1,747 / 1,747 / 1,747 against 783 / 1,765 / 1,765 / 1,765, two fewer in all. A long prompt so loads a few more (10,899, not 10,848).

**Decision:** kept as an option, off by default. `scripts/fastest.sh` does not have it yet (plan item 41).

| check | result |
|---|---|
| `scripts/check.py unit`, `scripts/tidy.sh` | passed; 0 findings |
| `scripts/check.py default` | all passed (376 s) |
| `DS_SPLIT_HEAD=1 scripts/check.py default` | all passed (377 s); the case that counts a prompt's loads takes any number with the variable |
| `scripts/check.py speed` (without the option) | generation 48.96 t/s against 48.80: the same; the prompts 149.5 / 354.6 / 541.9 against 144.0 / 348.6 / 540.3: the same but the first, +3.8%, not taken as a baseline: this change does nothing for it |

## Step 377: `--split-head` is in the fastest settings

`scripts/fastest.sh` has the option, and so `scripts/chat.sh` and `scripts/serve.sh` do; the commands in the documents too. The checks' `full`
configuration and the speed check's held-out and long runs take it, so that what is checked and measured is what serves. The plain
configurations keep the whole head on die 0: both ways stay checked. The engine is not changed.

- The speed check's baseline is stored again: 48.80 -> 50.99 t/s on the mean, 3.8-5.6% by prompt. That compares two days; the two
  settings in turn on one day gave +3.8% (step 376), and that is the option's gain.
- `docs/timing.md`'s tables are of new runs (`results/timing/step.txt`): a draft takes 5.7-6.2 ms, not 6.8-7.3, and the head's part of a verify
  step 0.5-0.7 ms.
- The plain prompts, which do not have the option, ran 0.5-3.9% above their baselines; those baselines stay.
- Not run on the workstation with huge pages yet.

| check | result |
|---|---|
| `scripts/check.py unit` | passed |
| `scripts/check.py default` | all passed |
| `tests/requests_test.py`, `tests/sessions_check.py` | all passed, the stored replies |
| `scripts/check.py speed --store` | generation 50.99 t/s against 48.80, stored; the prompts 149.6 / 356.7 / 543.2 against 144.0 / 348.6 / 540.3, not stored |
| the prompt with the fastest settings | 410 t/s at 6,109 tokens, 561 at 30,507; the reply after it 47.1 t/s |

## Step 378: a long prompt's attention output on the other dies, a benchmark

Step 377 left one other large piece of die 0's work without state behind it: in a prompt's unit of 256 tokens the attention's output
(`attn_output_a`, `attn_output_b`) takes 4.8 of the front's 17 ms. The other dies would need o's codes (36 KB a token) and send 20 KB a token back. But
they are at the experts of the unit before for ~12 ms, and their rows come home only ~1.6 ms before die 0 wants them (step 372). So the pipeline first.

`bench-shared-die out` (`results/prefill/1225-attn-out/bench.txt`): the output's own kernels on matrices of its shapes, stand-ins for the rest of
die 0's front, and each other die's experts for as long as a trace of a 30,507-token prompt has them, unit by unit. Today's unit takes 17.24 ms
there and 17.65 in the trace. The split gives the same bytes. Three rounds, 0.1% apart:

| the output of a unit's 256 tokens | ms per unit | |
|---|---|---|
| all on die 0 (today) | 17.24 | |
| all on dies 1-3, on the experts' stream | 19.10 | +10.8% |
| all on dies 1-3, on a stream beside it | 18.00 | +4.4% |
| 64 on die 0, 64 on each other | 17.48 | +1.4% |
| 88 on die 0, 56 on each other | 16.65 | -3.4% |
| 112 on die 0, 48 on each other | 16.34 | -5.2% |
| 136 on die 0, 40 on each other | 16.27 | **-5.6%** |
| 112 on die 0, 48 on each other, on the experts' stream | 18.23 | +5.7% |
| nowhere (the bound) | 14.30 | -17.0% |

- Most of the bound is out of reach: the other dies share themselves between the output and the experts, and die 0 waits. A higher priority for the
  output's stream changed nothing (tried in an earlier run).
- **At best ~2.3 s of a 30,507-token prompt's 54** (4%): 0.96 ms for each of 119 units in 20 layers. The experts' loads are not in the benchmark, and they use
  the copy engine that the output's stream would need. They can only make it less.
- **Copy engines again.** The first two versions were wrong: the best split was 3.7% slower in one and 11% faster in the other. `hipMemcpy` had left the dies' default
  streams an engine each, so on dies 1-3 the output waited behind the experts' rows, and on die 0 the rows waited behind x, a whole front. What
  showed it: today's unit had to take what the trace says, and did not.
- **Heat.** Runs of 80-115 s without a rest brought die 0 to 101 C and then dies 0 and 1 to 1000 MHz. Setting the clock again did not
  bring it back; a reboot did. The benchmark now rests 4 s before each run (at most 66 C) and refuses its result when a clock has fallen.

**Decision:** not put into the engine for now: a second set of streams and buffers on every die for at most 4% of a long prompt, and less with the loads. The
benchmark is kept.

| check | result |
|---|---|
| `scripts/check.py unit`, `scripts/tidy.sh` | passed; 0 findings |
| `default`, `speed` | not run: the engine is not changed |

## Step 379: `--reserve-gb`: how much GPU memory is left free

The engine left 0.75 GB free on each die, a constant, mostly for the page tables of the registered expert tensors (step 201). It is an option now, for two
uses: less on the workstation with huge pages, where the tables take 0.02-0.05 GB, and more, to leave room for another program or to see what
smaller cards would do. The default is the same. `scripts/serve.sh` takes it as `RESERVE_GB`. Too much for the draft's 384 experts on die 0 is an
error at the start; before, the pool would have taken them from the reserve without a word. It is in the record (`reserve_gb`).

`results/reserve/sweep.py`, the fastest settings, one engine per value, the model in the page cache (this boot's tables: 0.07-0.09 GB a die):

| left free | experts on the GPUs | generation, 4 held-out prompts | a reply after 30,507 tokens | least really free |
|---|---|---|---|---|
| 0.75 GB (first, last run) | 6,060 | 49.1, 49.4 t/s | 47.2, 47.7 t/s | 0.66 GB |
| 0.3 GB | 6,156 | 49.3 | 47.7 | 0.21 GB |
| 4.75 GB | 5,208 | 45.9 (-7%) | 43.7 (-8%) | 4.67 GB |
| 9.34 GB, a card of 24 GiB | 4,232 | 42.4 (-14%) | 38.5 (-19%) | 9.26 GB |

- **Less than 0.75 GB gives nothing**: 96 experts more, and the speed is between the two runs of 0.75, as in step 203.
- **Cards of 24 GiB would keep 86% of the speed** on short prompts and 81% after a long one, with 30% fewer experts on them. Their bus and clocks are not
  in this: only the memory is.
- A long prompt's own time hardly depends on it (61.0 to 61.6 s): it loads its experts anyway.
- The replies are the same ids at every value, and nothing was allocated after the start: the least free memory is the reserve less the tables.

**Found on the way, not from this change:** that prompt takes 54.3 s in a new engine. Here it came after short requests and took 61. The first request
decides: long first, then every long prompt takes 53.5-54.4 s, also after a short one; short first, and the next long one takes 60.8. The same with
the head whole or split. Probably which streams copy first and so keep the copy engines (steps 372, 376). Open.

Much smaller cards (16 and 12 GiB, where die 0 has no room for the draft's experts): [issue 251](https://github.com/okuvshynov/llama-sandbox/issues/251).

| check | result |
|---|---|
| `scripts/check.py unit`, `scripts/tidy.sh` | passed; 0 findings |
| `scripts/check.py default` | all passed (376 s) |
| `scripts/check.py speed` | generation 50.71 t/s against 50.99, the same; the prompts 142.3 / 349.4 / 540.9 against 144.0 / 348.6 / 540.3, the same |
