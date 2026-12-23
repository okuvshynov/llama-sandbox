# The CPU expert kernel: how it works and what could be faster

The routed experts that miss the GPU cache run on the CPU (`src/cpu_moe.cpp`, `src/canon_dot.cpp`).
This page describes the canon kernel's inner loop, what has been tried, and what remains.

## The canon kernel inner loop (`canon_dot_rows`, `src/canon_dot.cpp`)

One weight row (K = 32·nb inputs, mxfp4) dotted with one activation vector (fp8, split into
integer digits). Per 16-block group, per row:

1. **Load weights.** Two adjacent 17-byte blocks (scale + 16 code bytes each) are loaded as two
   16-byte loads, then combined via broadcast + insert into one `__m512i`. The 17-byte stride
   prevents aligned 32-byte loads.
2. **Decode codes.** A `vpshufb` against a 16-entry LUT maps each 4-bit e2m1 code to its
   unsigned byte form (2w + 12, range 0..24).
3. **Integer dot.** Three `vpdpbusd` instructions accumulate the products against the activation
   digits d2, d1, d0 (shifted by 7 bits between each). The block sum spreads over 8 lanes.
4. **Transpose-reduce.** Eight registers are reduced via unpack/shuffle to collect each block's
   sum (`reduce8`).
5. **Scale gather.** Sixteen e8m0 scale bytes are read with `_mm512_mask_i32gather_epi32` at
   stride 17 — one gather per block, microcoded on Zen 4.
6. **Correction and accumulate.** The integer sum minus the precomputed `corr` (12·sum of
   activation digits, for the unsigned weight encoding), converted to float, multiplied by
   scale·c, accumulated into 16 float lanes. A fixed xor-tree reduces to one float.

Four rows are processed at a time (`dot_rows_r<4>`), with 16 KB software prefetch ahead.

## What the activation looks like (`CanonAct`, `src/canon_dot.h`)

The fp8 activation is fake-quantized per 32-value block (power-of-two scale) and split into
three signed 7-bit digits plus a correction term:

| field | type | size per element | used by |
|---|---|---|---|
| `d0`, `d1`, `d2` | `int8_t[nb*32]` | 3 bytes | AVX-512 kernel (vpdpbusd) |
| `corr` | `int32_t[nb]` | 4 bytes per block | AVX-512 kernel (subtracted from block sum) |
| `c` | `float[nb]` | 4 bytes per block | AVX-512 kernel (activation scale) |
| `x9` | `int32_t[nb*32]` | **4 bytes** | **scalar reference only** (`canon_dot_ref`) |

`x9` (the full 2^9·x value per element) is written by `canon_act_blocks` on every call but read
only by the scalar specification. It is dead weight in production.

## What has been tried (steps 77–83, 91)

| approach | step | result |
|---|---|---|
| AVX-512 `canon_act_blocks`, one writer per token | 80 | 12.5× faster digit writing; −5–14% per call |
| 32-row tasks in pairs, dynamic schedule | 82 | −12–13% per cold call with 2–6 experts |
| Per-thread activation digit copies | 78 | helped warm, hurt cold (the runtime's case); not kept |
| Aligned 16-block activation chunks | 79 | reduced HITM but still slower than one-writer; not kept |
| Full CPU weight layout (repacked file) | 83, 91 | ×1.7–1.85 compute, cold call −9%; **not deployed**: needs a second 269 GB copy |
| Static scheduling | 78, 82 | waits for the slowest core after idle gaps |
| L1 prefetch, other distances, SMT helpers | — | no help |

Step 78's breakdown of a one-token call (16 threads, ms per expert):

| component | canon | fast |
|---|---|---|
| fp4 decode | ~0.045–0.065 | — |
| integer arithmetic (3 vpdpbusd per 64 weights) | ~0.07–0.09 | — |
| **total compute** | **~0.15–0.17** | **~0.11** |
| whole call (warm) | 0.19–0.20 | — |
| whole call (cold, after 1.5 ms gap) | 0.29–0.30 | — |

The call is not DRAM-bound (from cache it still processes only ~55 GB/s). The gap between the
kernel and a plain read is compute and cache-line sharing, not memory bandwidth.

## Optimization opportunities not yet tried

### 1. Scale sidecar file (the most promising)

The scale gather (step 5 above) is a stride-17 gather — microcoded, ~4–8 cycles per element vs 1
for a contiguous load. Step 83 proved that contiguous scales (in a separate `[N][nb]` array)
eliminate this, but the full repack needs 269 GB of additional storage.

The scales alone are 1/17 of the weight bytes: **~16 GB** across all experts, vs 269 GB for the
full weights. A sidecar file containing only the scales in `[expert][row][block]` order could
live in RAM beside the GGUF mmap. The codes stay in the GGUF (still read with the
broadcast+insert dance), but the gather becomes a contiguous load. This captures part of step
83's gain without the storage problem. Not tried in step 83 or 91 — both went for the full
repack.

### 2. Remove `x9` from the production path

`x9` is 4 bytes per element written by `canon_act_blocks` on every call, read only by the scalar
reference. For E = 5120 that is 20 KB per token of stores that never get loaded by the AVX-512
kernel. Making `x9` conditional (allocated only when running `canon_dot_ref`) saves that
bandwidth in the digit-writing phase.

### 3. Weight load: broadcast+insert (blocked on layout change)

Two 16-byte loads + broadcast + insert build one `__m512i` from two adjacent 17-byte blocks.
Step 83's layout (codes contiguous in 64-byte groups) fixes this with one aligned load, but
requires the full repack. A partial fix — interleaving just the code bytes within each row while
leaving scales in place — was not explored.

### 4. `canon_dot_rows_multi` register pressure

The multi-token kernel uses R=2 rows (vs R=4 in the single-token kernel) because the decoded
weights (`wb[R][8]`) plus accumulators (R×nx) exhaust the 32 AVX-512 registers. If the weight
layout change (item 1 or 3) eliminates the separate decode step, R=4 might fit for the multi
case too, halving the number of weight-load iterations.

## Why the kernel is the way it is

The canon kernel must produce **bit-identical** results to the GPU kernel (`fp4_moe_canon_rows`)
and to the scalar specification (`canon_dot_ref`), regardless of where an expert runs. This
constrains:

- The block sum must be exact in integers (order-free), so any integer instruction sequence is
  allowed — hence `vpdpbusd`.
- The 16 float accumulators and the xor-tree reduction order are fixed (they determine the
  final fp32 rounding).
- The activation digit decomposition (d0/d1/d2/corr/c) is fixed by the specification.

Within those constraints the kernel is free to use any instruction sequence, and steps 78–83
squeezed hard: the remaining gap to the fast path (~0.15–0.17 vs ~0.11 ms per expert compute)
is the price of placement-invariant numerics.
