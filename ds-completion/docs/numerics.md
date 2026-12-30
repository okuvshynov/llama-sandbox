# Numerics: operand types, how they map to the GPUs, and accumulation

Short version: every product is exact. fp8 x fp8 (the dense part) is multiplied as fp16 pairs and
accumulated in fp32; fp4 x fp8 (the routed experts) is summed in integers, exactly, over each
block of 32, and then in fp32 in a fixed order. Results differ from "fp32 after dequantization"
only by summation order.

## What the hardware has (Vega II = gfx906)

- No fp8 or fp4 hardware, and no bf16 math.
- fp32 FMA: ~14 TFLOPS per die.
- Packed fp16: 2x the fp32 rate.
- `v_dot2_f32_f16`: two fp16 x fp16 products summed into an fp32 accumulator, one instruction.
- `v_dot4_i32_i8`: int8 dot products (the routed experts).

## Why fp8/fp4 can be exact on fp16 hardware

Every e4m3 value is exactly representable in fp16 after a power-of-two shift, so decoding is a
bit operation: the code's sign goes to bit 15 and its other seven bits to bits 13-7, and the pattern read as fp16 is
the value x 2^-8 (subnormals included; `e4m3x4_to_half2x2` in `src/fp8_gemv.hip`).
(The routed experts, fp4 x fp8, are summed in integers instead: "Routed experts" below.)

An fp16 x fp16 product has at most 22 significant bits, so it is exact in fp32. Block scales are
powers of two (e8m0 / ue8m0), applied in fp32, also exactly.

## Per operation

| operation | weights | activations | multiply | accumulate |
|---|---|---|---|---|
| dense linears (attention q / kv / out, shared expert, engram, indexer q) | fp8 e4m3, ue8m0 scale per 32x32 block | fake-quantized to e4m3, ue8m0 scale per 32 | fp16 pairs via `v_dot2_f32_f16`, exact | fp32 per 32-block, then x both scales; fp32 across blocks and lanes |
| routed experts, GPU (`src/fp4_moe.hip`) and CPU (`src/canon_dot.cpp`, `src/cpu_moe.cpp`, AVX-512) | fp4 e2m1 as signed bytes 2 w, e8m0 scale per 32 | e4m3, ue8m0 scale per 32, as three signed 7-bit digits of 2^9 x | int8 (`v_dot4_i32_i8`, `vpdpbusd`), exact | int32 per 32-block, exact; then fp32 x both scales, across blocks in 16 lanes and a fixed tree |
| hyper-connection mixes, router | fp32 | fp32, not quantized | fp32 FMA | fp32; split-K partials summed in a fixed order |
| compressor, indexer keys | bf16 in the file, converted to fp32 at load | fp32 | fp32 FMA | fp32 |
| indexer weights projection, output head | bf16, widened to fp32 in the kernel | fp32 | fp32 FMA | fp32 |
| attention scores, softmax, P x V | window KV: fp8-representable values; compressed KV and indexer q/k: fp4-representable (stored as fp32) | fp32 | fp32 | fp32 |
| norms, RoPE, Sinkhorn, swiglu, router scoring | - | fp32 | fp32 | fp32 |

Fake quantization (the reference's rounding points): activations before every fp8/fp4 GEMM
(e4m3, ue8m0 per 32); window KV (fp8); compressed KV (fp4 with an e4m3 scale per 16); indexer
q/k (fp4, e8m0 per 32).

The draft (`src/dspark.cpp`) uses the same kernels.

## Routed experts

Every expert's output has the same bits on any die and on the CPU: `src/canon_dot.h` has the specification of the
products and their sum, `src/canon_math.h` that of the activation. A token's experts are added in the router's order.
So the output does not depend on where an expert runs, and the adaptive cache can move experts while decoding. (Why these are the only
numerics, and what they cost: steps 365 and 366.)

## Why fp16 and not fp32 for the dense fp8 weights

- **The results are the same:** the products are exact either way.
- **Fewer instructions:** `v_dot2` does two multiply-adds per instruction, and fp16 needs fewer
  bit operations to decode.
- **Less to read:** 1 byte per weight instead of 2 (fp16) or 4 (fp32), with a cheap decode.

## Against the official model

The reference prescribes the same fake-quantization points, and fp8 matmuls with fp32 accumulation (fp8 tensor cores on
newer GPUs). It computes the rest in bf16, where we have fp32; its fp32 variant ([testing.md](testing.md), "Terms")
differs from us by the summation order alone.

What the differences come to (step 365):

| compared with | a layer's output, given the reference's input: relative error, median and largest | the top token, end to end |
|---|---|---|
| the fp32 variant, 12 tokens | 1.2e-5, 1.4e-2 | the same in 5 of 5 steps |
| the real one, 202 and 1,102 tokens | 2.3e-2, 1.6e-1 | the same in 14 of 14 |
| the real one, 20,002 tokens | | the same in 7 of 9, both misses near ties |

Fp8 rounding magnifies the last bits: a value that lies near the middle of two fp8 steps goes to the other one, 6 to 12% away.
