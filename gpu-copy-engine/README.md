# gpu-copy-engine: a copy that waits can hold up another stream's copy

A small program and its output, on the Mac Pro 2019 with four Vega II dies (gfx906, ROCm 6.3.4,
kernel 6.10.5).

Two HIP streams that share no data and no events can still hold each other up: a copy that is
ready to go waits behind another stream's copy that is not. Whether it happens depends on **which
streams made their first copy first**. Nothing reports it and the results stay correct; only the
time changes.

It was found in [ds-completion](../ds-completion/) (`ds-completion/docs/frozen/copy-engine.md`), where it was a large part of
loads that took 30 ms instead of 3.5.

## The demo

    make
    ./engine_demo          # half a minute; no root

Stream A copies 1 MB after a 50 ms kernel. Stream B copies 1 MB and waits for nothing. Stream X only
makes one copy at the start. Every line does the same work; the lines differ in the order of the
streams' first copies, which are long done when the measurement begins.

`results/2026-12-30.txt`, the first of its two runs:

```
first copies | B's copy, ms: median and worst of 20
             | A's copy waits for nothing | A's copy waits for the kernel
     XAB     |         0.15   0.16        |          0.11   0.11
     XBA     |         0.20   0.20        |         50.15  50.15     <---
     AXB     |         0.19   0.20        |          0.11   0.14
     ABX     |         0.20   0.22        |          0.10   0.12
     BXA     |         0.15   0.16        |          0.11   0.13
     BAX     |         0.15   0.16        |          0.10   0.13
```

The second run gave the same, and so did two runs a week earlier. The engine of each copy:
`AMD_LOG_LEVEL=4 ./engine_demo 2>&1 | grep copy_engine=`

## Why

A GPU of this kind has two copy (SDMA) engines, and copies on one engine ran in the order they were
issued: one that waits for a signal holds up those behind it.

How HIP picks the engine, read in the source ([ROCm/clr](https://github.com/ROCm/clr), branch
`rocm-6.3.x`, `rocclr/device/rocm`):

- `Device::fetchSDMAMask` (`rocdevice.cpp`): the first streams that copy to or from the host get an
  engine each, until they are destroyed. With two engines, two streams.
- `DmaBlitManager::rocrCopyBuffer` (`rocblit.cpp`): an owner's copies always go to its engine, busy
  or not. Any other stream takes an engine that is free when the copy is **issued**.

So in the order X, B, A: X and B own the engines, A owns none. A's copy finds B's engine idle, takes
it, and waits there for the kernel. B's copy comes next, must use its own engine, and stands behind
A's. In the other five orders the two copies get different engines.

## What to do about it

Give the stream whose copies wait an engine of its own, by letting it copy something first.
`hsa_amd_memory_async_copy_on_engine` names the engine, but is below HIP.

## Not known

- Newer ROCm and other GPUs. With more engines, more streams may be needed before it shows.
- The driver reports 8 queues per engine (`num_sdma_queues_per_engine` in
  `/sys/class/kfd/kfd/topology/nodes/*/properties`). Whether ROCr uses one of them only: its source was
  not read.
- Whether AMD knows of it: not searched.

It was [issue 216](https://github.com/okuvshynov/llama-sandbox/issues/216).
