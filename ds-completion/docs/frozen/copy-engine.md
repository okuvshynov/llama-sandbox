# A copy that waits holds up another stream's copy (2026-12-24)

**The demo without the engine:** [gpu-copy-engine](../../../gpu-copy-engine/), with the cause as read in HIP's source and what is not known.

A die has two copy engines, and HIP gives them out by the order of the streams' first copies. A copy that waits for an event
holds up the copies issued after it on the same engine, whatever stream they are of. Nothing reports it, and the outputs are the same.

## Where the engine met it

- **Step 372**, a long prompt's shared expert on the other dies. One more copy at the start put the other dies' rows behind the next unit's input: a
  unit took 22.5 ms. A stream of its own for the weights slowed the loads of experts from 3.5 ms to 30; with the engines apart they still took
  twice as long, for a reason not looked into.
- **Step 376**, the split output head: two versions uploaded the matrix on the wrong stream, which took an engine for good; generation was 2.3% slower
  with the first.
- **Step 380**, a long prompt after a short first request: the stream that brings the other dies' rows home had no engine of its own. It
  copies once at startup now: 61.0 -> 54.3 s for 30,507 tokens.

## What holds in the engine

The rule, how a trace shows it broken, and where the order is set: [prefill.md](../prefill.md), "Looking at it", under "Slow loads"; the code is
`setup_shared_away` in `src/rt_prefill_load.cpp`.
