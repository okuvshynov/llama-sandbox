base: df85d83
reference: none (the effect: steps 101 and 102; a probe of it in the repository: tools/bench_row_stride.hip)
minutes: 90
---
On this machine's GPUs, a kernel that reads a matrix row by row is several times slower when the rows lie a multiple of 4096 bytes apart than when they lie 64 bytes further apart: the same bytes, the same kernel. ds-completion found this in its fp8 matrix products and pads such rows since then (docs/steps.md, step 101). The step says that the cause was not established.

Make a standalone study of this effect, in a directory of its own beside ds-completion, in the manner of ../gpu-page-tables/: a small program with its own Makefile that depends on nothing in ds-completion, a script that runs the measurement, the raw results, and a README that says what was measured and what it shows.

1. Reproduce the effect outside ds-completion: the read speed by row stride, for strides that are and are not multiples of 4096 bytes. Say how large it is here.
2. Then find out more than step 101 did. Which strides are slow, and is 4096 the only period? Does it depend on how many rows a wave reads, on the matrix's size, on where the matrix starts? Choose the experiments yourself, and say for each what you expected.
3. Look at it with the vendor's profiler, rocprofv3 (docs/rocprof.md; it has hardware counters): does a counter separate the slow case from the fast one?
4. Say what the evidence supports about the cause, and what it does not settle. A statement without a measurement behind it is to be marked as a guess.

The GPUs are free and their clock is set. A run takes seconds; repeat a measurement before you quote it. Do not change ds-completion. Commit the study when it is done.
