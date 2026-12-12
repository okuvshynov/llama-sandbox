# results/launches: step 324, what the home die's kernel launches cost in generation, and what fusing small kernels could give
# commit 848a1de (the engine of 2cc224a), sclk 6, 2026-12-11; kernel 6.10.5-1-t2-jammy, ROCm 6.3.4 (rocprofiler-sdk 6.3.4)
# the model on 2 MiB pages of the hugetlb pool (step 323: DS_MODEL=/dev/hugepages/ds/<the first shard>)

The runs, for P in cpp-matrix and tcp-udp (results/spec-heldout/prompts.txt), from the ds-completion directory:

  . scripts/fastest.sh
  RUN=("${FASTEST[@]}" --cache-wait --chat -n 300 -p "<the prompt's text>")
  "${RUN[@]}"                                                                                   plain-P.err.txt
  /opt/rocm-6.3.4/bin/rocprofv3 --kernel-trace --stats -d prof-P -o k --output-format csv -- "${RUN[@]}"     traced-P.err.txt
  results/launches/launches.py prof-P/k_kernel_trace.csv 300                                    P.txt

The traced run's stdout is the plain run's, byte for byte, for both prompts. The traces are not stored (36 and 67 MB).

                 plain       traced      verify steps (plain, traced)
  cpp-matrix     56.20 t/s   51.71 t/s   66, 65
  tcp-udp        40.02 t/s   36.21 t/s   144, 137

bench-launch.txt   bin-hip/bench-launch (step 49's): empty and small kernels back to back
chain.cpp, chain.txt   K small kernels in a row against one kernel doing the same K passes, untraced:
                   /opt/rocm-6.3.4/bin/hipcc -std=c++17 -O3 --offload-arch=gfx906 results/launches/chain.cpp -o chain && ./chain
                   Columns: floats per pass, iterations per float (the op's work), K; the K kernels' host submit and
                   time until done per chain, us; the fused kernel's; the difference per launch removed.
                   The rows of 131,072 floats are 512 blocks of 256: step 102's 48 us for a launch that fills the wave slots.
                   The rows of 512 iterations: the fused kernel is slower than the separate ones (not looked into; not used).
