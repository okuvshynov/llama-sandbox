# step 371: why the 1,989-token prompt of scripts/check.py speed moves between 144 and 151 t/s. 2026-12-23, d5fde4e, sclk 6, an evening after a boot.
levels.py         one run per process, with the loader threads' cores set from outside; the traces and settings by --extra
in_process.py     the prompt again and again in one process (--requests keep=0); --spin: other cores kept busy every second time
by_die.py         a load's time by die from levels.py's traces
bench_staging.cpp (build.sh) the loads alone through many sets of pinned buffers, each set twice
timers.patch      the scratch build's timers in the loader (not kept): a load, the CPU's copy in it, the wait for a free buffer
a.txt             the threads free, pinned, crowded, one per core: 4 runs each, in turn
b.txt, b-by-die.txt   12 runs with traces
c.txt             4 processes of 7 prompts, with timers
d.txt             15 prompts in one process, 4 other cores busy during the odd ones, with timers
e.txt             the fastest settings (direct loads), 7 processes
staging.txt       bench_staging: 20 sets of the engine's buffers, 20 on 2 MB pages
