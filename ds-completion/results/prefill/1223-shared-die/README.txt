# Step 372: a long prompt's shared expert on the other dies. 2026-12-23, sclk 6, the model in the page cache; before = b1bd4ee.
bench.txt             tools/bench_shared_die.cpp
bench-one-engine.txt  the same with the rows' copies on the copy engine of die 0's main stream (ENGINES=same)
ab.sh                 builds in turn, plain or with the settings of scripts/fastest.sh
ab.txt                the change as kept, plain, 3 runs each
ab-fastest.txt        the same with the fastest settings, 2 runs each
ab-first.txt          an earlier form: every layer, the engines left to chance (1,989 tokens 4% slower)
units.py              a unit's times from a trace; units.txt: the traces of the step (data/shared-die/, not in git)
