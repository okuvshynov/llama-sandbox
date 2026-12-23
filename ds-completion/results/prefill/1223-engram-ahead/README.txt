Step 369: the engram rows of a prompt's unit copied ahead, on the engram stream.
Machine tomb, sclk 6 on the four GPUs, 2026-12-23. "base" is the build of a9b1eb1 (its engine is 0a9cec5's), "new" the
same with step 369's change.

ab.sh            the two builds in turn on a prompt from a file, --prefill-load, no draft, no cache
ab.txt           3 runs each at 6,106 and 30,504 tokens
ab-traced.txt    one run each with --trace (TRACES=1)
trace-*-30k.txt  scripts/trace_prefill.py on the two 30,504-token traces (# line 1 names the file)
