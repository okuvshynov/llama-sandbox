Step 351: a layer's prompt loads to the die with the least expected use (not kept).

load-by-use.patch    the change (against commit 4ab5fa6); DS_LOAD_IN_TURN=1 is the dies in turn
spread.py            per layer, from two traces: the spread of pairs over dies 1-3, die 0's wait
spread.txt           its output; the header has the commands
layers-in-turn.txt   scripts/trace_prefill.py --layers on the trace with DS_LOAD_IN_TURN=1
layers-by-use.txt    the same, by expected use
