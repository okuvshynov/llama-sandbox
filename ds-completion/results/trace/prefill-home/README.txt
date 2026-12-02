# Chrome traces of prompt processing with --prefill-load as of README step 219 (die 0's experts loaded onto dies 1-3 too; with --canon a
# unit's copy back issued before the next unit's experts): open a .json.gz in ui.perfetto.dev ("Open trace file").
# Step 217's traces of --prefill-load are in ../prefill-load/, the chunk path's of step 212 in ../prefill/, both unchanged.
# bin-hip/ds-completion -m $M --rt $F8 --placement placements/study30.txt [--canon] --prefill-load -f results/prefill/1201/runs/p6000.txt -n 8 --trace p6000-<canon|fast>.json
# then gzip -9. The prompt: 1,989 tokens, the plain loop on a fixed placement, no cache, no draft. Commit 7c43b41 + step 219's change
# (the commit that adds this file); sclk 6 (manual, all four cards); 2026-12-01, booted 09:48. Traced: 112.5 t/s with --canon,
# 113.3 fast (untraced in step 219: 119 and 119).
#
# p6000-<mode>.txt: scripts/trace_prefill.py on the trace (one line per layer, then the totals; --each: a block per layer).
#
# The rows are those of ../prefill-load/README.txt. "GPU 0 experts (second stream)" has a span per unit and no pairs: die 0's
# list is empty in the prompt now, the launch stays.
