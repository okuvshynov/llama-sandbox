# Chrome traces of prompt processing with --prefill-load as of README step 228 (the residual stream's copies beside the compute, the many-input
# fp8 kernel on step 104's layout, the attention core at 64 tokens per launch with its second partial kernel): open a .json.gz in
# ui.perfetto.dev ("Open trace file"). Step 219's traces are in ../prefill-home/, step 217's in ../prefill-load/, the chunk path's of step 212
# in ../prefill/, all unchanged.
# bin-hip/ds-completion -m $M --rt $F8 --placement placements/study30.txt [--canon] --prefill-load -f results/prefill/1201/runs/<p6000|p20000>.txt -n 8
#   --trace <prompt>-<canon|fast>.json, then gzip -9. The prompts: 1,989 and 6,106 tokens (the longer one with --canon only), the plain loop on a
# fixed placement, no cache, no draft. Commit c65cae5 (written by README step 229's commit); sclk 6 (manual, all four cards); 2026-12-02 13:50,
# booted 2026-12-01 09:48. Traced: 132.4 t/s with --canon and 133.6 fast at 1,989 tokens, 184.7 with --canon at 6,106 (untraced in step 228:
# 134, not rerun, 202.7).
#
# <prompt>-<mode>.txt: scripts/trace_prefill.py on the trace (one line per layer, then the totals; --each: a block per layer).
# The rows are those of ../prefill-load/README.txt.
