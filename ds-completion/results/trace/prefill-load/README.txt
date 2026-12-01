# Chrome traces of prompt processing with --prefill-load (README steps 215-217): open a .json.gz in ui.perfetto.dev ("Open trace file").
# The chunk path's traces of step 212 are in ../prefill/, unchanged.
# bin-hip/ds-completion -m $M --rt $F8 --placement placements/study30.txt [--canon] --prefill-load -f results/prefill/1201/runs/p6000.txt -n 8 --trace p6000-<canon|fast>.json
# then gzip -9. The prompt: 1,989 tokens, the plain loop on a fixed placement, no cache, no draft. Commit a7b35a1 + step 217's change
# (the commit that adds this file); sclk 6 (manual, all four cards); 2026-12-01, booted 09:48. Traced: 91.3 t/s with --canon,
# 110.7 fast (untraced in step 216: 97 and 120).
#
# p6000-<mode>.txt: scripts/trace_prefill.py on the trace (one line per layer, then the totals; --each: a block per layer).
#
# The rows:
#   steps (host)            "prompt layer L: N tokens" (one per layer, all the prompt's tokens); before it "waiting for the loads of
#                           layer L"; in it, per unit (half a chunk; A and B are the two slots of the per-token buffers, in turn)
#                           "front L<l> A unit <k> (issue)" and "back L<l> A unit <k> (experts, issue)"
#   host thread             "wait for the staged block", "engram fetch" (the two engram layers); no "CPU experts" in the prompt
#   GPU 0 main stream       "layer <l> A front" / "layer <l> A back" per unit, with the --profile groups nested, as in ../prefill/
#   GPU 0 experts (second stream), GPU 1-3 experts
#                           "experts L<l> A" per unit (args: distinct experts, pairs, tokens)
#   GPU 1-3 prompt loads (host view)
#                           "load L<l> e<e>": one expert, from the loader thread taking the request to its copies and unpack done.
#                           A layer's loads run while the layer before it computes; the last 768 are the borrowed pairs' way back
# After the prompt: 8 generated tokens, as in ../README.txt.
