# Chrome traces of prompt processing (README step 212): open a .json.gz in ui.perfetto.dev ("Open trace file")
# bin-hip/ds-completion -m $M --rt $F8 --placement placements/study30.txt [--canon] -f results/prefill/1201/runs/p6000.txt -n 8 --trace p6000-<canon|fast>.json
# then gzip -9. The prompt: 1,989 tokens (the first 6,000 bytes of prompts/ds-completion-readme-ddf9b43.md), the plain loop on a
# fixed placement, no cache, no draft. Commit c9b069e + step 212's change (the commit that adds this file); sclk 6 (manual, all four
# cards); 2026-12-01, booted 09:48, the page cache whole. Traced: 66.6 t/s with --canon, 89.4 fast (untraced in step 211: 68-69, 96-101).
#
# p6000-<mode>.txt: scripts/trace_prefill.py on the trace, with --layers (chunk 0 by layer and half).
#
# The rows, for a prompt chunk (generation's: ../README.txt). A chunk runs as two halves, A and B (README step 38):
#   steps (host)            "prompt chunk: N tokens at P"; in it, per layer and half, "front L<l> A (issue)" (the host issuing
#                           the layer's front to die 0) and "back L<l> A (CPU experts, issue)" (the CPU's experts, then the back)
#   host thread             "CPU experts L<l> A" (args: distinct experts, pairs, tokens) with its phases nested (cpu.inputs,
#                           cpu.gate_up, cpu.act, cpu.down), "issue the CPU rows' copy", "wait for the staged block", "engram fetch"
#   GPU 0 main stream       "layer <l> A front" and "layer <l> A back", each with its --profile groups nested ("attn.core L<l> A", ...);
#                           a back starts with die 0's wait for the CPU's experts ("ffn.wait_for_cpu_experts L<l> A")
#   GPU 0 experts (second stream), GPU 1-3 experts
#                           "experts L<l> A": the die's routed experts of the half (args: distinct experts, pairs, tokens); the
#                           span is the copy in and the kernel, and without --canon also the copy back
# Die 0's times are placed on the host's clock as in generation since this step (the host's wait for each half's staged
# block); before it a chunk used the time its first group was issued.
# The attention's compressor and indexer run token by token, so "attn.compressor" and "attn.indexer" are ~152,000 short
# spans of the 170,000 in a file.
