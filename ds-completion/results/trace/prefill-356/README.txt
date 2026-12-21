# Step 356: Chrome traces of prompt processing with --prefill-load after step 355 (the indexer's scores from a tile of keys), with the
# trace's marks set only before work (this step). Open a .json.gz in ui.perfetto.dev ("Open trace file").
# bin-hip/ds-completion -m $M --rt $F8 --placement placements/study30.txt --canon --prefill-load -n 16 -f <prompt> --trace <name>.json, then gzip -9.
#   readme30k: prompts/ds-completion-readme-ddf9b43.md (30,504 tokens); p20000: results/prefill/1201/runs/p20000.txt (6,106 tokens).
#   The plain loop on a fixed placement, no cache, no draft. The commit that adds this file (main 5a6fd3c + step 356); sclk 6
#   (scripts/set_vega_freq.sh), fans full; 2026-12-20, booted 20:10, the model in the page cache.
# Traced: 30,504 tokens in 78.76 s (untraced in step 355: 78.42), 6,106 in 22.08 s.
#
# <name>.txt: scripts/trace_prefill.py on the trace (one line per layer, then the totals); -each.txt: with --each (a block per layer).
# before355-marks-readme30k.txt, step355-marks-readme30k.txt: the same prompt traced before this step's change of the marks, with main's
#   binary before step 355 (90.65 s traced) and with step 355's (84.48 s): the pair that shows step 355 per layer, and the marks' cost
#   (0.18 s of "attn.indexer" and of "attn.compressor" in every full-length layer; those traces, 108 MB each, are not kept).
