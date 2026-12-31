DSpark REAP-style pruning evaluation: saliency vs frequency keep-sets on the 8 held-out
prompts (results/spec-heldout/prompts.txt).

Produced by: results/dspark-reap/evaluate.sh
Commit: b3b1bbb (DS_DRAFT_KEEP re-implemented)
Date: 2026-12-31, sclk 6 (manual), release 1214
Settings: --spec --spec-n 5 -t 16, no placement, no cache, no --canon
Keep-sets: results/dspark-reap/keep-sets/{freq,sal}-N.txt (from saliency_rank.py,
trained on the 30 routing-study prompts — no training on validation data)

Configs: all (384 experts, baseline), freq-N and sal-N for N in {242, 192, 144, 96, 48}.
Each config directory has per-prompt .json (record), .out (completion), .err (stderr).
summary.txt has the aggregated results.

Key finding: frequency >= saliency at every N. At N=192/144 they are equivalent;
at N=48 frequency is clearly better (-34% vs -44% accepted/step vs baseline).
The REAP hypothesis (saliency finds high-contribution experts frequency misses)
is not supported for this draft model. Diagnostics (diagnostics.py) show the
saliency ranking has a noisy tail: top-N includes experts chosen as few as 1-2
times in the training data.
