# DSpark expert pruning study (dspark-reap)

Branch: `ds-dspark-reap-study`
Date: 2026-12-31
Question: can REAP-style saliency-based pruning of DSpark draft experts
outperform frequency-based pruning? And can we free draft expert memory
without speed cost?

## Background

The DSpark draft has 384 routed experts (3 layers x 128), 7.2 GB on GPU 0.
Steps 124-125 tested frequency-based pruning: keeping fewer experts costs
acceptance rate, and freeing the memory gave -0.7% mean end-to-end (no gain).
Step 125 left open: "Requantizing could still pay through a faster draft."

Cerebras REAP (Router-weighted Expert Activation Pruning) uses saliency =
router gate value x activation norm, claiming it identifies high-contribution
experts that frequency misses. This study tests that hypothesis on DSpark.

## Method

1. **Data collection**: `DS_DRAFT_SALIENCY_LOG` logs per routing decision:
   layer, block_pos, expert_id, gate_value, act_norm. Collected on the 30
   routing-study prompts (same set as study30 placement), 256 tokens each,
   --spec-n 5. 120,375 routing decisions, 281 distinct (layer, expert) pairs
   observed of 384 possible.

2. **Ranking methods compared**:
   - frequency: count of times each pair was chosen (step 124 criterion)
   - mean saliency: mean(gate_value x act_norm) — REAP's formula
   - sum saliency: sum(gate_value x act_norm) — frequency-weighted

3. **Evaluation**: 8 held-out prompts (no training on validation data),
   --spec-n 5, router bias masking via DS_DRAFT_KEEP. 128 runs total.

4. **Feature**: `--dspark-keep FILE` — load only listed draft experts into
   pool slots, with k_remap_ids kernel mapping router IDs to compacted slots.

## Findings

### 1. Mean saliency underperforms frequency

| N | freq | mean_sal | sum_sal |
|---|------|----------|---------|
| 242 | 3.047 | 2.943 | 3.047 |
| 192 | 2.855 | 2.859 | 2.881 |
| 144 | 2.690 | 2.686 | 2.620 |
| 96 | 2.375 | 2.316 | 2.386 |
| 48 | 2.004 | 1.716 | 1.954 |

(mean accepted/step across 8 held-out prompts; baseline all = 3.042)

Mean saliency is worst at every N. At N=48 it is -43.6% vs baseline,
vs frequency's -34.1%.

### 2. Root cause: noisy tail

Diagnostics (diagnostics.py): saliency top-N includes experts chosen as
few as 1-2 times in training data (min count 1 at N=192, vs 55 for
frequency). Mean(gate*norm) doesn't account for sample size — a rare
expert with one high observation ranks above frequently-chosen ones.

Split-half reliability: saliency rho=0.645 vs frequency rho=0.788.

### 3. Sum saliency fixes the tail but doesn't beat frequency

sum(gate*norm) naturally weights by frequency. At N=48: 79% overlap
with frequency (vs 27% for mean), 66% coverage (vs 24%), min 214
samples (vs 10). But evaluation shows sum ≈ freq (differences within
+/-3%, alternating sign) — the saliency signal adds little beyond
frequency for this draft.

### 4. --dspark-keep feature works

- Absent: bit-identical to current engine (verified)
- Present: loads only listed experts, frees 18.8 MB per pruned expert
- Requires --placement (expert pool on home die)
- Bug found and fixed: k_remap_ids was remapping garbage stride entries
  -> GPU memory fault. Fixed by remapping only valid entries per row.

### 5. Freeing memory does not improve speed (confirms step 125)

Full 8-prompt speed test, fastest settings:
- sum-192 (frees 3.6 GB): 52.03 t/s vs baseline 53.11 (-2.0%)
- Excluding ja-email (Japanese, -19.7% outlier): +0.1% (identical)
- freq-48 (frees 6.3 GB): -15.5% (acceptance loss dominates)

Draft time/step unchanged (5.5-6.0 ms) — dense layers and attention
dominate, not routed experts. Home die slots are not the bottleneck.

## Conclusion

REAP-style saliency pruning does not outperform frequency-based pruning
for the DSpark draft. The sum formulation fixes the noisy tail problem
but provides no advantage over plain frequency. Freeing draft expert
memory does not improve generation speed.

The `--dspark-keep` feature is kept: it provides a clean, configurable
memory/acceptance tradeoff (sum-192 frees 3.6 GB at parity for 7 of 8
prompts). The freed memory is option value — available if the engine
ever evolves to make home-die memory scarce.

## Files

- `saliency/` — raw saliency logs (30 prompts)
- `saliency_rank.py` — ranking computation (freq/mean/sum)
- `diagnostics.py` — split-half reliability, sample count analysis
- `keep-sets/` — generated DS_DRAFT_KEEP files
- `eval/` — 128 evaluation runs (JSON records + summary)
- `speed/` — speed test scripts and results
- `oracle/` — per-prompt oracle keep sets (+2.3% speed at parity)
- `session-drift/` — cross-turn drift study (step 406): can past turns
  predict the next turn's expert needs? Cumulative adaptation beats static
  by 8-10%; at N=192, 98.9% decision coverage (near-oracle)
- `collect-saliency.sh` — data collection script
- `evaluate.sh` — evaluation sweep script
