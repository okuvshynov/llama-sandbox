DSpark saliency study (REAP-style expert pruning): raw routing decision logs from the
draft model, one file per prompt of prompts/routing-study.tsv (30 prompts).

Produced by: results/dspark-reap/collect-saliency.sh -n 256
Commit: bbb87ab (DS_DRAFT_SALIENCY_LOG)
Date: 2026-12-31, sclk 6 (manual), release 1214
Model: DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL, draft dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf
Settings: --spec --spec-n 5 -n 256 -t 16, no placement, no cache

Raw data (saliency/*.log, *.err, *.txt) is NOT IN GIT — regenerate with collect-saliency.sh.
Each .log file: one line per draft routing decision:
  layer block_pos expert_id gate_value act_norm
Header lines start with #. 45 lines per draft call (3 layers x 5 positions x 3 experts).

Each .txt: the generated completion. Each .err: stderr (timings, verify steps, acceptance).

Purpose: compute per-expert saliency = mean(gate_value x act_norm) for REAP-style
pruning, compare with routing-frequency ranking (steps 124-125).
