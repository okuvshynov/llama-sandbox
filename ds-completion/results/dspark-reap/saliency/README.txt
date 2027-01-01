Raw saliency logs from the 30 routing-study prompts (DS_DRAFT_SALIENCY_LOG v1).

NOT IN GIT — raw data is too large (~3.4 MB). Regenerate with:
  results/dspark-reap/collect-saliency.sh -n 256

Each .log file: one line per draft routing decision:
  layer block_pos expert_id gate_value act_norm

See ../README.txt for full details.
