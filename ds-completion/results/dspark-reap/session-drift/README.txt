Cross-turn draft expert drift study (dspark-reap session-drift)
================================================================

Question: can we approximate the oracle keep set (from the dspark-reap oracle
study, +2.3% speed at parity acceptance) by adapting --dspark-keep between
turns of a long multi-turn session, using only past turns' routing data?

The oracle study showed that per-prompt keep sets of unique experts actually
chosen (102-171 pairs of 384) give +2.3% mean speed at parity acceptance.
But the oracle uses prior knowledge (a previous run). This study asks: how
much do draft expert usage patterns drift across turns, and can past turns
predict future turns' expert needs well enough to be useful?

Data: saliency.log (NOT IN GIT — 29 MB, regenerate with collect-session.py)
— DS_DRAFT_SALIENCY_LOG v2 from one engine process running the 41-request
private session (20261227-freehand, up to 257K context), 884,655 routing
decisions. Format: layer pos block_pos expert_id gate_value act_norm
pos = global context position (n_past - 1); turn boundaries are gaps in pos.

Scripts:
  collect-session.py   replays the session with saliency logging (~46 min)
  analyze-drift.py     segments turns, computes drift, simulates strategies

Results:
  drift-analysis.json  full simulation results (all strategies, all turns)
  replay.jsonl         per-request timing from the collection run
  engine.txt           the engine's stderr from the collection run

Strategies simulated (offline, from the log):
  static       keep set from turn 1 only
  cumulative   keep set from all past turns (BEST — see step 406)
  window-K     keep set from the last K turns
  decay-α      exponential recency weighting of past turns
  oracle       per-turn top-N by frequency (upper bound, prior knowledge)

Key findings (step 406 in docs/steps.md):
  - Consecutive-turn Jaccard overlap: 0.63-0.90, mean ~0.80, stable
  - Cumulative beats static by 8-10% at every N
  - Window and decay don't beat cumulative
  - Oracle-cumulative gap (drift cost): 7% at N=48, 1% at N=192
  - At N=192 (frees 3.6 GB): 98.9% decision coverage, near-oracle

see also: ../SUMMARY.md (the main dspark-reap study), ../oracle/RESULTS.md
