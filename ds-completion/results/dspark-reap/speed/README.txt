Speed test: --dspark-keep with fastest settings, 3 held-out prompts, 300 tokens each.
Date: 2026-12-31, sclk 6, release 1214, commit c45cace.

Raw test output (test-*.err, test-*.out) is NOT IN GIT — regenerate with speed-test.sh.

config     cpp-matrix  py-lru  summary-json  mean   vs base
baseline   58.02       56.38   56.65         57.02  -
sum-192    58.58       55.21   57.82         57.20  +0.3%
freq-48    46.73       47.73   50.10         48.19  -15.5%

Conclusion: freeing draft expert memory does not improve speed (confirms step 125).
sum-192 frees 3.6 GB at parity — pure option value. freq-48's acceptance loss
dominates any memory benefit. Draft time/step unchanged (5.5-6.0 ms) — dense
layers and attention dominate, not routed experts.
