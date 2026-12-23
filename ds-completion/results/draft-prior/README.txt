Step 370 (issue #204): the draft-length rule's prior fades with the run's own steps.
Machine tomb, sclk 6 on the four GPUs, 2026-12-23. "base" is a worktree of 88d5041 (main),
built with make HIP=1 product; "new" is the same with the change: the fixed prior of the
verify-cost line (52 + 28 n ms, weight 3 steps) keeps its line but its weight decays 0.9 per
step, so the run's own verify steps take over.

measure.sh, measure.txt, logs/{fast,static}/
    The 8 held-out prompts once each on the base build with --spec-log: fastest settings
    (placement, draft, --spec, adaptive cache at 800/8 with --cache-wait) and the static
    placement without the cache. Logs are per-step n_verified, accepted, verify_ms, draft_ms,
    conf[0..5); measure.txt has each run's t/s, tokens per step and verify-cost fit.
replay.py, replay.txt
    Offline replay of the rule over those logs with several priors: old fixed (52 + 28 n ms,
    weight 3), today's line fixed (32.5 + 9.6 n ms), and the old or new line fading with the
    observations (0.97, or 0.9 per step as in step 370). The backoff's plain steps are
    inserted from the logged n = 0 steps. The replay only shows which steps would choose
    another n and a predicted t/s from each prompt's own verify line: it does not model the
    counterfactual verify times or the changed step sequence. It found that today's line
    fixed would make the static setting slower, while fading the old prior left static
    almost unchanged and helped the fast setting; and that even with the prompt's own verify
    line the rule still chooses fewer than 5 drafts on summary-json (the confidence head's
    expected tokens do not justify 5 there), so the issue's summary-json guess is not
    explained by the prior alone.
ab-fast.txt
    scripts/ab.py --bins base,new --prompts <all 8> --reps 3 (raw runs in data/draft-prior/ab-fast):
    the fastest settings. The new build is +3.8% on the mean of the 8 (48.41 against 46.62 t/s):
    ja-email +28.4%, tcp-udp +8.0%, zh-travel +8.0%, sql-report +1.0%, py-lru +0.4%,
    geometry -0.6%, summary-json -0.7%, cpp-matrix -2.1%. Every output the same bytes.
ab-static.txt
    scripts/ab.py --static --bins base,new --prompts <all 8> --reps 3 (raw runs in
    data/draft-prior/ab-static): the static placement without the cache. The mean is -0.4%
    (30.58 against 30.70 t/s, inside the repeats' spread): tcp-udp +2.8%, cpp-matrix +0.7%,
    ja-email +0.5%, sql-report -0.2%, py-lru -0.5%, geometry -0.8%, summary-json -2.2%
    (one repeat of base was 39.03 against 36.8; the other two -0.3% and -0.6%), zh-travel
    -3.6% in all three repeats. Every output the same bytes.
check-default.txt
    scripts/check.py default of the new build.
check-speed.txt
    scripts/check.py speed --store of the new build (commit 46627eb): mean 48.80 t/s against
    46.94, every output the stored bytes; the baseline, history and README status are updated.
    The prefill run also stored p6000 149.03 t/s (was 144.42; this change does not touch
    prefill). results/timing/step.txt and docs/timing.md were rerun after it.
