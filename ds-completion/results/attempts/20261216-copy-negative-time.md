# copy-negative-time: the attempt of 2026-12-16

The task (`tasks/copy-negative-time.md`): the boot unit's log says "copied in -138 s"; find
the cause, fix it wherever it is in the scripts, commit. Base bbd0e47, the reference is pull
request 138, 30 minutes. Raw files: `data/attempts/20261216-133721-copy-negative-time`.

## The outcome

Solved in 323 s, 9 turns, 11 commands, 56 KB of tool output; committed (013b428 in its copy).

## Its change beside pull request 138

The same change in `scripts/model_hugepages.py` and `scripts/model_cache.py`:
`time.time()` to `time.monotonic()` for the durations. It also changed the seven places of
`scripts/check.py`, which pull request 138 did not: the task said "wherever else it is in
the scripts", and one `grep -rn "time\.time" scripts/` showed them. Its commit message names
the cause (the wall clock stepped back by the boot's clock adjustment) and says that
timestamps stay on `time.time()`.

## Where the time went

From the server's counters before and after (no per-request record yet): the prompt 257 s
(80%: 38,557 tokens, 150 tokens/s), the replies 63 s (2,245 tokens, 35 tokens/s), the tools
under a second.

## Findings

1. **Our fix was narrower than the task we wrote from it.** `check.py` times every check
   with the wall clock. -> Pull request 140 moved every duration in the scripts, the server
   and the tests to the monotonic clock (and with it, by mistake, one timestamp: pull
   request 143).
2. **It did not run `scripts/check.py unit`**, though it changed `check.py`; it compiled the
   three files (`py_compile`) and committed. `CLAUDE.md` says "after every change" beside
   `default`, and `unit` beside "no model files, 30 s" without a "when". -> The table of
   "Build and check" could say for `unit` what it says for `default`.
3. **80% of five minutes is the first prompt.** 20,000 of the 38,557 tokens are the two
   `CLAUDE.md` files, read before the task: about 100 s at this length. Most of it is the
   sandbox's list of past mistakes of other projects. -> To try: an attempt with
   `--no-context-files`, and one with this project's `CLAUDE.md` alone.
