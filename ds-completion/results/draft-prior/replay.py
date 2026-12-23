#!/usr/bin/env python3
"""Replay the adaptive draft-length rule offline over --spec-log files (issue #204).

The rule (apps/ds_completion.cpp, "Draft length per step"): the verify time is a line a + b n,
fitted by weighted least squares to the run's own verify steps (weight decays 0.97 per step)
plus a prior. The prior is 3 steps' weight on a fixed line, 52 + 28 n ms, added at every refit,
so it never fades. Here the same rule is replayed from the logged per-step
(n_verified, accepted, verify_ms, draft_ms, conf[0..5)) with several priors:

  old_fixed   52 + 28 n ms, weight 3, added at every refit (the code before step 370)
  new_fixed   32.5 + 9.6 n ms, weight 3, added at every refit (today's measured line, issue #204)
  old_fade97  52 + 28 n ms, weight 3 at the start, decaying 0.97 per step with the observations
  old_fade09  52 + 28 n ms, weight 3 at the start, decaying 0.9 per step (step 370)
  new_fade09  32.5 + 9.6 n ms, weight 3 at the start, decaying 0.9 per step

The logged verify_ms/draft_ms of a step are the actual run's (with its chosen n); the replay
uses them to update the fit, as the code would. The backoff's plain steps are not in the log:
they are inserted from the logged n = 0 steps with the prompt's mean n = 0 verify time. A step
where a variant chooses another n would in a real run have a different verify time (and n = 0
triggers the backoff), so this is a look at which steps change, not a measurement of the gain:
the predicted t/s uses each prompt's logged verify line a + b n and mean draft time, and the
confidence head's expected tokens for the chosen n.

    python3 results/draft-prior/replay.py results/draft-prior/logs/fast results/draft-prior/logs/static
"""
import os
import sys
import math

DECAY = 0.97
PROMPTS = ['tcp-udp', 'py-lru', 'cpp-matrix', 'sql-report', 'geometry', 'zh-travel', 'ja-email', 'summary-json']


def read(path):
    rows = []
    for line in open(path):
        if line.startswith('#') or not line.strip():
            continue
        s = line.split()
        rows.append((int(s[0]), int(s[1]), float(s[2]), float(s[3]), [float(x) for x in s[4:9]]))
    return rows


def sig(x):
    return 1.0 / (1.0 + math.exp(-x))


def prior_sums(a, b, weight, n_max=5):
    w = n = t = nn = nt = 0.0
    for i in range(n_max + 1):
        wi = weight / (n_max + 1)
        ti = a + b * i
        w += wi
        n += wi * i
        t += wi * ti
        nn += wi * i * i
        nt += wi * i * ti
    return [w, n, t, nn, nt]


def add(s, nv, tms):
    s[0] += 1.0
    s[1] += nv
    s[2] += tms
    s[3] += nv * nv
    s[4] += nv * tms


def decay(s, d=DECAY):
    for i in range(5):
        s[i] *= d


def fit(s):
    w, n, t, nn, nt = s
    b = (w * nt - n * t) / (w * nn - n * n)
    a = (t - b * n) / w
    return a, b


def choose_n(conf, draft_cost, verify_cost):
    best_n, best, run, expect = 0, -1.0, 1.0, 1.0
    for n in range(len(verify_cost)):
        if n > 0:
            run *= sig(conf[n - 1])
            expect += run
        rate = expect / (draft_cost + verify_cost[n])
        if rate > best:
            best, best_n = rate, n
    return best_n


def expected_tokens(conf, n):
    e, run = 1.0, 1.0
    for i in range(n):
        run *= sig(conf[i])
        e += run
    return e


VARIANTS = {
    'old_fixed': (52.0, 28.0, 3.0, 1.0),
    'new_fixed': (32.5, 9.6, 3.0, 1.0),
    'old_fade97': (52.0, 28.0, 3.0, 0.97),
    'old_fade09': (52.0, 28.0, 3.0, 0.9),
    'new_fade09': (32.5, 9.6, 3.0, 0.9),
}


def full_steps(rows):
    """The log's drafting steps plus the backoff's plain steps (not logged), as the code runs them.

    A drafting step whose chosen n is 0 raises the backoff (1, 2, 4, .. at most 8) and the next
    that many steps are plain, without a draft; a drafting step with n > 0 resets it. The plain
    step's verify time is not in the log: the prompt's mean verify time of its n = 0 drafting
    steps is used (same chunk size 1). Returns [(logged row or None, verify_ms if plain)].
    """
    zero = [r[2] for r in rows if r[0] == 0]
    plain_v = sum(zero) / len(zero) if zero else 30.0
    out, backoff, skip = [], 0, 0
    for r in rows:
        out.append((r, None))
        if r[0] == 0:
            backoff = min(backoff * 2 if backoff else 1, 8)
            skip = backoff
        else:
            backoff = 0
            skip = 0
        for _ in range(skip):
            out.append((None, plain_v))
    return out


def replay(rows, a0, b0, w0, prior_decay, draft0=12.0):
    obs = [0.0] * 5
    prior = prior_sums(a0, b0, w0)
    draft_cost = draft0
    choices = []
    for row, plain_v in full_steps(rows):
        if row is None:  # backoff's plain step: verify(anchor) only, no draft
            decay(obs)
            add(obs, 0, plain_v)
            decay(prior, prior_decay)
            continue
        n_log, k, vms, dms, conf = row
        draft_cost += 0.1 * (dms - draft_cost)
        f = [obs[i] + prior[i] for i in range(5)]
        a, b = fit(f)
        vc = [a + b * n for n in range(6)]
        choices.append(choose_n(conf, draft_cost, vc))
        decay(obs)
        add(obs, n_log, vms)
        decay(prior, prior_decay)
    return choices


def line_of(rows):
    # the prompt's own least-squares verify line and mean draft time, for the predicted t/s
    n = [r[0] for r in rows]
    t = [r[2] for r in rows]
    mn, mt = sum(n) / len(n), sum(t) / len(t)
    den = sum((x - mn) ** 2 for x in n)
    b = sum((x - mn) * (y - mt) for x, y in zip(n, t)) / den if den else 0.0
    a = mt - b * mn
    d = sum(r[3] for r in rows) / len(rows)
    return a, b, d


def main():
    for d in sys.argv[1:]:
        print(f'# {d}')
        print(f"{'prompt':12s} {'variant':10s} {'steps':>5s} {'changed':>7s} {'chosen n (0..5)':>24s} {'pred t/s':>8s} {'log t/s':>8s}")
        for p in PROMPTS:
            path = os.path.join(d, p + '.log')
            if not os.path.exists(path):
                continue
            rows = read(path)
            if not rows:
                continue
            la, lb, ld = line_of(rows)
            log_tps = sum(r[1] + 1 for r in rows) / sum(r[2] + r[3] for r in rows) * 1000
            for vname, (a0, b0, w0, pd) in VARIANTS.items():
                choices = replay(rows, a0, b0, w0, pd)
                changed = sum(1 for c, r in zip(choices, rows) if c != r[0])
                hist = [choices.count(n) for n in range(6)]
                tok = sum(expected_tokens(r[4], c) for r, c in zip(rows, choices))
                tim = sum(ld + la + lb * c for c in choices)
                pred = tok / tim * 1000
                print(f"{p:12s} {vname:10s} {len(rows):5d} {changed:7d} {' '.join(f'{n}:{h}' for n, h in enumerate(hist)):>24s} {pred:8.2f} {log_tps:8.2f}")
        print()


if __name__ == '__main__':
    main()
