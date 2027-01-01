#!/usr/bin/env python3
"""Two --trace files side by side: each span's total time in generation, per step.

    scripts/trace_compare.py OLD.json[.gz] NEW.json[.gz]
    scripts/trace_compare.py --self-test       made-up traces, no GPU

Generation is what lies between the prompts: from the first draft, verify or plain decode step after a prompt to the
end of the last one before the next prompt, so a trace may hold many requests. A step is a verify step or a plain
decode step. A span counts where it starts. Names lose their layer, counts and numbers of tokens ("verify 3 tokens"
counts as "verify"); "layer N" counts as "layer". Spans of several dies are added up ("experts", "load"), but the
other dies' parts of the head are a line of their own. Lines under 0.5 ms in both are left out.
"""
import bisect
import collections
import gzip
import json
import os
import re
import sys
import tempfile

STEPS = 3  # the row of the host's steps (src/rt_trace.cpp)
STEP = re.compile(r"verify \d+ tokens$|decode$|decode \(no logits\)$")
REPLY = re.compile(STEP.pattern + r"|draft$|commit \d|after ")
PROMPT = re.compile(r"prompt |front L|back L|submit the loads|waiting for the loads|decode \(the prompt's last token\)")


def plain(name):
    name = re.sub(r" L\d+( e\d+)?( [AB])?$", "", name)
    return re.sub(r"^(verify|commit|layer|draft layer) \d.*", r"\1", name)


def generation(ev):
    """the stretches of generation (start, end), and their number of steps"""
    out, steps, open_ = [], 0, False
    for e in sorted((e for e in ev if e["tid"] == STEPS), key=lambda e: e["ts"]):
        if PROMPT.match(e["name"]):
            open_ = False
        elif REPLY.match(e["name"]):
            if not open_:
                out.append([e["ts"], e["ts"]])
                open_ = True
            out[-1][1] = max(out[-1][1], e["ts"] + e["dur"])
            steps += bool(STEP.match(e["name"]))
    return out, steps


def spans(path):
    with (gzip.open(path) if path.endswith(".gz") else open(path)) as f:
        d = json.load(f)
    ev = [e for e in (d["traceEvents"] if isinstance(d, dict) else d) if e.get("ph") == "X"]
    stretches, steps = generation(ev)
    if not steps:
        sys.exit(f"{path}: no generation in it")
    starts = [s[0] for s in stretches]
    tot = collections.Counter()
    for e in ev:
        i = bisect.bisect(starts, e["ts"]) - 1
        if i >= 0 and e["ts"] < stretches[i][1]:
            n = plain(e["name"])
            if e["tid"] >= 10 and n.endswith("head"):
                n += ", the other dies"
            tot[n] += e["dur"]
    return steps, tot


def main(old, new):
    (n0, a), (n1, b) = spans(old), spans(new)
    print(f"# ms per step in generation: {old} ({n0} steps) vs {new} ({n1} steps)")
    print(f"{'span':34s} {'old':>9s} {'new':>9s} {'change':>9s}")
    for n in sorted(set(a) | set(b), key=lambda n: -a[n]):
        x, y = a[n] / 1e3 / n0, b[n] / 1e3 / n1
        if max(x, y) >= 0.5:
            print(f"{n[:34]:34s} {x:9.2f} {y:9.2f} {y - x:+9.2f}")


def self_test():
    """one request, and the same twice with a longer prompt between: per step nothing may differ"""
    def trace(requests):
        ev, t = [], 0

        def span(tid, at, ms, name):
            ev.append({"ph": "X", "pid": 1, "tid": tid, "ts": at * 1e3, "dur": ms * 1e3, "name": name})
        for prompt_ms in requests:
            span(STEPS, t, prompt_ms, "prompt layer 0: 900 tokens")
            span(2, t, prompt_ms, "layer 0 A front")
            t += prompt_ms
            span(STEPS, t, 20, "decode (the prompt's last token)")
            span(2, t, 20, "layer 0")
            t += 20
            for tokens in (2, 5):
                span(STEPS, t, 6, "draft")
                span(STEPS, t + 6, 40, f"verify {tokens} tokens")
                span(2, t + 6, 30, "layer 0")
                span(2, t + 36, 4, "head")
                for die in (11, 12):
                    span(die, t + 36, 4, "head")
                span(21, t + 10, 3, f"load L{tokens} e7")
                span(STEPS, t + 46, 1, f"commit 1 of {tokens}")
                t += 50
        return ev
    plain_ev = [{"ph": "X", "pid": 1, "tid": STEPS, "ts": i * 1e3, "dur": 900, "name": "decode"} for i in range(4)]
    want = {"draft": 6, "verify": 40, "layer": 30, "head": 4, "head, the other dies": 8, "load": 3, "commit": 1}
    failed = 0
    with tempfile.TemporaryDirectory() as d:
        for ev, steps, per_step, what in ((trace([100]), 2, want, "one request"), (trace([100, 700]), 4, want, "two requests: the second prompt is not generation"),
                                          (plain_ev, 4, {"decode": 0.9}, "plain decoding")):
            path = os.path.join(d, "t.json")
            with open(path, "w") as f:
                json.dump({"traceEvents": ev}, f)
            n, tot = spans(path)
            got = {k: round(v / 1e3 / n, 6) for k, v in tot.items()}
            ok = n == steps and got == per_step
            failed += not ok
            print(("ok    " if ok else "FAIL  ") + what + ("" if ok else f": {n} steps, {got}"))
    return bool(failed)


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        sys.exit(self_test())
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
