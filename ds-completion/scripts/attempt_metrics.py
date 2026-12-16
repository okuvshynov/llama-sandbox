#!/usr/bin/env python3
"""The server's counters (GET /metrics) read twice a second, and a line written whenever a
request has completed: that request's own numbers, as the difference of the counters. For
scripts/attempt.sh, which cannot see the requests pi sends. One request runs at a time and
takes more than a second, so every completed request is a step of its own.

    scripts/attempt_metrics.py HOST:PORT OUT.jsonl        until it is killed

A line: t (seconds since the start, monotonic), run and kept (the prompt's tokens that were
processed and that the context already had), prompt_s, generated, generation_s, wait_s, and
the outcome. A line with "requests" above 1 is several requests in one step: do not read it
as one.
"""
import json
import sys
import time
import urllib.request

KEYS = {'run': 'ds_prompt_tokens_total{kind="run"}', 'kept': 'ds_prompt_tokens_total{kind="kept"}', 'prompt_s': 'ds_prompt_seconds_total',
        'generated': 'ds_generated_tokens_total', 'generation_s': 'ds_generation_seconds_total', 'wait_s': 'ds_queue_wait_seconds_total',
        'first_token_s': 'ds_first_token_seconds_total'}
DONE = 'ds_requests_total{'


def read(url):
    with urllib.request.urlopen(url, timeout=5) as f:
        return {l.split()[0]: float(l.split()[1]) for l in f.read().decode().splitlines() if l and not l.startswith('#')}


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    url, out = 'http://%s/metrics' % sys.argv[1], open(sys.argv[2], 'a')
    t0, last = time.monotonic(), None
    while True:
        try:
            m = read(url)
        except OSError as e:
            print(json.dumps({'t': round(time.monotonic() - t0, 1), 'error': str(e)}), file=out, flush=True)
            time.sleep(2)
            continue
        if last is not None:
            done = {k[len(DONE):-1].split('"')[1]: int(m[k] - last.get(k, 0)) for k in m if k.startswith(DONE) and m[k] != last.get(k, 0)}
            if done:
                rec = {'t': round(time.monotonic() - t0, 1), 'requests': sum(done.values()), 'outcome': '+'.join(sorted(done))}
                rec.update({n: round(m.get(k, 0) - last.get(k, 0), 4) for n, k in KEYS.items()})
                print(json.dumps(rec), file=out, flush=True)
        last = m
        time.sleep(0.5)


if __name__ == '__main__':
    main()
