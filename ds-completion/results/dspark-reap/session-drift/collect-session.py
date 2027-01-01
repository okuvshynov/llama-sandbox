#!/usr/bin/env python3
"""Collect draft expert saliency logs across a long multi-turn session.

Replays the 41-request private session (~/ds-sessions/20261227-freehand.json.gz)
through one engine process with DS_DRAFT_SALIENCY_LOG set, capturing every
draft routing decision with its global context position (saliency log v2).

Usage:
  python3 collect-session.py [--last N] [--out DIR]

Output in DIR (default: results/dspark-reap/session-drift/):
  saliency.log    the raw v2 saliency log (all turns, one engine process)
  engine.txt      the engine's stderr
  replay.jsonl    one line per request: request number, prompt_tokens, timing
  README.txt      what produced this data
"""
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'tests'))
import engine as eng

NAME = '20261227-freehand'
SESSION = os.environ.get('DS_SESSION', os.path.expanduser(f'~/ds-sessions/{NAME}.json.gz'))
EXPECTED = f'tests/data/session/{NAME}.json'


def load_session():
    want = json.load(open(os.path.join(eng.ROOT, EXPECTED)))
    data = open(SESSION, 'rb').read()
    if hashlib.sha256(data).hexdigest() != want['sha256']:
        sys.exit(f'FAILED: {SESSION} sha256 mismatch')
    out, before = [], ''
    for w, r in zip(want['requests'], json.loads(gzip.decompress(data)), strict=True):
        prompt = (before if r['on'] else '') + r['text']
        out.append((w, prompt, r['spans'], r['reply']))
        before = prompt + r['reply']
    return out


def main():
    args = sys.argv[1:]
    val = lambda n, d: args[args.index(n) + 1] if n in args else d
    last = int(val('--last', 10**9))
    out_dir = os.path.abspath(val('--out', 'results/dspark-reap/session-drift'))
    os.makedirs(out_dir, exist_ok=True)
    os.chdir(eng.ROOT)

    reqs = [r for r in load_session() if r[0]['request'] <= last]
    print(f'# {len(reqs)} requests from {NAME}', flush=True)

    saliency_path = os.path.join(out_dir, 'saliency.log')
    env = dict(os.environ, DS_DRAFT_SALIENCY_LOG=saliency_path)

    config = eng.CONFIGS['full'] + ['--spec-n', '5', '--prefill-load', '--max-ctx', '262144']
    cmd = config + ['--requests']
    err_path = os.path.join(out_dir, 'engine.txt')
    err = open(err_path, 'wb')
    t0 = time.monotonic()
    p = subprocess.Popen(cmd, cwd=eng.ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=err, env=env)
    ready = p.stdout.readline().decode().strip() == 'ready'
    load_s = time.monotonic() - t0
    print(f'# engine ready in {load_s:.1f}s (ready={ready})', flush=True)
    if not ready:
        sys.exit('FAILED: engine not ready')

    with open(os.path.join(out_dir, 'replay.jsonl'), 'w') as log:
        for w, prompt, spans, reply in reqs:
            body = prompt.encode('utf-8')
            head = f'gen n={w["n"]} temp={w["temp"]!r} top_p={w["top_p"]!r} seed={w["seed"]}'
            span_str = '' if spans is None else f' spans={len(spans)}'
            t_start = time.monotonic()
            p.stdin.write(f'{head} bytes={len(body)}{span_str}\n'.encode() + body + (spans or '').encode())
            p.stdin.flush()

            ids, pr, end = [], {}, {}
            while True:
                line = p.stdout.readline().decode().split()
                if not line or line[0] == 'error':
                    print(f'FAILED: request {w["request"]}: {" ".join(line)}', flush=True)
                    p.kill()
                    sys.exit(1)
                if line[0] == 'prompt':
                    pr = dict(f.split('=') for f in line[1:])
                elif line[0] == 'tok':
                    ids.append(int(line[1]))
                elif line[0] == 'end':
                    end = dict(f.split('=') for f in line[1:])
                    break
            elapsed = time.monotonic() - t_start
            row = {
                'request': w['request'],
                'prompt_tokens': int(pr.get('prompt_tokens', 0)),
                'kept': int(pr.get('kept', 0)),
                'generated': len(ids),
                'prompt_s': float(end.get('prompt_s', 0)),
                'gen_s': float(end.get('gen_s', 0)),
                'wall_s': round(elapsed, 2),
            }
            log.write(json.dumps(row) + '\n')
            log.flush()
            tps = len(ids) / row['gen_s'] if row['gen_s'] > 0 else 0
            print(f'{time.strftime("%T")} req {w["request"]:2d}: prompt {row["prompt_tokens"]:6d} '
                  f'({row["prompt_tokens"]-row["kept"]:5d} run) {row["prompt_s"]:6.1f}s, '
                  f'reply {row["generated"]:5d} {row["gen_s"]:6.1f}s = {tps:5.1f} t/s', flush=True)

    p.stdin.close()
    rc = p.wait()
    err.close()
    print(f'# engine exit {rc}, total {time.monotonic()-t0:.0f}s', flush=True)

    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'],
                            capture_output=True, text=True, cwd=eng.ROOT).stdout.strip()
    readme = f'''DSpark saliency log of a long multi-turn session (cross-turn drift study).

Produced by: results/dspark-reap/session-drift/collect-session.py
Commit: {commit}
Date: {time.strftime('%Y-%m-%d')}, sclk 6, release 1214
Session: {NAME} ({len(reqs)} requests, private: {SESSION})
Settings: fastest (placement study30, cache-loads 800, cache-period 8, cache-wait,
  --dspark --spec --spec-n 5 --split-head --prefill-load --max-ctx 262144)

saliency.log: DS_DRAFT_SALIENCY_LOG v2 format, one line per draft routing decision:
  layer pos block_pos expert_id gate_value act_norm
pos is the global context position (n_past - 1) at the draft call. Turn boundaries
are gaps in pos when a new user message extends the context.

engine.txt: the engine's stderr. replay.jsonl: per-request prompt tokens, timing.
'''
    with open(os.path.join(out_dir, 'README.txt'), 'w') as f:
        f.write(readme)
    print(f'# written: {out_dir}/', flush=True)
    return 0 if rc == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
