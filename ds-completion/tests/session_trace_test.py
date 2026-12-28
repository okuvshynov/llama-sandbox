#!/usr/bin/env python3
"""scripts/session_trace.py on a small made-up session: no model, no GPU.

  python3 tests/session_trace_test.py        exit code 1 if a check fails

Four requests: two with tool calls (the first one's two calls side by side), one refused between them, the last cancelled in
its reasoning. Once with FreeHand's files and once without.
"""
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = 1_800_000_000.0
failed = 0


def check(ok, what):
    global failed
    failed += not ok
    print(('ok    ' if ok else 'FAIL  ') + what)


def request(n, at, **k):
    r = dict.fromkeys(('error', 'effort', 'stop_reason', 'blocks', 'wait_s', 'first_token_s', 'prompt_s', 'generation_s', 'ctx', 'kept', 'prompt_tokens', 'generated_tokens', 'reasoning_tokens'))
    return dict(r, request=n, id=f'm{n}', session='s', outcome='ok', time=datetime.fromtimestamp(T + at, timezone.utc).isoformat(timespec='milliseconds'), **k)


def write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.writelines(json.dumps(r) + '\n' for r in rows)
        f.write('{"cut off')  # as a copy made while the server runs


def run(d, *args):
    out = d + '/t.json'
    p = subprocess.run([sys.executable, 'scripts/session_trace.py', d + '/log', '-o', out, *args], cwd=ROOT, capture_output=True, text=True)
    if p.returncode:
        print(p.stdout + p.stderr)
        return [], ''
    return json.load(open(out))['traceEvents'], p.stdout


def spans(ev, name=None, tid=None):
    return [(e['ts'] / 1e6, (e['ts'] + e['dur']) / 1e6, e['name'], e['args']) for e in ev if e['ph'] == 'X' and (name is None or e['name'] == name) and (tid is None or e['tid'] == tid)]


def nested(ev):
    """on every track a span is inside the one before it or begins after its end"""
    tracks = {}
    for e in ev:
        if e['ph'] == 'X':
            tracks.setdefault((e['pid'], e['tid']), []).append((e['ts'], -e['dur']))
    for t in tracks.values():
        open_ = []
        for a, d in sorted(t):
            while open_ and open_[-1] <= a:
                open_.pop()
            if open_ and a - d > open_[-1]:
                return False
            open_.append(a - d)
    return bool(tracks)


with tempfile.TemporaryDirectory() as d:
    call = dict(wait_s=0.5, first_token_s=10.5, prompt_s=10., generation_s=20., ctx=0, kept=100, prompt_tokens=1100, generated_tokens=400, reasoning_tokens=100, total_s=31.)
    write(d + '/log/requests.jsonl', [
        request(1, 0, **call, stop_reason='tool_use', blocks=['thinking', 'text', 'tool_use', 'tool_use']),
        dict(request(2, 33, total_s=0.1), outcome='bad_request', error='no'),
        request(3, 41, **call, stop_reason='end_turn', blocks=['thinking', 'text']),
        dict(request(4, 172, **dict(call, reasoning_tokens=400)), outcome='cancelled')])
    s = d + '/fh/sessions/x'
    write(d + '/fh/trace/x/requests.jsonl', [e for n, at in ((1, 0), (2, 41)) for e in (
        {'n': n, 'kind': 'request', 'ts': T + at}, {'n': n, 'kind': 'summary', 'ts': T + at + 18},
        {'n': n, 'kind': 'response', 'ts': T + at + 31, 'usage': {'input_tokens': 1100, 'output_tokens': 400}})])
    write(s + '/log/journal.jsonl', [
        {'ts': T, 'kind': 'user', 'text': 'SECRET one'},
        {'ts': T + 31, 'kind': 'tool_call', 'tool': 'bash', 'args': '{"command": "SECRET a"}'}, {'ts': T + 31, 'kind': 'tool_call', 'tool': 'bash', 'args': '{"command": "SECRET b"}'},
        {'ts': T + 36, 'kind': 'tool_result', 'tool': 'bash', 'exit_code': 0, 'duration_s': 5}, {'ts': T + 39, 'kind': 'tool_result', 'tool': 'bash', 'exit_code': 1, 'duration_s': 8},
        {'ts': T + 40, 'kind': 'tool_call', 'tool': 'look', 'args': '{}'}, {'ts': T + 40.02, 'kind': 'tool_result', 'tool': 'look', 'exit_code': 0, 'duration_s': 0.0},
        {'ts': T + 170, 'kind': 'user', 'text': 'SECRET two'}])
    ev, said = run(d, '--freehand', s)
    check(nested(ev), 'with FreeHand: every track\'s spans are nested')
    check([round(x[1], 3) for x in spans(ev, 'reasoning')] == [18, 59, 202.5], 'the reasoning ends where FreeHand saw it; estimated for the request it does not have')
    check([(x[0], x[1], x[3]['exit code']) for x in spans(ev, 'bash')] == [(31, 36, 0), (31, 39, 1)], 'two calls side by side, on two tracks')
    check([round(b - a, 4) for a, b, _, _ in spans(ev, 'look')] == [0.001], 'a call that FreeHand rounds to 0.0 s is still there')
    check([x[:2] for x in spans(ev, 'person')] == [(72, 170)] and [x[2] for x in spans(ev, tid=1)] == ['SECRET one', 'SECRET two'], 'the person\'s time ends with their message, and a turn begins')
    secs = {l[:20].strip(): float(l[20:29]) for l in said.split('\n') if l[20:29].strip().replace('.', '').isdigit()}
    check(secs.get('tools') == 8 and secs.get('person') == 98 and abs(sum(secs.values()) - 203) < 0.11, 'the components add up to the session, calls side by side once')
    check('SECRET' not in json.dumps(run(d, '--freehand', s, '--no-text')[0]), '--no-text: no message or command in the trace')
    ev, said = run(d, '--no-freehand')
    check(nested(ev) and [round(x[1], 3) for x in spans(ev, 'reasoning')] == [15.5, 56.5, 202.5] and [x[2] for x in spans(ev, tid=3)] == ['tools: tool x2', 'person'],
          'without FreeHand: the reasoning by its share of the tokens, a gap for the tools')
print('all passed' if not failed else f'{failed} FAILED')
sys.exit(failed > 0)
