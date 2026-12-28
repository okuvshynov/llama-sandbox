#!/usr/bin/env python3
"""A served session as a trace for ui.perfetto.dev: where the time of a conversation went, the model's and the harness's.

  scripts/session_trace.py DIR [-o FILE] [--freehand SESSION | --no-freehand] [--no-text]

DIR: a start's directory of scripts/serve.sh (requests.jsonl is needed, dump/ names the tools). Written: DIR/trace.json.gz, or
FILE. On stdout: the time by component. A conversation is a process in the trace, with these tracks:

  turns     from the person's message to the reply that ends the turn
  model     a request, and in it: server (before the engine takes it, and after the
            last token), prompt, reasoning, reply (text and tool calls); one span for the last two in logs from before 2026-12-26
  harness   between two requests: tools (from a reply with tool calls to the next request), or person (after a turn's end)
  tools     each tool call; further tracks when calls run side by side
  counters  tokens in the context; the reply's tokens per second

The server knows the requests, not what the client did between them. For the FreeHand harness its own files have that:
~/.freehand/sessions/SESSION/log/journal.jsonl (the tools' times, rounded to 0.1 s, so that
a part of "harness" is short tools; the person's messages) and ~/.freehand/trace/SESSION/requests.jsonl
(when a reply's reasoning ended). The sessions there are matched by the requests' times and tokens; --freehand takes one directory of sessions/.
Without them there is no track of tools, and the end of the reasoning is an estimate from its share of the reply's tokens; a span's
"end of reasoning" says which it is ("measured" needs text after the reasoning: FreeHand notes the end when text begins).

The trace holds the beginnings of messages and commands. --no-text leaves them out, for a trace that is given to someone.
"""
import argparse
import collections
import glob
import gzip
import json
import os
import sys
from datetime import datetime

FREEHAND = os.path.expanduser('~/.freehand')


def jsonl(path):
    """the objects of a file's lines; a last line cut off by a crash or a copy is left out"""
    out = []
    if os.path.exists(path):
        with open(path, encoding='utf-8', errors='replace') as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    return out


def short(text, n=90):
    text = ' '.join(str(text).split())
    return text if len(text) <= n else text[:n - 1] + '…'


class Harness:
    """what FreeHand's files say of a session: reasoning_end[(input tokens, output tokens)] = [(request's time, end)], tools, messages"""

    def __init__(self, session):
        self.name = os.path.basename(os.path.normpath(session))
        root = os.path.dirname(os.path.dirname(os.path.abspath(session)))
        self.calls = []  # (the request's time, input tokens, output tokens, the end of its reasoning or None)
        asked, ended = {}, {}
        for e in jsonl(os.path.join(root, 'trace', self.name, 'requests.jsonl')):
            if e.get('kind') == 'request':
                asked[e['n']] = e['ts']
            elif e.get('kind') == 'summary':
                ended.setdefault(e['n'], e['ts'])
            elif e.get('kind') == 'response' and e.get('usage') and e['n'] in asked:
                self.calls.append((asked[e['n']], e['usage']['input_tokens'], e['usage']['output_tokens'], ended.get(e['n'])))
        self.tools, self.messages, waiting = [], [], collections.deque()
        for e in jsonl(os.path.join(session, 'log', 'journal.jsonl')):
            if e.get('kind') == 'user':
                self.messages.append((e['ts'], e.get('text', '')))
            elif e.get('kind') == 'tool_call':
                waiting.append(e)
            elif e.get('kind') == 'tool_result' and waiting:
                call = next((c for c in waiting if c.get('tool') == e.get('tool')), waiting[0])  # (results come in the calls' order)
                waiting.remove(call)
                took = e.get('duration_s')
                start = e['ts'] - max(took, 1e-3) if took is not None else call['ts']  # (rounded to 0.1 s there: a call of 0.0 is drawn as 1 ms)
                self.tools.append((min(max(start, call['ts']), e['ts'] - 1e-3), e['ts'], e.get('tool') or 'tool', call.get('args', ''), e.get('exit_code')))

    def find(self, r):
        """this session's call that is the server's request r, or None"""
        for c in self.calls:
            if abs(c[0] - r['t0']) < 5 and (c[1], c[2]) == (r['prompt_tokens'], r['generated_tokens']):
                return c
        return None


class Trace:
    def __init__(self, t0):
        self.t0, self.ev = t0, []

    def us(self, t):
        return round((t - self.t0) * 1e6)

    def track(self, pid, tid, name):
        self.ev.append({'ph': 'M', 'pid': pid, 'tid': tid, 'name': 'thread_name', 'args': {'name': name}})
        self.ev.append({'ph': 'M', 'pid': pid, 'tid': tid, 'name': 'thread_sort_index', 'args': {'sort_index': tid}})

    def span(self, pid, tid, name, a, b, args=None):
        a, b = self.us(a), self.us(b)
        if b > a:
            self.ev.append({'ph': 'X', 'pid': pid, 'tid': tid, 'name': name, 'ts': a, 'dur': b - a,
                            'args': {k: v for k, v in (args or {}).items() if v is not None}})

    def count(self, pid, name, t, v):
        self.ev.append({'ph': 'C', 'pid': pid, 'name': name, 'ts': self.us(t), 'args': {name: v}})


def load(d):
    reqs = jsonl(os.path.join(d, 'requests.jsonl'))
    for r in reqs:
        r['t0'] = datetime.fromisoformat(r['time']).timestamp()
        r['t1'] = r['t0'] + (r.get('total_s') or 0)
    return sorted(reqs, key=lambda r: r['t0'])


def parts(r, call):
    """a request's spans [(component, start, end, args)], one after another inside the request"""
    out, t, end = [], r['t0'], r['t1']

    def add(name, until, **args):
        nonlocal t
        until = min(max(until, t), end)
        if until > t:
            out.append((name, t, until, args))
        t = until
    if r.get('wait_s') is None:
        return out
    add('server', r['t0'] + r['wait_s'])
    new = (r.get('prompt_tokens') or 0) - (r.get('kept') or 0)
    first = r.get('first_token_s')
    ps, gs, n, nr = r.get('prompt_s'), r.get('generation_s'), r.get('generated_tokens') or 0, r.get('reasoning_tokens') or 0
    add('prompt', r['t0'] + first if first is not None else end, **{'new tokens': new, 'kept tokens': r.get('kept'), 'tokens per second': round(new / ps, 1) if ps else None})
    if first is None or not n:
        return out
    done = min(t + gs, end) if gs else end
    if nr:
        measured = call and call[3] and 'text' in (r.get('blocks') or [])
        until = call[3] if measured else t + (done - t) * nr / n
        add('reasoning', until, tokens=nr, **{'end of reasoning': 'measured' if measured else 'estimated by tokens'})
    add('reply' if r.get('reasoning_tokens') is not None else 'reasoning and reply', done, tokens=n - nr, blocks=', '.join(b for b in r.get('blocks') or [] if b != 'thinking') or None)
    add('server', end)
    return out


def tool_names(d, r):
    """the tools the request's reply called, from its dump: 'bash x2'"""
    try:
        with open(os.path.join(d, 'dump', f"{r['id']}.json"), encoding='utf-8') as f:
            names = [b.get('name', 'tool') for b in (json.load(f).get('message') or {}).get('content', []) if b.get('type') == 'tool_use']
    except (OSError, ValueError, KeyError):
        names = ['tool'] * (r.get('blocks') or []).count('tool_use')
    return ', '.join(f'{k} x{v}' if v > 1 else k for k, v in collections.Counter(names).items())


def tool_label(tool, args, text):
    if not text:
        return tool, None
    try:
        a = json.loads(args)
    except (TypeError, ValueError):
        a = {}
    if not isinstance(a, dict):
        a = {}
    return tool, short(a.get('description') or a.get('command') or args, 200)


def conversation(tr, pid, d, reqs, har, text, total):
    """the tracks of one conversation; adds its seconds by component to total"""
    calls = {id(r): har.find(r) if har else None for r in reqs}
    label = har.name if har else str(reqs[0].get('session') or 'requests')
    tr.ev.append({'ph': 'M', 'pid': pid, 'name': 'process_name', 'args': {'name': f'conversation {label}'}})
    for tid, name in ((1, 'turns'), (2, 'model'), (3, 'harness')):
        tr.track(pid, tid, name)
    begin, stop = reqs[0]['t0'], reqs[-1]['t1']
    messages = [(t, m) for t, m in har.messages if begin - 5 < t <= stop] if har else []
    # a refused request ran nothing: it is shown, and the gap around it is the harness's
    ran = [r for r in reqs if r.get('wait_s') is not None]
    for r in reqs:
        c = calls[id(r)]
        tr.span(pid, 2, f"request {r['request']}" + ('' if r['outcome'] == 'ok' else f" ({r['outcome']})"), r['t0'], max(r['t1'], r['t0'] + 1e-3), {
            'context before': r.get('ctx'), 'prompt tokens': r.get('prompt_tokens'), 'effort': r.get('effort'), 'stop reason': r.get('stop_reason'), 'error': r.get('error')})
        for name, a, b, args in parts(r, c):
            tr.span(pid, 2, name, a, b, args)
            total[name] += b - a
        if r.get('prompt_tokens'):
            tr.count(pid, 'context tokens', r['t0'], r.get('kept') or 0)
            tr.count(pid, 'context tokens', r['t0'] + (r.get('first_token_s') or 0), r['prompt_tokens'])
            tr.count(pid, 'context tokens', r['t1'], r['prompt_tokens'] + (r.get('generated_tokens') or 0))
        if r.get('generation_s') and r.get('first_token_s') is not None:
            tr.count(pid, 'reply tokens per second', r['t0'] + r['first_token_s'], round((r.get('generated_tokens') or 0) / r['generation_s'], 1))
            tr.count(pid, 'reply tokens per second', r['t1'], 0)
    turn, asked = begin, messages[0][1] if messages else ''
    lanes = []
    for i, r in enumerate(ran):
        nxt = ran[i + 1] if i + 1 < len(ran) else None
        ends = r.get('stop_reason') != 'tool_use' and r['outcome'] == 'ok'
        if ends or nxt is None:
            tr.span(pid, 1, short(asked) if text and asked else 'turn', turn, r['t1'])
        if nxt is None:
            break
        a, b = r['t1'], nxt['t0']
        if ends:  # until the person's message, where it is known; the rest is the harness's
            msg = next(((t, m) for t, m in messages if a - 1 < t <= b + 1), None)
            sent = min(max(msg[0], a), b) if msg else b
            turn, asked = sent, msg[1] if msg else ''
            tr.span(pid, 3, 'person', a, sent)
            total['person'] += max(0, sent - a)
            a = sent
            if b > a:
                tr.span(pid, 3, 'harness', a, b)
                total['harness'] += b - a
            continue
        names = tool_names(d, r)
        tr.span(pid, 3, 'tools: ' + names if names else 'harness', a, b)
        inside = sorted((max(x, a), min(y, b), n, args, rc) for x, y, n, args, rc in (har.tools if har else []) if y > a and x < b)
        busy, at = 0., a
        for x, y, n, args, rc in inside:
            lane = next((k for k, e in enumerate(lanes) if e <= x + 1e-6), None)
            if lane is None:
                lane = len(lanes)
                lanes.append(0)
                tr.track(pid, 4 + lane, 'tools' if lane == 0 else f'tools {lane + 1}')
            lanes[lane] = y
            name, what = tool_label(n, args, text)
            tr.span(pid, 4 + lane, name, x, y, {'what': what, 'exit code': rc})
            busy += max(0, y - max(x, at))  # (calls side by side count once)
            at = max(at, y)
        total['tools' if har else 'tools and harness'] += busy if har else max(0, b - a)
        if har:
            total['harness'] += max(0, b - a - busy)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dir')
    ap.add_argument('-o', '--out')
    ap.add_argument('--freehand', metavar='SESSION')
    ap.add_argument('--no-freehand', action='store_true')
    ap.add_argument('--no-text', action='store_true')
    a = ap.parse_args()
    reqs = load(a.dir)
    if not reqs:
        sys.exit(f'{a.dir}: no requests in requests.jsonl')
    paths = [] if a.no_freehand else [a.freehand] if a.freehand else sorted(glob.glob(FREEHAND + '/sessions/*/'))
    harnesses = [h for h in map(Harness, paths) if h.calls]
    if a.freehand and not harnesses:
        sys.exit(f'{a.freehand}: no calls of the model in its trace')
    by = collections.OrderedDict()
    for r in reqs:
        by.setdefault(r.get('session'), []).append(r)
    tr, total = Trace(min(r['t0'] for r in reqs)), collections.Counter()
    for pid, rs in enumerate(by.values(), 1):
        har = max(harnesses, key=lambda h: sum(h.find(r) is not None for r in rs), default=None)
        found = sum(har.find(r) is not None for r in rs) if har else 0
        n_ok = sum(r['outcome'] == 'ok' for r in rs)
        print(f"conversation {rs[0].get('session')}: {len(rs)} requests, {n_ok} ok; "
              + (f'FreeHand session {har.name}, {found} of them found there' if found else 'no FreeHand session: the reasoning\'s end is estimated, the tools are not told apart'))
        conversation(tr, pid, a.dir, rs, har if found else None, not a.no_text, total)
    work = sum(v for k, v in total.items() if k != 'person')
    print(f'\n{"":20s}{"seconds":>9s}  share without the person')
    for k in ('prompt', 'reasoning', 'reply', 'reasoning and reply', 'server', 'tools', 'harness', 'tools and harness', 'person'):
        if total[k] > 0:
            print(f'{k:20s}{total[k]:9.1f}' + ('' if k == 'person' else f'  {100 * total[k] / work:5.1f}%'))
    out = a.out or os.path.join(a.dir, 'trace.json.gz')
    data = json.dumps({'traceEvents': tr.ev, 'displayTimeUnit': 'ms'}, ensure_ascii=False).encode('utf-8')
    with (gzip.open if out.endswith('.gz') else open)(out, 'wb') as f:
        f.write(data)
    print(f'\n{out}: {len(tr.ev)} events; open it in https://ui.perfetto.dev' + ('' if a.no_text else ' (it holds parts of messages and commands; --no-text leaves them out)'))


if __name__ == '__main__':
    main()
