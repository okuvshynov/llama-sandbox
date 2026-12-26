#!/usr/bin/env python3
"""An HTTP front for ds-completion: the Anthropic Messages API, as far as a single-turn
benchmark with one tool (README step 153) and then the pi coding harness (conversations with
tool results, a stream; steps 157-161) need it. docs/server.md.

  python3 server/ds_server.py [--port 8080] [--host 127.0.0.1] [--encoding ~/llms/DeepSeek-V4.1-Flash-1214/official/encoding/encoding.py]
                      [--temp 1 --top-p 0.95 --seed 0] [--model-name NAME] [--log FILE [--commit TEXT]] [--dump DIR] [--ping 10] [--progress 30]
                      -- ENGINE COMMAND ...

  python3 server/ds_server.py -- bin-hip/ds-completion -m $M --rt $F8 --placement placements/study30.txt \\
      --dspark $D --spec --cache-loads 800 --cache-period 8 --cache-wait --prefill-load --split-head --requests

The engine is started as a child in its --requests mode (docs/requests.md) and answers one
request at a time; requests that arrive meanwhile wait. This program renders a request into
the model's prompt and parses the reply with the model's own encoding.py (system prompt,
tools, reasoning effort, the tool-call tags), so nothing of the format is written twice.
Only the standard library is used.

POST /v1/messages   (docs/server.md says what is read of a request, and what is refused)
GET  /v1/models
GET  /health        200 while the engine's process lives, 503 when it is gone
GET  /metrics       counters and gauges in the Prometheus text format (docs/server.md)
"""
import argparse
import codecs
import datetime
import hashlib
import importlib.util
import itertools
import json
import os
import queue
import re
import select
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# output_config.effort -> the model's reasoning effort, 1-100. low / high / max are encoding.py's
# own (REASONING_EFFORT_MAPPINGS); medium and xhigh are placed between them.
EFFORT = {'low': 50, 'medium': 62, 'high': 75, 'xhigh': 88, 'max': 100}

# A thinking block's signature. Nothing is signed; it is not empty because a client may send a
# block without a signature back as text (pi does), and the reasoning must come back as reasoning.
SIGNATURE = 'ds-completion'


class BadRequest(Exception):
    pass


def log(*a):
    # one write per line: print() writes its arguments one by one, and two threads' lines then mix (README step 204)
    sys.stderr.write(f'# server {time.strftime("%Y-%m-%d %H:%M:%S")}: ' + ' '.join(str(x) for x in a) + '\n')
    sys.stderr.flush()


# One line of --log (README step 166): a request to POST /v1/messages as one JSON object. Every
# line has every key; null where the request did not get that far. docs/server.md "The log".
RECORD = ('time', 'request', 'id', 'client', 'session', 'outcome', 'error', 'stream', 'mode', 'effort', 'messages', 'tools', 'max_tokens',
          'temperature', 'top_p', 'seed', 'ignored', 'how', 'ctx', 'common', 'prompt_tokens', 'kept', 'saved', 'generated_tokens', 'reasoning_tokens', 'prompt_s', 'generation_s', 'wait_s', 'first_token_s',
          'total_s', 'stop_reason', 'blocks', 'note', 'spelled', 'client_left', 'stream_differs', 'host', 'commit', 'model', 'flags')


def engine_flags(cmd, env):
    """What the engine was started with, for --log, so that lines of different starts can be told apart and compared: its
    options without the files' paths, and the DS_* switches set. The model is a key of its own, the paths are in info.txt."""
    names = ('DS_MODEL', 'DS_RELEASE', 'DS_LOGS')  # which files, not how the engine runs
    switches = [f'{k}={v}' for k, v in sorted(env.items()) if k.startswith('DS_') and k not in names]
    return ' '.join(switches + [a for a in cmd[1:] if '/' not in a and a not in ('-m', '--rt', '--requests')])


CLIENT_KEY = 'client-'  # an API key that starts so is a client's name; any other key is never written anywhere
SESSION_HEADERS = ('x-session-affinity', 'x-session-id', 'session_id')  # pi's (with compat.sendSessionAffinityHeaders), and two that others use


def client_of(headers):
    """Who sent a request, for --log: the name in an API key client-NAME (the one thing every client lets a person set), else
    the first word of its User-Agent, as pi/1.5.2; None without either."""
    key = headers.get('x-api-key') or (headers.get('Authorization') or '').removeprefix('Bearer ')
    if key.startswith(CLIENT_KEY) and len(key) > len(CLIENT_KEY):
        return key[len(CLIENT_KEY):][:80]
    return next(iter((headers.get('User-Agent') or '').split()), None)


def session_of(headers, req):
    """The conversation a request belongs to, for --log: the id its client sends, else "text-" and a hash of the text of the
    system prompt and of the first message, which stay when a conversation goes on. (The text alone: clients move their
    cache_control marks from message to message.) None for a request without a first message."""
    for name in SESSION_HEADERS:
        if headers.get(name):
            return headers[name][:80]
    msgs = req.get('messages')
    if not isinstance(msgs, list) or not msgs or not isinstance(msgs[0], dict):
        return None

    def texts(content):
        blocks = content if isinstance(content, list) else [{'text': content}]
        return [b['text'] for b in blocks if isinstance(b, dict) and isinstance(b.get('text'), str)]
    return 'text-' + hashlib.sha256(json.dumps([texts(req.get('system')), texts(msgs[0].get('content'))]).encode()).hexdigest()[:12]


# What the server reads of a request. The rest a client may send has no effect, and --log names it.
READ = {'': ('model', 'messages', 'system', 'tools', 'tool_choice', 'thinking', 'output_config', 'max_tokens', 'temperature', 'top_p', 'seed', 'stream'),
        'thinking': ('type',), 'output_config': ('effort',), 'tool_choice': ('type',)}


def ignored_fields(req):
    """The names of a request's fields that the server does not read: ['cache_control', 'thinking.budget_tokens']"""
    return sorted((f'{part}.{k}' if part else k) for part, read in READ.items()
                  for k in ((req.get(part) or {}) if part else req) if k not in read)


def release():
    """the release of the model whose files are used when none is named: DS_RELEASE, as scripts/model-files.sh"""
    return os.environ.get('DS_RELEASE') or '1214'


def span_list(prompt):
    """The spans= part of a request (docs/requests.md) for a prompt of encoding.py: the byte ranges that are
    the template's special tokens, "0-21 21-31 ...". The 1214 release's encode_messages() returns a str that
    carries them in characters (special_spans); the 1017 release's returns a plain str -> None, and the engine
    then reads every special token's spelling as that token, as that release's own code does."""
    spans = getattr(prompt, 'special_spans', None)
    if spans is None:
        return None
    out, at, at_bytes = [], 0, 0
    for start, end in spans:
        at_bytes += len(prompt[at:start].encode('utf-8'))
        n = len(prompt[start:end].encode('utf-8'))
        out.append(f'{at_bytes}-{at_bytes + n}')
        at, at_bytes = end, at_bytes + n
    return ' '.join(out)


def load_encoding(path):
    spec = importlib.util.spec_from_file_location('ds_encoding', os.path.expanduser(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Metrics:
    """The numbers of GET /metrics (README step 165), in the Prometheus text format, written here:
    the server uses only the standard library. Counters and gauges, no histograms. Every series
    is there from the start, at 0. The tokens and seconds are those of completed requests (a
    cancelled or failed one adds to ds_requests_total and, if the engine took it, to ds_context_total), so a speed is a ratio of two counters:
    ds_generated_tokens_total / ds_generation_seconds_total."""

    # name, kind, help, the label's name, its values
    SPEC = [
        ('ds_requests_total', 'counter', 'Requests to POST /v1/messages, by how they ended.', 'outcome', ('ok', 'cancelled', 'bad_request', 'engine_error')),
        ('ds_stop_reason_total', 'counter', 'Completed requests, by the stop reason of the reply.', 'reason', ('end_turn', 'tool_use', 'max_tokens')),
        ('ds_prompt_tokens_total', 'counter', 'Prompt tokens of completed requests: run through the model, or kept (already in the context).', 'kind', ('run', 'kept')),
        ('ds_generated_tokens_total', 'counter', 'Tokens generated by completed requests.', None, ()),
        ('ds_prompt_seconds_total', 'counter', 'Seconds the engine spent on the prompts of completed requests.', None, ()),
        ('ds_generation_seconds_total', 'counter', 'Seconds the engine spent generating the replies of completed requests.', None, ()),
        ('ds_queue_wait_seconds_total', 'counter', 'Seconds completed requests waited for the engine to take them.', None, ()),
        ('ds_first_token_seconds_total', 'counter', 'Seconds from a completed request\'s arrival to its reply\'s first token.', None, ()),
        ('ds_context_total', 'counter', 'Requests the engine took, by where it started: on from its context, from the saved point, or empty.', 'how', ('continue', 'saved', 'empty')),
        ('ds_reply_parse_failures_total', 'counter', 'Completed replies that did not parse and were returned as text.', None, ()),
        ('ds_stream_mismatch_total', 'counter', 'Streams whose thinking or text was not the message\'s (a bug).', None, ()),
        ('ds_engine_up', 'gauge', '1 while the engine\'s process lives.', None, ()),
        ('ds_engine_busy', 'gauge', '1 while the engine works on a request.', None, ()),
        ('ds_requests_waiting', 'gauge', 'Requests waiting for the engine.', None, ()),
        ('ds_saved_point_tokens', 'gauge', 'Where the engine\'s saved point is, in tokens (0: there is none).', None, ()),
        ('ds_engine_load_seconds', 'gauge', 'Seconds the engine took to load.', None, ()),
        ('ds_start_time_seconds', 'gauge', 'When the server started, in seconds since the epoch.', None, ()),
    ]

    def __init__(self):
        self.lock = threading.Lock()
        self.v = {(name, value): 0 for name, _, _, _, values in self.SPEC for value in (values or (None,))}
        self.in_flight = 0  # requests given to the engine's queue and not yet ended

    def inc(self, name, by=1, label=None):
        with self.lock:
            self.v[name, label] += by  # (a KeyError: a series that SPEC does not have)

    def set(self, name, value):
        with self.lock:
            self.v[name, None] = value

    def flight(self, by):
        with self.lock:
            self.in_flight += by

    def render(self, engine):
        """The page. The engine's state is read now; its lock is not taken, so the page is
        there while a request runs."""
        busy = 1 if engine.busy else 0
        out = []
        with self.lock:
            self.v['ds_engine_up', None] = 1 if engine.alive() else 0
            self.v['ds_engine_busy', None] = busy
            self.v['ds_requests_waiting', None] = max(0, self.in_flight - busy)
            for name, kind, text, label, values in self.SPEC:
                out += [f'# HELP {name} {text}', f'# TYPE {name} {kind}']
                for value in values or (None,):
                    x = self.v[name, value]
                    out.append(name + (f'{{{label}="{value}"}}' if label else '') + ' ' + (repr(round(x, 6)) if isinstance(x, float) else str(x)))
        return '\n'.join(out) + '\n'


class Engine:
    """The child process and its protocol (docs/requests.md). One request at a time."""

    def __init__(self, cmd):
        self.lock = threading.Lock()
        self.state = threading.Lock()  # guards `active`
        self.active = None             # the token of the request the engine is working on
        self.busy = False              # it is working on a request (for /metrics; read without the lock)
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        t0 = time.monotonic()
        line = self.proc.stdout.readline().decode().strip()
        if line != 'ready':
            raise RuntimeError(f'the engine did not say "ready" (got {line!r}, exit code {self.proc.poll()})')
        self.load_s = time.monotonic() - t0
        log(f'the engine is ready after {self.load_s:.0f} s')

    def alive(self):
        return self.proc.poll() is None

    def cancel(self, token):
        """Stop the request `token` if the engine is working on it (SIGUSR1: docs/requests.md);
        if it is still waiting for the engine, it is cancelled when its turn comes."""
        with self.state:
            token['cancel'] = True
            if self.active is token:
                self.proc.send_signal(signal.SIGUSR1)

    def generate(self, prompt, n, temp, top_p, seed, on_start=None, on_token=None, token=None):
        """-> (the reply's text as bytes, the end line's fields). Raises BadRequest on an
        engine "error" line, RuntimeError if the engine is gone. on_start(the "prompt" line's fields)
        is called when the engine has accepted the request, on_token(its bytes) after every token.
        token: a dict naming this request for cancel(); a cancelled reply ends with stop=cancel."""
        body = prompt.encode('utf-8')
        head = f'gen n={n} temp={temp!r} top_p={top_p!r} seed={seed} bytes={len(body)}'
        spans = span_list(prompt)
        if spans is not None:  # which bytes are special tokens: the rest is text, whatever it spells (step 339)
            head += f' spans={len(spans)}'
            body += spans.encode()
        head += '\n'
        with self.lock:
            with self.state:
                if token is not None and token.get('cancel'):  # cancelled while it waited
                    return b'', {'stop': 'cancel', 'prompt_tokens': '0', 'gen_tokens': '0', 'prompt_s': '0', 'gen_s': '0'}
                try:
                    self.proc.stdin.write(head.encode() + body)
                    self.proc.stdin.flush()
                except OSError as e:
                    raise RuntimeError(f'the engine is gone ({e})')
                self.active = token
                self.busy = True
            try:
                return self.read_reply(on_start, on_token)
            finally:
                with self.state:  # (after the reply's end line: a signal can no longer be for this request)
                    self.active = None
                    self.busy = False

    def read_reply(self, on_start, on_token):
        out = b''
        while True:
            w = self.proc.stdout.readline().decode().split()
            if not w:
                raise RuntimeError(f'the engine is gone (exit code {self.proc.poll()})')
            if w[0] == 'error':
                raise BadRequest(client_error(' '.join(w[1:])))
            if w[0] == 'prompt':
                if on_start:
                    on_start(dict(f.split('=') for f in w[1:]))
            elif w[0] == 'tok':
                piece = bytes.fromhex(w[2]) if len(w) > 2 else b''
                out += piece
                if on_token:
                    on_token(piece)
            elif w[0] == 'end':
                return out, dict(f.split('=') for f in w[1:])

    def close(self):
        try:
            with self.state:
                if self.active is not None:
                    self.proc.send_signal(signal.SIGUSR1)
            self.proc.stdin.close()
            self.proc.wait(timeout=120)
        except Exception:
            self.proc.kill()


def client_error(said):
    """The engine's error line as a client reads it. A prompt beyond --max-ctx is said in the words of Anthropic's API:
    a client knows a full context by them (FreeHand did not know the engine's own, and called the reply unreadable)."""
    m = re.fullmatch(r'the prompt is (\d+) tokens; --max-ctx is (\d+)', said)
    return f'prompt is too long: {m[1]} tokens > {m[2]} maximum (the engine\'s --max-ctx)' if m else said


def text_of(content, where):
    """A message's content as text: a string, or a list of text blocks."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise BadRequest(f'{where}: content must be a string or a list of blocks')
    parts = []
    for b in content:
        if not isinstance(b, dict) or b.get('type') != 'text' or not isinstance(b.get('text'), str):
            kind = b.get('type') if isinstance(b, dict) else type(b).__name__
            raise BadRequest(f'{where}: only text blocks are supported (got {kind!r})')
        parts.append(b['text'])
    return ''.join(parts)


def blocks_of(content, where):
    """A message's content as a list of blocks (a string is one text block)."""
    if isinstance(content, str):
        return [{'type': 'text', 'text': content}]
    if not isinstance(content, list) or not all(isinstance(b, dict) for b in content):
        raise BadRequest(f'{where}: content must be a string or a list of blocks')
    return content


def user_message(content, where):
    """A user message for encoding.py: text, and the results of tool calls (step 157), which the
    model reads inside a user message, in the order given."""
    blocks = blocks_of(content, where)
    if all(b.get('type') == 'text' for b in blocks):
        return {'role': 'user', 'content': text_of(blocks, where)}
    out = []
    for b in blocks:
        if b.get('type') == 'text' and isinstance(b.get('text'), str):
            if out and out[-1]['type'] == 'text':
                out[-1]['text'] += b['text']
            else:
                out.append({'type': 'text', 'text': b['text']})
        elif b.get('type') == 'tool_result':
            # is_error is not passed on: the model's format has no place for it, the text says it
            out.append({'type': 'tool_result', 'tool_use_id': str(b.get('tool_use_id', '')),
                        'content': text_of(b.get('content', ''), f'{where}: a tool_result')})
        else:
            raise BadRequest(f'{where}: only text and tool_result blocks are supported (got {b.get("type")!r})')
    return {'role': 'user', 'content_blocks': out}


def assistant_message(content, where):
    """An earlier reply for encoding.py: its thinking, text and tool_use blocks (step 157).
    A thinking block's signature is not read."""
    msg = {'role': 'assistant', 'content': ''}
    for b in blocks_of(content, where):
        kind = b.get('type')
        if kind == 'text' and isinstance(b.get('text'), str):
            msg['content'] += b['text']
        elif kind == 'thinking' and isinstance(b.get('thinking'), str):
            msg['reasoning_content'] = msg.get('reasoning_content', '') + b['thinking']
        elif kind == 'tool_use' and isinstance(b.get('name'), str) and isinstance(b.get('input'), dict):
            msg.setdefault('tool_calls', []).append({'id': str(b.get('id', '')), 'type': 'function',
                                                     'function': {'name': b['name'], 'arguments': b['input']}})
        else:
            raise BadRequest(f'{where}: only text, thinking and tool_use blocks are supported (got {kind!r})')
    return msg


def build_prompt(enc, req):
    """An Anthropic Messages request -> (prompt text, thinking_mode). Raises BadRequest."""
    msgs = req.get('messages')
    if not isinstance(msgs, list) or not msgs:
        raise BadRequest('messages: a non-empty list is required')
    out = []
    for i, m in enumerate(msgs):
        if not isinstance(m, dict) or m.get('role') not in ('user', 'assistant'):
            raise BadRequest(f'messages[{i}]: role must be user or assistant')
        out.append((user_message if m['role'] == 'user' else assistant_message)(m.get('content'), f'messages[{i}]'))
    if out[-1]['role'] != 'user':
        raise BadRequest('the last message must be from the user (no prefill of the reply)')
    tools = req.get('tools') or []
    choice = (req.get('tool_choice') or {'type': 'auto'}).get('type')
    if choice == 'none':
        tools = []
    elif choice != 'auto':
        raise BadRequest(f'tool_choice {choice!r} is not supported: only auto and none')
    fns = []
    for i, t in enumerate(tools):
        if not isinstance(t, dict) or not isinstance(t.get('name'), str) or 'input_schema' not in t:
            raise BadRequest(f'tools[{i}]: a name and an input_schema are required (server tools are not supported)')
        fn = {'name': t['name'], 'parameters': t['input_schema']}
        if t.get('description'):
            fn['description'] = t['description']
        fns.append({'type': 'function', 'function': fn})
    system = req.get('system')
    system = text_of(system, 'system') if system is not None else ''
    if system or fns:
        head = {'role': 'system', 'content': system}
        if fns:
            head['tools'] = fns
        out.insert(0, head)
    thinking = (req.get('thinking') or {}).get('type', 'disabled')
    if thinking not in ('adaptive', 'enabled', 'disabled'):
        raise BadRequest(f'thinking.type {thinking!r}: adaptive, enabled or disabled')
    mode = 'chat' if thinking == 'disabled' else 'thinking'
    effort = (req.get('output_config') or {}).get('effort', 'high')
    if effort not in EFFORT:
        raise BadRequest(f'output_config.effort {effort!r}: one of {", ".join(EFFORT)}')
    # The image placeholder's spelling in a text (step 342). encoding.py refuses a message that has
    # it, since in its own use the placeholder stands for an image. With spans a text is text, and
    # a conversation about these tokens has the spelling: in a file the model read, in its own
    # reasoning sent back. So for a release whose encoding.py marks spans, the spelling is hidden
    # from that check by a mark and the mark is taken out of the rendered prompt. A release
    # without spans reads the spelling as the token, and there the refusal stands.
    image = getattr(enc, 'IMAGE_PLACEHOLDER', None) if hasattr(enc, 'tokenize_prompt') else None
    hidden = image[0] + TEXT_MARK + image[1:] if image else None
    if image:
        out = replace_text(out, image, hidden)
    try:
        prompt = enc.encode_messages(out, thinking_mode=mode, reasoning_effort=EFFORT[effort])
    except (AssertionError, NotImplementedError, ValueError, KeyError, TypeError) as e:
        raise BadRequest(f'the request could not be rendered: {e}')
    if image and hidden in prompt:  # the marks out again, and the spans after each one a character earlier
        cuts = [i + len(image[0]) for i in range(len(prompt)) if prompt.startswith(hidden, i)]
        spans = tuple((a - sum(c <= a for c in cuts), b - sum(c < b for c in cuts)) for a, b in prompt.special_spans)
        prompt = type(prompt)(prompt.replace(hidden, image), spans)
    return prompt, mode


def generation_settings(req, temp, top_p, seed):
    """(max_tokens, temperature, top_p, seed) of a request: its own where it gives them, else the
    server's (the arguments). Greedy (temperature 0) has top_p 1."""
    n = req.get('max_tokens')
    if type(n) is not int or n < 1:
        raise BadRequest('max_tokens: a positive integer is required')
    temp = req.get('temperature', temp)
    top_p = req.get('top_p', top_p)
    seed = req.get('seed', seed)  # (not in the Messages API: a client can send it as an extra field)
    if not isinstance(temp, (int, float)) or not isinstance(top_p, (int, float)) or type(seed) is not int or seed < 0:
        raise BadRequest('temperature, top_p: numbers; seed: a non-negative integer')
    if temp == 0:
        top_p = 1.0
    return n, temp, top_p, seed


TEXT_MARK = '\ue000'  # (a private-use character: no text of the model's has it)


class Marker:
    """The reply's tokens -> its text, in which a special token's spelling that the model wrote
    as text is told from the token itself (step 341).

    The engine sends a reply token by token. A special token is one token, whose bytes are its
    whole spelling; the same characters written out as text, as when the model quotes
    "</think>" or passes "｜DSML｜" in a tool's argument, are several tokens: a vocabulary has
    one entry per string. Without this the two are the same text, the official parser finds a
    special token where none may be, and a reply with a good tool call is returned as text.

    feed(a token's bytes) returns bytes of the reply in which every spelling that is not one
    token has TEXT_MARK after its first character, so that nothing downstream finds it:
    neither the stream's search for </think> and the tool block, nor encoding.py's parser.
    unmark() takes the marks out of what is handed on. The spellings are the ones the parser
    acts on: the sequence's begin and end, <think>, </think>, ｜DSML｜. What cannot yet be
    decided, a spelling that may still be completed, is held back until the next token.
    """

    def __init__(self, enc):
        self.spell = [t.encode() for t in (enc.bos_token, enc.eos_token, enc.thinking_start_token, enc.thinking_end_token, enc.dsml_token)]
        self.first = {s: len(s.decode()[0].encode()) for s in self.spell}  # the bytes of a spelling's first character
        self.hold = max(len(s) for s in self.spell) - 1
        self.raw, self.done, self.tokens = b'', 0, {}
        self.marked = 0  # how many spellings were text

    def feed(self, piece, final=False):
        if piece in self.spell:
            self.tokens[len(self.raw)] = piece
        self.raw += piece
        raw = self.raw
        # a spelling that starts before `limit` is whole in `raw`, and its tokens have all arrived
        limit = len(raw) if final else max(self.done, len(raw) - self.hold)
        out, at = [], self.done
        while True:
            i, s = min(((i, s) for s in self.spell for i in [raw.find(s, at)] if 0 <= i < limit), default=(None, None))
            if s is None:
                break
            if self.tokens.get(i) == s:
                out.append(raw[at:i + len(s)])
                at = i + len(s)
            else:
                out.append(raw[at:i + self.first[s]] + TEXT_MARK.encode())
                at = i + self.first[s]
                self.marked += 1
        limit = max(limit, at)
        out.append(raw[at:limit])
        self.done = limit
        return b''.join(out)


def unmark(x):
    """TEXT_MARK out of a string, or of every string in a JSON value"""
    if isinstance(x, str):
        return x.replace(TEXT_MARK, '')
    if isinstance(x, list):
        return [unmark(v) for v in x]
    if isinstance(x, dict):
        return {unmark(k): unmark(v) for k, v in x.items()}
    return x


def replace_text(x, old, new):
    """old -> new in every string of a JSON value"""
    if isinstance(x, str):
        return x.replace(old, new)
    if isinstance(x, list):
        return [replace_text(v, old, new) for v in x]
    if isinstance(x, dict):
        return {k: replace_text(v, old, new) for k, v in x.items()}
    return x


def parse_reply(enc, text, mode, ended, new_id):
    """The engine's text, as Marker gives it -> (content blocks, stop_reason, a note for the
    log or ''). ended: the model ended the reply itself (else it ran into max_tokens)."""
    blocks, note = [], ''
    msg = None
    if ended:
        try:
            msg = enc.parse_message_from_completion_text(text + enc.eos_token, mode)
            calls = [(c['function']['name'], json.loads(c['function']['arguments'])) for c in msg['tool_calls']]
            if any(not isinstance(a, dict) for _, a in calls):
                raise ValueError('tool arguments are not an object')
        except (AssertionError, ValueError, KeyError, TypeError) as e:
            msg, note = None, f'the reply did not parse ({e}); returned as text'
    if msg is None:  # cut by max_tokens, or not in the expected format: the reasoning, then all the rest as text
        reasoning, rest = '', text
        if mode == 'thinking':
            reasoning, sep, rest = text.partition(enc.thinking_end_token)
            if not sep:
                rest = ''
        msg, calls = {'reasoning_content': reasoning, 'content': rest}, []
    if unmark(msg.get('reasoning_content')):
        blocks.append({'type': 'thinking', 'thinking': unmark(msg['reasoning_content']), 'signature': SIGNATURE})
    if unmark(msg.get('content')):
        blocks.append({'type': 'text', 'text': unmark(msg['content'])})
    for name, args in calls:
        blocks.append({'type': 'tool_use', 'id': new_id('toolu'), 'name': unmark(name), 'input': unmark(args)})
    return blocks, ('max_tokens' if not ended else 'tool_use' if calls else 'end_turn'), note


def message_of(mid, model, content, stop_reason, prompt_tokens, kept, generated):
    """The Messages API's message object: the reply itself, and (its content empty, no stop
    reason, nothing generated) what a stream starts with.
    kept: the prompt's first tokens that the engine's context already held (step 158). As the
    API counts, they are the cache's, and input_tokens are the others."""
    return {'id': mid, 'type': 'message', 'role': 'assistant', 'model': model, 'content': content,
            'stop_reason': stop_reason, 'stop_sequence': None,
            'usage': {'input_tokens': prompt_tokens - kept, 'output_tokens': generated,
                      'cache_creation_input_tokens': 0, 'cache_read_input_tokens': kept}}


class Live:
    """A reply as the Messages API's stream of events while it is generated (step 161).

    The model writes: reasoning </think> text, then perhaps a block of tool calls. feed(bytes,
    as Marker gives them: a spelling of </think> or of the tool block that is text is not found)
    returns the events that the bytes so far allow: thinking and text as deltas, token by token.
    A tool call can only be parsed when the reply is complete, so from the tool block's first
    characters on nothing is sent until finish(), which gets the blocks that parse_reply() made
    of the whole text: it sends what was held back, then the tool_use blocks. What a stream
    carried as thinking and as text is exactly the message's thinking and text blocks; `differs`
    says if it ever is not.
    """

    def __init__(self, enc, mode):
        self.dec = codecs.getincrementaldecoder('utf-8')(errors='replace')  # a token can end inside a character
        self.state = 'thinking' if mode == 'thinking' else 'text'
        self.stops = {'thinking': enc.thinking_end_token, 'text': '\n\n<' + enc.dsml_token + enc.tool_calls_block_name}
        self.buf = ''
        self.index = -1
        self.open = None
        self.sent = {'thinking': '', 'text': ''}
        self.differs = False

    def _close(self, out):
        if self.open:
            out.append(('content_block_stop', {'type': 'content_block_stop', 'index': self.index}))
            self.open = None

    def _emit(self, out, kind, text):
        text = unmark(text)
        if not text:
            return
        if self.open != kind:
            self._close(out)
            self.index += 1
            self.open = kind
            first = {'type': 'thinking', 'thinking': '', 'signature': SIGNATURE} if kind == 'thinking' else {'type': 'text', 'text': ''}
            out.append(('content_block_start', {'type': 'content_block_start', 'index': self.index, 'content_block': first}))
        out.append(('content_block_delta', {'type': 'content_block_delta', 'index': self.index, 'delta': {'type': kind + '_delta', kind: text}}))
        self.sent[kind] += text

    def feed(self, data, final=False):
        out = []
        self.buf += self.dec.decode(data, final)
        while self.state != 'tools':
            stop = self.stops[self.state]
            i = self.buf.find(stop)
            if i >= 0:
                self._emit(out, self.state, self.buf[:i])
                if self.state == 'thinking':
                    self.state, self.buf = 'text', self.buf[i + len(stop):]
                    continue
                self.state, self.buf = 'tools', self.buf[i:]  # (the text block stays open: finish() may add to it)
                break
            # what could still become the stop string is held back: its longest start that ends the buffer
            hold = next((k for k in range(min(len(stop) - 1, len(self.buf)), 0, -1) if self.buf.endswith(stop[:k])), 0)
            self._emit(out, self.state, self.buf[:len(self.buf) - hold])
            self.buf = self.buf[len(self.buf) - hold:]
            break
        return out

    def finish(self, blocks):
        """The reply ended: `blocks` are the message's. -> the events that are left."""
        out = self.feed(b'', final=True)
        tools = [b for b in blocks if b['type'] == 'tool_use']
        if self.state == 'tools' and tools:
            self.buf = ''
        self._emit(out, 'text' if self.state != 'thinking' else 'thinking', self.buf)  # held back and never a stop string; a tool block that did not parse
        self._close(out)
        for b in tools:
            self.index += 1
            out.append(('content_block_start', {'type': 'content_block_start', 'index': self.index, 'content_block': dict(b, input={})}))
            out.append(('content_block_delta', {'type': 'content_block_delta', 'index': self.index,
                                                'delta': {'type': 'input_json_delta', 'partial_json': json.dumps(b['input'], ensure_ascii=False)}}))
            out.append(('content_block_stop', {'type': 'content_block_stop', 'index': self.index}))
        want = {k: ''.join(b[k] for b in blocks if b['type'] == k) for k in ('thinking', 'text')}
        self.differs = want != self.sent
        return out


class Handler(BaseHTTPRequestHandler):
    server_version = 'ds-server'
    # (HTTP/1.0: the connection closes after every response, which also ends a stream)

    def log_message(self, fmt, *a):
        pass

    def send_json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_error_json(self, code, kind, message):
        log(f'{code} {kind}: {message}')
        self.send_json(code, {'type': 'error', 'error': {'type': kind, 'message': message}})

    def do_GET(self):
        s = self.server
        path = self.path.split('?')[0]
        if path == '/health':  # the engine's process, not only this one (step 165)
            if s.engine.alive():
                self.send_json(200, {'status': 'ok'})
            else:
                self.send_json(503, {'status': 'the engine is gone', 'exit_code': s.engine.proc.poll()})
        elif path == '/metrics':
            body = s.metrics.render(s.engine).encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'text/plain; version=0.0.4; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == '/v1/models':
            self.send_json(200, {'object': 'list', 'data': [{'id': s.model_name, 'object': 'model', 'type': 'model', 'display_name': s.model_name}],
                                 'has_more': False, 'first_id': s.model_name, 'last_id': s.model_name})
        else:
            self.send_error_json(404, 'not_found_error', f'no such path: {path}')

    def do_POST(self):
        s = self.server
        path = self.path.split('?')[0]
        if path != '/v1/messages':
            return self.send_error_json(404, 'not_found_error', f'no such path: {path}')
        t0 = time.monotonic()
        number = next(s.counter)  # every request to this path has one, the refused ones too (step 166)
        mid = f'msg_{s.started:x}{number:06d}'
        rec = dict.fromkeys(RECORD)
        # (the time of day, for a person: every duration below is by the monotonic clock, t0)
        rec.update(time=datetime.datetime.now().astimezone().isoformat(timespec='milliseconds'), request=number, id=mid, client=client_of(self.headers),
                   client_left=False, **s.log_start)
        kept_dump = {'request': None, 'prompt': None, 'reply': None, 'message': None, 'note': ''}

        def done(outcome, error=None):
            """The request's end, whichever it is: counted, written to --log and to --dump."""
            rec.update(outcome=outcome, error=error, total_s=round(time.monotonic() - t0, 3))
            s.metrics.inc('ds_requests_total', label=outcome)
            if s.req_log:
                with s.req_log_lock:
                    s.req_log.write(json.dumps(rec, ensure_ascii=False) + '\n')
                    s.req_log.flush()
            if s.dump_dir:
                with open(os.path.join(s.dump_dir, f'{mid}.json'), 'w', encoding='utf-8') as f:
                    json.dump(dict(kept_dump, outcome=outcome, error=error), f, ensure_ascii=False, indent=1)

        raw = self.rfile.read(int(self.headers.get('Content-Length', 0)))
        try:
            req = json.loads(raw)
            if not isinstance(req, dict):
                raise ValueError('the body is not a JSON object')
        except ValueError as e:
            kept_dump['body'] = raw.decode('utf-8', errors='replace')
            done('bad_request', f'the body is not JSON: {e}')
            return self.send_error_json(400, 'invalid_request_error', f'the body is not JSON: {e}')
        kept_dump['request'] = req
        rec.update(session=session_of(self.headers, req), stream=bool(req.get('stream')), messages=len(req['messages']) if isinstance(req.get('messages'), list) else None,
                   tools=len(req['tools']) if isinstance(req.get('tools'), list) else 0)
        try:
            prompt, mode = build_prompt(s.enc, req)
            n, temp, top_p, seed = generation_settings(req, s.temp, s.top_p, s.seed)
        except BadRequest as e:
            done('bad_request', str(e))
            return self.send_error_json(400, 'invalid_request_error', str(e))

        stream = bool(req.get('stream'))
        kept_dump['prompt'], kept_dump['spans'] = prompt, span_list(prompt)
        rec.update(mode=mode, effort=(req.get('output_config') or {}).get('effort'), ignored=ignored_fields(req), max_tokens=n, temperature=float(temp), top_p=float(top_p), seed=seed)
        ids = itertools.count(1)
        result = {'tokens': 0}
        token = {}

        events = queue.Queue()  # a stream: what the engine's thread saw, for this thread to send

        def on_start(f):
            tokens, kept = int(f['tokens']), int(f.get('kept', 0))
            result.update(t_start=time.monotonic(), prompt_tokens=tokens)
            rec.update(prompt_tokens=tokens, kept=kept, wait_s=round(result['t_start'] - t0, 3))
            if f.get('how') in ('continue', 'saved', 'empty'):  # (an engine before step 164 does not say)
                s.metrics.inc('ds_context_total', label=f['how'])
                rec.update(how=f['how'], ctx=int(f.get('ctx', 0)), common=int(f.get('common', 0)))
            events.put(('start', tokens, kept))

        marker = Marker(s.enc)  # (fed by the worker alone, and once more below after its end)
        marked = []
        think_end = s.enc.thinking_end_token.encode()

        def on_token(piece):
            if piece == think_end and 'reasoning' not in result:  # (the token itself: its spelling as text is several)
                result['reasoning'] = result['tokens']
            piece = marker.feed(piece)
            marked.append(piece)
            if not result['tokens']:
                result['t_first'] = time.monotonic()
                rec['first_token_s'] = round(result['t_first'] - t0, 3)
            result['tokens'] += 1
            events.put(('tok', piece))

        def work():
            try:
                result['out'], result['end'] = s.engine.generate(prompt, n, float(temp), float(top_p), seed,
                                                                 on_start=on_start, on_token=on_token, token=token)
            except BadRequest as e:
                result['bad'] = str(e)
            except Exception as e:
                result['failed'] = str(e)
            s.metrics.flight(-1)
            events.put(('end',))  # (wakes this request's thread at once)

        s.metrics.flight(+1)
        worker = threading.Thread(target=work, daemon=True)
        worker.start()
        live = Live(s.enc, mode)

        def send_live(wait):
            """A stream: sends what the engine made since the last call (waits up to `wait` s for
            the first of it). -> False if the client is gone."""
            try:
                item = events.get(timeout=wait)
            except queue.Empty:
                return True
            while True:
                if item[0] == 'start':  # the engine took the request: the message starts, its content empty
                    out = [('message_start', {'type': 'message_start', 'message': message_of(mid, s.model_name, [], None, item[1], item[2], 0)})]
                elif item[0] == 'tok':
                    out = live.feed(item[1])
                else:
                    return True
                for name, data in out:
                    if not self.try_sse(name, data):
                        return False
                try:
                    item = events.get_nowait()
                except queue.Empty:
                    return True

        if stream:  # the reply's events as it is generated (step 161); pings while there is nothing to send
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Cache-Control', 'no-cache')
            self.end_headers()
        gone = False

        def stop_for_gone_client():
            """The client left before the reply's end: noted, and the engine told to stop generating."""
            nonlocal gone
            gone = rec['client_left'] = True
            log(f'request {number}: the client left; cancelling')
            s.engine.cancel(token)

        t_said = t_ping = time.monotonic()
        while worker.is_alive():
            if stream and not gone:
                n_sent = result['tokens']
                if not send_live(min(1.0, s.ping)):
                    stop_for_gone_client()
                if result['tokens'] != n_sent:
                    t_ping = time.monotonic()
            else:
                worker.join(min(1.0, s.ping))
            if worker.is_alive() and not gone and self.client_left():
                stop_for_gone_client()
            if worker.is_alive() and time.monotonic() - t_said >= s.progress:  # a long reply is otherwise silent until its end
                t_said = time.monotonic()
                if 't_start' in result:
                    log(f'request {number}: {result["prompt_tokens"]} prompt tokens, {result["tokens"]} tokens so far, {t_said - result["t_start"]:.0f} s since it started')
                else:
                    log(f'request {number}: waiting for the engine, {t_said - t0:.0f} s')
            if stream and worker.is_alive() and not gone and time.monotonic() - t_ping >= s.ping:
                t_ping = time.monotonic()
                if not self.try_sse('ping', {'type': 'ping'}):
                    stop_for_gone_client()
        if 'failed' in result:
            done('engine_error', result['failed'])
            log(f'request {number}: {result["failed"]}')
            if stream:
                return self.try_sse('error', {'type': 'error', 'error': {'type': 'api_error', 'message': result['failed']}})
            return self.send_error_json(500, 'api_error', result['failed'])
        if 'bad' in result:
            done('bad_request', result['bad'])
            if stream:
                log(f'request {number}: {result["bad"]}')
                return self.try_sse('error', {'type': 'error', 'error': {'type': 'invalid_request_error', 'message': result['bad']}})
            return self.send_error_json(400, 'invalid_request_error', result['bad'])

        end = result['end']
        if 'saved' in end:
            s.metrics.set('ds_saved_point_tokens', int(end['saved']))
        marked.append(marker.feed(b'', final=True))  # what was held back
        text = b''.join(marked).decode('utf-8', errors='replace')  # with its marks, for the parser
        kept_dump['reply'] = result['out'].decode('utf-8', errors='replace')
        if marker.marked:
            rec['spelled'] = marker.marked
        if 't_start' in result:  # the engine took it (a request cancelled while it waited has no numbers)
            rec.update(prompt_tokens=int(end['prompt_tokens']), kept=int(end.get('kept', 0)), generated_tokens=int(end['gen_tokens']),
                       prompt_s=float(end['prompt_s']), generation_s=float(end['gen_s']), saved=int(end['saved']) if 'saved' in end else None,
                       reasoning_tokens=result.get('reasoning', int(end['gen_tokens'])) if mode == 'thinking' else 0)
        if end['stop'] == 'cancel':
            done('cancelled')
            log(f'request {number}: cancelled after {end["gen_tokens"]} tokens, {time.monotonic() - t0:.1f} s after it arrived')
            return
        blocks, stop_reason, note = parse_reply(s.enc, text, mode, end['stop'] == 'eos', lambda p: f'{p}_{s.started:x}{number:06d}{next(ids):02d}')
        kept = int(end.get('kept', 0))
        message = message_of(mid, s.model_name, blocks, stop_reason, int(end['prompt_tokens']), kept, int(end['gen_tokens']))
        gen_s = float(end['gen_s'])
        t_done = time.monotonic()
        for name, by, label in [('ds_stop_reason_total', 1, stop_reason),
                                ('ds_prompt_tokens_total', int(end['prompt_tokens']) - kept, 'run'), ('ds_prompt_tokens_total', kept, 'kept'),
                                ('ds_generated_tokens_total', int(end['gen_tokens']), None), ('ds_prompt_seconds_total', float(end['prompt_s']), None),
                                ('ds_generation_seconds_total', gen_s, None), ('ds_queue_wait_seconds_total', result.get('t_start', t0) - t0, None),
                                ('ds_first_token_seconds_total', result.get('t_first', t_done) - t0, None),  # (a reply without a token: its end)
                                ('ds_reply_parse_failures_total', 1 if note else 0, None)]:
            s.metrics.inc(name, by, label)
        log(f'request {number}: {mode}, {end["prompt_tokens"]} prompt tokens ({kept} kept) in {float(end["prompt_s"]):.1f} s, '
            f'{end["gen_tokens"]} tokens in {gen_s:.1f} s ({int(end["gen_tokens"]) / gen_s if gen_s > 0 else 0:.1f} t/s), '
            f'waited {result.get("t_start", t0) - t0:.1f} s, {stop_reason}: {", ".join(b["type"] for b in blocks) or "nothing"}'
            + (f'; {note}' if note else '') + ('; the client had left' if gone else ''))
        kept_dump.update(message=message, note=note)
        rec.update(stop_reason=stop_reason, blocks=[b['type'] for b in blocks], note=note or None)
        if not stream:
            done('ok')  # (before the reply is sent: a client that has its reply finds the line written)
            return self.send_json(200, message)
        if not gone and send_live(0):  # (what the loop above did not get to), then the reply's end
            for name, data in live.feed(marked[-1]) + live.finish(blocks) + [
                    ('message_delta', {'type': 'message_delta', 'delta': {'stop_reason': stop_reason, 'stop_sequence': None}, 'usage': {'output_tokens': message['usage']['output_tokens']}}),
                    ('message_stop', {'type': 'message_stop'})]:
                if not self.try_sse(name, data):
                    break
            rec['stream_differs'] = live.differs
            if live.differs:
                s.metrics.inc('ds_stream_mismatch_total')
                log(f'request {number}: the stream\'s thinking or text is not the message\'s (a bug: please keep the dump)')
        done('ok')

    def client_left(self):
        """The client closed its side: the socket is readable and has no bytes (a client that
        waits for its reply sends nothing more)."""
        try:
            if not select.select([self.connection], [], [], 0)[0]:
                return False
            return self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b''
        except (BlockingIOError, InterruptedError):
            return False
        except OSError:
            return True

    def sse(self, name, data):
        self.wfile.write(f'event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n'.encode('utf-8'))
        self.wfile.flush()

    def try_sse(self, name, data):
        try:
            self.sse(name, data)
            return True
        except OSError:
            return False


def main():
    argv = sys.argv[1:]
    if '--' not in argv:
        print(__doc__, file=sys.stderr)
        return 2
    cut = argv.index('--')
    ap = argparse.ArgumentParser(usage='ds_server.py [options] -- ENGINE COMMAND ... --requests')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--encoding', default=f'~/llms/DeepSeek-V4.1-Flash-{release()}/official/encoding/encoding.py',
                    help="the model's encoding.py (default: the release's, DS_RELEASE or 1214)")
    ap.add_argument('--temp', type=float, default=1.0, help='for requests without a temperature (the model card: 1.0)')
    ap.add_argument('--top-p', type=float, default=0.95, help='for requests without a top_p (the model card: 0.95 or 1.0)')
    ap.add_argument('--seed', type=int, default=0, help='for requests without a seed: every request uses it, so a repeated request gives the same reply')
    ap.add_argument('--model-name', default=f'deepseek-v4.1-flash-{release()}', help='the model name in replies (default: the release\'s)')
    ap.add_argument('--ping', type=float, default=10, help='seconds between ping events of a stream while the engine works')
    ap.add_argument('--progress', type=float, default=30, help='seconds between progress lines of a running request in the log')
    ap.add_argument('--log', metavar='FILE', help='append one JSON line per request to FILE: its time, outcome, tokens, seconds, how the context was reached')
    ap.add_argument('--commit', help='the commit the engine was built from, as text for the lines of --log (scripts/serve.sh gives it)')
    ap.add_argument('--dump', metavar='DIR', help='write every request, its prompt, the raw reply and the message to DIR/<message id>.json')
    a = ap.parse_args(argv[:cut])
    cmd = argv[cut + 1:]
    if not cmd or '--requests' not in cmd:
        print('the engine command after -- must have --requests', file=sys.stderr)
        return 2
    enc = load_encoding(a.encoding)
    log(f'the model is named {a.model_name}; encoding.py: {a.encoding}; '
        + ('it marks the template\'s special tokens: requests carry spans' if hasattr(enc, 'tokenize_prompt')
           else 'it does not mark special tokens: every spelling of one in a prompt is that token'))
    if a.dump:
        os.makedirs(a.dump, exist_ok=True)
    req_log = open(a.log, 'a', encoding='utf-8') if a.log else None  # (before the load: a path that cannot be written fails now)
    engine = Engine(cmd)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.daemon_threads = True
    srv.enc, srv.engine, srv.temp, srv.top_p, srv.seed = enc, engine, a.temp, a.top_p, a.seed
    srv.model_name, srv.dump_dir, srv.ping = a.model_name, a.dump, a.ping
    srv.progress = a.progress
    srv.counter, srv.started = itertools.count(1), int(time.time())
    srv.req_log, srv.req_log_lock = req_log, threading.Lock()
    srv.log_start = {'host': socket.gethostname(), 'commit': a.commit, 'model': a.model_name, 'flags': engine_flags(cmd, os.environ)}  # the same in every line of this start
    srv.metrics = Metrics()
    srv.metrics.set('ds_start_time_seconds', srv.started)
    srv.metrics.set('ds_engine_load_seconds', round(engine.load_s, 3))
    log(f'listening on http://{a.host}:{srv.server_address[1]} (POST /v1/messages); defaults: temperature {a.temp}, top-p {a.top_p}, seed {a.seed}')
    print(f'listening {srv.server_address[1]}', flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
