# `server/ds_server.py`: an HTTP front for the engine

README step 153. A small program (Python, standard library only) that speaks a part of the
Anthropic Messages API and runs the engine as a child process in its `--requests` mode
(`docs/requests.md`). It was made for a benchmark that sends single-turn requests with one tool
and then for the pi coding harness ([pi.md](pi.md)); it does what those need and refuses the
rest.

    python3 server/ds_server.py [--port 8080] [--host 127.0.0.1] [--temp 1 --top-p 0.95 --seed 0] \
        [--dump DIR] -- bin-hip/ds-completion -m $M --rt $F8 --placement placements/study30.txt \
        --dspark $D --spec --cache-loads 800 --cache-period 8 --cache-wait --prefill-load --split-head --requests

Everything after `--` is the engine's command; it must have `--requests`. The server prints
`listening <port>` on stdout when the engine is loaded ("The start" in README's status); its log and the
engine's own lines go to stderr. `--port 0` takes a free port. Ctrl-C stops both.

A client: `ANTHROPIC_BASE_URL=http://127.0.0.1:8080` (or the SDK's `base_url`), any API key.

## The format is the model's own

The prompt is rendered and the reply is parsed by the model's `encoding.py`
(`--encoding`): the system block, the tools' schemas, the reasoning effort, the tool-call
tags. The server only converts between the API's JSON and that module's messages.

**Two releases** (step 339). The release is `DS_RELEASE`, 1214 unless set, the same variable
that chooses the model's files for `scripts/serve.sh`: `DS_RELEASE=1017 scripts/serve.sh`
serves the 1017 release. It gives the two defaults that differ: `--encoding`,
`~/llms/DeepSeek-V4.1-Flash-<release>/official/encoding/encoding.py`, and `--model-name`,
`deepseek-v4.1-flash-<release>`. One server serves one release.

The two `encoding.py` render the same text and differ in what they say about it. 1214's
marks which parts of a prompt are the template's special tokens, and the server sends
those to the engine as the request's spans (`docs/requests.md`): `</think>` or `<｜User｜>` in
a system prompt, a user's text or a tool's result is then tokenized as text and cannot act
as a control token. 1017's marks nothing, the request carries no spans, and every spelling
of a special token is that token, which is how that release's own code reads a prompt. The
server's first log line says which of the two holds.

## `POST /v1/messages`

Read of a request:

| field | |
|---|---|
| `messages` | `user` and `assistant` turns, the last one from the user. A user turn: a string, or `text` and `tool_result` blocks (a result's content: a string or `text` blocks; `is_error` is not passed on, the model's format has no place for it). An assistant turn: a string, or `text`, `thinking` and `tool_use` blocks, as a reply of this server (a `signature` is not read) |
| `system` | a string or a list of `text` blocks |
| `tools` | `name`, `description`, `input_schema` (rendered into the system block); `strict` is ignored: nothing constrains the model's output to the schema |
| `tool_choice` | `auto` (the default) or `none`; `disable_parallel_tool_use` is ignored |
| `thinking` | `adaptive` or `enabled`: the model reasons first; absent or `disabled`: it does not. `budget_tokens` is ignored |
| `output_config.effort` | the model's reasoning effort: `low` 50, `medium` 62, `high` 75 (the default), `xhigh` 88, `max` 100. `low` / `high` / `max` are the model's own names; the two others are placed between them |
| `max_tokens` | required; capped by the room left in the context (`--max-ctx`) |
| `temperature`, `top_p` | default `--temp` 1 and `--top-p` 0.95 (the model card's); temperature 0 is greedy |
| `seed` | not in the API (a client can send it as an extra field); default `--seed`. One seed, one request: the same reply every time |
| `stream` | `true`: events, below |

Refused with 400 `invalid_request_error`: other block types (images, `redacted_thinking`),
`tool_choice` `any` / `tool` (forcing a tool would need constrained
output), a last message from the assistant, an unknown effort, an unknown `thinking.type`, a tool without
`name` or `input_schema` (server tools), a `temperature`, `top_p` or `seed` that is not a number, a prompt
beyond the engine's `--max-ctx` (`prompt is too long: N tokens > M maximum`, as Anthropic's API says it: clients
look for these words to compact the conversation; in a stream it is an `error` event, after the 200). Other fields (`model`, `betas`,
`metadata`, ...) are ignored.

The image placeholder's spelling, `<｜deepseek_image｜>`, in any text of a request (step 342):
`encoding.py` refuses a message that has it, since in its own use it stands for an image.
For a release with spans (1214) the server lets it through as the text it is, hidden from
that check by a mark that is taken out of the rendered prompt; the engine reads it as text,
7 tokens. For a release without spans (1017) the request is refused with 400, as that
release's code does: there the spelling would be read as the image token.

The reply is a message with, in this order, a `thinking` block (the reasoning; `signature` is
the fixed word `ds-completion`: nothing is signed, but a client may send a block without a
signature back as text, and pi does), a `text` block, `tool_use` blocks (`input` as an object). `stop_reason`: `tool_use`,
`end_turn`, or `max_tokens`. `usage` has the prompt's and the reply's tokens (reasoning
included). `model` is `--model-name`; the request's own `model` is not read.

- A reply cut by `max_tokens` is returned as far as it got: reasoning, and text if the
  reasoning had ended. A tool call cut in the middle is returned as text.
- A reply that does not parse (a broken tool call, arguments that are not JSON) is returned
  as text with `end_turn`, and the log says why.
- **A special token's spelling that the model writes as text is text** (step 341): `</think>`
  quoted in the reasoning, `｜DSML｜` in a tool's argument. The engine sends the reply token by
  token, a special token is one token, and the same characters written out are several: the
  server marks those before the reply is searched for the reasoning's end and the tool block
  and before `encoding.py` parses it, and takes the marks out of what it returns (`Marker`
  in `server/ds_server.py`). This is the server's own: `encoding.py` parses a text and
  refuses such a reply. If the model writes the token itself while quoting, that is the
  token: its reasoning ends there.

## Streaming

With `stream: true` the reply comes as it is generated (step 161):

- `message_start` when the engine has taken the request, before the prompt runs; its usage has
  the prompt's tokens (`input_tokens`, and `cache_read_input_tokens` for those kept).
- `ping` every `--ping` seconds (default 10) while nothing else is sent: the prompt running,
  a request waiting for the engine, a tool call being written.
- The reasoning as `thinking_delta` events and the text as `text_delta` events, as the engine
  makes the tokens (a verify step's tokens come together; the speed: the status in README.md).
- **Tool calls at the end, whole.** A call can only be parsed when the reply is complete, so
  from the first characters of the tool block on nothing is sent until the reply ends; then
  each call as one `tool_use` block with its input in one `input_json_delta`. A long call (a
  file being written) is a silence with pings.
- `message_delta` (the stop reason, `output_tokens`) and `message_stop`.

The message a stream carries is the message the same request gets without `stream`: the
thinking and text sent in pieces are those blocks' contents exactly, also for a reply that is
cut or does not parse. (The last characters before a possible tool block, the two line ends,
are held back until the next token shows what they are.) An engine error after
`message_start` comes as an `error` event.

## One request at a time

Requests that arrive while the engine is busy wait for it (a stream gets pings meanwhile).

If a client closes its connection before its reply (a timeout, Ctrl-C), the request is
cancelled: the server checks every waiting connection once a second and sends the engine its
cancel signal (`docs/requests.md`); the engine stops within a step, or within a prompt chunk (with `--prefill-load` and a prompt of 700 tokens or more: between two layers, and nothing of that prompt is kept).
A request that was still waiting for the engine is dropped when its turn comes. The log has a
line for both. Stopping the server cancels a running request the same way.

## Other paths

`GET /v1/models` (one model).

`GET /health`: 200 `{"status": "ok"}` while the engine's process lives; 503 with the engine's
exit code when it is gone (every request is then a 500: restart the server).

## Metrics

`GET /metrics` (step 165): counters and gauges in the Prometheus text format, for a collector
to read every few seconds, or `curl -s http://127.0.0.1:8080/metrics`. It does not wait for
the engine, so it answers while a request runs. Every series is there from the server's start,
at 0. No histograms.

| metric | kind | what |
|---|---|---|
| `ds_requests_total{outcome}` | counter | requests to `POST /v1/messages`: `ok` (a message was made), `cancelled` (the client left), `bad_request` (refused by the server or the engine, a 400), `engine_error` (a 500) |
| `ds_stop_reason_total{reason}` | counter | completed requests by `end_turn`, `tool_use`, `max_tokens` |
| `ds_prompt_tokens_total{kind}` | counter | prompt tokens of completed requests: `run` through the model, or `kept` (already in the context) |
| `ds_generated_tokens_total` | counter | tokens of completed replies |
| `ds_prompt_seconds_total`, `ds_generation_seconds_total` | counter | the engine's time on prompts and on replies, completed requests |
| `ds_queue_wait_seconds_total` | counter | from a request's arrival to the engine taking it |
| `ds_first_token_seconds_total` | counter | from a request's arrival to its reply's first token (the wait and the prompt are in it) |
| `ds_context_total{how}` | counter | requests the engine took, by where it started: `continue`, `saved`, `empty` (`docs/requests.md`) |
| `ds_reply_parse_failures_total` | counter | replies returned as text because they did not parse |
| `ds_stream_mismatch_total` | counter | streams that differed from their message (a bug; should stay 0) |
| `ds_engine_up` | gauge | 1 while the engine's process lives |
| `ds_engine_busy`, `ds_requests_waiting` | gauge | a request is running; requests waiting behind it |
| `ds_saved_point_tokens` | gauge | where the saved point is (0: none) |
| `ds_engine_load_seconds`, `ds_start_time_seconds` | gauge | the load's time; when the server started |

Tokens and seconds are those of completed requests only: a cancelled or failed request adds to
`ds_requests_total` and, if the engine took it, to `ds_context_total`. So the page's ratios are
of the same requests:

- generation speed: `ds_generated_tokens_total / ds_generation_seconds_total`;
- prompt speed: `ds_prompt_tokens_total{kind="run"} / ds_prompt_seconds_total`;
- the share of prompt tokens that did not have to run: `kept / (kept + run)`;
- mean time to the first token: `ds_first_token_seconds_total / ds_requests_total{outcome="ok"}`.

With a collector these are rates over a window (`rate(a[5m]) / rate(b[5m])`). The counters
start at 0 with every start of the server.

Not there yet: the tokens in the engine's context, the speculative loop, the routed experts,
bytes read from storage, the GPU clock (the engine does not report them per request;
[issue 291](https://github.com/okuvshynov/llama-sandbox/issues/291)).

## The log

On stderr, one line per finished request: the mode, prompt tokens and seconds, reply tokens,
seconds and t/s, how long it waited for the engine, the stop reason and the blocks. While a
request runs, a line every `--progress` seconds (default 30) with its tokens so far. The
server's lines start with the date and time (`# server 2026-11-20 10:34:36: request 3: ...`).

**`--log FILE`** (step 166) appends one JSON object per request to `POST /v1/messages`, on one
line, when the request ends, however it ends. Every line has the same keys; a value is `null`
where the request did not get that far.

| key | what |
|---|---|
| `time` | the request's arrival, with milliseconds and the zone |
| `request`, `id` | the request's number in the server's log lines (from 1 with every start), the message id (`--dump`'s file name) |
| `user_agent` | the request's `User-Agent`, which names the client if it says so: `pi/1.5.2 (...)`; FreeHand's names only the library it uses (`Anthropic/Python 1.17.0`) |
| `session` | the conversation: the id a client sends (`x-session-affinity`, `x-session-id` or `session_id`), else `text-` and a hash of the text of the system prompt and the first message. By the text, two conversations that begin with the same words are one, and one whose beginning the client rewrites (a compaction) is two |
| `outcome`, `error` | `ok`, `cancelled`, `bad_request`, `engine_error` (as `/metrics`); the error's text for the last two |
| `stream`, `mode`, `messages`, `tools` | what was asked: a stream, `chat` or `thinking`, how many messages and tools |
| `effort` | the reasoning effort the request asked for; null if it did not (the server then uses `high`) |
| `max_tokens`, `temperature`, `top_p`, `seed` | as sent to the engine |
| `ignored` | the fields of the request that the server does not read, as `cache_control` or `thinking.budget_tokens` |
| `how`, `ctx`, `common` | where the engine started (`continue`, `saved`, `empty`), the tokens its context held, how many of them the prompt starts with (`docs/requests.md`) |
| `prompt_tokens`, `kept`, `saved` | the prompt's tokens, those already in the context, where the saved point is after the request |
| `generated_tokens` | the reply's tokens (of a cancelled request: those made before it stopped) |
| `reasoning_tokens` | how many of them came before the end of the reasoning; all of them if it did not end, 0 in chat mode |
| `prompt_s`, `generation_s` | the engine's time on the prompt and on the reply |
| `wait_s`, `first_token_s`, `total_s` | from the arrival: to the engine taking the request, to the reply's first token, to the end |
| `stop_reason`, `blocks`, `note` | of a completed reply: the stop reason, its blocks' types, why it did not parse (if it did not) |
| `spelled` | how many spellings of a special token the reply had as text (step 341); null for none |
| `client_left`, `stream_differs` | the client closed its connection; a stream that was not its message (a bug) |
| `host`, `commit`, `model`, `flags` | the same in every line of a start: the machine, the commit (`--commit`, which `scripts/serve.sh` gives: the checkout's at the start, with `+changes` if it had any), the model's name, the engine's options without the files' paths and with the `DS_*` switches set. So logs of several starts and machines can be put together and compared |

A request refused by the server has only the first rows, `total_s`, `client_left` and the last row; one the engine took and then
cancelled has its tokens and seconds but no stop reason. To read it: `jq -c
'[.request, .outcome, .how, .kept, .prompt_s]' FILE`.

**`--dump DIR`** writes each request, its prompt (and `spans`, the list sent with it, or null), the raw reply and the message to
`DIR/<message id>.json`, with its `outcome` and `error`: also for a cancelled request (the
prompt and the reply so far), a failed and a refused one (the request; a body that is not
JSON as text in `body`).

The engine's own lines are in the same stream. Per request, before the prompt runs, a line
`# context: ...` says where it starts (on from the context, from the saved point, or empty)
and, when the prompt and the context part, a second one says at which token and shows the
text on both sides (step 164, `docs/requests.md` "What the engine says about its choice").

### A session as a picture

    scripts/session_trace.py ~/ds-serve-logs/<date>-<time>

writes `trace.json.gz` into that directory, for https://ui.perfetto.dev, and prints the seconds by component. A conversation has a
track of turns, one of requests (server, prompt, reasoning, reply), one of what is between them (tools, harness, person) and the
counters of the context and the reply's speed. If the session was FreeHand's and its files are in `~/.freehand`, each tool call has its
own time (to 0.1 s) and the end of the reasoning is measured where text follows it; otherwise the time between two requests is one span and the
reasoning's end is estimated from its share of the tokens. The trace holds parts of messages and commands: `--no-text` for one to give away.

## A conversation with tool calls

A client that runs tools (an agent's loop) sends the reply back as it got it, `thinking` and
`tool_use` blocks included, then a user turn with the `tool_result` blocks. `encoding.py` writes
a result into the user turn as `<tool_result>...</tool_result>`, and, when the request has tools,
keeps the reasoning of every earlier reply. So the next prompt is the last prompt, the reply as
the model wrote it, and the new turn: the test checks this to the character for a reply with
reasoning and a tool call. The engine goes on from its context for such a request and runs only
the new tokens (step 158, `docs/requests.md` "A kept context"); the message's usage has them as
`input_tokens` and the kept ones as `cache_read_input_tokens`. A new conversation with the
same system prompt and tools as the last ones returns to a point saved at their end (step 160);
the first two conversations after the server's start run whole.

Without tools in the request, `encoding.py` drops the reasoning of replies before the last user
turn that carries text, as the model's chat format says.

## pi

The pi coding harness (`pi.dev`) works with the server (step 157). The whole setup, step by
step, for a machine that has none of it: [pi.md](pi.md). In short: its side is
`server/pi-models.json`: copy it to pi's agent directory as `models.json` (`~/.pi/agent`, or
`PI_CODING_AGENT_DIR`) and set `baseUrl` to the server's address, without `/v1`. Then
`~/projects/pi/pi-test.sh --model ds/deepseek-v4.1-flash-1214` (pi from its sources; the file names both releases, and the name is pi's label: the server serves the release it was started with). What the file says: the Anthropic Messages API, any
key, text only, a 262,144-token context (`scripts/serve.sh`'s `--max-ctx`), pi's thinking levels as efforts
(`forceAdaptiveThinking`; `--thinking off` is the model's chat mode). `results/server/pi.txt`:
two tasks in pi's print mode, 47 and 71 s; `results/server/pi-kept.txt`: 33 and 30 s with the
context kept between a task's requests (step 158); `results/server/pi-saved.txt`: a third task
in 7.6 s, its system prompt and tools (~1,500 tokens, 14 s for the first two tasks) taken
from the saved point (step 160).

## Tests

`tests/test_server.py`: the server against `tests/fake_engine.py` (no model, seconds).
With the model: `results/server/endgame.txt`, `results/server/pi.txt`, and
`results/server/stream_check.py` (a stream against the same request without it).
