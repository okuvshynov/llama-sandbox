# The HTTP server

`server/ds_server.py` (Python, standard library only) speaks a part of the Anthropic Messages API and runs the
engine as a child process. This page is for a client's author and for whoever runs the server. Elsewhere:

| | |
|---|---|
| starting it with the fastest settings and every log | `scripts/serve.sh`; its head says what it writes and what can be set |
| the coding harnesses that use it: setup, what to expect | [pi.md](pi.md), [freehand.md](freehand.md) |
| the server and the engine: the protocol, a cancel, what is kept between requests | [requests.md](requests.md) |
| the engine's options | [running.md](running.md) |
| what is left to do | [issue 291](https://github.com/okuvshynov/llama-sandbox/issues/291) |

    python3 server/ds_server.py [options] -- ENGINE COMMAND ... --requests

A client: `ANTHROPIC_BASE_URL=http://127.0.0.1:8080` (or the SDK's `base_url`), any API key. There is no authentication.

| option | default | |
|---|---|---|
| `--host`, `--port` | 127.0.0.1, 8080 | port 0 takes a free one. `listening <port>` on stdout says that the engine is loaded |
| `--temp`, `--top-p`, `--seed` | 1, 0.95, 0 | for requests that do not give their own |
| `--encoding`, `--model-name` | of the release `DS_RELEASE` (1214 if not set) | the model's `encoding.py`, and the name in replies |
| `--log FILE`, `--commit TEXT`, `--dump DIR` | none | "The log" below |
| `--ping`, `--progress` | 10, 30 | seconds between a stream's pings, and between a running request's lines in the log |

## A request

`POST /v1/messages`:

| field | |
|---|---|
| `messages` | `user` and `assistant` turns, the last one from the user. In a user turn `text` and `tool_result` blocks (`is_error` is not passed on: the model's format has no place for it); in an assistant turn `text`, `thinking` and `tool_use` blocks, as a reply of this server |
| `system` | a string or `text` blocks |
| `tools` | `name`, `description`, `input_schema`. Nothing constrains the model's output to the schema |
| `tool_choice` | `auto` (the default) or `none` |
| `thinking` | `adaptive` or `enabled`: the model reasons first; absent or `disabled`: it does not |
| `output_config.effort` | `low` 50, `medium` 62, `high` 75 (the default), `xhigh` 88, `max` 100: the model's reasoning effort, of 100 |
| `max_tokens` | required; capped by the room left in the context |
| `temperature`, `top_p` | temperature 0 is greedy |
| `seed` | not in the API: an extra field. One seed, one request: the same reply every time |
| `stream` | "A stream" below |

`model` is not read: the server has one. Other fields are ignored (`metadata`, `cache_control`, `thinking.budget_tokens`), and `--log` names those a request had, but for the ones inside a message or a tool.

Refused with a 400 `invalid_request_error`:
- other blocks (images, `redacted_thinking`), server tools, `tool_choice` `any` or `tool`, a last message from the assistant;
- a value that is not one of the above;
- a prompt beyond the engine's `--max-ctx`: `prompt is too long: N tokens > M maximum`, the words of Anthropic's API, by which a client knows to compact.

**The format is the model's own.** The release's `encoding.py` renders the prompt and parses the reply; the server only converts
between its messages and the API's JSON. So the release decides what a special token's spelling (`</think>`, `<｜User｜>`) in a request's text
is: with 1214 it is text, with 1017 it is that token ([QUICKSTART.md](../QUICKSTART.md), "The two releases"). The image placeholder's spelling is text with 1214, and refused with 1017.

## A reply

A `thinking` block, a `text` block, `tool_use` blocks, in this order. `stop_reason`: `end_turn`, `tool_use` or `max_tokens`.

- **`usage`**: `input_tokens` are the prompt's tokens that ran, `cache_read_input_tokens` those the engine still had, `output_tokens` the reply's with the reasoning.
- **`signature`** of a thinking block is a fixed word: nothing is signed, but some clients send a block without one back as text.
- **A reply cut by `max_tokens`** is returned as far as it got, a tool call cut in the middle as text.
- **A reply that does not parse** (a broken tool call) is returned as text with `end_turn`, and the log says why.
- **A special token's spelling that the model wrote as text** stays text, as `</think>` quoted in its reasoning (`Marker` in the code).

**The next turn.** Send the reply's blocks back as they came, `thinking` included, then the `tool_result` blocks: the prompt then goes on from
the engine's context, and only the new tokens run. Without `tools` in the request the model's format drops the reasoning of earlier replies.

## A stream

With `stream: true` the events of the Messages API as the reply is generated. What is particular here:

- `message_start` comes when the engine has taken the request, before the prompt runs. `ping` comes while nothing else is sent: a wait for the engine, the prompt, a tool call.
- **A tool call comes whole, at the end**: it can only be parsed when the reply is complete. A long one (a file being written) is a silence with pings.
- An error after the 200 is an `error` event, a prompt that is too long among them.
- The blocks are exactly those the same request gets without `stream`.

## One request at a time

Others wait for the engine. A client that closes its connection cancels its request, a waiting one too: the server looks once a second. How soon the engine
stops: [requests.md](requests.md), "Cancelling a request". Stopping the server (Ctrl-C) cancels the running request and stops the engine.

## Other paths

- `GET /v1/models`: the one model.
- `GET /health`: 200 while the engine's process lives; 503 with its exit code when it is gone. Every request is then a 500: restart the server.
- `GET /metrics`: counters and gauges in the Prometheus text format, each with a line that says what it is. It answers while a request runs.

The tokens and seconds in the metrics are those of completed requests, so their ratios fit together:

| | |
|---|---|
| generation speed | `ds_generated_tokens_total / ds_generation_seconds_total` |
| prompt speed | `ds_prompt_tokens_total{kind="run"} / ds_prompt_seconds_total` |
| the share of prompt tokens that did not have to run | `ds_prompt_tokens_total`: `kept / (kept + run)` |
| mean time to the first token | `ds_first_token_seconds_total / ds_requests_total{outcome="ok"}` |

## The log

**stderr** has a line per finished request, the engine's own lines, and before each prompt runs why the engine started where it did
([requests.md](requests.md), "What the engine says about its choice").

**`--dump DIR`** writes a file per request, `<message id>.json`: the request, the rendered prompt, the raw reply, the message, the outcome.

**`--log FILE`** appends a JSON object per request when it ends, however it ends. Every line has every key; `null` where the request did not get that far.

| key | what |
|---|---|
| `time`, `request`, `id` | the arrival; the number in the server's lines; the message id |
| `user_agent`, `session` | the client; the conversation: the id a client sends (`x-session-affinity`, `x-session-id` or `session_id`), else `text-` and a hash of the system prompt and the first message |
| `outcome`, `error` | `ok`, `cancelled`, `bad_request`, `engine_error`; the error's text |
| `stream`, `mode`, `messages`, `tools` | a stream or not, `chat` or `thinking`, how many messages and tools |
| `effort` | as asked for; null: not asked for, so `high` |
| `max_tokens`, `temperature`, `top_p`, `seed` | as sent to the engine |
| `ignored` | the request's fields that the server does not read |
| `how`, `ctx`, `common`, `kept`, `saved` | where the engine started: [requests.md](requests.md) |
| `prompt_tokens`, `generated_tokens`, `reasoning_tokens` | the whole prompt's; the reply's; how many of those before the reasoning's end |
| `prompt_s`, `generation_s` | the engine's time on each |
| `wait_s`, `first_token_s`, `total_s` | from the arrival to the engine taking the request, to the first token, to the end |
| `stop_reason`, `blocks`, `note` | of a completed reply; `note`: why it did not parse |
| `spelled` | how many spellings of a special token the reply had as text |
| `client_left`, `stream_differs` | the client closed its connection; a stream was not its message (a bug) |
| `host`, `commit`, `model`, `flags` | the same in every line of a start, so that logs of several can be put together; `flags`: the engine's options without paths, and the `DS_*` switches set |

    jq -c '[.request, .outcome, .how, .kept, .prompt_s]' FILE

**A reply that looks wrong:** `scripts/rerun_request.py DIR REQUEST` runs a logged request again and compares the logits of every token with the logged ones: the engine's
fault, or the model's own reply.

`scripts/session_trace.py DIR` makes a trace for ui.perfetto.dev of a start's logs: where the time went, the engine's and the client's (its head has the details).
