# The FreeHand coding harness on this engine

[FreeHand](https://github.com/microsoft/FreeHand) is a coding agent for the terminal with one tool, `bash`, whose model manages its own
context. It talks to our HTTP server over the Anthropic Messages API. This page is FreeHand's side; the server's: [server.md](server.md). The other
harness we use: [pi.md](pi.md).

## Setup

1. **The server**, on the machine with the model, once it is built and checked ([QUICKSTART.md](../QUICKSTART.md)):

       scripts/serve.sh                       # --host 0.0.0.0 for FreeHand on another machine, on a network you trust: there is no password

   It is ready when it prints `listening 8080`.

2. **FreeHand**, on any machine that reaches the server (tested: 0.1.6). With [uv](https://docs.astral.sh/uv/):

       uv tool install freehand-ai

3. **The server, in `~/.freehand/config.json`:**

       {
         "provider": "anthropic",
         "api_base": "http://127.0.0.1:8080",
         "auth": "api_key",
         "api_key_env": "FREEHAND_API_KEY",
         "model": "deepseek-v4.1-flash-1214",
         "reasoning_effort": "medium",
         "context_window": 262144,
         "max_output_tokens": 32768,
         "session_titles": "off"
       }

   | field | |
   |---|---|
   | `api_base` | the server's address, without `/v1` |
   | `auth`, `api_key_env` | FreeHand wants a key for this API (`"auth": "none"` fails); the server does not read it. The next step saves one |
   | `model` | only a label: the server serves the release it was started with, whatever name a request has |
   | `context_window` | the server's context, never more |
   | `max_output_tokens` | the most FreeHand asks for in one reply |
   | `session_titles` | `auto` would send a request of its own to name a session, and the engine keeps one context |

4. **A key**, any word, saved under that name:

       echo none | freehand login --key-env FREEHAND_API_KEY

5. **A first task:**

       mkdir /tmp/freehand-check && cd /tmp/freehand-check && echo "The answer is 42." > notes.txt
       freehand -p "What does notes.txt say?"

   About 13 s, and two lines in the server's log: a tool call, then the answer.

## Running it

In the directory it should work in. It has no sandbox: it runs shell commands with your permissions, without asking.

    freehand                    # a session; -c goes on with the last one here
    freehand -p "..."           # one task without the interface

`--effort`: `low`, `medium`, `high`, `xhigh`, `max`. There is no level without reasoning: it refuses `none` for this model.

## What to expect

- **Every new session runs its first prompt**, 4-10 s for ~800 tokens. The system prompt has the session's own path near its start, so two
  sessions share too little for the engine to keep ([requests.md](requests.md), "A kept context").
- **Later requests of a session run only what is new**, with `-c` too. The engine keeps one context: another session in between, a
  restart, or another `--effort` makes the whole conversation run again, about 50 s at 30,000 tokens.
- **So does the model's own editing.** FreeHand tells the model where its transcript is and that it may shorten it. It saves tokens where they cost money;
  here the edited conversation no longer goes on from the engine's context.
- **A tool call appears when it is complete.** While the model writes a long command nothing arrives.
- **Esc cancels** the request: a reply within a second, a prompt within ~10 s.
- **Near the end of the window** FreeHand summarizes older messages: at `context_window` minus 16,384 tokens, so at about 246,000. For
  another size start the server with `MAX_CTX=N scripts/serve.sh` and set the same `context_window`.

## When it does not work

| what is seen | cause |
|---|---|
| `did not accept the API key (HTTP 401)`, `asked for an API key and none was sent (HTTP 401)` | no key is saved under the name in `api_key_env` (`freehand status`), or `api_key_env` is missing. The message is FreeHand's own, and no request reached the server |
| a connection error, no request in the server's log | `api_base` points elsewhere (`curl <api_base>/health`) |
| `the context no longer fits the model's window` | `context_window` is larger than the server's `--max-ctx` |
| a request `(0 kept)` in the middle of a session | the model edited its transcript, or something else used the server; the `# context:` lines in the server's log show where the prompt and the context part |
| everything several times slower | the model is not in memory after a reboot ([running.md](running.md)) |

## Looking at a session

`scripts/session_trace.py ~/ds-serve-logs/<date>-<time>` makes a trace of where the time went. With FreeHand on the same machine it finds the session in
`~/.freehand` and shows each tool call's own time. The server's logs have no session id from FreeHand: `session` in `--log` is a hash of
the conversation's start ([server.md](server.md), "The log").

Not tried: its web and desktop interfaces, MCP servers, and `compaction` switched on.
