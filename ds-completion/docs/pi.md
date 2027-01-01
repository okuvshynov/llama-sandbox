# The pi coding harness on this engine

[pi](https://github.com/earendil-works/pi) is a coding agent for the terminal. It talks to our HTTP server over the
Anthropic Messages API. This page is pi's side; the server's: [server.md](server.md).

## Setup

1. **The server**, on the machine with the model, once it is built and checked ([QUICKSTART.md](../QUICKSTART.md)):

       scripts/serve.sh                       # --host 0.0.0.0 for pi on another machine, on a network you trust: there is no password

   It is ready when it prints `listening 8080`.

2. **pi**, on any machine that reaches the server. It needs Node 22.19 or newer. pi's own installer gives a `pi` command (tested: 1.5.2):

       curl -fsSL https://pi.dev/install.sh | sh

3. **The server, in pi's `~/.pi/agent/models.json`** (add `ds` to its `providers` if there are others):

       {
         "providers": {
           "ds": {
             "baseUrl": "http://127.0.0.1:8080",
             "api": "anthropic-messages",
             "apiKey": "none",
             "models": [
               {
                 "id": "deepseek-v4.1-flash-1214",
                 "reasoning": true,
                 "thinkingLevelMap": { "xhigh": "xhigh", "max": "max" },
                 "contextWindow": 262144,
                 "maxTokens": 16384,
                 "compat": { "forceAdaptiveThinking": true, "sendSessionAffinityHeaders": true }
               }
             ]
           }
         }
       }

   | field | |
   |---|---|
   | `baseUrl` | the server's address, without `/v1` |
   | `apiKey` | pi wants one; the server does not read it |
   | `id` | only a label: the server serves the release it was started with, whatever name a request has |
   | `thinkingLevelMap` | without it pi sends `high` for these two levels; the others need no entry |
   | `contextWindow` | the server's context, never more |
   | `maxTokens` | the most pi asks for in one reply |
   | `forceAdaptiveThinking` | pi sends a reasoning effort. Without it, it sends a token budget, which the server ignores |
   | `sendSessionAffinityHeaders` | pi sends its session's id, which the server's log keeps |

   `pi --offline --list-models ds` then prints the model.

4. **A first task:**

       mkdir /tmp/pi-check && cd /tmp/pi-check && echo "The answer is 42." > notes.txt
       pi --offline --no-session --model ds/deepseek-v4.1-flash-1214 --thinking medium -p "What does notes.txt say?" < /dev/null

   About 12 s, and two lines in the server's log: a tool call, then the answer.

## Running it

In the directory pi should work in (it reads and writes files there and runs shell commands without asking):

    pi --offline --model ds/deepseek-v4.1-flash-1214 --thinking medium

- `--offline` skips pi's own network calls at start.
- `--thinking`: `off` (no reasoning), `minimal` or `low`, `medium`, `high`, `xhigh`, `max`.
- `-p "..."` runs one task without the interface. **It needs `< /dev/null`:** pi waits for its standard input to end before it sends anything, which looks like a hang.
- The defaults are in `~/.pi/agent/settings.json`:

      { "defaultProvider": "ds", "defaultModel": "deepseek-v4.1-flash-1214", "defaultThinkingLevel": "medium" }

## What to expect

- **The first two conversations wait about 10 s** for pi's system prompt and tools (~1,500 tokens; more with an `AGENTS.md`). From the third on they are kept
  and the reply starts at once, as long as the directory, the `AGENTS.md` and `--thinking` stay the same. Why: [requests.md](requests.md), "A kept context".
- **Later requests of a conversation run only what is new.** The engine keeps one context: a second pi session in between, or a restart, makes
  the whole conversation run again, about 50 s at 30,000 tokens.
- **A tool call appears when it is complete.** While the model writes a long file nothing arrives, and pi shows its working indicator.
- **Esc cancels** the request: a reply within a second, a prompt within ~10 s.
- **The same conversation gives the same replies**: they are sampled with one fixed seed (`scripts/serve.sh --seed N` for another).
- **pi compacts a conversation** at `contextWindow` minus 16,384 tokens, so at about 246,000. For another size start the server with
  `MAX_CTX=N scripts/serve.sh` and set the same `contextWindow`. It must not be larger than the server's (the script warns).

## When it does not work

| what is seen | cause |
|---|---|
| nothing printed, no request in the server's log | `-p` without `< /dev/null`; or `baseUrl` points elsewhere (`curl <baseUrl>/health`) |
| `No models available` | `models.json` is not in the directory pi uses (`~/.pi/agent`, or `PI_CODING_AGENT_DIR`), or is not valid JSON |
| `node: command not found` in a script or over ssh | nvm puts Node on the PATH of interactive shells only |
| an error naming a block type (`image`, `redacted_thinking`) | the server refuses it. A conversation started with another model can carry such blocks |
| `prompt is too long` | the conversation outgrew the context: `/compact`, or raise both limits |
| every request `(0 kept)` in the server's log | something else uses the server in between; the `# context:` lines show where the prompt and the context part ([requests.md](requests.md)) |
| everything several times slower | the model is not in memory after a reboot ([running.md](running.md)) |

What pi sent and what the model wrote is in the server's logs, `~/ds-serve-logs/` ([server.md](server.md), "The log").

Not tried: pi's extensions and MCP servers, and a session resumed after a restart of the server.
