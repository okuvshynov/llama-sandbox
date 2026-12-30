# `--requests`: prompts on stdin, replies on stdout

One engine process, loaded once, answers one request after another. This page is the protocol between it and
the program that starts it, such as the HTTP server ([server.md](server.md)), and what the engine keeps between requests.

    bin-hip/ds-completion -m $M --rt $F8 [options] --requests

Not with `-p`, `-f`, `-i`, `--chat`, `--think`, `--record`. stdout is the protocol alone; the engine's own lines (`# ...`) go to stderr.
After the load the engine says `ready`.

`--chat` and `--think` only wrap a text in the chat template, and here the prompt comes wrapped. So whether the model reasons is in the prompt: one that
ends in `<think>` gets the reasoning, `</think>` and the answer; one that ends in `</think>` gets the answer at once. To the engine both are the same.

## A request

    gen n=N [temp=T] [top_p=P] [seed=S] [keep=0|1] bytes=B [spans=K]
    <B bytes><K bytes>

| field | |
|---|---|
| `bytes` | the prompt's length. It is the whole prompt as UTF-8 text with the special tokens written out, `<｜begin▁of▁sentence｜>` included, as the model's `encoding.py` renders it. The engine adds nothing |
| `n` | the most tokens to generate, capped by the room left under `--max-ctx` |
| `temp`, `top_p`, `seed` | 0, 1, 0 if not given (greedy); the command line's values are not used |
| `spans` | the length of a list that follows the prompt: the byte ranges that are special tokens, as `0-21 21-31 68-83` (the end exclusive, ascending). Everything outside them is text, also where it spells a special token. Without the field every such spelling is the token; `spans=0`: there is none |
| `keep=0` | run on an empty context, whatever is kept: a control for tests |

The next request follows right after; empty lines between requests are skipped. The end of input ends the engine.

## The reply

    prompt tokens=.. n=.. kept=.. ctx=.. common=.. how=continue|saved|empty
    tok <id> <the token's bytes in hex>
    ...
    end stop=eos|length|cancel prompt_tokens=.. kept=.. saved=.. gen_tokens=.. prompt_s=.. gen_s=..

- **`prompt`** comes when the request is accepted, before the prompt runs. `n` is after the cap. The others say where it starts:
  - `ctx`: the tokens the context held; `common`: how many of them the prompt starts with;
  - `how`: on from the context (`continue`), from the saved point (`saved`), or whole (`empty`); `kept`: the prompt's tokens that do not run again.
- **`tok`** comes for each token as it is generated, special tokens included, in hex because a token can be a part of a character. One without text has no third field.
  The end-of-sequence token is not sent.
- **`end`**: `length`: `n` tokens were generated. `saved`: where the saved point is now, in tokens (0: none). `prompt_s`: the time of the tokens that ran.

## Errors

`error <message>` comes in place of a reply:
- **a value out of range, a bad span, an empty or a too long prompt**: the engine goes on with the next request;
- **a header that cannot be followed** (an unknown word or field, no `bytes`): the message ends with `; closing` and the engine exits, since it cannot
  know where the next request starts.

An error inside the engine ends the process.

## Cancelling a request

The signal `SIGUSR1` stops the request that is running. The reply ends with `end stop=cancel` after the tokens made so far.

- During a reply it takes effect before the next step. During a prompt: before the next chunk of 512 tokens (up to ~10 s), and with `--prefill-load`
  and 700 tokens or more before the next layer.
- The context keeps what was run, but for a prompt with `--prefill-load`: it is put back to where that prompt began.
- Send it only while waiting for an `end`, and read up to that `end` before the next request. A signal between requests is forgotten.

## A kept context

After a request the context holds its prompt and the reply's tokens that were run. The next prompt starts at the first of these that fits:

1. **`continue`**: it starts with all of the context and has more. This is a conversation sent again with one more turn.
2. **`saved`**: it starts with all tokens of the saved point. This is another conversation with the same system prompt and tools.
3. **`empty`**: anything else runs whole.

The reply does not depend on which it was, with one exception below: a position's state is the same however the tokens before it were split into passes.

**The saved point.** There is one.
- It is set when a prompt runs whole and shares its first 64 tokens or more with the context: at the place where the two part. So the
  second conversation sets it and the third is the first to use it.
- It stays until a prompt comes that does not start with all of its tokens. That one runs whole, and may set a new one.
- So two groups of conversations with different system prompts that take turns end each other's point every time. And if two first messages begin with the
  same words, the point lies after those words, and the next conversation that begins otherwise ends it.

**The exception: the model's own tokens** (step 343). A reply comes back as text, and the tokenizer may split that text otherwise than the model wrote it
("k" "Bos", "kB" "os"). For a request with spans the engine therefore compares the text: if the context's tokens spell the prompt's start, they stay, and
only the text after them is tokenized. The same request with `keep=0` reads all of it by the tokenizer, so its reply can
differ. A request without spans is compared by tokens alone, and such a conversation starts over.

## What the engine says about its choice

On stderr, before a prompt runs:

    # context: held 1527 tokens, the prompt (1526 tokens) starts with 1518 of them: it starts on the empty context; a point is saved at 1518
    # context: they part at token 1518: the context has 10232 "Color", the prompt 40 "F"; before it " jumps over the lazy dog. <｜User｜>", then the context "Color: name one.<｜Assistant｜></think>Brown", the prompt "Fruit: name one.<｜Assistant｜></think>"

The second line comes when the two part, with the text on both sides.

**When a conversation's next turn does not go on** (`common` below `ctx`), look there. Either the client sent the reply back in other words than the model wrote
(a changed space, a tool call's arguments written anew, the reasoning left out), or another request came in between.
