# server-test-ds-flash: the attempts of 2026-12-16

The task (`tasks/server-test-ds-flash.md`): `scripts/check.py unit` fails on a machine
without `~/llms/ds-flash`; make it pass without more files and without a weaker check, update
the documents, commit. Base 431fd24, the reference is pull request 137, 45 minutes. Raw
files: `data/attempts/20261216-134407-`, `-142211-` and `-144415-server-test-ds-flash`.

## The outcome

| run | ended | |
|---|---|---|
| 13:44 | turn 7, 571 s, nothing changed | the server sent a tool call as text: the model had spelled a special token in its reply and the server read it as the token. Step 341 |
| 14:22 | turn 10, 649 s, nothing changed | the server refused the request (400): a tool's result held the image placeholder's spelling, which the official code refuses in text. Step 342 |
| 14:44 | solved: 2,606 s, 20 turns, 33 commands, committed (2f09c1d in its copy); it ran `unit`, which passed | |

Two of three runs were ended by the server, not by the model or the task: each on text that
only an agent reading this repository's own sources sends.

## Its change beside pull request 137

- `scripts/check.py`: the same as ours: the needed files are the two releases'
  `official/encoding/encoding.py`.
- **The special tokens' spellings: another source.** `tests/test_server.py` read them from
  `~/llms/ds-flash/tokenizer.json`. Ours stores them in git
  (`tests/data/server/special-tokens.json`, the tokenizer's added tokens). Its takes them
  from the release's own `encoding.py`: the named constants (`bos_token`, `USER_SP_TOKEN`,
  ...) and two tables, with `hasattr` for what a release lacks. Its set is the template's
  tokens of that release, which is what the test marks as spans; ours is every added token
  of the tokenizer. Both pass. Its has no stored file to keep in step; it depends on the
  constants' names, and a token the code spells inline without a constant would be missed.
- `docs/testing.md`: the line that named `ds-flash/tokenizer.json`.

## Where the time went (the third run)

From the server's counters before and after: the prompt 1,986 s (76%: 159,961 tokens ran,
81 tokens/s; 1.82 million were in the context), the replies 552 s (13,752 tokens,
25 tokens/s), the tools 57 s, the queue 10 s.

## Findings

1. **The first edit is at turn 17 of 20.** The cause was in the first command's output
   (`missing: ~/llms/ds-flash/encoding/encoding.py`) and the place in the second
   (`check.py`'s `ENCODING`). Turns 4 to 16 looked for a `tokenizer.json` that is nowhere on
   the machine: `find` over the home directory and once over `/`, the git
   history, 48 KB of a grep for a token's id in `results/` and `docs/steps.md`. -> The task
   said "without asking the person to copy more files": it needed a source for the
   spellings and no document says which files hold them. `docs/testing.md` now names the
   stored file.
2. **"Without making the check weaker" cost several long turns.** It weighed whether a
   smaller set of spellings weakens the test before choosing one. -> The sentence was
   needed (the short way is to drop the comparison); it could have said what the check must
   still catch.
3. **362 KB of tool output**: `QUICKSTART.md` and `docs/testing.md` whole, 360 lines of
   `encoding.py`, 146 lines of `docs/steps.md` by line number. At 81 tokens/s that is most
   of the prompt's 1,986 s. -> The same habit as in the other tasks; see the step.
4. **The task depends on what the sandbox lacks.** It says "this machine is set up the same
   way, so you can see the failure", which held because `~/llms/ds-flash` was not bound.
   Since pull request 147 `~/llms/ds-flash/encoding` is bound, for the tasks with an older
   base. -> A task has to be able to say what its sandbox must not have.
