# chat-literal: the attempts of 2026-12-16

The task (`tasks/chat-literal.md`): `--chat`, `--think` and `-i` read a special token's
spelling in the user's text as that token; make them read it as text, add a check, update
the documents, commit. Base 2a77be9, the reference is pull request 132, 60 minutes.
Model: DeepSeek-V4.1-Flash-1214 served by this engine on the second machine, through pi 1.5.2.
The raw files are in `data/attempts/20261216-152901-chat-literal` and
`data/attempts/20261216-185507-chat-literal` (not in git).

## The outcome

| | first run (15:29) | second run (18:55, after steps 341-343) |
|---|---|---|
| ended | the time limit | the time limit |
| the engine change | done, built, 44 and 70 tokens | done, built, 44 and 70 tokens |
| a check | none | `tests/turns_check.py`, in `default` and `complete`; passed |
| documents | none | `running.md`, `testing.md`, `overview.md`, `plan.md`, `check.py`'s head |
| a step in `docs/steps.md` | none | none, though the documents name "step 340" |
| committed | no | no |
| turns, shell commands | 23, 47 | 25, 48 |
| first edit at turn | 13 | 10 |

Neither run finished, and both had the engine change right at the first build.

## Its change beside pull request 132

**The engine: the same design.** A lambda appends each template token to the text and notes
its span, the user's text goes in between, `tokenize_spans` reads the result; a raw prompt
keeps `tokenize_text`. Ours is one function (`turn_tokens`); its is a struct and two
(`turn_prompt`, `tokenize_turn`). On a template token the vocabulary does not have, ours
prints and exits, its throws `std::runtime_error`, which `main` catches. It also corrected
the file's head comment, which ours left.

**The check: wider than ours.** Ours added two starts to `tests/outputs_check.py`: `--chat -p`
and `--think -p`. Its `tests/turns_check.py` has five: those two, a raw `-p` (21 tokens: that
it is unchanged), and `-i` with two turns in each mode (44, 44 and 70, 45). The task asked
for `-i` and for the raw prompt to stay; ours checks neither. Run on today's `main`, its
check passes (`[21] [44] [70] [44, 44] [70, 45]`), so on these cases the two engines agree.
Its counts for the second turns and for the raw prompt are its own arithmetic from the
template, not the official code's output: it could not run the tokenizer (below).

**The documents: more than ours.** It added the row to `docs/testing.md` and the lines of
`docs/overview.md`, which ours did not touch. It wrote no step, and so its documents point
to a "step 340" that does not exist in its tree.

## Where the time went (second run, `scripts/attempt_times.py`)

| | seconds | share | |
|---|---|---|---|
| the prompt | 1,867 | 52% | 152,506 tokens ran, 82 tokens/s |
| the replies | 1,251 | 35% | 31,480 tokens, 25 tokens/s |
| the tools | 396 | 11% | 48 calls; 263 s is one `check.py default` |
| the queue | 9 | 0% | |

No turn lost its context (the first run lost one at turn 8: 1,253 s, step 343). Turns 1-9
are reading: 137,000 tokens, 1,548 s, 43% of the hour, before the first edit.

## Findings: what cost it time, and what to change

1. **It reads whole files in ranges of hundreds of lines.** 436 KB of tool output:
   `apps/ds_completion.cpp` from line 260 to 1080, `check.py`, `testing.md`, `running.md`,
   `overview.md`, `plan.md`, `requests.md`, `server.md`, and `sed -n '13640,13790p' docs/steps.md`.
   The change touches 40 lines of one function. At 82 tokens/s every 10 KB read is about
   30 s. -> The model's habit, not a fault of the code; but nothing in `CLAUDE.md` tells a
   reader that the turn's rendering is one function (`turn_text`), or how to find where an
   option is handled. A line per option in "Where things are" may save the sweep. To try: a
   limit on a tool result's size in the harness, and a run with `--no-context-files`.
2. **"Update the documents that your change makes wrong" is nine documents to this reader.**
   It grepped `testing.md`, `running.md`, `overview.md`, `prefill.md`, `requests.md`,
   `QUICKSTART.md`, `README.md`, `plan.md`, `server.md` and read most of them, to change
   four. `CLAUDE.md` has the rule ("Options: `docs/running.md`. A check: `docs/testing.md`"),
   and the model followed it, but only after reading everything. -> Nothing to change in the
   rule. The finding is about us: our own pull request 132 missed `docs/testing.md` and
   `docs/overview.md` for a check it added, by that same rule.
3. **The reference could not be run in the sandbox.** `tokenizer.json` is not bound, so
   `encoding.py`'s `tokenize_prompt` cannot give ids there. Both runs looked for it (five
   commands in the second, `find /home/oleksandr -name tokenizer.json`), and the second
   derived the expected counts by hand. -> A fault of the harness. Bind each release's
   `tokenizer.json` read-only.
4. **`unit` fails at this base for a reason outside the task.** The server test wants
   `~/llms/ds-flash/encoding/encoding.py` (fixed later, pull request 137). The model ran
   `unit`, then `default` (263 s), saw the same failure in both and spent its last turns on
   it. -> A fault of the harness: a task whose base is older than pull request 137 needs
   that path bound, or the task's text has to say that this check fails there.
5. **It ran `default` after `unit` had already failed on the same check.** 263 s for a
   result it had. -> `check.py` could say, when `unit` fails inside `default`, that the rest
   was still run and why; today the last line is only "FAILED: 1 of 13 checks".
6. **It named a step without writing one.** `CLAUDE.md` says a change of what the engine
   computes is a step; it read the end of `docs/steps.md` and the index (turns 4, 5, 8),
   chose the number 340, used it in five places, and left the step for last. -> Not a fault
   of the documents. In the order of `CLAUDE.md`, "the step is written" is part of "the code
   is ready"; the model did it in the other order and ran out of time.

## What we take from its change

- `-i` and the unchanged raw prompt are not in any check of ours for step 340. Its five
  cases pass on `main` and cost 33 s; the two `-i` ones and the raw one belong in
  `tests/outputs_check.py` beside ours, with the counts taken from the official code.
- The row of `docs/testing.md` and the lines of `docs/overview.md` for step 340's check.
