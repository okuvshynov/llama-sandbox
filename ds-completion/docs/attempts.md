# Attempts: a weaker model works on a task here, and we read where it went

The model our server serves is weaker than the people and models that wrote this code, and
knows none of it. Given a task in this codebase through the pi harness ([pi.md](pi.md)), where
it searches, what it misreads and where it stops says what is hard to find or to follow. The
task being done is not the point; the path is. This continues "the places readers found hard
to follow" ([issue 289](https://github.com/okuvshynov/llama-sandbox/issues/289)) with another kind of reader.

## A task

A file of `results/attempts/tasks/`: lines `base:` (the commit the model starts from),
`reference:` (what we did), `minutes:` (the limit), a line `---`, and then the text the model
gets. So far every task is **a pull request replayed**: the commit before one that is merged,
and the request as a person would write it, with the symptom or the wish and without the
files or the solution. What we merged is then the thing to compare with.

## A run

    scripts/attempt.sh copy-negative-time          # one at a time: a second start exits
    scripts/attempt_read.py data/attempts/<date>-<time>-copy-negative-time
    scripts/attempt_times.py data/attempts/<date>-<time>-copy-negative-time
    scripts/attempt.sh --in data/attempts/<...> 'python3 scripts/check.py unit'    # a command in its sandbox, afterwards

The server (`SERVER`, 192.168.2.2:8080 unless set) must be up and not in use by anyone else:
the script holds a lock against a second attempt, and cannot see a person's own requests.

What the model works in:
- **A copy of the repository at the task's commit**, with the history up to it and nothing
  later, built before the model starts. It stands at `~/projects/llama-sandbox`, where the
  documents say the repository is.
- **A sandbox** (bwrap; pi itself asks no permission for anything). The disk is read-only.
  The home directory is empty but for pi, node, the llama.cpp build, the checks' Python
  environment, the releases' `official/` directories and the tokenizer's file
  (`~/llms/ds-flash/tokenizer.json`, with which the official code gives a prompt's ids;
  `~/llms/ds-flash/encoding` too, for a task whose base still looks there): no `~/.ssh`, no
  GitHub credentials.
  No network: the server alone, through a socket (`scripts/attempt_proxy.py`). Writable: the
  copy and `/tmp`.
- **The GPUs, and the model on huge pages if this machine has it** (read-only, as
  `DS_MODEL`): the engine and the checks can run inside. The weights on the disk are never
  visible, so nothing can read them into the page cache beside the pool.
- **CLAUDE.md files as pi loads them**: what a newcomer with an agent gets.

What is left, in `data/attempts/<date>-<time>-<task>/` (not in git): the task, `info.txt`,
the build's log, pi's events and session, the server's counters before and after,
`diff.patch` against the task's commit, and the copy itself.

## What the model is given

Two variables of `scripts/attempt.sh` change it, for a comparison on one task; `info.txt` has
both. `CONTEXT=all|project|none`: the `CLAUDE.md` files pi loads before the task: all it
finds (the default: this project's and the sandbox's, 20,000 tokens), this project's alone,
or none. `CAP=N`: a tool result's text is cut to its first N bytes, with a line that says
how much there was (`scripts/attempt_cap.ts`, a pi extension; pi's own limit is 50 KB). A long
task is run with `CAP=8000` (step 345).

## Reading one

1. **The result.** `diff.patch` beside the reference; `scripts/check.py unit` on its tree
   (`attempt.sh --in`), and the reference's own check.
2. **Where the time went**, from `scripts/attempt_times.py`: a row per turn (the prompt's
   tokens, those that ran, the prompt's seconds, the reply's tokens and seconds, the tools'
   seconds), then the totals. pi does not see how a request's time is divided, so the server's
   counters are read twice a second while it works (`requests.jsonl`), and each request is
   joined to its turn by the tokens it generated. A turn marked `LOST` did not continue the
   context. The table says itself when it cannot be trusted: a turn without its request,
   several requests in one read (someone else used the server), parts that do not add up to
   the wall time. `--row` gives the totals in one line, for a table of attempts.
3. **The path**, from `scripts/attempt_read.py`: the files it opened and the searches it ran,
   in order; how many turns to the first right file; each dead end and what sent it there
   (a name, a stale comment, a document); each statement about the code that is false; the
   commands that failed; where it stopped.
4. **The findings**, in `results/attempts/<date>-<task>.md`: the outcome in a line, the path
   in short, and each finding as what misled it and what to change. A finding that names a
   pattern becomes a line of [issue 289](https://github.com/okuvshynov/llama-sandbox/issues/289); a stale comment or a missing
   pointer is fixed in a small pull request of its own.

One attempt is one sample of a model that does not answer the same way twice: a finding
counts when the path shows the cause in the code or the documents, not because the attempt
failed.
