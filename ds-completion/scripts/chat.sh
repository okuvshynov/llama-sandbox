#!/usr/bin/env bash
# An interactive chat session with the runtime's fastest configuration (scripts/fastest.sh;
# README step 108):
# one line per turn, an empty line or Ctrl-D ends it. Notes (load, per-turn speed) go to stderr:
# 2>/dev/null hides them and the "> " prompt.
#
#   scripts/chat.sh [--think [--effort max]] [--think-show all] [-n 30000] [more ds-completion options]
# --think: with reasoning; earlier turns' reasoning is dropped from the context (README step 109).
# The reasoning is shown as one moving line that the answer replaces (README step 147);
# --think-show all prints it in full, --think-show none hides it.
set -u
cd "$(dirname "$0")/.."
. scripts/fastest.sh
exec "${FASTEST[@]}" --chat -i -n 30000 --think-show line "$@"
