#!/bin/bash
# One attempt of a weaker model at a task in this codebase, to read afterwards where it went
# wrong: the pi harness (docs/pi.md) with the model our server serves, working on a copy of
# the repository at the task's commit, inside a sandbox (docs/attempts.md).
#
#   scripts/attempt.sh TASK                  TASK: a file of results/attempts/tasks/, by its name
#   scripts/attempt.sh TASK --shell 'CMD'    the same copy and sandbox, CMD in place of pi
#   scripts/attempt.sh --in DIR 'CMD'        CMD in the sandbox of an attempt that has ended
#
# SERVER (default 192.168.2.2:8080): the server. Nobody else may use it meanwhile: it would
# queue the requests, and this script cannot see that.
# Two variables for comparing what the model is given (step 344), both said in info.txt:
#   CONTEXT=all|project|none   the CLAUDE.md files pi loads: all it finds (the default: this
#                              project's and the sandbox's above it), this project's alone, none
#   CAP=N                      a tool result's text is cut to its first N bytes (attempt_cap.ts)
# One attempt at a time: a second start exits at once (a lock on data/attempts/lock).
#
# What is left in data/attempts/<date>-<time>-TASK/ (not in git):
#   task.md         the task as it was given
#   info.txt        the commits, the server's release, the command, the times
#   build.txt       the build of the copy before the model starts
#   events.jsonl    pi's events: every message, tool call and result
#   pi.err          pi's standard error
#   session/        pi's own session file
#   diff.patch      what the model changed, against the task's commit (committed or not)
#   metrics-{before,after}.prom    the server's counters
#   requests.jsonl  each request's own numbers, from those counters read twice a second while pi
#                   works (attempt_metrics.py); scripts/attempt_times.py makes the table of turns
#   work/           the copy, as the model left it
#
# The sandbox (bwrap): the disk read-only; the home directory empty but for pi, node, the
# llama.cpp build, the Python environment of the checks and the releases' official/
# directories, the tokenizer's file (~/llms/ds-flash/tokenizer.json: the official code needs it to
# give a prompt's ids, ref/tokenize_cases.py) and ~/llms/ds-flash/encoding (where the server's test
# looked for the official code before pull request 137: a task with an older base); no ~/.ssh, no GitHub credentials, no model weights on the disk (the copy on huge
# pages read-only, if there is one, as DS_MODEL); no network but the server,
# through a socket; writable: the copy, at ~/projects/llama-sandbox as the documents name it,
# and /tmp.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
DS=$(cd "$HERE/.." && pwd)
REPO=$(cd "$DS/.." && pwd)
SERVER=${SERVER:-192.168.2.2:8080}
ATTEMPTS=$DS/data/attempts
die() { echo "attempt.sh: $*" >&2; exit 1; }
usage() { sed -n '2,/^set -u/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 1; }

# sandbox DIR CMD...: CMD inside the sandbox of the attempt in DIR, in the copy's ds-completion
sandbox() {
  local dir=$1; shift
  local h=$HOME node
  node=$(dirname "$(command -v node)")
  local a=(--ro-bind / / --dev /dev --proc /proc --tmpfs /tmp --tmpfs "$h"
           --dev-bind /dev/kfd /dev/kfd --dev-bind /dev/dri /dev/dri
           --bind "$dir/pi-agent" "$h/.pi/agent"
           --ro-bind "$h/.pi/agent/bin" "$h/.pi/agent/bin" --ro-bind "$h/.pi/agent/install" "$h/.pi/agent/install"
           --bind "$dir/work" "$h/projects/llama-sandbox" --bind "$dir/session" "$h/session"
           --ro-bind "$SOCK" "$h/server.sock" --ro-bind "$HERE/attempt_proxy.py" "$h/attempt_proxy.py")
  local p
  for p in "$h/.nvm" "$h/projects/llama.cpp" "$h/venvs/ds-ref" \
           "$h/llms/DeepSeek-V4.1-Flash-1214/official" "$h/llms/DeepSeek-V4.1-Flash-1017/official" \
           "$h/llms/ds-flash/tokenizer.json" "$h/llms/ds-flash/tokenizer_config.json" "$h/llms/ds-flash/encoding"; do
    [ -e "$p" ] && a+=(--ro-bind "$p" "$p")
  done
  # the model on huge pages, if this machine has it (scripts/model_hugepages.py), with the two
  # small files of its release: the engine can then run inside. A read of huge pages does not
  # fill the page cache; the disk's copy of the weights is never bound.
  local model=
  if [ -d /dev/hugepages/ds ]; then
    a+=(--ro-bind /dev/hugepages/ds /dev/hugepages/ds)
    model=$(ls /dev/hugepages/ds/*-00001-of-*.gguf 2>/dev/null | head -1)
    local l=$h/llms/DeepSeek-V4.1-Flash-1214
    for p in "$l/ds-1214-fp8" "$l/dspark"; do [ -e "$p" ] && a+=(--ro-bind "$p" "$p"); done
  fi
  env -i HOME="$h" ${model:+DS_MODEL="$model"} ${CAP:+ATTEMPT_CAP="$CAP"} USER="${USER:-user}" TERM=dumb LANG="${LANG:-C.UTF-8}" \
      PATH="$h/.pi/agent/bin:$node:/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin" \
    bwrap "${a[@]}" --unshare-net --unshare-pid --die-with-parent --chdir "$h/projects/llama-sandbox/ds-completion" \
      bash -c 'python3 ~/attempt_proxy.py listen 8080 ~/server.sock > /dev/null & sleep 0.3; "$@"' sandbox "$@"
}

# the proxy outside: a socket, SOCK, that goes to the server. In a short directory of its own:
# a socket's path holds 107 characters, and an attempt's directory can be longer than that.
proxy() {
  SOCKDIR=$(mktemp -d /tmp/ds-attempt.XXXXXX) || die "no directory for the socket"
  SOCK=$SOCKDIR/s
  python3 "$HERE/attempt_proxy.py" serve "$SOCK" "${SERVER%:*}" "${SERVER#*:}" > /dev/null &
  PROXY=$!
  trap 'kill $PROXY ${POLL:-} 2>/dev/null; rm -rf "$SOCKDIR"' EXIT
  local i=0
  until [ -S "$SOCK" ]; do i=$((i + 1)); [ $i -gt 50 ] && die "the proxy did not start"; sleep 0.1; done
}

mkdir -p "$ATTEMPTS"
exec 9> "$ATTEMPTS/lock"
flock -n 9 || die "another attempt is running (the lock $ATTEMPTS/lock)"

if [ "${1:-}" = --in ]; then
  [ $# -eq 3 ] && [ -d "$2/work" ] || usage
  DIR=$(cd "$2" && pwd)
  proxy
  sandbox "$DIR" bash -c "$3"
  exit $?
fi

[ $# -eq 1 ] || { [ $# -eq 3 ] && [ "$2" = --shell ]; } || usage
NAME=$(basename "$1" .md)
TASK=$DS/results/attempts/tasks/$NAME.md
[ -f "$TASK" ] || die "no task $TASK"
# a task file: lines "key: value" (base, reference, minutes), a line "---", then the text for the model
BASE=$(sed -n '1,/^---$/s/^base: *//p' "$TASK")
MINUTES=$(sed -n '1,/^---$/s/^minutes: *//p' "$TASK")
git -C "$REPO" cat-file -e "$BASE^{commit}" 2>/dev/null || die "$TASK: base '$BASE' is not a commit"
models=$(curl -sf --max-time 10 "http://$SERVER/v1/models") || die "no server at $SERVER"
MODEL=$(python3 -c 'import json, sys; print(json.load(sys.stdin)["data"][0]["id"])' <<< "$models")

DIR=$ATTEMPTS/$(date +%Y%m%d-%H%M%S)-$NAME
mkdir -p "$DIR/pi-agent" "$DIR/session" || exit 1
sed '1,/^---$/d' "$TASK" > "$DIR/task.md"
echo "# attempt: $DIR" >&2

# the copy: the history up to the task's commit and nothing after it, so the change that was
# made is not there to be found
git clone -q --no-hardlinks "$REPO" "$DIR/work" || exit 1
(
  cd "$DIR/work" || exit 1
  git checkout -q --detach "$BASE"
  git remote remove origin
  git for-each-ref --format='%(refname)' | while read -r r; do git update-ref -d "$r"; done
  git checkout -q -b attempt
  git reflog expire --expire=now --all
  git gc -q --prune=now
  git config user.name "attempt"; git config user.email "attempt@localhost"
) || die "the copy could not be made"
[ "$(git -C "$DIR/work" rev-list --all | wc -l)" = "$(git -C "$REPO" rev-list "$BASE" | wc -l)" ] ||
  die "the copy has commits that are not the base's history"

# pi inside: one provider, the server at the address the proxy listens on
python3 - "$HOME/.pi/agent/models.json" "$DIR/pi-agent/models.json" "$MODEL" << 'E' || die "pi's models.json could not be written"
import json, sys
src = json.load(open(sys.argv[1]))
ds = next(p for p in src['providers'].values() if p.get('api') == 'anthropic-messages')
m = dict(ds['models'][0], id=sys.argv[3], name=sys.argv[3])
json.dump({'providers': {'ds': dict(ds, baseUrl='http://127.0.0.1:8080', models=[m])}}, open(sys.argv[2], 'w'), indent=2)
E
proxy

{
  echo "# scripts/attempt.sh $*, commit $(git -C "$REPO" rev-parse --short HEAD), $(date -Is)"
  echo "task $NAME, base $(git -C "$REPO" rev-parse --short "$BASE"), server $SERVER, model $MODEL, pi $(pi --version 2>/dev/null | head -1)"
} > "$DIR/info.txt"

echo "# building the copy (build.txt)" >&2
sandbox "$DIR" bash -c 'make -j16 && make -j16 HIP=1' > "$DIR/build.txt" 2>&1 || die "the copy does not build: $DIR/build.txt"
git -C "$DIR/work" status --porcelain | grep -q . && die "the build changed tracked files: git -C $DIR/work status"

if [ $# -eq 3 ]; then
  sandbox "$DIR" bash -c "$3"
  rc=$?
else
  CMD=(pi --offline -p --mode json --model "ds/$MODEL" --thinking medium --session-dir "$HOME/session")
  case "${CONTEXT:-all}" in
    all) ;;
    none) CMD+=(--no-context-files) ;;
    project) CMD+=(--no-context-files --append-system-prompt "$HOME/projects/llama-sandbox/ds-completion/CLAUDE.md") ;;
    *) die "CONTEXT: all, project or none" ;;
  esac
  if [ -n "${CAP:-}" ]; then
    cp "$HERE/attempt_cap.ts" "$DIR/pi-agent/attempt_cap.ts"
    CMD+=(-e "$HOME/.pi/agent/attempt_cap.ts")
  fi
  echo "given: CONTEXT=${CONTEXT:-all}, CAP=${CAP:-none}" >> "$DIR/info.txt"
  echo "command: ${CMD[*]} <task.md>, at most ${MINUTES:-45} minutes" >> "$DIR/info.txt"
  curl -sf --max-time 10 "http://$SERVER/metrics" > "$DIR/metrics-before.prom"
  python3 "$HERE/attempt_metrics.py" "$SERVER" "$DIR/requests.jsonl" &
  POLL=$!
  sleep 1  # (its first read is before pi's first request)
  echo "# pi is working (events.jsonl); at most ${MINUTES:-45} minutes" >&2
  t0=$(date +%s)
  sandbox "$DIR" timeout "$(( ${MINUTES:-45} * 60 ))" "${CMD[@]}" "$(cat "$DIR/task.md")" < /dev/null > "$DIR/events.jsonl" 2> "$DIR/pi.err"
  rc=$?
  t1=$(date +%s)
  sleep 1.5  # (the last request's line)
  kill $POLL 2>/dev/null
  curl -sf --max-time 10 "http://$SERVER/metrics" > "$DIR/metrics-after.prom"
  echo "pi ended with $rc after $(( t1 - t0 )) s$([ $rc = 124 ] && echo ' (the time limit)')" >> "$DIR/info.txt"
fi
# what it changed, committed or not; the build's files are ignored by .gitignore
git -C "$DIR/work" add -A -N . 2>/dev/null
git -C "$DIR/work" diff "$BASE" > "$DIR/diff.patch"
echo "changed: $(git -C "$DIR/work" diff --stat "$BASE" | tail -1)" >> "$DIR/info.txt"
tail -2 "$DIR/info.txt" >&2
echo "# attempt: $DIR" >&2
exit $rc
