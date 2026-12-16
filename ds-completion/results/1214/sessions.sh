#!/usr/bin/env bash
# The six interactive sessions of tests/sessions_check.py on DeepSeek-V4.1-Flash-1214 (step 335):
# each with its three questions (--cache-wait, as the check runs it), and with the first one and
# the first two questions (no --cache-wait), whose outputs must be prefixes of the next one's: that
# is how a session's stdout is split into its replies (a reply may hold newlines).
#   results/1214/sessions.sh > data/1214/sessions.txt 2>&1   (from ds-completion/; 18 starts)
# Output: data/1214/sessions/<tag>-<turns>.out and .err; results/1214/sessions.py joins them.
set -u
cd "$(dirname "$0")/../.."
. scripts/model-files.sh
echo "# model: $M"
O=data/1214/sessions
mkdir -p $O
T=results/chat/think
printf '%s\n' "Name three prime numbers above 100." "Now multiply the first two of them." "Write a C function that checks whether a number is prime." > $O/chat.q
run() {  # tag questions chat.sh's arguments...
  local tag=$1 q=$2; shift 2
  for k in 3 2 1; do
    local w=; [ $k = 3 ] && w=--cache-wait
    echo "running $tag, $k turns ($(date +%T))"
    head -n $k "$q" | scripts/chat.sh $w "$@" > $O/$tag-$k.out 2> $O/$tag-$k.err
    echo "  exit $?  $(wc -c < $O/$tag-$k.out) bytes"
  done
}
run chat200 $O/chat.q -n 200
run chat12 $O/chat.q -n 12
run th $T/th.q --think --think-show all --effort 75 -n 600
run th20 $T/th20.q --think --think-show all --effort 75 -n 20
run th45 $T/th45.q --think --think-show all --effort 75 -n 45
run long $T/long.q --think --think-show all --effort max -n 2500
echo "done $(date +%T)"
