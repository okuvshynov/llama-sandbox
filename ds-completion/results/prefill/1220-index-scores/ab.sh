#!/bin/bash
# alternating runs: main's binary (base) against the branch's (new), scripts/fastest.sh's settings, --chat -n 300
S=${S:-/tmp/index-scores}  # where the outputs go; base/: a worktree of main, built (make HIP=1 product)
cd "$(dirname "$0")/../../.."
. scripts/fastest.sh
P6=results/prefill/1201/runs/p20000.txt
P30=prompts/ds-completion-readme-ddf9b43.md
run() {  # name, binary, prompt
  local cmd=("${FASTEST[@]}"); cmd[0]=$2
  echo "== $1 start $(date +%T)"
  "${cmd[@]}" --chat -n 300 -f "$3" > $S/$1.out 2> $S/$1.err
  echo "== $1 exit $? output sha256 $(sha256sum < $S/$1.out | cut -c1-16)"
  grep -a "^# prompt\|^# routed\|idx check\|indexer" $S/$1.err
}
NEW=bin-hip/ds-completion; BASE=$S/base/ds-completion/bin-hip/ds-completion
run warm $NEW $P6
for i in 1 2; do run b6_$i $BASE $P6; run n6_$i $NEW $P6; done
for i in 1 2; do sleep 60; run b30_$i $BASE $P30; sleep 60; run n30_$i $NEW $P30; done
sleep 60
DS_IDX_CHECK=1 run chk30 $NEW $P30
echo "== done $(date +%T)"
