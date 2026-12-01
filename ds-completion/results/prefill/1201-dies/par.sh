#!/usr/bin/env bash
# Experiment 1 and 4 (README step 214): whole layers on single dies, alone and several at once.
# Each process: layers 0-2 only (DS_EXP_LAYERS=3, the scratch build of step 213), every expert of
# them on its own die, the dense work on the same die (--gpu D --moe-dies D).
#   results/prefill/1201-dies/par.sh <scratch binary> <name> <prompt file> <die> [<die> ...]
set -u
cd "$(dirname "$0")/../../.."
BIN=$1; NAME=$2; PROMPT=$3; shift 3
M=~/llms/UD-Q8_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00001-of-00009.gguf
F8=~/llms/ds-1017-fp8/dense-fp8.gguf
O=results/prefill/1201-dies
echo "== $NAME: dies $* ($(date +%H:%M:%S))"
for d in "$@"; do
  DS_EXP_LAYERS=3 "$BIN" -m "$M" --rt "$F8" --placement $O/layers3-all.txt --gpu $d --moe-dies $d -f "$PROMPT" -n 1 ${EXTRA:-} \
    > $O/runs/$NAME-die$d.out 2> $O/runs/$NAME-die$d.err < /dev/null &
done
wait
for d in "$@"; do
  echo "  die $d: $(grep -o 'prompt: [0-9]* tokens in [0-9.]* s = [0-9.]* t/s' $O/runs/$NAME-die$d.err)  experts $(grep -o 'loaded in [0-9.]* s' $O/runs/$NAME-die$d.err | head -1)$(grep -m1 -o 'error.*' $O/runs/$NAME-die$d.err)"
done
