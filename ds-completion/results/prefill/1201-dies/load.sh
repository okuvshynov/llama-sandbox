#!/usr/bin/env bash
# Experiment 2 (README step 214): loading next to computing. Process A runs layers 0-2 of a long
# prompt on die 0 with all their experts there; meanwhile process B, started again and again,
# uploads experts to the dies named (layers 0-2, 21.7 GB, per die; "self": one layer, 7.2 GB, to
# die 0 itself). B's "loaded in" is the upload of the experts.
#   results/prefill/1201-dies/load.sh <scratch binary> <name> <none | self | die [die ...]>
set -u
cd "$(dirname "$0")/../../.."
BIN=$1; NAME=$2; shift 2
M=~/llms/UD-Q8_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00001-of-00009.gguf
F8=~/llms/ds-1017-fp8/dense-fp8.gguf
O=results/prefill/1201-dies
echo "== $NAME: loads to $* ($(date +%H:%M:%S))"
DS_EXP_LAYERS=3 "$BIN" -m "$M" --rt "$F8" --placement $O/layers3-all.txt --gpu 0 --moe-dies 0 -f prompts/ds-completion-readme-ddf9b43.md -n 1 \
  > $O/runs/$NAME-A.out 2> $O/runs/$NAME-A.err < /dev/null &
A=$!
: > $O/runs/$NAME-B.err
if [ "$1" != none ]; then
  sleep 6   # A's own load is over, its prompt runs
  while kill -0 $A 2>/dev/null; do
    for d in "$@"; do
      if [ $d = self ]; then
        DS_EXP_LAYERS=1 "$BIN" -m "$M" --rt "$F8" --placement $O/layers1-all.txt --gpu 0 --moe-dies 0 -p x -n 1 > /dev/null 2>> $O/runs/$NAME-B.err < /dev/null &
      else
        DS_EXP_LAYERS=3 "$BIN" -m "$M" --rt "$F8" --placement $O/layers3-all.txt --gpu $d --moe-dies $d -p x -n 1 > /dev/null 2>> $O/runs/$NAME-B.err < /dev/null &
      fi
    done
    wait $(jobs -p | grep -v "^$A$")
  done
fi
wait $A
echo "  A: $(grep -o 'prompt: [0-9]* tokens in [0-9.]* s = [0-9.]* t/s' $O/runs/$NAME-A.err)"
echo "  B: $(grep -c 'loaded in .* s$' $O/runs/$NAME-B.err) uploads: $(grep -o 'experts.*loaded in [0-9.]* s' $O/runs/$NAME-B.err | grep -o '[0-9.]* s$' | tr '\n' ' ')$(grep -m1 -o 'error.*' $O/runs/$NAME-B.err)"
