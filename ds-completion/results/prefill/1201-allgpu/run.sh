#!/usr/bin/env bash
# An experiment (README step 213): the first N layers only, every one of their experts on a GPU,
# so a prompt chunk has no CPU work. The binary is the engine with scratch-build.diff
# (DS_EXP_LAYERS=N: layers 0 .. N-1 run, no head).
#   results/prefill/1201-allgpu/run.sh <scratch binary> > run.log 2>&1     (from ds-completion/)
set -u
cd "$(dirname "$0")/../../.."
BIN=$1
M=~/llms/UD-Q8_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00001-of-00009.gguf
F8=~/llms/ds-1017-fp8/dense-fp8.gguf
O=results/prefill/1201-allgpu
P=results/prefill/1201/runs
mkdir -p $O/runs
run() {  # name layers prompt args...
  local name=$1 n=$2 p=$3; shift 3
  echo "running $name (layers $n, $p; $(date +%H:%M:%S))"
  DS_EXP_LAYERS=$n "$BIN" -m "$M" --rt "$F8" -f $P/$p.txt -n 1 "$@" > $O/runs/$name-$p.out 2> $O/runs/$name-$p.err < /dev/null
  echo "  exit $?  $(grep -o 'prompt: [0-9]* tokens in [0-9.]* s = [0-9.]* t/s' $O/runs/$name-$p.err | tail -1)  $(grep -o 'routed experts: [0-9.]*% on GPUs' $O/runs/$name-$p.err)"
}
for mode in canon fast; do
  c=""; [ $mode = canon ] && c=--canon
  for p in p6000 p20000; do
    run all15-$mode 15 $p --placement $O/layers15-all.txt $c
    run all15-$mode-prof 15 $p --placement $O/layers15-all.txt $c --profile
    run base15-$mode 15 $p --placement placements/study30.txt $c
  done
  run base15-$mode-prof 15 p6000 --placement placements/study30.txt $c --profile
  run all15-$mode-nooverlap 15 p6000 --placement $O/layers15-all.txt $c --no-overlap --profile
  run all15-$mode-chunk256 15 p6000 --placement $O/layers15-all.txt $c --prefill-chunk 256 --profile
  run all13-$mode-prof 13 p6000 --placement $O/layers13-all.txt $c --profile
  run all13-$mode-dies123-prof 13 p6000 --placement $O/layers13-all.txt $c --moe-dies 1,2,3 --profile
done
run all15-canon-trace 15 p6000 --placement $O/layers15-all.txt --canon --trace $O/all15-canon-p6000.json
echo done
