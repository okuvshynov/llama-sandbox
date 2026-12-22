#!/usr/bin/env bash
# Step 363: the prompt with step 226's fp8 kernel (DS_FP8_AHEAD=0, "old") and step 363's ("new"), one
# binary, in turn, with --canon and without ("fast"): the speeds, and whether the replies are the same bytes.
#   results/prefill/1222-fp8-ahead/engine.sh OUTDIR
set -u
cd "$(dirname "$0")/../../.."
. scripts/model-files.sh
OUT=$1; mkdir -p "$OUT"
declare -A P=([p6000]=results/prefill/1201/runs/p6000.txt [p20000]=results/prefill/1201/runs/p20000.txt [p30k]=prompts/ds-completion-readme-ddf9b43.md)
run() {  # numerics prompt rep build
  local n=$OUT/$1-$2-$3-$4 flag=""
  [ "$1" = canon ] && flag=--canon
  DS_FP8_AHEAD=$([ "$4" = new ] && echo 1 || echo 0) bin-hip/ds-completion -m "$M" --rt "$F8" --placement placements/study30.txt \
    $flag --prefill-load -f "${P[$2]}" -n 32 > "$n.out" 2> "$n.err"
  echo "$1 $2 $3 $4 exit $? $(grep -oE 'prompt: [0-9]+ tokens in [0-9.]+ s = [0-9.]+ t/s' "$n.err") | $(grep -oE 'the host waited [0-9]+ ms' "$n.err" | head -1) | $(md5sum < "$n.out" | cut -c1-8)"
}
run canon p6000 0 new  # the first after a reboot: not counted
for r in 1 2; do for p in p6000 p20000 p30k; do for b in old new; do run canon $p $r $b; done; done; done
for r in 1 2; do for p in p6000 p20000; do for b in old new; do run fast $p $r $b; done; done; done
for b in old new; do run fast p30k 1 $b; done
