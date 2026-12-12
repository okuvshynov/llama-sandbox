#!/bin/bash
# results/own-oracle/run.sh: step 325, a prompt's own routing as its starting placement, against study30, each
# with and without the adaptive cache. Usage, from the ds-completion directory:  results/own-oracle/run.sh <out dir>
# About 45 min (8 + 64 runs, one at a time). These are the commands of the run of 2026-12-11 (typed as two loops
# then; the script itself was not run again).
set -u
S=${1:?an output directory}
mkdir -p "$S/route" "$S/runs"
. scripts/model-files.sh                       # M (DS_MODEL overrides it), F8, D
CACHE="--cache-loads 800 --cache-period 8 --cache-wait"
REF=results/cache-test/plain-canon-static     # the stored outputs of these prompts

# 1. each prompt plain with its routing logged; its own ranking (prompt tokens included) as a placement
while IFS='|' read -r name m nt P; do
    [ -z "$name" ] && continue
    echo "== $name"
    bin-hip/ds-completion -m "$M" -p "$P" --$m -n "$nt" --rt "$F8" --placement placements/study30.txt --canon \
        --log-routing "$S/route/$name.bin" > "$S/route/$name.out" 2> "$S/route/$name.err" < /dev/null
    echo "rc $?"
    grep 'generation:\|routed experts' "$S/route/$name.err" | cut -c1-120
    ~/venvs/ds-ref/bin/python scripts/route_stats.py "$S/route/$name.bin" --prompt \
        --emit-placement "$S/route/oracle-$name.txt" 2>&1 | tail -2 | cut -c1-200
    cmp "$S/route/$name.out" "$REF/$name.out" && echo same-output
done < results/spec-heldout/prompts.txt > "$S/route.txt" 2>&1

# 2. four configurations, once plain (the speed) and once with --profile (experts on GPUs and CPU per verify step)
for mode in plain profile; do
    while IFS='|' read -r name m nt P; do
        [ -z "$name" ] && continue
        for cfg in s30 s30c own ownc; do
            case $cfg in s30*) PL=placements/study30.txt;; *) PL=$S/route/oracle-$name.txt;; esac
            case $cfg in *c) C=$CACHE;; *) C=;; esac
            X=; [ $mode = profile ] && X=--profile
            o=$S/runs/$mode-$cfg-$name
            echo "$(date +%T) $mode $cfg $name"
            bin-hip/ds-completion -m "$M" -p "$P" --$m -n "$nt" --rt "$F8" --placement "$PL" --dspark "$D" --spec \
                --canon --prefill-load $C $X --record "$o.json" > "$o.out" 2> "$o.err" < /dev/null
            echo "   rc $? $(grep -o 'generation: .*' "$o.err" | cut -c1-60) $(grep -o 'routed experts: [0-9.]*%' "$o.err") $(cmp -s "$o.out" "$REF/$name.out" && echo same || echo DIFFERS)"
        done
    done < results/spec-heldout/prompts.txt
done > "$S/runs.txt" 2>&1
