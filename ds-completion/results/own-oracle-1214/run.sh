#!/bin/bash
# results/own-oracle-1214/run.sh <out dir> [part ...]: step 325 again on today's engine and the 1214 weights: a
# prompt's own routing as its starting placement against placements/study30.txt, each with and without the
# adaptive cache, all else as scripts/fastest.sh. From the ds-completion directory, the GPUs free.
# Parts (default: all, ~65 min, most of it the cache's registration at each start):
#   route    each held-out prompt plain with its routing logged -> its own ranking (prompt and reply)   ~4 min
#   static   s30, own: unprofiled; own with --profile                                                  ~10 min
#   cache    s30c (the default), ownc: unprofiled; s30c with --profile                                  ~50 min
# A run whose record is there already is skipped. Then: table.py <out dir>
set -u
S=${1:?an output directory}; shift
PARTS=${*:-route static cache}
mkdir -p "$S/route" "$S/runs"
. scripts/fastest.sh                          # M, F8, D (DS_MODEL overrides M)
REF=results/1214/ref/heldout                  # the stored outputs of these prompts
CACHE="--cache-loads 800 --cache-period 8 --cache-wait"
each() { while IFS='|' read -r name m nt P; do [ -n "$name" ] && "$@"; done < results/spec-heldout/prompts.txt; }
same() { cmp -s "$1" "$REF/$name.out" && echo same-output || echo OUTPUT-DIFFERS; }

route() {
    [ -s "$S/route/oracle-$name.txt" ] && return
    bin-hip/ds-completion -m "$M" -p "$P" --$m -n "$nt" --rt "$F8" --placement placements/study30.txt \
        --log-routing "$S/route/$name.bin" > "$S/route/$name.out" 2> "$S/route/$name.err" < /dev/null
    echo "$(date +%T) route $name rc $? $(same "$S/route/$name.out")"
    ~/venvs/ds-ref/bin/python scripts/route_stats.py "$S/route/$name.bin" --prompt --emit-placement "$S/route/oracle-$name.txt" \
        > "$S/route/$name.stats" 2>&1 || tail -3 "$S/route/$name.stats"
}
run() {  # mode config
    local o=$S/runs/$1-$2-$name PL=placements/study30.txt C= X=
    [ -s "$o.json" ] && return
    case $2 in own*) PL=$S/route/oracle-$name.txt ;; esac
    case $2 in *c) C=$CACHE ;; esac
    [ "$1" = profile ] && X=--profile
    bin-hip/ds-completion -m "$M" -p "$P" --$m -n "$nt" --rt "$F8" --placement "$PL" --dspark "$D" --spec \
        --prefill-load --split-head $C $X --record "$o.json" > "$o.out" 2> "$o.err.txt" < /dev/null
    echo "$(date +%T) $1 $2 $name rc $? $(grep -o 'generation: .*' "$o.err.txt" | cut -c1-60) $(same "$o.out")"
}
for p in $PARTS; do
    case $p in
        route) each route ;;
        static) each run plain s30; each run plain own; each run profile own ;;
        cache) each run plain s30c; each run profile s30c; each run plain ownc ;;
    esac
done
echo "$(date +%T) done"
