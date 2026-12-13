#!/bin/bash
# results/timing/run.sh <out dir>: the runs behind docs/timing.md's tables of generation.
# The 8 held-out prompts (results/spec-heldout/prompts.txt) on the fastest settings
# (scripts/fastest.sh) with --cache-wait, each with --record; cpp-matrix and tcp-udp again with
# --profile. 10 starts of the engine, one at a time: about 20 min with the model in the page
# cache. From the ds-completion directory, with the GPUs free. Then:
#   results/timing/step.py <out dir> > results/timing/step.txt
# and docs/timing.md's three tables of "Generation" are brought to step.txt
# (tests/status_check.py compares them). When: after `scripts/check.py speed --store`.
set -u
S=${1:?an output directory}
mkdir -p "$S"
. scripts/fastest.sh                             # FASTEST: the engine's command; M, F8, D
REF=results/cache-test/plain-canon-static        # the stored outputs of these prompts
[ -n "${DS_MODEL:-}" ] || python3 scripts/model_cache.py --waits 10 || exit 1   # the files in the page cache, read in order
while IFS='|' read -r name m nt P; do
    [ -z "$name" ] && continue
    for mode in plain profile; do
        X=
        if [ $mode = profile ]; then
            case $name in cpp-matrix|tcp-udp) X=--profile ;; *) continue ;; esac
        fi
        o=$S/$mode-s30c-$name
        echo "$(date +%T) $mode $name"
        "${FASTEST[@]}" --cache-wait -p "$P" --$m -n "$nt" $X --record "$o.json" > "$o.out" 2> "$o.err.txt" < /dev/null
        echo "   rc $? $(grep -o 'generation: .*' "$o.err.txt" | cut -c1-60) $(cmp -s "$o.out" "$REF/$name.out" && echo same-output || echo OUTPUT-DIFFERS)"
    done
done < results/spec-heldout/prompts.txt
