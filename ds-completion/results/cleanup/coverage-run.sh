#!/bin/bash
# the configurations in practice, on the coverage build (gcc --coverage: counts accumulate in bin-hip/**/*.gcda at each exit)
. scripts/fastest.sh
mkdir -p out
run() { n=$1; shift; echo "== $n $(date +%H:%M:%S)"; "$@" > out/$n.out 2> out/$n.err; echo "rc=$? $(grep -o 'generation: .*t/s' out/$n.err | head -1)"; }
PROD=(bin-hip/ds-completion -m "$M" --rt "$F8" --placement placements/study30.txt --canon)
run A-fastest "${FASTEST[@]}" --cache-wait --chat -p 'What are the differences between TCP and UDP, and when would you choose each?' -n 300
run B-long-chunks "${PROD[@]}" -f tests/data/long-prompt.txt -n 40
run B2-long-fastest "${FASTEST[@]}" --cache-wait -f tests/data/long-prompt.txt -n 40
run C-sampled-think "${PROD[@]}" --think -p 'A triangle has sides 13, 14 and 15. Find its area.' -n 300 --temp 1 --seed 1
run C2-sampled-spec "${PROD[@]}" --cache-loads 800 --cache-period 8 --cache-wait --dspark "$D" --spec --chat -p 'Name five rivers.' -n 100 --temp 1 --top-p 0.95 --seed 1
run D-profile-trace "${FASTEST[@]}" --cache-wait --chat -p 'Write a haiku about rivers.' -n 60 --profile --trace out/D.trace.json --record out/D.record.json
run D2-prefill-load "${PROD[@]}" --prefill-load -f tests/data/long-prompt.txt -n 20 --profile
for t in "requests_test.py" "requests_test.py --no-spec" "outputs_check.py" "sessions_check.py" "cases_check.py complete"; do
  n=$(echo $t | tr ' .' '--'); echo "== $t $(date +%H:%M:%S)"; python3 -u tests/$t > out/T-$n.out 2>&1; echo "rc=$?"
done
echo "== done $(date +%H:%M:%S)"; find bin-hip -name '*.gcda' | wc -l
