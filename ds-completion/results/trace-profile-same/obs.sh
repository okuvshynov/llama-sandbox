#!/bin/bash
# obs.sh BIN OUTDIR: four runs with --profile and --trace, for comparing two builds where the
# checks do not look (docs/steps.md, step 283). Then: cmp_obs.py BASEDIR NEWDIR.
#   a: speculative decoding, the static placement (its forwards' sizes follow measured times:
#      two runs of one binary differ, so only its text is compared)
#   b: a 9,000-byte prompt in chunks, plain, without --canon
#   c: speculative decoding with the cache, waited for (--profile only: the prefetch prediction)
#   d: plain decoding, the static placement, --canon (every count is a function of the placement)
BIN=$1; O=$2; cd "$(dirname "$0")/../.."; mkdir -p "$O"
M=$(python3 -c "import sys; sys.path.insert(0,'tests'); import engine; print(engine.M)")
F8=$(python3 -c "import sys; sys.path.insert(0,'tests'); import engine; print(engine.F8)")
D=$(python3 -c "import sys; sys.path.insert(0,'tests'); import engine; print(engine.D)")
P="-m $M --rt $F8 --placement placements/study30.txt --canon"
Q="Explain why the sky is blue in three sentences."
echo "# run a"; $BIN $P --dspark $D --spec --profile --trace $O/a.json -p "$Q" -n 48 > $O/a.out 2> $O/a.err; echo "rc=$?"
echo "# run b"; $BIN -m $M --rt $F8 --placement placements/study30.txt --profile --trace $O/b.json -f tests/data/long-prompt.txt -n 8 > $O/b.out 2> $O/b.err; echo "rc=$?"
echo "# run c"; $BIN $P --dspark $D --spec --cache-loads 800 --cache-period 8 --cache-wait --profile -p "$Q" -n 48 > $O/c.out 2> $O/c.err; echo "rc=$?"
echo "# run d"; $BIN $P --profile --trace $O/d.json -p "$Q" -n 48 > $O/d.out 2> $O/d.err; echo "rc=$?"
date
