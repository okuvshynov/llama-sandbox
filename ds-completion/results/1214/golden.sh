#!/bin/bash
# The golden sets of another release of the model (the move to 1214): the official code on the CPU
# (ref/ds_ref.py) over the same token ids, variants and step counts as the 1017 sets of
# docs/testing.md section 3.2, with the weights of DS_RELEASE.
#   DS_RELEASE=1214 results/1214/golden.sh [NAME...]     (default: the five short sets)
# Writes data/ref-$DS_RELEASE/NAME.pt and data/golden-$DS_RELEASE/NAME/ (not in git), and each run's
# log to data/$DS_RELEASE/golden-NAME.log. The prompt's ids are the stored sets' (tests/data/e2e/*/index.txt,
# "# prompt": the tokenizer is the same in both releases). readme20k-s: ~42 min and ~500 GB of RAM.
set -e
R=${DS_RELEASE:?the release, as 1214}
L=~/llms/DeepSeek-V4.1-Flash-$R
PY=~/venvs/ds-ref/bin/python
mkdir -p data/ref-$R data/golden-$R data/$R
ids() { grep '^# prompt' tests/data/e2e/$1/index.txt | cut -d' ' -f3- | tr ' ' ,; }
[ $# -eq 0 ] && set -- hello-fp32 hello hello-fp32-dspark readme200 readme1100
for name in "$@"; do
  case $name in                 # the prompt's set, steps after the prompt, the variant and what is kept
    hello-fp32)        p=hello-fp32;  o="--n-decode 4 --fp32";;
    hello)             p=hello-fp32;  o="--n-decode 16";;
    hello-fp32-dspark) p=hello-fp32;  o="--n-decode 12 --fp32 --dspark $L/dspark";;
    readme200)         p=readme200;   o="--n-decode 8";;
    readme1100)        p=readme1100;  o="--n-decode 4 --max-seq-len 2048 --keep-last 32";;
    readme20k-s)       p=readme20k-s; o="--n-decode 8 --max-seq-len 20480 --keep-last 32 --scores";;
    *) echo "golden.sh: no set $name" >&2; exit 2;;
  esac
  echo "== $name: $(date +%T)"
  $PY ref/ds_ref.py --tokens "$(ids $p)" $o --out data/ref-$R/$name.pt > data/$R/golden-$name.log 2>&1
  $PY ref/export_golden.py data/ref-$R/$name.pt data/golden-$R/$name >> data/$R/golden-$name.log 2>&1
  tail -1 data/$R/golden-$name.log
done
echo "== done: $(date +%T)"
