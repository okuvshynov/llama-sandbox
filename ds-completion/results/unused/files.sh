#!/bin/bash
# results/unused/files.sh: step 326, files of the tree in use that nothing else names.
#   results/unused/files.sh > results/unused/files.txt          (from the ds-completion directory; seconds)
# For every tracked file of scripts/, tests/ (not tests/data/), tools/, server/, ref/, src/, apps/, placements/,
# prompts/: the number of other tracked files that name it (its base name), in four groups: the build and the
# code (Makefile, src/, apps/, scripts/, tests/, tools/, server/, ref/), the current documents (*.md outside
# docs/steps.md), the notebook (docs/steps.md, docs/steps-index.md), results/. Listed: a file that the build,
# the code and the current documents do not name. A name search: nothing is said about whether the file works.
set -u
cd "$(dirname "$0")/../.."
git ls-files scripts tests tools server ref src apps placements prompts | grep -v '^tests/data/' | while read -r f; do
  b=$(basename "$f")
  code=$(git ls-files Makefile src apps scripts tests tools server ref | grep -v '^tests/data/' | grep -vx "$f" | xargs grep -lF -- "$b" 2>/dev/null | wc -l)
  docs=$(git ls-files '*.md' | grep -v 'docs/steps.md\|docs/steps-index.md' | xargs grep -lF -- "$b" 2>/dev/null | wc -l)
  book=$(grep -cF -- "$b" docs/steps.md docs/steps-index.md | awk -F: '{s+=$2} END{print s}')
  res=$(git ls-files results | xargs grep -lF -- "$b" 2>/dev/null | wc -l)
  [ "$code" -eq 0 ] && [ "$docs" -eq 0 ] && echo "$f   build+code 0, current documents 0, notebook lines $book, results files $res"
done
echo "# $(git ls-files scripts tests tools server ref src apps placements prompts | grep -vc '^tests/data/') files looked at"
