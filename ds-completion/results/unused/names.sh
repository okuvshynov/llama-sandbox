#!/bin/bash
# results/unused/names.sh: step 326, functions, methods and fields whose name stands nowhere but where it is
# declared and defined. Report only.
#   results/unused/names.sh > results/unused/names.txt           (from the ds-completion directory; ~1 min)
# The complement of functions.sh: the linker does not see an inline function or a method defined in a class
# when nothing calls it (no code is emitted), nor a field. ctags (Universal Ctags) lists every function,
# prototype and field of src/, apps/, tests/*.cpp, tools/; for each name, the words equal to it in those
# files with comments and strings' text left in but line comments taken off, less its own declarations.
# 0 left: nothing refers to it by name. By name only: of two overloads, an unused one is not seen; a name
# that is also a word in a string counts as used.
set -u
cd "$(dirname "$0")/../.."
FILES=(src/*.cpp src/*.h src/*.hip apps/* tests/*.cpp tools/*)
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
sed 's|//.*||' "${FILES[@]}" | grep -o '[A-Za-z_][A-Za-z_0-9]*' | sort | uniq -c | awk '{print $2, $1}' > "$W/words"
ctags -x --languages=C++ --langmap=C++:+.hip --kinds-C++=fpm "${FILES[@]}" 2>/dev/null \
  | awk '{print $1, $2, $4 ":" $3}' | grep -v '^operator\|^main \|^~\|^__anon' > "$W/tags"
awk 'NR==FNR{w[$1]=$2; next} {n[$1]++; k[$1]=$2; at[$1]=at[$1] " " $3} END{for (s in n) if (w[s] - n[s] <= 0) print k[s], s, "declared" at[s]}' "$W/words" "$W/tags" \
  | sort | sed 's/^function/function /; s/^prototype/prototype/; s/^member/field    /'
echo "# $(cut -d' ' -f1 "$W/tags" | sort -u | wc -l) names of functions, prototypes and fields looked at"
