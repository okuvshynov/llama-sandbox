# The engine's command with the fastest single-machine settings: sourced by the scripts that
# start it (chat.sh, serve.sh), from the ds-completion directory, so that the two cannot differ.
# What each setting is: docs/running.md, "Options". The speculative draft, the adaptive expert
# cache with outputs that do not depend on it, and a long prompt layer by layer with
# its experts loaded (--prefill-load, README step 232), the output head split over the dies
# (--split-head, README steps 376, 377: +3.8% generation). --cache-wait: the engine waits for the
# experts' registration before the first prompt, so every prompt's loads take the direct path
# (165 against 121 t/s at 1,989 tokens); half a minute with the model on huge pages, about
# 100 s from the page cache (docs/running.md).
. scripts/model-files.sh
# The model copied to huge pages (scripts/boot or scripts/model_hugepages.py) holds 474 of the 755 GiB: the
# disk's copy does not fit in memory beside it, and an engine started on that one stopped the GPUs for
# minutes (docs/running.md, "The model on huge pages instead"). So such a start is refused.
pool_gib=$(awk '/^HugePages_Total:/ {n = $2} /^Hugepagesize:/ {k = $2} END {printf "%d", n * k / 1048576}' /proc/meminfo)
if [ "$pool_gib" -gt 200 ] && [ "$(stat -f -c %T "$M" 2>/dev/null)" != hugetlbfs ]; then
  echo "The pool of huge pages holds $pool_gib GiB, so the model on the disk ($M) does not fit in memory beside it. Start from the copy on huge pages:" >&2
  copy=$(ls /dev/hugepages/ds/*-00001-of-*.gguf 2>/dev/null | head -1)
  echo "  export DS_MODEL=${copy:-/dev/hugepages/ds/$(basename "$M")}" >&2
  [ -n "$copy" ] || echo "(it is not there yet: 'systemctl is-active ds-model-hugepages' says active when it is, or scripts/model_hugepages.py copy)" >&2
  echo "or give the pool back: docs/running.md, 'The model on huge pages instead'." >&2
  exit 1
fi
FASTEST=(bin-hip/ds-completion -m "$M" --rt "$F8" --placement placements/study30.txt --dspark "$D" --spec
         --cache-loads 800 --cache-period 8 --cache-wait --prefill-load --split-head)
