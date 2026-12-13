# The engine's command with the fastest single-machine settings: sourced by the scripts that
# start it (chat.sh, serve.sh), from the ds-completion directory, so that the two cannot differ.
# What each setting is: docs/running.md, "Options". The speculative draft, the adaptive expert
# cache with outputs that do not depend on it (--canon), and a long prompt layer by layer with
# its experts loaded (--prefill-load, README step 232).
. scripts/model-files.sh
FASTEST=(bin-hip/ds-completion -m "$M" --rt "$F8" --placement placements/study30.txt --dspark "$D" --spec --canon
         --cache-loads 800 --cache-period 8 --prefill-load)
