# The engine's command with the fastest single-machine settings: sourced by the scripts that
# start it (chat.sh, serve.sh), from the ds-completion directory, so that the two cannot differ.
# What each setting is: docs/running.md, "Options". The speculative draft, the adaptive expert
# cache with outputs that do not depend on it (--canon), and a long prompt layer by layer with
# its experts loaded (--prefill-load, README step 232). --cache-wait: the engine waits for the
# experts' registration before the first prompt, so every prompt's loads take the direct path
# (165 against 121 t/s at 1,989 tokens); half a minute with the model on huge pages, about
# 100 s from the page cache (docs/running.md).
. scripts/model-files.sh
FASTEST=(bin-hip/ds-completion -m "$M" --rt "$F8" --placement placements/study30.txt --dspark "$D" --spec --canon
         --cache-loads 800 --cache-period 8 --cache-wait --prefill-load)
