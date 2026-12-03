# The engine's command with the fastest single-machine settings: sourced by the scripts that
# start it (chat.sh, serve.sh), from the ds-completion directory, so that the two cannot differ.
# What each setting is: QUICKSTART.md, "Options". The speculative draft, the adaptive expert
# cache with outputs that do not depend on it (--canon), and a long prompt layer by layer with
# its experts loaded (--prefill-load, README step 232).
M=~/llms/UD-Q8_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00001-of-00009.gguf
F8=~/llms/ds-1017-fp8/dense-fp8.gguf
D=~/llms/dspark/dspark-DeepSeek-V4.1-Flash-1017-BF16.gguf
FASTEST=(bin-hip/ds-completion -m "$M" --rt "$F8" --placement placements/study30.txt --dspark "$D" --spec --canon
         --cache-loads 800 --cache-period 8 --prefill-load)
