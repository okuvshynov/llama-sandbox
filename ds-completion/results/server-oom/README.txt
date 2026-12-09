# the first long request through the server ends in "out of memory" (step 320)
# commands: scripts/serve.sh (PORT=8091, DS_LOGS elsewhere), then the stored body of request 1 of the server start of
#   2026-12-05 17:38 (16807 prompt tokens; stream false, max_tokens 200) with curl to /v1/messages
# commit 98601dc (main 98601dc) unless a row names another; sclk 6; 2026-12-09; the machine booted 2026-12-08 10:05,
#   its page cache (493 GiB) filled by runs since then, not by cat
#
# run                                                        result
# main 98601dc                                               error: hipMalloc(&p, n * sizeof(T)): out of memory, 10 s into the request
# 99c474f (before steps 311-315)                             the same
# cf043b8 (the commit of the 2026-12-05 start), built today   the same
# the request sent 120 s after "listening"                   the same
# MAX_CTX=32768                                              the same, at the same free memory (die 0: 22.36 GB of slots for 20.88)
# the prompt's text with -f, FASTEST --cache-wait --max-ctx 262144 -n 8   passes: 16808 tokens in 82.96 s = 202.60 t/s
# the same without --cache-wait --max-ctx                    passes: 197.21 t/s
#
# with the size in the error and every dalloc logged with hipMemGetInfo's free (a patch, not kept):
#   after the request arrives, on die 0: 4 x 20971520 (the stages), 4 x 4096, 2 x 524288, then the mark's copies
#   (1310720 and 8192 per layer); the 39th or 40th of 1310720 fails with 501219328 bytes reported free
#   (free at the request's first allocation: 664797184)
#
# the kernel's count (/sys/class/drm/cardN/device/mem_info_vram_used, MiB of 32752), 10 s after "listening":
#                      card0   card1   card2   card3
#   before the fix     32694   32581   32581   32581     (free: 58, 171, 171, 171; the engine's table says 0.75 GB)
#   with the fix       32612   32581   32581   32581     (free: 140; the highest during the request 32651: 101 free)
#   idle                  10      10      10      10
#
# with the fix: request 1: 16807 prompt tokens in 82.9 s, 151 tokens in 3.2 s (47.4 t/s); on 2026-12-05: 82.8 s, 151 tokens
#   experts on the GPUs: 6003 (0: 708, 1: 1765, 2: 1765, 3: 1765); before: 6021 (0: 726)
#   the table's new row "for requests: the marks' copies, verify's backups, the prompt's stages": 0.34 GB on GPU 0
#
# two programs on an idle die (hipcc -O2; beside this file):
#   small_allocs.cpp: 40000 allocations of 4 KB succeed (free 32686 -> 32528 MiB): no cost per small allocation
#   fill_die.cpp: one allocation of 30638 MiB, then 1024 of 1.25 MiB until the first failure, free then 0 bytes
#     (2 MiB each): a die can be filled to the end, so nothing of the driver's holds memory back on an idle die
#
# the kernel log (journalctl -k): "workqueue: svm_range_evict_svm_bo_worker [amdgpu] hogged CPU" within seconds of
#   each failing request (09:38:03, 09:41:35, 09:44:43, 09:55:32), never in the boot of 2026-12-05
#
# the second machine (the person's report, 2026-12-09): main at ee861d0, without the fix: fails with an empty page cache
#   (the model read by page faults), passes after a reboot and  cat  of the model's files; its cards' free memory not read
