# results/own-oracle: step 325, a prompt's own routing as its starting placement ("its own oracle"), against
# placements/study30.txt, each with and without the adaptive cache: the speed and the misses over a reply
# commit d98b987, sclk 6, 2026-12-11 23:33 to 2026-12-12 00:15; kernel 6.10.5-1-t2-jammy, ROCm 6.3.4
# the model on 2 MiB pages of the hugetlb pool (step 323: DS_MODEL=/dev/hugepages/ds/<the first shard>)

  DS_MODEL=/dev/hugepages/ds/DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00001-of-00009.gguf results/own-oracle/run.sh <out>
  results/own-oracle/table.py <out>/runs > table.txt

run.sh        the commands (typed as two loops on the day; the script was written from them and not run again)
route.txt     part 1: the 8 held-out prompts (results/spec-heldout/prompts.txt) plain, --canon, study30, with
              --log-routing; scripts/route_stats.py <log> --prompt --emit-placement: the prompt's own ranking,
              counted on its prompt tokens and the tokens it generated
placements/   those 8 rankings (oracle-<prompt>.txt). The engine places the first 6070 pairs of a ranking
              (0.75 GB reserve per die), which serve 95.6-99.5% of the prompt's own run
runs.txt      part 2: the 64 runs' lines: exit code, generation, experts on GPUs, output compared with the stored one
runs/         <mode>-<cfg>-<prompt>.json: every run's record (--record); profile-<cfg>-<prompt>.err.txt: the profiled
              runs' stderr, a line per verify step with "experts gpu N cpu M". In the records the own rankings'
              paths are the scratch directory of the day; the files are the ones in placements/
table.py, table.txt   the tables of the step

Configurations, all with --dspark --spec --canon --prefill-load and the prompt's mode and length from prompts.txt:
  s30    --placement placements/study30.txt
  s30c   the same and --cache-loads 800 --cache-period 8 --cache-wait      (the default of scripts/fastest.sh)
  own    --placement placements/oracle-<prompt>.txt
  ownc   the same and the cache

All 72 runs exit 0 and every stdout equals results/cache-test/plain-canon-static/<prompt>.out. One plain run per
cell. Not stored: the routing logs (3.5 MB) and the stdout files (the stored ones).
