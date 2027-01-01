# results/own-oracle-1214: step 411, step 325 again on today's engine and the 1214 weights: a prompt's own routing as
# its starting placement against placements/study30.txt, each with and without the adaptive cache
# commit 0b3056d, sclk 6, 2027-01-01 12:16 to 13:21, the model in the page cache

  results/own-oracle-1214/run.sh data/own-oracle-1214
  results/own-oracle-1214/table.py results/own-oracle-1214 > table.txt

run.sh      the commands. It was stopped once by a time limit and started again for the runs that were missing
runs.txt    a line per run: exit code, generation, output compared with the stored one (56 of 56 the same)
runs/       <mode>-<cfg>-<prompt>.json: the records (--record); profile-<cfg>-<prompt>.err.txt: a line per verify step
table.txt   the tables

Configurations, all with --dspark --spec --prefill-load --split-head, each run a fresh engine:
  s30   placements/study30.txt                   own   the prompt's own ranking (its prompt and its reply)
  s30c  the same and the cache (the default)     ownc  the same and the cache

Not stored: the rankings and the routing logs (run.sh <out> route makes them again in 4 minutes).
