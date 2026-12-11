# results/evictions: step 322, what the engine does when the kernel moves or drops registered pages
# commit cc64f71 (the engine built 2026-12-09 from 2cc224a), sclk 6, 2026-12-10 23:44 to 2026-12-11 00:00
# kernel 6.10.5-1-t2-jammy, ROCm 6.3.4; uptime since 2026-12-10 08:52; the page cache filled by
# scripts/model_cache.py just before (a sequential read into free memory: 69 s of registration by its probe)

The engine (from the ds-completion directory):

  . scripts/fastest.sh
  "${FASTEST[@]}" --cache-wait --chat -n 30000 -p "Write a complete reference manual for a small
  relational database engine, in 40 numbered chapters. Each chapter must have at least six paragraphs
  and one worked example with code in C. Cover storage pages, the B-tree, the write-ahead log, recovery,
  the lock manager, MVCC, the SQL parser, the planner, join algorithms, statistics, the executor, the
  buffer pool, replication, backup, and testing. Do not summarize and do not stop early." \
    > engine.out 2> engine.err < /dev/null        (the prompt is one line)

Beside it:

  results/evictions/sample.sh $(pgrep -x ds-completion) 2 > samples.txt
      every 2 s: evicted_ms of each die (/sys/class/kfd/kfd/proc/<pid>/stats_<gpu>/evicted_ms, no root),
      /proc/vmstat's pgmigrate_success, compact_isolated, compact_stall, compact_daemon_wake,
      pgsteal and pgscan (kswapd + direct), MemFree and Cached in GiB
  python3 results/evictions/hog.py 312 16 2 > hog1.txt     started 23:49:30, killed 23:52:33
  python3 results/evictions/hog.py 352 16 2 > hog2.txt     started 23:53:17, killed 23:55:17
      anonymous memory on 2 MiB pages (MADV_HUGEPAGE), 16 GiB every 2 s, held until killed.
      The loop takes whole steps: "312" took 320 GiB.
  during the second one, a line a second (pulse2.txt):
      while kill -0 $P; do echo "$(date +%H:%M:%S) out_bytes $(wc -c < engine.out) evicted_ms $(cat
      /sys/class/kfd/kfd/proc/$P/stats_*/evicted_ms | head -1) pgmigrate $(awk '$1=="pgmigrate_success"
      {print $2}' /proc/vmstat) free_GiB $(awk '/^MemFree:/{printf "%.0f",$2/1048576}' /proc/meminfo)";
      sleep 1; done

Files: samples.txt, pulse2.txt, hog1.txt, hog2.txt, engine.err.txt (the engine's stderr; its output,
119 KB of the manual, is not stored). Afterwards the page cache held 402 of the model's 488 GiB and was
read again with scripts/model_cache.py.

Not reproducible to the second: when the first page moves depends on what else holds memory.
