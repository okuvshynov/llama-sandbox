# results/hugetlb: step 323, the model's files on 2 MiB pages of the hugetlb pool (plan item 36, C2)
# commit ffa2bbc+changes (the engine of 2cc224a, unchanged), sclk 6, 2026-12-11; booted 21:15, the pool reserved at 21:38
# kernel 6.10.5-1-t2-jammy, ROCm 6.3.4

As root, 23 minutes after the boot (751 GiB free):
  echo 242417 | sudo tee /sys/kernel/mm/hugepages/hugepages-2048kB/nr_hugepages     (it read 242417 afterwards)
  sudo mkdir -p /dev/hugepages/ds && sudo chown oleksandr /dev/hugepages/ds
Then, with M the first shard (scripts/model-files.sh) and H=/dev/hugepages/ds/$(basename $M):

copy.txt            scripts/model_hugepages.py copy $M /dev/hugepages/ds, then verify: 473.5 GiB in 150 s (3.57 GB/s), all bytes equal.
                    The verify of this run compared memoryviews (991 s); the script hashes both sides since.
first-run.err.txt   the engine's stderr of its first start from the copy: the fastest settings with --cache-wait, one held-out prompt
check-default.txt   DS_MODEL=$H scripts/check.py default
check-speed.txt     DS_MODEL=$H scripts/check.py speed
check-speed-wrong-model.txt     the same, earlier (22:04), when scripts/run_matrix.py did not read DS_MODEL yet: its runs took the
                    disk's copy, which does not fit in the page cache beside the pool. Stopped by hand at 22:41 in its fourth run,
                    whose queues had been stopped for 174 s by then (evicted_ms 174016 174014 174014 174015; MemFree 2 GiB, Cached 286 GiB).
                    The three finished runs' records: load_s 465.0, 420.4, 748.6; gen_tps 19.99, 38.88, 44.96.
wrong-model-sql-report.err.txt  that fourth run's stderr up to the stop

The page cache held 1-2 GiB of the model throughout: the disk's copy and the pool's do not fit in memory together
(473.5 + 474 GiB of 755), so no run from the page cache was made in this boot.
