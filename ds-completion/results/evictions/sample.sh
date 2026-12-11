#!/usr/bin/env bash
# sample.sh <pid> <seconds between samples>: KFD's eviction time per GPU and the kernel's
# migration / compaction / reclaim counters, one line per sample, until the process ends.
pid=$1; dt=${2:-2}
K=/sys/class/kfd/kfd/proc/$pid
echo "# time evicted_ms(per gpu) | pgmigrate_success compact_isolated compact_stall compact_daemon_wake pgsteal_file pgscan_file | MemFree_GiB Cached_GiB"
while kill -0 "$pid" 2>/dev/null; do
  ev=$(cat $K/stats_*/evicted_ms 2>/dev/null | tr '\n' ' ')
  vm=$(awk '$1=="pgmigrate_success"||$1=="compact_isolated"||$1=="compact_stall"||$1=="compact_daemon_wake"{a[$1]=$2} $1~/^pgsteal_(kswapd|direct)$/{s+=$2} $1~/^pgscan_(kswapd|direct)$/{c+=$2} END{print a["pgmigrate_success"],a["compact_isolated"],a["compact_stall"],a["compact_daemon_wake"],s,c}' /proc/vmstat)
  mem=$(awk '/^MemFree:/{f=$2} /^Cached:/{c=$2} END{printf "%.1f %.1f", f/1048576, c/1048576}' /proc/meminfo)
  echo "$(date +%H:%M:%S) ${ev:-none} | $vm | $mem"
  sleep "$dt"
done
