# Step 391: builds and runs the two benchmarks of the scoring kernel with the query in scalar registers (from ds-completion/, after make HIP=1; under a minute)
B=${B:-/tmp}; ROCM=/opt/rocm-6.3.4
echo "# step 391: k_index_scores_m (engine) against forms with the query in scalar registers: ms, the least/the median of 15, forms alternating, and whether the scores are the same bits"
echo "# results/indexer-scalar/run.sh; commit $(git rev-parse --short HEAD); sclk $(grep -h -F '*' /sys/class/drm/card0/device/pp_dpm_sclk | cut -d: -f1); $(date '+%F %H:%M')"
echo "# qpb: queries a block; copies: the blocks read one of so many copies of the queries"
for b in late ahead; do
  $ROCM/bin/hipcc -std=c++17 -O3 -fPIC --offload-arch=gfx906 -c -o $B/bench_$b.o results/indexer-scalar/bench_$b.hip &&
  g++ -o $B/bench_$b $B/bench_$b.o bin-hip/obj/kernels.o -L$ROCM/lib -Wl,-rpath,$ROCM/lib -lamdhip64 && echo "== $b.hip" && $B/bench_$b
done
