# Step 396: builds and runs bench_dpp.hip and rates.hip (from ds-completion/, after make HIP=1; under a minute).
# KOBJ="a.o b.o": the kernels' objects to time as "the engine", one after another (times.txt: those of fcfbe54, before the step, and the step's)
B=${B:-/tmp}; ROCM=/opt/rocm-6.3.4; D=results/indexer-dpp
echo "# step 396: k_index_scores_m (the engine) against forms that share a query's values between four lanes by DPP: ms, the least / the median of 15, forms alternating"
echo "# $D/run.sh; commit $(git rev-parse --short HEAD) and the step's change; sclk $(grep -h -F '*' /sys/class/drm/card0/device/pp_dpm_sclk | cut -d: -f1); $(date '+%F %H:%M')"
echo "# the peak: 64 multiply-adds a clock in each of 64 compute units at 1608 MHz"
$ROCM/bin/hipcc -std=c++17 -O3 -fPIC --offload-arch=gfx906 -Isrc -I$D -c -o $B/bench_dpp.o $D/bench_dpp.hip &
$ROCM/bin/hipcc -std=c++17 -O3 -Wno-unused-result --offload-arch=gfx906 -o $B/rates $D/rates.hip &
wait
echo "== rates.hip: v_fmac_f32 alone, by its encoding; waves: a SIMD"; $B/rates
for k in ${KOBJ:-bin-hip/obj/kernels.o}; do
  g++ -o $B/bench_dpp $B/bench_dpp.o $k -L$ROCM/lib -Wl,-rpath,$ROCM/lib -lamdhip64 && echo "== the engine's kernels: $(basename $k)" && $B/bench_dpp
done
