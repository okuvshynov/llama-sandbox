#!/bin/bash
# Runs the whole row-stride study into results/<date>/ (or the directory given as $1).
set -euo pipefail
cd "$(dirname "$0")"
ROCM=${ROCM:-/opt/rocm-6.3.4}
make >/dev/null

OUT=${1:-results/$(date +%Y-%m-%d_%H-%M-%S)}
mkdir -p "$OUT"
COMMIT=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
SCLK=$(rocm-smi --showclocks 2>/dev/null | awk '/sclk clock level/ && !seen {sub(/^[ \t]+/, ""); print; seen=1}')
[ -n "$SCLK" ] || SCLK=unknown
DATE=$(date -Iseconds)

header() {
  echo "# $1"
  echo "# command: ./run.sh $OUT"
  echo "# commit: $COMMIT; $SCLK; date: $DATE"
}

probe3() {
  for _ in 1 2 3; do ./rs_probe "$@"; done
}

echo "reproduce..."
{
  header "reproduction: read speed by row stride and rows per wave; 3 runs per condition"
  echo "# command: ./rs_probe --n N --k K --stride K+pad --r R --waves 4 --reps 200 (3 times)"
  for shape in "8192 4096" "5120 8192" "1280 5120" "32768 1280"; do
    set -- $shape; n=$1; k=$2
    for pad in 0 64 256 1024 1088 4160; do
      for r in 1 2 4 8; do
        probe3 --n "$n" --k "$k" --stride $((k + pad)) --r "$r" --waves 4 --reps 200
      done
    done
  done
} > "$OUT/reproduce.txt"

echo "fine stride sweep..."
{
  header "fine stride sweep: K=4096, N=8192, R=8, W=4; pad 0..512 step 16, then 768..4096 step 256"
  echo "# command: ./rs_probe --n 8192 --k 4096 --stride 4096+pad --r 8 --waves 4 --reps 150 (3 times)"
  for pad in $(seq 0 16 512) $(seq 768 256 4096); do
    probe3 --n 8192 --k 4096 --stride $((4096 + pad)) --r 8 --waves 4 --reps 150
  done
} > "$OUT/fine-stride.txt"

echo "multiples of 4096..."
{
  header "multiples of 4096 and +64 controls; K=4096, R=8, W=4; N=8192 to 64 KiB, N=2048 beyond"
  echo "# command: ./rs_probe --n N --k 4096 --stride ST --r 8 --waves 4 --reps 150 (3 times)"
  for m in 1 2 3 4 5 6 7 8 9 12 16; do
    st=$((m * 4096))
    probe3 --n 8192 --k 4096 --stride "$st" --r 8 --waves 4 --reps 150
    probe3 --n 8192 --k 4096 --stride $((st + 64)) --r 8 --waves 4 --reps 150
  done
  for m in 1 2 32 64 128 256 512; do
    st=$((m * 4096))
    probe3 --n 2048 --k 4096 --stride "$st" --r 8 --waves 4 --reps 100
    probe3 --n 2048 --k 4096 --stride $((st + 64)) --r 8 --waves 4 --reps 100
  done
} > "$OUT/multiples.txt"

echo "row lengths..."
{
  header "row length K: contiguous (stride K), +64 and +4096; R=8, W=4; about 32 MB of useful bytes"
  echo "# command: ./rs_probe --n N --k K --stride ST --r 8 --waves 4 --reps 150 (3 times)"
  for pair in "1024 32768" "1280 26208" "2048 16384" "4096 8192" "5120 6552" "8192 4096" "16384 2048"; do
    set -- $pair; k=$1; n=$2
    for st in "$k" $((k + 64)) $((k + 4096)); do
      probe3 --n "$n" --k "$k" --stride "$st" --r 8 --waves 4 --reps 150
    done
  done
} > "$OUT/row-lengths.txt"

echo "rows per wave and waves per block..."
{
  header "rows per wave R and waves per block W; K=4096, N=8192; strides 4096 and 4160, plus 16384 at W=4"
  echo "# command: ./rs_probe --n 8192 --k 4096 --stride ST --r R --waves W --reps 150 (3 times)"
  for st in 4096 4160; do
    for r in 1 2 4 8 16; do
      for w in 1 2 4 8; do
        probe3 --n 8192 --k 4096 --stride "$st" --r "$r" --waves "$w" --reps 150
      done
    done
  done
  for r in 1 2 4 8; do
    probe3 --n 8192 --k 4096 --stride 16384 --r "$r" --waves 4 --reps 150
  done
} > "$OUT/rows-per-wave.txt"

echo "matrix size..."
{
  header "matrix size N; K=4096, R=8, W=4; strides 4096 and 4160"
  echo "# command: ./rs_probe --n N --k 4096 --stride ST --r 8 --waves 4 --reps 150 (3 times)"
  for n in 256 512 1024 2048 4096 8192 16384 32768; do
    for st in 4096 4160; do
      probe3 --n "$n" --k 4096 --stride "$st" --r 8 --waves 4 --reps 150
    done
  done
} > "$OUT/matrix-size.txt"

echo "matrix start offset..."
{
  header "matrix start offset within the allocation; K=4096, N=8192, R=8, W=4; strides 4096, 8192, 4160"
  echo "# command: ./rs_probe --n 8192 --k 4096 --stride ST --offset OFF --r 8 --waves 4 --reps 100 (3 times)"
  for st in 4096 8192 4160; do
    for off in 0 64 128 256 512 1024 2048 4096 8192 65536 1048576; do
      probe3 --n 8192 --k 4096 --stride "$st" --offset "$off" --r 8 --waves 4 --reps 100
    done
  done
} > "$OUT/offset.txt"

echo "a branch around the loads..."
{
  header "a test 'row < N' around every load (--check 1) against none; W=4; each shape at stride K and K+64"
  echo "# command: ./rs_probe --n N --k K --stride ST --r R --waves 4 --check C --reps 150 (3 times)"
  for shape in "8192 4096" "5120 8192" "32768 1280"; do
    set -- $shape; n=$1; k=$2
    for pad in 0 64; do
      for r in 1 2 4 8; do
        for c in 0 1; do
          probe3 --n "$n" --k "$k" --stride $((k + pad)) --r "$r" --waves 4 --check "$c" --reps 150
        done
      done
    done
  done
} > "$OUT/bounds-check.txt"

echo "rocprof counters..."
PROF="$OUT/rocprof"
mkdir -p "$PROF"
cat > "$PROF/README.txt" <<PROFHEAD
# rocprofv3 hardware counters, one counter per run
# command: ./run.sh $OUT
# commit: $COMMIT; $SCLK; date: $DATE
# cases: K=4096, N=8192, R=8, W=4, warmup 1, reps 7
# each file <stride>_<counter>.csv is rocprofv3 p_counter_collection.csv verbatim;
# <stride>o<offset>_<counter>.csv is the same with the matrix started <offset> bytes later
PROFHEAD
# One counter per run: rocprofv3 refuses some sets of counters and then does not exit.
prof() {  # stride offset counter
  local name="$1"; [ "$2" = 0 ] || name="$1o$2"
  local tmp="$PROF/tmp_${name}_$3"
  rm -rf "$tmp"; mkdir -p "$tmp"
  if ! timeout 90 "$ROCM/bin/rocprofv3" --pmc "$3" -d "$tmp" -o p --output-format csv -- \
      ./rs_probe --n 8192 --k 4096 --stride "$1" --offset "$2" --r 8 --waves 4 --warmup 1 --reps 7 \
      > "$tmp/stdout" 2> "$tmp/stderr"; then
    echo "profiler failed: stride $1 offset $2 counter $3" >&2
    cat "$tmp/stderr" >&2
    exit 1
  fi
  cp "$tmp/p_counter_collection.csv" "$PROF/${name}_$3.csv"
  rm -rf "$tmp"
}
for st in 4160 4096 8192 16384 65536 4352; do
  for c in L2CacheHit FetchSize TCC_MISS_sum TCC_EA_RDREQ_sum TCC_EA1_RDREQ_sum TA_BUSY_avr TCP_TCP_TA_DATA_STALL_CYCLES_max MemUnitBusy SQ_INSTS_VMEM_RD Wavefronts RDATA1_SIZE; do
    prof "$st" 0 "$c"
  done
done
# Which of the two interfaces a request takes, by where the matrix starts.
for case in "12288 0" "8192 4096" "8192 8192" "16384 4096" "16384 8192"; do
  set -- $case
  for c in TCC_EA_RDREQ_sum TCC_EA1_RDREQ_sum; do prof "$1" "$2" "$c"; done
done

echo "summarizing..."
python3 summarize.py "$OUT" > "$OUT/summary.txt"
echo "results in $OUT"
