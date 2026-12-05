# The 30,504-token prompt with the temperatures logged every second (README step 295):
#   results/fans/long.sh <name>      -> results/fans/long/<name>.tsv (the log), <name>.err, <name>.out
# The engine is killed if a die's junction reads 95 C or more (the limit is 100). The log goes on for 60 s
# after the run. From ds-completion/, the clock and the fans set before it.
N=${1:?name}
O=results/fans/long
M=~/llms/UD-Q8_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00001-of-00009.gguf
F8=~/llms/ds-1017-fp8/dense-fp8.gguf
F=/sys/bus/acpi/devices/APP0001:00
{
  echo "# results/fans/long.sh $N; commit $(git rev-parse --short HEAD); sclk $(for c in 0 1 2 3; do grep '\*' /sys/class/drm/card$c/device/pp_dpm_sclk | cut -c1; done | paste -sd,); fans $(for n in 1 2 3 4; do cat $F/fan${n}_output; done | paste -sd,) rpm; $(date '+%Y-%m-%d %H:%M')"
  scripts/temps_log.sh 1
} > $O/$N.tsv &
LOG=$!
sleep 10
echo "start $(date +%H:%M:%S)"
bin-hip/ds-completion -m $M --rt $F8 --placement placements/study30.txt --canon --prefill-load \
  -f prompts/ds-completion-readme-ddf9b43.md -n 64 > $O/$N.out 2> $O/$N.err &
E=$!
while kill -0 $E 2>/dev/null; do
  for c in 0 1 2 3; do
    T=$(( $(cat /sys/class/drm/card$c/device/hwmon/hwmon*/temp2_input) / 1000 ))
    if [ $T -ge 95 ]; then echo "STOPPED: die $c at $T C $(date +%H:%M:%S)"; kill $E; fi
  done
  sleep 0.5
done
wait $E; echo "end $(date +%H:%M:%S) exit code $?"
sleep 60
pkill -P $LOG; kill $LOG 2>/dev/null
grep '^# prompt:' $O/$N.err
