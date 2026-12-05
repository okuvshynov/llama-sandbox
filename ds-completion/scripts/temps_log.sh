# Temperatures and fan speeds, a line every SECONDS (default 5), until killed (no sudo):
#   scripts/temps_log.sh [SECONDS] > file.tsv
# Columns: the time, each die's junction and memory temperature (C), its power (W), the CPU
# package temperature (C), the four fans (rpm). The limits: junction 100, memory 94, CPU 90.
S=${1:-5}
F=/sys/bus/acpi/devices/APP0001:00
C=$(grep -l coretemp /sys/class/hwmon/hwmon*/name | head -1); C=${C%/name}
printf 'time'; for c in 0 1 2 3; do printf '\tj%s\tmem%s\tW%s' $c $c $c; done; printf '\tcpu\tfan1\tfan2\tfan3\tfan4\n'
while :; do
  printf '%s' "$(date +%H:%M:%S)"
  for c in 0 1 2 3; do
    H=$(echo /sys/class/drm/card$c/device/hwmon/hwmon*)
    printf '\t%d\t%d\t%d' $(( $(cat $H/temp2_input) / 1000 )) $(( $(cat $H/temp3_input) / 1000 )) $(( $(cat $H/power1_input) / 1000000 ))
  done
  printf '\t%d' $(( $(cat $C/temp1_input) / 1000 ))
  for n in 1 2 3 4; do printf '\t%s' "$(cat $F/fan${n}_input)"; done
  printf '\n'
  sleep $S
done
