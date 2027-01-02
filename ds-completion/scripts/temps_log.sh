#!/usr/bin/env bash
# Temperatures, clocks, what holds the clocks back, and fan speeds, a line every SECONDS (default 5;
# 0.2 to see a clock fall), until killed (no sudo):
#   scripts/temps_log.sh [SECONDS] > file.tsv
# Columns: the time, each die's junction and memory temperature (C), its power (W), the CPU
# package temperature (C), the four fans (rpm); then for each die its clock (MHz), the level of
# pp_dpm_sclk that is exactly its clock now ("-": between two levels) and the limits the firmware
# says it is holding the clock to, joined by "+" ("-": none). The limits: junction 100, memory 94,
# CPU 90, power 200 W a die; level 1 (1000 MHz) is also the firmware's highest clock on DC power.
#   ppt power, tdc_gfx tdc_soc current, hot junction, edge, hbm, vr_* the voltage regulators (the
#   cards' own sensors for these read 0)
# The flags are a sample: a limit that held between two lines is not seen.
S=${1:-5}
F=/sys/bus/acpi/devices/APP0001:00
C=$(grep -l coretemp /sys/class/hwmon/hwmon*/name | head -1); C=${C%/name}
NAMES=(bit0 edge hot hbm vr_gfx vr_soc vr_mem0 vr_mem1 liquid plx skin tdc_gfx tdc_soc ppt fit ppm)  # THROTTLER_STATUS_*_BIT, smu11_driver_if.h
H=(); for c in 0 1 2 3; do H+=("$(echo /sys/class/drm/card$c/device/hwmon/hwmon*)"); done

limits() {  # the names of the bits set in $1
  local out= i
  for ((i = 0; i < 32; i++)); do (($1 >> i & 1)) && out+="+${NAMES[i]:-bit$i}"; done
  out=${out#+}; printf '%s' "${out:--}"
}

state() {  # die $1: clock, level, limits, from gpu_metrics (struct gpu_metrics_v1_0, kgd_pp_interface.h) and pp_dpm_sclk
  local d=/sys/class/drm/card$1/device m line level=-
  m=($(od -An -v -tu2 "$d/gpu_metrics"))
  while read -r line; do [[ $line == *'*'* ]] && level=${line%%:*}; done < "$d/pp_dpm_sclk"
  if [ "${m[0]}" = 80 ] && [ "${m[1]}" = 1 ]; then  # 80 bytes, revision 1.0
    printf '\t%d\t%s\t%s' "${m[27]}" "$level" "$(limits $((m[34] | m[35] << 16)))"
  else
    printf '\t?\t%s\t?' "$level"
  fi
}

printf 'time'; for c in 0 1 2 3; do printf '\tj%s\tmem%s\tW%s' $c $c $c; done; printf '\tcpu\tfan1\tfan2\tfan3\tfan4'
for c in 0 1 2 3; do printf '\tMHz%s\tlevel%s\tlimit%s' $c $c $c; done; printf '\n'
while :; do
  printf '%s' "$(date +%H:%M:%S.%1N)"
  for c in 0 1 2 3; do
    printf '\t%d\t%d\t%d' $(($(<"${H[c]}/temp2_input") / 1000)) $(($(<"${H[c]}/temp3_input") / 1000)) $(($(<"${H[c]}/power1_input") / 1000000))
  done
  printf '\t%d' $(($(<"$C/temp1_input") / 1000))
  for n in 1 2 3 4; do printf '\t%s' "$(<"$F/fan${n}_input")"; done
  for c in 0 1 2 3; do state $c; done
  printf '\n'
  sleep "$S"
done
