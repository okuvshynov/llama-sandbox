#!/bin/sh
# One GPU's clock fixed at one level, as root when the card appears (ds-gpu-clock@.service,
# started by 90-ds-gpu-clock.rules; install.sh puts this file in /usr/local/lib/ds-boot).
# By hand, with sudo inside: scripts/set_vega_freq.sh.
#   gpu-clock.sh CARD [LEVEL]     CARD as card0; LEVEL a line of pp_dpm_sclk, default 6
C=$1; L=${2:-6}
case $C in card[0-9]*) ;; *) echo "gpu-clock.sh: CARD is cardN, not '$C'" >&2; exit 1;; esac
case $L in ''|*[!0-9]*) echo "gpu-clock.sh: LEVEL is a number, not '$L'" >&2; exit 1;; esac
D=${DS_BOOT_SYS:-/sys}/class/drm/$C/device           # DS_BOOT_SYS: another tree, for the test
i=0
until [ -e "$D/pp_dpm_sclk" ]; do
  i=$((i + 1))
  [ $i -gt "${DS_BOOT_WAIT:-30}" ] && { echo "gpu-clock.sh: no $D/pp_dpm_sclk" >&2; exit 1; }
  sleep 1
done
grep -q "^$L:" "$D/pp_dpm_sclk" || { echo "gpu-clock.sh: $C has no level $L: $(tr '\n' ' ' < "$D/pp_dpm_sclk")" >&2; exit 1; }
echo manual > "$D/power_dpm_force_performance_level" || exit 1
echo "$L" > "$D/pp_dpm_sclk" || exit 1
echo "$C: $(cat "$D/power_dpm_force_performance_level"), level $L"
