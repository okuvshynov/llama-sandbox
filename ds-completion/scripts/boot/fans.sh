#!/bin/sh
# The Mac Pro 2019's fans at one level, as root at boot (ds-fans.service; install.sh puts this
# file in /usr/local/lib/ds-boot). By hand, with sudo inside: scripts/fans_set.sh.
#   fans.sh [PERCENT]     0 = each fan's lowest speed, 100 = its highest (the default)
P=${1:-100}
case $P in *[!0-9]*) echo "fans.sh: PERCENT is 0-100, not '$P'" >&2; exit 1;; esac
[ "$P" -le 100 ] || { echo "fans.sh: PERCENT is 0-100, not '$P'" >&2; exit 1; }
F=${DS_BOOT_SYS:-/sys}/bus/acpi/devices/APP0001:00   # DS_BOOT_SYS: another tree, for the test
# the files appear when the applesmc driver has the device: wait for it
i=0
until [ -e "$F/fan1_manual" ]; do
  i=$((i + 1))
  [ $i -gt "${DS_BOOT_WAIT:-60}" ] && { echo "fans.sh: no $F/fan1_manual" >&2; exit 1; }
  sleep 1
done
for m in "$F"/fan*_manual; do
  f=${m%_manual}
  lo=$(cat "${f}_min"); hi=$(cat "${f}_max")
  echo 1 > "$m"
  echo $((lo + (hi - lo) * P / 100)) > "${f}_output"
  echo "${f##*/}: $(cat "${f}_output") rpm ($P% of $lo-$hi)"
done
