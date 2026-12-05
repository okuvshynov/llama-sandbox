# The Mac Pro 2019's four fans at one level between their lowest and highest speed (needs sudo):
#   scripts/fans_set.sh [PERCENT]     0 = each fan's min, 100 = its max (fans_full.sh), default 50
# A reboot puts them back on automatic. Prints each fan's target and actual rpm after 10 s.
P=${1:-50}
case $P in ''|*[!0-9]*) echo "usage: $0 [PERCENT 0-100]" >&2; exit 1;; esac
[ "$P" -le 100 ] || { echo "usage: $0 [PERCENT 0-100]" >&2; exit 1; }
F=/sys/bus/acpi/devices/APP0001:00
for n in 1 2 3 4; do
  lo=$(cat $F/fan${n}_min); hi=$(cat $F/fan${n}_max)
  echo 1 | sudo tee $F/fan${n}_manual > /dev/null
  echo $(( lo + (hi - lo) * P / 100 )) | sudo tee $F/fan${n}_output > /dev/null
done
sleep 10
for n in 1 2 3 4; do echo "fan$n target=$(cat $F/fan${n}_output) actual=$(cat $F/fan${n}_input) rpm"; done
