#!/bin/bash
# What the machine needs after every boot, done by the boot itself: the fans at a fixed level,
# the GPU clock at a fixed level, the pool of 2 MiB pages and the model copied into it
# (by hand: scripts/fans_set.sh, scripts/set_vega_freq.sh, scripts/model_hugepages.py).
#
#   sudo scripts/boot/install.sh [options]      installs and enables; nothing runs until a reboot
#   sudo scripts/boot/install.sh --remove       takes it all away again (the running state stays)
#   DESTDIR=/some/dir scripts/boot/install.sh   the same files under that directory, without
#                                               root and without touching systemd: to look first
#
#   --fans P       the fans at P percent between their lowest and highest speed (default 100)
#   --sclk L       the GPU clock level, a line of pp_dpm_sclk (default 6)
#   --release R    the model's release, as 1214 (default: DS_RELEASE, or 1214)
#   --model FILE   the model's first shard, when it is not where the release's files are
#   --user U       who owns the copy and runs it (default: who called sudo)
#   --no-fans, --no-clock, --no-model     without that part
#
# What it writes: /usr/local/lib/ds-boot/{fans.sh,gpu-clock.sh} (root's copies: a service of
# root does not run a file a user can change), /etc/default/ds-boot (FANS, SCLK),
# /etc/systemd/system/ds-fans.service, ds-gpu-clock@.service, ds-model-hugepages.service,
# /etc/udev/rules.d/90-ds-gpu-clock.rules, /etc/sysctl.d/90-ds-hugepages.conf.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
DEST=${DESTDIR:-}
FANS=100 SCLK=6 REL=${DS_RELEASE:-1214} MODEL= WHO=${SUDO_USER:-$(id -un)}
DO_FANS=1 DO_CLOCK=1 DO_MODEL=1 REMOVE=0
die() { echo "install.sh: $*" >&2; exit 1; }
while [ $# -gt 0 ]; do
  case $1 in
    --fans) FANS=$2; shift;;
    --sclk) SCLK=$2; shift;;
    --release) REL=$2; shift;;
    --model) MODEL=$2; shift;;
    --user) WHO=$2; shift;;
    --no-fans) DO_FANS=0;;
    --no-clock) DO_CLOCK=0;;
    --no-model) DO_MODEL=0;;
    --remove) REMOVE=1;;
    *) sed -n '2,/^set -eu/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 1;;
  esac
  shift
done
[ -n "$DEST" ] || [ "$(id -u)" = 0 ] || die "needs root (sudo), or DESTDIR=<a directory> to only write the files there"

LIB=$DEST/usr/local/lib/ds-boot
UNITS=$DEST/etc/systemd/system
FILES=("$LIB/fans.sh" "$LIB/gpu-clock.sh" "$DEST/etc/default/ds-boot" "$UNITS/ds-fans.service"
       "$UNITS/ds-gpu-clock@.service" "$UNITS/ds-model-hugepages.service"
       "$DEST/etc/udev/rules.d/90-ds-gpu-clock.rules" "$DEST/etc/sysctl.d/90-ds-hugepages.conf")

if [ $REMOVE = 1 ]; then
  [ -n "$DEST" ] || systemctl disable ds-fans.service ds-model-hugepages.service 2>/dev/null || true
  for f in "${FILES[@]}"; do [ -e "$f" ] && { rm -f "$f"; echo "removed $f"; }; done
  rmdir "$LIB" 2>/dev/null || true
  [ -n "$DEST" ] || { systemctl daemon-reload; udevadm control --reload; }
  echo "Removed. The fans, the clock and the pool stay as they are until a reboot."
  exit 0
fi

case $FANS in ''|*[!0-9]*) die "--fans is 0-100, not '$FANS'";; esac
[ "$FANS" -le 100 ] || die "--fans is 0-100, not '$FANS'"
case $SCLK in ''|*[!0-9]*) die "--sclk is a number, not '$SCLK'";; esac
UHOME=$(getent passwd "$WHO" | cut -d: -f6)
[ -n "$UHOME" ] || die "no user '$WHO'"

if [ $DO_MODEL = 1 ]; then
  # the release's first shard on the disk: never DS_MODEL, which may name the copy itself
  [ -n "$MODEL" ] || MODEL=$(env -u DS_MODEL HOME="$UHOME" DS_RELEASE="$REL" bash -c ". '$REPO/scripts/model-files.sh'; echo \$M")
  [ -e "$MODEL" ] || die "no model at $MODEL (--model FILE, --release R, or --no-model)"
  case "$MODEL$REPO" in *[[:space:]]*) die "a space in a path: $MODEL, $REPO";; esac
  case $MODEL in /dev/hugepages/*) die "--model is the copy; give the shard on the disk";; esac
  PAGES=$(python3 "$REPO/scripts/model_hugepages.py" pages "$MODEL")
  TOTAL=$(awk '/^MemTotal:/ {print int($2 / 2048)}' /proc/meminfo)   # the memory in 2 MiB pages
  [ "$PAGES" -lt "$TOTAL" ] || die "the model is $PAGES pages of 2 MiB and the memory $TOTAL"
fi

put() { mkdir -p "$(dirname "$2")"; install -m "$1" /dev/stdin "$2"; echo "wrote $2"; }
if [ $DO_FANS = 1 ]; then
  put 755 "$LIB/fans.sh" < "$HERE/fans.sh"
  put 644 "$UNITS/ds-fans.service" < "$HERE/ds-fans.service"
fi
if [ $DO_CLOCK = 1 ]; then
  put 755 "$LIB/gpu-clock.sh" < "$HERE/gpu-clock.sh"
  put 644 "$UNITS/ds-gpu-clock@.service" < "$HERE/ds-gpu-clock@.service"
  put 644 "$DEST/etc/udev/rules.d/90-ds-gpu-clock.rules" < "$HERE/90-ds-gpu-clock.rules"
fi
if [ $DO_FANS = 1 ] || [ $DO_CLOCK = 1 ]; then
  printf '# ds-completion at boot (scripts/boot/install.sh)\nFANS=%s\nSCLK=%s\n' "$FANS" "$SCLK" | put 644 "$DEST/etc/default/ds-boot"
fi
if [ $DO_MODEL = 1 ]; then
  printf '# ds-completion: the pool for the model on 2 MiB pages, %s (scripts/boot/install.sh)\nvm.nr_hugepages = %s\n' \
    "$(basename "$MODEL")" "$PAGES" | put 644 "$DEST/etc/sysctl.d/90-ds-hugepages.conf"
  sed -e "s|@USER@|$WHO|g" -e "s|@REPO@|$REPO|g" -e "s|@MODELDIR@|$(dirname "$MODEL")|g" -e "s|@MODEL@|$MODEL|g" \
    "$HERE/ds-model-hugepages.service.in" | put 644 "$UNITS/ds-model-hugepages.service"
fi

if [ -n "$DEST" ]; then
  echo "Only written under $DEST: nothing is installed."
  exit 0
fi
systemctl daemon-reload
udevadm control --reload
[ $DO_FANS = 1 ] && systemctl enable ds-fans.service
[ $DO_MODEL = 1 ] && systemctl enable ds-model-hugepages.service
echo
echo "Installed; it takes effect at the next boot. Nothing was changed in the running machine."
echo "After a boot:   systemctl status ds-fans 'ds-gpu-clock@*' ds-model-hugepages"
[ $DO_FANS = 1 ] && echo "The fans now:   sudo systemctl start ds-fans"
[ $DO_CLOCK = 1 ] && for c in /sys/class/drm/card[0-9]*; do
  case $c in *-*) continue;; esac
  [ "$(basename "$(readlink "$c/device/driver")")" = amdgpu ] && echo "The clock now:  sudo systemctl start ds-gpu-clock@$(basename "$c")"
done
if [ $DO_MODEL = 1 ]; then
  echo "The model is copied in the first minutes after a boot: wait for"
  echo "  systemctl is-active ds-model-hugepages      to say 'active' before the engine starts, then"
  echo "  export DS_MODEL=/dev/hugepages/ds/$(basename "$MODEL")"
  echo "Set DS_MODEL where it is used, not for the whole machine: with another DS_RELEASE it"
  echo "would give that release's other files this release's model."
fi
