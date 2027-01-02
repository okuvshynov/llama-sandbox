#!/usr/bin/env python3
"""The Mac's own controller (SMC): its power keys beside the dies' clocks, and what changes when a clock falls.

  sudo scripts/smc_power.py list [PREFIX] > keys.txt         every key, or those that begin with PREFIX: name, type, value, bytes
  sudo scripts/smc_power.py log [SECONDS] > smc.tsv          a line every SECONDS (default 0.5) until Ctrl-C

For a clock that falls to 1000 MHz on all dies at once, cool and with no limit named by the GPUs
(scripts/temps_log.sh): is it the whole machine's power, and does the controller say so?

log's columns: the time, each die's clock (MHz) and power (W), then every number among the keys that
begin with P (Apple does not document them; PSTR is known as the whole system's power, W). All keys
are also read at the start and every 10 s. When a die that ran above 1000 MHz is first at 1000 or
below, they are read at once, and "#" lines give each key whose value is not the one of the last
reading: "new" if it had not moved in any reading before, "moves" if it had (a sensor). A reading of
all keys takes about a second, a gap in the lines.

It only reads. Root is for key_at_index, the file that says which key the next read is of: the one
thing it writes. So one copy at a time. Reading costs about 0.5 ms a key on one CPU thread:
do not take speed numbers beside it.
"""
import glob
import os
import signal
import struct
import sys
import time

SMC = '/sys/bus/acpi/devices/APP0001:00/'
ALL_EVERY = 10  # seconds between two readings of all keys


def decode(kind, b):
    """a key's bytes as a number, or None: floats (and ioft, 48.16) are little-endian on this machine, the rest big-endian"""
    if kind == 'flt' and len(b) == 4:
        return struct.unpack('<f', b)[0]
    if kind == 'ioft' and len(b) == 8:
        return struct.unpack('<q', b)[0] / 65536
    if kind in ('ui8', 'ui16', 'ui32', 'ui64', 'flag'):
        return int.from_bytes(b, 'big')
    if kind in ('si8', 'si16', 'si32'):
        return int.from_bytes(b, 'big', signed=True)
    if len(kind) == 4 and kind[:2] in ('sp', 'fp') and len(b) == 2:  # sp78: signed, 7 bits before the point and 8 after
        try:
            return int.from_bytes(b, 'big', signed=kind[0] == 's') / (1 << int(kind[3], 16))
        except ValueError:
            pass
    return None


class Smc:
    def __init__(self):
        try:
            self.select = open(SMC + 'key_at_index', 'w')
        except PermissionError:
            sys.exit('needs root: sudo scripts/smc_power.py ...')
        self.keys = []  # (index, name, type)
        for i in range(int(self.text('key_count'))):
            self.at(i)
            try:
                self.keys.append((i, self.text('key_at_index_name'), self.text('key_at_index_type')))
            except OSError:
                pass

    @staticmethod
    def text(name):
        with open(SMC + name, encoding='latin-1') as f:
            return f.read().strip()

    def at(self, i):
        self.select.write(str(i))
        self.select.flush()

    def read(self, i):
        """a key's bytes; None for one that cannot be read"""
        try:
            self.at(i)
            with open(SMC + 'key_at_index_data', 'rb', buffering=0) as f:
                return f.read(64)
        except OSError:
            return None

    def all(self):
        return {i: self.read(i) for i, _, _ in self.keys}


def show(kind, b):
    v = None if b is None else decode(kind, b)
    return '-' if v is None else '%.3f' % v if isinstance(v, float) else str(v)


def dies():
    """(MHz, W) of each die; the clock from gpu_metrics (struct gpu_metrics_v1_0), as in temps_log.sh"""
    out = []
    for c in range(4):
        d = '/sys/class/drm/card%d/device/' % c
        with open(d + 'gpu_metrics', 'rb') as f:
            m = f.read()
        if m[:4] != b'\x50\x00\x01\x00':
            sys.exit('card%d: gpu_metrics is not revision 1.0' % c)
        with open(glob.glob(d + 'hwmon/hwmon*/power1_input')[0]) as f:
            out.append((struct.unpack_from('<H', m, 54)[0], int(f.read()) // 1000000))
    return out


def log(smc, seconds):
    power = [(i, n, k) for i, n, k in smc.keys if n.startswith('P') and decode(k, smc.read(i) or b'') is not None]
    print('\t'.join(['time'] + ['%s%d' % (x, c) for c in range(4) for x in ('MHz', 'W')] + [n for _, n, _ in power]), flush=True)
    last, when, moved, fell = smc.all(), time.time(), set(), False
    fast = [False] * 4  # the dies seen above 1000 MHz
    while True:
        now = time.time()
        d = dies()
        row = [time.strftime('%H:%M:%S', time.localtime(now)) + '.%d' % (now % 1 * 10)] + [str(x) for p in d for x in p]
        down = [c for c in range(4) if fast[c] and d[c][0] <= 1000]
        fast = [f or p[0] > 1000 for f, p in zip(fast, d)]
        if down and not fell:
            fell = True
            new = smc.all()
            print('# %s: at 1000 MHz or below: die %s; all keys read at once, the reading before is %.1f s old' % (row[0], ', '.join(map(str, down)), now - when))
            changed = [(i in moved, n, k, last[i], new[i]) for i, n, k in smc.keys if last[i] != new[i]]
            for m, n, k, a, b in sorted(changed, key=lambda x: x[:2]):
                print('#\t%s\t%s\t%s\t%s -> %s\t%s -> %s' % ('moves' if m else 'new', n, k, show(k, a), show(k, b), a.hex() if a else '-', b.hex() if b else '-'))
            last, when = new, now
        elif now - when >= ALL_EVERY:
            new = smc.all()
            moved |= {i for i in new if new[i] != last[i]}
            last, when = new, now
        print('\t'.join(row + [show(k, smc.read(i)) for i, _, k in power]), flush=True)
        time.sleep(max(0, seconds - (time.time() - now)))


def main():
    a = sys.argv[1:]
    if not a or a[0] not in ('list', 'log') or len(a) > 2:
        sys.exit(__doc__)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    smc = Smc()
    try:
        if a[0] == 'log':
            log(smc, float(a[1]) if len(a) > 1 else 0.5)
        for i, name, kind in smc.keys:
            if name.startswith(a[1] if len(a) > 1 else ''):
                b = smc.read(i)
                print('%s\t%s\t%s\t%s' % (name, kind, show(kind, b), b.hex() if b else '-'))
    except KeyboardInterrupt:
        pass
    finally:
        smc.at(0)


if __name__ == '__main__':
    main()
