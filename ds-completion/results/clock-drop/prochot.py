# Was the CPU's alarm line (PROCHOT#) pulled from outside since the boot (step 421)? With sudo, after `modprobe msr`; it only reads.
#   sudo python3 results/clock-drop/prochot.py
# MSR 0x1b1, IA32_PACKAGE_THERM_STATUS: the log bits, which stay set until a reboot. Bit positions as in Intel's manual (from memory; the kernel's header names bits 0 and 10).
import os
f = os.open('/dev/cpu/0/msr', os.O_RDONLY)
v = int.from_bytes(os.pread(f, 8, 0x1b1), 'little')
print(hex(v), {n: v >> b & 1 for n, b in dict(hot=1, external_alarm=3, critical=5, power_limit=11).items()})
