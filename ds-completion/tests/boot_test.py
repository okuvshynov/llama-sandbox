#!/usr/bin/env python3
"""scripts/boot without root and without the machine: the two scripts of root against a
tree of files that stands for /sys (DS_BOOT_SYS), and install.sh into a directory (DESTDIR).
What it cannot check: that the units start at a boot, and what the kernel does with the values.

    python3 tests/boot_test.py
"""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOOT = os.path.join(ROOT, 'scripts', 'boot')
failed = 0


def check(name, ok, detail=''):
    global failed
    failed += not ok
    print('%s  %s%s' % ('ok  ' if ok else 'FAIL', name, '' if ok else ': ' + str(detail)), flush=True)


def run(cmd, **env):
    r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, DS_BOOT_WAIT='0', **env))
    return r.returncode, r.stdout + r.stderr


def put(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, 'w').write(text)


def get(path):
    return open(path).read().strip()


with tempfile.TemporaryDirectory() as t:
    sys_, dest = t + '/sys', t + '/dest'
    fans = sys_ + '/bus/acpi/devices/APP0001:00'
    for n, (lo, hi) in enumerate([(500, 1200), (500, 2500)], 1):
        put('%s/fan%d_min' % (fans, n), str(lo))
        put('%s/fan%d_max' % (fans, n), str(hi))
        put('%s/fan%d_manual' % (fans, n), '0')
        put('%s/fan%d_output' % (fans, n), '0')
    rc, out = run([BOOT + '/fans.sh'], DS_BOOT_SYS=sys_)
    check('fans.sh: every fan manual and at its highest speed',
          rc == 0 and [get(fans + '/fan%d_%s' % (n, f)) for n in (1, 2) for f in ('manual', 'output')] == ['1', '1200', '1', '2500'], out)
    rc, out = run([BOOT + '/fans.sh', '50'], DS_BOOT_SYS=sys_)
    check('fans.sh 50: halfway between each fan\'s lowest and highest', rc == 0 and get(fans + '/fan1_output') == '850' and get(fans + '/fan2_output') == '1500', out)
    rc, out = run([BOOT + '/fans.sh', ''], DS_BOOT_SYS=sys_)
    check('fans.sh with an empty argument (FANS not set in the unit): the highest speed', rc == 0 and get(fans + '/fan1_output') == '1200', out)
    rc, out = run([BOOT + '/fans.sh', '101'], DS_BOOT_SYS=sys_)
    check('fans.sh 101: refused', rc != 0, out)
    rc, out = run([BOOT + '/fans.sh'], DS_BOOT_SYS=t + '/none')
    check('fans.sh without the fans\' files: fails and names the file', rc != 0 and 'fan1_manual' in out, out)

    card = sys_ + '/class/drm/card2/device'
    levels = '0: 999Mhz \n6: 1608Mhz \n8: 1801Mhz *\n'
    put(card + '/pp_dpm_sclk', levels)
    put(card + '/power_dpm_force_performance_level', 'auto')
    rc, out = run([BOOT + '/gpu-clock.sh', 'card2', '6'], DS_BOOT_SYS=sys_)
    check('gpu-clock.sh card2 6: manual, and 6 written to pp_dpm_sclk',
          rc == 0 and get(card + '/power_dpm_force_performance_level') == 'manual' and get(card + '/pp_dpm_sclk') == '6', out)
    put(card + '/pp_dpm_sclk', levels)
    put(card + '/power_dpm_force_performance_level', 'auto')
    rc, out = run([BOOT + '/gpu-clock.sh', 'card2', '7'], DS_BOOT_SYS=sys_)
    check('gpu-clock.sh with a level the card does not have: fails and changes nothing',
          rc != 0 and get(card + '/power_dpm_force_performance_level') == 'auto' and get(card + '/pp_dpm_sclk') == levels.strip(), out)
    rc, out = run([BOOT + '/gpu-clock.sh', 'card9', '6'], DS_BOOT_SYS=sys_)
    check('gpu-clock.sh for a card that is not there: fails and names the file', rc != 0 and 'pp_dpm_sclk' in out, out)
    rc, out = run([BOOT + '/gpu-clock.sh', '../x', '6'], DS_BOOT_SYS=sys_)
    check('gpu-clock.sh with a name that is not cardN: refused', rc != 0, out)

    # a model of two small shards: 3 MiB and 1 byte, so 2 + 1 pages of 2 MiB
    model = t + '/m/x-00001-of-00002.gguf'
    put(model, 'a' * (3 << 20))
    put(t + '/m/x-00002-of-00002.gguf', 'b')
    rc, out = run([BOOT + '/install.sh', '--fans', '80', '--sclk', '3', '--model', model, '--user', os.environ.get('USER', 'root')], DESTDIR=dest)
    check('install.sh into a directory: exit 0', rc == 0, out)
    unit = dest + '/etc/systemd/system/'
    want = ['/usr/local/lib/ds-boot/fans.sh', '/usr/local/lib/ds-boot/gpu-clock.sh', '/etc/default/ds-boot',
            '/etc/udev/rules.d/90-ds-gpu-clock.rules', '/etc/sysctl.d/90-ds-hugepages.conf',
            '/etc/systemd/system/ds-fans.service', '/etc/systemd/system/ds-gpu-clock@.service', '/etc/systemd/system/ds-model-hugepages.service']
    have = sorted(os.path.join(d, f)[len(dest):] for d, _, fs in os.walk(dest) for f in fs)
    check('install.sh: the eight files and no other', have == sorted(want), have)
    if rc == 0 and have == sorted(want):
        check('install.sh: FANS and SCLK as given', get(dest + '/etc/default/ds-boot').splitlines()[1:] == ['FANS=80', 'SCLK=3'])
        check('install.sh: the pool is the model\'s pages (3)', 'vm.nr_hugepages = 3' in get(dest + '/etc/sysctl.d/90-ds-hugepages.conf').splitlines())
        text = get(unit + 'ds-model-hugepages.service')
        check('install.sh: the copy\'s unit names the model and has no placeholder left',
              ('model_hugepages.py copy %s /dev/hugepages/ds' % model) in text and '@' not in text, text)
        check('install.sh: root\'s scripts are the repository\'s', get(dest + '/usr/local/lib/ds-boot/fans.sh') == get(BOOT + '/fans.sh')
              and os.access(dest + '/usr/local/lib/ds-boot/gpu-clock.sh', os.X_OK))
        ex = [l.split('=', 1)[1].split()[0] for u in ('ds-fans.service', 'ds-gpu-clock@.service') for l in get(unit + u).splitlines() if l.startswith('ExecStart=')]
        check('the units start the scripts where install.sh puts them', all(os.path.exists(dest + e) for e in ex) and len(ex) == 2, ex)
    rc, out = run([BOOT + '/install.sh', '--no-model', '--no-clock'], DESTDIR=t + '/d2')
    have = sorted(f for _, _, fs in os.walk(t + '/d2') for f in fs)
    check('install.sh --no-model --no-clock: the fans\' three files alone', rc == 0 and have == ['ds-boot', 'ds-fans.service', 'fans.sh'], have)
    rc, out = run([BOOT + '/install.sh', '--model', '/dev/hugepages/ds/x-00001-of-00002.gguf'], DESTDIR=t + '/d3')
    check('install.sh with a model that is not there: refused, nothing written', rc != 0 and not os.path.exists(t + '/d3'), out)
    rc, out = run([BOOT + '/install.sh', '--remove'], DESTDIR=dest)
    have = sorted(f for _, _, fs in os.walk(dest) for f in fs)
    check('install.sh --remove: every file gone', rc == 0 and have == [], have)

print('all checks passed' if not failed else '%d checks FAILED' % failed)
sys.exit(1 if failed else 0)
