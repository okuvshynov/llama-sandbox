#!/usr/bin/env python3
"""The machine-code size of every kernel of a program, as lines "bytes name": results/icache/sizes.py bin-hip/ds-completion DIR (scratch files)"""
import re
import subprocess
import sys

B, prog, d = '/opt/rocm-6.3.4/llvm/bin/', sys.argv[1], sys.argv[2]
subprocess.run(['objcopy', '-O', 'binary', '--only-section=.hip_fatbin', prog, d + '/fat.bin'], check=True)
fat = open(d + '/fat.bin', 'rb').read()
at = [m.start() for m in re.finditer(b'__CLANG_OFFLOAD_BUNDLE__', fat)] + [len(fat)]  # one bundle per .hip file
out = set()
for a, b in zip(at, at[1:]):
    open(d + '/one.bin', 'wb').write(fat[a:b])
    subprocess.run([B + 'clang-offload-bundler', '--unbundle', '--type=o', '--targets=hipv4-amdgcn-amd-amdhsa--gfx906', f'--input={d}/one.bin', f'--output={d}/one.o'], check=True)
    for l in subprocess.run(f'{B}llvm-readelf -sW {d}/one.o | c++filt', shell=True, capture_output=True, text=True).stdout.splitlines():
        f = l.split(None, 7)
        if len(f) == 8 and f[3] == 'FUNC':
            out.add(f'{f[2]} ' + re.sub(r'^void ', '', re.sub(r'\(.*', '', f[7])))
print('\n'.join(sorted(out)))
