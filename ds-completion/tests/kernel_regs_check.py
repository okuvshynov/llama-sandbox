#!/usr/bin/env python3
"""The GPU kernels that must not keep registers in memory do not (step 363).

  tests/kernel_regs_check.py

A kernel whose loops need more registers than its block size allows still builds and gives the
right bits, several times slower: the compiler spills registers to memory, without a warning. The
prompt's fp8 kernel uses all 128 it may have, so a new compiler or a small edit can bring that
back (8 times slower, as measured). This reads vgpr_spill_count from the built code and fails when
a kernel of CLEAN has any. Other kernels spill a few (most are shapes only the sweeps run): counted, not judged.
"""
import os, re, subprocess, sys, tempfile

LLVM = os.path.join(os.environ.get('ROCM', '/opt/rocm-6.3.4'), 'llvm/bin')
CLEAN = {'bin-hip/obj/fp8_gemv.o': ['fp8_gemm_ahead_kernel']}


def kernels(obj):
    """(name, registers, spilled) of every kernel in a HIP object"""
    with tempfile.TemporaryDirectory() as d:
        run = lambda *a: subprocess.run(a, check=True, capture_output=True, text=True).stdout
        run(LLVM + '/llvm-objcopy', f'--dump-section=.hip_fatbin={d}/bundle', obj, '/dev/null')
        run(LLVM + '/clang-offload-bundler', '--type=o', '--unbundle', f'--input={d}/bundle',
            '--targets=hipv4-amdgcn-amd-amdhsa--gfx906', f'--output={d}/code')
        notes = run(LLVM + '/llvm-readelf', '--notes', d + '/code')
    # a kernel's entry has its fields in alphabetical order: .name before .vgpr_count and .vgpr_spill_count
    return [(n, int(v), int(s)) for n, v, s in
            re.findall(r'\.name: +(_Z\S+)\n(?:(?!\.name: +_Z).*\n)*?.*\.vgpr_count: +(\d+)\n.*\.vgpr_spill_count: +(\d+)', notes)]


bad = 0
for obj, clean in CLEAN.items():
    ks = kernels(obj)
    print(f'{obj}: {len(ks)} kernels, {sum(1 for k in ks if k[2])} spill registers')
    for want in clean:
        found = [k for k in ks if want in k[0]]
        if not found:
            bad += 1
            print(f'  FAIL {want}: not in the object')
        for name, regs, spilled in found:
            bad += spilled > 0
            print(f'  {"FAIL" if spilled else "ok  "} {want}: {regs} registers, {spilled} spilled')
sys.exit(1 if bad else 0)
