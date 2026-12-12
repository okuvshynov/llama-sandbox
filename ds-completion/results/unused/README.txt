# results/unused: step 326, unused code and unused includes in the tree: a report, nothing changed
# commit 0c7d2da, 2026-12-12; no GPU run (sclk does not apply)
# clang-include-cleaner, clang++ and clang-tidy 17.0.0 (ROCm 5.7.1's LLVM), g++ and hipcc as the Makefile's,
# Universal Ctags, ruff 0.17.7, vulture 2.16 (the last two from pip, in a scratch venv)

Each script is run from the ds-completion directory and writes its report to stdout; none changes a file of the tree.

  includes.sh   includes.txt    includes of which a file uses no symbol (clang-include-cleaner), each then compiled without it
  functions.sh  functions.txt   every program built with a section per function and linked with --gc-sections: what no program refers to
  kernels.sh    kernels.txt     GPU kernels and device functions that nothing launches or calls (by name)
  names.sh      names.txt       functions, methods and fields whose name stands only where they are declared (ctags, by name)
  warnings.sh   warnings.txt    clang's unused warnings that the build leaves off; clang-tidy's misc-unused-* checks
  files.sh      files.txt       files of the tree that the build, the code and the current documents do not name
  python.sh     python.txt      ruff and vulture on scripts/, tests/, server/, ref/

What was found (the step has the table):
  16 includes that can go (28 named by the tool; 12 of them it is wrong about: the file does not compile without)
  1 device function nothing calls: block_max, src/kernels.hip:45 (17 lines)
  4 kernel parameters nothing reads (src/kernels.hip:506, 796, 833, 1172)
  0 functions or objects that no program uses (the 8 the linker removed are copies left after inlining)
  0 fields; 0 from clang-tidy; 1 file (placements/oracle-code-rust.txt)
  Python: 2 unused imports, 1 unused local variable; vulture's 33 lines are mostly uses it cannot see

Controls: a planted unused field, inline function and kernel are reported by names.sh and kernels.sh; a planted
unused function is removed by the linker with these flags; clang and clang-tidy report a planted unused
parameter, macro and static function. The first run of warnings.sh had -w on the command line and said 0.
