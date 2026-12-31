Step 402 (issue 309): do kernel launches start with a cold instruction cache, and what does it cost?

  icache.cpp, icache.txt   without the engine: kernels of 1 to 48 KB of straight code, alone and in turns (15 s; its head has the command)
  again.cpp                preloaded into the engine: each launch again, with its code in the cache and out of it
  run.sh                   the engine's reply (cpp-matrix, 96 tokens) under rocprofv3, plain and with again.cpp (4.5 minutes)
  sizes.py                 the kernels' code sizes, from the program file
  again.py, again.txt      per kernel what a cold start costs
  cold.py, cold.txt        which launches are cold, by a model of the cache and by the engine's own launches; what they cost a token

  results/icache/run.sh DIR
  results/icache/sizes.py bin-hip/ds-completion DIR > DIR/sizes.txt
  results/icache/again.py DIR/again/k_kernel_trace.csv 96 DIR/sizes.txt > DIR/again.txt
  results/icache/cold.py DIR/plain/k_kernel_trace.csv DIR/again/k_kernel_trace.csv DIR/again.txt DIR/sizes.txt 96
The traces (18 and 55 MB) are not stored.
