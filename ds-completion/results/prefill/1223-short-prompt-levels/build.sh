#!/bin/bash
# builds bench_staging.cpp into data/short-prompt/ (after make HIP=1: it takes the engine's objects)
cd "$(dirname "$0")/../../.." || exit 1
L=${LLAMA_CPP:-$HOME/projects/llama.cpp} R=/opt/rocm-6.3.4
g++ -std=c++17 -O3 -g -march=native -fopenmp -Wall -Wextra -Wno-unused-parameter -I"$L/ggml/include" -I"$L/include" -Isrc -D__HIP_PLATFORM_AMD__ -I$R/include \
  -o data/short-prompt/bench_staging results/prefill/1223-short-prompt-levels/bench_staging.cpp src/model.cpp bin-hip/obj/fp4_moe.o bin-hip/obj/expert_pool.o bin-hip/obj/expert_loader.o \
  -L$R/lib -Wl,-rpath,$R/lib -lamdhip64 "$L"/build/ggml/src/libggml{,-cpu,-base}.a -fopenmp -lpthread -ldl
