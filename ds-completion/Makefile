# ds-completion: links ggml (and, for the tokenizer only, libllama) from a llama.cpp checkout
# (LLAMA_CPP, default ~/projects/llama.cpp): upstream, at the commit QUICKSTART.md names (README steps 168, 175).
#
# src/ is the engine (the files that need ROCm are compiled only with HIP=1); apps/, tests/ and tools/ the programs.
#
#   make          CPU build -> bin/
#   make HIP=1    also the own GPU runtime (src/*.hip, ROCm 6.3.4, gfx906) -> bin-hip/
#   make product, make tests, make tools (each also with HIP=1): one group of programs, below
# Both link llama.cpp's CPU build (build/, static libraries); ggml's own GPU backend is not used.
LLAMA_CPP ?= $(HOME)/projects/llama.cpp
# the variable's name until step 176, in the commands of older steps
ifdef FORK
LLAMA_CPP := $(FORK)
endif
BUILD = build
GGML_LIBS = $(LLAMA_CPP)/$(BUILD)/ggml/src/libggml.a $(LLAMA_CPP)/$(BUILD)/ggml/src/libggml-cpu.a \
            $(LLAMA_CPP)/$(BUILD)/ggml/src/libggml-base.a
LLAMA_LIB = $(LLAMA_CPP)/$(BUILD)/src/libllama.a
ifeq ($(HIP),1)
BIN = bin-hip
else
BIN = bin
endif

CXX      = g++
CXXFLAGS = -std=c++17 -O3 -g -march=native -fopenmp -Wall -Wextra -Wno-unused-parameter \
           -I$(LLAMA_CPP)/ggml/include -I$(LLAMA_CPP)/include -Isrc
LDLIBS   = $(GGML_LIBS) -fopenmp -lpthread -ldl

# compiled once for every program that needs them, by g++ (the rule at "objects" below)
CORE   = src/model.cpp src/engram.cpp src/fakequant.cpp src/cpu_moe.cpp src/canon_dot.cpp src/sampler.cpp
CORE_OBJ = $(CORE:src/%.cpp=$(BIN)/obj/host/%.o)

# HIP builds: ds-completion (built only here) and ds-test carry the own decode runtime (src/rt.cpp and what it uses), compiled by
# hipcc into objects that the g++ link picks up
ROCM = /opt/rocm-6.3.4
ifeq ($(HIP),1)
RT_OBJ   = $(BIN)/obj/rt.o $(BIN)/obj/rt_trace.o $(BIN)/obj/rt_attn.o $(BIN)/obj/rt_moe.o $(BIN)/obj/rt_prefill.o $(BIN)/obj/rt_prefill_load.o $(BIN)/obj/rt_setup.o $(BIN)/obj/kernels.o $(BIN)/obj/fp8_gemv.o $(BIN)/obj/fp4_moe.o $(BIN)/obj/expert_pool.o \
           $(BIN)/obj/expert_loader.o $(BIN)/obj/expert_cache.o $(BIN)/obj/dspark.o $(BIN)/obj/split_head.o
RT_FLAGS = -D__HIP_PLATFORM_AMD__ -I$(ROCM)/include
RT_LIBS  = $(RT_OBJ) -L$(ROCM)/lib -Wl,-rpath,$(ROCM)/lib -lamdhip64
endif

# Three groups (README step 169; docs/overview.md "Code map"). `make` builds all three.
#   make product   what serves: ds-completion (HIP=1 only: it is the GPU runtime's program), and fp8pack,
#                  which makes dense-fp8.gguf once
#   make tests     what checks it: the unit tests and, with HIP=1, ds-test (the runtime against the golden sets)
#   Not in a group: llama-logits (make bin/llama-logits), llama.cpp's own pipeline on the model. It gives
#   right logits only when LLAMA_CPP is a checkout of the DeepSeek-V4.1 PR's commit (docs/llama-cpp-upstream.md): upstream
#   reads this model's Engram table as another type, without an error (README step 175).
#   make tools     what measures and inspects: ds-inspect, the benchmarks
# With HIP=1 each is the bin-hip/ build of the same group (and the programs only it has).
PRODUCT = $(BIN)/fp8pack
TESTS   = $(BIN)/test-fakequant $(BIN)/test-sampler
TOOLS   = $(BIN)/ds-inspect $(BIN)/bench-cpu-moe $(BIN)/bench-fp4-decode $(BIN)/ds-tokenize
ifeq ($(HIP),1)
PRODUCT += $(BIN)/ds-completion
TESTS  += $(BIN)/ds-test $(BIN)/test-topk $(BIN)/test-row-picks
TOOLS  += $(BIN)/bench-fp8 $(BIN)/bench-kernels $(BIN)/bench-fp4-moe $(BIN)/bench-expert-pool $(BIN)/bench-expert-load \
          $(BIN)/bench-register $(BIN)/reg-probe $(BIN)/bench-launch $(BIN)/bench-slices $(BIN)/bench-loader-exit $(BIN)/bench-row-stride $(BIN)/bench-fp8-tiles $(BIN)/bench-wave-slots $(BIN)/bench-index-scores $(BIN)/bench-index-cands $(BIN)/bench-topk $(BIN)/bench-expert-tokens $(BIN)/bench-attn-core $(BIN)/bench-shared-die $(BIN)/bench-split-head
endif

all: product tests tools
product: $(PRODUCT)
tests: $(TESTS)
tools: $(TOOLS)

# our own HIP kernels (PLAN.md B1 onwards)
HIPCC    = $(ROCM)/bin/hipcc
HIPFLAGS = -std=c++17 -O3 -fPIC --offload-arch=gfx906 -Isrc -I$(LLAMA_CPP)/ggml/include

HIP_LINK = -L$(ROCM)/lib -Wl,-rpath,$(ROCM)/lib -lamdhip64
OBJ  = $(BIN)/obj
HOST = $(BIN)/obj/host

# ---------------------------------------------------------------- objects
# Each source is compiled once, and the compiler writes which headers it read (-MMD: the .d files, included at the end).
# Makefile is a prerequisite: an object made by other rules or flags, or without a .d file, is made again.
DEPS = -MMD -MP -MF $(@:.o=.d)

$(OBJ)/%.o: src/%.hip Makefile
	@mkdir -p $(@D)
	$(HIPCC) $(HIPFLAGS) $(DEPS) -c -o $@ $<

$(OBJ)/%.o: src/%.cpp Makefile
	@mkdir -p $(@D)
	$(HIPCC) $(HIPFLAGS) $(DEPS) -c -o $@ $<

$(HOST)/%.o: src/%.cpp Makefile
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) $(DEPS) -c -o $@ $<

$(HOST)/%.o: apps/%.cpp Makefile
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) $(RT_FLAGS) $(DEPS) -c -o $@ $<

$(HOST)/%.o: tests/%.cpp Makefile
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) $(RT_FLAGS) $(DEPS) -c -o $@ $<

$(HOST)/%.o: tools/%.cpp Makefile
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) $(RT_FLAGS) $(DEPS) -c -o $@ $<

# the tools and tests that hipcc compiles
$(OBJ)/hip/%.o: tools/%.cpp Makefile
	@mkdir -p $(@D)
	$(HIPCC) $(HIPFLAGS) $(DEPS) -c -o $@ $<

$(OBJ)/hip/%.o: tools/%.hip Makefile
	@mkdir -p $(@D)
	$(HIPCC) $(HIPFLAGS) $(DEPS) -c -o $@ $<

$(OBJ)/hip/%.o: tests/%.cpp Makefile
	@mkdir -p $(@D)
	$(HIPCC) $(HIPFLAGS) $(DEPS) -c -o $@ $<

.SECONDARY:

# ---------------------------------------------------------------- the product and its tests
# the CLI, the product: the GPU runtime, no CPU path (README step 173). libllama only for the
# tokenizer (vocab-only load). Without HIP=1 there is no such program.
$(BIN)/ds-completion: $(HOST)/ds_completion.o $(HOST)/prompt_tokens.o $(CORE_OBJ) $(RT_OBJ)
ifneq ($(HIP),1)
	$(error ds-completion is the GPU runtime's program: make HIP=1)
endif
	$(CXX) $(CXXFLAGS) -o $@ $(HOST)/ds_completion.o $(HOST)/prompt_tokens.o $(CORE_OBJ) $(RT_LIBS) $(LLAMA_LIB) $(LDLIBS)

# the runtime against the golden sets (HIP=1 only; its CPU mode went with the reference path, README step 194)
$(BIN)/ds-test: $(HOST)/ds_test.o $(CORE_OBJ) $(RT_OBJ)
ifneq ($(HIP),1)
	$(error ds-test tests the GPU runtime: make HIP=1)
endif
	$(CXX) $(CXXFLAGS) -o $@ $(HOST)/ds_test.o $(CORE_OBJ) $(RT_LIBS) $(LDLIBS)

$(BIN)/fp8pack: $(HOST)/fp8pack.o $(HOST)/model.o $(HOST)/fakequant.o
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDLIBS)

# the sampler alone: no model, no GPU (README step 148)
$(BIN)/test-sampler: $(HOST)/test_sampler.o $(HOST)/sampler.o
	$(CXX) $(CXXFLAGS) -o $@ $^

$(BIN)/test-fakequant: $(HOST)/test_fakequant.o $(HOST)/fakequant.o $(HOST)/canon_dot.o
	$(CXX) $(CXXFLAGS) -o $@ $^

$(BIN)/test-topk: $(OBJ)/hip/test_topk.o $(OBJ)/kernels.o
$(BIN)/test-row-picks: $(OBJ)/hip/test_row_picks.o $(OBJ)/kernels.o

# ---------------------------------------------------------------- the tools
# hipcc's: bench-NAME from tools/bench_NAME.cpp or .hip, and the kernels' objects each one names here. (bench-attn-core,
# bench-expert-tokens and bench-fp8-tiles include a kernel file instead: they use what it does not declare.)
HIP_TOOLS = bench-fp8 bench-kernels bench-slices bench-row-stride bench-wave-slots bench-expert-tokens bench-fp8-tiles bench-attn-core \
            bench-shared-die bench-split-head bench-index-scores bench-index-cands bench-topk bench-loader-exit bench-launch bench-register
$(foreach t,$(HIP_TOOLS),$(eval $(BIN)/$(t): $(OBJ)/hip/$(subst -,_,$(t)).o))
$(BIN)/bench-fp8: $(OBJ)/fp8_gemv.o $(HOST)/fakequant.o
$(BIN)/bench-kernels $(BIN)/bench-shared-die: $(OBJ)/kernels.o $(OBJ)/fp8_gemv.o
$(BIN)/bench-slices $(BIN)/bench-index-scores $(BIN)/bench-index-cands $(BIN)/bench-topk $(BIN)/bench-split-head: $(OBJ)/kernels.o
$(HIP_TOOLS:%=$(BIN)/%) $(BIN)/test-topk $(BIN)/test-row-picks:
	$(CXX) $(CXXFLAGS) -o $@ $^ $(HIP_LINK) $(LDLIBS)

# g++'s
$(BIN)/reg-probe: $(HOST)/reg_probe.o $(HOST)/model.o
	$(CXX) $(CXXFLAGS) -o $@ $^ $(HIP_LINK) $(LDLIBS)

BENCH_CPU = $(HOST)/model.o $(HOST)/cpu_moe.o $(HOST)/canon_dot.o $(HOST)/fakequant.o
$(BIN)/bench-fp4-moe: $(HOST)/bench_fp4_moe.o $(BENCH_CPU) $(OBJ)/fp4_moe.o
$(BIN)/bench-expert-pool: $(HOST)/bench_expert_pool.o $(BENCH_CPU) $(OBJ)/fp4_moe.o $(OBJ)/expert_pool.o
$(BIN)/bench-expert-load: $(HOST)/bench_expert_load.o $(BENCH_CPU) $(OBJ)/fp4_moe.o $(OBJ)/expert_pool.o $(OBJ)/expert_loader.o
$(BIN)/bench-fp4-moe $(BIN)/bench-expert-pool $(BIN)/bench-expert-load:
	$(CXX) $(CXXFLAGS) -o $@ $^ $(HIP_LINK) $(LDLIBS)

$(BIN)/ds-inspect: $(HOST)/ds_inspect.o $(HOST)/model.o
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDLIBS)

$(BIN)/ds-tokenize: $(HOST)/ds_tokenize.o $(HOST)/prompt_tokens.o
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LLAMA_LIB) $(LDLIBS)

$(BIN)/bench-cpu-moe: $(HOST)/bench_cpu_moe.o $(CORE_OBJ)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDLIBS)

$(BIN)/bench-fp4-decode: $(HOST)/bench_fp4_decode.o $(HOST)/canon_dot.o $(HOST)/fakequant.o
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDLIBS)

# llama.cpp's own pipeline: the "second opinion" for the reference (steps 2-3). Not in `make`: with
# upstream llama.cpp it builds and runs but its logits are wrong (the Engram table's type, above);
# it needs LLAMA_CPP=<a checkout of the PR's commit>, docs/llama-cpp-upstream.md.
$(BIN)/llama-logits: ref/llama_logits.cpp
	@mkdir -p $(BIN)
	$(CXX) $(CXXFLAGS) -o $@ $< $(LLAMA_LIB) $(LDLIBS)

clean:
	rm -rf bin bin-hip bin-asan
.PHONY: all product tests tools clean

-include $(wildcard $(BIN)/obj/*.d $(BIN)/obj/host/*.d $(BIN)/obj/hip/*.d)
