# llama.cpp: what we take from it, and the one tensor it reads differently

ds-completion builds against upstream llama.cpp, pinned to a commit that [QUICKSTART.md](../QUICKSTART.md) names. Upstream's *own*
programs cannot run our GGUF files: one tensor in them, the Engram table, has a type that upstream reads as another format. We decode that table
ourselves.

## What ds-completion takes from llama.cpp

- **The tokenizer:** the model file opened with `vocab_only`, `llama_tokenize`, `llama_token_to_piece` and the tokens' attributes (`src/prompt_tokens.cpp`,
  `apps/ds_completion.cpp`).
- **GGUF reading and ggml's tensor metadata** (`src/model.cpp`, `src/dspark.cpp`): every tensor's type, shape, data pointer (the mmap) and row
  strides.
- **For the Python reference**, the checkout's `gguf-py` (`ref/weights.py`).
- ggml's CPU operations only as the baseline of one benchmark (`tools/bench_cpu_moe.cpp`).

The GPU runtime and the CPU's expert kernels are our own code and read raw bytes; no ggml graph is built.

## The Engram table

`per_layer_token_embd.weight`: 256 x 768,022,850 values, the whole of the eighth file, 189 GiB. It is the only tensor with ggml type 43, in both
releases' files.

| | what type 43 is | bytes for 32 values | the table |
|---|---|---|---|
| our files (Unsloth's UD-Q8_K_XL) | MXFP8: one e8m0 scale, then 32 e4m3 codes | 33 | 202,758,032,400 bytes |
| upstream ggml | `F8_E4M3`: plain fp8, its scales in a second tensor (`.scale`) | 32 | 196,613,849,600 bytes |

The files were made with the llama.cpp pull request that first added this model ([#30817](https://github.com/ggml-org/llama.cpp/pull/30817), closed without being merged).
Upstream merged its own support, without MXFP8, and gave the number 43 to plain fp8.

**What we do** (`src/model.h`, `src/model.cpp`; step 168): `mxfp8_to_float` decodes a row, value = e4m3(code) x 2^(scale - 127), exact in fp32. Nothing reads the
table through ggml, whose sizes and strides for it are wrong. The loader checks that the tensor's place in its file holds 33 bytes per 32 values and
refuses the file otherwise, since the number 43 alone does not say which format it is. `ref/weights.py` reads the table by its layout too.

**What upstream's programs do** with these files (`llama-cli`, `llama-completion`, `llama-server`): at our commit they refuse them, "tensor
'per_layer_token_embd.weight' of type f8_e4m3 requires a weight scale" (`results/dist/upstream-refuses.txt`). Versions before upstream's fp8 scales (`a38695013`, 2026-11-27) loaded them
without an error and generated garbage (step 95).

## llama.cpp's own logits

`bin/llama-logits` (`ref/llama_logits.cpp`) gives llama.cpp's logits for a sequence of tokens, a second opinion on the reference (steps 2-3). It needs
the pull request's commit, which GitHub still serves by its hash. In a checkout beside the pinned one:

```bash
git clone https://github.com/ggml-org/llama.cpp ~/projects/llama.cpp-pr
cd ~/projects/llama.cpp-pr
git fetch origin b72050d03ae14bb3cb5138ecefab3f3f65157d31 && git checkout FETCH_HEAD
cmake -B build -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release && cmake --build build -j 32
cd ~/projects/llama-sandbox/ds-completion
make bin/llama-logits LLAMA_CPP=~/projects/llama.cpp-pr
```

It was used with release 1017's files; with 1214's it has not been tried.

## Moving the pin

There is no need to follow upstream. When there is a reason to: build llama.cpp with QUICKSTART's two `cmake` lines, then here `make clean && make all && make HIP=1 all`,
`bin/fp8pack` to another file (its bytes must be those of `dense-fp8.gguf`), `scripts/check.py default` and `speed`. Then the commit in QUICKSTART. Step 270
is the last move.

## If upstream is to read this model

- **Upstream's own conversion** stores the table as BF16, exact: 366 GiB for it and about 651 for the model, against 189 and 473 now. Our row fetch would have
  to read BF16. It would give upstream's programs as an independent reference again, and the engine nothing (step 271).
- **MXFP8 in upstream** is asked for in [issue 31385](https://github.com/ggml-org/llama.cpp/issues/31385); two pull requests are open (2026-12-30).
  [33316](https://github.com/ggml-org/llama.cpp/pull/33316) puts 33 bytes per 32 values into one tensor, as our files do. [26157](https://github.com/ggml-org/llama.cpp/pull/26157) has another one, blocks of
  256 values with the scales behind the codes. Whichever is merged, what counts for these files is the type's number and this layout.

How we came here: steps 95 (upstream tried, the pull request kept), 163 and 168 (our own decoder), 175 and 176 (upstream only), 270 and 271.
