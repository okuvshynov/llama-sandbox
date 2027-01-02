# ds-completion quickstart

DeepSeek-V4.1-Flash text completion on one Mac Pro 2019 (4x Vega II, 755 GB RAM): what it
needs, how to build it, how to check it, and the commands to run it. Two releases of the model
run, 1214 (the default) and 1017, with the same commands: what differs between them is in
"The two releases" below, and every command here names the release once, as `R`. What it does and how fast:
the status in [README.md](README.md). Every option and which settings suit which job:
[docs/running.md](docs/running.md).

Words used below: a **die** is one of the four GPU chips (two per Vega II Duo card). **sclk** is
the GPU clock level, 0-8. A **placement** is a file ranking the routed experts by use; the top
ones that fit are put on the GPUs at startup (`placements/study30.txt`, from a 30-prompt study).
The **held-out prompts** are the 8 prompts of `results/spec-heldout/prompts.txt`, none of them used for
the placement. The output does not depend on where an expert runs. **Step N** (or "README step N") is a section
of the lab notebook, [docs/steps.md](docs/steps.md): the evidence behind a statement, not needed to run the engine.

## What it needs

- **System:** Ubuntu 22.04 with the T2 kernel (`6.10.5-1-t2-jammy` here, from
  [t2linux](https://wiki.t2linux.org/); the packages:
  [T2-Debian-and-Ubuntu-Kernel](https://github.com/t2linux/T2-Debian-and-Ubuntu-Kernel)), booted with
  `pcie_ports=native intel_iommu=on iommu=pt pm_async=off pci=realloc pci-stub.ids=106b:2005`;
  ROCm 6.3.4 in `/opt/rocm-6.3.4` (AMD's packages: [repo.radeon.com/rocm/apt/6.3.4](https://repo.radeon.com/rocm/apt/6.3.4/)); the compilers g++ 11.4.0 and ROCm's hipcc (AMD clang 18); the user in the `video` and `render` groups. (The cards' XGMI
  bridges are not needed: the runtime never copies between dies directly.)
- **The GPU clock level** is set outside the program, as root, and again after a reboot; it
  changes the speed only, never the output. The numbers below are at sclk 6 unless marked:
  ```bash
  for c in /sys/class/drm/card[0-3]/device; do
    echo manual | sudo tee $c/power_dpm_force_performance_level
    echo 6 | sudo tee $c/pp_dpm_sclk          # level 0..8; at 8 all dies can fall to 1000 MHz and stay there (step 421)
  done
  cat /sys/class/drm/card0/device/pp_dpm_sclk   # the line with * is the level in use
  ```
  Set it right after a boot, before any GPU program runs (`scripts/set_vega_freq.sh` is this
  loop): once, set after a program had run, the level was in effect but the starred line read 1
  whenever the GPUs idled, and the records labelled the runs wrongly (README steps 178-179).
  What else a boot needs, by hand or by itself: "Run" below.
- **Model files** of a release `R` (1214 or 1017: [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)), in `~/llms/DeepSeek-V4.1-Flash-$R/`, a directory per release; 488 GiB = 524 GB each, run from the page cache, so the RAM must hold them (one release at a time: two do not fit):
  - `UD-Q8_K_XL/DeepSeek-V4.1-Flash-$R-UD-Q8_K_XL-0000{1..9}-of-00009.gguf` (474 GiB = 508 GB; Unsloth's
    [DeepSeek-V4.1-Flash-1214-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) or
    [DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF),
    the directory `UD-Q8_K_XL`);
  - `dspark/dspark-DeepSeek-V4.1-Flash-$R-BF16.gguf` (8.5 GB): the DSpark draft for `--spec`
    (the same repository, its directory `dspark`);
  - `ds-$R-fp8/dense-fp8.gguf` (6.8 GB): made from the model by `bin/fp8pack` (below).

  Copies of files this size have come out silently corrupted on this hardware before, so check
  them: `cd ~/llms/DeepSeek-V4.1-Flash-$R && grep -v '^#' ~/projects/llama-sandbox/checksums/DS-V4.1-Flash-$R.sha256 | sha256sum -c`
  (paths relative to the model directory; the line of `dense-fp8.gguf` fails until you have made it, below). After a copy, check
  again after a reboot: a check right after it may only read the page cache.
- **The model's chat format**, for the server and its test only (a single prompt and `-i` do
  not need it): `~/llms/DeepSeek-V4.1-Flash-$R/official/encoding/encoding.py`, which is not in
  the GGUF files. It is the directory `encoding` of the release's repository on Hugging Face
  ([1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/main/encoding),
  [1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/main/encoding)); a few
  small files, no weights. Each release has its own. Another place: `--encoding PATH`.
- **A Python environment** for the checks, in `~/venvs/ds-ref` (Python 3.10; torch on the CPU,
  numpy and what the official reference imports: `ref/requirements.txt`, 1 GB installed).
  `scripts/check.py` needs it from `unit` on (one check compares the selection kernels with
  torch's); running the engine, `scripts/chat.sh` and the server do not: they use the
  system's `python3` and its standard library only.
- **[llama.cpp](https://github.com/ggml-org/llama.cpp)**, upstream (its `master` branch), pinned to one commit:
  [`59b716523`](https://github.com/ggml-org/llama.cpp/commit/59b716523) (2026-12-03),
  the one the checks were last run with (step 270). Used for ggml, GGUF reading and the
  tokenizer, as static libraries in `~/projects/llama.cpp/build/` (`make LLAMA_CPP=<dir>` for another
  place; the Python reference reads the same variable from the environment). No fork and no
  pull request is needed. Do not run upstream's *own* programs (`llama-cli`) on these GGUF files:
  they take the Engram table's type for another one and refuse the files (versions before 2026-11-27 generate garbage without an error); we
  decode that table ourselves (step 168, [docs/llama-cpp-upstream.md](docs/llama-cpp-upstream.md)).

## Build and prepare (once)

```bash
# llama.cpp: upstream master at the commit this was tested with (step 270)
git clone https://github.com/ggml-org/llama.cpp ~/projects/llama.cpp
cd ~/projects/llama.cpp
git checkout 59b716523
cmake -B build -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 32

cd ~/projects/llama-sandbox/ds-completion
make && make HIP=1                     # -> bin/ (CPU: fp8pack, tests) and bin-hip/ (GPU: ds-completion); LLAMA_CPP=<dir> for a llama.cpp checkout elsewhere
R=1214                                 # the release: 1214 or 1017. The commands below use it through these three:
L=~/llms/DeepSeek-V4.1-Flash-$R
M=$L/UD-Q8_K_XL/DeepSeek-V4.1-Flash-$R-UD-Q8_K_XL-00001-of-00009.gguf      # the model (its first file)
F8=$L/ds-$R-fp8/dense-fp8.gguf                                             # its dense weights in fp8
D=$L/dspark/dspark-DeepSeek-V4.1-Flash-$R-BF16.gguf                        # the draft
mkdir -p $L/ds-$R-fp8 && bin/fp8pack -m $M -o $F8                          # lossless fp8 repack, 6.8 GB, ~20 s; once per release

# the checks' Python environment (not needed to run the engine)
python3 -m venv ~/venvs/ds-ref
~/venvs/ds-ref/bin/pip install -r ref/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

The scripts (`scripts/chat.sh`, `scripts/serve.sh`, `scripts/check.py`) find the same files by
themselves: the default release, or the one in the environment, `DS_RELEASE=1017 scripts/chat.sh`.

`make` builds every program: the tests and the benchmarks too. To serve or to chat, the product
alone is enough: `make HIP=1 product && bin-hip/fp8pack -m $M -o $F8`
(`ds-completion` and `fp8pack`; `make tests` and `make tools` are the other two groups, README
"The product and the tools around it").

`dense-fp8.gguf` comes out byte for byte the same on every build (its checksum is in the manifest),
so it doubles as a check of the build and the model files.

## Check

    scripts/check.py default   # 6-9 min: builds; the checks without the model; logits against stored hashes;
                               # the product's outputs (held-out prompts, sampling, a second turn, a session) against stored ids
    scripts/check.py unit      # only the part without the model, 10 s
    scripts/check.py speed     # 16-30 min: tokens per second against the stored baselines (generation on the held-out
                               # prompts, the prompt on three long ones to 30,504 tokens); adds the run to results/speed/history.tsv
    scripts/check.py session   # ~35 min: a real session to 257,000 tokens of context; needs a private file (docs/testing.md)
    scripts/check.py complete  # 1-2.5 h: default, long context, sessions, sampling, the request test, speed

The checks are of the default release, 1214: the stored outputs they compare with are its own
("The two releases").

`unit` after a change of documents or scripts, `default` after every change of the engine: it ends with "all checks passed" or names what failed and what
to run next. `speed` for a change about speed; `complete` when you want everything checked: no change requires it. Each run is a
fixed list: there is nothing to choose. What each check is: [docs/testing.md](docs/testing.md).

## Run

**After every boot**, one of two ways:

- *By hand:* `scripts/fans_full.sh` and `scripts/set_vega_freq.sh` (both use sudo) before any GPU
  program, then `cat $L/UD-Q8_K_XL/*.gguf > /dev/null` (2-4 min): it reads the model into memory, and the
  engine then starts several times faster than when it reads the files itself. A boot leaves the
  fans on automatic; at half speed a prompt of more than a minute took GPU 0 to 95 C (limit 100;
  steps 295-296).
- *By the boot itself*, after `sudo scripts/boot/install.sh` was run once: the fans, the clock and the model on huge
  pages. Then every shell that starts the engine needs the copy's name, as the one on the disk no longer fits in
  memory beside it. Once `systemctl is-active ds-model-hugepages` says `active`:
  `export DS_MODEL=/dev/hugepages/ds/$(basename $M)`. Details, and how to leave a part out:
  [docs/running.md](docs/running.md), "At every boot".

From this directory (the placement path is relative). Two scripts start the fastest settings
(`scripts/fastest.sh` has them):

    scripts/chat.sh [--think [--effort max]]     # an interactive session, one line per turn
    scripts/serve.sh                             # the HTTP server, below
    DS_RELEASE=1017 scripts/serve.sh             # the same for the other release

One prompt, with the same settings (speculative decoding, the adaptive expert cache, the
prompt's experts loaded onto the GPUs, the output head split over them):

```bash
bin-hip/ds-completion -m $M --rt $F8 \
    --placement placements/study30.txt \
    --dspark $D --spec \
    --cache-loads 800 --cache-period 8 --cache-wait --prefill-load --split-head \
    -f prompt.txt --think --effort max -n 60000 --temp 1 --top-p 0.95
```

Without `--temp` a single prompt and `scripts/chat.sh` take the most likely token each time, which can fall into a
loop on long reasoning ("Limits"); the server samples with these two values by default.

`--chat` in place of `--think` for an answer without reasoning; `-p "text"` for a prompt on the
command line. The cache makes the start about 37 s longer (minutes, if the model was not read into memory first), which pays
off from a reply of about 4,000 tokens; for a single short run leave out `--cache-loads 800 --cache-period 8 --cache-wait`. The other options, what each costs, and keeping
the model in memory (the page cache, or huge pages): [docs/running.md](docs/running.md).

## A server

`server/ds_server.py` (Python 3, standard library only) starts the engine with `--requests`
and serves the Anthropic Messages API. Everything after `--` is the engine's command:

```bash
cd ~/projects/llama-sandbox/ds-completion
DS_RELEASE=$R python3 server/ds_server.py --port 8080 -- \
    bin-hip/ds-completion -m $M --rt $F8 \
    --placement placements/study30.txt \
    --dspark $D --spec \
    --cache-loads 800 --cache-period 8 --cache-wait --prefill-load --split-head --max-ctx 262144 --requests
```

`DS_RELEASE` gives the server the release's `encoding.py` and the model's name in replies
(`--encoding`, `--model-name` to say them outright). `scripts/serve.sh` is this command with every log kept in a new directory under
`~/ds-serve-logs/` per start. It prints `listening 8080` when the model
is loaded (under a minute if the model is in memory as "Run" says, up to five if not: "The start" in README's status). A client: the Anthropic SDK with `base_url="http://127.0.0.1:8080"` and
any API key, or the [pi](https://github.com/earendil-works/pi) coding harness
([docs/pi.md](docs/pi.md)). One request at a time; no authentication, so a private network
only. What it reads of a request, what it refuses, the logs and the metrics:
[docs/server.md](docs/server.md).

## The two releases

DeepSeek-V4.1-Flash-1214 and -1017 are one architecture with different weights, and the
engine runs both unchanged (step 334). The commands are the same; the release is `R` above
for a command written out and `DS_RELEASE` for a script (1214 when it is not set).

| | 1214 (the default) | 1017 |
|---|---|---|
| the files | `~/llms/DeepSeek-V4.1-Flash-1214/` | `~/llms/DeepSeek-V4.1-Flash-1017/`: the same names with 1017, the same sizes |
| their checksums | `checksums/DS-V4.1-Flash-1214.sha256` | `checksums/DS-V4.1-Flash-1017.sha256` |
| a script | `scripts/serve.sh` | `DS_RELEASE=1017 scripts/serve.sh` |
| the server: a special token's spelling (`</think>`, `<｜User｜>`) in a system prompt, a user's text or a tool's result | text: the release's `encoding.py` marks the template's own tokens (step 339) | that token: the release's `encoding.py` marks nothing, and its own code reads a prompt so |
| the same in `scripts/chat.sh` and `--chat` / `--think` | text | text (step 340) |
| the model's name in the server's replies | `deepseek-v4.1-flash-1214` | `deepseek-v4.1-flash-1017` |
| `scripts/check.py` | passes: the stored outputs and the speed baselines are this release's (steps 335, 336) | `unit` passes; the checks with the model fail on every stored reply, as the weights are others. Its stored outputs of before are in `results/` (`results/record/reference/`, `results/sampler/`, `results/chat/`) |
| the speed | the status in `README.md` | 3% less on the mean of the held-out prompts, single prompts from 16% more to 15% less (step 336) |
| the placement | `placements/study30.txt` | the same file: the routing barely differs (step 337) |

Only one release is in memory at a time: the first run of the other reads its 508 GB from
the disk (2-4 min with `cat` first, `docs/running.md`) and pushes the first out of the page
cache.

## Limits

- `-i` sessions: one line per turn, no system prompt, no tool calls.
- Context: 65,536 tokens by default (prompt + generation), up to the model's
  1,048,576 with `--max-ctx N` (~6.4 KB of GPU 0 memory per position). A 30k-token prompt takes
  about 50 s with `--prefill-load` (its speed: the status in README.md) and about 7.5 min in chunks.
- The dense part runs on one GPU (die 0), but for the output head (`--split-head`) and a long prompt's shared expert
  (`--prefill-load`), which all four share. The others hold experts, with `--placement`.
- At exit the process sometimes aborts (signal 6, exit code 134) inside the GPU runtime's
  shutdown, after `main` has returned: the output and the timing lines are complete by then
  (README steps 93 and 96; unexplained; seen again once in 16 runs in step 175).
- Greedy decoding (the default) can fall into a repetition loop on long reasoning (README
  step 48: a proof prompt repeats one line after ~800 tokens; the model's behaviour, not a
  bug). Sampling (`--temp 1 --top-p 0.95`, the model card's settings) is the way around it.
- The server: one request at a time, no forced tool use, no images, one context and one saved
  point kept between requests, tool calls streamed only when complete, the Anthropic API only.
- Nothing that fills memory beside the engine: when free memory runs out and the kernel moves
  or drops pages of the model, every GPU stops until they are mapped again (two stops of 56 and
  51 s in step 322; nothing while memory is free). `cat /sys/class/kfd/kfd/proc/<pid>/stats_*/evicted_ms`
  shows afterwards how long.

More: [docs/start-here.md](docs/start-here.md) (how a token is computed, and what to read next), [docs/timing.md](docs/timing.md) (where the time goes), [the issues](https://github.com/okuvshynov/llama-sandbox/issues)
(what is open), [docs/steps.md](docs/steps.md) (every measurement, step by step).
