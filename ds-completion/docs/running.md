# Running the engine: which settings, the model in memory, every option

The commands to start with are in [QUICKSTART.md](../QUICKSTART.md); this page is the reference behind them. Today's speeds
and start times are the status in [README.md](../README.md). `$L` is the release's directory, `$M` the model's first GGUF
shard, `$F8` its dense weights in fp8 and `$D` the draft, as set in QUICKSTART's "Build and prepare".

## Which settings for which job

No setting of speed changes the output. `scripts/chat.sh` and `scripts/serve.sh` use the fastest ones (`scripts/fastest.sh`):

```bash
bin-hip/ds-completion -m $M --rt $F8 --placement placements/study30.txt --dspark $D --spec \
    --cache-loads 800 --cache-period 8 --cache-wait --prefill-load --split-head \
    -f prompt.txt --think --effort max -n 60000 --temp 1 --top-p 0.95
```

| job | settings |
|---|---|
| a server, a session, a long reply | all of them |
| one reply of fewer than about 3,000 tokens | without `--cache-loads 800 --cache-period 8 --cache-wait`: the cache's registration makes the start half a minute longer, up to five minutes when the page cache was filled badly (below) |
| the reply should start before the registration is done | without `--cache-wait`: until then generation runs at the static placement's speed, and a long prompt loads its experts more slowly |

Without `--placement` every routed expert runs on the CPU: a faster start and the slowest generation.

## The model in the page cache

The engine maps the model's files (474 GiB), so they must be in memory. After a reboot, or a job that pushed them out, read them first (2-4 min):

    cat $L/UD-Q8_K_XL/*.gguf > /dev/null

Otherwise the first run reads them from the disk as it goes, and each new text runs ~12% slower once, for its rows of the
Engram table (step 117; `--record` shows such a run as `read_bytes`).

How the files came into memory also decides how long every start with the cache registers the experts: 38 s after one
sequential read right after a boot, 75-95 s after a later one, up to 285 s when the engine's own page faults brought them in (step 199). To repair that:

    scripts/model_cache.py            # reads what is missing, and again the shards that would register slowly
    scripts/model_cache.py --status   # only says what is cached and how fast it would register

`scripts/check.py` runs it before the first check that needs the model.

## The model on huge pages instead

An option, as root once per boot: the files copied into the kernel's pool of 2 MiB pages (step 323). The registration then
always takes half a minute, its page tables 0.02-0.05 GB of a die instead of up to 0.6, and the kernel neither drops nor moves
the pages. Outputs and speed are the same.

    scripts/model_hugepages.py plan $M                      # prints the two sudo commands to paste: soon after a boot
    scripts/model_hugepages.py copy $M /dev/hugepages/ds    # 2.5 min; `verify`: every byte against the disk
    export DS_MODEL=/dev/hugepages/ds/$(basename $M)        # for every script; or -m for a command written out

For the 1017 release set `DS_RELEASE=1017` beside `DS_MODEL`: the draft and the fp8 file are found by the release.

**While the pool is there the disk's copy does not fit in memory beside it:** do not start the engine on that one and do not
`cat` it (once that stopped the GPUs for minutes). To give the pool back, reboot, or:

    scripts/model_hugepages.py remove /dev/hugepages/ds
    echo 0 | sudo tee /sys/kernel/mm/hugepages/hugepages-2048kB/nr_hugepages

## At every boot

An option: the boot itself sets the fans and the GPU clock and copies the model to huge pages.

    DESTDIR=/tmp/ds-boot scripts/boot/install.sh    # only writes the files there, to look first
    sudo scripts/boot/install.sh                    # installs; in effect from the next boot
    sudo scripts/boot/install.sh --remove

Its options (the fans' speed, the clock's level, the release, `--no-fans`, `--no-clock`, `--no-model`) and the files it writes are at the
script's head.

- `systemctl status ds-fans 'ds-gpu-clock@*' ds-model-hugepages` shows each part's result.
- The copy takes the first minutes after a boot. Start the engine once `systemctl is-active ds-model-hugepages` says `active`.
- `DS_MODEL` is still set by whoever starts the engine. Do not set it for the whole machine: with another
  `DS_RELEASE` it would pair that release's other files with this release's model.
- The pool is taken at every boot, whether the model is used or not.

## Options

`-m FILE` (the model's first shard) and `--rt FILE` (its dense weights in fp8) are always needed.

**The prompt.** One of `-p`, `-f`, `-i` or `--requests`:

| | |
|---|---|
| `-p "text"`, `-f FILE` | the prompt, inline or from a file as is. Alone it is the model's own text after BOS, special tokens written out where it has them |
| `--chat` | the prompt is a user's turn, answered without reasoning |
| `--think` | the same, with reasoning. In both, a special token's spelling in the text, as `</think>`, is only text |
| `--effort N` | with `--think`: how much reasoning, 1-100, or `low` / `high` / `max` (50 / 75 / 100). Default 75; the model card's benchmarks use 100 |
| `--think-show all\|line\|none` | with `--think`: the reasoning on stdout before the answer (default), as one moving line on stderr, or hidden |
| `-i`, `--interactive` | with `--chat` or `--think`: a session, one line per turn on one context; an empty line ends it. `-p` is then the first turn, if given, and `-n` is per reply. Earlier turns' reasoning is dropped from the context, as the reference does |
| `--requests` | requests on stdin, replies as lines on stdout, for a server's front: [requests.md](requests.md), [server.md](server.md) |

**The reply:**

| | |
|---|---|
| `-n N` | the most new tokens, the reasoning included. Default 128: give more with `--think` |
| `--temp T`, `--top-p P`, `--seed S` | sample the next token; the default, `--temp 0`, takes the most likely one. The model card's settings: `--temp 1 --top-p 0.95`. One seed gives one output, whatever the settings of speed |
| `--max-ctx N` | the context's size, prompt and reply. Default 65,536, at most 1,048,576; ~6.4 KB of GPU 0 a position |

**GPUs and experts:**

| | |
|---|---|
| `--placement FILE` | routed experts on the GPUs: the file's first ones that fit |
| `--split-head` | the output head split over the GPUs, in place of the whole matrix on GPU 0: generation 3.8% faster (step 377). Needs `--placement` |
| `--reserve-gb G` | GPU memory (10^9 bytes) left free on each GPU; experts of 18.8 MB take the rest. Default 0.75: the page tables of the registered experts come out of it. Less gains nothing (step 379); more leaves room for another program, or shows what a smaller card would do (9.34: 24 GiB) |
| `--gpu D` | the GPU that does the dense work. Default 0 |
| `--moe-dies 0,1,2,3` | the GPUs that hold experts. Default all four |
| `-t N` | CPU threads. The default, 16, is one per core; 32 starves the host thread and is much slower |

**The adaptive expert cache** ([experts.md](experts.md)), which keeps the experts the text uses on the GPUs:

| | |
|---|---|
| `--cache-loads R` | on, with up to R loads per second. 800 is the fastest measured (step 383). Default 0: the placement stays as it is |
| `--cache-period N` | tokens between two rebalances. Default 16; **give 8**, the fastest measured |
| `--cache-window N`, `--cache-min N` | the tokens over which uses are counted, and the least uses of a newcomer. Defaults 256 and 2 |
| `--cache-wait` | the first prompt waits until the experts' memory is registered with the GPUs; the cache loads nothing before that |

**Speculative decoding** (the same output, faster; most on code and math):

| | |
|---|---|
| `--dspark FILE` | the draft model, 8.0 GB of GPU 0. Alone: its guesses are measured and not used |
| `--dspark-keep FILE` | load only the listed draft experts (file: `layer expert_id` lines, `#` comments). Requires `--placement`. Absent: all 384 experts, as before. Frees GPU memory proportional to the pruned count (18.8 MB per expert) |
| `--spec` | on. How many guesses a step verifies is chosen by the draft's confidence |
| `--spec-n N` | that number fixed |
| `--spec-log FILE` | a line per step |

**The prompt's path** ([prefill.md](prefill.md); the same output on each):

| | |
|---|---|
| (default) | in chunks of 512 tokens through all layers, with the experts where they are |
| `--prefill-load` | layer by layer, each layer's experts loaded onto the GPUs before it runs: several times faster for a long prompt. A stopped prompt keeps nothing |
| `--prefill-load-min N` | with it: shorter prompts run in chunks, as the loads take the same time whatever the length. Default 700 |
| `--prefill-layers` | layer by layer without the loads: 1-3% slower than chunks, for checks |
| `--prefill-chunk N` | tokens per chunk. 512 is the default and the most |

**Looking at a run:**

| | |
|---|---|
| `--profile` | where each step's time goes; 5-6% slower |
| `--trace FILE` | a trace for ui.perfetto.dev; 8-10% slower. `scripts/trace_critpath.py` reads a generation step from it, `scripts/trace_prefill.py` a prompt |
| `--record FILE` | the run as one JSON object: options, hashes, counters, times ([record.md](record.md)). One prompt only, not with `-i`. `--record-label key=value,...` names it. `scripts/run_matrix.py` makes many, `scripts/records.py` reads them |
| `--token-log FILE` | per token a hash of its logits and how near the choice was to another token; `tests/token_diff.py LOG LOG` finds where two runs first differ. It holds the reply's token ids: as private as the reply |
| `--no-token-record` | without these hashes and the line `# logits: ...` after each reply |
| `--log-experts FILE` | every load and move of an expert, a line each; `scripts/expert_moves.py FILE` makes a page of it |
| `--log-routing FILE` | the router's choices per token and layer |

For the time of each kernel: AMD's `rocprofv3` in front of the command ([rocprof.md](rocprof.md)).

`--canon` is accepted and does nothing: older commands have it. The environment's `DS_*` variables, most of them for checks: [switches.md](switches.md).
