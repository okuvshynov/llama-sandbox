# Running the engine: which settings, every option, the model in memory

The commands to start with are in [QUICKSTART.md](../QUICKSTART.md); this page is the
reference behind them. Today's speeds and start times are in the status of
[README.md](../README.md) and not repeated here; a number on this page is one side of a
comparison, at sclk 6 (the GPU clock level). `$R` is the release (1214 or 1017), `$L` its directory, `$M` the model's first GGUF shard, `$F8` its
dense weights in fp8 and `$D` the draft, as set in QUICKSTART's "Build and prepare"; what
differs between the two releases is in its "The two releases".

## Which settings for which job

**Long generation** (reasoning, long answers): speculative decoding + the adaptive expert cache.
The fastest setting; a long reasoning run gains most. The
cache first registers the experts' memory with the GPUs (half a minute to five
from the page cache, half a minute from huge pages: both below), so it pays off from a reply of about 3,000 tokens with half a minute of registration, later with more:

```bash
cd ~/projects/llama-sandbox/ds-completion
bin-hip/ds-completion -m $M --rt $F8 \
    --placement placements/study30.txt \
    --dspark $D --spec \
    --cache-loads 800 --cache-period 8 --cache-wait --prefill-load --split-head \
    -f prompt.txt --think --effort max -n 60000 --temp 1 --top-p 0.95
```

`--cache-wait` holds the first prompt until the registration is done. Without it the reply starts sooner, at the
static placement's speed, and a long prompt loads its experts more slowly.

**Short runs and long prompts with short answers:** without the cache (it would not start
loading before the run ends). A prompt of 700 tokens or more: with
`--prefill-load`. Speculative decoding gives the
same bytes as plain decoding, faster (most on code and math, least on Chinese/Japanese):

```bash
bin-hip/ds-completion -m $M --rt $F8 \
    --placement placements/study30.txt \
    --dspark $D --spec \
    -p "Write a haiku about memory bandwidth." --chat -n 64
```

Without `--dspark ... --spec`: plain generation, and 8.0 GB more GPU 0 memory for experts.
Without `--placement` every routed expert runs on the CPU (a faster start, and the slowest
generation). A higher GPU clock helps both: held-out with the cache 36.8 / 41.1 / 42.1 t/s at
sclk 2 / 6 / 8 when last swept (step 90); the clock is set outside the program (sudo).

After a memory-heavy job (anything that pushed the 474 GiB model out of the page cache), the
first run reads it back from disk; `cat $L/UD-Q8_K_XL/*.gguf > /dev/null` first (2-4 min)
keeps that out of a timed run. It also decides how long every start with the cache registers the
expert tensors: 75 s when the files came into the cache by this sequential read, up to 285 s when
the engine's own page faults brought them in (README step 199; then drop them first, a `cat` of
cached files moves nothing:
`python3 -c "import os,sys; [os.posix_fadvise(os.open(f,0),0,0,os.POSIX_FADV_DONTNEED) for f in sys.argv[1:]]" $L/UD-Q8_K_XL/*.gguf`).
`scripts/model_cache.py` does both (README step 204): it reads what is not cached, measures in a
few seconds how fast the expert tensors would register (`--status`: only that), and reads again
a shard that registers below 2 GB/s; `scripts/check.py` runs it first. A read right after a boot
gives the fastest registration (38 s); a second read gives 75-95 s. After a reboot too: until the engram table is cached, each new
text reads its rows from disk and runs ~12% slower once (README step 117; `--record` shows it
as `read_bytes`).

**The model on huge pages instead** (step 323; an option, root once per boot). The nine shards
copied into the kernel's pool of 2 MiB pages: the registration takes half a minute whatever happened
before (the times: README's status), the page tables 0.02-0.05 GB of a die instead of 0.6, and
the kernel neither drops nor moves those pages. Outputs and speed are the same.

    scripts/model_hugepages.py plan $M     # prints the two sudo commands to paste: soon after a boot
    scripts/model_hugepages.py copy $M /dev/hugepages/ds    # 2.5 min; `verify`: every byte against the disk
    export DS_MODEL=/dev/hugepages/ds/$(basename $M)    # check.py, serve.sh, chat.sh, run_matrix.py; or -m
                                                         # (for the 1017 release with DS_RELEASE=1017 beside it: the other two files are found by the release)

The pool takes 473.5 of the 755 GiB until `scripts/model_hugepages.py remove /dev/hugepages/ds`
and `echo 0 | sudo tee /sys/kernel/mm/hugepages/hugepages-2048kB/nr_hugepages`, or a reboot. While it is there the disk's copy does not fit
in the page cache: do not start the engine on it and do not `cat` it (a check that did so by
mistake stopped the GPUs for minutes).

**At every boot, by the boot itself** (an option; `scripts/boot`). The fans, the GPU clock and
the model on huge pages without a command typed after a reboot:

    DESTDIR=/tmp/ds-boot scripts/boot/install.sh    # only writes the files there, to look first
    sudo scripts/boot/install.sh                    # installs; in effect from the next boot
    sudo scripts/boot/install.sh --remove

`--fans P` (a percentage, 100 unless given), `--sclk L` (6), `--release R` or `--model FILE`, `--user U` (who owns the copy and runs it; who called sudo unless given),
and `--no-fans`, `--no-clock`, `--no-model` for a part left out. What it installs:

| | how | where its values are |
|---|---|---|
| the fans | `ds-fans.service`, as root | `FANS` in `/etc/default/ds-boot` |
| the GPU clock | a udev rule starts `ds-gpu-clock@cardN.service` for every card of the amdgpu driver when the card appears, so before any GPU program | `SCLK` in `/etc/default/ds-boot` |
| the pool | `/etc/sysctl.d/90-ds-hugepages.conf`: `vm.nr_hugepages`, the model's pages, set in the first seconds, while the memory is contiguous | that file |
| the copy | `ds-model-hugepages.service`, as the user, once the model's disk is mounted: `model_hugepages.py copy` to `/dev/hugepages/ds` | the unit |

`systemctl status ds-fans 'ds-gpu-clock@*' ds-model-hugepages` shows each one's result. The
copy runs in the first minutes after a boot: `systemctl is-active ds-model-hugepages` says
`active` when it is there, and the engine is started after that. `DS_MODEL` is still set by
whoever starts the engine, and not for the whole machine: with another `DS_RELEASE` it would
give that release's other two files this release's model. The pool is taken at every boot
whether the model is used or not; `--no-model` installs the rest. `tests/boot_test.py` checks
the scripts and the installer; that the units start at a boot is seen on the machine.

## Options

Options:

- `-m FILE`: the model's first GGUF shard. `--rt FILE`: the GPU runtime, with the fp8 file.
- `-p "text"` or `-f prompt.txt`: the prompt, inline or from a file (as is).
- `--chat`: one user turn, no thinking.
  With `--chat` or `--think` the prompt (`-p`, or a line of `-i`) is a user's text inside the model's
  template, and it is text whatever it spells: `</think>` or `<｜User｜>` in it are those characters, not the
  control tokens (step 340). A raw prompt (`-p` or `-f` without them) is the model's own text, special tokens
  written out where it has them.
- `-i` / `--interactive` (with `--chat` or `--think`): an interactive session, one user line per turn on
  one context; `-p` is then optional (the first turn), `-n` is per reply (reasoning included). An
  empty line ends it. With `--think`, earlier turns' reasoning is dropped from the context, as the
  reference does. `scripts/chat.sh [--think [--effort max]]` runs it with the fast configuration
  and `-n 30000` (README steps 108, 109).
- `--think`: with thinking. `--effort N`: its reasoning effort, 1-100 (default 75), or `low` /
  `high` / `max` (50 / 75 / 100), as the official encoding; the model card's benchmarks use 100.
- `--think-show all|line|none` (with `--think`): where the reasoning goes. `all` (default): on stdout,
  before the answer. `line`: one moving line on stderr (a token count and its last characters),
  erased when the answer starts; stdout has the answer alone. `none`: hidden. `scripts/chat.sh`
  uses `line`. README step 147.
- `--temp T [--top-p P] [--seed S]`: sample the next token instead of taking the most likely
  one (the default, `--temp 0`). The model card's settings are `--temp 1 --top-p 0.95`. One seed
  gives one output, whatever the placement and with or without `--spec`. README steps 148-151.
- neither: the prompt is raw text after BOS.
- `--requests` (in place of a prompt): prompts from stdin, one after another; a request goes on from the context the engine
  kept when its prompt starts with it, and from an empty one otherwise; the reply's tokens as lines on stdout. For a server's front. The
  protocol: `docs/requests.md`. README steps 152, 158.
  `python3 server/ds_server.py [--port 8080] -- <this command with --requests>` puts an HTTP server
  with the Anthropic Messages API in front of it (`docs/server.md`, README step 153).
- `-n N`: max new tokens, the reasoning included (default 128: give more with `--think`).
- `--max-ctx N`: the context's size (default 65,536; QUICKSTART.md, "Limits").
- `--prefill-chunk N`: prompt tokens per forward (default and most 512, the fastest for
  long prompts). The output does not depend on it.
- `--prefill-layers`: the prompt layer by layer (every token through layer L before layer L + 1) instead of chunk by
  chunk; the same outputs, 1-3% slower, and a stopped prompt keeps nothing (README
  step 215: the order a later layout of the prompt needs; not a gain by itself). `DS_PREFILL_LAYERS=1` in the
  environment does the same, for running the checks on this path.
- `--prefill-load`: `--prefill-layers`, and each layer's experts that no GPU holds are loaded before the layer runs
  (README step 216), and the experts of GPU 0, which does the dense work, onto the other GPUs (step 219): no CPU
  experts in the prompt. With `--cache-loads` too (steps 230-231): the cache lends the slots and swaps between the
  layers, and generation then starts 2-5% slower than after a prompt chunk by chunk. A layer above the last source of compressed KV (layer 20) runs the prompt's last tokens only, the same bytes (step 347), and layer 20 itself only its compressor for the tokens before its last ones (step 362); the last layer runs no expert for the tokens before the prompt's last, with or without the loads (step 393; `DS_PREFILL_ALL_LAYERS=1`: every token in every layer). Its speed: the status in README.md. 213 GB cross the bus whatever the prompt's length (11 s in step 232; since step 361 a whole prompt of 1,989 tokens takes under 10), so a
  prompt of fewer than 700 tokens runs chunk by chunk (step 232; `--prefill-load-min N` for another length, 0: every
  prompt loads). A stopped prompt on this path keeps nothing. `DS_PREFILL_LOAD=1` in the environment does the same
  without the least length, for running the checks on this path; `DS_PREFILL_HOME_EXPERTS=1` leaves
  GPU 0's experts on it (as in step 216).
- `-t`: CPU threads; the default 16 (one per physical core) is best. 32 leaves no
  CPU for the host thread and the HIP runtime and is much slower (README step 18).
- `--profile`: a per-step time breakdown, the CPU's misses per layer and what they cost (README
  step 50).
- `--trace FILE`: a Chrome trace of every step and every prompt chunk (open in ui.perfetto.dev; README steps 51,
  212; `scripts/trace_critpath.py` reads a verify step from it, `scripts/trace_prefill.py` a prompt chunk). A prompt has arrows between the
  blocks that depend on each other ([docs/prefill.md](prefill.md), "Looking at it").
  The prompt's last token runs alone, as a generated token does: the span `decode (the prompt's last token)`.
- Time per kernel on the device, HIP call counts, memory copies: AMD's `rocprofv3` in front of the
  command ([docs/rocprof.md](rocprof.md), README steps 140-141). It slows generation by 21-26%;
  with hardware counters (`--pmc`) to 4-7 t/s.
- `--gpu D`: the die for the runtime (default 0).
- `--placement FILE`: routed experts on GPUs, the file's top-ranked ones that fit (about 5 s with the model in memory).
- `--moe-dies 0,1,2,3`: the dies that hold experts (default all four).
- `--split-head`: the output head's rows split over GPU 0 and the other GPUs of `--moe-dies`, in place of the whole
  matrix (1.3 GB) on GPU 0; the same outputs, generation 3.8% faster. Off by default; `scripts/fastest.sh` has it. Needs `--placement` with another GPU than `--gpu`'s. GPU 0 then
  has room for ~52 experts more and each other GPU for ~18 fewer. README steps 375-377. `DS_SPLIT_HEAD=1` in the
  environment does the same, for running the checks on this path.
- `--reserve-gb G`: GPU memory (10^9 bytes) left free on each GPU; the experts take the rest, 18.8 MB each. Default 0.75, for the
  page tables of the registered expert tensors, which come out of it: up to 0.6 GB a GPU with the model in the page cache, by
  how it was filled, and 0.02-0.05 on huge pages. So less than 0.75 is for huge pages; the start prints what is really free
  once the registration is done ("GPU memory free after the registration"). More leaves room for another program, or shows what
  smaller cards would do: 9.34 is a card of 24 GiB. The outputs are the same. Too much is an error at the start: GPU 0 must hold
  the draft's 384 experts. README step 379.
- `--dspark FILE`: the DSpark draft GGUF (an 8.5 GB file, 8.0 GB on GPU 0). Alone: shadow mode, drafts are
  measured but not used.
- `--spec`: speculative decoding (needs `--dspark`); the number of guesses verified per step
  is chosen from the draft's confidence. `--spec-n N` fixes it; `--spec-log FILE` writes
  per-step data.
- `--canon`: does nothing; accepted because older commands have it. What it chose is how the experts are always
  computed since step 366 ([docs/numerics.md](numerics.md)): the output does not depend on where they run (any
  placement, any `--moe-dies`, with or without the draft, with or without the cache give the same bytes).
- `--cache-loads R`: the adaptive expert cache (README step 32): the GPUs keep the experts used
  most in the last 256 tokens, loading up to R experts per second in the background (800 with
  `--cache-period 8` is the fastest measured, README steps 50 and 383; 0 = the static placement). It starts loading once the model's expert memory is registered with the GPUs (in the
  background; "Which settings for which job" above);
  `--cache-wait` waits for that before the prompt. `--cache-period N` (16) and
  `--cache-window N` (256) set how often it rebalances and over how many tokens it counts;
  `--cache-min N` (2) the uses a newcomer needs (1 was ~0.7% slower, README step 59).

- `--log-routing FILE`: the router's choices per token and layer (the routing studies).
- `--log-experts FILE`: every load and table change of the routed experts, a text line each
  (`src/expert_log.h` has the events): what the placement put where, a prompt's loads, the
  cache's swaps, the refill. `scripts/expert_moves.py FILE` makes a page of it: the loads per
  second by kind and each die's slots at any moment of the run. About 70,000 lines for a long
  prompt and 200 tokens.
- The token record, on by default: for every token of a reply a hash of the logits it was chosen from and how near the choice was to another
  token (`apps/token_record.h`). Each reply ends with a line on stderr, `# logits: 1417 tokens' hashes, together ...; the nearest choice: ...`.
  `--token-log FILE`: a line per token too; `scripts/serve.sh` and `tests/session_check.py` ask for it. `--no-token-record`: none of
  it (`TOKEN_RECORD=0 scripts/serve.sh`). The logits of a position have the same bits on every run, so `tests/token_diff.py LOG LOG`
  finds the first position where two runs of a request differ, also when the token did not. The file has the reply's token ids: as private as the reply.
- `--record FILE`: the run as one JSON object: a few of its options, the prompt's token count and
  hash, the GPU clock setting (each card's level, or `"auto"`), the bytes read from storage during
  the load, the prompt and the generation (0: nothing waited for the disk), with `--spec` the
  speculative loop's totals (steps, drafts accepted, steps by drafts verified, draft and verify
  time), the routed experts' uses on GPUs and on the CPU, the experts placed per die and the
  cache's totals, a hash of the printed token ids, load time, prompt and generation t/s.
  `--record-label key=value[,key=value...]` (repeatable): names for the run, written back as
  `label` and never read by the program. Many runs: `scripts/run_matrix.py MATRIX` starts
  prompts x configurations x repeats with a record each, `scripts/records.py` reads them
  (README steps 128-129). Field by field: [docs/record.md](record.md). One prompt only (not with `-i`); a run that does not
  finish leaves the file empty.

`ds-completion` needs `--rt`: there is no program for the model on the CPU alone.
