# Where the code is hard to follow: a list

A read of `apps/` and `src/` at commit `cf043b8` (step 300), by readers who found these places
confusing. It lists places where a reader has to reconstruct an invariant that the code neither
states nor enforces, in roughly the order they cost time. The engine is well commented, so most of these are "the reason
is in a comment three functions away", not "the reason is missing". `docs/overview.md`,
`docs/timing.md` and `docs/prefill.md` already explain the shapes; the items below are about the
code.

Since step 301 the page is the queue of the readability work (`docs/plan.md`, item 38): each
item has a status below, and a step that closes one says so here.

## How the page is used

**The items' text is the readers' own**, and stays as written, also where it is wrong: a
reader who gets a fact wrong after reading the code has shown where the code misleads.
Step 301 checked every item against the code at `cf043b8`; a correction is a note under the
item, beginning "Checked:", and what the slip points at is said there.

**When an item is closed.** The invariant is enforced or stated at the place of use, in this
order of preference: a type that cannot hold the wrong thing; an assertion; a comment beside
the code that depends on it. A comment in a header three functions away is what most items
describe, and does not close one.

**The order of work**, cheapest first:

| tier | what | items | its check |
|---|---|---|---|
| A | names and comments, no change to what is compiled or only to names | 2, 6, 10, 14, 15, 17 (the name), 19, 22, 24 | `check.py default` |
| B | small mechanical changes, the same bits | 7, 9, 13, 11, 8, 16 | `default`; `speed` as well in a hot path |
| C | changes of design, one at a time, each with its own plan | 1, 3, 4, 5, 12, 17 (the wait), 18, 20, 21 | `default`, `speed`, and what the plan names |

**New entries.** A question in a review of the kind "what does X do?" is an entry: its answer
goes into the code (steps 298, 300), and if it names a pattern and not one line, a line goes
here.

## Status

| item | | status |
|---|---|---|
| 1 | `Runtime` is one class for every path | open (C) |
| 2 | the scratch buffers' names | open (A) |
| 3 | whole-chunk and half-chunk addressing | open (C) |
| 4 | per-step state is ambient | open (C) |
| 5 | the destructor mirrors the constructor | open (C) |
| 6 | the MoE copy protocol | open (A: the table; B: a function per case) |
| 7 | three computations of `early_rows` | closed in step 302: one function, `Runtime::early_rows(M)` |
| 8 | `owed` + `pending` | closed in step 306: the rule is two functions of `Die` (`launch_after_copy_back`, `copy_back_issued`) under one comment, and a second held launch is an error |
| 9 | the expert table's packed ints | closed in step 303 as a statement: one `PairKeys`, and the names `PairKey` and `TableEntry` in the declarations. Not enforced: the two are still `int` to the compiler |
| 10 | the short forward's bound | open (A); since step 302 the uses call `early_rows(M)`, which stands under the reason for 3 |
| 11 | the layer wiring's combinations | closed in step 305: the four kinds in a table at `LayerKind` (`src/model.h`), and the loader refuses a layer that is none of them |
| 12 | deferred batched work | open (C) |
| 13 | diagnostic code inside the hot functions | closed in step 304 for what it asks: the two inline blocks of `attention` are `idx_unit_check` and `attn_core_check`. The trace's hooks in `moe_launch` and `moe_finish` are as they were |
| 14 | what a stopped prompt leaves; the third mark | open (A) |
| 15 | `LayerCarry`'s pipeline | open (A) |
| 16 | `prefill_layers` as a driver | open (B) |
| 17 | `load_wait`; the name `ll` | open (A: the name; C: the wait) |
| 18 | verify / commit as a state machine | open (C) |
| 19 | the `DS_*` switches | open (A) |
| 20 | `dalloc`'s synchronize; `CHECK` | open (C) |
| 21 | the current device is ambient | open (C); added in step 301 |
| 22 | a bare `true` / `false` that chooses a mode | open (A); added in step 301 |
| 23 | `apps/` is not on the list | open: to be read; added in step 301 |
| 24 | one name for two things | open (A); added in step 301 |

Checked in step 301 (the lines an item names and the facts it states about them; a count such
as "~60 pointers" was not counted again) and found as written: 2, 4, 5, 6, 7, 8, 9, 11, 12, 15,
16, 17. With a correction: 1, 3, 10, 13, 14, 18, 19, 20.

## The shape of the runtime

**1. `Runtime` is one 480-line class, and every path shares it.** `src/rt.h:78-559`. A ~90-line
public interface, then ~370 lines of private state in which the product, the tests
(`begin_step`/`run_layer`/`end_step`, `Taps`), the diagnostic checks (`attn_check`, `idx_check`,
`cmp_check`), the trace and the record each own members. Nothing says which subset a decode step
touches; that is only visible by reading `decode()` and `block()`. Splitting the sequence state
and the diagnostic state into their own structs would make the header read as the engine again.

Checked: the class is `src/rt.h:78-559`; its public part is 115 lines (79-193), not ~90.

**2. The per-token scratch buffers are named by one or two letters, with no map.**
`src/rt.h:384-385`: `h, h2, pre, a_pre, a_post, a_comb, f_pre, f_post, f_comb, mixes` and
`x, t1, qr, q, kvv, o, oa, y, ysh, yr, logits_d, partial`. Their meaning is only in `block_pre`
and `block_post` (`src/rt.cpp:359-424`), and two of them are not even stable: `h`/`h2` are the
residual stream and *swap* once per sublayer (`src/rt.cpp:387`, `405`), so "h" is a role, not a
buffer. A reader also cannot tell which are `[E][hc_mult]`, `[E]` or `[M][...]` without counting.

**3. Whole-chunk and half-chunk addressing is a mode with no type.** `set_half` / `shift_tokens`
(`src/rt.cpp:16-52`) rebase *every* per-token pointer in place (they mutate `TokPtr::p` through a
`void**`), `tok_base` records where the base is, and `PromptUnit::base()`/`slot()`
(`src/rt.h:256-260`) say which half's rows a unit uses. So `hipMemcpyAsync(x, ..., M)` means a
different address range depending on ambient state, and the invariant that makes it safe — "both
halves end every layer on the same buffer (two swaps per block)" — is a comment at
`src/rt.cpp:38`.

Checked: the two functions are `src/rt.cpp:16-47`; `verify()` begins at 48.

**4. Per-step state is ambient instead of passed.** `pos` is a member mutated inside loops
(`pos = p0 + t`, `src/rt_attn.cpp:64`, restored at `137`; again in `compress_unit_check`), as are
`token`, `idx_t`, `cur_layer`, `cur_part`, `cur_half`, `chunked`, `verifying`, `in_prefill`,
`cache_observe`, `idx_defer`/`idx_defer_end`, `cmp_unit`/`cmp_head`. Functions then branch on
them, so one call means different things: `compress_token` writes the per-position rows only when
`verifying` (`src/rt_attn.cpp:157`), `moe_finish` reports only when `profile && (!in_prefill ||
trace)`. A small `Step{pos, M, kind}` passed explicitly to the four or five functions that care
would remove most of the "which mode am I in" reading.

**5. The destructor is a 130-line hand-written mirror of the constructor.**
`src/rt_setup.cpp:513-647` frees ~60 pointers from one brace-initialised list, plus per-die, per-
stream and per-event teardown; the constructor allocates them in nine `mem_mark` phases
(`src/rt_setup.cpp:53-511`). Adding a buffer means editing both, and a pointer repeated in that
list is a double free that only appears at exit. `dalloc` could append to one owned vector, or
the buffers could be RAII wrappers.

## The expert path

**6. The MoE copy protocol lives in three functions and depends on three flags at once.**
`moe_launch` (`src/rt_moe.cpp:18`), `dies_copy_back` (`266`), `dies_gather` (`302`); the summary
is the comment at `src/rt_moe.cpp:253-262`. Which side issues a copy is a combination of
`opt.canon` x `early_gather` x (prompt chunk vs short forward), and the short-forward case
additionally rebases `d_moe.lists`/`h_moe.lists` forward by `short_lists_off()` and back
(`38-41`, `218-220`) so lists and `x` travel in one copy. A four-row table (the three flags, who
copies what) beside the comment, or one function per case, would make this the easiest part of
the runtime instead of the hardest.

**7. Three computations of the same `early_rows`, two of them canon-blind.**
`src/rt_moe.cpp:64` (`M * (canon ? min(KE, early_rows_per_tok) : 1)`) against `268` and `304`
(`M * min(KE, early_rows_per_tok)`). Today this is harmless — the users of the last two are
guarded by `opt.canon` — but establishing that took reading four guards. One function
`early_rows(M)` with the canon argument would remove the doubt.

**8. `owed` + `pending` is a hand-rolled dependency chain.** `src/rt_moe.cpp:118-126`, `288-297`:
with `--canon` in a prompt chunk a unit's experts cannot be issued until the previous unit's
copy-back is issued, so `moe_launch` stores a `std::function` and `dies_copy_back` calls it. It
is the only deferred work of this kind in the runtime and the invariant ("one outstanding copy
per die") is nowhere named. A per-die one-slot queue with `enqueue`/`drain`, or an event chain,
would say the same thing without the lambda.

**9. The expert table is a bit-packed int with two sets of accessors, duplicated.**
`src/kernels.h:152-158` (`kOnCpu`, `on_die`, `table_entry`, `entry_die`, `entry_slot`) and the
identical `pair_key`/`pair_layer`/`pair_expert` in both `Runtime` (`src/rt.h:345-347`) and
`ExpertCache` (`src/expert_cache.h:95-97`). `table_entry(die, slot) = die << 16 | slot` is also
used as a map key (`ll.index`, `src/rt_prefill_load.cpp:56`), so one `int` in one file is
sometimes a pair key and sometimes a (die, slot) encoding. Two small types would end the guessing.

**10. The dies' "short forward" bound is a policy constant with a second copy.**
`kEarlyGatherMaxM = 8` and `early_rows_per_tok = 3` (`src/rt.h:373-376`) decide how many rows are
copied before the counts are known, and a die with more gets a second copy (`n_gather_more`).
Nothing in the code says why 3 (a die holds ~1.5 of a token's experts), only the comment at
`src/rt.h:374-375`.

Checked: the item answers itself: the reason is in the code, in that comment. What it shows:
the reason stands at the member's declaration, and the reader was at its use
(`src/rt_moe.cpp:64`), which only says "step 97".

## Attention, and what is deferred

**11. The five-way layer wiring has no single place that says which combinations occur.**
`ratio`, `kv_source`, `index_source`, `cand_source`, `uses_cands`, `kv_from`, `idx_from`
(`src/model.h:56-69`) are derived from the hparams at load, and `attn_prep`
(`src/rt_attn.cpp:249-306`) is a cascade of `if`/`else if` where each branch sets a different
pair of (`K`, `topk`, `cand_cur[t]`, `idx_defer`). The valid combinations are a fact about the
GGUF, not about the code; an assertion at load that the observed set is the expected one, plus a
comment listing it, would let a reader trust the cascade.

**12. Deferred batched work couples three functions.** `attention` decides (`idx_unit`,
`cmp_unit`, `cmp_head`, `src/rt_attn.cpp:52-61`), `attn_prep` records the run (`idx_defer`,
`idx_defer_end`, `268-276`), `attention` then runs it in slices (`76-91`) and `compress_unit`
(`190`) does the compressor's part. The conditions are re-derived in two places, and "is this
token's K/topk right" is answered only by the step-221/222 comments in `docs/steps.md`.

**13. Diagnostic comparison code sits inside the hot functions.** `if (idx_check)`
(`src/rt_attn.cpp:92-114`), `if (attn_check)` (`122-135`), `compress_unit_check` (`219-247`),
`report_cpu_experts` (`src/rt_moe.cpp:354-413`), and seven `if (!trace_path.empty())` branches
inside `moe_launch`. About a third of `src/rt_attn.cpp` is comparison code, which makes the
arithmetic the minority of what one reads. The two inline blocks want to be functions of their
own, like `compress_unit_check` already is.

Checked: `moe_launch` has three `if (!trace_path.empty())` (`src/rt_moe.cpp:55`, `70`, `93`);
seven is the whole file's count. The three comparison blocks of `src/rt_attn.cpp` are 66 of
its 306 lines, about a fifth. `report_cpu_experts` is a function already, called from one
line. What the slip shows: hooks spread over a function read as more than they are.

## The prompt's two paths

**14. `prefill()` picks a path and the two paths differ in what a stop leaves behind.**
`src/rt_prefill.cpp:19-64`: the chunk path keeps the chunks that ran, the layer path rewinds
everything via `mark_state(true, kMarks - 1)` (`352-360`), and the caller must `rewind()`
(`src/rt.h:91-93`). The third mark slot is reserved for this by convention only
(`kMarks = 3`, "the last one is the runtime's own", `src/rt.h:142`) and used as a bare index at
`src/rt_prefill.cpp:352`.

Checked: line 352 is `mark_state(false, kMarks - 1)`, which takes the mark; the return to it is
elsewhere. `false` and `true` here are "save" and "restore", and the reader read one for the
other: item 22.

**15. `LayerCarry`'s double-buffered pipeline has no stated invariant.** `src/rt.h:233-250`: two
stages, five buffer pairs, eight events, `stage()`, `same_slot`, `unit_fetch(p, k + p.same_slot)`
(`src/rt_prefill.cpp:220`). The rules ("unit k+2 reuses k's slot; a slot's next fetch waits for
the last read; its result leaves before the next write") are in the comments at
`src/rt.h:240-249` only. Events named after what they mean (`host_read_done`,
`device_copy_done`) and the four-line invariant in one place would be enough.

**16. `prefill_layers` is a driver with eight concerns and ordering that only comments enforce.**
`src/rt_prefill.cpp:325-428`: cancellation mark, `load_begin`, then per layer `load_table` off ->
`cache->step_layer` -> `load_wait` -> `load_table` on -> `load_submit`, plus `cache->step(load ? 0
: T)`, dspark seeding from the last chunk's units, `tokens_in`, two statistics blocks and two
`printf` blocks. "Uploads only between layers, nothing in flight on any die" and "with loads the
prompt's tokens are in, so step(0)" are comments at the call sites; the function itself reads as
a sequence of statements whose order the reader must justify.

**17. `load_wait` polls with 200 us sleeps and no timeout.** `src/rt_prefill_load.cpp:109-119`: a
lost load hangs the run with no message. The 15-field state it waits on is called `ll`
(`LayerLoad`, `src/rt.h:280-294`), a two-letter name for the most stateful struct in the runtime.

## Verify, commit, and the switches

**18. Verify/commit is a state machine held in five members.** `verify()` (`src/rt.cpp:48-75`)
sets `verify_p0`/`verify_m` and snapshots each ratio layer's partial group into
`cmp_rows`/`cmp_backup`; `compress_token` appends per-position rows only under `verifying`;
`commit()` (`src/rt.cpp:222-265`) rebuilds every group slot by scanning the kept positions and
asserts `n_past_ == verify_p0 + M`. Calling `commit` without a matching `verify` is a runtime
error rather than a compile error, and the reason it is needed at all ("a rejected position can
overwrite a kept one's slot") is in `src/rt.h:441-444`.

Checked: `commit()` is `src/rt.cpp:222-258`; `draft()` begins at 259.

**19. 28 `DS_*` switches, two conventions, sampled at different times.** `src/env.h:9-17`:
`env_has` ("on at any value, `=0` too") vs `env_int` (`atoi`, "0 for text that is none"). Some are
read once into a `static const` (`DS_ATTN_TOK`, `src/rt_attn.cpp:117`; `DS_CARRY_MAIN`,
`src/rt_prefill.cpp:334`), others per call, and a few still select an older code path
(`DS_ATTN_OLD`, `DS_CMP_PER_TOKEN`, `DS_IDX_PER_TOKEN`) that no fixed run of `scripts/check.py`
exercises. `docs/switches.md` is the table; the code does not mark a switch as diagnostic at the
point of use.

Done in part (steps 311-313): the twelve switches that selected an older code path are removed,
the three named here among them.

Checked: `src/` and `apps/` read 24 distinct `DS_*` names, tests and tools 2 more;
`docs/switches.md` names 39 (the scripts' and the checks' among them). `src/env.h` is 14
lines. What the slip shows: the switches cannot be counted from the code; there is no one
place that lists them for the compiler.

**20. `CHECK` and `dalloc` hide a full-device synchronisation in an allocator.**
`src/rt_internal.h:11-33`: `dalloc` calls `hipDeviceSynchronize()` to order its zero fill, so any
allocation inside a running forward stalls every die — and `verify`/`mark_state` allocate on
first use, inside a step (`src/rt.cpp:60-70`, `188-200`). Nothing at those call sites suggests a
stall, and `CHECK` throwing `std::runtime_error` out of deep device code is the error convention
everywhere, including places where the stream state is then unknown.

Checked: `src/rt_internal.h` is 27 lines (`CHECK` and `dalloc`: 11-27); the allocations are at
`src/rt.cpp:59-60` and `197-198`. `hipDeviceSynchronize()` waits for the current device's
streams, not for every die's. Which device is current is not visible at the call: item 21.

## Added in step 301

**21. The current device is ambient.** `hipSetDevice`, `use_home()` and `use(d)` appear 32 times
in `src/rt*.cpp`. A call such as `hipMemcpyAsync` or `dalloc` acts on whichever device the last
of them chose, and the pattern "`use(d)` ... `use_home()`" is kept by hand (in `moe_launch`'s
lambda, in `dies_copy_back`). Item 20's reader could not tell which device a synchronize
waits for. The same kind of state as item 4, and the more dangerous: a missing `use_home()`
sends the next call to another die without an error.

**22. A bare `true` or `false` chooses a mode.** `mark_state(bool restore, int slot)`
(`src/rt.h`), called as `mark_state(false, kMarks - 1)`: item 14's reader took the save for the
restore. `load_table(L, true)` / `load_table(L - 1, false)` in `prefill_layers` is the same.
Two functions, or an enum, at the call.

**23. `apps/` is not on the list.** The page says it read `apps/` and `src/`; its twenty items
are all in `src/`. `run()` was 298 lines until step 290 and is 181; the first question of a
review there was what `view.end()` does (step 300). The two generation loops
(`generate_plain`, `generate_spec`) and `parse_args` have not been read for this page.

**24. One name for two things.** `QB` in `src/cpu_moe.cpp` and `src/canon_dot.cpp` is the weight
block of MXFP4 and the block the activations are quantized in, both 32 (step 297 left a
comment). `h` and `h2` are item 2's case. A name that is a role in one line and a buffer in the
next.

## What is not on this list

The comments' step references (`README step N` / `step N`) are dense but consistent, and
`docs/steps-index.md` resolves them in one grep. The kernels' bit-exactness arguments
(`src/kernels.h`, `src/fp8_gemv.h`, `src/fp4_moe.h`) are unusually explicit about *why* a
many-row launch equals a one-row launch. `docs/numerics.md` and `docs/prefill.md` already answer
most of what a reader would otherwise have to infer from `src/rt_attn.cpp` and
`src/rt_prefill.cpp`.
