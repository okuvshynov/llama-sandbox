Step 334: is DeepSeek-V4.1-Flash-1214 the same engine with other weights? Every file here is of
2026-12-15, on tomb, sclk 6, with bin-hip/ds-test and bin/fp8pack built from the engine's source
of commit 31fe99a, the scripts of commit ad915fa plus this step's change to ref/check_weights.py.
M, F8, D: the model's three files in ~/llms/DeepSeek-V4.1-Flash-1214/ (tests/engine.py with
DS_RELEASE=1214); "1017" in a name: the same command on the 1017 files and the 1017 golden sets
(data/golden/), run the same day for comparison.

golden.sh                    makes the golden sets of a release: DS_RELEASE=1214 results/1214/golden.sh
                             [readme20k-s]; they are data/golden-1214/ (71 GB) and data/ref-1214/ (36 GB), not in git
check-weights.txt            DS_RELEASE=1214 ~/venvs/ds-ref/bin/python ref/check_weights.py
check-weights-vs-1017.txt    the control, which must fail:
                             DS_RELEASE=1214 ... ref/check_weights.py --layers 0 --experts 0 --engram-rows 0 --hf-release 1017
smoke.txt                    bin-hip/ds-completion -m M --rt F8 --canon -p "The three largest cities in Ukraine are" -n 48
rt-<set>.txt                 bin-hip/ds-test -m M -g data/golden-1214/<set> --runtime F8
                             (readme20k-s: with --dump-topk data/1214/readme20k-topk.bin)
compare-<set>.txt            bin-hip/ds-test -m M -g data/golden-1214/<set> --runtime F8 --e2e FILE, then
                             ~/venvs/ds-ref/bin/python ref/compare_logits.py data/ref-1214/<set>.pt FILE
compare-dspark.txt           bin-hip/ds-test -m M -g data/golden-1214/hello-fp32-dspark --runtime F8 --e2e FILE
                             --dspark D --dspark-out OURS, then ref/compare_dspark.py data/ref-1214/hello-fp32-dspark.pt OURS
rt-1017-<set>.txt, compare-1017-<set>.txt, compare-1017-dspark.txt
                             the same on 1017

Step 335: the checks' stored outputs on 1214, and 1214 as the default release. 2026-12-15, tomb,
sclk 6, the engine's source of 31fe99a, the scripts of d999206 plus this step's changes.

ref/                         what the checks compare with (tests/engine.py, REF):
  heldout-output.tsv, heldout/<prompt>.out
                             plain greedy decoding with --canon on the static placement, every prompt twice:
                             scripts/run_matrix.py results/1214/heldout-plain.matrix --keep-out
  sampler/spec-heldout/, sampler/spec/, sampler/plain/
                             the records of single sampled runs: scripts/run_matrix.py on sampler-heldout.matrix,
                             and on sampler-spec.matrix and sampler-plain.matrix with --prompts tcp-udp,cpp-matrix,geometry
                             (sampler.txt: the three runs' output)
  chat/<tag>.out, <tag>-ref<k>.txt
                             the six sessions' replies and the conversations before a reply as one prompt:
                             sessions.sh (sessions.txt), then sessions.py; sessions.py --control gives 1017's stored prompts
  prefill/plain-canon-1-p<bytes>.out, .json
                             the two long prompts in the plain loop: prefill.sh (prefill.txt)
check-complete-store.txt     scripts/check.py complete --store: the cases and the sessions pass and are stored; six checks
                             fail on expectations that were 1017's and are in this change (tests/requests_test.py's
                             two tokens after "Hello", three hashes in scripts/check.py, the speed check's matrix)
check-complete.txt           scripts/check.py complete after that: 18 of 19; the one, the logits of readme20k-s, printed the
                             hash of the --store run (b44dd42d...), which that run could not write as it failed elsewhere;
                             it is in tests/data/e2e/expected.txt by hand. Its last check is the speed on 1214 beside 1017's baselines.

Step 337: the placement on 1214. 2026-12-15, tomb, sclk 6, commit 213ffb9.

routing-study.sh             step 13's study on 1214: the 30 prompts of prompts/routing-study.tsv with --log-routing
                             (data/routing/study-1214/, not in git); routing-study.txt: its output
routing-study-stats.txt      ~/venvs/ds-ref/bin/python scripts/route_stats.py data/routing/study-1214/*.bin --cross prompts/routing-study.tsv
study30-1214.txt             the ranking from those logs: ... scripts/route_stats.py data/routing/study-1214/*.bin --emit-placement FILE
                             (not used: placements/study30.txt stays)
placement_compare.py         two rankings against routing logs; placement-compare-on-1214.txt, -on-1017.txt:
                             ... results/1214/placement_compare.py placements/study30.txt results/1214/study30-1214.txt data/routing/study-1214/*.bin
                             (data/routing/study/*.bin: 1017's logs of step 13)
placement.matrix             the two rankings on the held-out prompts, static; placement-ab.txt: its records in a table

Step 339: the server sends spans. 2026-12-15, tomb, sclk 6.

server_spans.py              the server on the real engine (the plain loop), one request whose texts spell special
                             tokens: the engine's prompt tokens against the reference's; server-spans.txt: its output
