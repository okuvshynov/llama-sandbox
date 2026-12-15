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
