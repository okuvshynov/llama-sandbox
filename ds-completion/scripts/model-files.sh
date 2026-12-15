# The model's three files, for the shell scripts that start the engine (sourced; the Python
# checks have the same paths in tests/engine.py). How each is made or fetched: QUICKSTART.md,
# "What it needs".
# DS_RELEASE: the files of another release of the model (the date in its name, as 1214): all three.
# 1017 lies in ~/llms itself; another release in a directory of its own, with the same three paths in it
R=${DS_RELEASE:-1017}
L=~/llms; [ "$R" != 1017 ] && L=~/llms/DeepSeek-V4.1-Flash-$R
# the model, 9 shards (-m); DS_MODEL: the first shard somewhere else, such as the copy on huge
# pages (scripts/model_hugepages.py, step 323)
M=${DS_MODEL:-$L/UD-Q8_K_XL/DeepSeek-V4.1-Flash-$R-UD-Q8_K_XL-00001-of-00009.gguf}
F8=$L/ds-$R-fp8/dense-fp8.gguf                                                # its dense weights in fp8 (--rt)
D=$L/dspark/dspark-DeepSeek-V4.1-Flash-$R-BF16.gguf                           # the draft for speculation (--dspark)
