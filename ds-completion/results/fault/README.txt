Step 401 (issue 284): one bit turned in the engine's GPU memory on purpose; what do the token record and the session check say?

  fault.patch   the injection, for commit fc50326: src/rt_fault.cpp (its head has the faults it knows) and the calls to it. Not in the product
  inject.py     the run: per fault three requests on one engine, judged by tests/session_check.py's own functions
  faults.txt    what it printed
  rows.tsv      the same as a table: of request 1, request 2 and request 1 again the first token with other logits (None: none), how many while the
                texts are the same, whether the reply is the logged one; of request 2 also the tokens kept

Again (about 16 minutes; it needs the private session file and its tokens, docs/testing.md), from ds-completion/:
  patch -p1 < results/fault/fault.patch
  make HIP=1 BIN=bin-fault bin-fault/ds-completion -j16
  python3 results/fault/inject.py DIR ['expert 10 0 31' ...]     DIR gets the tokens and the engine's lines, which have the session's text: not into git
  patch -R -p1 < results/fault/fault.patch; rm -r bin-fault
