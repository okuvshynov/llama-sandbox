// ds-tokenize: the ids the engine gives a prompt, without the model's weights (the vocabulary
// alone, a second to load). For tests/tokenize_check.py (step 338).
//
//   bin/ds-tokenize -m MODEL.gguf < requests
//
// A request: a line "bytes=B" or "bytes=B spans=K", then B bytes of text and K bytes of spans
// ("start-end start-end ...", in bytes of the text), as in a request to ds-completion --requests
// (docs/requests.md). Without spans= every special token's spelling is that token. The answer:
// one line, the ids separated by spaces, or "error ...".
// "bytes=B spans=K after=C": C more bytes follow, ids separated by spaces: the tokens a context
// holds. The answer is tokenize_after()'s (step 343): those ids and the tokens of the rest of the
// text, or "no" when the text does not go on from them. "... after=C edge=1": with its at_edge
// (step 395), "no" also when the context does not end at a span's edge.
#include "llama.h"
#include "prompt_tokens.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

int main(int argc, char** argv) {
  if (argc != 3 || strcmp(argv[1], "-m") != 0) { fprintf(stderr, "usage: ds-tokenize -m MODEL.gguf < requests\n"); return 2; }
  llama_log_set([](ggml_log_level, const char*, void*) {}, nullptr);
  llama_backend_init();
  llama_model_params mp = llama_model_default_params();
  mp.vocab_only = true;
  llama_model* model = llama_model_load_from_file(argv[2], mp);
  if (!model) { fprintf(stderr, "cannot load the tokenizer from %s\n", argv[2]); return 1; }
  const llama_vocab* vocab = llama_model_get_vocab(model);
  char line[256];
  while (fgets(line, sizeof(line), stdin)) {
    if (line[0] == '\n') continue;
    long bytes = -1, k = -1, after = -1, edge = 0;
    if (sscanf(line, "bytes=%ld spans=%ld after=%ld edge=%ld", &bytes, &k, &after, &edge) < 1 || bytes < 0) { printf("error a request starts with bytes=B [spans=K [after=C [edge=1]]]\n"); return 1; }
    std::string text(bytes, '\0'), list(k > 0 ? k : 0, '\0'), held(after > 0 ? after : 0, '\0');
    if (fread(text.data(), 1, text.size(), stdin) != text.size() || fread(list.data(), 1, list.size(), stdin) != list.size() ||
        fread(held.data(), 1, held.size(), stdin) != held.size()) return 1;
    std::vector<int32_t> ids;
    std::string err;
    if (k < 0) {
      ids = tokenize_text(vocab, text);
    } else if (after < 0) {
      Spans spans;
      err = parse_spans(list, bytes, spans);
      if (err.empty()) err = tokenize_spans(vocab, text, spans, ids);
    }
    if (err.empty() && after >= 0) {
      std::vector<int32_t> ctx, own;
      for (char* p = held.data(); *p;) {
        char* end;
        const long id = strtol(p, &end, 10);
        if (end == p) break;
        ctx.push_back((int32_t)id);
        p = end;
      }
      Spans spans;
      err = parse_spans(list, bytes, spans);
      if (err.empty() && !tokenize_after(vocab, ctx, text, spans, own, edge != 0)) { printf("no\n"); fflush(stdout); continue; }
      ids.swap(own);
    }
    if (!err.empty()) { printf("error %s\n", err.c_str()); continue; }
    for (size_t i = 0; i < ids.size(); i++) printf(i ? " %d" : "%d", ids[i]);
    printf("\n");
    fflush(stdout);
  }
  llama_model_free(model);
  return 0;
}
