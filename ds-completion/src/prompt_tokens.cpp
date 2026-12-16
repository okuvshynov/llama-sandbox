#include "prompt_tokens.h"

#include "llama.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>

static std::vector<int32_t> tokenize(const llama_vocab* v, const char* text, size_t len, bool parse_special) {
  std::vector<llama_token> t(len + 16);
  int n = llama_tokenize(v, text, (int32_t)len, t.data(), (int32_t)t.size(), /*add_special*/ false, parse_special);
  if (n < 0) {
    t.resize(-n);
    n = llama_tokenize(v, text, (int32_t)len, t.data(), (int32_t)t.size(), false, parse_special);
  }
  t.resize(n);
  return std::vector<int32_t>(t.begin(), t.end());
}

std::vector<int32_t> tokenize_text(const llama_vocab* vocab, const std::string& text) {
  return tokenize(vocab, text.data(), text.size(), true);
}

// Text in which nothing is a special token. llama.cpp leaves the control tokens alone when
// parse_special is off, but not the "user-defined" ones: in this vocabulary five, <think>,
// </think>, ｜DSML｜, <dsml: and </dsml:, are matched in any text. So the text is cut inside
// every such spelling, after its leading punctuation ("</" | "think>"), and the pieces are
// tokenized one by one: no piece holds a whole spelling. A cut there changes nothing else: it is
// where the tokenizer's own split into words falls, or, for "<think" and "<dsml", inside a word
// whose tokens are "<" and the rest anyway. tests/tokenize_check.py holds this against the
// reference's tokenizer with all its added tokens removed.
struct Literal {
  std::string text;  // a user-defined token's spelling
  size_t cut;        // bytes of it that stay with the text before it
};

static std::vector<Literal> user_defined(const llama_vocab* v) {
  std::vector<Literal> out;
  const int n = llama_vocab_n_tokens(v);
  for (int id = 0; id < n; id++) {
    if (!(llama_vocab_get_attr(v, id) & LLAMA_TOKEN_ATTR_USER_DEFINED)) continue;
    char buf[256];
    const int len = llama_token_to_piece(v, id, buf, sizeof(buf), 0, /*special*/ true);
    if (len <= 0) continue;
    Literal l{std::string(buf, len), 0};
    while (l.cut < l.text.size() && !isalnum((unsigned char)l.text[l.cut])) l.cut++;
    if (l.cut == 0 || l.cut == l.text.size()) {  // no punctuation to cut after: after its first character
      l.cut = 1;
      while (l.cut < l.text.size() && ((unsigned char)l.text[l.cut] & 0xC0) == 0x80) l.cut++;
    }
    out.push_back(l);
  }
  return out;
}

static void tokenize_literal(const llama_vocab* v, const std::vector<Literal>& ud, const char* text, size_t len, std::vector<int32_t>& out) {
  std::vector<size_t> cuts;
  for (const Literal& l : ud)
    for (size_t at = 0; at + l.text.size() <= len; at++)
      if (memcmp(text + at, l.text.data(), l.text.size()) == 0) cuts.push_back(at + l.cut);
  std::sort(cuts.begin(), cuts.end());
  cuts.push_back(len);
  size_t from = 0;
  for (size_t to : cuts) {
    if (to <= from) continue;
    const std::vector<int32_t> t = tokenize(v, text + from, to - from, false);
    out.insert(out.end(), t.begin(), t.end());
    from = to;
  }
}

std::string tokenize_spans(const llama_vocab* vocab, const std::string& text, const Spans& spans, std::vector<int32_t>& out) {
  const std::vector<Literal> ud = user_defined(vocab);
  out.clear();
  long at = 0;
  for (const auto& [start, end] : spans) {
    tokenize_literal(vocab, ud, text.data() + at, start - at, out);
    const std::vector<int32_t> t = tokenize(vocab, text.data() + start, end - start, true);
    const bool special = t.size() == 1 && (llama_vocab_get_attr(vocab, t[0]) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED));
    if (!special) return "the span " + std::to_string(start) + "-" + std::to_string(end) + " is not a special token: \"" + text.substr(start, end - start) + "\"";
    out.push_back(t[0]);
    at = end;
  }
  tokenize_literal(vocab, ud, text.data() + at, text.size() - at, out);
  return "";
}

std::string parse_spans(const std::string& list, long text_bytes, Spans& spans) {
  spans.clear();
  const char* p = list.c_str();
  long last = 0;
  while (true) {
    while (*p == ' ' || *p == '\n') p++;
    if (!*p) return "";
    char* e = nullptr;
    const long start = strtol(p, &e, 10);
    if (e == p || *e != '-') return "the spans: expected start-end";
    p = e + 1;
    const long end = strtol(p, &e, 10);
    if (e == p || (*e && *e != ' ' && *e != '\n')) return "the spans: expected start-end";
    p = e;
    if (start < last || end <= start || end > text_bytes)
      return "the spans: " + std::to_string(start) + "-" + std::to_string(end) + " is out of the text, empty, or not after the one before it";
    spans.emplace_back(start, end);
    last = end;
  }
}
