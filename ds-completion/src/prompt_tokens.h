#pragma once
// A prompt's text -> token ids, with llama.cpp's tokenizer on the model's vocabulary. Two readings
// of the text (step 338):
//   tokenize_text    every special token's spelling is that token, wherever it stands: what a
//                    tokenizer makes of the text alone, and what the 1017 release's own code does
//   tokenize_spans   the caller says which byte ranges are special tokens (the template's own);
//                    everything else is text, a special token's spelling in it included: what the
//                    1214 release's encoding.py does (tokenize_prompt), so that a user's text or a
//                    tool's result cannot write a control token
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

struct llama_vocab;

using Spans = std::vector<std::pair<long, long>>;  // [start, end) in bytes of the text, ascending, apart

std::vector<int32_t> tokenize_text(const llama_vocab* vocab, const std::string& text);

// -> "" and the ids in out, or what is wrong: a span that is not one special token
std::string tokenize_spans(const llama_vocab* vocab, const std::string& text, const Spans& spans, std::vector<int32_t>& out);

// "0-21 40-52": the spans as a request carries them -> "" and spans, or what is wrong with the
// list for a text of text_bytes (not numbers, out of the text, not ascending, overlapping)
std::string parse_spans(const std::string& list, long text_bytes, Spans& spans);
