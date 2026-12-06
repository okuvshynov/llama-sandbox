// The DeepSeek-V4.1-Flash weights, memory-mapped from the split GGUF.
//
// Nothing is copied: every shard is mmap'd read-only and each tensor's data points into the
// mapping (the 474 GB model lives in the page cache, so "loading" is just page-table work).
// Each shard is wrapped in a ggml CPU buffer, so the tensors can be used directly in CPU graphs.
//
// The loader is strict on purpose: every tensor the model needs is checked for its exact type and
// shape, and every tensor in the file must be claimed by the schema. A different conversion or
// a different model fails here, not as wrong numbers three steps later.
#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

constexpr int kEngramMaxNgram = 8;  // the longest n-gram engram_rows can hash (its tokens are on the stack)

struct Hparams {
  int n_layer, n_embd, n_vocab;
  // attention
  int n_head, head_dim, rope_dim, q_lora, o_groups, o_lora, window;
  float rms_eps, rope_base, compress_rope_base;
  float yarn_factor, yarn_beta_fast, yarn_beta_slow;
  int yarn_orig_ctx;
  std::vector<int> compress_ratios;  // per layer (the file also lists the 3 MTP layers; we keep n_layer)
  std::vector<int> kv_source_layers, index_source_layers;
  int cand_source, cand_topk_blocks, cand_block;
  int idx_heads, idx_dim, idx_topk;
  // MoE
  int n_expert, n_expert_used, n_ff_exp, gating_func;
  float expert_weights_scale;
  bool expert_weights_norm;
  std::vector<float> swiglu_clamp, swiglu_clamp_sh;  // per layer
  // hyper-connections
  int hc_mult, hc_iters;
  float hc_eps;
  // engram
  std::vector<int> engram_layers;
  int engram_ngram, engram_heads, engram_dim, engram_pad;
  std::vector<uint64_t> engram_mult;     // [engram layer][ngram]       hash multipliers
  std::vector<uint64_t> engram_offsets;  // [engram layer][hash column] first row in the table
  std::vector<uint64_t> engram_primes;   // [engram layer][hash column] bucket count (prime)
  std::vector<int32_t> engram_token_map; // token id -> compressed id

  // (engram_ngram is 1 .. kEngramMaxNgram: Model::load checks it)
  int engram_cols() const { return (engram_ngram - 1) * engram_heads; }  // rows fetched per token
};

// How a layer's attention is wired. Derived from the hparams, not from which tensors exist
// (the loader then checks that the tensors agree with it).
// How a layer's attention is wired. The fields below are derived from the hyperparameters when the
// model loads (layer_kind, model.cpp). They combine in four ways, the ones this model has and the
// engine has been run on; the loader refuses any other.
//
//   kind      ratio  kv_source  index_source  cands         what the layer does                           layers (1017)
//   window    0      -          -             -             the sliding window only                       0, 1
//   source    r      yes        yes           cand_source   builds the compressed KV and the index keys,  2, 8, 14;
//                                             or neither    runs its indexer; one of them also picks      20 (cand_source)
//                                                           the candidate blocks
//   indexer   r      -          yes           uses_cands    another's KV (kv_from), its own indexer,      24, 28, 32, 36
//                                                           scoring inside the candidate blocks
//   reader    r      -          -             -             kv_from's KV with idx_from's selection        the other 30
//
// So: a kv source is always an index source; only a source picks candidates; an index source that
// is not a kv source comes after the candidate source and uses its blocks.
struct LayerKind {
  int ratio = 0;            // 0: sliding window only; r: also attends to KV compressed r:1
  bool kv_source = false;   // builds the compressed KV (+ index keys) that later layers reuse
  bool index_source = false;// runs its own indexer (top-k over compressed positions)
  bool cand_source = false; // its indexer also picks the candidate blocks for later indexers
  bool uses_cands = false;  // its indexer only scores inside the candidate blocks
  int kv_from = -1;         // layer whose compressed KV it reads (itself if kv_source)
  int idx_from = -1;        // layer whose top-k it uses (itself if index_source)
  int engram = -1;          // engram slot (index into Hparams::engram_layers), -1 if none
};

struct Layer {
  LayerKind kind;
  ggml_tensor *attn_norm, *q_a, *q_a_norm, *q_b, *kv, *kv_norm, *out_a, *out_b, *sinks;
  ggml_tensor *cmp_kv = nullptr, *cmp_gate = nullptr, *cmp_norm = nullptr;  // kv sources (gate: ratio > 1)
  ggml_tensor *idx_k = nullptr, *idx_k_norm = nullptr;                       // kv sources
  ggml_tensor *idx_q_b = nullptr, *idx_proj = nullptr;                       // index sources
  ggml_tensor *ffn_norm, *gate_inp, *gate_bias, *gate_bias_vl;
  ggml_tensor *gate_exps, *up_exps, *down_exps;  // [n_embd, n_ff, n_expert] mxfp4 (down: [n_ff, n_embd, n_expert])
  ggml_tensor *gate_sh, *up_sh, *down_sh;
  ggml_tensor *hc_attn_fn, *hc_attn_base, *hc_attn_scale, *hc_ffn_fn, *hc_ffn_base, *hc_ffn_scale;
  ggml_tensor *engram_kv = nullptr, *engram_gate = nullptr;
  bool loaded = false;
};

struct Model {
  Hparams hp;
  std::vector<Layer> layers;
  // engram_table: [engram_dim, rows] in the file's MXFP8 (below); read with mxfp8_to_float and
  // mxfp8_row_bytes, never through ggml (its nbytes, row stride and get_rows follow the type id,
  // which means something else in upstream ggml)
  ggml_tensor *tok_embd, *output, *output_norm, *engram_table;

  // Opens all shards next to `first_shard` (…-00001-of-000NN.gguf) and binds the tensors of the
  // layers in `layers` (empty = all). Global tensors are always bound. Throws on any mismatch.
  void load(const std::string& first_shard, const std::vector<int>& layers = {});
  // Maps the routed experts of the loaded layers (except `skip`) into this process's page
  // tables up front, with n_threads in parallel (MADV_POPULATE_READ: pages not yet in the page
  // cache are read from disk). Without it, every expert's first use in a run pays ~4k minor
  // page faults inside the decode step. Returns the bytes covered.
  size_t map_experts(int n_threads, const std::set<int>& skip = {});
  ~Model();

  ggml_tensor* get(const std::string& name) const;  // any tensor in the file, nullptr if absent
  size_t n_tensors() const { return by_name.size(); }
  std::vector<std::string> shard_paths;
  // the shard file holding mapped address p and p's offset in it (fd -1 if none): reading a few
  // scattered rows with pread costs no page faults, unlike touching them through the mapping
  int file_of(const void* p, size_t& offset) const;

 private:
  struct Shard {
    int fd = -1;
    void* map = nullptr;
    size_t size = 0;
    struct gguf_context* g = nullptr;
    ggml_context* ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
  };
  std::vector<Shard> shards;
  std::unordered_map<std::string, ggml_tensor*> by_name;
};

std::string fmt_bytes(double b);

// The Engram table as the GGUF files hold it (README step 168). The files were made with the
// llama.cpp PR's ggml, where tensor type 43 is MXFP8: blocks of 33 bytes, one e8m0 scale and then
// 32 e4m3 codes, value = e4m3(code) * 2^(scale - 127), exact in fp32. Upstream ggml gave id 43 to
// plain fp8 (1 byte per value, no scale) and has no MXFP8 (docs/llama-cpp-upstream.md). So the
// table is decoded here and the code depends on neither meaning: it builds against both.
constexpr int kEngramGgmlType = 43;
inline size_t mxfp8_row_bytes(int64_t n) { return (size_t)n / 32 * 33; }  // of a row of n values (a multiple of 32)
// n values (a multiple of 32) from n / 32 blocks; the same values as the PR's dequantize_row_mxfp8
void mxfp8_to_float(const void* src, float* dst, int64_t n);
