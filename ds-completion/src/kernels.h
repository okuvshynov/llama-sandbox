// Device kernels of the decode runtime (rt.cpp, dspark.cpp): for one token, or with the _m
// variants for a chunk of M tokens per launch.
//
// Every kernel mirrors one piece of inference/model.py (named in its comment) with the
// reference's numerics: fp32 math, and the fp8/fp4 fake quantization at the same points. All
// pointers are device pointers; all tensors f32 unless noted. Launches go on the given stream.
#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

// ---- norms, fake quantization ----

// y[r] = x[r] * rsqrt(mean(x[r]^2) + eps) * w   (w may be null), `rows` rows of n
void k_rms_norm(const float* x, const float* w, float* y, int n, int rows, float eps, hipStream_t s);
// in place: fp4_act_quant(x, 32) (e8m0 scales) or (x, 16, e4m3 scales)
void k_fq4(float* x, int n, bool e4m3_scale_16, hipStream_t s);

// ---- matrix-vector ----

// `stride`: the rows' distance on the GPU in elements (0: K). The runtime keeps the router's and the
// compressor's matrices f32_row_stride(K) apart (K + 16 when K * 4 is a multiple of 4096).
int f32_row_stride(int K);

// y[N] = W[N][K] . x[K], W row-major f32 / bf16. `partial` needs N * kSplitMax floats.
constexpr int kSplitMax = 64;
void k_gemv_f32(const float* W, int N, int K, const float* x, float* y, float* partial, hipStream_t s, int stride = 0);
void k_gemv_bf16(const uint16_t* W, int N, int K, const float* x, float* y, float* partial, hipStream_t s, int stride = 0);
// the same for M inputs at once (x [M][K] -> y [M][N]). More than 8: f32 in one launch, bf16 in slices of 8. Every row's
// sum per input is the single-input kernel's, bit for bit. partial: N * kSplitMax * M floats
// at most (N * M when the rows alone fill the GPU, as for the head).
void k_gemv_f32_m(const float* W, int N, int K, const float* x, int M, float* y, float* partial, hipStream_t s, int stride = 0);
void k_gemv_bf16_m(const uint16_t* W, int N, int K, const float* x, int M, float* y, float* partial, hipStream_t s, int stride = 0);

// ---- rope (apply_rotary_emb) ----

// In place, on the last rope_dim dims of each of n_heads rows of head_dim, at one position.
// freqs: [rope_dim / 2] per-pair frequencies (precomputed on the host exactly as
// precompute_freqs_cis). Undo rotates by -angle: the attention output's de-rotation.
enum class Rope { Apply, Undo };
void k_rope(float* x, int n_heads, int head_dim, int rope_dim, const float* freqs, int pos, Rope dir, hipStream_t s);
// M tokens [M][n_heads][head_dim] at positions pos0 .. pos0 + M - 1, each as k_rope alone (README step 67)
void k_rope_m(float* x, int M, int n_heads, int head_dim, int rope_dim, const float* freqs, int pos0, Rope dir,
              hipStream_t s);
// row y at position pos0 + y * pos_step (the compressor's latents, one per group; README step 222)
void k_rope_step(float* x, int M, int n_heads, int head_dim, int rope_dim, const float* freqs, int pos0, int pos_step, hipStream_t s);

// ---- hyper-connections (Block.hc_mixes / hc_pre / hc_post, hc_split_sinkhorn) ----

// All of them take M tokens, one block (row) per token, each exactly the single-token
// computation; per token: h [hc][n] (n_flat = hc * n), mixes [(2 + hc) * hc], pre and post
// [hc], comb [hc][hc], x [n].
//
// The start of a sublayer, two results of one reading of h (step 406):
// - mixes[24] = hc_fn . h_flat (from k_gemv_f32, *not* yet scaled by the RMS statistic); this
//   computes rsqrt(mean(h_flat^2) + norm_eps) from h, then pre [hc], post [hc], comb [hc][hc] (src, dst);
// - x = rms(sum_j pre0[j] h[j]) * w, as k_hc_pre_norm: the sublayer's input, by the pre of the sublayer before.
void k_hc_split_pre(const float* h, int n, const float* mixes, const float* scale, const float* base, const float* pre0, const float* w, float norm_eps,
                    float hc_eps, int iters, float* pre, float* post, float* comb, float* x, hipStream_t s, int M = 1);
// x = rms(sum_j pre[j] h[j]) * w   (h: [hc][n])
void k_hc_pre_norm(const float* h, const float* pre, const float* w, int n, float eps, float* x, hipStream_t s, int M = 1);
// x = sum_j pre[j] h[j] without the norm (the final head collapse uses k_rms_norm after);
// pre_stride 0: every token uses the same pre
void k_hc_pre(const float* h, const float* pre, int n, float* x, hipStream_t s, int M = 1, int pre_stride = 4);
// h_out[k] = x * post[k] + sum_j comb[j][k] * h[j]
void k_hc_post(const float* x, const float* h, const float* post, const float* comb, int n, float* h_out, hipStream_t s,
               int M = 1);

// ---- attention ----

// Decode attention of one query (all heads) over the window ring and the selected compressed
// positions (sparse_attn): keys are the ring slots whose position is in (pos - window, pos],
// then comp[topk[i]] for i < K. One softmax over all, with a per-head sink in the denominator.
// scratch: (window + K + 31) / 32 * n_head * (head_dim + 2) floats
// M (<= kAttnMaxTok) tokens of a chunk at positions pos0 .. in one launch (README steps 68, 227): q and o
// [M][n_head][head_dim], token t's K[t] compressed keys topk[t]; each token's result is exactly a
// one-token call's. scratch: M x the one-token size.
constexpr int kAttnMaxTok = 64;  // (8 until step 227: a launch of 8 tokens leaves the die half idle)
void k_attn_decode_m(const float* q, int M, int n_head, int head_dim, const float* ring, int window, int pos0,
                     const float* comp, const int* K, const int* const* topk, const float* sinks, float scale, float* o,
                     float* scratch, hipStream_t s, int ring_n = 0);
// ring: ring_n slots (0: window), position p at slot p mod ring_n (README step 66)
void k_attn_decode(const float* q, int n_head, int head_dim, const float* ring, int window, int pos, const float* comp,
                   const int* topk, int K, const float* sinks, float scale, float* o, float* scratch, hipStream_t s,
                   int ring_n = 0);

// the window KV of one token: slot = fq8(rope(rms(kv) * w)) (rope on the last rope_dim dims)
// M tokens' window KV [M][dim] at positions pos0 .. into their ring slots (pos mod ring_n), each as
// k_kv_finish alone (README step 67)
void k_kv_finish_m(const float* kv, int M, const float* w, int dim, int rope_dim, const float* freqs, int pos0, float eps,
                   float* ring, int ring_n, hipStream_t s);
void k_kv_finish(const float* kv, const float* w, int dim, int rope_dim, const float* freqs, int pos, float eps,
                 float* slot, hipStream_t s);

// ---- indexer ----

// score[c] = sum_h relu(q[h] . keys[c]) * w[h] * wscale for c < n (Indexer.forward, one query)
void k_index_scores(const float* q, int n_head, int dim, const float* keys, int n, const float* w, float wscale,
                    float* score, hipStream_t s);
// The indices of the k largest of score[0..n), in increasing index order (the reference sorts its
// torch.topk indices); ties at the k-th value go to the lower index. Any n (one block: a radix
// select on the scores' bits, then a compaction in index order). k <= n.
void k_topk(const float* score, int n, int k, int* idx, hipStream_t s);
// M queries at positions pos0 .., each with its own (pos + 1) / ratio keys (README step 221): row y of
// q [M][n_head][dim], w [M][n_head], score [M][stride]; k_topk_m: k of each row (every row has more
// than k keys) into idx [M][k]. Every row as the one-query kernels, bit for bit. With the scratch pos, val
// [M][kTopkChunks][k] a long row is selected from in chunks, by more of the die (step 390; null: never)
constexpr int kTopkChunks = 16;
void k_index_scores_m(const float* q, int n_head, int dim, const float* keys, int pos0, int ratio, int M, const float* w,
                      float wscale, float* score, int stride, hipStream_t s);
void k_topk_m(const float* score, int stride, int pos0, int ratio, int k, int M, int* idx, int* pos, float* val, hipStream_t s);
// Candidate blocks (the reference's select_candidate_blocks, one query at decode): blocks of
// `block` positions scored by their best position, the newest (partly filled) block pinned in;
// keep[b] = 1 for the top `topk_blocks` blocks (those with a score above -inf), else 0. bidx: the
// scratch for the selected block indices [topk_blocks], bscore: [n / block + 1].
void k_candidate_blocks(const float* score, int n, int block, int topk_blocks, float* bscore, int* bidx, uint8_t* keep,
                        hipStream_t s);
// score[i] = -inf where keep[i / block] == 0 (a later indexer scores only inside the candidates)
void k_mask_candidates(float* score, int n, int block, const uint8_t* keep, hipStream_t s);
// The first for M queries at positions pos0 .. (step 348), on k_index_scores_m's rows; every query
// has more blocks than topk_blocks. Row y of keep is at keep + y * keep_stride and is zeroed
// whole; bscore: [M][(pos0 + M) / ratio / block + 1], bidx: [M][topk_blocks]. Every row as the
// one-query functions, bit for bit
void k_candidate_blocks_m(const float* score, int stride, int pos0, int ratio, int M, int block, int topk_blocks, float* bscore,
                          int* bidx, uint8_t* keep, size_t keep_stride, hipStream_t s);
// A later indexer's selections inside the candidates (step 389): what k_index_scores, k_mask_candidates and k_topk give for each query,
// bit for bit, with only the candidates' keys scored. keep: the source's rows; idx [M][k]; scratch: blocks [M][topk_blocks],
// score [M][topk_blocks * block]
void k_index_topk_in_candidates_m(const float* q, int n_head, int dim, const float* keys, int pos0, int ratio, int M, const float* w, float wscale,
                                  int block, int topk_blocks, const uint8_t* keep, size_t keep_stride, int k, int* idx, int* blocks,
                                  float* score, hipStream_t s);

// ---- compressor (Compressor.forward, decode) ----

// pooled[d] = sum_i kv_state[i][d] * softmax_i(score_state[i][d]), i < ratio
void k_compress_pool(const float* kv_state, const float* score_state, int ratio, int dim, float* pooled, hipStream_t s);
// G groups, each of ratio consecutive rows of kv and score, into pooled [G][dim]; each as k_compress_pool (README step 222)
void k_compress_pool_m(const float* kv, const float* score, int ratio, int dim, int G, float* pooled, hipStream_t s);

// ---- MoE (Gate, Expert) ----

// scores = sqrt(softplus(logits)); ids = top-k of scores + bias; w = scores[ids] (normalized
// with + 1e-20 if norm), times route_scale. n_expert <= 1024, k <= 8. M tokens in one launch
// (one wave each): logits at + t * n_expert, ids / w at + t * id_stride.
void k_router(const float* logits, const float* bias, int n_expert, int k, bool norm, float route_scale, int* ids,
              float* w, hipStream_t s, int M = 1, int id_stride = 8);
// out = silu(min(gate, lim)) * clamp(up, -lim, lim) * (weight ? *weight : 1)
void k_swiglu(const float* gate, const float* up, float lim, int n, float* out, hipStream_t s);

// ---- engram (Engram.forward), h updated in place ----

// kv: [(hc + 1) * n] = hc keys then the value; gate_w: [hc][n] (q_weight * k_weight)
// M tokens in one launch: token y's stream at h + y * hc * n, its kv at kv + y * (hc + 1) * n
void k_engram(float* h, const float* kv, const float* gate_w, int hc, int n, float eps, hipStream_t s, int M = 1);

// ---- misc ----


// Routed experts split by where they live (expert_pool.h placement). One list per die, plus one
// for the CPU; within a list the router's order is kept.
constexpr int kMoeMaxDies = 4, kMoeMaxK = 6;
struct MoeList {
  int count;
  int ids[kMoeMaxK];    // slots on a die; expert ids for the CPU
  float w[kMoeMaxK];    // routing weights
};
// The expert table, [n_layer][n_expert] ints, says where every routed expert is. Two numbers go
// with it. Both are plain ints and they are different things:
//   a pair key     which expert: the index in the table of a pair (a layer's expert)
//   a table entry  where it is: the die and the slot that hold it, or kOnCpu (no die holds it:
//                  the CPU runs it). A (die, slot) as one number is also how a slot is looked up.
// The two names say which of them an int is; to the compiler they are the same type.
using PairKey = int;
using TableEntry = int;
// a pair and its key, for a model of n_expert experts per layer
struct PairKeys {
  int n_expert;
  constexpr PairKey key(int layer, int expert) const { return layer * n_expert + expert; }
  constexpr int layer(PairKey k) const { return k / n_expert; }
  constexpr int expert(PairKey k) const { return k % n_expert; }
};
constexpr TableEntry kOnCpu = -1;
constexpr bool on_die(TableEntry entry) { return entry >= 0; }
constexpr TableEntry table_entry(int die, int slot) { return die << 16 | slot; }
constexpr int entry_die(TableEntry entry) { return entry >> 16; }
constexpr int entry_slot(TableEntry entry) { return entry & 0xFFFF; }
// table: [n_expert] of this layer, a table_entry each. For token t of M: ids/w at
// + t * kMoeIdStride, lists at + t * kMoeListStride; lists[0..n_dies) are the dies, lists[n_dies]
// the CPU.
constexpr int kMoeIdStride = 8, kMoeListStride = kMoeMaxDies + 1;
// where (optional, [M][kMoeIdStride]): for each token's rank j, the place that runs it (die
// index, n_dies = the CPU) << 8 | its index in that place's list
void k_moe_dispatch(const int* ids, const float* w, int k, const int* table, int n_dies, MoeList* lists, int M, hipStream_t s,
                    int* where = nullptr);
// Placement-invariant sum (PLAN.md "Adaptive expert cache"): out[t] = ((shared[t] + row(t, 0)) +
// row(t, 1)) + ... in router-rank order, where row(t, j) is the expert output that where[t][j]'s
// place computed: place p's rows are compact over the tokens (fp4_moe_canon_rows' layout) at
// rows + p * cap * len.
void k_moe_combine(const float* shared, const float* rows, int cap, const MoeList* lists, const int* where, int k,
                   int M, float* out, int len, hipStream_t s);
// y = a + parts[0] + ... + parts[n - 1] in this order (null parts skipped)
void k_add_parts(const float* a, const float* const* parts, int n, float* y, int len, hipStream_t s);
// y[j][i] = x[i] for j < copies (the embedding into hc copies)
void k_repeat(const float* x, int n, int copies, float* y, hipStream_t s);

// *out = the index of the largest x[i] (the lowest such index on ties, as std::max_element)
void k_argmax(const float* x, int n, int* out, hipStream_t s);
// rows of n: out[r] = the first index of row r's maximum (std::max_element's tie rule; README step 88)
void k_argmax_rows(const float* x, int n, int rows, int* out, hipStream_t s);
// the same with the value, the second greatest (its id: the lowest on a tie; n without one) and the row's hash
// (row_hash.h). The row is a part of a longer one that starts at its column c0: the hash counts from there, the ids do not
struct RowPick { int id; float v; int id2; float v2; uint64_t hash; };
void k_pick_rows(const float* x, int n, int rows, int c0, RowPick* out, hipStream_t s);
// part [M][n] into y [M][stride] from column c0 on
void k_place_cols(const float* part, int n, int M, float* y, int stride, int c0, hipStream_t s);
// y[k] = bf16 table[*row][k] as f32, k < dim (a row picked by a device-side index)
void k_gather_bf16_row(const uint16_t* table, const int* row, int dim, float* y, hipStream_t s);
// the same from a table in the activations' fp8 format (fp8_quant_act's codes, a scale per 32): row *row -> q, sc
void k_gather_fp8_row(const uint8_t* tq, const float* ts, const int* row, int dim, uint8_t* q, float* sc, hipStream_t s);

// ---- small copies without the copy engine (README step 84) ----
// dst <- src, bytes a multiple of 16; either side may be pinned host memory the device can address
// (hipHostMalloc): the GPU's own loads and stores, so the copy does not queue behind the expert
// cache's background loads on the copy engine
void k_copy16(void* dst, const void* src, size_t bytes, hipStream_t s);
