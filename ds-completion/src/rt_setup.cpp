// The runtime's construction (README steps 6, 10, 11 and every buffer added since): the fp8
// file mapped and its matrices uploaded, the small weights uploaded from the model, the rotary
// frequencies, the per-token buffers and the sequence state allocated on the home die, then the
// draft and the experts (setup_experts: the placement loaded onto the dies). And the destructor:
// the last synchronize, the reports of the run, then everything freed. What is allocated here
// is what rt.h declares.
#include "rt.h"

#include "cpu_moe.h"
#include "env.h"
#include "fatal.h"
#include "fp8_gemv.h"
#include "kernels.h"

#include "gguf.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <utility>

#include "rt_internal.h"

// ------------------------------------------------------------------ rotary frequencies
// precompute_freqs_cis, in the reference's fp32 op order

static std::vector<float> rope_freqs(int dim, int original_seq_len, float base, float factor, float beta_fast,
                                     float beta_slow) {
  std::vector<float> f(dim / 2);
  for (int i = 0; i < dim / 2; i++) f[i] = 1.0f / powf(base, (float)(2 * i) / (float)dim);
  if (original_seq_len > 0) {
    auto corrected = [&](double rot) { return dim * log(original_seq_len / (rot * 2 * M_PI)) / (2 * log((double)base)); };
    const int low = std::max((int)floor(corrected(beta_fast)), 0);
    const int high = std::min((int)ceil(corrected(beta_slow)), dim - 1);
    for (int i = 0; i < dim / 2; i++) {
      const float ramp = std::min(1.0f, std::max(0.0f, ((float)i - (float)low) / std::max((float)(high - low), 1e-3f)));
      const float smooth = 1.0f - ramp;
      f[i] = f[i] / factor * (1.0f - smooth) + f[i] * smooth;
    }
  }
  return f;
}

// ------------------------------------------------------------------ construction

Runtime::Runtime(const Model& model, RtOptions options, const std::string& fp8_path)
    : m(model), hp(model.hp), opt(std::move(options)), pairs{model.hp.n_expert} {
  use_home();
  const bool other_die = !opt.placement.empty() && std::any_of(opt.moe_dies.begin(), opt.moe_dies.end(), [&](int d) { return d != opt.gpu; });
  if (opt.split_head && !other_die) throw std::runtime_error("--split-head needs --placement with another die than --gpu's");
  if (env_has("DS_SPLIT_HEAD") && other_die) opt.split_head = true;  // (for running the checks on this path: ignored where it cannot be)
  CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
  CHECK(hipStreamCreateWithFlags(&s_engram, hipStreamNonBlocking));
  CHECK(hipEventCreateWithFlags(&ev_engram, hipEventDisableTiming));
  for (hipEvent_t& e : ev_rows) CHECK(hipEventCreateWithFlags(&e, hipEventDisableTiming));
  mem_devs = {opt.gpu};
  if (!opt.placement.empty())
    for (int d : opt.moe_dies)
      if (std::find(mem_devs.begin(), mem_devs.end(), d) == mem_devs.end()) mem_devs.push_back(d);
  for (int d : mem_devs) {  // create every device's context now, so it is counted first
    CHECK(hipSetDevice(d));
    CHECK(hipFree(nullptr));
  }
  use_home();
  mem_mark("context, other processes");
  // the loaded layers: all of them, or layers 0 .. k (ds-test --layers)
  while (n_run < hp.n_layer && m.layers[n_run].loaded) n_run++;
  if (n_run == 0) throw std::runtime_error("runtime: layer 0 is not loaded");
  for (int L = n_run; L < hp.n_layer; L++)
    if (m.layers[L].loaded) throw std::runtime_error("runtime: the loaded layers must be layers 0 .. k");
  for (int L = 0; L < n_run; L++) has_engram |= m.layers[L].kind.engram >= 0;
  // what the kernels are written for (this model's shapes): another model must fail here, not
  // inside a kernel that assumes them
  if (hp.hc_mult != 4 || hp.n_expert_used > kMoeMaxK || hp.n_embd > 8192 || hp.n_embd % 256 || hp.n_ff_exp % 256)
    throw std::runtime_error("runtime: the kernels need hc_mult 4, at most " + std::to_string(kMoeMaxK) + " experts per token, n_embd <= 8192 and n_embd, n_ff_exp multiples of 256");
  if (!has_head()) fprintf(stderr, "# runtime: layers 0-%d of %d, no head\n", n_run - 1, hp.n_layer);

  // rotary frequencies: window-only layers at rope_base, compressed layers at
  // compress_rope_base with YaRN (as the reference's)
  const auto f_win = rope_freqs(hp.rope_dim, 0, hp.rope_base, 1, 0, 0);
  const auto f_cmp = rope_freqs(hp.rope_dim, hp.yarn_orig_ctx, hp.compress_rope_base, hp.yarn_factor, hp.yarn_beta_fast,
                                hp.yarn_beta_slow);
  const int RD2 = hp.rope_dim / 2;
  freqs_buf = dalloc<float>((size_t)2 * RD2);
  CHECK(hipMemcpy(freqs_buf, f_win.data(), RD2 * sizeof(float), hipMemcpyHostToDevice));
  CHECK(hipMemcpy(freqs_buf + RD2, f_cmp.data(), RD2 * sizeof(float), hipMemcpyHostToDevice));

  // the fp8 weights: the whole data section of fp8pack's GGUF in one device buffer
  gguf_init_params gp = {true, nullptr};
  gguf_context* g = gguf_init_from_file(fp8_path.c_str(), gp);
  if (!g) throw std::runtime_error("cannot read " + fp8_path);
  {
    int fd = open(fp8_path.c_str(), O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0) throw std::runtime_error("cannot open " + fp8_path);
    const size_t off = gguf_get_data_offset(g);
    void* map = mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) throw std::runtime_error("cannot map " + fp8_path);
    // each tensor as in the file, except the weight matrices whose rows fp8_row_stride sets apart
    // (README step 101): those row by row. fp8_off: every tensor's place in the device buffer
    const int64_t nt = gguf_get_n_tensors(g);
    fp8_off.resize(nt);
    std::vector<int> stride(nt, 0);
    std::vector<char> skip(nt, 0);  // a layer that is not loaded: not uploaded
    size_t total = 0;
    for (int64_t i = 0; i < nt; i++) {
      const std::string name = gguf_get_tensor_name(g, i);
      if (name.compare(0, 4, "blk.") == 0) {
        const int L = atoi(name.c_str() + 4);
        skip[i] = L >= n_run;
      }
      fp8_off[i] = total;
      if (skip[i]) continue;
      const bool weight = name.size() > 7 && name.compare(name.size() - 7, 7, ".weight") == 0 &&
                          gguf_find_tensor(g, (name + ".scale").c_str()) >= 0;
      const int K = (int)gguf_get_tensor_ne(g, i)[0], N = (int)gguf_get_tensor_ne(g, i)[1];
      if (weight && fp8_row_stride(K) != K && gguf_get_tensor_size(g, i) == (size_t)N * K) stride[i] = fp8_row_stride(K);
      total += ((stride[i] ? (size_t)N * stride[i] : gguf_get_tensor_size(g, i)) + 63) / 64 * 64;
    }
    CHECK(hipMalloc(&fp8_buf, total + 64));
    std::vector<uint8_t> tmp;
    size_t padded = 0;
    for (int64_t i = 0; i < nt; i++) {
      if (skip[i]) continue;
      const uint8_t* src = (const uint8_t*)map + off + gguf_get_tensor_offset(g, i);
      const size_t sz = gguf_get_tensor_size(g, i);
      if (!stride[i]) {
        CHECK(hipMemcpy((char*)fp8_buf + fp8_off[i], src, sz, hipMemcpyHostToDevice));
        continue;
      }
      const int K = (int)gguf_get_tensor_ne(g, i)[0], N = (int)gguf_get_tensor_ne(g, i)[1];
      tmp.assign((size_t)N * stride[i], 0);
      for (int r = 0; r < N; r++) memcpy(tmp.data() + (size_t)r * stride[i], src + (size_t)r * K, K);
      CHECK(hipMemcpy((char*)fp8_buf + fp8_off[i], tmp.data(), tmp.size(), hipMemcpyHostToDevice));
      padded++;
    }
    munmap(map, st.st_size);
    close(fd);
    fprintf(stderr, "# runtime: %s of fp8 weights on GPU %d (%zu matrices with padded rows)\n", fmt_bytes((double)total).c_str(),
            opt.gpu, padded);
  }
  mem_mark("dense fp8 weights");
  auto fp8w = [&](int L, const char* name) {
    Fp8W w;
    const std::string n = "blk." + std::to_string(L) + "." + name + ".weight";
    const int64_t id = gguf_find_tensor(g, n.c_str()), ids = gguf_find_tensor(g, (n + ".scale").c_str());
    if (id < 0) return w;
    if (ids < 0) throw std::runtime_error("no scale for " + n);
    w.q = (uint8_t*)fp8_buf + fp8_off[id];
    w.s = (uint8_t*)fp8_buf + fp8_off[ids];
    w.K = (int)gguf_get_tensor_ne(g, id)[0];
    w.N = (int)gguf_get_tensor_ne(g, id)[1];
    w.stride = fp8_row_stride(w.K);
    return w;
  };
  // the small weights: device copies of the host tensors (as stored, or converted to f32)
  size_t small_bytes = 0;
  auto upload = [&](const void* src, size_t n) {
    void* p;
    CHECK(hipMalloc(&p, n));
    CHECK(hipMemcpy(p, src, n, hipMemcpyHostToDevice));
    owned.push_back(p);
    small_bytes += n;
    return p;
  };
  auto f32 = [&](const ggml_tensor* t) -> const float* {
    if (!t) return nullptr;
    if (t->type == GGML_TYPE_F32) return (const float*)upload(t->data, ggml_nbytes(t));
    std::vector<float> v(ggml_nelements(t));  // the reference applies these in fp32
    ggml_get_type_traits(t->type)->to_float(t->data, v.data(), v.size());
    return (const float*)upload(v.data(), v.size() * 4);
  };
  auto f32_rows = [&](const ggml_tensor* t, int N, int K) -> const float* {  // rows f32_row_stride(K) apart
    if (!t) return nullptr;
    const int ST = f32_row_stride(K);
    std::vector<float> v((size_t)N * K), p((size_t)N * ST, 0.0f);
    if (t->type == GGML_TYPE_F32) memcpy(v.data(), t->data, v.size() * 4);
    else ggml_get_type_traits(t->type)->to_float(t->data, v.data(), v.size());
    for (int r = 0; r < N; r++) memcpy(&p[(size_t)r * ST], &v[(size_t)r * K], (size_t)K * 4);
    return (const float*)upload(p.data(), p.size() * 4);
  };
  auto bf16 = [&](const ggml_tensor* t) -> const uint16_t* {
    if (!t) return nullptr;
    if (t->type != GGML_TYPE_BF16) throw std::runtime_error(std::string("expected bf16: ") + t->name);
    return (const uint16_t*)upload(t->data, ggml_nbytes(t));
  };

  W.resize(hp.n_layer);
  for (int L = 0; L < hp.n_layer; L++) {
    const Layer& l = m.layers[L];
    if (!l.loaded) continue;
    LayerW& w = W[L];
    w.q_a = fp8w(L, "attn_q_a");
    w.q_b = fp8w(L, "attn_q_b");
    w.kv = fp8w(L, "attn_kv");
    w.out_a = fp8w(L, "attn_output_a");
    w.out_b = fp8w(L, "attn_output_b");
    w.idx_q_b = fp8w(L, "indexer.attn_q_b");
    w.gate_sh = fp8w(L, "ffn_gate_shexp");
    w.up_sh = fp8w(L, "ffn_up_shexp");
    w.down_sh = fp8w(L, "ffn_down_shexp");
    w.engram_kv = fp8w(L, "engram_kv");
    if (!w.q_a.q || !w.out_b.q || !w.down_sh.q) throw std::runtime_error("fp8 file lacks layer " + std::to_string(L));
    w.attn_norm = f32(l.attn_norm);
    w.q_a_norm = f32(l.q_a_norm);
    w.kv_norm = f32(l.kv_norm);
    w.sinks = f32(l.sinks);
    w.ffn_norm = f32(l.ffn_norm);
    w.gate_inp = f32_rows(l.gate_inp, hp.n_expert, hp.n_embd);
    w.gate_bias = f32(l.gate_bias);
    w.hc_attn_fn = f32(l.hc_attn_fn);
    w.hc_attn_base = f32(l.hc_attn_base);
    w.hc_attn_scale = f32(l.hc_attn_scale);
    w.hc_ffn_fn = f32(l.hc_ffn_fn);
    w.hc_ffn_base = f32(l.hc_ffn_base);
    w.hc_ffn_scale = f32(l.hc_ffn_scale);
    w.cmp_kv = f32_rows(l.cmp_kv, hp.head_dim, hp.n_embd);  // bf16 in the file; the compressor pools in fp32
    w.cmp_gate = f32_rows(l.cmp_gate, hp.head_dim, hp.n_embd);
    w.cmp_norm = f32(l.cmp_norm);
    w.idx_k = f32(l.idx_k);
    w.idx_k_norm = f32(l.idx_k_norm);
    w.idx_proj = bf16(l.idx_proj);
    w.engram_gate = f32(l.engram_gate);
    w.freqs = freqs_buf + (l.kind.ratio ? RD2 : 0);
  }
  gguf_free(g);
  if (has_head()) {  // without the last layer there is no use for the 1.3 GB head
    if (!opt.split_head) out_w = bf16(m.output);  // (else its rows go to the dies: setup_experts)
    out_norm = f32(m.output_norm);
  }
  fprintf(stderr, "# runtime: %s of small weights on GPU %d\n", fmt_bytes((double)small_bytes).c_str(), opt.gpu);
  mem_mark("small weights (rotary, embeddings, head, norms, ...)");
  cpu_moe.reset(new CpuMoeKernel(hp.n_embd, hp.n_ff_exp, hp.n_expert_used, opt.n_threads));

  const int E = hp.n_embd, HC = hp.hc_mult, HD = hp.head_dim, NH = hp.n_head;
  // per-token buffers hold a whole chunk: [kChunk][...]
  const int C = kChunk;
  h = dalloc<float>((size_t)C * E * HC);
  h2 = dalloc<float>((size_t)C * E * HC);
  pre = dalloc<float>((size_t)C * HC);
  a_pre = dalloc<float>((size_t)C * HC);
  a_post = dalloc<float>((size_t)C * HC);
  a_comb = dalloc<float>((size_t)C * HC * HC);
  f_pre = dalloc<float>((size_t)C * HC);
  f_post = dalloc<float>((size_t)C * HC);
  f_comb = dalloc<float>((size_t)C * HC * HC);
  mixes = dalloc<float>((size_t)C * (2 + HC) * HC);
  x = dalloc<float>((size_t)C * E);
  t1 = dalloc<float>((size_t)C * hp.q_lora);
  qr = dalloc<float>((size_t)C * hp.q_lora);
  q = dalloc<float>((size_t)C * NH * HD);
  kvv = dalloc<float>((size_t)C * HD);
  o = dalloc<float>((size_t)C * NH * HD);
  oa = dalloc<float>((size_t)C * hp.o_groups * hp.o_lora);
  y = dalloc<float>((size_t)C * E);
  ysh = dalloc<float>((size_t)C * E);
  canon_rows = dalloc<float>((size_t)(kMoeMaxDies + 1) * C * hp.n_expert_used * E);
  canon_where = dalloc<int>((size_t)C * kMoeIdStride);
  logits_d = dalloc<float>((size_t)DSpark::kMaxChunk * hp.n_vocab);  // only verify chunks get logits
  next_d = dalloc<RowPick>(DSpark::kMaxChunk);  // their greatest ones (README step 88)
  partial = dalloc<float>((size_t)kSplitMax * std::max(hp.n_vocab, 32768));
  A = {dalloc<uint8_t>((size_t)C * NH * HD), dalloc<float>((size_t)C * NH * HD / 32)};
  B = {dalloc<uint8_t>((size_t)C * NH * HD), dalloc<float>((size_t)C * NH * HD / 32)};
  cmp_kvn = dalloc<float>((size_t)C * HD);  // a chunk's rows (README step 97)
  cmp_sc = dalloc<float>((size_t)C * HD);
  lat = dalloc<float>(HD);
  ik = dalloc<float>(hp.idx_dim);
  lat_m = dalloc<float>((size_t)C * HD);  // a unit's groups at once (README step 222)
  ik_m = dalloc<float>((size_t)C * hp.idx_dim);
  iq = dalloc<float>((size_t)hp.idx_heads * hp.idx_dim);
  iw = dalloc<float>(hp.idx_heads);
  iscore = dalloc<float>(opt.max_ctx);  // one indexer's scores: up to max_ctx compressed positions (ratio 1)
  // a slice of a prompt unit's queries at once (README step 221)
  idx_m_floats = std::max<size_t>(opt.max_ctx, (size_t)1 << 22);
  iscore_m = dalloc<float>(idx_m_floats);
  iq_m = dalloc<float>((size_t)kIdxSlice * hp.idx_heads * hp.idx_dim);
  iw_m = dalloc<float>((size_t)kIdxSlice * hp.idx_heads);
  itop_pos = dalloc<int>((size_t)kIdxSlice * kTopkChunks * hp.idx_topk);
  itop_val = dalloc<float>((size_t)kIdxSlice * kTopkChunks * hp.idx_topk);
  if (hp.cand_source >= 0) {
    const size_t nb = (size_t)opt.max_ctx / hp.cand_block + 1;
    cand_keep = dalloc<uint8_t>((size_t)C * nb);
    cand_bscore = dalloc<float>(nb);
    cand_bidx = dalloc<int>(hp.cand_topk_blocks);
    cand_bscore_m = dalloc<float>((size_t)kIdxSlice * nb);
    cand_bidx_m = dalloc<int>((size_t)kIdxSlice * hp.cand_topk_blocks);
    for (int L = 0; L < hp.n_layer; L++)  // consumers mask positions in the source's coordinates
      if (m.layers[L].loaded && m.layers[L].kind.uses_cands && hp.compress_ratios[L] != hp.compress_ratios[hp.cand_source])
        throw std::runtime_error("runtime: a candidate consumer with another compression ratio than its source");
  }
  gate = dalloc<float>((size_t)C * hp.n_ff_exp);
  up = dalloc<float>((size_t)C * hp.n_ff_exp);
  act = dalloc<float>((size_t)C * hp.n_ff_exp);
  router_logits = dalloc<float>((size_t)C * hp.n_expert);
  {  // device + pinned host staging of the routed experts' inputs, one contiguous block each
    moe_lists_bytes = (size_t)C * kMoeListStride * sizeof(MoeList);
    const size_t bytes = moe_block_bytes(C);
    char* d = dalloc<char>(bytes);
    char* hm;
    CHECK(hipHostMalloc((void**)&hm, bytes, 0));
    d_moe = {(MoeList*)d, (float*)(d + moe_lists_bytes)};
    h_moe = {(MoeList*)hm, (float*)(hm + moe_lists_bytes)};
  }
  rw = dalloc<float>((size_t)C * kMoeIdStride);
  rids = dalloc<int>((size_t)C * kMoeIdStride);
  att_scratch = dalloc<float>((size_t)kAttnMaxTok * ((hp.window + hp.idx_topk + 31) / 32) * NH * (HD + 2));  // step 68
  const size_t n_erows = std::max<size_t>(2, hp.engram_layers.size()) * C * hp.engram_cols() * hp.engram_dim;  // (the layer path: two chunks, unit_rows)
  erows = dalloc<float>(n_erows);  // [slot][token][rows]
  ekv = dalloc<float>((size_t)C * E * (HC + 1));
  {
    std::vector<int> v(opt.max_ctx);
    for (int i = 0; i < (int)v.size(); i++) v[i] = i;
    iota = dalloc<int>(v.size());
    CHECK(hipMemcpy(iota, v.data(), v.size() * 4, hipMemcpyHostToDevice));
  }
  for (int L : hp.index_source_layers)
    if (L < hp.n_layer && m.layers[L].loaded) topk_buf[L] = dalloc<int>((size_t)C * hp.idx_topk);
  attn_check = env_has("DS_ATTN_CHECK");  // README step 68
  idx_check = env_has("DS_IDX_CHECK");
  idx_cands_unit = !env_has("DS_IDX_CANDS_ONE");
  if (const char* e = getenv("DS_PREFILL_MARGIN")) prefill_margin = std::max(0, atoi(e));
  engram_one = env_has("DS_ENGRAM_ONE");
  refill_wait = env_has("DS_REFILL_WAIT");
  cache_adopt = !env_has("DS_CACHE_NO_ADOPT");
  if (const char* v = getenv("DS_LOAD_COST")) load_shared_cost = atof(v);
  cmp_check = env_has("DS_CMP_CHECK");
  mem_mark("activations and scratch (sized for 512-token chunks)");
  // the sequence state, zeroed (masked-out slots must hold finite values: 0 x NaN would leak)
  S.resize(hp.n_layer);
  // the window ring: the window plus a chunk, so a chunk writes no position its tokens still need
  // and a rejected draft's writes land on positions no window reads again (README step 66)
  ring_n = hp.window + kChunk;
  for (int L = 0; L < hp.n_layer; L++) {
    const LayerKind& k = m.layers[L].kind;
    if (!m.layers[L].loaded) continue;
    S[L].win = dalloc<float>((size_t)ring_n * HD);
    if (k.kv_source) {
      const int r = k.ratio;
      if (r > 1) {
        S[L].cmp_kv = dalloc<float>((size_t)r * HD);
        S[L].cmp_score = dalloc<float>((size_t)r * HD);
      }
      S[L].comp = dalloc<float>((size_t)opt.max_ctx / r * HD);
      S[L].idx_k = dalloc<float>((size_t)opt.max_ctx / r * hp.idx_dim);
    }
  }
  CHECK(hipHostMalloc(&h_yr, (size_t)C * hp.n_expert_used * E * 4, 0));  // the CPU's rows
  {  // k_copy16 reads pinned buffers by their host pointers (README step 84): they must be the device's too
    void* dp = nullptr;
    CHECK(hipHostGetDevicePointer(&dp, h_yr, 0));
    if (dp != (void*)h_yr) throw std::runtime_error("pinned host memory: device pointer differs from the host pointer");
  }
  CHECK(hipHostMalloc(&h_erows, n_erows * 4, 0));
  CHECK(hipEventCreateWithFlags(&ev_staged, hipEventDisableTiming));

  mem_mark("sequence state: window, compressed KV, indexer keys (--max-ctx)");
  if (!opt.dspark.empty() && !has_head()) throw std::runtime_error("runtime: the draft needs the last layers and the head");
  if (!opt.dspark.empty()) {  // before the pools take the rest
    // with an expert pool on the home die the draft's routed experts go into its slots (setup_experts)
    const bool home_pool = !opt.placement.empty() && std::count(opt.moe_dies.begin(), opt.moe_dies.end(), opt.gpu) > 0;
    dspark.reset(new DSpark(*this, opt.dspark, home_pool));
  }
  mem_mark("draft (DSpark)");
  alloc_request_buffers();
  mem_mark("for requests: the marks' copies, verify's backups, the prompt's stages");
  setup_experts();

  // the per-token buffers, for addressing half a chunk (set_half); h / h2 are kept per half
  {
    const int KE = hp.n_expert_used;
    auto add = [&](void* p, size_t bytes) { tok_ptrs.push_back({(void**)p, bytes}); };
    for (float** p : {&pre, &a_pre, &a_post, &f_pre, &f_post}) add(p, (size_t)HC * 4);
    for (float** p : {&a_comb, &f_comb}) add(p, (size_t)HC * HC * 4);
    add(&mixes, (size_t)(2 + HC) * HC * 4);
    for (float** p : {&x, &y, &ysh}) add(p, (size_t)E * 4);
    for (float** p : {&t1, &qr}) add(p, (size_t)hp.q_lora * 4);
    for (float** p : {&q, &o}) add(p, (size_t)NH * HD * 4);
    add(&kvv, (size_t)HD * 4);
    add(&oa, (size_t)hp.o_groups * hp.o_lora * 4);
    for (float** p : {&gate, &up, &act}) add(p, (size_t)hp.n_ff_exp * 4);
    add(&router_logits, (size_t)hp.n_expert * 4);
    add(&rw, (size_t)kMoeIdStride * 4);
    add(&rids, (size_t)kMoeIdStride * 4);
    add(&ekv, (size_t)E * (HC + 1) * 4);
    add(&erows, (size_t)hp.engram_cols() * hp.engram_dim * 4);
    add(&d_moe.lists, (size_t)kMoeListStride * sizeof(MoeList));
    add(&h_moe.lists, (size_t)kMoeListStride * sizeof(MoeList));
    add(&d_moe.x, (size_t)E * 4);
    add(&h_moe.x, (size_t)E * 4);
    add(&h_yr, (size_t)KE * E * 4);
    add(&canon_rows, (size_t)KE * E * 4);
    add(&canon_where, (size_t)kMoeIdStride * 4);
    add(&d_route, (size_t)hp.n_layer * 16 * 4);  // null unless --log-routing
    for (Die& d : dies) {
      add(&d.d_y, (size_t)KE * E * 4);
      add(&d.h_y, (size_t)KE * E * 4);
    }
    if (dspark) add(&dspark->hid_chunk, dspark->target_layers.size() * (size_t)E * 4);
    // half 0 uses the events above, half 1 its own
    half_ev[0] = {ev_staged, ev_dispatched, ev_local, {}};
    half_ev[1] = {nullptr, nullptr, nullptr, {}};
    auto ev = [&]() { hipEvent_t e; CHECK(hipEventCreateWithFlags(&e, hipEventDisableTiming)); return e; };
    half_ev[1].staged = ev();
    if (ev_dispatched) half_ev[1].dispatched = ev();
    if (ev_local) half_ev[1].local = ev();
    for (Die& d : dies) {
      use(d);
      half_ev[0].done.push_back(d.done);
      half_ev[1].done.push_back(d.done ? ev() : nullptr);
    }
    use_home();
  }
  mem_mark("cache and loader staging, the rest");
  mem_report();
}

// The placement's top pairs into the dies' free memory (after everything else is allocated),
// one loader thread per die, and the [layer][expert] table the dispatch kernel reads.
void Runtime::setup_experts() {
  if (opt.placement.empty()) return;
  const int E = hp.n_embd, F = hp.n_ff_exp, X = hp.n_expert;
  if ((int)opt.moe_dies.size() > kMoeMaxDies) throw std::runtime_error("at most 4 dies for experts");
  dies.resize(opt.moe_dies.size());
  for (size_t i = 0; i < dies.size(); i++) {  // per-die buffers first, then measure what is left
    Die& d = dies[i];
    d.dev = opt.moe_dies[i];
    use(d);
    CHECK(hipMalloc(&d.scratch, fp4_moe_canon_rows_scratch_bytes(E, F, kMoeMaxK, kChunk)));
    const size_t y_rows = (size_t)kChunk * kMoeMaxK;  // one row per expert
    if (!is_home(d)) {
      CHECK(hipStreamCreateWithFlags(&d.st, hipStreamNonBlocking));
      CHECK(hipEventCreateWithFlags(&d.done, hipEventDisableTiming));
      CHECK(hipEventCreateWithFlags(&d.done_more, hipEventDisableTiming));

      CHECK(hipMalloc(&d.d_in, moe_block_bytes(kChunk)));
      CHECK(hipMalloc(&d.d_y, y_rows * E * 4));
      CHECK(hipHostMalloc(&d.h_y, y_rows * E * 4, 0));
    }
    use_home();
  }
  CHECK(hipStreamCreateWithFlags(&s_local, hipStreamNonBlocking));
  CHECK(hipEventCreateWithFlags(&ev_dispatched, hipEventDisableTiming));
  CHECK(hipEventCreateWithFlags(&ev_local, hipEventDisableTiming));
  if (const char* e = getenv("DS_EARLY_ROWS")) early_rows_per_tok = std::max(1, atoi(e));  // tests: 1 forces second copies
  CHECK(hipStreamCreateWithFlags(&s_gather, hipStreamNonBlocking));
  // A copy now, before any on the main stream, so that this stream keeps a copy engine of its own (setup_shared_away has the
  // rule). When a short request came first the main stream kept it, and in a long prompt the rows of two dies waited on one
  // engine behind the next unit's x, for a whole front: 61 s, not 54, for 30,507 tokens (step 380).
  CHECK(hipMemcpyAsync(d_moe.x, h_moe.x, (size_t)std::min(kChunk, 64) * E * 4, hipMemcpyHostToDevice, s_gather));
  CHECK(hipStreamSynchronize(s_gather));
  CHECK(hipEventCreateWithFlags(&ev_gathered, hipEventDisableTiming));
  for (hipEvent_t* e : {&ev_combined, &ev_rows_home}) {
    CHECK(hipEventCreateWithFlags(e, hipEventDisableTiming));
    CHECK(hipEventRecord(*e, s));
  }
  for (Die& d : dies)  // (the home die's event: recorded on its gather stream, waited for on the die's)
    if (d.st) {
      CHECK(hipEventCreateWithFlags(&d.taken, hipEventDisableTiming));
      CHECK(hipEventRecord(d.taken, s));
    }
  rows_side = !env_has("DS_ROWS_MAIN_STREAM");
  setup_shared_away();
  mem_mark("expert path buffers (per die: scratch, staging)");
  if (opt.split_head && has_head()) {  // before the pools take the rest
    if (m.output->type != GGML_TYPE_BF16) throw std::runtime_error("expected bf16: the output head");
    std::vector<std::pair<int, hipStream_t>> on = {{opt.gpu, s}};
    for (const Die& d : dies)
      if (d.st) on.emplace_back(d.dev, d.st);  // (a die's experts of a step are done when its head starts)
    split_head.reset(new SplitHead((const uint16_t*)m.output->data, hp.n_vocab, E, DSpark::kMaxChunk, on, s_gather));
    fprintf(stderr, "# runtime: the output head's rows split over %zu dies\n", on.size());
    mem_mark("output head, split over the dies");
  }
  std::vector<int> cap;
  cap.reserve(dies.size());
  // the home die's pool also holds the draft's experts, after the main model's slots
  const int n_draft = dspark ? dspark->pool_slots() : 0;
  for (const Die& d : dies) {
    const int fit = pool_slots_that_fit(d.dev, E, F, (size_t)(opt.reserve_gb * 1e9)), draft = is_home(d) ? n_draft : 0;
    if (fit < draft)  // (they are not optional: without this the pool would take them from the reserve)
      throw std::runtime_error("--reserve-gb: with that much left free GPU " + std::to_string(d.dev) + " has room for " + std::to_string(fit) +
                               " experts, and the draft alone needs " + std::to_string(draft));
    cap.push_back(fit - draft);
  }
  std::vector<bool> loaded(hp.n_layer);
  for (int L = 0; L < hp.n_layer; L++) loaded[L] = m.layers[L].loaded;
  placement = place_experts(read_placement(opt.placement), hp.n_layer, X, cap, loaded);
  auto t0 = Clock::now();
  std::vector<std::thread> th;
  std::vector<std::string> errors(dies.size());
  for (size_t i = 0; i < dies.size(); i++)
    th.emplace_back([&, i] {
      try {
        Die& d = dies[i];
        d.pool = pool_create(d.dev, placement.used[i] + (is_home(d) ? n_draft : 0), E, F);
        use(d);
        hipStream_t ls;
        CHECK(hipStreamCreate(&ls));
        for (int L = 0; L < hp.n_layer; L++)
          for (int e = 0; e < X; e++) {
            if (placement.at(L, e) != (int)i) continue;
            const Layer& l = m.layers[L];
            auto ex = [&](const ggml_tensor* t) { return (const char*)t->data + (size_t)e * t->nb[2]; };
            pool_load(d.pool, placement.slot[(size_t)L * X + e], ex(l.gate_exps), ex(l.up_exps), ex(l.down_exps), ls);
          }
        CHECK(hipStreamSynchronize(ls));
        CHECK(hipStreamDestroy(ls));
      } catch (const std::exception& ex) {
        errors[i] = ex.what();
      }
    });
  for (auto& t : th) t.join();
  for (auto& e : errors) if (!e.empty()) throw std::runtime_error("expert upload: " + e);
  use_home();
  if (n_draft > 0)
    for (size_t i = 0; i < dies.size(); i++)
      if (is_home(dies[i])) dspark->load_experts(dies[i].pool, placement.used[i]);
  mem_mark("expert slots");
  std::vector<TableEntry>& table = h_table;
  table.assign((size_t)hp.n_layer * X, kOnCpu);
  size_t n_gpu = 0;
  for (size_t k = 0; k < table.size(); k++) {
    table[k] = placement.die[k] < 0 ? kOnCpu : table_entry(placement.die[k], placement.slot[k]);
    n_gpu += placement.die[k] >= 0;
  }
  d_table = dalloc<int>(table.size());
  upload_table();
  if (!opt.expert_log.empty()) {  // --log-experts (src/expert_log.h): the pools' sizes, then what the placement put where
    static ExpertLog log;
    log.f = fopen(opt.expert_log.c_str(), "w");
    if (!log.f) throw std::runtime_error("cannot write " + opt.expert_log);
    g_expert_log = &log;
    for (size_t i = 0; i < dies.size(); i++) log.ev("pool", (int)i, dies[i].pool.n_slots, dies[i].dev, is_home(dies[i]) ? n_draft : 0, is_home(dies[i]) ? "home" : "");
    for (size_t k = 0; k < table.size(); k++)
      if (placement.die[k] >= 0) log.ev("place", placement.die[k], placement.slot[k], pairs.layer((int)k), pairs.expert((int)k));
  }
  fprintf(stderr, "# runtime: %zu experts (%.1f%% of the loaded layers' pairs) on GPUs", n_gpu,
          100.0 * n_gpu / (std::count(loaded.begin(), loaded.end(), true) * X));
  for (size_t i = 0; i < dies.size(); i++) fprintf(stderr, "%s%d: %d", i ? ", " : " (", dies[i].dev, placement.used[i]);
  fprintf(stderr, "), loaded in %.1f s\n", ms_since(t0) / 1000);
  if (opt.cache_loads > 0) {
    std::vector<ExpertPool*> pools;
    pools.reserve(dies.size());
    for (Die& d : dies) pools.push_back(&d.pool);
    int home_die = -1;  // the home die (its index in dies) keeps its startup experts (README step 86)
    for (size_t i = 0; i < dies.size(); i++)
      if (is_home(dies[i])) home_die = (int)i;
    cache.reset(new ExpertCache(m, pools, h_table, d_table, X,
                                {opt.cache_loads, opt.cache_period, opt.cache_window, opt.cache_wait, opt.cache_min, home_die}));
    fprintf(stderr, "# expert cache: up to %.0f loads/s, rebalance every %d tokens over the last %d\n", opt.cache_loads,
            opt.cache_period, opt.cache_window);
    use_home();
  }
}

Runtime::~Runtime() {
  fatal_phase("runtime: the last synchronize, trace and reports");
  (void)hipStreamSynchronize(s);
  trace_write();
  prompt_loads.loader.reset();  // its threads, before the pools they load into
  if (attn_check)
    fprintf(stderr, "# attention check (README step 68): %ld launches, %ld tokens, %ld differ from one-token launches\n",
            attn_check_calls, attn_check_tokens, attn_check_bad);
  if (cmp_check)
    fprintf(stderr, "# DS_CMP_CHECK: %ld units (%ld groups) of the compressor against the tokens one by one, %ld units differ\n", cmp_check_units, cmp_check_groups, cmp_check_bad);
  if (idx_check)
    fprintf(stderr, "# DS_IDX_CHECK: %ld queries of prompt units against one-query launches (%ld with candidate blocks, %ld of the source's masks compared), %ld selections or masks differ\n",
            idx_check_tokens, idx_check_cands, idx_check_masks, idx_check_bad);
  if (n_gather_dies)
    fprintf(stderr, "# short forwards: %ld of %ld (die, layer) results needed a second copy (%d rows per token in the first)\n",
            n_gather_more, n_gather_dies, early_rows_per_tok);
  if (cache) {
    const ExpertCache::Stats cs = cache->stats();
    fprintf(stderr, "# expert cache: %ld rebalances, %ld swaps planned, %ld loads started, %ld published\n", cs.rebalances,
            cs.swaps_planned, cs.loads_started, cs.loads_published);
    fatal_phase("runtime: the expert cache and its loader");
    cache.reset();
  }
  if (profile) {
    long tot = 0;
    for (auto& row : miss_hist) for (auto& c : row) tot += c.n;
    if (tot) {
      static const char* mn[4] = {"1", "2-3", "4-6", "7+"};
      static const char* dn[7] = {"0", "1", "2", "3", "4", "5-7", "8+"};
      fprintf(stderr, "# CPU experts per layer (generation): tokens in the forward, distinct CPU experts: layers, mean pairs, "
              "CPU ms, the GPU's wait ms (mean per layer)\n");
      for (int a = 0; a < 4; a++)
        for (int b = 0; b < 7; b++) {
          const MissCell& c = miss_hist[a][b];
          if (!c.n) continue;
          fprintf(stderr, "#   %3s tokens, %3s experts: %6ld layers (%4.1f%%), %5.2f pairs, CPU %6.3f ms, GPU waits %6.3f ms\n", mn[a], dn[b],
                  c.n, 100.0 * c.n / tot, (double)c.pairs / c.n, c.cpu_ms / c.n, c.wait_ms / c.n);
        }
    }
  }
  if (profile && cpu_moe && cpu_moe->bstats.calls) {
    const auto& b = cpu_moe->bstats;
    fprintf(stderr, "# CPU experts, batched: %ld calls, %ld pairs over %ld experts (by tokens: 1 %ld, 2-3 %ld, 4-7 %ld, 8-15 %ld, 16+ %ld); "
            "ms: prep %.0f inputs %.0f gate_up %.0f act %.0f down %.0f (%.3f ms per pair)\n",
            b.calls, b.pairs, b.experts, b.by_tokens[0], b.by_tokens[1], b.by_tokens[2], b.by_tokens[3], b.by_tokens[4], b.prep,
            b.inputs, b.gate_up, b.act, b.down, (b.prep + b.inputs + b.gate_up + b.act + b.down) / b.pairs);
  }
  fatal_phase("runtime: the draft");
  dspark.reset();
  split_head.reset();  // before the streams it uses
  fatal_phase("runtime: the CPU expert kernel");
  cpu_moe.reset();
  fatal_phase("runtime: the dies' pools, buffers and streams");
  for (Die& d : dies) {
    (void)hipSetDevice(d.dev);
    if (d.st) (void)hipStreamSynchronize(d.st);
    for (const SharedAway::OnDie& p : sh.on)
      if (&dies[p.die] == &d)
        for (void* q : {(void*)p.w[0], (void*)p.w[1], (void*)p.a.q, (void*)p.a.s, (void*)p.b.q, (void*)p.b.s, (void*)p.gate, (void*)p.up, (void*)p.act, (void*)p.y}) (void)hipFree(q);
    pool_free(d.pool);
    (void)hipSetDevice(d.dev);
    (void)hipFree(d.scratch);
    if (d.st) {
      (void)hipEventDestroy(d.done_more);
      if (d.taken) (void)hipEventDestroy(d.taken);
      (void)hipFree(d.d_in);
      (void)hipFree(d.d_y);
      (void)hipHostFree(d.h_y);
      (void)hipEventDestroy(d.done);
      (void)hipStreamDestroy(d.st);
    }
    (void)hipSetDevice(opt.gpu);
  }
  fatal_phase("runtime: the home die's streams, events and buffers");
  (void)hipSetDevice(opt.gpu);
  for (void* q : {(void*)sh.h_w, (void*)sh.h_y})
    if (q) (void)hipHostFree(q);
  if (d_table) (void)hipFree(d_table);
  if (s_local) {
    (void)hipStreamSynchronize(s_local);
    (void)hipStreamDestroy(s_local);
    (void)hipEventDestroy(ev_dispatched);
    (void)hipEventDestroy(ev_local);
  }
  if (gather_thr.joinable()) {
    {
      std::lock_guard<std::mutex> lk(gather_mu);
      gather_stop = true;
    }
    gather_cv.notify_one();
    gather_thr.join();
  }
  if (s_gather) {
    (void)hipStreamSynchronize(s_gather);
    (void)hipStreamDestroy(s_gather);
    (void)hipEventDestroy(ev_gathered);
    (void)hipEventDestroy(ev_combined);
    (void)hipEventDestroy(ev_rows_home);
  }
  (void)hipEventDestroy(ev_staged);
  for (auto& [L, p] : cmp_rows) (void)hipFree(p);
  for (auto& [L, p] : cmp_backup) (void)hipFree(p);
  if (route_log) fclose(route_log);
  if (d_route) (void)hipFree(d_route);
  for (void* p : owned) (void)hipFree(p);
  for (const LayerState& st : S)
    for (float* p : {st.win, st.cmp_kv, st.cmp_score, st.comp, st.idx_k}) if (p) (void)hipFree(p);
  for (void* p : {(void*)h, (void*)h2, (void*)pre, (void*)a_pre, (void*)a_post, (void*)a_comb, (void*)f_pre, (void*)f_post,
                  (void*)f_comb, (void*)mixes, (void*)x, (void*)t1, (void*)qr, (void*)q, (void*)kvv, (void*)o, (void*)oa,
                  (void*)y, (void*)ysh, (void*)canon_rows, (void*)canon_where, (void*)logits_d, (void*)next_d, (void*)partial, (void*)A.q, (void*)A.s, (void*)B.q, (void*)B.s, (void*)cmp_kvn,
                  (void*)cmp_sc, (void*)lat, (void*)ik, (void*)iq, (void*)iw, (void*)iscore, (void*)iscore_m, (void*)iq_m, (void*)iw_m, (void*)itop_pos, (void*)itop_val, (void*)lat_m, (void*)ik_m, (void*)cand_keep, (void*)cand_bscore, (void*)cand_bidx, (void*)cand_bscore_m, (void*)cand_bidx_m, (void*)idx_check_keep, (void*)gate, (void*)up,
                  (void*)act, (void*)router_logits, (void*)d_moe.lists, (void*)rw, (void*)rids, (void*)att_scratch, (void*)erows, (void*)ekv, (void*)iota,
                  fp8_buf, (void*)freqs_buf})
    (void)hipFree(p);
  for (auto& [L, p] : topk_buf) (void)hipFree(p);
  for (void* p : {(void*)h_moe.lists, (void*)h_yr, (void*)h_erows}) (void)hipHostFree(p);
  for (void* p : {(void*)carry.h, (void*)carry.pre, (void*)carry.cand})
    if (p) (void)hipHostFree(p);
  for (auto& [L, p] : carry.topk) (void)hipHostFree(p);
  if (carry.st) {
    (void)hipStreamSynchronize(carry.st);
    for (void* p : {(void*)carry.in[0], (void*)carry.in[1], (void*)carry.out[0], (void*)carry.out[1], (void*)carry.pre_in[0], (void*)carry.pre_in[1],
                    (void*)carry.pre_out[0], (void*)carry.pre_out[1], (void*)carry.topk_in[0], (void*)carry.topk_in[1]})
      if (p) (void)hipFree(p);
    for (hipEvent_t* evs : {carry.ev_in, carry.ev_taken, carry.ev_out, carry.ev_left})
      for (int i = 0; i < 2; i++) (void)hipEventDestroy(evs[i]);
    (void)hipStreamDestroy(carry.st);
  }
  for (hipEvent_t e : ev_pool) (void)hipEventDestroy(e);
  (void)hipStreamDestroy(s);
  (void)hipStreamSynchronize(s_engram);
  (void)hipStreamDestroy(s_engram);
  (void)hipEventDestroy(ev_engram);
  for (hipEvent_t e : ev_rows) (void)hipEventDestroy(e);
  fatal_phase("runtime: destroyed its GPU objects (members left)");
}
