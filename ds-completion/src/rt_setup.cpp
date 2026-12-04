// The runtime's construction (README steps 6, 10, 11 and every buffer added since): the fp8
// file mapped and its matrices uploaded, the small weights uploaded from the model, the rotary
// frequencies, the sequence state and the per-token buffers allocated on the home die, then the
// experts (setup_experts, rt.cpp) and the draft. What is allocated here is what rt.h declares.
#include "rt.h"

#include "cpu_moe.h"
#include "env.h"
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
    : m(model), hp(model.hp), opt(std::move(options)) {
  use_home();
  CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
  CHECK(hipStreamCreateWithFlags(&s_engram, hipStreamNonBlocking));
  CHECK(hipEventCreateWithFlags(&ev_engram, hipEventDisableTiming));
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
    out_w = bf16(m.output);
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
  yr = dalloc<float>((size_t)C * E);
  if (opt.canon) {
    canon_rows = dalloc<float>((size_t)(kMoeMaxDies + 1) * C * hp.n_expert_used * E);
    canon_where = dalloc<int>((size_t)C * kMoeIdStride);
  }
  logits_d = dalloc<float>((size_t)DSpark::kMaxChunk * hp.n_vocab);  // only verify chunks get logits
  next_d = dalloc<int>(DSpark::kMaxChunk);  // their argmax (README step 88)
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
  if (hp.cand_source >= 0) {
    const size_t nb = (size_t)opt.max_ctx / hp.cand_block + 1;
    cand_keep = dalloc<uint8_t>((size_t)C * nb);
    cand_bscore = dalloc<float>(nb);
    cand_bidx = dalloc<int>(hp.cand_topk_blocks);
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
  erows = dalloc<float>((size_t)hp.engram_layers.size() * C * hp.engram_cols() * hp.engram_dim);  // [slot][token][rows]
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
  cmp_check = env_has("DS_CMP_CHECK");
  cmp_per_token = env_has("DS_CMP_PER_TOKEN");
  idx_per_token = env_has("DS_IDX_PER_TOKEN");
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
  CHECK(hipHostMalloc(&h_yr, (size_t)C * (opt.canon ? hp.n_expert_used : 1) * E * 4, 0));  // canon: the CPU's rows
  {  // k_copy16 reads pinned buffers by their host pointers (README step 84): they must be the device's too
    void* dp = nullptr;
    CHECK(hipHostGetDevicePointer(&dp, h_yr, 0));
    if (dp != (void*)h_yr) throw std::runtime_error("pinned host memory: device pointer differs from the host pointer");
  }
  CHECK(hipHostMalloc(&h_erows, hp.engram_layers.size() * C * hp.engram_cols() * hp.engram_dim * 4, 0));
  CHECK(hipEventCreateWithFlags(&ev_staged, hipEventDisableTiming));

  mem_mark("sequence state: window, compressed KV, indexer keys (--max-ctx)");
  if (!opt.dspark.empty() && !has_head()) throw std::runtime_error("runtime: the draft needs the last layers and the head");
  if (!opt.dspark.empty()) {  // before the pools take the rest
    // with an expert pool on the home die the draft's routed experts go into its slots (setup_experts)
    const bool home_pool = !opt.placement.empty() && std::count(opt.moe_dies.begin(), opt.moe_dies.end(), opt.gpu) > 0;
    dspark.reset(new DSpark(*this, opt.dspark, home_pool));
  }
  mem_mark("draft (DSpark)");
  setup_experts();

  // the per-token buffers, for addressing half a chunk (set_half); h / h2 are kept per half
  {
    const int KE = hp.n_expert_used, rows = opt.canon ? KE : 1;
    auto add = [&](void* p, size_t bytes) { tok_ptrs.push_back({(void**)p, bytes}); };
    for (float** p : {&pre, &a_pre, &a_post, &f_pre, &f_post}) add(p, (size_t)HC * 4);
    for (float** p : {&a_comb, &f_comb}) add(p, (size_t)HC * HC * 4);
    add(&mixes, (size_t)(2 + HC) * HC * 4);
    for (float** p : {&x, &y, &ysh, &yr}) add(p, (size_t)E * 4);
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
    add(&h_yr, (size_t)rows * E * 4);
    add(&canon_rows, (size_t)KE * E * 4);  // null without --canon (skipped)
    add(&canon_where, (size_t)kMoeIdStride * 4);
    add(&d_route, (size_t)hp.n_layer * 16 * 4);  // null unless --log-routing
    for (Die& d : dies) {
      add(&d.y_home, (size_t)E * 4);
      add(&d.d_y, (size_t)rows * E * 4);
      add(&d.h_y, (size_t)rows * E * 4);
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
