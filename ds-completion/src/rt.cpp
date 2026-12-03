#include "rt.h"

#include "cpu_moe.h"
#include "env.h"
#include "fatal.h"
#include "fakequant.h"
#include "fp8_gemv.h"
#include "kernels.h"

#include "gguf.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <set>
#include <thread>

#include "rt_internal.h"

template <class T>
static T* dalloc(size_t n) {
  void* p;
  CHECK(hipMalloc(&p, n * sizeof(T)));
  CHECK(hipMemset(p, 0, n * sizeof(T)));
  // the zero fill is not ordered with any stream: a buffer allocated mid-run and written at once
  // (verify's backups, the mark's copies) could be zeroed after its first copy (README step 109)
  CHECK(hipDeviceSynchronize());
  return (T*)p;
}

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
    : m(model), hp(model.hp), opt(options) {
  CHECK(hipSetDevice(opt.gpu));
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
  CHECK(hipSetDevice(opt.gpu));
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
  freqs_buf = dalloc<float>(2 * RD2);
  CHECK(hipMemcpy(freqs_buf, f_win.data(), RD2 * 4, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(freqs_buf + RD2, f_cmp.data(), RD2 * 4, hipMemcpyHostToDevice));

  // the fp8 weights: the whole data section of fp8pack's GGUF in one device buffer
  gguf_init_params gp = {true, nullptr};
  gguf_context* g = gguf_init_from_file(fp8_path.c_str(), gp);
  if (!g) throw std::runtime_error("cannot read " + fp8_path);
  {
    int fd = open(fp8_path.c_str(), O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0) throw std::runtime_error("cannot open " + fp8_path);
    const size_t off = gguf_get_data_offset(g), n = st.st_size - off;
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
  pre = dalloc<float>(C * HC);
  a_pre = dalloc<float>(C * HC);
  a_post = dalloc<float>(C * HC);
  a_comb = dalloc<float>(C * HC * HC);
  f_pre = dalloc<float>(C * HC);
  f_post = dalloc<float>(C * HC);
  f_comb = dalloc<float>(C * HC * HC);
  mixes = dalloc<float>(C * (2 + HC) * HC);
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
  iq = dalloc<float>(hp.idx_heads * hp.idx_dim);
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
      CHECK(hipSetDevice(d.dev));
      half_ev[0].done.push_back(d.done);
      half_ev[1].done.push_back(d.done ? ev() : nullptr);
    }
    CHECK(hipSetDevice(opt.gpu));
  }
  mem_mark("cache and loader staging, the rest");
  mem_report();
}

// every per-token buffer from token tok_base to token t0 (null buffers stay null)
void Runtime::shift_tokens(int t0) {
  const ptrdiff_t dt = t0 - tok_base;
  for (const TokPtr& tp : tok_ptrs)
    if (*tp.p) *tp.p = (char*)*tp.p + dt * (ptrdiff_t)tp.bytes;
  tok_base = t0;
}

void Runtime::set_half(int i, int t0) {
  const size_t hb = (size_t)hp.n_embd * hp.hc_mult;
  if (cur_half >= 0) {  // keep the current half's stream pair (unshifted)
    half_h[cur_half] = h - tok_base * hb;
    half_h2[cur_half] = h2 - tok_base * hb;
  }
  shift_tokens(i < 0 ? 0 : t0);
  if (i >= 0) {
    h = half_h[i] + tok_base * hb;
    h2 = half_h2[i] + tok_base * hb;
    ev_staged = half_ev[i].staged;
    ev_dispatched = half_ev[i].dispatched;
    ev_local = half_ev[i].local;
    for (size_t d = 0; d < dies.size(); d++) dies[d].done = half_ev[i].done[d];
  } else {
    h = half_h[0];  // both halves end every layer on the same buffer (two swaps per block)
    h2 = half_h2[0];
    ev_staged = half_ev[0].staged;
    ev_dispatched = half_ev[0].dispatched;
    ev_local = half_ev[0].local;
    for (size_t d = 0; d < dies.size(); d++) dies[d].done = half_ev[0].done[d];
  }
  cur_half = i;
}

std::vector<int32_t> Runtime::verify(const std::vector<int32_t>& chunk) {
  const int M = (int)chunk.size(), HD = hp.head_dim;
  if (M < 1 || M > DSpark::kMaxChunk) throw std::runtime_error("verify: chunk of " + std::to_string(M));
  verify_p0 = n_past_;
  verify_m = M;
  // (the window ring needs no backup: a rejected draft's slots are written again, by the token
  // that takes its position, before any window reads them, and they overwrite nothing still read)
  for (int L = 0; L < hp.n_layer; L++) {
    if (!S[L].cmp_kv) continue;  // ratio > 1 KV sources: the partial group before the chunk
    const int r = m.layers[L].kind.ratio;
    if (!cmp_rows.count(L)) {
      cmp_rows[L] = dalloc<float>((size_t)DSpark::kMaxChunk * 2 * HD);
      cmp_backup[L] = dalloc<float>((size_t)2 * r * HD);
    }
    CHECK(hipMemcpyAsync(cmp_backup[L], S[L].cmp_kv, (size_t)r * HD * 4, hipMemcpyDeviceToDevice, s));
    CHECK(hipMemcpyAsync(cmp_backup[L] + (size_t)r * HD, S[L].cmp_score, (size_t)r * HD * 4, hipMemcpyDeviceToDevice, s));
  }
  verifying = true;
  const auto t_v = Clock::now();
  std::vector<int32_t> next = forward_chunk(chunk);
  trace_host(("verify " + std::to_string(M) + " tokens").c_str(), t_v, Clock::now(), 3);
  verifying = false;
  return next;
}

// M tokens at positions n_past .. in one forward: every token computed exactly as decode()
// would compute it alone (batched kernels are bit-identical per row), the greedy next token
// after each. The sequence advances by M.
std::vector<int32_t> Runtime::forward_chunk(const std::vector<int32_t>& toks, bool head) {
  const int M = (int)toks.size(), E = hp.n_embd, HC = hp.hc_mult;
  const int64_t V = hp.n_vocab;
  if (M < 1 || M > kChunk || (head && M > DSpark::kMaxChunk)) throw std::runtime_error("forward_chunk: " + std::to_string(M) + " tokens");
  head = head && has_head();
  if (n_past_ + M > opt.max_ctx) throw std::runtime_error("runtime: chunk past --max-ctx");
  auto t0 = Clock::now();
  pos = n_past_;
  for (auto& tc : topk_cur) tc.clear();
  std::fill(cand_cur.begin(), cand_cur.end(), nullptr);
  last = Times{};
  marks.clear();
  cur_layer = -1;
  trace_step_begin();
  engram_pending = toks;  // fetched once layer 0 is queued (block_post), before layer 1 reads them
  if (!has_engram) engram_pending.clear();
  engram_p0 = n_past_;
  std::vector<float> emb((size_t)M * E), one_hot((size_t)M * HC, 0.0f);
  for (int t = 0; t < M; t++) {
    const ggml_bf16_t* row = (const ggml_bf16_t*)((const char*)m.tok_embd->data + (size_t)toks[t] * m.tok_embd->nb[1]);
    for (int i = 0; i < E; i++) emb[(size_t)t * E + i] = ggml_bf16_to_fp32(row[i]);
    one_hot[(size_t)t * HC] = 1.0f;
  }
  CHECK(hipMemcpyAsync(x, emb.data(), emb.size() * 4, hipMemcpyHostToDevice, s));
  CHECK(hipMemcpyAsync(pre, one_hot.data(), one_hot.size() * 4, hipMemcpyHostToDevice, s));
  for (int t = 0; t < M; t++) k_repeat(x + (size_t)t * E, E, HC, h + (size_t)t * E * HC, s);
  chunked = true;
  // (a verify chunk goes in one pass, with or without the head)
  if (!head && !verifying && opt.prefill_overlap && M >= 2) {
    // two halves A, B: pre(L, A) pre(L, B) post(L, A) pre(L + 1, A) post(L, B) pre(L + 1, B) ...
    // The host computes A's CPU experts while the GPU runs B's attention, and B's while the GPU
    // runs A's next layer. Causal order holds: B's attention at L follows A's at L.
    const int n0 = M / 2, n[2] = {n0, M - n0}, t0[2] = {0, n0};
    half_h[0] = half_h[1] = h;
    half_h2[0] = half_h2[1] = h2;
    // (a trace, step 212: the host's time in each call: issuing a front; the CPU's experts and issuing a back)
    auto pre_h = [&](int L, int i) {
      const auto ta = Clock::now();
      set_half(i, t0[i]), pos = n_past_ + t0[i], block_pre(L, nullptr, n[i]);
      if (!trace_path.empty()) trace_host(("front L" + std::to_string(L) + half_tag() + " (issue)").c_str(), ta, Clock::now(), 3);
    };
    auto post_h = [&](int L, int i) {
      const auto ta = Clock::now();
      set_half(i, t0[i]), pos = n_past_ + t0[i], block_post(L, nullptr, n[i]);
      if (!trace_path.empty()) trace_host(("back L" + std::to_string(L) + half_tag() + " (CPU experts, issue)").c_str(), ta, Clock::now(), 3);
    };
    pre_h(0, 0);
    pre_h(0, 1);
    for (int L = 0; L < n_run; L++) {
      post_h(L, 0);
      if (L + 1 < n_run) pre_h(L + 1, 0);
      post_h(L, 1);
      if (L + 1 < n_run) pre_h(L + 1, 1);
    }
    set_half(-1, 0);
    pos = n_past_;
  } else {
    for (int L = 0; L < n_run; L++) block(L, nullptr, M);
  }
  cur_layer = -1;
  chunked = false;
  std::vector<int32_t> next;
  if (head) {
    mark("head");
    k_hc_pre(h, pre, E, x, s, M);
    k_rms_norm(x, out_norm, x, E, M, hp.rms_eps, s);
    k_gemv_bf16_m(out_w, (int)V, E, x, M, logits_d, partial, s);
    // the argmax on the GPU, M ids back (README step 88: the host's copy of all the logits and
    // its scan took ~0.5-1 ms per step); the first maximum, as std::max_element
    k_argmax_rows(logits_d, (int)V, M, next_d, s);
    mark("end");
    const auto t_h0 = Clock::now();  // README step 87: the verify step's tail on the steps track
    next.resize(M);
    CHECK(hipMemcpyAsync(next.data(), next_d, (size_t)M * 4, hipMemcpyDeviceToHost, s));
    if (keep_verify_logits) {
      verify_logits_.resize((size_t)M * V);
      CHECK(hipMemcpyAsync(verify_logits_.data(), logits_d, (size_t)M * V * 4, hipMemcpyDeviceToHost, s));
    }
    CHECK(hipStreamSynchronize(s));
    trace_host("tail: the head's wait and the ids to host", t_h0, Clock::now(), 3);
  } else {
    mark("end");
    CHECK(hipStreamSynchronize(s));
  }
  if (route_log) write_route_records(toks.data(), M);
  const auto t_c0 = Clock::now();
  if (cache) cache->step(M);  // a step boundary: the forward's GPU work has finished
  if (cache) trace_host("tail: cache step", t_c0, Clock::now(), 3);
  n_past_ += M;
  const auto t_b0 = Clock::now();
  tokens_.insert(tokens_.end(), toks.begin(), toks.end());
  if (profile) {
    last_groups.clear();
    for (size_t i = 0; i + 1 < marks.size(); i++) {
      float ms;
      CHECK(hipEventElapsedTime(&ms, marks[i].second, marks[i + 1].second));
      last_groups[marks[i].first] += ms;
    }
  }
  if (profile) fold_misses();
  trace_step_end();
  trace_host("tail: profile and trace bookkeeping", t_b0, Clock::now(), 3);
  last.total_ms = ms_since(t0);
  return next;
}

void Runtime::mark(int slot) { mark_state(false, slot); }
void Runtime::rewind(int slot) {
  if (slot < 0 || slot >= kMarks || mark_past[slot] < 0) throw std::runtime_error("rewind without a mark");
  mark_state(true, slot);
}

void Runtime::mark_state(bool restore, int slot) {
  const int HD = hp.head_dim;
  if (slot < 0 || slot >= kMarks) throw std::runtime_error("mark: no such slot");
  auto copy = [&](float* live, float* saved, size_t n) {
    CHECK(hipMemcpyAsync(restore ? live : saved, restore ? saved : live, n * 4, hipMemcpyDeviceToDevice, s));
  };
  if (mark_past[slot] < 0 && !restore) {  // the slot's first mark: the copies' buffers
    for (int L = 0; L < hp.n_layer; L++) {
      if (!S[L].win) continue;
      S[L].win_mark[slot] = dalloc<float>((size_t)ring_n * HD);
      if (S[L].cmp_kv) S[L].cmp_mark[slot] = dalloc<float>(2 * (size_t)m.layers[L].kind.ratio * HD);
    }
    // dalloc's zero fill is not on stream s: without this it could land after the first copies
    CHECK(hipDeviceSynchronize());
  }
  for (int L = 0; L < hp.n_layer; L++) {
    if (!S[L].win) continue;
    const size_t nc = S[L].cmp_kv ? (size_t)m.layers[L].kind.ratio * HD : 0;
    copy(S[L].win, S[L].win_mark[slot], (size_t)ring_n * HD);
    if (nc) {
      copy(S[L].cmp_kv, S[L].cmp_mark[slot], nc);
      copy(S[L].cmp_score, S[L].cmp_mark[slot] + nc, nc);
    }
  }
  if (dspark) dspark->mark_rings(restore, slot);
  CHECK(hipStreamSynchronize(s));
  if (restore) {
    n_past_ = mark_past[slot];
    tokens_.resize(n_past_);
  } else {
    mark_past[slot] = n_past_;
  }
}

void Runtime::commit(int n_keep) {
  const auto t_c0 = Clock::now();  // README step 86: commit's parts on the steps track
  const int HD = hp.head_dim, M = verify_m;
  if (n_keep < 1 || n_keep > M || n_past_ != verify_p0 + M) throw std::runtime_error("commit without a matching verify");
  // compressor partial groups: each slot from the last kept position writing it, else as before
  for (auto& [L, rows] : cmp_rows) {
    const int r = m.layers[L].kind.ratio;
    for (int slot = 0; slot < r; slot++) {
      int last = -1;
      for (int i = 0; i < n_keep; i++)
        if ((verify_p0 + i) % r == slot) last = i;
      const float* kv = last >= 0 ? rows + (size_t)last * 2 * HD : cmp_backup[L] + (size_t)slot * HD;
      const float* sc = last >= 0 ? rows + (size_t)last * 2 * HD + HD : cmp_backup[L] + (size_t)(r + slot) * HD;
      CHECK(hipMemcpyAsync(S[L].cmp_kv + (size_t)slot * HD, kv, HD * 4, hipMemcpyDeviceToDevice, s));
      CHECK(hipMemcpyAsync(S[L].cmp_score + (size_t)slot * HD, sc, HD * 4, hipMemcpyDeviceToDevice, s));
    }
  }
  n_past_ = verify_p0 + n_keep;
  tokens_.resize(n_past_);
  const auto t_c1 = Clock::now();
  if (dspark) {
    const size_t nh = dspark->target_layers.size() * hp.n_embd;
    for (int i = 0; i < n_keep; i++) dspark->seed(verify_p0 + i, dspark->hid_chunk + (size_t)i * nh);
    CHECK(hipMemcpyAsync(dspark->main_hidden, dspark->hid_chunk + (size_t)(n_keep - 1) * nh, nh * 4, hipMemcpyDeviceToDevice, s));
  }
  const auto t_c2 = Clock::now();
  CHECK(hipStreamSynchronize(s));
  const auto t_c3 = Clock::now();
  if (!trace_path.empty()) {
    trace_host(("commit " + std::to_string(n_keep) + " of " + std::to_string(M)).c_str(), t_c0, t_c3, 3);
    trace_host("commit: compressor rows (issue)", t_c0, t_c1, 3);
    trace_host("commit: draft seed (issue)", t_c1, t_c2, 3);
    trace_host("commit: synchronize", t_c2, t_c3, 3);
  }
  verify_m = 0;
}

DraftResult Runtime::draft(int32_t anchor, bool keep_logits) {
  if (!dspark) throw std::runtime_error("no DSpark draft loaded");
  const auto t0 = Clock::now();
  DraftResult r = dspark->draft(anchor, n_past_ - 1, keep_logits);
  trace_host("draft", t0, Clock::now(), 3);
  return r;
}

// The placement's top pairs into the dies' free memory (after everything else is allocated),
// one loader thread per die, and the [layer][expert] table the dispatch kernel reads.
void Runtime::setup_experts() {
  if (opt.placement.empty()) return;
  const int E = hp.n_embd, F = hp.n_ff_exp, X = hp.n_expert, home = opt.gpu;
  if ((int)opt.moe_dies.size() > kMoeMaxDies) throw std::runtime_error("at most 4 dies for experts");
  dies.resize(opt.moe_dies.size());
  for (size_t i = 0; i < dies.size(); i++) {  // per-die buffers first, then measure what is left
    Die& d = dies[i];
    d.dev = opt.moe_dies[i];
    CHECK(hipSetDevice(d.dev));
    CHECK(hipMalloc(&d.scratch, opt.canon ? fp4_moe_canon_rows_scratch_bytes(E, F, kMoeMaxK, kChunk)
                                          : fp4_moe_scratch_bytes(E, F, kMoeMaxK, kChunk)));
    const size_t y_rows = (size_t)kChunk * (opt.canon ? kMoeMaxK : 1);  // canon: one row per expert
    if (d.dev != home) {
      CHECK(hipStreamCreateWithFlags(&d.st, hipStreamNonBlocking));
      CHECK(hipEventCreateWithFlags(&d.done, hipEventDisableTiming));
      CHECK(hipEventCreateWithFlags(&d.done_more, hipEventDisableTiming));
      CHECK(hipMalloc(&d.d_in, moe_block_bytes(kChunk)));
      CHECK(hipMalloc(&d.d_y, y_rows * E * 4));
      CHECK(hipHostMalloc(&d.h_y, y_rows * E * 4, 0));
    }
    CHECK(hipSetDevice(home));
    d.y_home = dalloc<float>((size_t)kChunk * E);
  }
  CHECK(hipStreamCreateWithFlags(&s_local, hipStreamNonBlocking));
  CHECK(hipEventCreateWithFlags(&ev_dispatched, hipEventDisableTiming));
  CHECK(hipEventCreateWithFlags(&ev_local, hipEventDisableTiming));
  if (const char* e = getenv("DS_EARLY_ROWS")) early_rows_per_tok = std::max(1, atoi(e));  // tests: 1 forces second copies
  CHECK(hipStreamCreateWithFlags(&s_gather, hipStreamNonBlocking));
  CHECK(hipEventCreateWithFlags(&ev_gathered, hipEventDisableTiming));
  mem_mark("expert path buffers (per die: scratch, staging)");
  std::vector<int> cap;
  // the home die's pool also holds the draft's experts, after the main model's slots
  const int n_draft = dspark ? dspark->pool_slots() : 0;
  for (const Die& d : dies)
    cap.push_back(std::max(0, pool_slots_that_fit(d.dev, E, F, (size_t)(opt.reserve_gb * 1e9)) - (d.dev == home ? n_draft : 0)));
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
        d.pool = pool_create(d.dev, placement.used[i] + (d.dev == home ? n_draft : 0), E, F);
        CHECK(hipSetDevice(d.dev));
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
  CHECK(hipSetDevice(home));
  if (n_draft > 0)
    for (size_t i = 0; i < dies.size(); i++)
      if (dies[i].dev == home) dspark->load_experts(dies[i].pool, placement.used[i]);
  mem_mark("expert slots");
  std::vector<int>& table = h_table;
  table.assign((size_t)hp.n_layer * X, kOnCpu);
  size_t n_gpu = 0;
  for (size_t k = 0; k < table.size(); k++) {
    table[k] = placement.die[k] < 0 ? kOnCpu : table_entry(placement.die[k], placement.slot[k]);
    n_gpu += placement.die[k] >= 0;
  }
  d_table = dalloc<int>(table.size());
  CHECK(hipMemcpy(d_table, table.data(), table.size() * 4, hipMemcpyHostToDevice));
  fprintf(stderr, "# runtime: %zu experts (%.1f%% of the loaded layers' pairs) on GPUs", n_gpu,
          100.0 * n_gpu / (std::count(loaded.begin(), loaded.end(), true) * X));
  for (size_t i = 0; i < dies.size(); i++) fprintf(stderr, "%s%d: %d", i ? ", " : " (", dies[i].dev, placement.used[i]);
  fprintf(stderr, "), loaded in %.1f s\n", ms_since(t0) / 1000);
  if (opt.cache_loads > 0) {
    std::vector<ExpertPool*> pools;
    for (Die& d : dies) pools.push_back(&d.pool);
    int home_die = -1;  // the home die (its index in dies) keeps its startup experts (README step 86)
    for (size_t i = 0; i < dies.size(); i++)
      if (dies[i].dev == opt.gpu) home_die = (int)i;
    cache.reset(new ExpertCache(m, pools, h_table, d_table, X,
                                {opt.cache_loads, opt.cache_period, opt.cache_window, opt.cache_wait, opt.cache_min, home_die}));
    fprintf(stderr, "# expert cache: up to %.0f loads/s, rebalance every %d tokens over the last %d%s\n", opt.cache_loads,
            opt.cache_period, opt.cache_window, opt.canon ? "" : " (without --canon the output depends on load timing)");
    CHECK(hipSetDevice(opt.gpu));  // (a local `home`, the die's index, once shadowed the device here: wrong unless --gpu 0)
  }
}

Runtime::~Runtime() {
  fatal_phase("runtime: the last synchronize, trace and reports");
  (void)hipStreamSynchronize(s);
  trace_write();
  ll.loader.reset();  // its threads, before the pools they load into
  if (attn_check)
    fprintf(stderr, "# attention check (README step 68): %ld launches, %ld tokens, %ld differ from one-token launches\n",
            attn_check_calls, attn_check_tokens, attn_check_bad);
  if (cmp_check)
    fprintf(stderr, "# DS_CMP_CHECK: %ld units (%ld groups) of the compressor against the tokens one by one, %ld units differ\n", cmp_check_units, cmp_check_groups, cmp_check_bad);
  if (idx_check)
    fprintf(stderr, "# DS_IDX_CHECK: %ld queries of prompt units against one-query launches, %ld selections differ\n", idx_check_tokens, idx_check_bad);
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
  if (profile) {
    long tot = 0;
    for (auto& p : pred_hist) tot += p.layers;
    if (tot) {
      static const char* mn[4] = {"1", "2-3", "4-6", "7+"};
      fprintf(stderr, "# prefetch prediction (generation): tokens in the forward: layers, with CPU experts; the guess among them: "
              "cache's top-1 non-resident, any of its top 3, previous forward's top CPU expert; guesses on layers without any\n");
      for (int a = 0; a < 4; a++) {
        const PredCell& p = pred_hist[a];
        if (!p.layers) continue;
        const double w = std::max(1L, p.with_cpu);
        fprintf(stderr, "#   %3s tokens: %6ld layers, %6ld with CPU experts (%4.1f%%); top-1 %4.1f%%, top-3 %4.1f%%, previous %4.1f%%; "
                "wasted on %4.1f%% of layers\n", mn[a], p.layers, p.with_cpu, 100.0 * p.with_cpu / p.layers, 100.0 * p.freq1 / w,
                100.0 * p.freq3 / w, 100.0 * p.prev1 / w, 100.0 * p.wasted / p.layers);
      }
    }
  }
  if (profile && cpu_moe && cpu_moe->bstats.calls) {
    const auto& b = cpu_moe->bstats;
    fprintf(stderr, "# CPU experts, batched: %ld calls, %ld pairs over %ld experts (by tokens: 1 %ld, 2-3 %ld, 4-7 %ld, 8-15 %ld, 16+ %ld); "
            "ms: prep %.0f inputs %.0f gate_up %.0f act %.0f down %.0f sum %.0f (%.3f ms per pair)\n",
            b.calls, b.pairs, b.experts, b.by_tokens[0], b.by_tokens[1], b.by_tokens[2], b.by_tokens[3], b.by_tokens[4], b.prep,
            b.inputs, b.gate_up, b.act, b.down, b.sum, (b.prep + b.inputs + b.gate_up + b.act + b.down + b.sum) / b.pairs);
  }
  fatal_phase("runtime: the draft");
  dspark.reset();
  fatal_phase("runtime: the CPU expert kernel");
  cpu_moe.reset();
  fatal_phase("runtime: the dies' pools, buffers and streams");
  for (Die& d : dies) {
    (void)hipSetDevice(d.dev);
    if (d.st) (void)hipStreamSynchronize(d.st);
    pool_free(d.pool);
    (void)hipSetDevice(d.dev);
    (void)hipFree(d.scratch);
    if (d.st) {
      (void)hipEventDestroy(d.done_more);
      (void)hipFree(d.d_in);
      (void)hipFree(d.d_y);
      (void)hipHostFree(d.h_y);
      (void)hipEventDestroy(d.done);
      (void)hipStreamDestroy(d.st);
    }
    (void)hipSetDevice(opt.gpu);
    (void)hipFree(d.y_home);
  }
  fatal_phase("runtime: the home die's streams, events and buffers");
  (void)hipSetDevice(opt.gpu);
  if (d_table) (void)hipFree(d_table);
  if (s_local) {
    (void)hipStreamSynchronize(s_local);
    (void)hipStreamDestroy(s_local);
    (void)hipEventDestroy(ev_dispatched);
    (void)hipEventDestroy(ev_local);
  }
  if (s_gather) {
    (void)hipStreamSynchronize(s_gather);
    (void)hipStreamDestroy(s_gather);
    (void)hipEventDestroy(ev_gathered);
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
                  (void*)y, (void*)ysh, (void*)yr, (void*)canon_rows, (void*)canon_where, (void*)logits_d, (void*)next_d, (void*)partial, (void*)A.q, (void*)A.s, (void*)B.q, (void*)B.s, (void*)cmp_kvn,
                  (void*)cmp_sc, (void*)lat, (void*)ik, (void*)iq, (void*)iw, (void*)iscore, (void*)iscore_m, (void*)iq_m, (void*)iw_m, (void*)lat_m, (void*)ik_m, (void*)cand_keep, (void*)cand_bscore, (void*)cand_bidx, (void*)gate, (void*)up,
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
  fatal_phase("runtime: destroyed its GPU objects (members left)");
}

// ------------------------------------------------------------------ pieces

// act_quant an activation into a code set (once per distinct input)
void Runtime::quant(const float* xin, int n, Codes c, int M) { fp8_quant_act(xin, c.q, c.s, M, n, s); }

// the exact fp8 GEMV on a quantized input (rows_per_group: block-diagonal, attn_output_a)
void Runtime::gemv8(const Fp8W& w, Codes c, float* yout, int rows_per_group, int M) {
  // at most 8 inputs per call; every row's result is the same at any M (fp8_gemv.h)
  const int rpg = rows_per_group ? rows_per_group : w.N, Kt = w.K * (w.N / rpg);
  if (M > 8) {  // prompt chunks: the many-input kernel (the same bits as one input at a time)
    fp8_gemm(w.q, w.s, w.N, w.K, rpg, Fp8Act{c.q, c.s}, M, yout, s, w.stride);
    return;
  }
  for (int m0 = 0; m0 < M; m0 += 8)
    fp8_gemv(w.q, w.s, w.N, w.K, rpg, Fp8Act{c.q + (size_t)m0 * Kt, c.s + (size_t)m0 * Kt / 32}, std::min(8, M - m0),
             yout + (size_t)m0 * w.N, s, w.stride);
}

// for --record: the dies that hold experts, how many each got at startup, the cache's totals
Runtime::ExpertStats Runtime::expert_stats() const {
  ExpertStats r;
  for (size_t i = 0; i < dies.size(); i++) {
    r.dies.push_back(dies[i].dev);
    r.placed.push_back(i < placement.used.size() ? placement.used[i] : 0);
  }
  r.has_cache = (bool)cache;
  if (cache) r.cache = cache->stats();
  return r;
}

void Runtime::tap(Taps* taps, const char* name, const float* d, std::vector<int64_t> ne) {
  if (!taps) return;
  Tap t;
  t.ne = ne;
  int64_t n = 1;
  for (auto v : ne) n *= v;
  t.f.resize(n);
  CHECK(hipMemcpyAsync(t.f.data(), d, n * 4, hipMemcpyDeviceToHost, s));
  CHECK(hipStreamSynchronize(s));
  (*taps)[name] = std::move(t);
}

// The engram rows depend only on the tokens, so every engram layer's rows are gathered once per
// forward (host: hash, read the mmap'd mxfp8 rows, convert) and go to the GPU in one copy; the
// layers then only compute. Called through fetch_engram_pending(), once layer 0 is queued (README
// step 73). h_erows is rewritten by the next forward, after this one's last sync.
void Runtime::fetch_engram_rows(const std::vector<int32_t>& chunk, int p0) {
  const int n_cols = hp.engram_cols(), D = hp.engram_dim, n_slots = (int)hp.engram_layers.size();
  const size_t n = (size_t)n_cols * D;  // one token's rows of one slot
  const ggml_tensor* tab = m.engram_table;  // host mmap, mxfp8
  // the rows by pread from the page cache: through the mapping, nearly every row was a minor page
  // fault (~7 us each, ~200 per 5-token fetch; README step 73)
  size_t tab_off = 0;
  const int tab_fd = m.file_of(tab->data, tab_off);
  const size_t row_bytes = mxfp8_row_bytes(D);  // (not tab->nb[1]: model.h)
  std::vector<char> row(row_bytes);
  std::vector<int32_t> hs = tokens_;  // the history up to and including each chunk token
  for (size_t t = 0; t < chunk.size(); t++) {
    hs.push_back(chunk[t]);
    for (int e = 0; e < n_slots; e++) {
      const std::vector<int32_t> rows = engram_rows(hp, hs, e, p0 + (int)t);
      for (int c = 0; c < n_cols; c++) {
        const char* src = (const char*)tab->data + (size_t)rows[c] * row_bytes;
        if (tab_fd >= 0 && pread(tab_fd, row.data(), row_bytes, (off_t)(tab_off + (size_t)rows[c] * row_bytes)) == (ssize_t)row_bytes)
          src = row.data();
        mxfp8_to_float(src, h_erows + ((size_t)e * kChunk + t) * n + (size_t)c * D, D);
      }
    }
  }
  // only this forward's rows of each slot (README step 48: copying all kChunk rows cost a decode
  // step ~2 ms once kChunk grew to 512)
  // On their own stream: erows is free (the previous forward ended with a sync) and the engram
  // layers wait for ev_engram.
  for (int e = 0; e < n_slots; e++)
    CHECK(hipMemcpyAsync(erows + (size_t)e * kChunk * n, h_erows + (size_t)e * kChunk * n, chunk.size() * n * 4,
                         hipMemcpyHostToDevice, s_engram));
  CHECK(hipEventRecord(ev_engram, s_engram));
  engram_copied = true;
}

void Runtime::fetch_engram_pending() {
  const auto t0 = Clock::now();
  if (engram_copied) CHECK(hipStreamSynchronize(s_engram));  // no engram layer read the last copy
  fetch_engram_rows(engram_pending, engram_p0);
  engram_pending.clear();
  trace_host("engram fetch", t0, Clock::now(), 1);
}

void Runtime::engram(int L, int M) {
  const int n = hp.engram_cols() * hp.engram_dim, E = hp.n_embd, HC = hp.hc_mult;
  if (engram_copied) {
    CHECK(hipStreamWaitEvent(s, ev_engram, 0));
    engram_copied = false;
  }
  quant(erows + (size_t)m.layers[L].kind.engram * kChunk * n, n, B, M);
  gemv8(W[L].engram_kv, B, ekv, 0, M);
  for (int t = 0; t < M; t++)
    k_engram(h + (size_t)t * E * HC, ekv + (size_t)t * E * (HC + 1), W[L].engram_gate, HC, E, hp.rms_eps, s);
}

// Attention for the chunk's M tokens at positions pos ..: the projections batched (one weight
// read), then per token in position order the window K/V, the compressor, the indexer and the
// attention itself (each token sees exactly the state it would alone), then the output
// projections batched.
void Runtime::attention(int L, const float* xin, float* out, int M) {
  const LayerW& w = W[L];
  const int HD = hp.head_dim, NH = hp.n_head, E = hp.n_embd;
  const float eps = hp.rms_eps;
  const int p0 = pos;

  mark("attn.q");
  quant(xin, E, A, M);  // x feeds q_a and kv
  gemv8(w.q_a, A, t1, 0, M);
  k_rms_norm(t1, w.q_a_norm, qr, hp.q_lora, M, eps, s);
  quant(qr, hp.q_lora, B, M);  // qr feeds q_b and the indexer's q_b
  gemv8(w.q_b, B, q, 0, M);
  mark("attn.kv");
  gemv8(w.kv, A, kvv, 0, M);
  // README step 67: in phases. (A) every token's rope of q and its window KV into the ring (the
  // ring holds window + a chunk: no token's write touches a position another still needs);
  // (B) token by token, the compressor and the indexer (a group completed mid-chunk makes a
  // compressed position for the later tokens only: each token's count and top-k are its own);
  // (C) each token's attention; (D) the inverse rope of every output.
  const LayerKind& kind = m.layers[L].kind;
  const int RD = hp.rope_dim, WIN = hp.window;
  k_rope_m(q, M, NH, HD, RD, w.freqs, p0, false, s);
  k_kv_finish_m(kvv, M, w.kv_norm, HD, RD, w.freqs, p0, eps, S[L].win, ring_n, s);
  att_K.assign(M, 0);
  att_topk.assign(M, nullptr);
  const float* comp = kind.ratio ? S[kind.kv_from].comp : nullptr;
  if (kind.ratio && kind.kv_source) {  // README step 97: the compressor's projections for the whole chunk, each weight
    mark("attn.compressor");            // read once (every row the one-token kernel's, bit for bit)
    k_gemv_f32_m(w.cmp_kv, HD, E, xin, M, cmp_kvn, partial, s, f32_row_stride(E));
    if (kind.ratio > 1) k_gemv_f32_m(w.cmp_gate, HD, E, xin, M, cmp_sc, partial, s, f32_row_stride(E));
  }
  idx_defer = -1;
  idx_unit = M > 1 && !idx_per_token;
  // README step 222: a kv source's compressor for the unit's tokens from the first group that
  // starts in it (cmp_head; the tokens before it complete a group begun earlier, one by one).
  // Not when a token's own indexer reads the keys inside the loop below (candidate blocks,
  // DS_IDX_PER_TOKEN), and not in a verify step (its rows are kept per position)
  cmp_unit = false;
  if (kind.ratio && kind.kv_source && idx_unit && !verifying && !cmp_per_token) {
    const int n_last = (p0 + M) / kind.ratio;
    cmp_head = (kind.ratio - p0 % kind.ratio) % kind.ratio;
    cmp_unit = cmp_head < M && (n_last + hp.cand_block - 1) / hp.cand_block <= hp.cand_topk_blocks;
  }
  for (int t = 0; t < M; t++) {
    pos = p0 + t;
    idx_t = t;
    attn_prep(L, tok_base + t, xin + (size_t)t * E, Codes{B.q + (size_t)t * hp.q_lora, B.s + (size_t)t * hp.q_lora / 32},
              att_K[t], att_topk[t], cmp_kvn + (size_t)t * HD, cmp_sc + (size_t)t * HD);
  }
  if (cmp_unit) {
    mark("attn.compressor");
    compress_unit(L, p0, cmp_head, M);
    if (cmp_check) compress_unit_check(L, p0, cmp_head, M);
  }
  // README step 221: the indexer of the unit's tokens from idx_defer on (attn_prep left them: they
  // select among more keys than top-k and have no candidate blocks), a slice per launch. The keys
  // are complete by now (this unit's compressor ran above) and a query reads only its own count
  if (idx_defer >= 0) {
    mark("attn.indexer");
    const int r = kind.ratio, IH = hp.idx_heads, ID = hp.idx_dim;
    const float* keys = S[kind.kv_from].idx_k;
    const float wscale = 1.0f / sqrtf((float)ID) / sqrtf((float)IH);
    for (int t0 = idx_defer; t0 < idx_defer_end;) {
      int n = std::min(kIdxSlice, idx_defer_end - t0);
      while (n > 1 && (size_t)n * ((p0 + t0 + n) / r) > idx_m_floats) n--;
      const int stride = (p0 + t0 + n) / r;  // the slice's last query has the most keys
      gemv8(w.idx_q_b, Codes{B.q + (size_t)t0 * hp.q_lora, B.s + (size_t)t0 * hp.q_lora / 32}, iq_m, 0, n);
      k_rope_m(iq_m, n, IH, ID, RD, w.freqs, p0 + t0, false, s);
      k_fq4(iq_m, n * IH * ID, false, s);
      k_gemv_bf16_m(w.idx_proj, IH, E, xin + (size_t)t0 * E, n, iw_m, partial, s);
      k_index_scores_m(iq_m, IH, ID, keys, p0 + t0, r, n, iw_m, wscale, iscore_m, stride, s);
      k_topk_m(iscore_m, stride, p0 + t0, r, hp.idx_topk, n, topk_buf.at(L) + (size_t)(tok_base + t0) * hp.idx_topk, s);
      if (idx_check) {  // each query again alone: the same selection (DS_IDX_CHECK)
        const int TK = hp.idx_topk;
        if (!idx_check_buf) idx_check_buf = dalloc<int>((size_t)kIdxSlice * TK);
        for (int i = 0; i < n; i++) {
          const int t = t0 + i, n_comp = (p0 + t + 1) / r;
          gemv8(w.idx_q_b, Codes{B.q + (size_t)t * hp.q_lora, B.s + (size_t)t * hp.q_lora / 32}, iq);
          k_rope(iq, IH, ID, RD, w.freqs, p0 + t, false, s);
          k_fq4(iq, IH * ID, false, s);
          k_gemv_bf16(w.idx_proj, IH, E, xin + (size_t)t * E, iw, partial, s);
          k_index_scores(iq, IH, ID, keys, n_comp, iw, wscale, iscore, s);
          k_topk(iscore, n_comp, TK, idx_check_buf + (size_t)i * TK, s);
        }
        std::vector<int> a((size_t)n * TK), b(a.size());
        CHECK(hipMemcpyAsync(a.data(), topk_buf.at(L) + (size_t)(tok_base + t0) * TK, a.size() * 4, hipMemcpyDeviceToHost, s));
        CHECK(hipMemcpyAsync(b.data(), idx_check_buf, b.size() * 4, hipMemcpyDeviceToHost, s));
        CHECK(hipStreamSynchronize(s));
        idx_check_tokens += n;
        for (int i = 0; i < n; i++) idx_check_bad += memcmp(a.data() + (size_t)i * TK, b.data() + (size_t)i * TK, (size_t)TK * 4) != 0;
      }
      t0 += n;
    }
  }
  mark("attn.core");
  const float scale = 1.0f / sqrtf((float)HD);
  // README steps 68, 227: up to kAttnMaxTok tokens per launch (DS_ATTN_TOK: fewer; 8 = as before step 227)
  static const int att_per = std::clamp(env_int("DS_ATTN_TOK", kAttnMaxTok), 1, kAttnMaxTok);
  for (int t0 = 0; t0 < M; t0 += att_per) {
    const int n = std::min(att_per, M - t0);
    k_attn_decode_m(q + (size_t)t0 * NH * HD, n, NH, HD, S[L].win, WIN, p0 + t0, comp, att_K.data() + t0,
                    att_topk.data() + t0, w.sinks, scale, o + (size_t)t0 * NH * HD, att_scratch, s, ring_n);
    if (attn_check) {  // each token again alone, compared bit for bit (DS_ATTN_CHECK)
      if (!attn_check_buf) attn_check_buf = dalloc<float>((size_t)kAttnMaxTok * NH * HD);
      for (int i = 0; i < n; i++)
        k_attn_decode(q + (size_t)(t0 + i) * NH * HD, NH, HD, S[L].win, WIN, p0 + t0 + i, comp, att_topk[t0 + i],
                      att_K[t0 + i], w.sinks, scale, attn_check_buf + (size_t)i * NH * HD, att_scratch, s, ring_n);
      std::vector<float> a((size_t)n * NH * HD), b(a.size());
      CHECK(hipMemcpyAsync(a.data(), o + (size_t)t0 * NH * HD, a.size() * 4, hipMemcpyDeviceToHost, s));
      CHECK(hipMemcpyAsync(b.data(), attn_check_buf, b.size() * 4, hipMemcpyDeviceToHost, s));
      CHECK(hipStreamSynchronize(s));
      attn_check_calls++;
      attn_check_tokens += n;
      for (int i = 0; i < n; i++) attn_check_bad += memcmp(a.data() + (size_t)i * NH * HD, b.data() + (size_t)i * NH * HD, (size_t)NH * HD * 4) != 0;
    }
  }
  k_rope_m(o, M, NH, HD, RD, w.freqs, p0, true, s);  // take the queries' rotation back out
  pos = p0;
  mark("attn.out");
  quant(o, NH * HD, B, M);
  gemv8(w.out_a, B, oa, hp.o_lora, M);  // block-diagonal over the 8 groups
  quant(oa, hp.o_groups * hp.o_lora, B, M);
  gemv8(w.out_b, B, out, 0, M);
}

// Compressor.forward at decode, a kv source: the token at `pos` into its group; pool when complete
// (its projections of xin: cmp_kvn, cmp_sc, computed for the chunk in attention())
void Runtime::compress_token(int L, const float* cmp_kvn, const float* cmp_sc) {
  const LayerW& w = W[L];
  const int HD = hp.head_dim, RD = hp.rope_dim, r = m.layers[L].kind.ratio;
  const float eps = hp.rms_eps;
  const float* latent = nullptr;
  if (r > 1) {
    float* kv_state = S[L].cmp_kv;
    float* sc_state = S[L].cmp_score;
    CHECK(hipMemcpyAsync(kv_state + (size_t)(pos % r) * HD, cmp_kvn, HD * 4, hipMemcpyDeviceToDevice, s));
    CHECK(hipMemcpyAsync(sc_state + (size_t)(pos % r) * HD, cmp_sc, HD * 4, hipMemcpyDeviceToDevice, s));
    if (verifying) {  // this chunk position's row, for commit
      float* row = cmp_rows.at(L) + (size_t)(pos - verify_p0) * 2 * HD;
      CHECK(hipMemcpyAsync(row, cmp_kvn, HD * 4, hipMemcpyDeviceToDevice, s));
      CHECK(hipMemcpyAsync(row + HD, cmp_sc, HD * 4, hipMemcpyDeviceToDevice, s));
    }
    if ((pos + 1) % r == 0) {
      k_compress_pool(kv_state, sc_state, r, HD, lat, s);
      latent = lat;
    }
  } else {
    CHECK(hipMemcpyAsync(lat, cmp_kvn, HD * 4, hipMemcpyDeviceToDevice, s));
    latent = lat;
  }
  if (latent) {
    const int gi = pos / r, lpos = gi * r;  // a latent stands for its group's first token
    k_rms_norm(lat, w.cmp_norm, lat, HD, 1, eps, s);
    // index keys from the RoPE-free latent first
    k_gemv_f32(w.idx_k, hp.idx_dim, HD, lat, ik, partial, s);
    k_rms_norm(ik, w.idx_k_norm, ik, hp.idx_dim, 1, eps, s);
    k_rope(ik, 1, hp.idx_dim, RD, w.freqs, lpos, false, s);
    k_fq4(ik, hp.idx_dim, false, s);
    float* idx_cache = S[L].idx_k;
    CHECK(hipMemcpyAsync(idx_cache + (size_t)gi * hp.idx_dim, ik, hp.idx_dim * 4, hipMemcpyDeviceToDevice, s));
    k_rope(lat, 1, HD, RD, w.freqs, lpos, false, s);
    k_fq4(lat, HD, true, s);
    float* comp_cache = S[L].comp;
    CHECK(hipMemcpyAsync(comp_cache + (size_t)gi * HD, lat, HD * 4, hipMemcpyDeviceToDevice, s));
  }
}

// README step 222: compress_token for the unit's tokens t0 .. M - 1 (position p0 + t0 starts a
// group): every complete group's latent, index key and cache rows in one launch per kernel, each
// the one-token kernels' bits; the state rows as the tokens one by one would leave them
void Runtime::compress_unit(int L, int p0, int t0, int M) {
  const LayerW& w = W[L];
  const int HD = hp.head_dim, RD = hp.rope_dim, ID = hp.idx_dim, r = m.layers[L].kind.ratio;
  const float eps = hp.rms_eps;
  const float* kvn = cmp_kvn + (size_t)t0 * HD;
  const float* sc = cmp_sc + (size_t)t0 * HD;
  const int G = (M - t0) / r, gi0 = (p0 + t0) / r;
  if (G > 0) {
    if (r > 1) k_compress_pool_m(kvn, sc, r, HD, G, lat_m, s);
    else CHECK(hipMemcpyAsync(lat_m, kvn, (size_t)G * HD * 4, hipMemcpyDeviceToDevice, s));
    k_rms_norm(lat_m, w.cmp_norm, lat_m, HD, G, eps, s);
    k_gemv_f32_m(w.idx_k, ID, HD, lat_m, G, ik_m, partial, s);
    k_rms_norm(ik_m, w.idx_k_norm, ik_m, ID, G, eps, s);
    k_rope_step(ik_m, G, 1, ID, RD, w.freqs, gi0 * r, r, s);
    k_fq4(ik_m, G * ID, false, s);
    CHECK(hipMemcpyAsync(S[L].idx_k + (size_t)gi0 * ID, ik_m, (size_t)G * ID * 4, hipMemcpyDeviceToDevice, s));
    k_rope_step(lat_m, G, 1, HD, RD, w.freqs, gi0 * r, r, s);
    k_fq4(lat_m, G * HD, true, s);
    CHECK(hipMemcpyAsync(S[L].comp + (size_t)gi0 * HD, lat_m, (size_t)G * HD * 4, hipMemcpyDeviceToDevice, s));
  }
  if (r > 1)  // the group state: row (position % r) holds the last token that wrote it
    for (int t = std::max(t0, M - r); t < M; t++) {
      CHECK(hipMemcpyAsync(S[L].cmp_kv + (size_t)((p0 + t) % r) * HD, cmp_kvn + (size_t)t * HD, HD * 4, hipMemcpyDeviceToDevice, s));
      CHECK(hipMemcpyAsync(S[L].cmp_score + (size_t)((p0 + t) % r) * HD, cmp_sc + (size_t)t * HD, HD * 4, hipMemcpyDeviceToDevice, s));
    }
}

// DS_CMP_CHECK: the same tokens one by one over the unit's result; the cache rows, the index keys
// and the group state must not change
void Runtime::compress_unit_check(int L, int p0, int t0, int M) {
  const int HD = hp.head_dim, ID = hp.idx_dim, r = m.layers[L].kind.ratio;
  const int G = (M - t0) / r, gi0 = (p0 + t0) / r;
  const size_t n_st = r > 1 ? (size_t)r * HD : 0;
  std::vector<float> a[2], b[2], c[2], d[2];
  auto read = [&](int i) {
    a[i].resize((size_t)G * HD), b[i].resize((size_t)G * ID), c[i].resize(n_st), d[i].resize(n_st);
    if (G) CHECK(hipMemcpyAsync(a[i].data(), S[L].comp + (size_t)gi0 * HD, a[i].size() * 4, hipMemcpyDeviceToHost, s));
    if (G) CHECK(hipMemcpyAsync(b[i].data(), S[L].idx_k + (size_t)gi0 * ID, b[i].size() * 4, hipMemcpyDeviceToHost, s));
    if (n_st) CHECK(hipMemcpyAsync(c[i].data(), S[L].cmp_kv, n_st * 4, hipMemcpyDeviceToHost, s));
    if (n_st) CHECK(hipMemcpyAsync(d[i].data(), S[L].cmp_score, n_st * 4, hipMemcpyDeviceToHost, s));
    CHECK(hipStreamSynchronize(s));
  };
  read(0);
  const int pos_was = pos;
  for (int t = t0; t < M; t++) {
    pos = p0 + t;
    compress_token(L, cmp_kvn + (size_t)t * HD, cmp_sc + (size_t)t * HD);
  }
  pos = pos_was;
  read(1);
  auto differ = [](const std::vector<float>& x, const std::vector<float>& y) { return !x.empty() && memcmp(x.data(), y.data(), x.size() * 4) != 0; };
  cmp_check_units++;
  cmp_check_groups += G;
  cmp_check_bad += differ(a[0], a[1]) || differ(b[0], b[1]) || differ(c[0], c[1]) || differ(d[0], d[1]);
}

// one token (chunk index t, at position pos): the compressor and the indexer; K and topk: the
// compressed keys its attention takes (README step 67: the rope, the ring and the attention run
// for the whole chunk in attention())
void Runtime::attn_prep(int L, int t, const float* xin, Codes qr_t, int& K, const int*& topk, const float* cmp_kvn,
                        const float* cmp_sc) {
  const LayerW& w = W[L];
  const LayerKind& k = m.layers[L].kind;
  const int HD = hp.head_dim, RD = hp.rope_dim, E = hp.n_embd;
  const float eps = hp.rms_eps;
  std::map<int, const int*>& tcur = topk_cur[t];
  topk = nullptr;
  K = 0;
  if (k.ratio) {
    const int r = k.ratio;
    mark("attn.compressor");
    if (k.kv_source && !(cmp_unit && idx_t >= cmp_head)) compress_token(L, cmp_kvn, cmp_sc);  // (else: with the unit, in attention())
    const int n_comp = (pos + 1) / r;
    K = std::min(hp.idx_topk, n_comp);
    mark("attn.indexer");
    // README step 74: with every compressed position picked (K == n_comp) and no candidate blocks,
    // the scores are not needed: the picks are 0 .. n_comp-1 whatever they are
    const bool cands = (n_comp + hp.cand_block - 1) / hp.cand_block > hp.cand_topk_blocks;
    if (k.index_source && K > 0 && K == n_comp && !cands) {
      if (k.cand_source) cand_cur[t] = nullptr;
      tcur[L] = iota;
    } else if (k.index_source && K > 0 && idx_unit && !cands && K < n_comp) {
      // with the unit's other queries, in attention() (README step 221); the selection's place is known now
      if (idx_defer < 0) idx_defer = idx_t;
      idx_defer_end = idx_t + 1;  // (a run of tokens: the key count and the candidate rule only grow)
      if (k.cand_source) cand_cur[t] = nullptr;
      tcur[L] = topk_buf.at(L) + (size_t)t * hp.idx_topk;
    } else if (k.index_source && K > 0) {  // Indexer.forward, one query
      gemv8(w.idx_q_b, qr_t, iq);
      k_rope(iq, hp.idx_heads, hp.idx_dim, RD, w.freqs, pos, false, s);
      k_fq4(iq, hp.idx_heads * hp.idx_dim, false, s);
      k_gemv_bf16(w.idx_proj, hp.idx_heads, E, xin, iw, partial, s);
      const float* keys = S[k.kv_from].idx_k;
      k_index_scores(iq, hp.idx_heads, hp.idx_dim, keys, n_comp, iw, 1.0f / sqrtf((float)hp.idx_dim) / sqrtf((float)hp.idx_heads),
                     iscore, s);
      // two-level top-k beyond cand_topk_blocks blocks: the source picks candidate blocks from its
      // own scores, later indexers score only inside them (a no-op below 16,384 positions)
      if (k.cand_source) {
        cand_cur[t] = nullptr;
        if (cands) {
          uint8_t* keep = cand_keep + (size_t)t * (opt.max_ctx / hp.cand_block + 1);
          k_candidate_blocks(iscore, n_comp, hp.cand_block, hp.cand_topk_blocks, cand_bscore, cand_bidx, keep, s);
          cand_cur[t] = keep;
        }
      } else if (k.uses_cands && cand_cur[t]) {
        k_mask_candidates(iscore, n_comp, hp.cand_block, cand_cur[t], s);
      }
      if (K == n_comp) {
        tcur[L] = iota;  // every compressed position is picked
      } else {
        int* buf = topk_buf.at(L) + (size_t)t * hp.idx_topk;
        k_topk(iscore, n_comp, K, buf, s);
        tcur[L] = buf;
      }
    }
    if (K > 0) topk = tcur.at(k.idx_from);
  }
}

// the GPU part: router, dispatch, staging to the host, the dies' experts, the shared expert
void Runtime::moe_launch(int L, int M) {
  const LayerW& w = W[L];
  const int E = hp.n_embd, F = hp.n_ff_exp, KE = hp.n_expert_used;
  const float* xin = d_moe.x;  // [M][E]
  mark("ffn.router");
  k_gemv_f32_m(w.gate_inp, hp.n_expert, E, xin, M, router_logits, partial, s, f32_row_stride(E));
  k_router(router_logits, w.gate_bias, hp.n_expert, KE, hp.expert_weights_norm, hp.expert_weights_scale, rids, rw, s, M,
           kMoeIdStride);
  if (route_log)  // ids and weights next to each other per token and layer: [ids 8 | weights 8]
    for (int t = 0; t < M; t++) {
      int* dst = d_route + ((size_t)t * hp.n_layer + L) * 16;
      CHECK(hipMemcpyAsync(dst, rids + t * kMoeIdStride, KE * 4, hipMemcpyDeviceToDevice, s));
      CHECK(hipMemcpyAsync(dst + 8, rw + t * kMoeIdStride, KE * 4, hipMemcpyDeviceToDevice, s));
    }
  // split every token's experts by where they live, and stage the lists + x to the host in one
  // copy (the CPU and the other dies read it there)
  const int n_dies = (int)dies.size();
  mark("ffn.dispatch");
  // a short forward (decode, verify): see below. Its lists go next to x (README step 97), so one
  // copy stages both; moe_finish moves the pointers back
  early_gather = s_gather && cur_half < 0 && M <= kEarlyGatherMaxM;  // (no placement: no dies, no gather stream)
  if (early_gather) {
    d_moe.lists = (MoeList*)((char*)d_moe.lists + short_lists_off());
    h_moe.lists = (MoeList*)((char*)h_moe.lists + short_lists_off());
  }
  k_moe_dispatch(rids, rw, KE, d_table ? d_table + (size_t)L * hp.n_expert : nullptr, n_dies, d_moe.lists, M, s, canon_where);
  if (n_dies) CHECK(hipEventRecord(ev_dispatched, s));
  const size_t lists_bytes = (size_t)M * kMoeListStride * sizeof(MoeList);  // this forward's tokens only
  // the staged block of a short forward: the lists' kEarlyGatherMaxM slots and x, contiguous
  const size_t short_bytes = moe_lists_bytes - short_lists_off() + (size_t)M * E * 4;
  if (early_gather) {
    CHECK(hipMemcpyAsync(h_moe.lists, d_moe.lists, short_bytes, hipMemcpyDeviceToHost, s));
  } else {
    CHECK(hipMemcpyAsync(h_moe.lists, d_moe.lists, lists_bytes, hipMemcpyDeviceToHost, s));
    CHECK(hipMemcpyAsync(h_moe.x, d_moe.x, (size_t)M * E * 4, hipMemcpyDeviceToHost, s));
  }
  CHECK(hipEventRecord(ev_staged, s));
  if (!trace_path.empty()) CHECK(hipEventRecord(tr_stg(), s));
  constexpr int LS = kMoeListStride * (int)(sizeof(MoeList) / 4);  // a token's lists, in ints
  auto sel = [&](const MoeList* lists, int die) {  // die `die`'s list of every token
    return ExpertSel{lists[die].ids, lists[die].w, &lists[die].count, LS};
  };
  auto place_rows = [&](int p) { return canon_rows + (size_t)p * kChunk * KE * E; };  // canon
  bool local = false;
  // a short forward (decode, verify): the copies back to the home die are issued here, while the
  // host is ahead of the GPU, a bound of rows each (canon: every pair could be on one die) instead
  // of the counts the host learns after staging; HIP calls there would delay the CPU's experts.
  // canon: early_rows_per_tok rows per token (step 97); moe_finish copies a die's rows past them
  const size_t early_rows = (size_t)M * (opt.canon ? std::min(KE, early_rows_per_tok) : 1);
  for (int i = 0; i < n_dies; i++) {
    Die& d = dies[i];
    if (!d.st) {  // the home die: its lists on the second stream, next to the shared expert
      local = true;
      CHECK(hipStreamWaitEvent(s_local, ev_dispatched, 0));
      hipEvent_t tr_a = nullptr;
      if (!trace_path.empty()) CHECK(hipEventRecord(tr_a = trace_ev(i), s_local));
      if (opt.canon)
        fp4_moe_canon_rows(d.pool.view, xin, sel(d_moe.lists, i), KE, M, hp.swiglu_clamp[L], place_rows(i), d.scratch, s_local);
      else
        fp4_moe_chunk(d.pool.view, xin, sel(d_moe.lists, i), KE, M, hp.swiglu_clamp[L], d.y_home, d.scratch, s_local);
      CHECK(hipEventRecord(ev_local, s_local));
      if (tr_a) {
        hipEvent_t tr_b = trace_ev(i);
        CHECK(hipEventRecord(tr_b, s_local));
        die_trace[i].spans.push_back({L, tr_a, tr_b, "", cur_half});
      }
      continue;
    }
    // another die: starts when the block is in host memory, no host involvement
    const MoeList* dl = (const MoeList*)(d.d_in + (early_gather ? short_lists_off() : 0));  // as on the home die
    const float* dx = (const float*)(d.d_in + moe_lists_bytes);
    // (by value: a deferred launch runs when the buffers are the other half's)
    auto issue = [this, i, L, M, KE, E, sel, dl, dx, early_rows, lists_bytes, short_bytes, d_in = d.d_in, d_y = d.d_y, h_y = d.h_y,
                  h_lists = h_moe.lists, h_x = h_moe.x, staged = ev_staged, early = early_gather, half = cur_half] {
      Die& d = dies[i];
      CHECK(hipSetDevice(d.dev));
      CHECK(hipStreamWaitEvent(d.st, staged, 0));
      hipEvent_t tr_a = nullptr;
      if (!trace_path.empty()) CHECK(hipEventRecord(tr_a = trace_ev(i), d.st));
      if (early) {
        CHECK(hipMemcpyAsync((void*)dl, h_lists, short_bytes, hipMemcpyHostToDevice, d.st));
      } else {
        CHECK(hipMemcpyAsync(d_in, h_lists, lists_bytes, hipMemcpyHostToDevice, d.st));
        CHECK(hipMemcpyAsync(d_in + moe_lists_bytes, h_x, (size_t)M * E * 4, hipMemcpyHostToDevice, d.st));
      }
      if (opt.canon) {  // the copy back waits for the counts (moe_finish), unless early
        fp4_moe_canon_rows(d.pool.view, dx, sel(dl, i), KE, M, hp.swiglu_clamp[L], d_y, d.scratch, d.st);
        if (early) {
          CHECK(hipMemcpyAsync(h_y, d_y, early_rows * E * 4, hipMemcpyDeviceToHost, d.st));
          CHECK(hipEventRecord(d.done, d.st));
        }
      } else {
        fp4_moe_chunk(d.pool.view, dx, sel(dl, i), KE, M, hp.swiglu_clamp[L], d_y, d.scratch, d.st);
        CHECK(hipMemcpyAsync(h_y, d_y, (size_t)M * E * 4, hipMemcpyDeviceToHost, d.st));
        CHECK(hipEventRecord(d.done, d.st));
      }
      if (tr_a) {  // copy in and the kernel (fast: and the copy back)
        hipEvent_t tr_b = trace_ev(i);
        CHECK(hipEventRecord(tr_b, d.st));
        die_trace[i].spans.push_back({L, tr_a, tr_b, "", half});
      }
      CHECK(hipSetDevice(opt.gpu));
    };
    // canon, a chunk's halves (README step 219): the unit before this one still owes its copy back,
    // which moe_finish issues once the counts are known. Issued now, this unit's experts would
    // stand in front of that copy on the die's stream; moe_finish issues them after it
    if (opt.canon && !early_gather && d.owed) {
      d.pending = issue;
    } else {
      issue();
    }
    if (opt.canon && !early_gather) d.owed++;
    CHECK(hipSetDevice(opt.gpu));
    if (early_gather) {
      CHECK(hipStreamWaitEvent(s_gather, d.done, 0));
      // on the copy engine: these run during the CPU's experts (README step 84 tried kernels here)
      CHECK(hipMemcpyAsync(opt.canon ? place_rows(i) : d.y_home, d.h_y, early_rows * E * 4, hipMemcpyHostToDevice, s_gather));
    }
  }
  if (early_gather) CHECK(hipEventRecord(ev_gathered, s_gather));
  mark("ffn.shared");
  quant(xin, E, A, M);
  gemv8(w.gate_sh, A, gate, 0, M);
  gemv8(w.up_sh, A, up, 0, M);
  k_swiglu(gate, up, hp.swiglu_clamp_sh[L], M * F, act, s);
  quant(act, F, B, M);
  gemv8(w.down_sh, B, ysh, 0, M);
}

// the host part: the CPU's experts, the dies' results back, the sum
void Runtime::moe_finish(int L, float* out, int M, Taps* taps) {
  const int E = hp.n_embd, KE = hp.n_expert_used, n_dies = (int)dies.size();
  auto place_rows = [&](int p) { return canon_rows + (size_t)p * kChunk * KE * E; };  // canon
  bool local = false;
  for (const Die& d : dies) local |= !d.st;
  // the host: the lists (counts for the statistics) and the CPU's misses
  auto t0 = Clock::now();
  CHECK(hipEventSynchronize(ev_staged));
  last.wait_ms += ms_since(t0);
  trace_host("wait for the staged block", t0, Clock::now(), 1);
  if (!trace_path.empty() && !marks.empty()) {  // die 0's clock vs the host's (above)
    CHECK(hipEventSynchronize(tr_stg()));
    const double now = std::chrono::duration<double, std::micro>(Clock::now() - trace_epoch).count();
    float el;
    CHECK(hipEventElapsedTime(&el, marks[0].second, tr_stg()));
    step_anchor_us = std::min(step_anchor_us, now - el * 1000.0);
  }
  // each die's experts this layer (slots: one per expert), for its span (a prompt chunk's two
  // halves interleave: the latest span of this layer and half)
  if (!trace_path.empty()) {
    for (int i = 0; i < n_dies; i++) {
      std::vector<DieTrace::Span>& sps = die_trace[i].spans;
      size_t si = sps.size();
      while (si > 0 && (sps[si - 1].L != L || sps[si - 1].half != cur_half)) si--;
      if (si == 0) continue;
      std::set<int> slots;
      int pairs = 0;
      for (int t = 0; t < M; t++) {
        const MoeList& l = h_moe.lists[(size_t)t * kMoeListStride + i];
        for (int j = 0; j < l.count; j++) slots.insert(l.ids[j]);
        pairs += l.count;
      }
      sps[si - 1].args = "\"distinct experts\":" + std::to_string(slots.size()) + ",\"pairs\":" + std::to_string(pairs) +
                         ",\"tokens\":" + std::to_string(M);
    }
  }
  // the place's rows of this chunk (canon): the counts are known now
  std::vector<int> n_rows(n_dies + 1, 0);
  for (int t = 0; t < M; t++) {
    const MoeList* lt = h_moe.lists + (size_t)t * kMoeListStride;
    for (int i = 0; i <= n_dies; i++) n_rows[i] += lt[i].count;
    for (int i = 0; i < n_dies; i++) {
      last.gpu_experts += lt[i].count;
      total_gpu_experts += lt[i].count;
    }
    last.cpu_experts += lt[n_dies].count;
    total_cpu_experts += lt[n_dies].count;
  }
  if (cache && cache_observe) cache->observe(L, h_moe.lists, M, n_dies);
  // a short forward's dies with more rows than the early copies took (step 97): the rest now
  const int early_rows = M * std::min(KE, early_rows_per_tok);
  std::vector<char> more(n_dies, 0);
  if (opt.canon && early_gather)
    for (int i = 0; i < n_dies; i++) {
      Die& d = dies[i];
      if (!d.st || n_rows[i] <= early_rows) continue;
      more[i] = 1;
      n_gather_more++;
      CHECK(hipSetDevice(d.dev));
      CHECK(hipMemcpyAsync(d.h_y + (size_t)early_rows * E, d.d_y + (size_t)early_rows * E, (size_t)(n_rows[i] - early_rows) * E * 4,
                           hipMemcpyDeviceToHost, d.st));
      CHECK(hipEventRecord(d.done_more, d.st));
      CHECK(hipSetDevice(opt.gpu));
    }
  if (early_gather)
    for (const Die& d : dies) n_gather_dies += d.st != nullptr;
  if (opt.canon && !early_gather)
    for (int i = 0; i < n_dies; i++) {
      Die& d = dies[i];
      if (!d.st) continue;
      CHECK(hipSetDevice(d.dev));
      if (n_rows[i]) CHECK(hipMemcpyAsync(d.h_y, d.d_y, (size_t)n_rows[i] * E * 4, hipMemcpyDeviceToHost, d.st));
      CHECK(hipEventRecord(d.done, d.st));
      CHECK(hipSetDevice(opt.gpu));
      d.owed--;
      if (d.pending) {  // the next unit's experts, held back by moe_launch
        d.pending();
        d.pending = nullptr;
      }
    }
  // the host: the CPU's misses; a chunk at once (each expert's rows read once for all its
  // tokens, the same bits as token by token), a single token directly
  std::vector<char> has_cpu(M, 0);
  bool any_cpu = false;
  int cpu_row = 0;
  const size_t mk0 = marks.size();  // profile: the next mark is this layer's wait for the CPU
  const auto t_cpu0 = Clock::now();
  if (M > 1) {
    std::vector<CpuMoeKernel::CpuRoute> routes(M);
    for (int t = 0; t < M; t++) {
      const MoeList& lc = h_moe.lists[(size_t)t * kMoeListStride + n_dies];
      routes[t] = {lc.ids, lc.w, lc.count};
      has_cpu[t] = lc.count > 0;
      any_cpu |= lc.count > 0;
      cpu_row += lc.count;
    }
    if (any_cpu) {
      mark("ffn.wait_for_cpu_experts");
      auto t1c = Clock::now();
      const Layer& hl = m.layers[L];
      const CpuExperts ce{hl.gate_exps, hl.up_exps, hl.down_exps, hp.swiglu_clamp[L]};
      cpu_moe->forward_batch(ce, h_moe.x, M, routes.data(), opt.canon, h_yr);
      last.cpu_moe_ms += ms_since(t1c);
    }
  }
  for (int t = 0; t < M && M == 1; t++) {
    const MoeList& lc = h_moe.lists[(size_t)t * kMoeListStride + n_dies];
    if (lc.count == 0) continue;
    if (!any_cpu) mark("ffn.wait_for_cpu_experts");
    any_cpu = has_cpu[t] = true;
    auto t1c = Clock::now();
    const Layer& hl = m.layers[L];  // host tensors: the experts live in the mmap
    const CpuExperts ce{hl.gate_exps, hl.up_exps, hl.down_exps, hp.swiglu_clamp[L]};
    if (opt.canon) {
      cpu_moe->forward_canon_rows(ce, h_moe.x + (size_t)t * E, lc.ids, lc.w, lc.count, h_yr + (size_t)cpu_row * E);
      cpu_row += lc.count;
    } else {
      cpu_moe->forward(ce, h_moe.x + (size_t)t * E, lc.ids, lc.w, lc.count, h_yr + (size_t)t * E);
    }
    last.cpu_moe_ms += ms_since(t1c);
  }
  // the CPU's rows to die 0 at once (README step 84: the profile's bookkeeping below used to run
  // first, in traced runs only, and counted as CPU time); in a trace their copy is its own group
  const auto t_cpu1 = Clock::now();
  if (any_cpu) {
    mark("ffn.cpu_rows_copy");
    // a short forward's: by die 0's own loads from the pinned buffer, not the copy engine, where it
    // queued behind the cache's background loads (a quarter of them waited 0.1-2 ms; README step
    // 84); a prompt chunk's (megabytes) stay on the copy engine
    void* dst = opt.canon ? (void*)place_rows(n_dies) : (void*)yr;
    const size_t bytes = (opt.canon ? (size_t)cpu_row : (size_t)M) * E * 4;
    if (M <= kEarlyGatherMaxM) k_copy16(dst, h_yr, bytes, s);
    else CHECK(hipMemcpyAsync(dst, h_yr, bytes, hipMemcpyHostToDevice, s));
  }
  const auto t_copied = Clock::now();
  // generation: the profile's histograms; a trace: the CPU's span, in a prompt chunk too (step 212)
  if (profile && (!in_prefill || !trace_path.empty())) {
    std::set<int> distinct;
    int pairs = 0;
    for (int t = 0; t < M; t++) {
      const MoeList& lc = h_moe.lists[(size_t)t * kMoeListStride + n_dies];
      for (int j = 0; j < lc.count; j++) distinct.insert(lc.ids[j]);
      pairs += lc.count;
    }
    if (!in_prefill) {
      miss_recs.push_back({M, (int)distinct.size(), pairs, any_cpu ? std::chrono::duration<double, std::milli>(t_cpu1 - t_cpu0).count() : 0.0,
                           any_cpu ? (int)mk0 : -1});
      if (cache) {  // the prefetch prediction (README step 52)
        if (prev_top.empty()) prev_top.assign(hp.n_layer, -1);
        const std::vector<int> f3 = cache->top_nonresident(L, 3);
        PredCell& pc = pred_hist[M == 1 ? 0 : M <= 3 ? 1 : M <= 6 ? 2 : 3];
        pc.layers++;
        if (distinct.empty()) {
          pc.wasted++;
        } else {
          pc.with_cpu++;
          pc.freq1 += !f3.empty() && distinct.count(f3[0]);
          bool any3 = false;
          for (int e : f3) any3 |= distinct.count(e) > 0;
          pc.freq3 += any3;
          pc.prev1 += prev_top[L] >= 0 && distinct.count(prev_top[L]);
        }
        std::map<int, int> uses;  // this forward's most used CPU expert of the layer, for the next
        for (int t = 0; t < M; t++) {
          const MoeList& lc = h_moe.lists[(size_t)t * kMoeListStride + n_dies];
          for (int j = 0; j < lc.count; j++) uses[lc.ids[j]]++;
        }
        int best = -1, bn = 0;
        for (auto& [e, n] : uses)
          if (n > bn) best = e, bn = n;
        prev_top[L] = best;
      }
    }
    if (any_cpu && !trace_path.empty()) {
      trace_host(("CPU experts L" + std::to_string(L) + half_tag()).c_str(), t_cpu0, t_cpu1, 1,
                 "\"distinct experts\":" + std::to_string(distinct.size()) + ",\"pairs\":" + std::to_string(pairs) +
                 ",\"tokens\":" + std::to_string(M));
      // its phases (README step 84; the last call of the layer: with M == 1 there is one), nested
      // (only if this layer's call set them: the fast one-token kernel does not, and step 212 found
      // a trace without --canon repeating the last chunk's phases on every generated token)
      const CpuMoeKernel::CallTimes& c = cpu_moe->last_call;
      if (c.t[0] >= t_cpu0 && c.t[4] <= t_cpu1) {
        char sp[64];
        trace_host("cpu.inputs", c.t[0], c.t[1], 1);
        snprintf(sp, sizeof sp, "\"thread spread us\":%.1f", c.gu_spread_us);
        trace_host("cpu.gate_up", c.t[1], c.t[2], 1, sp);
        trace_host("cpu.act", c.t[2], c.t[3], 1);
        snprintf(sp, sizeof sp, "\"thread spread us\":%.1f", c.d_spread_us);
        trace_host("cpu.down", c.t[3], c.t[4], 1, sp);
      }
      trace_host("issue the CPU rows' copy", t_cpu1, t_copied, 1);
      trace_host("profile bookkeeping", t_copied, Clock::now(), 1);
    }
  }
  // the dies' results, waited for in the stream
  if (n_dies) mark("ffn.wait_for_gpu_experts");
  if (local) CHECK(hipStreamWaitEvent(s, ev_local, 0));
  if (early_gather) CHECK(hipStreamWaitEvent(s, ev_gathered, 0));  // copied in by moe_launch
  for (int i = 0; i < n_dies; i++)
    if (more[i]) {
      CHECK(hipStreamWaitEvent(s, dies[i].done_more, 0));
      CHECK(hipMemcpyAsync(place_rows(i) + (size_t)early_rows * E, dies[i].h_y + (size_t)early_rows * E,
                           (size_t)(n_rows[i] - early_rows) * E * 4, hipMemcpyHostToDevice, s));
    }
  for (int i = 0; i < n_dies && !early_gather; i++)
    if (dies[i].st) {
      CHECK(hipStreamWaitEvent(s, dies[i].done, 0));
      if (opt.canon) {
        if (n_rows[i]) CHECK(hipMemcpyAsync(place_rows(i), dies[i].h_y, (size_t)n_rows[i] * E * 4, hipMemcpyHostToDevice, s));
      } else {
        CHECK(hipMemcpyAsync(dies[i].y_home, dies[i].h_y, (size_t)M * E * 4, hipMemcpyHostToDevice, s));
      }
    }
  mark("ffn.add");
  if (opt.canon) {
    k_moe_combine(ysh, canon_rows, kChunk * KE, d_moe.lists, canon_where, KE, n_dies, M, out, E, s);
  } else {
    for (int t = 0; t < M; t++) {  // fixed order: dies, then the CPU (if this token had misses)
      const float* parts[kMoeMaxDies + 1] = {};
      for (int i = 0; i < n_dies; i++) parts[i] = dies[i].y_home + (size_t)t * E;
      if (has_cpu[t]) parts[n_dies] = yr + (size_t)t * E;
      k_add_parts(ysh + (size_t)t * E, parts, n_dies + 1, out + (size_t)t * E, E, s);
    }
  }
  if (taps) {
    tap(taps, "router_w", rw, {KE, 1});  // (synchronizes the stream)
    Tap ti;
    ti.ne = {KE, 1};
    ti.i.resize(KE);
    CHECK(hipMemcpy(ti.i.data(), rids, KE * 4, hipMemcpyDeviceToHost));
    (*taps)["router_i"] = ti;
  }
  if (early_gather) {  // the lists' pointers back (moe_launch)
    d_moe.lists = (MoeList*)((char*)d_moe.lists - short_lists_off());
    h_moe.lists = (MoeList*)((char*)h_moe.lists - short_lists_off());
  }
}

void Runtime::block(int L, Taps* taps, int M) {
  block_pre(L, taps, M);
  block_post(L, taps, M);
}

// up to the routed experts started (GPU work only: the host does not wait)
void Runtime::block_pre(int L, Taps* taps, int M) {
  cur_layer = L;
  cur_part = 0;
  const LayerW& w = W[L];
  const int E = hp.n_embd, HC = hp.hc_mult, MIX = (2 + HC) * HC;
  const float eps = hp.rms_eps;
  auto ht = [&](int t) { return h + (size_t)t * E * HC; };
  if (!engram_pending.empty() && m.layers[L].kind.engram >= 0) fetch_engram_pending();  // an engram layer first
  mark("engram");
  if (m.layers[L].kind.engram >= 0) engram(L, M);
  tap(taps, "h_in", h, {E, HC, 1});
  if (dspark) {  // the draft reads this layer's input stream, averaged over the hc copies
    const int d = dspark->target_index(L);
    const size_t nh = dspark->target_layers.size() * E;
    if (d >= 0)
      for (int t = 0; t < M; t++)  // in a chunk, per position (verify: only kept ones seed the draft)
        k_hc_pre(ht(t), dspark->quarter, E, (chunked ? dspark->hid_chunk + t * nh : dspark->main_hidden) + (size_t)d * E, s);
  }
  mark("hc");
  // each sublayer's mixes give the next sublayer's input mix (as the reference's Block)
  k_gemv_f32_m(w.hc_attn_fn, MIX, E * HC, h, M, mixes, partial, s);
  k_hc_split(h, E * HC, mixes, w.hc_attn_scale, w.hc_attn_base, eps, hp.hc_eps, hp.hc_iters, a_pre, a_post, a_comb, s, M);
  k_hc_pre_norm(h, pre, w.attn_norm, E, eps, x, s, M);
  tap(taps, "attn_in", x, {E, 1});
  attention(L, x, y, M);
  tap(taps, "attn_out", y, {E, 1});
  mark("hc");
  k_hc_post(y, h, a_post, a_comb, E, h2, s, M);
  std::swap(h, h2);
  k_gemv_f32_m(w.hc_ffn_fn, MIX, E * HC, h, M, mixes, partial, s);
  k_hc_split(h, E * HC, mixes, w.hc_ffn_scale, w.hc_ffn_base, eps, hp.hc_eps, hp.hc_iters, f_pre, f_post, f_comb, s, M);
  k_hc_pre_norm(h, a_pre, w.ffn_norm, E, eps, d_moe.x, s, M);
  tap(taps, "ffn_in", d_moe.x, {E, 1});
  moe_launch(L, M);
}

// from the CPU's experts (the host computes them) to the block output
void Runtime::block_post(int L, Taps* taps, int M) {
  cur_layer = L;
  cur_part = 1;
  if (!engram_pending.empty()) fetch_engram_pending();  // the GPU is busy with this layer's front
  const int E = hp.n_embd, HC = hp.hc_mult;
  moe_finish(L, y, M, taps);
  tap(taps, "ffn_out", y, {E, 1});
  mark("hc");
  k_hc_post(y, h, f_post, f_comb, E, h2, s, M);
  std::swap(h, h2);
  CHECK(hipMemcpyAsync(pre, f_pre, (size_t)M * HC * 4, hipMemcpyDeviceToDevice, s));
  tap(taps, "h_out", h, {E, HC, 1});
  tap(taps, "pre_out", pre, {HC, 1});
  if (taps && m.layers[L].kind.index_source && topk_cur[0].count(L)) {
    const int n_comp = (pos + 1) / m.layers[L].kind.ratio, K = std::min(hp.idx_topk, n_comp);
    Tap tp;
    tp.ne = {K, 1};
    tp.i.resize(K);
    CHECK(hipMemcpyAsync(tp.i.data(), topk_cur[0][L], K * 4, hipMemcpyDeviceToHost, s));
    CHECK(hipStreamSynchronize(s));
    (*taps)["topk"] = tp;
  }
}

// ------------------------------------------------------------------ entry points

void Runtime::begin_step(int32_t tok) {
  // the compressed caches and the top-k hold max_ctx positions
  if (n_past_ >= opt.max_ctx) throw std::runtime_error("runtime: position " + std::to_string(n_past_) + " is past --max-ctx " + std::to_string(opt.max_ctx));
  pos = n_past_;
  token = tok;
  for (auto& tc : topk_cur) tc.clear();
  std::fill(cand_cur.begin(), cand_cur.end(), nullptr);
  last = Times{};
  marks.clear();
  cur_layer = -1;
  trace_step_begin();
  engram_pending = {tok};
  if (!has_engram) engram_pending.clear();
  engram_p0 = n_past_;
}

// Routing log format (little endian):
//   header: "DSRT" magic, int32 version = 2, int32 n_layer, int32 k
//   per token forwarded: int32 pos, int32 token, int32 is_prompt, int32 step (the forward: a
//   verify chunk logs its tokens with one step, rejected drafts included; a position logged again
//   later was rolled back, the last record of a position is the committed one), int16
//   ids[n_layer][k], float w[n_layer][k]
// Layers that are not loaded log ids -1. Version 1 had no step field.
void Runtime::log_routing(const std::string& path) {
  route_log = fopen(path.c_str(), "wb");
  if (!route_log) throw std::runtime_error("cannot write " + path);
  const int32_t hdr[3] = {2, hp.n_layer, hp.n_expert_used};
  fwrite("DSRT", 1, 4, route_log);
  fwrite(hdr, 4, 3, route_log);
  d_route = dalloc<int>((size_t)kChunk * hp.n_layer * 16);
}

// the M tokens of the forward that started at position `pos`
void Runtime::write_route_records(const int32_t* toks, int M) {
  const int nl = hp.n_layer, k = hp.n_expert_used;
  std::vector<int32_t> buf((size_t)M * nl * 16);
  CHECK(hipMemcpy(buf.data(), d_route, buf.size() * 4, hipMemcpyDeviceToHost));
  for (int t = 0; t < M; t++) {
    const int32_t head[4] = {pos + t, toks[t], in_prefill ? 1 : 0, route_step};
    std::vector<int16_t> ids((size_t)nl * k, -1);
    std::vector<float> w((size_t)nl * k, 0.0f);
    for (int L = 0; L < nl; L++) {
      if (!m.layers[L].loaded) continue;
      const int32_t* r = buf.data() + ((size_t)t * nl + L) * 16;
      for (int j = 0; j < k; j++) {
        ids[L * k + j] = (int16_t)r[j];
        memcpy(&w[L * k + j], &r[8 + j], 4);
      }
    }
    fwrite(head, 4, 4, route_log);
    fwrite(ids.data(), 2, ids.size(), route_log);
    fwrite(w.data(), 4, w.size(), route_log);
  }
  route_step++;
}

void Runtime::end_step() {
  CHECK(hipStreamSynchronize(s));
  if (route_log) write_route_records(&token, 1);
  if (cache) cache->step(1);  // a step boundary: no GPU work reads a pool now
  n_past_++;
  tokens_.push_back(token);
}

Taps Runtime::run_layer(int L, const std::vector<float>& h_in, const std::vector<float>& pre_in) {
  Taps taps;
  CHECK(hipMemcpyAsync(h, h_in.data(), h_in.size() * 4, hipMemcpyHostToDevice, s));
  CHECK(hipMemcpyAsync(pre, pre_in.data(), pre_in.size() * 4, hipMemcpyHostToDevice, s));
  block(L, &taps);
  CHECK(hipStreamSynchronize(s));
  return taps;
}

void Runtime::prefill_chunk(const std::vector<int32_t>& chunk) {
  const int p0 = n_past_;
  const size_t n = chunk.size();
  const auto t_c0 = Clock::now();
  forward_chunk(chunk, false);
  if (!trace_path.empty())  // (step 212) the chunk on the host's row; its halves' calls nest in it
    trace_host(("prompt chunk: " + std::to_string(n) + " tokens at " + std::to_string(p0)).c_str(), t_c0, Clock::now(), 3);
  if (dspark) {  // every position of the chunk into the draft's rings, as decode() does per token
    const size_t nh = dspark->target_layers.size() * hp.n_embd;
    for (size_t j = 0; j < n; j++) dspark->seed(p0 + (int)j, dspark->hid_chunk + j * nh);
    CHECK(hipMemcpyAsync(dspark->main_hidden, dspark->hid_chunk + (n - 1) * nh, nh * 4, hipMemcpyDeviceToDevice, s));
  }
}

void Runtime::carry_reserve(int T) {
  if (T <= carry.cap) return;
  const size_t n = ((size_t)T + 4095) / 4096 * 4096, hb = (size_t)hp.n_embd * hp.hc_mult;
  for (void* p : {(void*)carry.h, (void*)carry.pre, (void*)carry.cand})
    if (p) CHECK(hipHostFree(p));
  for (auto& [L, p] : carry.topk) CHECK(hipHostFree(p));
  carry.topk.clear();
  CHECK(hipHostMalloc(&carry.h, n * hb * 4, 0));
  CHECK(hipHostMalloc(&carry.pre, n * hp.hc_mult * 4, 0));
  for (auto& [L, buf] : topk_buf) CHECK(hipHostMalloc(&carry.topk[L], n * hp.idx_topk * 4, 0));
  carry.cand = nullptr;
  if (cand_keep) CHECK(hipHostMalloc(&carry.cand, n * ((size_t)opt.max_ctx / hp.cand_block + 1), 0));
  carry.cap = (int)n;
}

// the device stages of the residual stream's copies (LayerCarry), for units of up to `n` tokens
void Runtime::carry_stages(int n) {
  if (!carry.st) {
    CHECK(hipStreamCreateWithFlags(&carry.st, hipStreamNonBlocking));
    for (hipEvent_t* evs : {carry.ev_in, carry.ev_taken, carry.ev_out, carry.ev_left})
      for (int i = 0; i < 2; i++) {
        CHECK(hipEventCreateWithFlags(&evs[i], hipEventDisableTiming));
        CHECK(hipEventRecord(evs[i], s));
      }
  }
  if (n <= carry.stage_cap) return;
  const size_t hb = (size_t)hp.n_embd * hp.hc_mult;
  for (float** b : {carry.in, carry.out, carry.pre_in, carry.pre_out})
    for (int i = 0; i < 2; i++) {
      if (b[i]) CHECK(hipFree(b[i]));
      b[i] = dalloc<float>((size_t)n * (b == carry.in || b == carry.out ? hb : (size_t)hp.hc_mult));
    }
  for (int i = 0; i < 2; i++) {
    if (carry.topk_in[i]) CHECK(hipFree(carry.topk_in[i]));
    carry.topk_in[i] = dalloc<int>((size_t)n * hp.idx_topk);
  }
  carry.stage_cap = n;
}

// README step 216. The slots a prompt borrows: 2 x n_expert of them (a layer misses at most
// n_expert, and the next layer's loads run while a layer computes), the placement's last pairs
// on the dies other than the home die (its experts slow its dense work, step 213).
bool Runtime::load_begin() {
  const int X = hp.n_expert;
  const size_t want = 2 * (size_t)X;
  std::vector<std::vector<LayerLoad::Slot>> per(dies.size());
  size_t n = 0;
  bool picked = false;
  if (cache) {  // step 230: the cache's least used experts lend their slots, chosen anew for every prompt
    picked = true;
    for (const ExpertCache::Lent& l : cache->lend(want)) per[l.die].push_back({l.die, l.slot, l.key}), n++;
  }
  else if (!ll.tried) {
    ll.tried = true;
    if (!opt.placement.empty() && !dies.empty()) {
      picked = true;
      const std::vector<std::pair<int, int>> ranked = read_placement(opt.placement);
      bool others = false;
      for (const Die& d : dies) others |= d.dev != opt.gpu;
      for (size_t i = ranked.size(); i-- > 0 && n < want;) {
        const int key = ranked[i].first * X + ranked[i].second;
        if (ranked[i].first >= hp.n_layer || ranked[i].second >= X || !on_die(h_table[key])) continue;
        const int die = entry_die(h_table[key]);
        if (others && dies[die].dev == opt.gpu) continue;
        per[die].push_back({die, entry_slot(h_table[key]), key});
        n++;
      }
    }
  }
  if (picked) {
    ll.slots.clear();
    ll.index.clear();
    for (size_t k = 0; n > 0; k++)  // the dies in turn: a layer's loads and its pairs spread over them
      for (auto& p : per)
        if (k < p.size()) ll.slots.push_back(p[k]), n--;
    for (size_t i = 0; i < ll.slots.size(); i++) ll.index[table_entry(ll.slots[i].die, ll.slots[i].slot)] = (int)i;
    if (!ll.slots.empty() && !ll.loader && !cache) {  // (with a cache: its loader, step 231)
      std::vector<ExpertPool*> pools;
      for (Die& d : dies) pools.push_back(&d.pool);
      ll.loader.reset(new ExpertLoader(m, pools, false));
      if (!trace_path.empty()) ll.loader->trace_on = true;
      CHECK(hipSetDevice(opt.gpu));
    }
  }
  if (ll.slots.empty()) return false;
  ll.free.clear();
  ll.tag.assign(ll.slots.size(), -1);
  ll.waiting.assign(hp.n_layer + 1, 0);
  ll.held.assign(hp.n_layer, {});
  ll.loads = ll.short_of = 0;
  ll.wait_ms = ll.back_ms = 0;
  for (size_t i = 0; i < ll.slots.size(); i++) {  // the borrowed pairs leave the table (no forward is in flight)
    h_table[ll.slots[i].key] = kOnCpu;
    ll.free.push_back((int)i);
  }
  CHECK(hipMemcpy(d_table, h_table.data(), h_table.size() * sizeof(int), hipMemcpyHostToDevice));
  return true;
}

void Runtime::load_submit(int L) {
  if (L >= n_run || !m.layers[L].gate_exps) return;
  const int X = hp.n_expert;
  bool others = false;
  for (const Die& d : dies) others |= d.dev != opt.gpu;
  for (int e = 0; e < X; e++) {
    const int was = h_table[(size_t)L * X + e];
    // on a die already: stays, unless it is the home die's and the prompt takes those too (step 219)
    if (on_die(was) && !(opt.prefill_load_home && others && dies[entry_die(was)].dev == opt.gpu)) continue;
    if (ll.free.empty()) {  // (cannot happen with 2 x n_expert slots; the pair then runs on the CPU)
      ll.short_of++;
      continue;
    }
    const int i = ll.free.front();
    ll.free.pop_front();
    ll.tag[i] = L;
    ll.waiting[L]++;
    ll.held[L].push_back({L * X + e, i, was});
    if (cache) cache->lent_load(ll.slots[i].die, ll.slots[i].slot, L, e);
    else ll.loader->submit({ll.slots[i].die, ll.slots[i].slot, L, e});
    ll.loads++;
  }
}

void Runtime::load_wait(int tag) {
  for (;;) {
    for (const ExpertLoader::Request& r : cache ? cache->lent_done() : ll.loader->take_done()) {
      const int i = ll.index.at(table_entry(r.die, r.slot));
      ll.waiting[ll.tag[i]]--;
      ll.tag[i] = -1;
    }
    if (ll.waiting[tag] <= 0) return;
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
}

void Runtime::load_table(int L, bool on) {
  if (L < 0 || L >= n_run || ll.held[L].empty()) return;
  for (const LayerLoad::Held& hd : ll.held[L]) {
    h_table[hd.key] = on ? table_entry(ll.slots[hd.slot].die, ll.slots[hd.slot].slot) : hd.was;
    if (cache) cache->lent_holds(ll.slots[hd.slot].die, ll.slots[hd.slot].slot, on ? hd.key : -1);  // its uses are counted
    if (!on) ll.free.push_back(hd.slot);
  }
  if (!on) ll.held[L].clear();
  const size_t row = (size_t)L * hp.n_expert;
  CHECK(hipMemcpy(d_table + row, h_table.data() + row, hp.n_expert * sizeof(int), hipMemcpyHostToDevice));
}

void Runtime::load_end(int L_on, bool adapt) {
  const auto t0 = Clock::now();
  const int X = hp.n_expert;
  load_table(L_on, false);
  for (int L = 0; L < n_run; L++) {  // loads still in flight (the next layer's): their slots are written in order, the pair after them
    if (ll.waiting[L] > 0) load_wait(L);
    ll.held[L].clear();
  }
  if (cache && adapt) {  // step 230: not the lenders back but what the prompt used most (the cache has its counts)
    std::vector<ExpertCache::Lent> lent;
    for (const LayerLoad::Slot& sl : ll.slots) lent.push_back({sl.die, sl.slot, sl.key});
    const std::vector<int> keys = cache->refill(lent);  // (as many as slots: the lenders are candidates)
    ll.refilled = 0;
    for (size_t i = 0; i < ll.slots.size() && i < keys.size(); i++) {
      ll.refilled += keys[i] != ll.slots[i].key;
      ll.slots[i].key = keys[i];
    }
  }
  for (size_t i = 0; i < ll.slots.size(); i++) {
    const LayerLoad::Slot& sl = ll.slots[i];
    ll.tag[i] = hp.n_layer;
    ll.waiting[hp.n_layer]++;
    if (cache) cache->lent_load(sl.die, sl.slot, sl.key / X, sl.key % X);
    else ll.loader->submit({sl.die, sl.slot, sl.key / X, sl.key % X});
  }
  load_wait(hp.n_layer);
  for (const LayerLoad::Slot& sl : ll.slots) {
    h_table[sl.key] = table_entry(sl.die, sl.slot);
    if (cache) cache->lent_holds(sl.die, sl.slot, sl.key);
  }
  if (cache) cache->lent_end();
  CHECK(hipMemcpy(d_table, h_table.data(), h_table.size() * sizeof(int), hipMemcpyHostToDevice));
  ll.back_ms = ms_since(t0);
}

// README step 215. The prompt's tokens through layer 0, then through layer 1, ... Within a layer
// the work is the chunk path's: units of half a chunk in two alternating slots of the per-token
// buffers, pre(u0) pre(u1) post(u0) pre(u2) post(u1) ..., so the host computes one unit's CPU
// experts while the GPU runs the next unit's front (README step 38, with "the next unit of this
// layer" where it had "this unit's next layer"). A layer's state (window ring, compressor,
// compressed caches) sees the tokens in position order, as before. What a token carries across
// layers is loaded before its front and stored after its back (LayerCarry).
bool Runtime::prefill_layers(const std::vector<int32_t>& toks) {
  const int T = (int)toks.size(), E = hp.n_embd, HC = hp.hc_mult, C = std::clamp(opt.prefill_chunk, 1, kChunk);
  const size_t hb = (size_t)E * HC, nh = dspark ? dspark->target_layers.size() * (size_t)E : 0;
  const size_t cand_nb = cand_keep ? (size_t)opt.max_ctx / hp.cand_block + 1 : 0;
  if (n_past_ + T > opt.max_ctx) throw std::runtime_error("runtime: prompt past --max-ctx");
  const auto t_all = Clock::now();
  // the units: chunks of C tokens, a short one first (so the last chunk is whole: the draft's
  // rings are seeded from it), each in two halves; without the overlap a unit is a chunk
  struct Unit { int t0, n, slot; };  // slot 0 / 1: its tokens' rows start at 0 / kChunk / 2; -1: the whole buffers
  std::vector<Unit> units;
  const bool halves = opt.prefill_overlap;
  int last_chunk_unit = 0;
  for (int c0 = 0; c0 < T;) {
    const int M = c0 == 0 && T % C ? T % C : C, n0 = halves && M >= 2 ? M / 2 : M;
    last_chunk_unit = (int)units.size();
    units.push_back({c0, n0, halves ? (int)units.size() % 2 : -1});
    if (n0 < M) units.push_back({c0 + n0, M - n0, (int)units.size() % 2});
    c0 += M;
  }
  const int U = (int)units.size();
  auto base = [&](const Unit& u) { return u.slot == 1 ? kChunk / 2 : 0; };
  carry_reserve(T);
  // README step 224: the stream's copies beside the compute (DS_CARRY_MAIN: on the main stream, as before)
  static const bool carry_main = env_has("DS_CARRY_MAIN");
  const bool aside = !carry_main;
  const int same_slot = halves ? 2 : 1;  // units[k + same_slot] is the next one in unit k's buffer slot
  auto slot = [&](const Unit& u) { return u.slot < 0 ? 0 : u.slot; };
  if (aside) {
    int n_max = 0;
    for (const Unit& u : units) n_max = std::max(n_max, u.n);
    carry_stages(n_max);
  }
  // unit k's stream from host memory into its slot's stage, once the unit before it there has taken its own
  const LayerKind* fetch_kind = nullptr;  // the layer in work
  auto fetch = [&](int k) {
    if (!aside || k >= U) return;
    const Unit& u = units[k];
    const int sl = slot(u);
    CHECK(hipStreamWaitEvent(carry.st, carry.ev_taken[sl], 0));
    CHECK(hipMemcpyAsync(carry.in[sl], carry.h + (size_t)u.t0 * hb, (size_t)u.n * hb * 4, hipMemcpyHostToDevice, carry.st));
    CHECK(hipMemcpyAsync(carry.pre_in[sl], carry.pre + (size_t)u.t0 * HC, (size_t)u.n * HC * 4, hipMemcpyHostToDevice, carry.st));
    if (fetch_kind->ratio && !fetch_kind->index_source)
      CHECK(hipMemcpyAsync(carry.topk_in[sl], carry.topk.at(fetch_kind->idx_from) + (size_t)u.t0 * hp.idx_topk, (size_t)u.n * hp.idx_topk * 4,
                           hipMemcpyHostToDevice, carry.st));
    CHECK(hipEventRecord(carry.ev_in[sl], carry.st));
  };
  // layer 0's input: each token's embedding in every copy of the stream, the first pre-mix copy 0
  for (int t = 0; t < T; t++) {
    const ggml_bf16_t* row = (const ggml_bf16_t*)((const char*)m.tok_embd->data + (size_t)toks[t] * m.tok_embd->nb[1]);
    float* dst = carry.h + (size_t)t * hb;
    for (int i = 0; i < E; i++) dst[i] = ggml_bf16_to_fp32(row[i]);
    for (int c = 1; c < HC; c++) memcpy(dst + (size_t)c * E, dst, (size_t)E * 4);
    for (int c = 0; c < HC; c++) carry.pre[(size_t)t * HC + c] = c == 0 ? 1.0f : 0.0f;
  }
  for (auto& [L, k] : carry.topk_kind) k.assign(T, 0);
  for (auto& [L, p] : carry.topk) carry.topk_kind[L].assign(T, 0);
  carry.cand_on.assign(T, 0);
  engram_pending.clear();  // the rows are fetched per unit, below
  engram_copied = false;
  Times sum;
  std::map<std::string, double> groups;
  // A prompt that can be stopped: a layer's state runs ahead of the layers after it, so a stop
  // between two layers puts the sequence back where the prompt began (the chunk path keeps its
  // finished chunks; here nothing of a stopped prompt is kept)
  if (prefill_stop) mark_state(false, kMarks - 1);
  // step 216: a layer's missing experts are on the dies before it runs; the next layer's are
  // loaded while it runs
  const bool load = opt.prefill_load && load_begin();
  const bool cache_layers = env_int("DS_CACHE_LAYERS", 1);  // 0: no swaps during the prompt, as in step 230
  if (load) load_submit(0);
  for (int L = 0; L < n_run; L++) {
    if (load) {  // between two layers: nothing is in flight on any die
      load_table(L - 1, false);
      if (cache && L > 0 && cache_layers) cache->step_layer(L - 1);  // step 231: the cache's swaps among the layers done
      const auto tw = Clock::now();
      load_wait(L);
      ll.wait_ms += ms_since(tw);
      if (!trace_path.empty()) trace_host(("waiting for the loads of layer " + std::to_string(L)).c_str(), tw, Clock::now(), 3);
      load_table(L, true);
      load_submit(L + 1);
    }
    if (prefill_stop && prefill_stop()) {
      if (load) load_end(L);
      mark_state(true, kMarks - 1);
      return false;
    }
    const auto t0 = Clock::now();
    const LayerKind& kind = m.layers[L].kind;
    last = Times{};
    marks.clear();
    cur_layer = -1;
    trace_step_begin();
    chunked = true;
    half_h[0] = half_h[1] = h;
    half_h2[0] = half_h2[1] = h2;
    std::vector<int32_t> hs;  // an engram layer: the history up to each token
    if (kind.engram >= 0) hs = tokens_;
    auto at = [&](const Unit& u) {  // (without halves the buffers stay whole: a set_half between a front and its back would undo the stream's swap)
      if (u.slot >= 0) set_half(u.slot, base(u));
      pos = n_past_ + u.t0;
    };
    auto pre_u = [&](const Unit& u) {
      at(u);
      const int tb = base(u);
      if (aside) {
        const int sl = slot(u);
        CHECK(hipStreamWaitEvent(s, carry.ev_in[sl], 0));
        CHECK(hipMemcpyAsync(h, carry.in[sl], (size_t)u.n * hb * 4, hipMemcpyDeviceToDevice, s));
        CHECK(hipMemcpyAsync(pre, carry.pre_in[sl], (size_t)u.n * HC * 4, hipMemcpyDeviceToDevice, s));
      } else {
        CHECK(hipMemcpyAsync(h, carry.h + (size_t)u.t0 * hb, (size_t)u.n * hb * 4, hipMemcpyHostToDevice, s));
        CHECK(hipMemcpyAsync(pre, carry.pre + (size_t)u.t0 * HC, (size_t)u.n * HC * 4, hipMemcpyHostToDevice, s));
      }
      if (kind.ratio && !kind.index_source) {  // the selection of the index source it uses
        const int src = kind.idx_from;
        int* rows = topk_buf.at(src) + (size_t)tb * hp.idx_topk;
        if (aside) CHECK(hipMemcpyAsync(rows, carry.topk_in[slot(u)], (size_t)u.n * hp.idx_topk * 4, hipMemcpyDeviceToDevice, s));
        else CHECK(hipMemcpyAsync(rows, carry.topk.at(src) + (size_t)u.t0 * hp.idx_topk, (size_t)u.n * hp.idx_topk * 4, hipMemcpyHostToDevice, s));
        for (int t = 0; t < u.n; t++) {
          const uint8_t k = carry.topk_kind.at(src)[u.t0 + t];
          if (k) topk_cur[tb + t][src] = k == 1 ? iota : rows + (size_t)t * hp.idx_topk;
          else topk_cur[tb + t].erase(src);
        }
      }
      if (kind.uses_cands) {  // the candidate blocks the source picked for each token
        uint8_t* rows = cand_keep + (size_t)tb * cand_nb;
        CHECK(hipMemcpyAsync(rows, carry.cand + (size_t)u.t0 * cand_nb, (size_t)u.n * cand_nb, hipMemcpyHostToDevice, s));
        for (int t = 0; t < u.n; t++) cand_cur[tb + t] = carry.cand_on[u.t0 + t] ? rows + (size_t)t * cand_nb : nullptr;
      }
      if (aside) {
        CHECK(hipEventRecord(carry.ev_taken[slot(u)], s));
        fetch((int)(&u - units.data()) + same_slot);  // the slot's next unit lands while this one computes
      }
      if (kind.engram >= 0) {  // this layer's engram rows of the unit (fetch_engram_rows, one slot), on the main stream:
        const auto te = Clock::now();  // the slot's host rows are free, its last unit's back has waited for its front
        const int e = kind.engram, n_cols = hp.engram_cols(), D = hp.engram_dim;
        const size_t n = (size_t)n_cols * D, row_bytes = mxfp8_row_bytes(D);
        const ggml_tensor* tab = m.engram_table;
        size_t tab_off = 0;
        const int tab_fd = m.file_of(tab->data, tab_off);
        std::vector<char> row(row_bytes);
        float* hrows = h_erows + ((size_t)e * kChunk + tb) * n;
        for (int t = 0; t < u.n; t++) {
          hs.push_back(toks[u.t0 + t]);
          const std::vector<int32_t> rows = engram_rows(hp, hs, e, pos + t);
          for (int c = 0; c < n_cols; c++) {
            const char* src = (const char*)tab->data + (size_t)rows[c] * row_bytes;
            if (tab_fd >= 0 && pread(tab_fd, row.data(), row_bytes, (off_t)(tab_off + (size_t)rows[c] * row_bytes)) == (ssize_t)row_bytes)
              src = row.data();
            mxfp8_to_float(src, hrows + (size_t)t * n + (size_t)c * D, D);
          }
        }
        CHECK(hipMemcpyAsync(erows + (size_t)e * kChunk * n, hrows, (size_t)u.n * n * 4, hipMemcpyHostToDevice, s));
        trace_host("engram fetch", te, Clock::now(), 1);
      }
      block_pre(L, nullptr, u.n);
      if (kind.index_source) {  // its selection, for the layers that use it
        for (int t = 0; t < u.n; t++) {
          auto it = topk_cur[tb + t].find(L);
          carry.topk_kind.at(L)[u.t0 + t] = it == topk_cur[tb + t].end() ? 0 : it->second == iota ? 1 : 2;
        }
        CHECK(hipMemcpyAsync(carry.topk.at(L) + (size_t)u.t0 * hp.idx_topk, topk_buf.at(L) + (size_t)tb * hp.idx_topk,
                             (size_t)u.n * hp.idx_topk * 4, hipMemcpyDeviceToHost, s));
      }
      if (kind.cand_source) {
        for (int t = 0; t < u.n; t++) carry.cand_on[u.t0 + t] = cand_cur[tb + t] != nullptr;
        CHECK(hipMemcpyAsync(carry.cand + (size_t)u.t0 * cand_nb, cand_keep + (size_t)tb * cand_nb, (size_t)u.n * cand_nb, hipMemcpyDeviceToHost, s));
      }
    };
    auto post_u = [&](const Unit& u) {
      at(u);
      // step 230: with loads the cache counts the prompt's last tokens only (its window), as it
      // would have at the end of a prompt it followed chunk by chunk
      cache_observe = !load || u.t0 + u.n > T - opt.cache_window;
      block_post(L, nullptr, u.n);
      cache_observe = true;
      if (aside) {
        const int sl = slot(u);
        CHECK(hipStreamWaitEvent(s, carry.ev_left[sl], 0));  // the slot's last result has left the stage
        CHECK(hipMemcpyAsync(carry.out[sl], h, (size_t)u.n * hb * 4, hipMemcpyDeviceToDevice, s));
        CHECK(hipMemcpyAsync(carry.pre_out[sl], pre, (size_t)u.n * HC * 4, hipMemcpyDeviceToDevice, s));
        CHECK(hipEventRecord(carry.ev_out[sl], s));
        CHECK(hipStreamWaitEvent(carry.st, carry.ev_out[sl], 0));
        CHECK(hipMemcpyAsync(carry.h + (size_t)u.t0 * hb, carry.out[sl], (size_t)u.n * hb * 4, hipMemcpyDeviceToHost, carry.st));
        CHECK(hipMemcpyAsync(carry.pre + (size_t)u.t0 * HC, carry.pre_out[sl], (size_t)u.n * HC * 4, hipMemcpyDeviceToHost, carry.st));
        CHECK(hipEventRecord(carry.ev_left[sl], carry.st));
      } else {
        CHECK(hipMemcpyAsync(carry.h + (size_t)u.t0 * hb, h, (size_t)u.n * hb * 4, hipMemcpyDeviceToHost, s));
        CHECK(hipMemcpyAsync(carry.pre + (size_t)u.t0 * HC, pre, (size_t)u.n * HC * 4, hipMemcpyDeviceToHost, s));
      }
    };
    auto timed = [&](bool front, int k) {  // --trace: the host's side of a unit's front or back
      const auto ta = Clock::now();
      if (front) pre_u(units[k]);
      else post_u(units[k]);
      if (!trace_path.empty())
        trace_host(((front ? "front L" : "back L") + std::to_string(L) + (units[k].slot < 0 ? "" : units[k].slot ? " B" : " A") + " unit " + std::to_string(k) +
                    (front ? " (issue)" : " (experts, issue)")).c_str(), ta, Clock::now(), 3);
    };
    fetch_kind = &kind;
    for (int k = 0; k < same_slot; k++) fetch(k);  // the first unit of each slot
    if (halves) {  // a unit's front is issued before the unit before it gets its back
      timed(true, 0);
      for (int k = 0; k < U; k++) {
        if (k + 1 < U) timed(true, k + 1);
        timed(false, k);
      }
    } else {
      for (int k = 0; k < U; k++) timed(true, k), timed(false, k);
    }
    set_half(-1, 0);
    pos = n_past_;
    cur_layer = -1;
    mark("end");
    CHECK(hipStreamSynchronize(s));
    if (aside) CHECK(hipStreamSynchronize(carry.st));  // the last results are in host memory
    if (profile) {
      for (size_t i = 0; i + 1 < marks.size(); i++) {
        float ms;
        CHECK(hipEventElapsedTime(&ms, marks[i].second, marks[i + 1].second));
        groups[marks[i].first] += ms;
      }
      fold_misses();
      sum.cpu_moe_ms += last.cpu_moe_ms, sum.wait_ms += last.wait_ms;
      sum.gpu_experts += last.gpu_experts, sum.cpu_experts += last.cpu_experts;
    }
    trace_step_end();
    if (!trace_path.empty()) trace_host(("prompt layer " + std::to_string(L) + ": " + std::to_string(T) + " tokens").c_str(), t0, Clock::now(), 3);
  }
  chunked = false;
  if (load) {
    if (cache && cache_layers) {
      load_table(n_run - 1, false);
      cache->step_layer(n_run - 1);
    }
    if (cache) cache->tokens_in(std::min(T, opt.cache_window));
    load_end(n_run - 1, true);
  }
  if (dspark) {  // the draft's rings from the last chunk's positions (a chunk is at least the window), as prefill_chunk
    for (int k = last_chunk_unit; k < U; k++)
      for (int j = 0; j < units[k].n; j++) dspark->seed(n_past_ + units[k].t0 + j, dspark->hid_chunk + (size_t)(base(units[k]) + j) * nh);
    const Unit& ul = units[U - 1];
    CHECK(hipMemcpyAsync(dspark->main_hidden, dspark->hid_chunk + (size_t)(base(ul) + ul.n - 1) * nh, nh * 4, hipMemcpyDeviceToDevice, s));
    CHECK(hipStreamSynchronize(s));
  }
  if (load && cache) {
    const ExpertCache::Stats cs = cache->stats();
    fprintf(stderr, "# expert cache, in prompts so far: %ld swaps started between layers (%ld wanted, summed over the layers), %ld loads published by now\n",
            cs.layer_swaps, cs.layer_wanted, cs.loads_published);
  }
  if (cache) cache->step(load ? 0 : T);  // one boundary for the prompt: no forward is in flight only here (with loads: its tokens are in)
  n_past_ += T;
  tokens_.insert(tokens_.end(), toks.begin(), toks.end());
  last.total_ms = ms_since(t_all);
  if (profile) {
    fprintf(stderr, "# prompt profile: layer by layer, %d units of up to %d, %.0f ms (cpu experts %.0f, waiting for the GPU %.0f; expert-tokens gpu %d cpu %d); GPU timeline:",
            U, halves ? (C + 1) / 2 : C, last.total_ms, sum.cpu_moe_ms, sum.wait_ms, sum.gpu_experts, sum.cpu_experts);
    for (auto& [g, ms] : groups) fprintf(stderr, " %s %.0f", g.c_str(), ms);
    fprintf(stderr, "\n");
  }
  if (load)
    fprintf(stderr, "# prompt loads: %ld experts into %zu borrowed slots (%.1f GB), the host waited %.0f ms for them; the borrowed pairs back in %.0f ms%s%s\n",
            ll.loads, ll.slots.size(), (ll.loads + ll.slots.size()) * 3.0 * (hp.n_embd * (double)hp.n_ff_exp / 32 * 17) / 1e9, ll.wait_ms, ll.back_ms,
            cache ? (" (" + std::to_string(ll.refilled) + " of the slots with other experts than before: the prompt's most used)").c_str() : "",
            ll.short_of ? (std::string("; ") + std::to_string(ll.short_of) + " pairs found no free slot").c_str() : "");
  return true;
}

std::vector<float> Runtime::prefill(const std::vector<int32_t>& tokens) {
  if (tokens.empty()) return {};
  in_prefill = true;
  // chunks through forward_chunk: the dense projections are bit-identical per token at any M
  // (README step 20), the attention part runs token by token, so the window ring and the
  // compressor state end up exactly as after decode() per token
  Times sum;
  std::map<std::string, double> groups;
  int chunks = 0;
  // Which path (docs/prefill.md). Layer by layer (README step 215) when it is asked for, unless:
  // - something needs a chunk's layers together: the routing log's records, or a draft whose
  //   window is longer than a chunk (its rings are seeded from the last chunk's hiddens);
  // - the prompt is too short for its loads to pay (step 232).
  const int n_before_last = (int)tokens.size() - 1;  // the tokens of this part; the last one is decode()'s
  const bool needs_chunks = route_log || (dspark && std::clamp(opt.prefill_chunk, 1, kChunk) < hp.window);
  const bool too_short_to_load = opt.prefill_load && n_before_last < opt.prefill_load_min;
  const bool by_layer = opt.prefill_by_layer && n_before_last > 0 && !needs_chunks && !too_short_to_load;
  if (by_layer && !prefill_layers(std::vector<int32_t>(tokens.begin(), tokens.end() - 1))) {
    in_prefill = false;
    return {};
  }
  for (size_t i = by_layer ? tokens.size() : 0; i + 1 < tokens.size();) {
    if (prefill_stop && prefill_stop()) {  // (README step 154) the caller rewinds
      in_prefill = false;
      return {};
    }
    const size_t n = std::min<size_t>(std::clamp(opt.prefill_chunk, 1, kChunk), tokens.size() - 1 - i);
    prefill_chunk(std::vector<int32_t>(tokens.begin() + i, tokens.begin() + i + n));
    i += n;
    if (profile) {  // the prompt's chunks summed: where prompt processing goes
      sum.total_ms += last.total_ms, sum.cpu_moe_ms += last.cpu_moe_ms, sum.wait_ms += last.wait_ms;
      sum.gpu_experts += last.gpu_experts, sum.cpu_experts += last.cpu_experts;
      for (auto& [g, ms] : last_groups) groups[g] += ms;
      chunks++;
    }
  }
  if (profile && chunks) {
    fprintf(stderr, "# prompt profile: %d chunks of up to %d, %.0f ms (cpu experts %.0f, waiting for the GPU %.0f; expert-tokens gpu %d cpu %d); GPU timeline:",
            chunks, std::clamp(opt.prefill_chunk, 1, kChunk), sum.total_ms, sum.cpu_moe_ms, sum.wait_ms, sum.gpu_experts, sum.cpu_experts);
    for (auto& [g, ms] : groups) fprintf(stderr, " %s %.0f", g.c_str(), ms);
    fprintf(stderr, "\n");
  }
  std::vector<float> logits = decode(tokens.back(), true);
  in_prefill = false;
  return logits;
}

std::vector<float> Runtime::decode(int32_t tok, bool want_logits) {
  auto t0 = Clock::now();
  begin_step(tok);
  const int E = hp.n_embd, HC = hp.hc_mult;
  // embedding (bf16 row of the host table) into hc copies; the first block's pre-mix is copy 0
  std::vector<float> emb(E), one_hot(HC, 0.0f);
  const ggml_bf16_t* row = (const ggml_bf16_t*)((const char*)m.tok_embd->data + (size_t)tok * m.tok_embd->nb[1]);
  for (int i = 0; i < E; i++) emb[i] = ggml_bf16_to_fp32(row[i]);
  one_hot[0] = 1.0f;
  CHECK(hipMemcpyAsync(x, emb.data(), E * 4, hipMemcpyHostToDevice, s));
  CHECK(hipMemcpyAsync(pre, one_hot.data(), HC * 4, hipMemcpyHostToDevice, s));
  k_repeat(x, E, HC, h, s);
  for (int L = 0; L < n_run; L++) block(L, nullptr);
  cur_layer = -1;
  if (dspark) dspark->seed(pos);  // this position's K/V into the draft's window rings
  if (!want_logits || !has_head()) {
    mark("end");
    end_step();
    step_stats();
    last.total_ms = ms_since(t0);
    trace_host("decode (no logits)", t0, Clock::now(), 3);
    return {};
  }
  // head: collapse with the last pre-mix, norm, logits
  mark("head");
  k_hc_pre(h, pre, E, x, s);
  k_rms_norm(x, out_norm, x, E, 1, hp.rms_eps, s);
  k_gemv_bf16(out_w, hp.n_vocab, E, x, logits_d, partial, s);
  std::vector<float> logits(hp.n_vocab);
  mark("end");
  CHECK(hipMemcpyAsync(logits.data(), logits_d, logits.size() * 4, hipMemcpyDeviceToHost, s));
  end_step();
  step_stats();
  last.total_ms = ms_since(t0);
  trace_host("decode", t0, Clock::now(), 3);
  return logits;
}

