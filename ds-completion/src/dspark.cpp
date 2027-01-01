#include "dspark.h"

#include "fp8_gemv.h"

#include "fakequant.h"
#include "kernels.h"
#include "mxfp4.h"
#include "rt.h"

#include "ggml.h"
#include "gguf.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#define CHECK(x)                                                                                   \
  do {                                                                                             \
    hipError_t e_ = (x);                                                                           \
    if (e_ != hipSuccess) throw std::runtime_error(std::string(#x) + ": " + hipGetErrorString(e_)); \
  } while (0)

void* DSpark::upload(const void* src, size_t n) {
  void* p;
  CHECK(hipMalloc(&p, n));
  if (src) CHECK(hipMemcpy(p, src, n, hipMemcpyHostToDevice));
  else CHECK(hipMemset(p, 0, n));
  owned.push_back(p);
  return p;
}

DSpark::Fp8 DSpark::fp8(const void* bf16, int N, int K, const std::string& name) {
  std::vector<uint8_t> q((size_t)N * K), sc((size_t)(N / 32) * (K / 32));
  if (fp8_repack_bf16((const uint16_t*)bf16, N, K, q.data(), sc.data()) != 0)
    throw std::runtime_error("dspark: " + name + " is not exact fp8 in 32x32 blocks");
  Fp8 w;
  w.N = N;
  w.K = K;
  w.stride = fp8_row_stride(K);  // README step 101
  if (w.stride != K) {
    std::vector<uint8_t> qp((size_t)N * w.stride + 64, 0);
    for (int r = 0; r < N; r++) memcpy(qp.data() + (size_t)r * w.stride, q.data() + (size_t)r * K, K);
    q.swap(qp);
  }
  w.q = (uint8_t*)upload(q.data(), q.size());
  w.s = (uint8_t*)upload(sc.data(), sc.size());
  return w;
}

DSpark::DSpark(Runtime& r, const std::string& path, bool experts_in_pool, const std::string& keep_file)
    : rt(r), in_pool(experts_in_pool) {
  if (!keep_file.empty() && !experts_in_pool)
    throw std::runtime_error("dspark: --dspark-keep requires --placement (expert pool on the home die)");
  const Hparams& hp = rt.hp;
  const int E = hp.n_embd, HC = hp.hc_mult, HD = hp.head_dim, NH = hp.n_head, F = hp.n_ff_exp;
  if (!fp8_codec_selftest()) throw std::runtime_error("dspark: e4m3 codec mismatch");
  ggml_context* ctx = nullptr;
  gguf_init_params gp = {true, &ctx};
  gguf_context* g = gguf_init_from_file(path.c_str(), gp);
  if (!g) throw std::runtime_error("cannot read " + path);
  auto key_i = [&](const char* k, int def) {
    const int64_t id = gguf_find_key(g, k);
    return id < 0 ? def : (int)gguf_get_val_u32(g, id);
  };
  if (std::string(gguf_get_val_str(g, gguf_find_key(g, "general.architecture"))) != "dflash")
    throw std::runtime_error(path + ": not a dflash (DSpark) GGUF");
  block_size = key_i("dflash.block_size", 5);
  n_expert = key_i("dflash.expert_count", 128);
  n_used = key_i("dflash.expert_used_count", 3);
  if (n_used > kMoeMaxDies + 1) throw std::runtime_error("dspark: more experts per position than k_add_parts sums");
  {
    const int64_t id = gguf_find_key(g, "dflash.expert_weights_scale");
    if (id >= 0) route_scale = gguf_get_val_f32(g, id);
    const int64_t idn = gguf_find_key(g, "dflash.expert_weights_norm");
    if (idn >= 0) route_norm = gguf_get_val_bool(g, idn);
    const int64_t idt = gguf_find_key(g, "dflash.target_layers");
    if (idt < 0) throw std::runtime_error("dspark: no dflash.target_layers");
    for (size_t i = 0; i < gguf_get_arr_n(g, idt); i++) target_layers.push_back(((const int32_t*)gguf_get_arr_data(g, idt))[i]);
    const int64_t idm = gguf_find_key(g, "tokenizer.ggml.mask_token_id");
    if (idm >= 0) noise_id = (int32_t)gguf_get_val_u32(g, idm);
  }
  const int n_layer = key_i("dflash.block_count", 3);
  std::vector<float> clamp(n_layer, 10.0f), clamp_sh(n_layer, 10.0f);
  for (auto [k, v] : {std::make_pair("dflash.swiglu_clamp_exp", &clamp), std::make_pair("dflash.swiglu_clamp_shexp", &clamp_sh)}) {
    const int64_t id = gguf_find_key(g, k);
    if (id >= 0)
      for (int i = 0; i < n_layer && i < (int)gguf_get_arr_n(g, id); i++) (*v)[i] = ((const float*)gguf_get_arr_data(g, id))[i];
  }

  // tensors: mmap the file, data pointers per tensor
  const int fd = open(path.c_str(), O_RDONLY);
  struct stat st;
  if (fd < 0 || fstat(fd, &st) != 0) throw std::runtime_error("dspark: cannot open " + path);
  void* map = mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
  close(fd);
  if (map == MAP_FAILED) throw std::runtime_error("dspark: cannot map " + path);
  const size_t data0 = gguf_get_data_offset(g);
  auto T = [&](const std::string& name, ggml_type type, std::vector<int64_t> ne) -> const void* {
    const int64_t id = gguf_find_tensor(g, name.c_str());
    if (id < 0) throw std::runtime_error("dspark: missing tensor " + name);
    const ggml_tensor* t = ggml_get_tensor(ctx, name.c_str());
    if (t->type != type) throw std::runtime_error("dspark: " + name + " has type " + ggml_type_name(t->type));
    ne.resize(4, 1);
    for (int d = 0; d < 4; d++)
      if (t->ne[d] != ne[d]) throw std::runtime_error("dspark: " + name + " has an unexpected shape");
    const size_t off = data0 + gguf_get_tensor_offset(g, id);
    if (off + ggml_nbytes(t) > (size_t)st.st_size) throw std::runtime_error("dspark: " + name + " runs past the end of the file (truncated?)");
    return (const char*)map + off;
  };
  auto f32 = [&](const std::string& name, const std::vector<int64_t>& ne) {
    int64_t n = 1;
    for (auto v : ne) n *= v;
    return (const float*)upload(T(name, GGML_TYPE_F32, ne), n * 4);
  };

  CHECK(hipSetDevice(rt.opt.gpu));
  hipStream_t up_s;
  CHECK(hipStreamCreate(&up_s));
  L.resize(n_layer);
  size_t bytes = 0;
  for (int i = 0; i < n_layer; i++) {
    LayerW& w = L[i];
    const std::string p = "blk." + std::to_string(i) + ".";
    auto f8 = [&](const char* n, int N, int K) { return fp8(T(p + n + ".weight", GGML_TYPE_BF16, {K, N}), N, K, p + n); };
    w.q_a = f8("attn_q_a", hp.q_lora, E);
    w.q_b = f8("attn_q_b", NH * HD, hp.q_lora);
    w.kv = f8("attn_kv", HD, E);
    w.out_a = f8("attn_output_a", hp.o_groups * hp.o_lora, NH * HD / hp.o_groups);
    w.out_b = f8("attn_output_b", E, hp.o_groups * hp.o_lora);
    w.gate_sh = f8("ffn_gate_shexp", F, E);
    w.up_sh = f8("ffn_up_shexp", F, E);
    w.down_sh = f8("ffn_down_shexp", E, F);
    w.attn_norm = f32(p + "attn_norm.weight", {E});
    w.q_a_norm = f32(p + "attn_q_a_norm.weight", {hp.q_lora});
    w.kv_norm = f32(p + "attn_kv_a_norm.weight", {HD});
    w.sinks = f32(p + "attn_sinks.weight", {NH});
    w.ffn_norm = f32(p + "ffn_norm.weight", {E});
    w.gate_inp = f32(p + "ffn_gate_inp.weight", {E, n_expert});
    w.gate_bias = f32(p + "exp_probs_b.bias", {n_expert});
    const int mix = (2 + HC) * HC;
    w.hc_attn_fn = f32(p + "hc_attn_fn.weight", {(int64_t)E * HC, mix});
    w.hc_attn_base = f32(p + "hc_attn_base.weight", {mix});
    w.hc_attn_scale = f32(p + "hc_attn_scale.weight", {3});
    w.hc_ffn_fn = f32(p + "hc_ffn_fn.weight", {(int64_t)E * HC, mix});
    w.hc_ffn_base = f32(p + "hc_ffn_base.weight", {mix});
    w.hc_ffn_scale = f32(p + "hc_ffn_scale.weight", {3});
    const void* gate_t = T(p + "ffn_gate_exps.weight", GGML_TYPE_MXFP4, {E, F, n_expert});
    const void* up_t = T(p + "ffn_up_exps.weight", GGML_TYPE_MXFP4, {E, F, n_expert});
    const void* down_t = T(p + "ffn_down_exps.weight", GGML_TYPE_MXFP4, {F, E, n_expert});
    if (in_pool) {
      ex_src.push_back({gate_t, up_t, down_t});  // load_experts() puts them in pool slots
    } else {
      w.ex = {fp4_upload(gate_t, E, F, n_expert, up_s), fp4_upload(up_t, E, F, n_expert, up_s),
              fp4_upload(down_t, F, E, n_expert, up_s)};
      bytes += (size_t)3 * n_expert * mxfp4_bytes((size_t)F * E);
    }
    w.clamp = clamp[i];
    w.clamp_sh = clamp_sh[i];
  }
  CHECK(hipStreamDestroy(up_s));
  const int n_t = (int)target_layers.size();
  fc = fp8(T("fc.weight", GGML_TYPE_BF16, {(int64_t)E * n_t, E}), E, E * n_t, "fc");
  enc_norm = f32("enc.output_norm.weight", {E});
  out_norm = f32("output_norm.weight", {E});
  {
    const ggml_tensor* t = ggml_get_tensor(ctx, "markov_w1.weight");
    if (!t) throw std::runtime_error("dspark: no markov_w1");
    rank = (int)t->ne[0];
  }
  const int64_t V = hp.n_vocab;
  const uint16_t* w1 = (const uint16_t*)T("markov_w1.weight", GGML_TYPE_BF16, {rank, V});
  markov_w1.assign(w1, w1 + (size_t)V * rank);
  markov_w2 = (const uint16_t*)upload(T("markov_w2.weight", GGML_TYPE_BF16, {rank, V}), (size_t)V * rank * 2);
  const float* cp = (const float*)T("conf_proj.weight", GGML_TYPE_F32, {E + rank, 1});
  conf_proj.assign(cp, cp + E + rank);
  if (in_pool) {  // the experts are still to be read from the file: unmapped by load_experts
    file_map = map;
    file_bytes = st.st_size;
  } else {
    munmap(map, st.st_size);
  }
  gguf_free(g);
  ggml_free(ctx);

  // scratch and state
  auto dz = [&](size_t n) { return (float*)upload(nullptr, n * 4); };
  const int B = block_size;
  main_hidden = dz((size_t)n_t * E);
  hid_chunk = dz((size_t)Runtime::kChunk * n_t * E);  // a verify chunk's or a prompt chunk's
  {
    std::vector<float> qv(HC, 1.0f / HC);
    quarter = (const float*)upload(qv.data(), (size_t)HC * 4);
  }
  main_x = dz(E);
  main_xm = dz((size_t)kMaxChunk * E);
  kvv_m = dz((size_t)kMaxChunk * HD);
  CHECK(hipEventCreate(&ev_ffn_in));
  CHECK(hipEventCreate(&ev_routed));
  hblk = dz((size_t)B * HC * E);
  h2 = dz((size_t)B * HC * E);
  pre = dz((size_t)B * HC);
  a_pre = dz((size_t)B * HC);
  a_post = dz((size_t)B * HC);
  a_comb = dz((size_t)B * HC * HC);
  f_post = dz((size_t)B * HC);
  f_comb = dz((size_t)B * HC * HC);
  mixes = dz((size_t)B * (2 + HC) * HC);
  xa = dz((size_t)B * E);
  t1 = dz((size_t)B * hp.q_lora);
  qr = dz((size_t)B * hp.q_lora);
  qblk = dz((size_t)B * NH * HD);
  kvv = dz((size_t)B * HD);
  kvblk = dz((size_t)B * HD);
  o = dz((size_t)B * NH * HD);
  oa = dz((size_t)B * hp.o_groups * hp.o_lora);
  y = dz((size_t)B * E);
  ysh = dz((size_t)B * E);
  yr = dz((size_t)B * n_used * E);  // a row per (position, expert)
  gate = dz((size_t)B * F);
  up = dz((size_t)B * F);
  act = dz((size_t)B * F);
  rlog = dz((size_t)B * n_expert);
  rw = dz((size_t)B * 8);
  xfin = dz((size_t)B * E);
  xn = dz((size_t)B * E);
  logits = dz((size_t)B * V);
  mbias = dz(V);
  memb = dz((size_t)B * rank);
  rids = (int*)dz((size_t)B * 8);
  d_ids = (int*)dz(B + 1);
  markov_w1_dev = (const uint16_t*)upload(markov_w1.data(), markov_w1.size() * 2);
  {
    std::vector<int> v(B);
    for (int i = 0; i < B; i++) v[i] = i;
    iota5 = (int*)upload(v.data(), (size_t)B * 4);
  }
  for (int i = 0; i < n_layer; i++) rings.push_back(dz((size_t)hp.window * HD));
  CHECK(hipMalloc(&moe_scratch, fp4_moe_canon_rows_scratch_bytes(E, F, n_used, B)));
  owned.push_back(moe_scratch);
  // --dspark-keep FILE: load only the listed (layer, expert) pairs. The router still outputs
  // expert ids; a device-side table per layer remaps them to the compacted slot indices.
  // Without a keep file: all experts loaded, no remap (id_to_slot_dev empty).
  if (!keep_file.empty()) {
    std::vector<std::vector<bool>> kept(n_layer, std::vector<bool>(n_expert, false));
    FILE* f = fopen(keep_file.c_str(), "r");
    if (!f) throw std::runtime_error("dspark: cannot read " + keep_file);
    char line[256];
    while (fgets(line, sizeof(line), f)) {
      if (line[0] == '#') continue;
      int l, e;
      if (sscanf(line, "%d %d", &l, &e) == 2 && l >= 0 && l < n_layer && e >= 0 && e < n_expert)
        kept[l][e] = true;
    }
    fclose(f);
    // Build per-layer: kept_slots[l] = list of kept expert ids (for loading),
    // id_to_slot_dev[l] = device table [n_expert]: expert_id -> local slot (-1 if not kept)
    kept_slots.resize(n_layer);
    id_to_slot_dev.resize(n_layer, nullptr);
    for (int l = 0; l < n_layer; l++) {
      std::vector<int> h_map(n_expert, -1);
      for (int e = 0; e < n_expert; e++)
        if (kept[l][e]) {
          h_map[e] = (int)kept_slots[l].size();
          kept_slots[l].push_back(e);
        }
      total_kept += (int)kept_slots[l].size();
      id_to_slot_dev[l] = (int*)upload(h_map.data(), n_expert * sizeof(int));
    }
    // Mask the router bias of non-kept experts so the router never selects them
    for (int i = 0; i < n_layer; i++) {
      std::vector<float> bias(n_expert);
      CHECK(hipMemcpy(bias.data(), L[i].gate_bias, (size_t)n_expert * 4, hipMemcpyDeviceToHost));
      for (int e = 0; e < n_expert; e++)
        if (!kept[i][e]) bias[e] -= 1e30f;
      L[i].gate_bias = (const float*)upload(bias.data(), (size_t)n_expert * 4);
    }
    fprintf(stderr, "# dspark: --dspark-keep: %d of %d experts kept\n", total_kept, n_layer * n_expert);
  }
  fprintf(stderr, "# dspark: %d layers, block %d, %d experts top-%d, targets", n_layer, block_size, n_expert, n_used);
  for (int t : target_layers) fprintf(stderr, " %d", t);
  fprintf(stderr, "; %.1f GB on GPU %d%s\n", (bytes + (size_t)n_layer * 165e6) / 1e9, rt.opt.gpu,
          in_pool ? ", its routed experts in the expert pool" : "");
  if (const char* path = getenv("DS_DRAFT_SALIENCY_LOG")) {
    saliency_log = fopen(path, "w");
    if (!saliency_log) throw std::runtime_error("dspark: cannot write " + std::string(path));
    fprintf(saliency_log, "# dspark saliency log v2\n# layer pos block_pos expert_id gate_value act_norm\n");
  }
}

// The routed experts into the home die's pool: the same codes and scales as fp4_upload's (both
// unpack ggml's blocks with fp4_unpack), in slots instead of one array per tensor; a layer's
// GpuExperts is the pool's view moved to its first slot, so the kernels' ids stay expert ids.
int DSpark::pool_slots() const {
  if (!in_pool) return 0;
  return total_kept > 0 ? total_kept : (int)L.size() * n_expert;
}

void DSpark::load_experts(ExpertPool& pool, int base) {
  if (!in_pool) throw std::runtime_error("dspark: load_experts without experts_in_pool");
  const int E = rt.hp.n_embd, F = rt.hp.n_ff_exp;
  const size_t gate_bytes = mxfp4_bytes((size_t)F * E);  // one expert's ggml blocks, gate or up or down
  hipStream_t ls;
  CHECK(hipStreamCreate(&ls));
  int first = base;
  for (size_t l = 0; l < L.size(); l++) {
    if (total_kept > 0) {
      // --dspark-keep: load only the kept experts, into consecutive slots.
      // The layer's GpuExperts view points at its first kept slot; the remap table
      // (id_to_slot_dev) turns router ids into offsets within this view.
      for (int slot = 0; slot < (int)kept_slots[l].size(); slot++) {
        const int e = kept_slots[l][slot];
        auto ex = [&](const void* t) { return (const char*)t + (size_t)e * gate_bytes; };
        pool_load(pool, first + slot, ex(ex_src[l].gate), ex(ex_src[l].up), ex(ex_src[l].down), ls);
      }
      L[l].ex = pool.view;
      for (GpuMatrix* m : {&L[l].ex.gate, &L[l].ex.up, &L[l].ex.down}) {
        m->codes += (size_t)first * pool.slot_bytes;
        m->scales += (size_t)first * pool.slot_bytes;
      }
      first += (int)kept_slots[l].size();
    } else {
      for (int e = 0; e < n_expert; e++) {  // expert e in the layer's slot e
        auto ex = [&](const void* t) { return (const char*)t + (size_t)e * gate_bytes; };
        pool_load(pool, first + e, ex(ex_src[l].gate), ex(ex_src[l].up), ex(ex_src[l].down), ls);
      }
      L[l].ex = pool.view;
      for (GpuMatrix* m : {&L[l].ex.gate, &L[l].ex.up, &L[l].ex.down}) {
        m->codes += (size_t)first * pool.slot_bytes;
        m->scales += (size_t)first * pool.slot_bytes;
      }
      first += n_expert;
    }
  }
  CHECK(hipStreamSynchronize(ls));
  CHECK(hipStreamDestroy(ls));
  munmap(file_map, file_bytes);
  file_map = nullptr;
  ex_src.clear();
}

DSpark::~DSpark() {
  if (ev_ffn_in) (void)hipEventDestroy(ev_ffn_in);
  if (ev_routed) (void)hipEventDestroy(ev_routed);
  if (hidden_log) fclose(hidden_log);
  if (saliency_log) fclose(saliency_log);
  if (!in_pool)  // (in a pool: the slots are the pool's)
    for (LayerW& w : L) {
      fp4_free(w.ex.gate);
      fp4_free(w.ex.up);
      fp4_free(w.ex.down);
    }
  if (file_map) munmap(file_map, file_bytes);
  for (void* p : owned) (void)hipFree(p);
}

int DSpark::target_index(int Lm) const {
  for (size_t i = 0; i < target_layers.size(); i++)
    if (target_layers[i] == Lm) return (int)i;
  return -1;
}

// main_x from this main position's target hiddens, then each draft layer's window K/V for it
void DSpark::seed(int pos, const float* hidden) {
  if (!hidden) hidden = main_hidden;
  const Hparams& hp = rt.hp;
  const int E = hp.n_embd, HD = hp.head_dim, RD = hp.rope_dim;
  hipStream_t s = rt.s;
  auto g8 = [&](const Fp8& w, Runtime::Codes c, float* out) { rt.gemv8(Runtime::Fp8W{w.q, w.s, w.N, w.K, w.stride}, c, out); };
  if (hidden_log) {
    std::vector<float> v(target_layers.size() * E);
    CHECK(hipMemcpyAsync(v.data(), hidden, v.size() * 4, hipMemcpyDeviceToHost, s));
    CHECK(hipStreamSynchronize(s));
    fwrite(v.data(), 4, v.size(), hidden_log);
  }
  rt.quant(hidden, (int)target_layers.size() * E, rt.A);
  g8(fc, rt.A, main_x);
  k_rms_norm(main_x, enc_norm, main_x, E, 1, hp.rms_eps, s);
  rt.quant(main_x, E, rt.A);
  for (size_t l = 0; l < L.size(); l++) {
    g8(L[l].kv, rt.A, kvv);
    k_kv_finish(kvv, L[l].kv_norm, HD, RD, rt.freqs_buf, pos, hp.rms_eps, rings[l] + (size_t)(pos % hp.window) * HD, s);
  }
}

void DSpark::seed_m(int pos0, const float* hidden, int n) {
  if (hidden_log || n == 1) {  // (the log writes position by position)
    for (int i = 0; i < n; i++) seed(pos0 + i, hidden + (size_t)i * target_layers.size() * rt.hp.n_embd);
    return;
  }
  if (n > kMaxChunk) throw std::runtime_error("dspark: seed_m of " + std::to_string(n));
  const Hparams& hp = rt.hp;
  const int E = hp.n_embd, HD = hp.head_dim, RD = hp.rope_dim, NT = (int)target_layers.size();
  hipStream_t s = rt.s;
  auto g8 = [&](const Fp8& w, Runtime::Codes c, float* out) { rt.gemv8(Runtime::Fp8W{w.q, w.s, w.N, w.K, w.stride}, c, out, 0, n); };
  rt.quant(hidden, NT * E, rt.A, n);
  g8(fc, rt.A, main_xm);
  k_rms_norm(main_xm, enc_norm, main_xm, E, n, hp.rms_eps, s);
  rt.quant(main_xm, E, rt.A, n);
  for (size_t l = 0; l < L.size(); l++) {
    g8(L[l].kv, rt.A, kvv_m);
    for (int i = 0; i < n; i++)
      k_kv_finish(kvv_m + (size_t)i * HD, L[l].kv_norm, HD, RD, rt.freqs_buf, pos0 + i, hp.rms_eps,
                  rings[l] + (size_t)((pos0 + i) % hp.window) * HD, s);
  }
}

// the copies of every mark, at startup (Runtime::alloc_request_buffers)
void DSpark::alloc_marks() {
  const size_t n = (size_t)rt.hp.window * rt.hp.head_dim * 4;
  for (std::vector<float*>& rings_mark : this->rings_mark)
    for (size_t l = 0; l < rings.size(); l++) rings_mark.push_back((float*)upload(nullptr, n));
  CHECK(hipDeviceSynchronize());  // the buffers' zero fill is on no stream
}

void DSpark::mark_rings(bool restore, int slot) {
  const size_t n = (size_t)rt.hp.window * rt.hp.head_dim * 4;
  std::vector<float*>& rings_mark = this->rings_mark[slot];
  for (size_t l = 0; l < rings.size(); l++)
    CHECK(hipMemcpyAsync(restore ? rings[l] : rings_mark[l], restore ? rings_mark[l] : rings[l], n, hipMemcpyDeviceToDevice, rt.s));
}

// The block's positions go through each layer together: projections, mixes, experts and the
// head as multi-token calls (one weight read; every kernel bit-identical per row to its
// single-row form, so the drafts are the same as one position at a time). Attention per
// position, after every position's K/V is written. The Markov step runs on the GPU (row gather,
// bias GEMV, argmax), left to right; one host sync at the end.
DraftResult DSpark::draft(int32_t anchor, int pos, bool keep_logits) {
  const auto t_call0 = Clock::now();
  const Hparams& hp = rt.hp;
  const int E = hp.n_embd, HC = hp.hc_mult, HD = hp.head_dim, NH = hp.n_head, RD = hp.rope_dim, F = hp.n_ff_exp;
  const int B = block_size, MIX = (2 + HC) * HC;
  const int64_t V = hp.n_vocab;
  const float eps = hp.rms_eps;
  hipStream_t s = rt.s;
  const float* freqs = rt.freqs_buf;  // window-only layers: rope_base, no YaRN
  auto g8 = [&](const Fp8& w, Runtime::Codes c, float* out, int rpg, int M) {
    rt.gemv8(Runtime::Fp8W{w.q, w.s, w.N, w.K, w.stride}, c, out, rpg, M);
  };
  const bool tracing = !rt.trace_path.empty();  // README step 86: the parts as spans in --trace
  static std::vector<std::pair<std::string, hipEvent_t>> ev;
  static std::vector<int> ev_layer;  // the draft layer of each mark (-1 outside the layers)
  size_t ev_i = 0;
  int cur_l = -1;
  auto mark = [&](const char* name) {
    if (!tracing) return;
    if (ev_i == ev.size()) {
      hipEvent_t e;
      CHECK(hipEventCreate(&e));
      ev.emplace_back(name, e);
      ev_layer.push_back(-1);
    }
    ev[ev_i].first = name;
    ev_layer[ev_i] = cur_l;
    CHECK(hipEventRecord(ev[ev_i].second, s));
    ev_i++;
  };
  mark("embed");
  // the block's input: [anchor, noise, ...] embedded, hc copies, identity pre-mix
  {
    if (noise_id < 0 || noise_id >= rt.m.tok_embd->ne[1]) throw std::runtime_error("dspark: the noise token id is outside the vocabulary");
    // members, not locals: the copies below are asynchronous and must find them after this scope
    std::vector<float>&emb = in_emb, &one_hot = in_one_hot;
    std::vector<int32_t>& ids = in_ids;
    emb.assign((size_t)B * E, 0.0f);
    one_hot.assign((size_t)B * HC, 0.0f);
    ids.assign(B + 1, noise_id);
    ids[0] = anchor;
    for (int j = 0; j < B; j++) {
      const ggml_bf16_t* row = (const ggml_bf16_t*)((const char*)rt.m.tok_embd->data + (size_t)ids[j] * rt.m.tok_embd->nb[1]);
      for (int i = 0; i < E; i++) emb[(size_t)j * E + i] = ggml_bf16_to_fp32(row[i]);
      one_hot[(size_t)j * HC] = 1.0f;
    }
    CHECK(hipMemcpyAsync(xa, emb.data(), emb.size() * 4, hipMemcpyHostToDevice, s));
    CHECK(hipMemcpyAsync(pre, one_hot.data(), one_hot.size() * 4, hipMemcpyHostToDevice, s));
    CHECK(hipMemcpyAsync(d_ids, ids.data(), 4, hipMemcpyHostToDevice, s));  // the anchor; the rest are drafted
    for (int j = 0; j < B; j++) k_repeat(xa + (size_t)j * E, E, HC, hblk + (size_t)j * HC * E, s);
  }
  std::vector<float> dbg;  // debug_log: [layer][attn_in, attn_out, ffn_in, ffn_out][block][E]
  auto keep = [&](size_t l, int what, const float* d) {
    if (!debug_log) return;
    dbg.resize(L.size() * 4 * B * E);
    CHECK(hipMemcpyAsync(dbg.data() + (l * 4 + what) * B * E, d, (size_t)B * E * 4, hipMemcpyDeviceToHost, s));
    CHECK(hipStreamSynchronize(s));
  };

  for (size_t l = 0; l < L.size(); l++) {
    const LayerW& w = L[l];
    cur_l = (int)l;
    mark("hc");
    // attention: mixes, then q and K/V for every block position (it attends to itself both ways)
    k_gemv_f32_m(w.hc_attn_fn, MIX, E * HC, hblk, B, mixes, rt.partial, s);
    k_hc_split(hblk, E * HC, mixes, w.hc_attn_scale, w.hc_attn_base, eps, hp.hc_eps, hp.hc_iters, a_pre, a_post, a_comb, s, B);
    k_hc_pre_norm(hblk, pre, w.attn_norm, E, eps, xa, s, B);
    keep(l, 0, xa);
    mark("attn.proj");
    rt.quant(xa, E, rt.A, B);
    g8(w.q_a, rt.A, t1, 0, B);
    k_rms_norm(t1, w.q_a_norm, qr, hp.q_lora, B, eps, s);
    rt.quant(qr, hp.q_lora, rt.B, B);
    g8(w.q_b, rt.B, qblk, 0, B);
    g8(w.kv, rt.A, kvv, 0, B);
    for (int j = 0; j < B; j++) {
      const int pj = pos + 1 + j;
      k_rope(qblk + (size_t)j * NH * HD, NH, HD, RD, freqs, pj, Rope::Apply, s);
      k_kv_finish(kvv + (size_t)j * HD, w.kv_norm, HD, RD, freqs, pj, eps, kvblk + (size_t)j * HD, s);
    }
    mark("attn.core");
    for (int j = 0; j < B; j++) {
      // window ring (main positions <= pos) + all block positions
      float* oj = o + (size_t)j * NH * HD;
      k_attn_decode(qblk + (size_t)j * NH * HD, NH, HD, rings[l], hp.window, pos, kvblk, iota5, B, w.sinks,
                    1.0f / sqrtf((float)HD), oj, rt.att_scratch, s);
      k_rope(oj, NH, HD, RD, freqs, pos + 1 + j, Rope::Undo, s);
    }
    mark("attn.out");
    rt.quant(o, NH * HD, rt.B, B);
    g8(w.out_a, rt.B, oa, hp.o_lora, B);
    rt.quant(oa, hp.o_groups * hp.o_lora, rt.B, B);
    g8(w.out_b, rt.B, y, 0, B);
    keep(l, 1, y);
    k_hc_post(y, hblk, a_post, a_comb, E, h2, s, B);
    std::swap(hblk, h2);
    // FFN: routed (3 of 128, on this die) + shared, every block position at once
    mark("hc");
    k_gemv_f32_m(w.hc_ffn_fn, MIX, E * HC, hblk, B, mixes, rt.partial, s);
    // pre <- ffn_pre: the next layer's attention mix
    k_hc_split(hblk, E * HC, mixes, w.hc_ffn_scale, w.hc_ffn_base, eps, hp.hc_eps, hp.hc_iters, pre, f_post, f_comb, s, B);
    k_hc_pre_norm(hblk, a_pre, w.ffn_norm, E, eps, xa, s, B);
    keep(l, 2, xa);
    mark("ffn.routed");
    k_gemv_f32_m(w.gate_inp, n_expert, E, xa, B, rlog, rt.partial, s);
    k_router(rlog, w.gate_bias, n_expert, n_used, route_norm, route_scale, rids, rw, s, B, 8);
    if (total_kept > 0)  // --dspark-keep: remap router expert ids to compacted slot indices
      k_remap_ids(rids, id_to_slot_dev[l], B, 8, n_used, s);
    // the routed experts on the home die's second stream, next to the shared expert (as the main
    // model's own experts there): they wait for the ids, the sum waits for them
    hipStream_t sx = rt.s_local ? rt.s_local : s;  // (no placement: no second stream)
    if (sx != s) {
      CHECK(hipEventRecord(ev_ffn_in, s));
      CHECK(hipStreamWaitEvent(sx, ev_ffn_in, 0));
    }
    fp4_moe_canon_rows(w.ex, xa, ExpertSel{rids, rw, nullptr, 8}, n_used, B, w.clamp, yr, moe_scratch, sx);
    if (sx != s) CHECK(hipEventRecord(ev_routed, sx));
    mark("ffn.shared");
    rt.quant(xa, E, rt.A, B);
    g8(w.gate_sh, rt.A, gate, 0, B);
    g8(w.up_sh, rt.A, up, 0, B);
    k_swiglu(gate, up, w.clamp_sh, B * F, act, s);
    rt.quant(act, F, rt.B, B);
    g8(w.down_sh, rt.B, ysh, 0, B);
    if (rt.s_local) CHECK(hipStreamWaitEvent(s, ev_routed, 0));
    for (int j = 0; j < B; j++) {
      const float* parts[kMoeMaxDies + 1] = {};  // the position's rows, in the router's order (as the main model's)
      for (int i = 0; i < n_used; i++) parts[i] = yr + (size_t)(j * n_used + i) * E;
      k_add_parts(ysh + (size_t)j * E, parts, n_used, y + (size_t)j * E, E, s);
    }
    keep(l, 3, y);
    if (saliency_log) {  // study: per routing decision, (layer, pos, block_pos, expert_id, gate_value, ||expert_out||_2)
      std::vector<int> h_ids((size_t)B * 8);
      std::vector<float> h_rw((size_t)B * 8), h_yr((size_t)B * n_used * E);
      CHECK(hipMemcpyAsync(h_ids.data(), rids, h_ids.size() * 4, hipMemcpyDeviceToHost, s));
      CHECK(hipMemcpyAsync(h_rw.data(), rw, h_rw.size() * 4, hipMemcpyDeviceToHost, s));
      CHECK(hipMemcpyAsync(h_yr.data(), yr, h_yr.size() * 4, hipMemcpyDeviceToHost, s));
      CHECK(hipStreamSynchronize(s));
      for (int j = 0; j < B; j++)
        for (int i = 0; i < n_used; i++) {
          const float* row = h_yr.data() + ((size_t)j * n_used + i) * E;
          float norm = 0.0f;
          for (int k = 0; k < E; k++) norm += row[k] * row[k];
          fprintf(saliency_log, "%d %d %d %d %.6f %.6f\n", (int)l, pos, j, h_ids[j * 8 + i], h_rw[j * 8 + i], sqrtf(norm));
        }
    }
    k_hc_post(y, hblk, f_post, f_comb, E, h2, s, B);
    std::swap(hblk, h2);
  }
  if (debug_log) {
    fwrite(dbg.data(), 4, dbg.size(), debug_log);
    fclose(debug_log);
    debug_log = nullptr;
  }
  cur_l = -1;
  mark("head");
  // head: collapse, the draft's norm, the main model's head (one read for the whole block)
  k_hc_pre(hblk, pre, E, xfin, s, B);
  k_rms_norm(xfin, out_norm, xn, E, B, eps, s);
  rt.head_logits(xn, B, logits);
  // Markov head, left to right on the GPU: bias from the previous token's rank-256 embedding,
  // then greedy
  mark("markov");
  for (int i = 0; i < B; i++) {
    float* lg = logits + (size_t)i * V;
    k_gather_bf16_row(markov_w1_dev, d_ids + i, rank, memb + (size_t)i * rank, s);
    k_gemv_bf16(markov_w2, (int)V, rank, memb + (size_t)i * rank, mbias, rt.partial, s);
    const float* parts[1] = {mbias};
    k_add_parts(lg, parts, 1, lg, (int)V, s);
    k_argmax(lg, (int)V, d_ids + i + 1, s);
  }
  mark("copy");
  const auto t_issued = Clock::now();  // every kernel issued (the copies below block)
  DraftResult r;
  r.ids.resize(B + 1);
  std::vector<float> xf((size_t)B * E), emb((size_t)B * rank);
  CHECK(hipMemcpyAsync(r.ids.data(), d_ids, (size_t)(B + 1) * 4, hipMemcpyDeviceToHost, s));
  CHECK(hipMemcpyAsync(xf.data(), xfin, xf.size() * 4, hipMemcpyDeviceToHost, s));
  CHECK(hipMemcpyAsync(emb.data(), memb, emb.size() * 4, hipMemcpyDeviceToHost, s));
  if (keep_logits) {
    r.logits.resize((size_t)B * V);
    CHECK(hipMemcpyAsync(r.logits.data(), logits, r.logits.size() * 4, hipMemcpyDeviceToHost, s));
  }
  mark("end");
  CHECK(hipStreamSynchronize(s));
  if (tracing) rt.trace_host("draft: issue", t_call0, t_issued, 3);
  if (tracing && ev_i > 1) {  // on the host clock from the end, which completed just before the sync returned
    const double t_end = rt.trace_us();
    std::vector<double> at(ev_i);
    for (size_t i = 0; i < ev_i; i++) {
      float a;
      CHECK(hipEventElapsedTime(&a, ev[i].second, ev[ev_i - 1].second));
      at[i] = t_end - a * 1000.0;
    }
    rt.trace_evs.push_back({"draft (GPU)", 2, at[0], at[ev_i - 1] - at[0], ""});
    for (size_t i = 0; i + 1 < ev_i; i++) {
      if (ev_layer[i] >= 0 && (i == 0 || ev_layer[i - 1] != ev_layer[i])) {
        size_t j = i;
        while (j + 1 < ev_i && ev_layer[j] == ev_layer[i]) j++;
        rt.trace_evs.push_back({"draft layer " + std::to_string(ev_layer[i]), 2, at[i], at[j] - at[i], ""});
      }
      std::string name = std::string("draft.") + ev[i].first;
      if (ev_layer[i] >= 0) name += " L" + std::to_string(ev_layer[i]);
      rt.trace_evs.push_back({name, 2, at[i], at[i + 1] - at[i], ""});
    }
  }
  r.conf.resize(B);
  for (int i = 0; i < B; i++) {
    float c = 0.0f;
    for (int k = 0; k < E; k++) c += conf_proj[k] * xf[(size_t)i * E + k];
    for (int k = 0; k < rank; k++) c += conf_proj[E + k] * emb[(size_t)i * rank + k];
    r.conf[i] = c;
  }
  return r;
}
