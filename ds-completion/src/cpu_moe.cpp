#include "cpu_moe.h"

#include "mxfp4.h"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace {

// a weight block (src/mxfp4.h); the activations are quantized in blocks of the same 32 (act_quant)
constexpr int QB = kMxfp4Block;

// 32-row tasks handed out two at a time (README step 82)
constexpr int kTaskPair = 2;

// scratch that only grows
template <class T>
void at_least(std::vector<T>& v, size_t n) {
  if (v.size() < n) v.resize(n);
}
const uint8_t* expert_base(const ggml_tensor* t, int e) { return (const uint8_t*)t->data + (size_t)e * t->nb[2]; }

}  // namespace

CpuMoeKernel::CpuMoeKernel(int n_embd, int n_ff, int k_max, int nt) : E(n_embd), F(n_ff), n_threads(nt) {
  t_end_gu.resize(nt);
  t_end_d.resize(nt);
  gate_out.resize((size_t)k_max * F);
  up_out.resize((size_t)k_max * F);
  act_q.resize((size_t)k_max * F);
  down_out.resize((size_t)k_max * E);
  act_c.resize(k_max);
}

void CpuMoeKernel::forward_canon(const CpuExperts& L, const float* x, const int* ids, const float* w, int k, float* y) {
  forward_canon_rows(L, x, ids, w, k, down_out.data());
  for (int i = 0; i < E; i++) {
    float v = 0.0f;
    for (int j = 0; j < k; j++) v += down_out[(size_t)j * E + i];
    y[i] = v;
  }
}

void CpuMoeKernel::forward_canon_rows(const CpuExperts& L, const float* x, const int* ids, const float* w, int k, float* rows) {
  constexpr int CH = 32;  // rows per task
  canon_act_size(E, x_c);
  for (int j = 0; j < k; j++) canon_act_size(F, act_c[j]);
  const size_t gu_row = L.gate->nb[1], d_row = L.down->nb[1];
  const int gu_tasks = k * 2 * (F / CH), d_tasks = k * (E / CH);
  int nthr = 1;
  last_call.t[0] = Clock::now();
#pragma omp parallel num_threads(n_threads)
  {
    const int tid = omp_get_thread_num();
#pragma omp master
    nthr = omp_get_num_threads();
    // the input's digits by one thread (README step 80: with the AVX-512 canon_act_blocks ~7 us;
    // written by the whole team they cost every later read of them ~2x)
#pragma omp single
    canon_act_blocks(x, 0, E / QB, x_c);
#pragma omp master
    last_call.t[1] = Clock::now();
#pragma omp for schedule(dynamic, kTaskPair) nowait  // README step 82: static waited for the core that idled longest
    for (int t = 0; t < gu_tasks; t++) {
      const int per = F / CH, j = t / (2 * per), m = (t / per) % 2, c = t % per;
      const ggml_tensor* W = m ? L.up : L.gate;
      float* out = (m ? up_out.data() : gate_out.data()) + (size_t)j * F;
      canon_dot_rows(expert_base(W, ids[j]), gu_row, x_c, c * CH, (c + 1) * CH, out);
    }
    t_end_gu[tid] = Clock::now();  // this thread's last gate / up task (last_call's spread)
#pragma omp barrier
#pragma omp master
    last_call.t[2] = Clock::now();
    // each expert's activation and its digits, by one thread (README step 80)
#pragma omp for schedule(static)
    for (int j = 0; j < k; j++) {
      float* a = act_q.data() + (size_t)j * F;
      canon_swiglu(gate_out.data() + (size_t)j * F, up_out.data() + (size_t)j * F, w[j], L.limit, F, a);
      canon_act_blocks(a, 0, F / QB, act_c[j]);
    }
#pragma omp master
    last_call.t[3] = Clock::now();
#pragma omp for schedule(dynamic, kTaskPair) nowait
    for (int t = 0; t < d_tasks; t++) {
      const int per = E / CH, j = t / per, c = t % per;
      canon_dot_rows(expert_base(L.down, ids[j]), d_row, act_c[j], c * CH, (c + 1) * CH, rows + (size_t)j * E);
    }
    t_end_d[tid] = Clock::now();
  }
  last_call.t[4] = Clock::now();
  fill_spreads(nthr);
}

// last_call's per-phase spread: the last thread's end of its tasks minus the first's
void CpuMoeKernel::fill_spreads(int nthr) {
  auto spread = [&](const std::vector<Clock::time_point>& v) {
    auto lo = v[0], hi = v[0];
    for (int i = 1; i < nthr; i++) lo = std::min(lo, v[i]), hi = std::max(hi, v[i]);
    return std::chrono::duration<double, std::micro>(hi - lo).count();
  };
  last_call.gu_spread_us = spread(t_end_gu);
  last_call.d_spread_us = spread(t_end_d);
}

uint64_t CpuMoeKernel::touch(const CpuExperts& L, const int* ids, int k) {
  constexpr int CH = 32;
  const size_t gu_row = L.gate->nb[1], d_row = L.down->nb[1];
  const int gu_tasks = k * 2 * (F / CH), d_tasks = k * (E / CH);
  uint64_t total = 0;
#pragma omp parallel num_threads(n_threads) reduction(^ : total)
  {
    __m512i acc = _mm512_setzero_si512();
    auto rd = [&](const uint8_t* p, size_t n) {
      for (size_t i = 0; i + 64 <= n; i += 64) acc = _mm512_xor_si512(acc, _mm512_loadu_si512(p + i));
    };
#pragma omp for schedule(static)
    for (int t = 0; t < gu_tasks; t++) {
      const int per = F / CH, j = t / (2 * per), m = (t / per) % 2, c = t % per;
      rd(expert_base(m ? L.up : L.gate, ids[j]) + (size_t)c * CH * gu_row, CH * gu_row);
    }
#pragma omp for schedule(static)
    for (int t = 0; t < d_tasks; t++) {
      const int per = E / CH, j = t / per, c = t % per;
      rd(expert_base(L.down, ids[j]) + (size_t)c * CH * d_row, CH * d_row);
    }
    total ^= (uint64_t)_mm512_reduce_add_epi64(acc);
  }
  return total;
}

void CpuMoeKernel::forward_batch(const CpuExperts& L, const float* x, int T, const CpuRoute* routes, float* out) {
  constexpr int CH = 32;  // rows per task
  auto ms = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
  const auto t_start = Clock::now();
  // (token, expert) pairs in token order, then list order; grouped by expert. Nothing here gives memory back between
  // calls: T and P change with every layer, and scratch that followed them was allocated and zeroed again each time (step 385)
  b_pairs.clear();
  b_order.clear();
  for (int t = 0; t < T; t++)
    for (int j = 0; j < routes[t].count; j++) {
      b_order.push_back((uint64_t)routes[t].ids[j] << 32 | b_pairs.size());
      b_pairs.push_back({t, j});
    }
  const int P = (int)b_pairs.size();
  if (P == 0) return;
  std::sort(b_order.begin(), b_order.end());  // by expert, then by pair
  b_groups.clear();
  for (int i = 0; i < P; i++) {
    const int e = (int)(b_order[i] >> 32);
    if (b_groups.empty() || b_groups.back().e != e) b_groups.push_back({e, i, 0});
    b_groups.back().n++;
  }
  const Group* groups = b_groups.data();
  const int G = (int)b_groups.size();
  bstats.calls++;
  bstats.pairs += P;
  bstats.experts += G;
  for (const Group& g : b_groups) bstats.by_tokens[g.n == 1 ? 0 : g.n < 4 ? 1 : g.n < 8 ? 2 : g.n < 16 ? 3 : 4]++;
  at_least(b_gate, (size_t)P * F);
  at_least(b_up, (size_t)P * F);
  for (int t = (int)b_xc.size(); t < T; t++) canon_act_size(E, b_xc.emplace_back());
  for (int p = (int)b_ac.size(); p < P; p++) canon_act_size(F, b_ac.emplace_back());
  const size_t gu_row = L.gate->nb[1], d_row = L.down->nb[1];
  const int per_f = F / CH, per_e = E / CH;
  // the inputs and the output rows of the pairs in b_order's order: a group's are [first, first + n)
  at_least(b_gu_in, P);
  at_least(b_d_in, P);
  at_least(b_gate_to, P);
  at_least(b_up_to, P);
  at_least(b_down_to, P);
  for (int i = 0; i < P; i++) {
    const size_t p = (uint32_t)b_order[i];
    b_gu_in[i] = &b_xc[b_pairs[p].tok];
    b_d_in[i] = &b_ac[p];
    b_gate_to[i] = b_gate.data() + p * F;
    b_up_to[i] = b_up.data() + p * F;
    b_down_to[i] = out + p * E;
  }
  Clock::time_point tp[5];
  int nthr = 1;
  tp[0] = Clock::now();
  // the two weight phases (schedule(runtime)): dynamic in pairs of 32-row tasks (README step 82: a
  // thread streams 64 contiguous rows before it jumps; -12-13% per cold call with 2-6 experts
  // after the runtime's idle gap, against single tasks; larger chunks wait on the slowest core)
  omp_set_schedule(batch_sched == kStatic ? omp_sched_static : omp_sched_dynamic, batch_sched == kStatic ? 0 : kTaskPair);
#pragma omp parallel num_threads(n_threads)
  {
    // the inputs: each token's digits by one thread (README step 80: written by the whole team they
    // cost every later read ~2x; the AVX-512 canon_act_blocks takes ~7 us per token)
#pragma omp for schedule(static)
    for (int t = 0; t < T; t++)
      if (routes[t].count) canon_act_blocks(x + (size_t)t * E, 0, E / QB, b_xc[t]);
#pragma omp master
    tp[1] = Clock::now();
#pragma omp master
    nthr = omp_get_num_threads();
    // gate and up rows: per expert, every row once for all its tokens
#pragma omp for schedule(runtime) nowait
    for (int task = 0; task < G * 2 * per_f; task++) {
      const int g = task / (2 * per_f), m = (task / per_f) % 2, c = task % per_f;
      const uint8_t* base = expert_base(m ? L.up : L.gate, groups[g].e);
      float* const* ys = (m ? b_up_to : b_gate_to).data() + groups[g].first;
      const CanonAct* const* in = b_gu_in.data() + groups[g].first;
      const int nx = groups[g].n;
      // one token: the one-token routine (canon_dot_rows_multi's L1 round trip of the decoded
      // weights and 2 rows per step cost 35% at one expert; README step 57); the same bits
      if (nx == 1) canon_dot_rows(base, gu_row, *in[0], c * CH, (c + 1) * CH, ys[0]);
      else canon_dot_rows_multi(base, gu_row, in, nx, c * CH, (c + 1) * CH, ys);
    }
    t_end_gu[omp_get_thread_num()] = Clock::now();  // this thread's last gate / up task (last_call)
#pragma omp barrier
#pragma omp master
    tp[2] = Clock::now();
    // each pair's activation (in place) and its digits, by one thread (README step 80)
#pragma omp for schedule(static)
    for (int p = 0; p < P; p++) {
      float* a = b_gate.data() + (size_t)p * F;
      canon_swiglu(a, b_up.data() + (size_t)p * F, routes[b_pairs[p].tok].w[b_pairs[p].j], L.limit, F, a);
      canon_act_blocks(a, 0, F / QB, b_ac[p]);
    }
#pragma omp master
    tp[3] = Clock::now();
    // down rows: per expert, every row once for all its tokens
#pragma omp for schedule(runtime) nowait
    for (int task = 0; task < G * per_e; task++) {
      const int g = task / per_e, c = task % per_e;
      const uint8_t* base = expert_base(L.down, groups[g].e);
      float* const* ys = b_down_to.data() + groups[g].first;
      const CanonAct* const* in = b_d_in.data() + groups[g].first;
      const int nx = groups[g].n;
      if (nx == 1) canon_dot_rows(base, d_row, *in[0], c * CH, (c + 1) * CH, ys[0]);
      else canon_dot_rows_multi(base, d_row, in, nx, c * CH, (c + 1) * CH, ys);
    }
    t_end_d[omp_get_thread_num()] = Clock::now();
#pragma omp barrier
#pragma omp master
    tp[4] = Clock::now();
  }
  for (int i = 0; i < 5; i++) last_call.t[i] = tp[i];
  fill_spreads(nthr);
  bstats.prep += ms(t_start, tp[0]);
  bstats.inputs += ms(tp[0], tp[1]);
  bstats.gate_up += ms(tp[1], tp[2]);
  bstats.act += ms(tp[2], tp[3]);
  bstats.down += ms(tp[3], tp[4]);
}
