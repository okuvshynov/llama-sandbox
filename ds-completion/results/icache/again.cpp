// Preloaded into the engine: every launch of the main thread on die 0 that may run twice does so, to time it with its code in the instruction
// cache and out of it (issue 309). After the engine's own launch K, on the same stream:
//   K K  [read16]  fill | evict  K        the last K is the one to compare: rocprofv3's kernel trace has its time
// evict: 32 KB of straight code, so K's code is out of the instruction cache; fill: as many instructions from 2 KB of code, so K's is still in it.
// read16 reads 16 MB first: K's data, and code that is not in the instruction cache, then come from HBM and not from the L2. The data are the same
// for fill and evict, so evict - fill is the code's cost. Which of the four variants is drawn per launch: in turns they fell into step with
// a benchmark's own turns of sizes.
//   hipcc -O3 --offload-arch=gfx906 -shared -fPIC -o again.so again.cpp -ldl; LD_PRELOAD=again.so (run.sh)
// Not repeated: kernels that work in place, and launches with one pointer twice among the arguments. The engine's output must stay the same.
#include <dlfcn.h>
#include <hip/hip_runtime.h>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <thread>

template <int KB>
__global__ void again_code(int passes, int* out) {
  int a = threadIdx.x;
  asm volatile(".rept 64\n s_sleep 1\n .endr" ::);
#pragma clang loop unroll(disable)
  for (int p = 0; p < passes; p++) asm volatile(".rept %c1\n v_add3_u32 %0, %0, %0, %0\n .endr" : "+v"(a) : "i"(KB * 128));
  if (a == 0x7fffffff && out) out[0] = a;
}
__global__ void again_read16(const int* d, int* out) {
  const int n = 16 << 20 >> 2, me = blockIdx.x * blockDim.x + threadIdx.x, all = gridDim.x * blockDim.x;
  int sum = 0;
  for (int i = me * 16; i < n; i += all * 16) sum += d[i];
  if (sum == 0x7fffffff) out[0] = sum;
}

using Launch = hipError_t (*)(const void*, dim3, dim3, void**, size_t, hipStream_t);
static const std::thread::id g_main = std::this_thread::get_id();
static thread_local bool g_mine = false;
struct Kernel { bool skip; int n_args; };

// the number of a kernel's arguments, from src/*.hip (hipLaunchKernel is not told it); a kernel that is not here, or is 0, is not repeated
static int args_of(const std::string& name) {
  static const std::map<std::string, int> known = {{"rms_norm", 5}, {"gemv_partial_m", 8}, {"gemv_partial", 8}, {"split_sum_m", 4}, {"split_sum", 4},
    {"gemv_head_m", 6}, {"hc_split", 11}, {"hc_pre", 8}, {"hc_post", 6}, {"attn_partial64", 11}, {"attn_partial", 11}, {"attn_combine", 9}, {"kv_finish", 9},
    {"router", 8}, {"swiglu", 5}, {"moe_dispatch", 7}, {"moe_combine", 8}, {"repeat", 4}, {"argmax", 3}, {"quant_act", 5}, {"fp8_gemv_lds", 9},
    {"fp8_gemv_virt", 9}, {"fp8_gemv", 9}, {"canon_quant", 6}, {"canon_groups", 4}, {"canon_gate_up", 7}, {"canon_act", 7}, {"canon_base", 4},
    {"canon_down", 7}, {"gate_up", 0}, {"down_sum", 0}, {"copy16", 3}, {"index_scores", 7}, {"topk", 8}, {"compress_pool", 5}, {"add_parts", 5}};
  for (size_t i = 0; i < name.size(); i++)  // _Z<length><name>...
    if (isdigit(name[i])) {
      const size_t len = strtoul(&name[i], nullptr, 10);
      while (isdigit(name[i])) i++;
      std::string k = name.substr(i, len);
      if (k.size() > 7 && k.compare(k.size() - 7, 7, "_kernel") == 0) k.resize(k.size() - 7);
      const auto it = known.find(k);
      return it == known.end() ? 0 : it->second;
    }
  return 0;
}

extern "C" hipError_t hipLaunchKernel(const void* f, dim3 grid, dim3 block, void** args, size_t shared, hipStream_t s) {
  static const Launch real = (Launch)dlsym(RTLD_NEXT, "hipLaunchKernel");
  const hipError_t r = real(f, grid, block, args, shared, s);
  int dev = -1;
  if (g_mine || r != hipSuccess || std::this_thread::get_id() != g_main || hipGetDevice(&dev) != hipSuccess || dev != 0) return r;
  static std::map<const void*, Kernel> seen;
  auto it = seen.find(f);
  if (it == seen.end()) {
    const char* name = hipKernelNameRefByPtr(f, s);
    const int n = name ? args_of(name) : 0;
    it = seen.emplace(f, Kernel{n == 0, n}).first;
  }
  Kernel& k = it->second;
  if (k.skip) return r;
  for (int i = 0; i < k.n_args; i++)
    for (int j = 0; j < i; j++) {
      uint64_t a, b;
      memcpy(&a, args[i], 8), memcpy(&b, args[j], 8);  // (an int's 8 bytes are not a pointer's)
      if (a == b && a >> 40) return r;
    }
  static int *data = nullptr, *out = nullptr;
  g_mine = true;
  if (!data) (void)hipMalloc(&data, 16 << 20), (void)hipMalloc(&out, 64), (void)hipMemset(data, 0, 16 << 20);
  (void)real(f, grid, block, args, shared, s);
  (void)real(f, grid, block, args, shared, s);
  static std::mt19937 rnd(1);
  const int mode = rnd() % 4;
  if (mode & 2) again_read16<<<256, 256, 0, s>>>(data, out);
  if (mode & 1) again_code<32><<<256, 256, 0, s>>>(1, out);
  else again_code<2><<<256, 256, 0, s>>>(16, out);
  (void)real(f, grid, block, args, shared, s);
  g_mine = false;
  return r;
}
