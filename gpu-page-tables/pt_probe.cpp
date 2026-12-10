// pt_probe: what registering host memory for GPU copies costs in GPU memory, and who can see it.
//
// hipHostRegister pins host pages and writes the GPU's own page tables for them, so that the GPU
// can read the pages directly. Those page tables live in the GPU's memory. hipMemGetInfo does not
// count them; the kernel's counter in sysfs does. How large they are depends on how the host
// pages lie in physical memory: a 2 MiB run of contiguous pages takes one entry, 512 scattered
// 4 KiB pages take 512.
//
//   pt_probe 4k|2m [--gb N] [--devs N] [--piece-mb N] [--threads N]
//
// How the N GiB of anonymous host memory are made before they are registered:
//   4k   huge pages forbidden (MADV_NOHUGEPAGE), every page first touched in random order: the
//        pages are scattered in physical memory, the worst case
//   2m   huge pages asked for (MADV_HUGEPAGE), touched in order: the best case
//
// It prints, per GPU, the free memory by the kernel's count and by the driver's: before, after
// the memory is made, after it is registered, after it is unregistered, after a copy from a part
// registered again, and after the memory is unmapped. README.md has what was measured.
#include <hip/hip_runtime.h>

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#define CHECK(x)                                                                                   \
  do {                                                                                             \
    hipError_t e_ = (x);                                                                           \
    if (e_ != hipSuccess) throw std::runtime_error(std::string(#x) + ": " + hipGetErrorString(e_)); \
  } while (0)

static const size_t kGiB = 1ull << 30, kMiB = 1ull << 20, kPage = 4096;

static double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// one value from the card's sysfs directory, found by the device's PCI address
static bool sysfs_value(int dev, const char* name, size_t* v) {
  char id[32] = {};
  if (hipDeviceGetPCIBusId(id, sizeof id - 1, dev) != hipSuccess) return false;
  for (char* c = id; *c; c++) *c = (char)tolower((unsigned char)*c);
  FILE* f = fopen((std::string("/sys/bus/pci/devices/") + id + "/" + name).c_str(), "r");
  if (!f) return false;
  unsigned long long x = 0;
  const bool ok = fscanf(f, "%llu", &x) == 1;
  fclose(f);
  *v = x;
  return ok;
}

struct Snap {
  std::string name;
  double t;
  std::vector<size_t> kernel_used, driver_used;  // bytes, per device
};

static void print_usage(int n_devices) {
  for (int d = 0; d < n_devices; d++) {
    size_t kernel_used = 0;
    if (!sysfs_value(d, "mem_info_vram_used", &kernel_used)) {
        throw std::runtime_error("no mem_info_vram_used in sysfs for device " + std::to_string(d));
    }
    size_t hip_free, hip_total;
    CHECK(hipSetDevice(d));
    CHECK(hipMemGetInfo(&hip_free, &hip_total));
    printf("D%d: K:%.1lfMiB, H:%.1lfMiB | ", d, kernel_used / double(kMiB), (hip_total - hip_free) / double(kMiB));
  }
  printf("\n");
}

// a line of /proc/self/smaps_rollup, in kB (0 if absent)
static size_t smaps_kb(const char* key) {
  FILE* f = fopen("/proc/self/smaps_rollup", "r");
  if (!f) return 0;
  char line[256];
  size_t v = 0;
  const size_t n = strlen(key);
  while (fgets(line, sizeof line, f))
    if (!strncmp(line, key, n) && line[n] == ':') v = strtoull(line + n + 1, nullptr, 10);
  fclose(f);
  return v;
}

template <class F>
static void in_threads(int n_threads, size_t n_items, F f) {
  std::vector<std::thread> th;
  for (int t = 0; t < n_threads; t++)
    th.emplace_back([=] {
      for (size_t i = t; i < n_items; i += n_threads) f(i);
    });
  for (auto& x : th) x.join();
}

int main(int argc, char** argv) {
  try {
    if (argc < 2) throw std::runtime_error("usage: pt_probe 4k|2m [--gb N] [--devs N] [--piece-mb N] [--threads N]");
    const std::string mode = argv[1];
    size_t gb = 256, piece_mb = 1024;
    int threads = 16;
    for (int i = 2; i < argc; i++) {
      const std::string a = argv[i];
      auto next = [&] {
        if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
        return argv[++i];
      };
      if (a == "--gb") gb = strtoull(next(), nullptr, 10);
      else if (a == "--piece-mb") piece_mb = strtoull(next(), nullptr, 10);
      else if (a == "--threads") threads = atoi(next());
      else throw std::runtime_error("unknown option " + a);
    }
    if (mode != "4k" && mode != "2m") throw std::runtime_error("unknown mode " + mode);
    const bool huge = mode == "2m";
    int n_devices = 0;
    CHECK(hipGetDeviceCount(&n_devices));
    printf("start\n");
    print_usage(n_devices);
    printf("allocating 64MiB as a sanity check\n");
    std::vector<void*> buf(n_devices);
    for (int d = 0; d < n_devices; d++) {
      CHECK(hipSetDevice(d));
      CHECK(hipMalloc(&buf[d], 64 * kMiB));
    }
    printf("allocated\n");
    print_usage(n_devices);

    // ---- the host memory: gb pieces of 1 GiB ----
    std::vector<uint8_t*> base(gb);
    const double t_make = now_s();
    // one mapping, aligned to 2 MiB so that a huge page can start at its first byte
    // extra 2 MiB allocated for that
    uint8_t* all = (uint8_t*)mmap(
        nullptr,
        gb * kGiB + 2 * kMiB,
        PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
        -1,
        0
    );
    if (all == MAP_FAILED) {
        throw std::runtime_error("mmap of anonymous memory failed");
    }
    // aligned to 2MiB
    all = (uint8_t*)(((uintptr_t)all + 2 * kMiB - 1) & ~(uintptr_t)(2 * kMiB - 1));
    if (madvise(all, gb * kGiB, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE)) {
      throw std::runtime_error("madvise failed");
    }
    for (size_t g = 0; g < gb; g++) {
      base[g] = all + g * kGiB;
    }
    if (huge) {
      in_threads(threads, gb, [&](size_t g) {
        for (size_t o = 0; o < kGiB; o += kPage) {
          // touch huge page in order within each GiB
          base[g][o] = (uint8_t)(g + o / kPage);
        }
      });
    } else {
      // every page's first touch in random order over the whole range: the kernel hands out
      // physical pages in the order they are asked for, so neighbours in the mapping are not
      // neighbours in memory
      const size_t n_pages = gb * (kGiB / kPage);
      std::vector<uint32_t> order(n_pages);
      for (size_t i = 0; i < n_pages; i++) {
          order[i] = (uint32_t)i;
      }
      std::shuffle(order.begin(), order.end(), std::mt19937_64(42));
      in_threads(threads, n_pages, [&](size_t i) { all[(size_t)order[i] * kPage] = (uint8_t)order[i]; });
    }
    print_usage(n_devices);

    // ---- registered, in pieces ----
    const size_t piece = piece_mb * kMiB;
    const double t_reg = now_s();
    for (size_t g = 0; g < gb; g++) {
      for (size_t o = 0; o < kGiB; o += piece) {
        CHECK(hipHostRegister(base[g] + o, std::min(piece, kGiB - o), hipHostRegisterDefault));
      }
      if (g % 32 == 31) {
        fprintf(stderr, "registered %zu of %zu GiB, %.0f s\n", g + 1, gb, now_s() - t_reg);
        print_usage(n_devices);
      }
    }
    const double reg_s = now_s() - t_reg;
    printf("Registered in %.2lf seconds\n", reg_s);
    print_usage(n_devices);

    const double t_unreg = now_s();
    for (size_t g = 0; g < gb; g++)
      for (size_t o = 0; o < kGiB; o += piece) {
        CHECK(hipHostUnregister(base[g] + o));
      }
    const double unreg_s = now_s() - t_unreg;
    printf("Unregistered in %.2lf seconds\n", unreg_s);
    print_usage(n_devices);
    printf("Waiting 10 seconds\n");
    sleep(10);
    print_usage(n_devices);

    return 0;
  } catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
