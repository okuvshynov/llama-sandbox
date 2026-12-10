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
#include <vector>

#define CHECK(x)                                                                                   \
  do {                                                                                             \
    hipError_t e_ = (x);                                                                           \
    if (e_ != hipSuccess) throw std::runtime_error(std::string(#x) + ": " + hipGetErrorString(e_)); \
  } while (0)

static const size_t kGiB = 1ull << 30, kMiB = 1ull << 20, kPage = 4096;

// config-like constants

// show all GPU readings vs just one
static const bool kAll = false;

static double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// one value from the card's sysfs directory, found by the device's PCI address
static bool sysfs_value(int dev, const char* name, size_t* v) {
  char id[32] = {};
  if (hipDeviceGetPCIBusId(id, sizeof id - 1, dev) != hipSuccess) {
    return false;
  }
  for (char* c = id; *c; c++) {
    *c = (char)tolower((unsigned char)*c);
  }
  FILE* f = fopen((std::string("/sys/bus/pci/devices/") + id + "/" + name).c_str(), "r");
  if (!f) {
    return false;
  }
  unsigned long long x = 0;
  const bool ok = fscanf(f, "%llu", &x) == 1;
  fclose(f);
  *v = x;
  return ok;
}

static void print_usage(int n_devices) {
  if (!kAll) {
    n_devices = std::min(n_devices, 1);
  }
  printf("mem_info_vram_used: ");
  for (int d = 0; d < n_devices; d++) {
    size_t kernel_used = 0;
    if (!sysfs_value(d, "mem_info_vram_used", &kernel_used)) {
      throw std::runtime_error("no mem_info_vram_used in sysfs for device " + std::to_string(d));
    }
    if (d != 0) {
      printf(",");
    }
    printf("%.2lf", kernel_used / double(kMiB));
  }
  printf(" | hip_total - hip_free: ");
  for (int d = 0; d < n_devices; d++) {
    size_t hip_free, hip_total;
    CHECK(hipSetDevice(d));
    CHECK(hipMemGetInfo(&hip_free, &hip_total));
    if (d != 0) {
      printf(",");
    }
    printf("%.2lf", (hip_total - hip_free) / double(kMiB));
  }
  printf("\n");
}

int main(int argc, char** argv) {
  try {
    if (argc < 2) throw std::runtime_error("usage: pt_probe [--huge] [--shuffle] [--gb N] [--piece-mb N] [--sanity]");
    size_t gb = 256, piece_mb = 1024;
    bool huge = false;
    bool shuffle = false;
    bool sanity = false;
    for (int i = 1; i < argc; i++) {
      const std::string a = argv[i];
      auto next = [&] {
        if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
        return argv[++i];
      };
      if (a == "--gb")            gb = strtoull(next(), nullptr, 10);
      else if (a == "--piece-mb") piece_mb = strtoull(next(), nullptr, 10);
      else if (a == "--huge")     huge = true;
      else if (a == "--shuffle")  shuffle = true;
      else if (a == "--sanity")  sanity = true;
      else throw std::runtime_error("unknown option " + a);
    }
    int n_devices = 0;
    CHECK(hipGetDeviceCount(&n_devices));
    printf("start\n");
    print_usage(n_devices);
    if (sanity) {
      printf("sanity check: allocating 64MiB");
      std::vector<void*> buf(n_devices);
      for (int d = 0; d < n_devices; d++) {
        CHECK(hipSetDevice(d));
        CHECK(hipMalloc(&buf[d], 64 * kMiB));
      }
      print_usage(n_devices);
      printf("sanity check: deallocating 64MiB");
      for (int d = 0; d < n_devices; d++) {
        CHECK(hipSetDevice(d));
        CHECK(hipFree(buf[d]));
      }
      print_usage(n_devices);
      printf("sanity check: done\n");
    }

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
    // align to 2MiB
    all = (uint8_t*)(((uintptr_t)all + 2 * kMiB - 1) & ~(uintptr_t)(2 * kMiB - 1));
    if (madvise(all, gb * kGiB, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE)) {
      throw std::runtime_error("madvise failed");
    }
    for (size_t g = 0; g < gb; g++) {
      base[g] = all + g * kGiB;
    }
    // every page's first touch in random order over the whole range: the kernel hands out
    // physical pages in the order they are asked for, so neighbours in the mapping are not
    // neighbours in memory. (If shuffled)
    const size_t n_pages = gb * (kGiB / kPage);
    std::vector<uint32_t> order(n_pages);
    for (size_t i = 0; i < n_pages; i++) {
      order[i] = (uint32_t)i;
    }
    if (shuffle) {
      std::shuffle(order.begin(), order.end(), std::mt19937_64(42));
    }
    for (size_t i = 0; i < n_pages; i++) {
      all[(size_t)order[i] * kPage] = (uint8_t)order[i];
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
