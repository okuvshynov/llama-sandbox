#include <hip/hip_runtime.h>

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK(x)                                                                                   \
  do {                                                                                             \
    hipError_t e_ = (x);                                                                           \
    if (e_ != hipSuccess) throw std::runtime_error(std::string(#x) + ": " + hipGetErrorString(e_)); \
  } while (0)

static const size_t kGiB = 1ull << 30, kMiB = 1ull << 20, kPage = sysconf(_SC_PAGESIZE);

// show all GPU readings vs just one.
static bool show_all  = false;
static const int  kWait = 3;

static double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static const double start_s = now_s();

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

static bool rss(double* rss_mb) {
  FILE* f = fopen("/proc/self/statm", "r");
  if (!f) {
    return false;
  }
  long total, resident;
  const bool ok = fscanf(f, "%ld %ld", &total, &resident) == 2;
  fclose(f);
  *rss_mb = double(resident) * kPage / kMiB;
  return ok;
}

static void print_usage(const std::string& label, int n_devices) {
  if (!show_all) {
    n_devices = std::min(n_devices, 1);
  }
  printf("%8.3fs ", now_s() - start_s);
  printf("%-25s ", label.c_str());
  printf("mem_info_vram_used (MiB): ");
  for (int d = 0; d < n_devices; d++) {
    size_t kernel_used = 0;
    if (!sysfs_value(d, "mem_info_vram_used", &kernel_used)) {
      throw std::runtime_error("no mem_info_vram_used in sysfs for device " + std::to_string(d));
    }
    if (d != 0) {
      printf(",");
    }
    printf("%8.2lf", kernel_used / double(kMiB));
  }
  printf(" | hip_total - hip_free (MiB): ");
  for (int d = 0; d < n_devices; d++) {
    size_t hip_free, hip_total;
    CHECK(hipSetDevice(d));
    CHECK(hipMemGetInfo(&hip_free, &hip_total));
    if (d != 0) {
      printf(",");
    }
    printf("%8.2lf", (hip_total - hip_free) / double(kMiB));
  }
  double rss_mb = 0;
  if (!rss(&rss_mb)) {
    throw std::runtime_error("unable to read host resident memory usage");
  }
  printf(" | rss (MiB): %8.2lf", rss_mb);
  printf("\n");
}

int main(int argc, char** argv) {
  try {
    if (argc < 2) throw std::runtime_error("usage: pt_probe [--huge] [--shuffle] [--gb N] [--piece-mb N] [--sanity]");
    size_t gb = 128, piece_mb = 1024;
    bool huge = false;
    bool shuffle = false;
    bool sanity = false;
    int seed = std::time(nullptr);
    for (int i = 1; i < argc; i++) {
      const std::string a = argv[i];
      auto next = [&] {
        if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
        return argv[++i];
      };
      if (a == "--gb")            gb = strtoull(next(), nullptr, 10);
      else if (a == "--piece-mb") piece_mb = strtoull(next(), nullptr, 10);
      else if (a == "--seed") seed = strtol(next(), nullptr, 10);
      else if (a == "--huge")     huge = true;
      else if (a == "--shuffle")  shuffle = true;
      else if (a == "--sanity")  sanity = true;
      else if (a == "--show-all")  show_all = true;
      else throw std::runtime_error("unknown option " + a);
    }
    int n_devices = 0;
    CHECK(hipGetDeviceCount(&n_devices));
    print_usage("start", n_devices);
    if (sanity) {
      std::vector<void*> buf(n_devices);
      for (int d = 0; d < n_devices; d++) {
        CHECK(hipSetDevice(d));
        CHECK(hipMalloc(&buf[d], 64 * kMiB + d * 64 * kMiB));
      }
      print_usage("sanity:allocated", n_devices);
      for (int d = 0; d < n_devices; d++) {
        CHECK(hipSetDevice(d));
        CHECK(hipFree(buf[d]));
      }
      print_usage("sanity:deallocated", n_devices);
      for (int t = 0; t < kWait; t++) {
        sleep(1);
        print_usage("sanity:wait", n_devices);
      }
      return 0;
    }

    print_usage("host:before_mmap", n_devices);
    uint8_t* all = (uint8_t*)mmap(
        nullptr,
        gb * kGiB + 2 * kMiB, // extra 2 MiB to allow alignment
        PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
        -1,
        0
    );
    if (all == MAP_FAILED) {
      throw std::runtime_error("mmap of anonymous memory failed");
    }
    print_usage("host:after_mmap", n_devices);

    // align to 2MiB
    all = (uint8_t*)(((uintptr_t)all + 2 * kMiB - 1) & ~(uintptr_t)(2 * kMiB - 1));
    print_usage("host:before_madvise", n_devices);
    if (madvise(all, gb * kGiB, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE)) {
      throw std::runtime_error("madvise failed");
    }
    print_usage("host:after_madvise", n_devices);

    // base pointers to each 1GiB
    std::vector<uint8_t*> base(gb);
    for (size_t g = 0; g < gb; g++) {
      base[g] = all + g * kGiB;
    }

    // touch each page in randomized or sequential order
    const size_t n_pages = gb * (kGiB / kPage);
    std::vector<uint32_t> order(n_pages);
    for (size_t i = 0; i < n_pages; i++) {
      order[i] = (uint32_t)i;
    }
    if (shuffle) {
      std::shuffle(order.begin(), order.end(), std::mt19937_64(seed));
    }
    for (size_t i = 0; i < n_pages; i++) {
      all[(size_t)order[i] * kPage] = (uint8_t)order[i];
      if (((i + 1) * kPage) % (32 * kGiB) == 0) {
        print_usage("host:allocating", n_devices);
      }
    }
    print_usage("host:allocated", n_devices);

    // register on GPU(s)
    const size_t piece = piece_mb * kMiB;
    for (size_t g = 0; g < gb; g++) {
      for (size_t o = 0; o < kGiB; o += piece) {
        CHECK(hipHostRegister(base[g] + o, std::min(piece, kGiB - o), hipHostRegisterDefault));
      }
      if (g % 32 == 31) {
        print_usage("gpu:registering", n_devices);
      }
    }
    print_usage("gpu:registered", n_devices);

    for (size_t g = 0; g < gb; g++) {
      for (size_t o = 0; o < kGiB; o += piece) {
        CHECK(hipHostUnregister(base[g] + o));
      }
    }
    print_usage("gpu:unregistered", n_devices);
    for (int t = 0; t < kWait; t++) {
      print_usage("gpu:wait", n_devices);
      sleep(1);
    }

    return 0;
  } catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
