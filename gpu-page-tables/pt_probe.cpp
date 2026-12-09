// pt_probe: what registering host memory for GPU copies costs in GPU memory, and who can see it.
//
// hipHostRegister pins host pages and writes the GPU's own page tables for them, so that the GPU
// can read the pages directly. Those page tables live in the GPU's memory. hipMemGetInfo does not
// count them; the kernel's counter in sysfs does. How large they are depends on how the host
// pages lie in physical memory: a 2 MiB run of contiguous pages takes one entry, 512 scattered
// 4 KiB pages take 512.
//
//   pt_probe MODE [--gb N] [--devs N] [--dir DIR] [--piece-mb N] [--threads N] [--touch-random]
//
// MODE, how the N GiB of host memory are made before they are registered:
//   anon-4k      anonymous memory, huge pages forbidden (MADV_NOHUGEPAGE), touched in order, or
//                with --touch-random every page first touched in random order (scattered in
//                physical memory: the worst case)
//   anon-2m      anonymous memory, huge pages asked for (MADV_HUGEPAGE), touched
//   file-seq     files of 1 GiB in DIR, dropped from the page cache, read from start to end
//                (as `cat` does), then mapped
//   file-random  the same files, dropped, mapped, their pages touched in random order with
//                read-ahead off (as a program that faults a cold file in)
//
// It prints, per GPU, the free memory by the kernel's count and by the driver's: before, after
// the memory is made, after it is registered, after it is unregistered, after a copy from a part
// registered again, and after the memory is unmapped. README.md has what was measured.
#include <hip/hip_runtime.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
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

// n_dev: the devices this process uses (the driver's count needs a context); n_all: every device
// (the kernel's count is the card's, whoever uses it)
static Snap snap(const char* name, int n_dev, int n_all) {
  Snap s{name, now_s(), {}, {}};
  for (int d = 0; d < n_all; d++) {
    size_t k = 0;
    if (!sysfs_value(d, "mem_info_vram_used", &k)) throw std::runtime_error("no mem_info_vram_used in sysfs for device " + std::to_string(d));
    s.kernel_used.push_back(k);
    if (d >= n_dev) continue;
    size_t fr, tot;
    CHECK(hipSetDevice(d));
    CHECK(hipMemGetInfo(&fr, &tot));
    s.driver_used.push_back(tot - fr);
  }
  fprintf(stderr, "# %s\n", name);
  return s;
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
    if (argc < 2) throw std::runtime_error("usage: pt_probe anon-4k|anon-2m|file-seq|file-random [--gb N] [--devs N] [--dir DIR] [--piece-mb N] [--threads N]");
    const std::string mode = argv[1];
    size_t gb = 256, piece_mb = 1024;
    int n_dev = 0, threads = 16;
    std::string dir = "pt_probe_files";
    bool touch_random = false;  // anonymous memory: its pages touched in random order
    for (int i = 2; i < argc; i++) {
      const std::string a = argv[i];
      auto next = [&] {
        if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
        return argv[++i];
      };
      if (a == "--gb") gb = strtoull(next(), nullptr, 10);
      else if (a == "--devs") n_dev = atoi(next());
      else if (a == "--dir") dir = next();
      else if (a == "--piece-mb") piece_mb = strtoull(next(), nullptr, 10);
      else if (a == "--threads") threads = atoi(next());
      else if (a == "--touch-random") touch_random = true;
      else throw std::runtime_error("unknown option " + a);
    }
    const bool anon = mode == "anon-4k" || mode == "anon-2m", file = mode == "file-seq" || mode == "file-random";
    if (!anon && !file) throw std::runtime_error("unknown mode " + mode);
    int n_all = 0;
    CHECK(hipGetDeviceCount(&n_all));
    if (n_dev <= 0 || n_dev > n_all) n_dev = n_all;
    // a context on every device used, as a program that computes on all of them has
    std::vector<void*> probe(n_dev);
    for (int d = 0; d < n_dev; d++) {
      CHECK(hipSetDevice(d));
      CHECK(hipMalloc(&probe[d], 64 * kMiB));
    }
    std::vector<Snap> snaps;
    snaps.push_back(snap("start (a context and 64 MiB on each used device)", n_dev, n_all));

    // ---- the host memory: gb pieces of 1 GiB ----
    std::vector<uint8_t*> base(gb);
    const double t_make = now_s();
    if (anon) {
      // one mapping, aligned to 2 MiB so that a huge page can start at its first byte
      uint8_t* all = (uint8_t*)mmap(nullptr, gb * kGiB + 2 * kMiB, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
      if (all == MAP_FAILED) throw std::runtime_error("mmap of anonymous memory failed");
      all = (uint8_t*)(((uintptr_t)all + 2 * kMiB - 1) & ~(uintptr_t)(2 * kMiB - 1));
      if (madvise(all, gb * kGiB, mode == "anon-2m" ? MADV_HUGEPAGE : MADV_NOHUGEPAGE)) throw std::runtime_error("madvise failed");
      for (size_t g = 0; g < gb; g++) base[g] = all + g * kGiB;
      if (!touch_random || mode == "anon-2m") {
        in_threads(threads, gb, [&](size_t g) {
          for (size_t o = 0; o < kGiB; o += kPage) base[g][o] = (uint8_t)(g + o / kPage);
        });
      } else {
        // every page's first touch in random order over the whole range: the kernel hands out
        // physical pages in the order they are asked for, so neighbours in the mapping are not
        // neighbours in memory
        const size_t n_pages = gb * (kGiB / kPage);
        std::vector<uint32_t> order(n_pages);
        for (size_t i = 0; i < n_pages; i++) order[i] = (uint32_t)i;
        std::shuffle(order.begin(), order.end(), std::mt19937_64(1));
        in_threads(threads, n_pages, [&](size_t i) { all[(size_t)order[i] * kPage] = (uint8_t)order[i]; });
      }
    } else {
      mkdir(dir.c_str(), 0755);
      // the files: written once and kept between runs (remove the directory afterwards)
      in_threads(std::min(threads, 4), gb, [&](size_t g) {
        const std::string p = dir + "/piece-" + std::to_string(g) + ".bin";
        struct stat st;
        if (stat(p.c_str(), &st) == 0 && (size_t)st.st_size == kGiB) return;
        const int fd = open(p.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
        if (fd < 0) throw std::runtime_error("cannot write " + p);
        std::vector<uint8_t> buf(16 * kMiB);
        std::mt19937_64 rng(g);
        for (size_t o = 0; o < kGiB; o += buf.size()) {
          for (size_t i = 0; i < buf.size(); i += 8) {
            const uint64_t x = rng();
            memcpy(&buf[i], &x, 8);
          }
          if (write(fd, buf.data(), buf.size()) != (ssize_t)buf.size()) throw std::runtime_error("short write to " + p);
        }
        fsync(fd);
        close(fd);
      });
      fprintf(stderr, "# files ready after %.0f s\n", now_s() - t_make);
      // out of the page cache (clean pages of our own files: no root needed), then in again the mode's way
      std::vector<int> fds(gb);
      for (size_t g = 0; g < gb; g++) {
        fds[g] = open((dir + "/piece-" + std::to_string(g) + ".bin").c_str(), O_RDONLY);
        if (fds[g] < 0) throw std::runtime_error("cannot open a piece");
        if (posix_fadvise(fds[g], 0, 0, POSIX_FADV_DONTNEED)) throw std::runtime_error("posix_fadvise failed");
      }
      const double t_fill = now_s();
      if (mode == "file-seq") {
        // one file after the other, from start to end, as `cat` reads them
        std::vector<uint8_t> buf(kMiB);
        for (size_t g = 0; g < gb; g++) {
          for (size_t o = 0; o < kGiB;) {
            const ssize_t r = pread(fds[g], buf.data(), buf.size(), (off_t)o);
            if (r <= 0) throw std::runtime_error("short read");
            o += (size_t)r;
          }
          if (g % 32 == 31) fprintf(stderr, "# read %zu of %zu files\n", g + 1, gb);
        }
      }
      for (size_t g = 0; g < gb; g++) {
        base[g] = (uint8_t*)mmap(nullptr, kGiB, PROT_READ, MAP_SHARED, fds[g], 0);
        if (base[g] == MAP_FAILED) throw std::runtime_error("mmap of a piece failed");
      }
      if (mode == "file-random") {
        // every page by a fault, in random order over all files, read-ahead off
        for (size_t g = 0; g < gb; g++) madvise(base[g], kGiB, MADV_RANDOM);
        const size_t n_pages = gb * (kGiB / kPage);
        std::vector<uint32_t> order(n_pages);
        for (size_t i = 0; i < n_pages; i++) order[i] = (uint32_t)i;
        std::shuffle(order.begin(), order.end(), std::mt19937_64(1));
        std::vector<uint64_t> sums(threads);
        in_threads(threads, n_pages, [&](size_t i) {
          const size_t pg = order[i];
          sums[i % threads] += base[pg / (kGiB / kPage)][(pg % (kGiB / kPage)) * kPage];
        });
      } else {
        // map what the sequential read left in the cache (no I/O: the pages are there)
        in_threads(threads, gb, [&](size_t g) {
          volatile uint8_t x = 0;
          for (size_t o = 0; o < kGiB; o += kPage) x = (uint8_t)(x + base[g][o]);
        });
      }
      fprintf(stderr, "# page cache filled in %.0f s\n", now_s() - t_fill);
    }
    const double made_s = now_s() - t_make;
    const size_t anon_huge_kb = smaps_kb("AnonHugePages"), file_pmd_kb = smaps_kb("FilePmdMapped"), rss_kb = smaps_kb("Rss");
    snaps.push_back(snap("host memory made and touched", n_dev, n_all));

    // ---- registered, in pieces ----
    const size_t piece = piece_mb * kMiB;
    const double t_reg = now_s();
    for (size_t g = 0; g < gb; g++) {
      for (size_t o = 0; o < kGiB; o += piece) CHECK(hipHostRegister(base[g] + o, std::min(piece, kGiB - o), hipHostRegisterDefault));
      if (g % 32 == 31) fprintf(stderr, "# registered %zu of %zu GiB, %.0f s\n", g + 1, gb, now_s() - t_reg);
    }
    const double reg_s = now_s() - t_reg;
    snaps.push_back(snap("registered", n_dev, n_all));

    const double t_unreg = now_s();
    for (size_t g = 0; g < gb; g++)
      for (size_t o = 0; o < kGiB; o += piece) CHECK(hipHostUnregister(base[g] + o));
    const double unreg_s = now_s() - t_unreg;
    snaps.push_back(snap("unregistered", n_dev, n_all));
    sleep(5);
    snaps.push_back(snap("5 s later", n_dev, n_all));

    // ---- the first and the last GiB registered again, and 64 MiB copied from each to every used
    // device: the tables are what the copy reads through (and a copy has costs of its own) ----
    CHECK(hipHostRegister(base[0], kGiB, hipHostRegisterDefault));
    if (gb > 1) CHECK(hipHostRegister(base[gb - 1], kGiB, hipHostRegisterDefault));
    for (int d = 0; d < n_dev; d++) {
      CHECK(hipSetDevice(d));
      CHECK(hipMemcpy(probe[d], base[0], 64 * kMiB, hipMemcpyHostToDevice));
      CHECK(hipMemcpy(probe[d], base[gb - 1] + kGiB - 64 * kMiB, 64 * kMiB, hipMemcpyHostToDevice));
      std::vector<uint8_t> back(4096);
      CHECK(hipMemcpy(back.data(), (uint8_t*)probe[d] + 64 * kMiB - 4096, 4096, hipMemcpyDeviceToHost));
      if (memcmp(back.data(), base[gb - 1] + kGiB - 4096, 4096)) throw std::runtime_error("a copy from registered memory came back different");
    }
    snaps.push_back(snap("2 GiB registered again, 64 MiB copied", n_dev, n_all));
    // ---- the host memory given back: are the tables? ----
    CHECK(hipHostUnregister(base[0]));
    if (gb > 1) CHECK(hipHostUnregister(base[gb - 1]));
    for (size_t g = 0; g < gb; g++) munmap(base[g], kGiB);
    sleep(2);
    snaps.push_back(snap("host memory unmapped", n_dev, n_all));

    // ---- the report ----
    printf("mode %s%s: %zu GiB in pieces of %zu MiB, %d of %d device(s) used; made in %.0f s, registered in %.1f s (%.2f GiB/s), unregistered in %.1f s\n", mode.c_str(),
           touch_random && mode == "anon-4k" ? " (pages touched in random order)" : "", gb, piece_mb, n_dev, n_all, made_s, reg_s, gb / reg_s, unreg_s);
    printf("host side (/proc/self/smaps_rollup): Rss %.1f GiB, AnonHugePages %.1f GiB, FilePmdMapped %.1f GiB\n", rss_kb / 1048576.0,
           anon_huge_kb / 1048576.0, file_pmd_kb / 1048576.0);
    printf("\nused memory per device, MiB: the kernel's count (sysfs mem_info_vram_used) | the driver's (hipMemGetInfo; - : no context here)\n");
    printf("%-50s", "stage");
    for (int d = 0; d < n_all; d++) printf("        GPU %d      ", d);
    printf("\n");
    for (const Snap& s : snaps) {
      printf("%-50s", s.name.c_str());
      for (int d = 0; d < n_all; d++) {
        printf("  %7.1f | ", s.kernel_used[d] / (double)kMiB);
        if (d < n_dev) printf("%7.1f", s.driver_used[d] / (double)kMiB);
        else printf("%7s", "-");
      }
      printf("\n");
    }
    const Snap &a = snaps[1], &b = snaps[2];
    printf("\nthe registration, per device:\n");
    for (int d = 0; d < n_all; d++) {
      const double k = ((double)b.kernel_used[d] - (double)a.kernel_used[d]) / kMiB;
      const double h = d < n_dev ? ((double)b.driver_used[d] - (double)a.driver_used[d]) / kMiB : 0.0;
      // 8 bytes per entry: 2 MiB of entries per GiB of 4 KiB pages, 4 KiB per GiB of 2 MiB pages
      printf("  GPU %d: the kernel counts %+.1f MiB (%.3f MiB per GiB; all 4 KiB pages would be 2.000, all 2 MiB pages 0.004), the driver %+.1f MiB\n", d, k,
             k / gb, h);
    }
    return 0;
  } catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
