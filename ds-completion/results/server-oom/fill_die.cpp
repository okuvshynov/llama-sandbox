// fill an idle die with one large allocation, then 1.3 MB ones until the first failure: what is free then?
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
int main(int argc, char** argv) {
  int dev = argc > 1 ? atoi(argv[1]) : 1;
  hipSetDevice(dev);
  size_t f0, t, f; hipMemGetInfo(&f0, &t);
  void* p;
  size_t big = f0 - ((size_t)2048 << 20);
  hipError_t e = hipMalloc(&p, big);
  hipMemGetInfo(&f, &t);
  printf("die %d: total %zu MiB, free %zu MiB; one allocation of %zu MiB: %s; free %zu MiB\n", dev, t >> 20, f0 >> 20, big >> 20, hipGetErrorString(e), f >> 20);
  int n = 0;
  while (n < 4000 && hipMalloc(&p, 1310720) == hipSuccess) n++;
  hipMemGetInfo(&f, &t);
  printf("then %d allocations of 1.25 MiB until the first failure; free then %zu MiB (%zu bytes)\n", n, f >> 20, f);
}
