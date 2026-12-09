// how many 4 KB device allocations fit on an idle die, and what the driver says is free when they stop
#include <hip/hip_runtime.h>
#include <cstdio>
int main() {
  hipSetDevice(1);
  size_t f0, t, f; hipMemGetInfo(&f0, &t);
  int n = 0; void* p;
  while (n < 40000 && hipMalloc(&p, 4096) == hipSuccess) n++;
  hipMemGetInfo(&f, &t);
  printf("total %zu MiB, free before %zu MiB; %d allocations of 4 KB (%d MiB asked) until the first failure; free then %zu MiB; per allocation %.2f MiB of the die\n",
         t >> 20, f0 >> 20, n, n * 4 / 1024, f >> 20, n ? (double)(f0 >> 20) / n : 0.0);
}
