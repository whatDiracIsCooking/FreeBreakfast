// #4104 reproducer: a 1 x 1 x K fp64 gemm (a dot product spelled as a gemm)
// on rocBLAS/hipBLAS, timed per K, against hipblasDdot over the same vectors.
// Build: hipcc -O2 issue4104_dot.cpp -lhipblas -o issue4104_dot
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#define CK(x)                                                                                      \
  do {                                                                                             \
    auto e = (x);                                                                                  \
    if (e != 0) {                                                                                  \
      std::printf("line %d: error %d\n", __LINE__, (int32_t)e);                                    \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)
static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
int main() {
  hipblasHandle_t h;
  CK(hipblasCreate(&h));
  const int32_t kmax = 1 << 25;
  double *x, *y, *c;
  CK(hipMalloc(&x, sizeof(double) * kmax));
  CK(hipMalloc(&y, sizeof(double) * kmax));
  CK(hipMalloc(&c, sizeof(double) * 4));
  CK(hipMemset(x, 0, sizeof(double) * kmax));
  CK(hipMemset(y, 0, sizeof(double) * kmax));
  double one = 1.0, r;
  for (int32_t k : {1 << 10, 1 << 14, 1 << 17, 1 << 20, 1 << 22, 24295041}) {
    CK(hipblasDgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_N, 1, 1, k, &one, x, 1, y, k, &one, c, 1));
    CK(hipDeviceSynchronize());
    double t0 = now();
    CK(hipblasDgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_N, 1, 1, k, &one, x, 1, y, k, &one, c, 1));
    CK(hipDeviceSynchronize());
    double tg = now() - t0;
    CK(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_HOST));
    CK(hipblasDdot(h, k, x, 1, y, 1, &r));
    t0 = now();
    CK(hipblasDdot(h, k, x, 1, y, 1, &r));
    double td = now() - t0;
    std::printf("K = %9d: gemm 1x1xK %10.3f ms   ddot %8.3f ms\n", k, tg * 1e3, td * 1e3);
  }
  return 0;
}
