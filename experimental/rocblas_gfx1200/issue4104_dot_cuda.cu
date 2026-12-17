// #4111's contrast: issue4104_dot.cpp's 1 x 1 x K fp64 gemm against ddot,
// timed per K, on cuBLAS.
// Build: nvcc -O2 issue4104_dot_cuda.cu -lcublas -o issue4104_dot_cuda
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#define CK(x)                                                                                      \
  do {                                                                                             \
    auto e = (x);                                                                                  \
    if (e != 0) {                                                                                  \
      std::printf("line %d: error %d\n", __LINE__, static_cast<int32_t>(e));                       \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)
static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
int main() {
  cublasHandle_t h;
  CK(cublasCreate(&h));
  const int32_t kmax = 1 << 25;
  double *x, *y, *c;
  CK(cudaMalloc(&x, sizeof(double) * kmax));
  CK(cudaMalloc(&y, sizeof(double) * kmax));
  CK(cudaMalloc(&c, sizeof(double) * 4));
  CK(cudaMemset(x, 0, sizeof(double) * kmax));
  CK(cudaMemset(y, 0, sizeof(double) * kmax));
  double one = 1.0, r;
  for (int32_t k : {1 << 10, 1 << 14, 1 << 17, 1 << 20, 1 << 22, 24295041}) {
    CK(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, 1, 1, k, &one, x, 1, y, k, &one, c, 1));
    CK(cudaDeviceSynchronize());
    double t0 = now();
    CK(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, 1, 1, k, &one, x, 1, y, k, &one, c, 1));
    CK(cudaDeviceSynchronize());
    double tg = now() - t0;
    CK(cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST));
    CK(cublasDdot(h, k, x, 1, y, 1, &r));
    t0 = now();
    CK(cublasDdot(h, k, x, 1, y, 1, &r));
    double td = now() - t0;
    std::printf("K = %9d: gemm 1x1xK %10.3f ms   ddot %8.3f ms\n", k, tg * 1e3, td * 1e3);
  }
  return 0;
}
