// #4118 reproducer (#4142): rocBLAS's fp64 routines on a C (or an x, y) past
// 2^21 columns on the gfx1200, each checked against a host loop.
//
// Build: hipcc -O2 issue4118_wide.cpp -lhipblas -o issue4118_wide
// Run once with ROCBLAS_USE_HIPBLASLT=0 (the tree's setting, #2231) and once
// without (hipBLASLt's gemms, the library's default).
//
// For each routine and width it prints the elements off the host's by more
// than TOL and the worst difference. Every operand is uniform in [-1, 1] from
// one fixed seed, so a right result is off by rounding alone (a few 1e-16).
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CK(x)                                                                                      \
  do {                                                                                             \
    auto e = (x);                                                                                  \
    if (e != 0) {                                                                                  \
      std::printf("line %d: error %d\n", __LINE__, static_cast<int32_t>(e));                       \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)

static const double TOL = 1e-12;
static const int32_t M = 6; // the rows of every C, Srsi's and Sijr's n_act

static std::vector<double> random(size_t n, uint32_t seed) {
  std::mt19937_64 g(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::vector<double> v(n);
  for (auto &x : v)
    x = u(g);
  return v;
}

static double *up(const std::vector<double> &h) {
  double *d;
  CK(hipMalloc(&d, sizeof(double) * h.size()));
  CK(hipMemcpy(d, h.data(), sizeof(double) * h.size(), hipMemcpyHostToDevice));
  return d;
}

static std::vector<double> down(const double *d, size_t n) {
  std::vector<double> h(n);
  CK(hipMemcpy(h.data(), d, sizeof(double) * n, hipMemcpyDeviceToHost));
  return h;
}

// Elements off by more than TOL, and the worst difference.
static void report(const char *what, int64_t n, const std::vector<double> &got,
                   const std::vector<double> &want) {
  size_t off = 0;
  double worst = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    double d = std::fabs(got[i] - want[i]);
    if (!(d <= TOL))
      ++off;
    if (!(d <= worst))
      worst = d;
  }
  std::printf("%-30s N = %8ld: %9zu of %9zu off, worst %.1e\n", what, n, off, got.size(), worst);
}

int main() {
  hipblasHandle_t h;
  CK(hipblasCreate(&h));
  const char *lt = std::getenv("ROCBLAS_USE_HIPBLASLT");
  std::printf("ROCBLAS_USE_HIPBLASLT=%s\n", lt ? lt : "(unset)");
  const double one = 1.0, zero = 0.0, half = 0.5;
  const int64_t two21 = 1L << 21;
  const int64_t widths[] = {two21 - 32, two21, two21 + 32, 2200000, 3500000};
  auto a = random(M * M, 1);
  auto a_sym = a;
  for (int32_t i = 0; i < M; ++i)
    for (int32_t j = 0; j < M; ++j)
      a_sym[i + M * j] = a[std::min(i, j) + M * std::max(i, j)];
  double *da = up(a);
  double *da_sym = up(a_sym);
  for (int64_t n : widths) {
    auto b = random(M * n, 2);
    auto x = random(n, 3);
    double *db = up(b);
    double *dx = up(x);
    double *dc;
    CK(hipMalloc(&dc, sizeof(double) * M * n * 3));
    // gemm: C (M x n) = A (M x M) B (M x n), N N.
    {
      CK(hipblasDgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_N, M, n, M, &one, da, M, db, M, &zero, dc, M));
      std::vector<double> want(M * n);
      for (int64_t j = 0; j < n; ++j)
        for (int32_t i = 0; i < M; ++i) {
          double s = 0.0;
          for (int32_t p = 0; p < M; ++p)
            s += a[i + M * p] * b[p + M * j];
          want[i + M * j] = s;
        }
      report("gemm N N", n, down(dc, M * n), want);
      // gemm_strided_batched, a batch of one, then of three (B and C each
      // batch's own; A shared, stride 0).
      CK(hipblasDgemmStridedBatched(h, HIPBLAS_OP_N, HIPBLAS_OP_N, M, n, M, &one, da, M, 0, db, M,
                                    0, &zero, dc, M, M * n, 1));
      report("gemm_strided_batched, 1", n, down(dc, M * n), want);
      CK(hipblasDgemmStridedBatched(h, HIPBLAS_OP_N, HIPBLAS_OP_N, M, n, M, &one, da, M, 0, db, M,
                                    0, &zero, dc, M, M * n, 3));
      std::vector<double> want3(3 * M * n);
      for (int32_t k = 0; k < 3; ++k)
        std::copy(want.begin(), want.end(), want3.begin() + k * M * n);
      report("gemm_strided_batched, 3", n, down(dc, 3 * M * n), want3);
    }
    // gemv: y (M) = B (M x n) x, and y (n) = B^T z, z of M.
    {
      CK(hipblasDgemv(h, HIPBLAS_OP_N, M, n, &one, db, M, dx, 1, &zero, dc, 1));
      std::vector<double> want(M, 0.0);
      for (int64_t j = 0; j < n; ++j)
        for (int32_t i = 0; i < M; ++i)
          want[i] += b[i + M * j] * x[j];
      // a sum over n terms of order 1: its rounding is about sqrt(n) eps,
      // so this one is held to n eps instead of TOL.
      auto got = down(dc, M);
      size_t off = 0;
      double worst = 0.0;
      for (int32_t i = 0; i < M; ++i) {
        double d = std::fabs(got[i] - want[i]);
        if (!(d <= n * 2.2e-16))
          ++off;
        worst = std::max(worst, d);
      }
      std::printf("%-30s N = %8ld: %9zu of %9d off, worst %.1e (bar n eps)\n",
                  "gemv N (sum over n)", n, off, M, worst);
      CK(hipblasDgemv(h, HIPBLAS_OP_T, M, n, &one, db, M, dx, 1, &zero, dc, 1));
      std::vector<double> want_t(n);
      for (int64_t j = 0; j < n; ++j) {
        double s = 0.0;
        for (int32_t i = 0; i < M; ++i)
          s += b[i + M * j] * x[i];
        want_t[j] = s;
      }
      report("gemv T (y of n)", n, down(dc, n), want_t);
    }
    // geam: C (M x n) = B + 0.5 B, and C (n x M) = B^T.
    {
      CK(hipblasDgeam(h, HIPBLAS_OP_N, HIPBLAS_OP_N, M, n, &one, db, M, &half, db, M, dc, M));
      std::vector<double> want(M * n);
      for (size_t i = 0; i < want.size(); ++i)
        want[i] = b[i] + 0.5 * b[i];
      report("geam N N", n, down(dc, M * n), want);
      CK(hipblasDgeam(h, HIPBLAS_OP_T, HIPBLAS_OP_N, n, M, &one, db, M, &zero, db, n, dc, n));
      std::vector<double> want_t(M * n);
      for (int64_t j = 0; j < n; ++j)
        for (int32_t i = 0; i < M; ++i)
          want_t[j + n * i] = b[i + M * j];
      report("geam T (n x M)", n, down(dc, M * n), want_t);
    }
    // dgmm: C (M x n) = B diag(x), right.
    {
      CK(hipblasDdgmm(h, HIPBLAS_SIDE_RIGHT, M, n, db, M, dx, 1, dc, M));
      std::vector<double> want(M * n);
      for (int64_t j = 0; j < n; ++j)
        for (int32_t i = 0; i < M; ++i)
          want[i + M * j] = b[i + M * j] * x[j];
      report("dgmm right", n, down(dc, M * n), want);
    }
    // symm: C (M x n) = A_sym (M x M) B, left, upper.
    {
      CK(hipblasDsymm(h, HIPBLAS_SIDE_LEFT, HIPBLAS_FILL_MODE_UPPER, M, n, &one, da_sym, M, db, M,
                      &zero, dc, M));
      std::vector<double> want(M * n);
      for (int64_t j = 0; j < n; ++j)
        for (int32_t i = 0; i < M; ++i) {
          double s = 0.0;
          for (int32_t p = 0; p < M; ++p)
            s += a_sym[i + M * p] * b[p + M * j];
          want[i + M * j] = s;
        }
      report("symm left", n, down(dc, M * n), want);
    }
    CK(hipFree(db));
    CK(hipFree(dx));
    CK(hipFree(dc));
  }
  return 0;
}
