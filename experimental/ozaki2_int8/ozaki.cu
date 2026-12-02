// Ozaki scheme II on the INT8 matrix units: C = X^T Y in fp64 from one
// strided-batched int8 x int8 -> int32 GEMM per modulus.
//
// X is K x M and Y is K x N, column-major with leading dimension K, so each
// column of X is a row of A = X^T. The three kernels are the scheme's phases
// around the GEMMs (Ozaki, Uchino and Imamura 2025; Mazumder, Calotoiu and
// Hoefler, arXiv 2609.37693, section V-A):
//
//   scale        one power of two per column, the largest that keeps every
//                scaled entry below 2^bits;
//   reduce       truncate each scaled entry to an integer and write its
//                balanced residue modulo every m_i as one int8 plane per
//                modulus;
//   reconstruct  read the int32 GEMM outputs, take each modulo m_i, rebuild
//                the integer product by Garner's mixed-radix CRT in unsigned
//                128-bit arithmetic, round it once to fp64 and unscale.
//
// With P the moduli's product and every |integer| < 2^bits, the result is
// exact before the one rounding when P > 2 K (2^bits - 1)^2 (the CRT window)
// and 128^2 K < 2^31 (the int32 accumulator); the host checks both.
//
// One source for both backends, compiled by build.rs as the kernel libraries'
// .cu are (nvcc under CUDA, clang -x hip under HIP). The GEMM is the vendor
// BLAS's GemmEx, called here directly: WarpWraps' C ABI has no int8 type.

#include <cstdint>

#include "primitives.h"

#if defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
using stream_t = hipStream_t;
using blas_t = hipblasHandle_t;
#define FB_LAST_ERROR() static_cast<int32_t>(hipGetLastError())
#else
#include <cublas_v2.h>
#include <cuda_runtime.h>
using stream_t = cudaStream_t;
using blas_t = cublasHandle_t;
#define FB_LAST_ERROR() static_cast<int32_t>(cudaGetLastError())
#endif

// The compilers' 128-bit unsigned integer, for the CRT sum.
using u128 = __uint128_t;

constexpr int32_t max_moduli = 16;

// The moduli and the constants every kernel derives from them, built on the
// host (src/main.rs, `Moduli`) and passed by value.
struct moduli_t {
  int32_t n;
  uint32_t m[max_moduli];
  // floor(2^32 / m_i), for the Barrett step in mod_u32.
  uint32_t recip[max_moduli];
  // 2^32 mod m_i, to fold a 64-bit magnitude's high word.
  uint32_t pow32[max_moduli];
  // inv[i][j] = m_j^-1 mod m_i, j < i, for Garner.
  uint32_t inv[max_moduli][max_moduli];
  // The product P, as two 64-bit words.
  uint64_t p_lo, p_hi;
};

namespace {

constexpr int32_t threads = 256;

// x mod m for any 32-bit x: one high multiply, then at most two corrections
// (floor(2^32/m) underestimates the quotient by less than 2).
__device__ __forceinline__ uint32_t mod_u32(const uint32_t x, const uint32_t m,
                                            const uint32_t recip) {
  const uint32_t q = __umulhi(x, recip);
  uint32_t r = x - q * m;
  while (r >= m) {
    r -= m;
  }
  return r;
}

__global__ void scale_kernel(const double *const x, const int64_t k, const int32_t cols,
                             const int32_t bits, int32_t *const shift) {
  __shared__ double part[threads];
  const int32_t col = blockIdx.x;
  if (col >= cols) {
    return;
  }
  const double *const c = x + static_cast<int64_t>(col) * k;
  double big = 0.0;
  for (int64_t h = threadIdx.x; h < k; h += threads) {
    big = fmax(big, fabs(c[h]));
  }
  part[threadIdx.x] = big;
  __syncthreads();
  for (int32_t s = threads / 2; s > 0; s /= 2) {
    if (static_cast<int32_t>(threadIdx.x) < s) {
      part[threadIdx.x] = fmax(part[threadIdx.x], part[threadIdx.x + s]);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    int32_t ex = 0;
    // big = f 2^ex with f in [0.5, 1), so big 2^(bits - ex) < 2^bits.
    frexp(part[0], &ex);
    shift[col] = part[0] == 0.0 ? 0 : bits - ex;
  }
}

__global__ void reduce_kernel(const double *const x, const int64_t k, const int64_t len,
                              const int32_t *const shift, const moduli_t mod, int8_t *const planes,
                              const int64_t plane_stride) {
  for (int64_t idx = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; idx < len;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    // Exact: a power-of-two scale, then truncation toward zero (below 2^63).
    const int64_t v = static_cast<int64_t>(ldexp(x[idx], shift[idx / k]));
    const uint64_t u = v < 0 ? static_cast<uint64_t>(-v) : static_cast<uint64_t>(v);
    const uint32_t hi = static_cast<uint32_t>(u >> 32);
    const uint32_t lo = static_cast<uint32_t>(u);
#pragma unroll
    for (int32_t i = 0; i < max_moduli; ++i) {
      if (i < mod.n) {
        const uint32_t m = mod.m[i];
        const uint32_t rh = mod_u32(hi, m, mod.recip[i]);
        const uint32_t rl = mod_u32(lo, m, mod.recip[i]);
        uint32_t r = mod_u32(rh * mod.pow32[i] + rl, m, mod.recip[i]);
        if (v < 0 && r != 0) {
          r = m - r;
        }
        // Balanced: [-m/2, m/2), so |r| <= 128 for every m <= 256.
        const int32_t s = 2 * r >= m ? static_cast<int32_t>(r) - static_cast<int32_t>(m)
                                     : static_cast<int32_t>(r);
        planes[i * plane_stride + idx] = static_cast<int8_t>(s);
      }
    }
  }
}

// |x| < 2^128 rounded once to the nearest double, ties to even: keep the
// leading 64 bits with every bit below them ORed into the last (a sticky
// bit), so the 64 -> 53 bit conversion rounds as the full value would.
__device__ __forceinline__ double u128_to_double(const u128 u, int32_t *const ex) {
  const uint64_t hi = static_cast<uint64_t>(u >> 64);
  if (hi == 0) {
    *ex = 0;
    return static_cast<double>(static_cast<uint64_t>(u));
  }
  const int32_t sh = 64 - __clzll(static_cast<int64_t>(hi));
  const uint64_t top = static_cast<uint64_t>(u >> sh);
  const bool sticky = (u & ((static_cast<u128>(1) << sh) - 1)) != 0;
  *ex = sh;
  return static_cast<double>(top | static_cast<uint64_t>(sticky));
}

__global__ void reconstruct_kernel(const int32_t *const w, const int64_t w_stride,
                                   const int32_t rows, const int32_t ldw, const int64_t len,
                                   const int32_t *const shift_x, const int32_t *const shift_y,
                                   const moduli_t mod, double *const c) {
  const u128 p = (static_cast<u128>(mod.p_hi) << 64) | static_cast<u128>(mod.p_lo);
  const u128 half = p >> 1;
  for (int64_t idx = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; idx < len;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t col = idx / rows;
    const int64_t row = idx - col * rows;
    const int64_t at = col * ldw + row;
    uint32_t d[max_moduli];
#pragma unroll
    for (int32_t i = 0; i < max_moduli; ++i) {
      if (i < mod.n) {
        const uint32_t m = mod.m[i];
        const int32_t raw = w[i * w_stride + at];
        // A residue in [0, m) of the signed accumulator.
        const uint32_t mag = mod_u32(raw < 0 ? static_cast<uint32_t>(-static_cast<int64_t>(raw))
                                             : static_cast<uint32_t>(raw),
                                     m, mod.recip[i]);
        uint32_t t = raw < 0 && mag != 0 ? m - mag : mag;
        // Garner: d_i = (...((r_i - d_0) m_0^-1 - d_1) m_1^-1 ...) mod m_i.
#pragma unroll
        for (int32_t j = 0; j < max_moduli; ++j) {
          if (j < i) {
            const uint32_t dj = mod_u32(d[j], m, mod.recip[i]);
            t = mod_u32((t + m - dj) * mod.inv[i][j], m, mod.recip[i]);
          }
        }
        d[i] = t;
      }
    }
    // x = d_0 + m_0 (d_1 + m_1 (d_2 + ...)), below P < 2^128.
    u128 x = 0;
#pragma unroll
    for (int32_t i = max_moduli - 1; i >= 0; --i) {
      if (i < mod.n) {
        x = x * mod.m[i] + d[i];
      }
    }
    // The balanced representative: the window keeps |product| below P/2.
    const bool neg = x > half;
    const u128 mag = neg ? p - x : x;
    int32_t ex = 0;
    const double r = u128_to_double(mag, &ex);
    const double v = ldexp(r, ex - shift_x[row] - shift_y[col]);
    c[idx] = neg ? -v : v;
  }
}

int32_t blocks_for(const int64_t len) {
  const int64_t b = free_breakfast::math::idivup<int64_t>(len, threads);
  return static_cast<int32_t>(b < 65535 * 8 ? (b > 0 ? b : 1) : 65535 * 8);
}

} // namespace

// Every entry point returns the vendor's status as an int32_t, 0 on success.

extern "C" int32_t fb_oz_scale(void *const stream, const double *const x, const int64_t k,
                               const int32_t cols, const int32_t bits, int32_t *const shift) {
  if (cols == 0) {
    return 0;
  }
  scale_kernel<<<cols, threads, 0, static_cast<stream_t>(stream)>>>(x, k, cols, bits, shift);
  return FB_LAST_ERROR();
}

extern "C" int32_t fb_oz_reduce(void *const stream, const double *const x, const int64_t k,
                                const int64_t len, const int32_t *const shift,
                                const moduli_t *const mod, int8_t *const planes,
                                const int64_t plane_stride) {
  if (len == 0) {
    return 0;
  }
  reduce_kernel<<<blocks_for(len), threads, 0, static_cast<stream_t>(stream)>>>(
      x, k, len, shift, *mod, planes, plane_stride);
  return FB_LAST_ERROR();
}

extern "C" int32_t fb_oz_reconstruct(void *const stream, const int32_t *const w,
                                     const int64_t w_stride, const int32_t rows, const int32_t ldw,
                                     const int64_t len, const int32_t *const shift_x,
                                     const int32_t *const shift_y, const moduli_t *const mod,
                                     double *const c) {
  if (len == 0) {
    return 0;
  }
  reconstruct_kernel<<<blocks_for(len), threads, 0, static_cast<stream_t>(stream)>>>(
      w, w_stride, rows, ldw, len, shift_x, shift_y, *mod, c);
  return FB_LAST_ERROR();
}

extern "C" int32_t fb_oz_blas_create(void *const stream, void **const handle) {
  blas_t h = nullptr;
#if defined(__HIP_PLATFORM_AMD__)
  int32_t s = static_cast<int32_t>(hipblasCreate(&h));
  if (s == 0) {
    s = static_cast<int32_t>(hipblasSetStream(h, static_cast<stream_t>(stream)));
  }
#else
  int32_t s = static_cast<int32_t>(cublasCreate(&h));
  if (s == 0) {
    s = static_cast<int32_t>(cublasSetStream(h, static_cast<stream_t>(stream)));
  }
#endif
  *handle = h;
  return s;
}

extern "C" void fb_oz_blas_destroy(void *const handle) {
#if defined(__HIP_PLATFORM_AMD__)
  hipblasDestroy(static_cast<blas_t>(handle));
#else
  cublasDestroy(static_cast<blas_t>(handle));
#endif
}

// W_b = X_b^T Y_b for b < batch: X_b and Y_b int8 K x M and K x N (leading
// dimension K, `x_stride` and `y_stride` elements apart), W_b int32 M x N
// (leading dimension M, `w_stride` apart), accumulated in int32. cuBLAS's
// int8 tensor-core path needs M, K and every leading dimension a multiple of
// 4, and returns NOT_SUPPORTED otherwise; the caller pads M and N.
extern "C" int32_t fb_oz_gemm_i8(void *const handle, const int32_t m, const int32_t n,
                                 const int32_t k, const int8_t *const x, const int64_t x_stride,
                                 const int8_t *const y, const int64_t y_stride, int32_t *const w,
                                 const int64_t w_stride, const int32_t batch) {
  const int32_t alpha = 1;
  const int32_t beta = 0;
#if defined(__HIP_PLATFORM_AMD__)
  return static_cast<int32_t>(hipblasGemmStridedBatchedEx(
      static_cast<blas_t>(handle), HIPBLAS_OP_T, HIPBLAS_OP_N, m, n, k, &alpha, x, HIP_R_8I, k,
      x_stride, y, HIP_R_8I, k, y_stride, &beta, w, HIP_R_32I, m, w_stride, batch,
      HIPBLAS_COMPUTE_32I, HIPBLAS_GEMM_DEFAULT));
#else
  return static_cast<int32_t>(cublasGemmStridedBatchedEx(
      static_cast<blas_t>(handle), CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, x, CUDA_R_8I, k,
      x_stride, y, CUDA_R_8I, k, y_stride, &beta, w, CUDA_R_32I, m, w_stride, batch,
      CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
#endif
}
