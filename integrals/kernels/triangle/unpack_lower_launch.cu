// The packed lower triangle unpacked into the full symmetric matrix, a
// square packed into it, and their launch wrappers. One source for both backends -- nvcc under CUDA,
// clang -x hip under HIP.
//
// The workspace's own, with no C++ launcher to fork (unpack_lower.h has why), in the
// shape of the forked ones (docs/gpu_layer.md, "Layering", "Statuses"):
// extern "C", enqueue-only, a refusal FB_LAUNCH_INVALID_ARGUMENT. One thread
// per element written, of the square or of the triangle, grid-strided;
// every index is 64 bits wide.

// Standard headers, and ours (which include only standard headers), before
// the wwr headers below: under HIP the vendor runtime header they pull in
// must not precede libc++ (primitives.h has why).
#include <cstdint>

#include "block_params.h"
#include "primitives.h"

#include "triangle/unpack_lower.h"

// wwr_get_last_error(): the launch status, already mapped onto wwr_status.
#include "runtime_api/wwr_capi_runtime_api.h"

#include <runtime.h>

namespace {

// Element k of the square, (i, j) with k = i + n j, from (hi, lo) of the
// triangle: consecutive threads write consecutive elements, and a column's
// reads below its diagonal are one contiguous row of the triangle.
__global__ void unpack_lower_kernel(const int64_t n, const double *__restrict__ packed,
                                    double *__restrict__ full) {
  const int64_t total = n * n;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t k = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; k < total;
       k += stride) {
    const int64_t j = k / n;
    const int64_t i = k - (j * n);
    const int64_t hi = i > j ? i : j;
    const int64_t lo = i + j - hi;
    full[k] = packed[((hi * (hi + 1)) / 2) + lo];
  }
}

// Element k of the triangle, (p, q) with k = p (p + 1) / 2 + q, from
// full's (p, q) and (q, p): consecutive threads write consecutive elements,
// and a row's (q, p) reads are one contiguous column of the square. p is
// the root of the triangular number at or below k, corrected for the
// double's rounding.
__global__ void pack_lower_kernel(const int64_t n, const double *__restrict__ full,
                                  double *__restrict__ packed) {
  const int64_t total = (n * (n + 1)) / 2;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t k = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; k < total;
       k += stride) {
    int64_t p = static_cast<int64_t>((sqrt((8.0 * static_cast<double>(k)) + 1.0) - 1.0) / 2.0);
    while ((p * (p + 1)) / 2 > k) {
      --p;
    }
    while (((p + 1) * (p + 2)) / 2 <= k) {
      ++p;
    }
    const int64_t q = k - ((p * (p + 1)) / 2);
    const double lower = full[p + (n * q)];
    packed[k] = p == q ? lower : lower + full[q + (n * p)];
  }
}

// One thread per element, kFourWarps to a block, the grid capped at
// kMaxBlocks and the rest grid-strided.
uint32_t blocks_for(const int64_t total) {
  const int64_t blocks = free_breakfast::math::idivup(total, int64_t{free_breakfast::kFourWarps});
  return static_cast<uint32_t>(
      blocks < int64_t{free_breakfast::kMaxBlocks} ? blocks : int64_t{free_breakfast::kMaxBlocks});
}

} // namespace

extern "C" fb_launch_status fb_unpack_lower(const wwr_stream stream, const int32_t n,
                                            const double *packed, double *full) {
  if (n == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  if (n < 0 || packed == nullptr || full == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t n64 = n;
  // The C ABI's stream is the runtime's, behind a void *.
  unpack_lower_kernel<<<blocks_for(n64 * n64), free_breakfast::kFourWarps, 0,
                        static_cast<wwr::wwrStream_t>(stream)>>>(n64, packed, full);
  // The launch just enqueued, as a status: the C ABI's own wwr_get_last_error(),
  // whose wwr_status values are fb_launch_status's positive range.
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status fb_pack_lower(const wwr_stream stream, const int32_t n,
                                          const double *full, double *packed) {
  if (n == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  if (n < 0 || full == nullptr || packed == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t n64 = n;
  pack_lower_kernel<<<blocks_for((n64 * (n64 + 1)) / 2), free_breakfast::kFourWarps, 0,
                      static_cast<wwr::wwrStream_t>(stream)>>>(n64, full, packed);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}
