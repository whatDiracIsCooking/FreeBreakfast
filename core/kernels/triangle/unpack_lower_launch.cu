// Packed lower triangles unpacked into the full symmetric matrices of a
// strided block, and its launch wrapper. One source for both backends --
// nvcc under CUDA, clang -x hip under HIP.
//
// The workspace's own, with no C++ launcher to fork (unpack_lower.h has why), in the
// shape of the forked ones (docs/gpu_layer.md, "Layering", "Statuses"):
// extern "C", enqueue-only, a refusal FB_LAUNCH_INVALID_ARGUMENT. One thread
// per element of the block written, grid-strided;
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

// The block's three strides, row, p and q: passed by value, so the kernel
// reads no host array.
struct Strides {
  int64_t row;
  int64_t p;
  int64_t q;
};

// Element k of the m x d x d block, (r, p, q) row-major from k, from
// (hi, lo) of triangle r: consecutive threads write along q, and a row
// p's reads left of its diagonal are one contiguous row of the triangle.
__global__ void unpack_lower_kernel(const Strides strides, const int64_t d, const int64_t total,
                                    const double *__restrict__ packed, double *__restrict__ out) {
  const int64_t tri = free_breakfast::math::lower_index(d, int64_t{0});
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t k = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; k < total;
       k += stride) {
    const int64_t q = k % d;
    const int64_t rest = k / d;
    const int64_t p = rest % d;
    const int64_t r = rest / d;
    const int64_t hi = p > q ? p : q;
    const int64_t lo = p + q - hi;
    out[(r * strides.row) + (p * strides.p) + (q * strides.q)] =
        packed[(r * tri) + free_breakfast::math::lower_index(hi, lo)];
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

extern "C" fb_launch_status fb_unpack_lower(const wwr_stream stream, const int64_t m,
                                            const int32_t d, const double *packed,
                                            const int64_t s_r, const int64_t s_p, const int64_t s_q,
                                            double *out) {
  if (m < 0 || d < 0 || s_r < 0 || s_p < 0 || s_q < 0) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (m == 0 || d == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  const int64_t square = int64_t{d} * int64_t{d};
  if (packed == nullptr || out == nullptr || m > INT64_MAX / square) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t total = m * square;
  // The C ABI's stream is the runtime's, behind a void *.
  unpack_lower_kernel<<<blocks_for(total), free_breakfast::kFourWarps, 0,
                        static_cast<wwr::wwrStream_t>(stream)>>>(Strides{s_r, s_p, s_q}, int64_t{d},
                                                                 total, packed, out);
  // The launch just enqueued, as a status: the C ABI's own wwr_get_last_error(),
  // whose wwr_status values are fb_launch_status's positive range.
  return static_cast<fb_launch_status>(wwr_get_last_error());
}
