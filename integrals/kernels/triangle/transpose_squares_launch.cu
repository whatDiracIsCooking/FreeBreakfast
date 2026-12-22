// Square matrices of short vectors transposed in place, and the launch
// wrapper. One source for both backends -- nvcc under CUDA, clang -x hip
// under HIP.
//
// The workspace's own, with no C++ launcher to fork (transpose_squares.h has
// why), in the shape of the forked ones (docs/gpu_layer.md, "Layering",
// "Statuses"): extern "C", enqueue-only, a refusal
// FB_LAUNCH_INVALID_ARGUMENT. One thread per element of the squares,
// grid-strided, the one below the diagonal exchanging its element with
// the one above; every index is 64 bits wide.

// Standard headers, and ours (which include only standard headers), before
// the wwr headers below: under HIP the vendor runtime header they pull in
// must not precede libc++ (primitives.h has why).
#include <cstdint>

#include "block_params.h"
#include "primitives.h"

#include "triangle/transpose_squares.h"

// wwr_get_last_error(): the launch status, already mapped onto wwr_status.
#include "runtime_api/wwr_capi_runtime_api.h"

#include <runtime.h>

namespace {

// Element e, (k, r, c, p) at ((k n + r) n + c) nb + p: consecutive threads
// read consecutive elements of a row of blocks, and each exchanges, for r <
// c, with its partner in block (c, r), whose nb doubles are contiguous.
__global__ void transpose_squares_kernel(const int64_t n_mat, const int64_t n, const int64_t nb,
                                         double *__restrict__ x) {
  const int64_t total = n_mat * n * n * nb;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t e = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; e < total;
       e += stride) {
    const int64_t block = e / nb;
    const int64_t p = e - (block * nb);
    const int64_t c = block % n;
    const int64_t kr = block / n;
    const int64_t r = kr % n;
    if (r < c) {
      const int64_t k = kr / n;
      const int64_t partner = ((((k * n) + c) * n + r) * nb) + p;
      const double here = x[e];
      x[e] = x[partner];
      x[partner] = here;
    }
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

extern "C" fb_launch_status fb_transpose_squares(const wwr_stream stream, const int32_t n_mat,
                                                 const int32_t n, const int32_t nb, double *x) {
  if (n_mat < 0 || n < 0 || nb < 0) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (n_mat == 0 || n == 0 || nb == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  if (x == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t total = int64_t{n_mat} * n * n * nb;
  // The C ABI's stream is the runtime's, behind a void *.
  transpose_squares_kernel<<<blocks_for(total), free_breakfast::kFourWarps, 0,
                             static_cast<wwr::wwrStream_t>(stream)>>>(n_mat, n, nb, x);
  // The launch just enqueued, as a status: the C ABI's own wwr_get_last_error(),
  // whose wwr_status values are fb_launch_status's positive range.
  return static_cast<fb_launch_status>(wwr_get_last_error());
}
