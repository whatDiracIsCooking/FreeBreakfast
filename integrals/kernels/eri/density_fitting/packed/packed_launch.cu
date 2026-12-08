// Density fitting's packed-map kernel and its launch wrapper: the gather of
// packed columns back into the square. One source for both backends -- nvcc
// under CUDA, clang -x hip under HIP.
//
// The workspace's own, with no C++ launcher to fork (packed.h has why), in the shape
// of the forked ones (docs/gpu_layer.md, "Layering", "Statuses"):
// extern "C", enqueue-only, a refusal FB_LAUNCH_INVALID_ARGUMENT. One thread
// per (column, aux function), the column count an int32 by the ABI; every
// element index is 64 bits wide, so no extent past the column count is held
// to an int32.

// Standard headers, and ours (which include only standard headers), before
// the wwr headers below: under HIP the vendor runtime header they pull in
// must not precede libc++ (primitives.h has why).
#include <cstdint>

#include "block_params.h"
#include "primitives.h"

#include "eri/density_fitting/packed/packed.h"

// wwr_get_last_error(): the launch status, already mapped onto wwr_status.
#include "runtime_api/wwr_capi_runtime_api.h"

#include <runtime.h>

namespace {

// One thread per column c (x) and aux function q (y): element (c, q) to
// (m, n) and (n, m) of matrix q, the host's Packing::unpack per function, so
// a warp reads neighbouring elements of one packed row. The y extent is the
// grid's, at most kMaxBlocks, and a thread strides by it over the b aux
// functions: one pass at any b the grid holds. Measured on an RTX A6000 at
// gly10 / cc-pVDZ (n_ao 734, 270,497 columns, b 64), 1.1 ms a batch against
// 2.2 ms for one thread per column looping over q (#1737). A diagonal
// block's column (weight 1) above its diagonal is not read, so no two
// columns write one element and the mirror is the same bits. T is the
// element, double or float: a gather moves bits and computes nothing.
template <typename T>
__global__ void packed_gather_kernel(const int32_t n_ao, const int32_t n_columns, const int32_t b,
                                     const int32_t *rows, const int32_t *cols,
                                     const double *weights, const T *packed, T *slab) {
  const int32_t c = static_cast<int32_t>(threadIdx.x + (blockIdx.x * blockDim.x));
  if (c >= n_columns) {
    return;
  }
  const int64_t m = rows[c];
  const int64_t n = cols[c];
  if (weights[c] == 1.0 && m < n) {
    return;
  }
  const int64_t square = static_cast<int64_t>(n_ao) * n_ao;
  const int64_t mn = (m * n_ao) + n;
  const int64_t nm = (n * n_ao) + m;
  for (int64_t q = blockIdx.y; q < b; q += gridDim.y) {
    const T v = packed[c + (q * n_columns)];
    slab[(q * square) + mn] = v;
    slab[(q * square) + nm] = v;
  }
}

// One thread per column on x, kFourWarps to a block, and one block row per
// aux function on y, up to kMaxBlocks.
dim3 grid_for(const int32_t n_columns, const int32_t b) {
  return {
      free_breakfast::math::idivup(static_cast<uint32_t>(n_columns), free_breakfast::kFourWarps),
      static_cast<uint32_t>(b) < free_breakfast::kMaxBlocks ? static_cast<uint32_t>(b)
                                                            : free_breakfast::kMaxBlocks,
      1};
}

// The launch of either element: the refusal, then one thread per (column,
// aux function).
template <typename T>
fb_launch_status launch(const wwr_stream stream, const int32_t n_ao, const int32_t n_columns,
                        const int32_t b, const int32_t *rows, const int32_t *cols,
                        const double *weights, const T *packed, T *slab) {
  if (rows == nullptr || cols == nullptr || weights == nullptr || packed == nullptr ||
      slab == nullptr || n_ao < 1 || n_columns < 1 || b < 1) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  // The C ABI's stream is the runtime's, behind a void *.
  packed_gather_kernel<T><<<grid_for(n_columns, b), free_breakfast::kFourWarps, 0,
                            static_cast<wwr::wwrStream_t>(stream)>>>(n_ao, n_columns, b, rows, cols,
                                                                     weights, packed, slab);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

} // namespace

extern "C" fb_launch_status fb_packed_gather(const wwr_stream stream, const int32_t n_ao,
                                             const int32_t n_columns, const int32_t b,
                                             const int32_t *rows, const int32_t *cols,
                                             const double *weights, const double *packed,
                                             double *slab) {
  return launch(stream, n_ao, n_columns, b, rows, cols, weights, packed, slab);
}

extern "C" fb_launch_status fb_packed_gather_f32(const wwr_stream stream, const int32_t n_ao,
                                                 const int32_t n_columns, const int32_t b,
                                                 const int32_t *rows, const int32_t *cols,
                                                 const double *weights, const float *packed,
                                                 float *slab) {
  return launch(stream, n_ao, n_columns, b, rows, cols, weights, packed, slab);
}
