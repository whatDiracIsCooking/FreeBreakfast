// The column sign convention: each column of a matrix negated where its sign
// element (orient.h) is negative. One source for both backends -- nvcc under
// CUDA, clang -x hip under HIP.
//
// The workspace's own, with no C++ ancestor (#1144): an eigensolver's vector
// is defined only up to its sign, and syevd's follows the round-off of its
// input, so the SCF's orbitals changed sign from run to run. One block a
// column, each column read for its largest magnitude, again for its sign
// element, and negated: one launch, under orient.h's extern "C",
// enqueue-only launch wrapper (docs/gpu_layer.md, "From bridge to C ABI").

// block_reduce.cuh first: it orders its standard headers ahead of the vendor
// runtime header (primitives.h has why).
#include "block_reduce.cuh"

#include "orient/orient.h"

// wwr_get_last_error(): the launch status, already mapped onto wwr_status.
#include "runtime_api/wwr_capi_runtime_api.h"

// The device-pass gate: #errors outside a CUDA or HIP device compile.
#include <device_guard.h>

#include <runtime.h>

namespace free_breakfast::device {

namespace {

// Four warps a column: an orbital's column is a few hundred to a few
// thousand rows, and a block a column keeps every column in flight at once.
constexpr uint32_t kOrientWarps = 4;

// The tie window, relative to a column's largest magnitude (orient.h): wide
// against the round-off two runs of one SCF differ by, and narrow enough that
// a column has no other element in it unless one is tied by symmetry.
constexpr double kOrientTie = 1e-6;

struct Larger {
  __device__ double operator()(const double a, const double b) const { return fmax(a, b); }
};

struct Earlier {
  __device__ int32_t operator()(const int32_t a, const int32_t b) const { return a < b ? a : b; }
};

// Block j of the grid takes columns j, j + gridDim.x, ... of the m x n a at
// lda. Every thread makes every block_reduce and reaches every barrier: the
// loop's bounds are the block's, not the thread's.
__global__ void orient_columns_kernel(const int32_t m, const int32_t n, double *__restrict__ a,
                                      const int64_t lda) {
  __shared__ double largest_partials[kOrientWarps];
  __shared__ int32_t first_partials[kOrientWarps];
  const auto block = cg::this_thread_block();
  const auto lane = static_cast<int32_t>(threadIdx.x);
  const auto stride = static_cast<int32_t>(blockDim.x);
  for (int64_t j = blockIdx.x; j < n; j += gridDim.x) {
    double *column = a + (j * lda);
    double largest = 0.0;
    for (int32_t i = lane; i < m; i += stride) {
      largest = fmax(largest, fabs(column[i]));
    }
    largest = block_reduce<kOrientWarps>(block, largest_partials, largest, Larger{});
    // The window's edge, rounded once: the same bits on every thread and
    // every run for the same column.
    const double edge = largest * (1.0 - kOrientTie);
    // A thread's rows ascend, so its first in the window is its earliest.
    int32_t first = m;
    for (int32_t i = lane; i < m; i += stride) {
      if (fabs(column[i]) >= edge) {
        first = i;
        break;
      }
    }
    first = block_reduce<kOrientWarps>(block, first_partials, first, Earlier{});
    // Every thread reads the sign element before any thread negates it.
    const bool negative = first < m && column[first] < 0.0;
    block.sync();
    if (negative) {
      for (int32_t i = lane; i < m; i += stride) {
        column[i] = -column[i];
      }
    }
    // The partials are read inside block_reduce after its one barrier: no
    // warp may write the next column's until every warp has read these.
    block.sync();
  }
}

} // namespace

} // namespace free_breakfast::device

extern "C" fb_launch_status fb_orient_columns(const wwr_stream stream, const int32_t m,
                                              const int32_t n, double *a, const int32_t lda) {
  using namespace free_breakfast;
  if (m == 0 || n == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  if (m < 0 || n < 0 || lda < m || a == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  // A grid past the axis limit strides the rest of the columns.
  const uint32_t blocks =
      static_cast<uint32_t>(n) < kMaxBlocks ? static_cast<uint32_t>(n) : kMaxBlocks;
  // The C ABI's stream is the runtime's, behind a void *.
  device::orient_columns_kernel<<<blocks, device::kOrientWarps * kWarpSize, 0,
                                  static_cast<wwr::wwrStream_t>(stream)>>>(m, n, a, int64_t{lda});
  // The launch just enqueued, as a status: the C ABI's own wwr_get_last_error(),
  // whose wwr_status values are fb_launch_status's positive range.
  return static_cast<fb_launch_status>(wwr_get_last_error());
}
