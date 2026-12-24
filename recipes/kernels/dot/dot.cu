// The dot products of the columns of two fp64 arrays, side by side. One
// source for both backends -- nvcc under CUDA, clang -x hip under HIP.
//
// The workspace's own, with no C++ ancestor: what a one-column gemm of
// (1 x n) by (n x 1) products did, without its 32-bit lengths. One block a
// column, as orient.cu's, the column's threads striding it and folded by
// block_reduce, one launch under dot.h's extern "C", enqueue-only launch
// wrapper (docs/gpu_layer.md, "From bridge to C ABI"). No atomics: the order
// of a column's sum is fixed, so a run repeats its bits.

// block_reduce.cuh first: it orders its standard headers ahead of the vendor
// runtime header (primitives.h has why).
#include "block_reduce.cuh"

#include "dot/dot.h"

// wwr_get_last_error(): the launch status, already mapped onto wwr_status.
#include "runtime_api/wwr_capi_runtime_api.h"

// The device-pass gate: #errors outside a CUDA or HIP device compile.
#include <device_guard.h>

#include <runtime.h>

namespace free_breakfast::device {

namespace {

// Four warps a column, as orient.cu's: block_reduce's template takes it.
constexpr uint32_t kDotWarps = 4;

struct Add {
  __device__ double operator()(const double a, const double b) const { return a + b; }
};

// Block b of the grid takes columns b, b + gridDim.x, ... Every thread makes
// every block_reduce and reaches every barrier: the loop's bounds are the
// block's, not the thread's.
__global__ void column_dots_kernel(const uint64_t n, const uint64_t m, const double *__restrict__ x,
                                   const double *__restrict__ y, double *__restrict__ into) {
  __shared__ double partials[kDotWarps];
  const auto block = cg::this_thread_block();
  for (uint64_t j = blockIdx.x; j < m; j += gridDim.x) {
    const double *xj = x + (j * n);
    const double *yj = y + (j * n);
    double sum = 0.0;
    for (uint64_t i = threadIdx.x; i < n; i += blockDim.x) {
      sum = math::fma(xj[i], yj[i], sum);
    }
    sum = block_reduce<kDotWarps>(block, partials, sum, Add{});
    if (threadIdx.x == 0) {
      into[j] = sum;
    }
    // The partials are read inside block_reduce after its one barrier: no
    // warp may write the next column's until every warp has read these.
    block.sync();
  }
}

} // namespace

} // namespace free_breakfast::device

extern "C" fb_launch_status fb_column_dots_f64(const wwr_stream stream, const uint64_t n,
                                               const uint64_t m, const double *x, const double *y,
                                               double *into) {
  using namespace free_breakfast;
  if (m == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  // An n of 0 reads neither x nor y, so either may be an empty buffer's null.
  if (into == nullptr || (n > 0 && (x == nullptr || y == nullptr))) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  // A grid past the axis limit strides the rest of the columns.
  const auto blocks = static_cast<uint32_t>(m < kMaxBlocks ? m : kMaxBlocks);
  // The C ABI's stream is the runtime's, behind a void *.
  device::column_dots_kernel<<<blocks, device::kDotWarps * kWarpSize, 0,
                               static_cast<wwr::wwrStream_t>(stream)>>>(n, m, x, y, into);
  // The launch just enqueued, as a status: the C ABI's own wwr_get_last_error(),
  // whose wwr_status values are fb_launch_status's positive range.
  return static_cast<fb_launch_status>(wwr_get_last_error());
}
