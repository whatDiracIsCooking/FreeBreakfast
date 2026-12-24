// y <- alpha x + beta y with alpha, beta and y double and x float or double:
// the fold of an fp32 or fp64 array into an fp64 one. One source for both
// backends -- nvcc under CUDA, clang -x hip under HIP.
//
// The workspace's own, with no C++ ancestor: the kernel of
// experimental/mixed_precision_axpy, there launched through wwr's
// parallel_for, here a grid-stride launch, four warps a block, written out
// under axpy.h's extern "C", enqueue-only launch wrappers (docs/gpu_layer.md,
// "From bridge to C ABI"), so the status is the C ABI's wwr_get_last_error()
// and no vendor code crosses.

// Standard headers, and ours (which include only standard headers), before the
// wwr headers below: under HIP the vendor runtime header they pull in must not
// precede libc++ (primitives.h has why).
#include "block_params.h"
#include "primitives.h"

#include "axpy/axpy.h"

// wwr_get_last_error(): the launch status, already mapped onto wwr_status.
#include "runtime_api/wwr_capi_runtime_api.h"

// The device-pass gate: #errors outside a CUDA or HIP device compile.
#include <device_guard.h>

#include <runtime.h>

namespace free_breakfast::device {

namespace {

// y[i] <- fma(alpha, double(x[i]), beta * y[i]), for i below count; alpha *
// x[i] alone for a beta of 0, which reads no y.
//
// The widening is exact and the fma is the C library's, which both vendors
// resolve to their correctly rounded device fma (primitives.h), so for a beta
// of 1, whose product with y is exact, each element is alpha * x[i] + y[i]
// rounded once: the host's f64::mul_add bit for bit. The fma is written as a
// call, so there is no product and sum for either compiler to contract or
// keep apart.
//
// The grid strides: a count past the grid's axis limit times a block is
// taken in turns, and the index is 64-bit, as count is.
template <typename X>
__global__ void axpby_kernel(const double alpha, const X *__restrict__ x, const double beta,
                             double *__restrict__ y, const uint64_t count) {
  const uint64_t stride = uint64_t{gridDim.x} * blockDim.x;
  for (uint64_t i = (uint64_t{blockIdx.x} * blockDim.x) + threadIdx.x; i < count; i += stride) {
    const double xi = static_cast<double>(x[i]);
    y[i] = beta == 0.0 ? alpha * xi : math::fma(alpha, xi, beta * y[i]);
  }
}

// The launch both wrappers share: their element type is x's alone.
template <typename X>
fb_launch_status axpby(const wwr_stream stream, const uint64_t count, const double alpha,
                       const X *x, const double beta, double *y) {
  if (count == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  if (x == nullptr || y == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const uint64_t needed = math::idivup(count, uint64_t{kFourWarps});
  const auto blocks = static_cast<uint32_t>(needed < kMaxBlocks ? needed : kMaxBlocks);
  // The C ABI's stream is the runtime's, behind a void *.
  axpby_kernel<<<blocks, kFourWarps, 0, static_cast<wwr::wwrStream_t>(stream)>>>(alpha, x, beta, y,
                                                                                 count);
  // The launch just enqueued, as a status: the C ABI's own wwr_get_last_error(),
  // whose wwr_status values are fb_launch_status's positive range.
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

} // namespace

} // namespace free_breakfast::device

extern "C" fb_launch_status fb_axpby_f32_f64(const wwr_stream stream, const uint64_t count,
                                             const double alpha, const float *x, const double beta,
                                             double *y) {
  return free_breakfast::device::axpby(stream, count, alpha, x, beta, y);
}

extern "C" fb_launch_status fb_axpby_f64_f64(const wwr_stream stream, const uint64_t count,
                                             const double alpha, const double *x, const double beta,
                                             double *y) {
  return free_breakfast::device::axpby(stream, count, alpha, x, beta, y);
}
