// y <- alpha x + y with alpha and y double and x float: the fold of an fp32
// array into an fp64 one. One source for both backends -- nvcc under CUDA,
// clang -x hip under HIP.
//
// The workspace's own, with no C++ ancestor: the kernel of
// experimental/mixed_precision_axpy, there launched through wwr's
// parallel_for, here the same index-per-thread launch, four warps a block,
// written out under axpy.h's extern "C", enqueue-only launch wrapper
// (docs/gpu_layer.md, "From bridge to C ABI"), so the status is the C ABI's
// wwr_get_last_error() and no vendor code crosses.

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

// y[i] <- fma(alpha, double(x[i]), y[i]), for i below count.
//
// The widening is exact and the fma is the C library's, which both vendors
// resolve to their correctly rounded device fma (primitives.h), so each
// element is alpha * x[i] + y[i] rounded once: the host's f64::mul_add bit for
// bit. The fma is the one floating-point operation, written as a call, so
// there is no product and sum for either compiler to contract or keep apart.
//
// The index is 64-bit: the grid covers count rounded up to a whole block,
// which for a count near 2^32 passes a 32-bit index's range.
__global__ void axpy_kernel(const double alpha, const float *__restrict__ x, double *__restrict__ y,
                            const uint32_t count) {
  const uint64_t i = (uint64_t{blockIdx.x} * blockDim.x) + threadIdx.x;
  if (i >= count) {
    return;
  }
  y[i] = math::fma(alpha, static_cast<double>(x[i]), y[i]);
}

} // namespace

} // namespace free_breakfast::device

extern "C" fb_launch_status fb_axpy_f32_f64(const wwr_stream stream, const uint32_t count,
                                            const double alpha, const float *x, double *y) {
  using namespace free_breakfast;
  if (count == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  if (x == nullptr || y == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  // The C ABI's stream is the runtime's, behind a void *.
  device::axpy_kernel<<<math::idivup(count, kFourWarps), kFourWarps, 0,
                        static_cast<wwr::wwrStream_t>(stream)>>>(alpha, x, y, count);
  // The launch just enqueued, as a status: the C ABI's own wwr_get_last_error(),
  // whose wwr_status values are fb_launch_status's positive range.
  return static_cast<fb_launch_status>(wwr_get_last_error());
}
