// The n x n identity written on the device. One source for both backends --
// nvcc under CUDA, clang -x hip under HIP.
//
// The workspace's own, with no C++ ancestor: what the method crates wrote on
// the host and uploaded, or launched a kernel of their own for, one
// grid-stride launch under identity.h's extern "C", enqueue-only launch
// wrapper (docs/gpu_layer.md, "From bridge to C ABI"), so the status is the
// C ABI's wwr_get_last_error() and no vendor code crosses.

// Standard headers (via block_params.h and primitives.h) before the vendor
// runtime header, which under HIP must not precede libc++.
#include "block_params.h"
#include "primitives.h"

#include "identity/identity.h"

// strided_blocks, item and launched, after the standard headers.
#include "launch.cuh"

// The device-pass gate: #errors outside a CUDA or HIP device compile.
#include <device_guard.h>

#include <runtime.h>

namespace free_breakfast::device {

namespace {

// matrix[k] <- k % (n + 1) == 0 ? 1 : 0, for k below count, n n. The grid
// strides, so any count a 64-bit index reaches is taken in turns; a thread
// writes consecutive elements of consecutive turns' blocks, so the writes
// coalesce. Exact: each element is one of two constants.
__global__ void __launch_bounds__(kFourWarps)
    identity_kernel(const int64_t n, const int64_t count, double *__restrict__ matrix) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t k = item(); k < count; k += stride) {
    matrix[k] = k % (n + 1) == 0 ? 1.0 : 0.0;
  }
}

} // namespace

} // namespace free_breakfast::device

extern "C" fb_launch_status fb_identity_f64(const wwr_stream stream, const int64_t n,
                                            double *const matrix) {
  using namespace free_breakfast;
  if (n == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  // n n within int64_t: n at most its square root's floor, 3037000499.
  constexpr int64_t kLargest = 3037000499;
  if (n < 0 || n > kLargest || matrix == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t count = n * n;
  // The C ABI's stream is the runtime's, behind a void *.
  device::identity_kernel<<<device::strided_blocks(count), kFourWarps, 0,
                            static_cast<wwr::wwrStream_t>(stream)>>>(n, count, matrix);
  return device::launched();
}
