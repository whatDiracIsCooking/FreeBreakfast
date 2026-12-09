// The coupled-cluster unpack of packed symmetric triangles into dense
// blocks and its launch wrapper (unpack.h): the dress phase's, so the MO
// store's (ij|Q) and (ab|Q) rows cross the link packed, about half the
// bytes of their dense blocks, and the host unpacks nothing. Written for
// this tree beside the permute-add, one thread an output element at
// kFourWarps. One source for both backends -- nvcc under CUDA, clang -x hip
// under HIP.
//
// A thread takes its element's (r, p, q) from its place in the block,
// row-major, so consecutive threads write consecutive elements of a dense
// block, and reads the one packed element of its triangle: one read and
// one write an element.
//
// Under unpack.h's extern "C", an enqueue-only launch wrapper
// (docs/gpu_layer.md, "From bridge to C ABI"), so the status is the C ABI's
// wwr_get_last_error() and no vendor code crosses.

// Standard headers (via block_params.h and primitives.h) before the vendor
// runtime header, which under HIP must not precede libc++.
#include "block_params.h"
#include "primitives.h"

#include "unpack/unpack.h"

// wwr_get_last_error(): the launch status, already mapped onto wwr_status.
#include "runtime_api/wwr_capi_runtime_api.h"

// The device-pass gate: #errors outside a CUDA or HIP device compile.
#include <device_guard.h>

#include <runtime.h>

namespace free_breakfast::cc::device {

namespace {

// The block's three strides, row, p and q: passed by value, so the kernel
// reads no host array.
struct Strides {
  int64_t row;
  int64_t p;
  int64_t q;
};

// One thread an element of the m x d x d block, n of them; d is at least
// one when n is positive.
__global__ void __launch_bounds__(kFourWarps)
    unpack_kernel(const Strides strides, const int64_t d, const int64_t n,
                  const double *const packed, double *const out) {
  const int64_t element =
      (static_cast<int64_t>(blockIdx.x) * int64_t{kFourWarps}) + static_cast<int64_t>(threadIdx.x);
  if (element >= n) {
    return;
  }
  const int64_t q = element % d;
  const int64_t rest = element / d;
  const int64_t p = rest % d;
  const int64_t r = rest / d;
  const int64_t hi = p > q ? p : q;
  const int64_t lo = p > q ? q : p;
  const int64_t triangle = (d * (d + 1)) / 2;
  out[(r * strides.row) + (p * strides.p) + (q * strides.q)] =
      packed[(r * triangle) + ((hi * (hi + 1)) / 2) + lo];
}

} // namespace

} // namespace free_breakfast::cc::device

extern "C" fb_launch_status fb_cc_unpack(const wwr_stream stream, const int64_t m, const int32_t d,
                                         const double *const packed, const int64_t *const strides,
                                         double *const out) {
  using namespace free_breakfast;
  if (m < 0 || d < 0 || strides == nullptr || packed == nullptr || out == nullptr ||
      strides[0] < 0 || strides[1] < 0 || strides[2] < 0) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (m == 0 || d == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  // One block of threads per kFourWarps elements, on the grid's first axis,
  // which takes 2^31 - 1 blocks: m is checked against that bound over d^2,
  // which fits, so the product cannot overflow.
  constexpr int64_t kMaxElements = int64_t{0x7fffffff} * int64_t{kFourWarps};
  const int64_t square = int64_t{d} * int64_t{d};
  if (m > kMaxElements / square) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t n = m * square;
  const int64_t blocks = math::idivup(n, int64_t{kFourWarps});
  const cc::device::Strides by{strides[0], strides[1], strides[2]};
  // The C ABI's stream is the runtime's, behind a void *.
  cc::device::unpack_kernel<<<static_cast<uint32_t>(blocks), kFourWarps, 0,
                              static_cast<wwr::wwrStream_t>(stream)>>>(by, int64_t{d}, n, packed,
                                                                       out);
  // The launch just enqueued, as a status: the C ABI's own
  // wwr_get_last_error(), whose wwr_status values are fb_launch_status's
  // positive range.
  return static_cast<fb_launch_status>(wwr_get_last_error());
}
