// The permute-add and its launch wrapper (permute.h): what
// lays an operand out for a contraction's gemm, adds a gemm's product into a
// target in another index order, and assembles a tensor from its blocks.
// Ported from the CCSD prototype's experimental/ccsd/ccsd.cu by way of the
// coupled-cluster library, its
// parallel_for functor turned into a kernel of one thread an output element
// at kFourWarps. One source for both backends -- nvcc under CUDA, clang -x
// hip under HIP.
//
// A thread takes its element's multi-index from its place in the block,
// row-major over dims, so consecutive threads write consecutive elements of
// a whole output, and reads the input at its own strides, which a transpose
// scatters: one read and one write an element either way.
//
// Under permute.h's extern "C", an enqueue-only launch wrapper
// (docs/gpu_layer.md, "From bridge to C ABI"), so the status is the C ABI's
// wwr_get_last_error() and no vendor code crosses.

// Standard headers (via block_params.h and primitives.h) before the vendor
// runtime header, which under HIP must not precede libc++.
#include "block_params.h"
#include "primitives.h"

#include "permute/permute.h"

// wwr_get_last_error(): the launch status, already mapped onto wwr_status.
#include "runtime_api/wwr_capi_runtime_api.h"

// The device-pass gate: #errors outside a CUDA or HIP device compile.
#include <device_guard.h>

#include <runtime.h>

namespace free_breakfast::device {

namespace {

constexpr int32_t kMaxRank = FB_RECIPES_PERMUTE_MAX_RANK;

// The block's extents and the two tensors' strides along each of its axes,
// slowest first: passed by value, so the kernel reads no host array.
struct Shape {
  int64_t dims[kMaxRank];
  int64_t in_strides[kMaxRank];
  int64_t out_strides[kMaxRank];
};

// One thread an element of the block, n of them; every extent is at least
// one when n is positive.
__global__ void __launch_bounds__(kFourWarps)
    permute_kernel(const Shape shape, const int32_t rank, const int64_t n, const double alpha,
                   const double *const in, const double beta, double *const out) {
  const int64_t element =
      (static_cast<int64_t>(blockIdx.x) * int64_t{kFourWarps}) + static_cast<int64_t>(threadIdx.x);
  if (element >= n) {
    return;
  }
  int64_t rest = element;
  int64_t src = 0;
  int64_t dst = 0;
  for (int32_t k = rank - 1; k >= 0; --k) {
    const int64_t x = rest % shape.dims[k];
    rest /= shape.dims[k];
    src += x * shape.in_strides[k];
    dst += x * shape.out_strides[k];
  }
  const double v = alpha * in[src];
  // beta zero writes alone, so an uninitialised target is never read: a
  // NaN there would survive 0 * NaN.
  out[dst] = beta == 0.0 ? v : v + (beta * out[dst]);
}

} // namespace

} // namespace free_breakfast::device

extern "C" fb_launch_status fb_recipes_permute(const wwr_stream stream, const int32_t rank,
                                               const int64_t *const dims,
                                               const int64_t *const in_strides,
                                               const int64_t *const out_strides, const double alpha,
                                               const double *const input, const double beta,
                                               double *const out) {
  using namespace free_breakfast;
  if (rank < 0 || rank > FB_RECIPES_PERMUTE_MAX_RANK || input == nullptr || out == nullptr ||
      (rank > 0 && (dims == nullptr || in_strides == nullptr || out_strides == nullptr))) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  // One block of threads per kFourWarps elements, on the grid's first axis,
  // which takes 2^31 - 1 blocks: n is checked against that bound an extent
  // at a time, so the product cannot overflow.
  constexpr int64_t kMaxElements = int64_t{0x7fffffff} * int64_t{kFourWarps};
  device::Shape shape{};
  int64_t n = 1;
  for (int32_t k = 0; k < rank; ++k) {
    if (dims[k] < 0 || in_strides[k] < 0 || out_strides[k] < 0) {
      return FB_LAUNCH_INVALID_ARGUMENT;
    }
    // An empty extent empties the block, which no later one can overflow.
    if (dims[k] > 0 && n > kMaxElements / dims[k]) {
      return FB_LAUNCH_INVALID_ARGUMENT;
    }
    n *= dims[k];
    shape.dims[k] = dims[k];
    shape.in_strides[k] = in_strides[k];
    shape.out_strides[k] = out_strides[k];
  }
  if (n == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  const int64_t blocks = math::idivup(n, int64_t{kFourWarps});
  // The C ABI's stream is the runtime's, behind a void *.
  device::permute_kernel<<<static_cast<uint32_t>(blocks), kFourWarps, 0,
                           static_cast<wwr::wwrStream_t>(stream)>>>(shape, rank, n, alpha, input,
                                                                    beta, out);
  // The launch just enqueued, as a status: the C ABI's own
  // wwr_get_last_error(), whose wwr_status values are fb_launch_status's
  // positive range.
  return static_cast<fb_launch_status>(wwr_get_last_error());
}
