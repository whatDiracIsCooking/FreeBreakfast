// A symmetric-layout vector rewritten from its pivot determinants
// (singlets.h). One source for both backends -- nvcc under CUDA, clang -x hip
// under HIP.
//
// Under singlets.h's extern "C", an enqueue-only launch wrapper
// (docs/gpu_layer.md, "From bridge to C ABI"), so the status is the C ABI's
// wwr_get_last_error() and no vendor code crosses.

// Standard headers (via block_params.h) before the vendor runtime header,
// which under HIP must not precede libc++.
#include "block_params.h"

#include "ci_singlets.h"
#include "singlets/singlets.h"

// launched(), the status of the launch just enqueued.
#include "launch.cuh"

// The device-pass gate: #errors outside a CUDA or HIP device compile.
#include <device_guard.h>

#include <runtime.h>

namespace free_breakfast::ci::device {

using free_breakfast::device::item_blocks;
using free_breakfast::device::launched;

namespace {

__global__ void __launch_bounds__(kFourWarps)
    put_back_kernel(const int32_t items, const SingletTables tables, double *const x) {
  const int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (i >= items) {
    return;
  }
  const auto item = static_cast<size_t>(i);
  const auto n_rows = static_cast<size_t>(tables.n_rows);
  const size_t row = item % n_rows;
  double *const vector = x + (item - row);
  bool own = false;
  const double value = interpolate(tables, row, [&](const size_t pivot) {
    const uint64_t word = tables.pivots[pivot];
    const size_t from = low(word);
    own = own || from == row;
    return from < n_rows ? parity(word) * vector[from] : 0.0;
  });
  // A pivot's value is its own, and other threads read it: not written.
  if (!own) {
    vector[row] = value;
  }
}

} // namespace

extern "C" fb_launch_status fb_ci_put_back(const wwr_stream stream, const int32_t n_rows,
                                           const uint64_t *const rows, const int32_t n_pivots,
                                           const uint64_t *const pivots, const int32_t n_patterns,
                                           const uint64_t *const patterns, const int32_t n_entries,
                                           const uint64_t *const entries, const int32_t k,
                                           double *const x) {
  const SingletTables tables{n_rows,     rows,     n_pivots,  pivots,
                             n_patterns, patterns, n_entries, entries};
  const int64_t items = static_cast<int64_t>(n_rows) * k;
  if (!tables_ok(tables) || k < 0 || items > int64_t{0x7fffffff} || x == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (items == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  put_back_kernel<<<item_blocks(items), kFourWarps, 0, static_cast<::wwr::wwrStream_t>(stream)>>>(
      static_cast<int32_t>(items), tables, x);
  return launched();
}

} // namespace free_breakfast::ci::device
