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

// A word's low half, an index.
__device__ uint32_t low(const uint64_t word) {
  return static_cast<uint32_t>(word & 0xffffffffU);
}

__global__ void __launch_bounds__(kFourWarps)
    put_back_kernel(const int32_t items, const int32_t n_rows, const uint64_t *const rows,
                    const int32_t n_pivots, const uint64_t *const pivots, const int32_t n_patterns,
                    const uint64_t *const patterns, const int32_t n_entries,
                    const uint64_t *const entries, double *const x) {
  const int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (i >= items) {
    return;
  }
  const auto item = static_cast<size_t>(i);
  const size_t row = item % static_cast<size_t>(n_rows);
  double *const vector = x + (item - row);
  const uint64_t word = rows[row];
  const auto pattern = static_cast<uint32_t>((word >> 32) & 0xffffU);
  if (pattern >= static_cast<uint32_t>(n_patterns)) {
    return;
  }
  const size_t first = low(patterns[pattern]);
  const size_t count = patterns[pattern] >> 32;
  double sum = 0.0;
  for (size_t e = first; e < first + count && e < static_cast<size_t>(n_entries); ++e) {
    const uint64_t entry = entries[e];
    const size_t pivot = static_cast<size_t>(low(word)) + low(entry);
    if (pivot >= static_cast<size_t>(n_pivots)) {
      continue;
    }
    const size_t from = low(pivots[pivot]);
    if (from == row) {
      // A pivot: its value is its own.
      return;
    }
    if (from >= static_cast<size_t>(n_rows)) {
      continue;
    }
    const auto coefficient = static_cast<double>(static_cast<int32_t>(entry >> 32));
    sum += ((pivots[pivot] >> 63) != 0 ? -coefficient : coefficient) * vector[from];
  }
  vector[row] = (word >> 63) != 0 ? -sum : sum;
}

} // namespace

extern "C" fb_launch_status fb_ci_put_back(const wwr_stream stream, const int32_t n_rows,
                                           const uint64_t *const rows, const int32_t n_pivots,
                                           const uint64_t *const pivots, const int32_t n_patterns,
                                           const uint64_t *const patterns, const int32_t n_entries,
                                           const uint64_t *const entries, const int32_t k,
                                           double *const x) {
  const int64_t items = static_cast<int64_t>(n_rows) * k;
  if (n_rows < 0 || n_pivots < 0 || n_patterns < 0 || n_entries < 0 || k < 0 ||
      items > int64_t{0x7fffffff} || rows == nullptr || pivots == nullptr || patterns == nullptr ||
      entries == nullptr || x == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (items == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  put_back_kernel<<<item_blocks(items), kFourWarps, 0, static_cast<::wwr::wwrStream_t>(stream)>>>(
      static_cast<int32_t>(items), n_rows, rows, n_pivots, pivots, n_patterns, patterns, n_entries,
      entries, x);
  return launched();
}

} // namespace free_breakfast::ci::device
