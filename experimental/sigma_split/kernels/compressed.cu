// The sigma of a singlet over its pivot determinants alone (src/singlet.rs):
// D gathered at the pivots, sigma taken from G at the pivots with every
// other row of G read through the interpolation, and sigma's pivots
// expanded to the packed triangle. The gemm between is the caller's. One
// thread a row, each writing its own elements: nothing is atomic.
//
// The tables, src/singlet.rs's words:
//   links    fb_ci's replacement lists, `per` a string (ci/kernels/sigma/sigma.h)
//   pivots   a in bits 0-30, b in 32-62, bit 63 set for a sign of -1
//   rows     a triangle element's configuration's first pivot in bits 0-31,
//            its spin pattern in 32-47, bit 63 set for a sign of -1
//   starts   each pattern's first entry, one past the last at the end
//   entries  a pivot of the configuration in bits 0-15, its integer
//            coefficient, an int16_t, in 16-31
//
// A row of D, G or sigma at a pivot is stored times the pivot's sign.

#include "block_params.h"
#include "primitives.h"

#include "ci_symmetric.h"

#include "launch.cuh"

#include <device_guard.h>

#include <runtime.h>

namespace {

using namespace free_breakfast::ci::device;
using free_breakfast::kFourWarps;
using free_breakfast::device::item_blocks;

struct Interpolation {
  const uint64_t *rows;
  const int32_t *starts;
  const uint32_t *entries;

  // Triangle element `at` of a singlet, unscaled, from its pivots' values.
  __device__ double operator()(const double *const at_pivots, const size_t at) const {
    const uint64_t word = rows[at];
    const double *const own = at_pivots + static_cast<uint32_t>(word);
    const auto pattern = static_cast<int32_t>((word >> 32) & 0xffffU);
    const int32_t end = starts[pattern + 1];
    double sum = 0.0;
    for (int32_t e = starts[pattern]; e < end; ++e) {
      const uint32_t entry = entries[e];
      sum += static_cast<double>(static_cast<int16_t>(entry >> 16)) * own[entry & 0xffffU];
    }
    return (word >> 63) != 0 ? -sum : sum;
  }
};

__device__ void pivot(const uint64_t word, int32_t &a, int32_t &b, double &sign) {
  a = static_cast<int32_t>(word & 0x7fffffffU);
  b = static_cast<int32_t>((word >> 32) & 0x7fffffffU);
  sign = (word >> 63) != 0 ? -1.0 : 1.0;
}

// f(target, pair, sign) for each link of `string`.
template <typename F>
__device__ void walk(const uint64_t *const links, const int32_t per, const int32_t string, F &&f) {
  const uint64_t *const from = links + (static_cast<size_t>(string) * per);
  for (int32_t e = 0; e < per; ++e) {
    const uint64_t word = from[e];
    f(static_cast<int32_t>(word & 0xffffffffU),
      static_cast<size_t>(
          triangle(static_cast<int32_t>((word >> 48) & 0xffU), static_cast<int32_t>(word >> 56))),
      static_cast<double>(static_cast<int16_t>((word >> 32) & 0xffffU)));
  }
}

__global__ void __launch_bounds__(kFourWarps)
    gather_kernel(const uint64_t *const links, const int32_t per, const uint64_t *const pivots,
                  const int32_t begin, const int32_t rows, const double *const c, double *const d) {
  const int64_t r = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (r >= rows) {
    return;
  }
  int32_t a = 0;
  int32_t b = 0;
  double sign = 1.0;
  pivot(pivots[begin + r], a, b, sign);
  double *const row = d + r;
  const auto ld = static_cast<size_t>(rows);
  walk(links, per, a, [&](const int32_t to, const size_t pair, const double s) {
    row[pair * ld] += sign * s * (to == b ? 1.0 : kInvSqrt2) * c[triangle(to, b)];
  });
  walk(links, per, b, [&](const int32_t to, const size_t pair, const double s) {
    row[pair * ld] += sign * s * (to == a ? 1.0 : kInvSqrt2) * c[triangle(a, to)];
  });
}

__global__ void __launch_bounds__(kFourWarps)
    scatter_kernel(const uint64_t *const links, const int32_t per, const uint64_t *const pivots,
                   const int32_t n_pivots, const size_t n_pairs, const Interpolation full,
                   const double e_core, const double *const c, const double *const g,
                   double *const sigma) {
  const int64_t r = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (r >= n_pivots) {
    return;
  }
  int32_t a = 0;
  int32_t b = 0;
  double sign = 1.0;
  pivot(pivots[r], a, b, sign);
  const auto ld = static_cast<size_t>(n_pivots);
  double sum = e_core * (a == b ? 1.0 : kInvSqrt2) * c[triangle(a, b)];
  walk(links, per, a, [&](const int32_t to, const size_t pair, const double s) {
    sum += s * full(g + (pair * ld), triangle(to, b));
  });
  walk(links, per, b, [&](const int32_t to, const size_t pair, const double s) {
    sum += s * full(g + (pair * ld), triangle(a, to));
  });
  sigma[r] = g[(n_pairs * ld) + r] + (sign * sum);
}

__global__ void __launch_bounds__(kFourWarps)
    expand_kernel(const int32_t rows, const Interpolation full, const double *const at_pivots,
                  double *const sigma) {
  const int64_t r = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (r >= rows) {
    return;
  }
  int32_t a = 0;
  int32_t b = 0;
  triangle_strings(static_cast<int32_t>(r), a, b);
  sigma[r] = (a == b ? 1.0 : kSqrt2) * full(at_pivots, static_cast<size_t>(r));
}

} // namespace

// D of pivots [begin, begin + rows), added into d, rows x n_pairs
// column-major, from the packed vector c.
extern "C" fb_launch_status fb_sigma_split_gather(const wwr_stream stream,
                                                  const uint64_t *const links, const int32_t per,
                                                  const uint64_t *const pivots, const int32_t begin,
                                                  const int32_t rows, const double *const c,
                                                  double *const d) {
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  gather_kernel<<<item_blocks(rows), kFourWarps, 0, on>>>(links, per, pivots, begin, rows, c, d);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

// sigma at the n_pivots pivots from G there, n_pivots x (n_pairs + 1)
// column-major, and the packed vector c.
extern "C" fb_launch_status
fb_sigma_split_scatter(const wwr_stream stream, const uint64_t *const links, const int32_t per,
                       const uint64_t *const pivots, const int32_t n_pivots, const int32_t n_pairs,
                       const uint64_t *const rows, const int32_t *const starts,
                       const uint32_t *const entries, const double e_core, const double *const c,
                       const double *const g, double *const sigma) {
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  scatter_kernel<<<item_blocks(n_pivots), kFourWarps, 0, on>>>(
      links, per, pivots, n_pivots, static_cast<size_t>(n_pairs),
      Interpolation{rows, starts, entries}, e_core, c, g, sigma);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

// The packed vector sigma, n_rows, from its values at the pivots.
extern "C" fb_launch_status
fb_sigma_split_expand(const wwr_stream stream, const int32_t n_rows, const uint64_t *const rows,
                      const int32_t *const starts, const uint32_t *const entries,
                      const double *const at_pivots, double *const sigma) {
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  expand_kernel<<<item_blocks(n_rows), kFourWarps, 0, on>>>(
      n_rows, Interpolation{rows, starts, entries}, at_pivots, sigma);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}
