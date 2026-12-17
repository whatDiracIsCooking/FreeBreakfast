// The rdm3 adjoints with the acceleration page's levers (#4240, piece 1 of
// the chain #4240, #4408 - #4411): lever 1, the spin-swap fold, on top of
// #4208's transposed gather. One source for both backends.
//
// The forward of a folded adjoint tile is fb_ci_rdm3_gather with folded set
// (spin_fold.cu's fb_rdm3_fold_gather, ported by #4234): column k is triangle element begin + k, K = (a, b) with a >= b, each
// off-diagonal column scaled by sqrt(2). Its transpose here is
// adjoint_gather.cu's gather_kernel over the same columns at the same
// scale: one thread a pair (link e of K's own, column k), k fastest, R̄ and
// L2̄ added onto the full-layout targets by fp64 atomics. That gives g, the
// gradient of the triangle's sum; fb_adjoint_combined_mirror then writes
// the full one, (g + sigma S g) / 2 with S the swap of the two strings, so
// the diagonal counts once and every off-diagonal column once for itself
// and once for its mirror.

#include "block_params.h"
#include "primitives.h"

#include "ci_symmetric.h"
// wwr_stream and fb_launch_status.
#include "rdm/rdm.h"

#include "runtime_api/wwr_capi_runtime_api.h"

#include <device_guard.h>

#include <runtime.h>

namespace free_breakfast::rdm3_digests::adjoint_combined {

namespace {

using free_breakfast::ci::device::kSqrt2;
using free_breakfast::ci::device::triangle_strings;

// The most orbitals a string's uint64_t spans.
constexpr int32_t kMaxOrbitals = 64;

// A link word's target, sign and orbitals (sigma/sigma.h's layout), as
// rdm.cu reads them.
__device__ uint32_t link_target(const uint64_t word) {
  return static_cast<uint32_t>(word & 0xffffffffU);
}
__device__ double link_sign(const uint64_t word) {
  return static_cast<double>(static_cast<int16_t>((word >> 32) & 0xffffU));
}
__device__ int32_t link_p(const uint64_t word) {
  return static_cast<int32_t>((word >> 48) & 0xffU);
}
__device__ int32_t link_q(const uint64_t word) {
  return static_cast<int32_t>(word >> 56);
}
__device__ bool link_inside(const uint64_t word, const int32_t count, const int32_t n) {
  return link_target(word) < static_cast<uint32_t>(count) && link_p(word) < n && link_q(word) < n;
}

// The transpose of the folded gather's alpha or beta launch over triangle elements [begin,
// begin + width) of one set of m strings: r_bar (n² × width) onto r_y and
// l2_bar (n⁴ × width) onto l2_y, m² each, either pair null to skip it, each
// off-diagonal column's adds scaled by sqrt(2) as the forward's.
template <bool Alpha>
__global__ void __launch_bounds__(kFourWarps)
    fold_gather_adjoint_kernel(const int32_t n, const int32_t m, const uint64_t *const links,
                               const int32_t per, const int32_t begin, const int32_t width,
                               const double *const r_bar, const double *const l2_bar,
                               double *const r_y, double *const l2_y) {
  const int64_t items = static_cast<int64_t>(width) * per;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const auto at = [m](const uint32_t a, const uint32_t b) {
    return (static_cast<size_t>(a) * static_cast<size_t>(m)) + static_cast<size_t>(b);
  };
  const auto pair = [n](const uint64_t word) {
    return (static_cast<int64_t>(link_p(word)) * n) + link_q(word);
  };
  const auto swapped = [n](const uint64_t word) {
    return (static_cast<int64_t>(link_q(word)) * n) + link_p(word);
  };
  const int64_t nn = static_cast<int64_t>(n) * n;
  const int64_t ld = width;
  const bool do_r = r_bar != nullptr && r_y != nullptr;
  const bool do_l2 = l2_bar != nullptr && l2_y != nullptr;
  for (int64_t item = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; item < items;
       item += stride) {
    const int64_t k = item % width;
    const auto e = static_cast<int32_t>(item / width);
    int32_t ka = 0;
    int32_t kb = 0;
    triangle_strings(begin + static_cast<int32_t>(k), ka, kb);
    const double scale = ka != kb ? kSqrt2 : 1.0;
    const uint64_t l = links[(static_cast<size_t>(Alpha ? ka : kb) * per) + e];
    if (!link_inside(l, m, n)) {
      continue;
    }
    const double s = scale * link_sign(l);
    // M, the link's target: (ma, kb) for an alpha link, (ka, mb) for beta.
    const uint32_t ma = Alpha ? link_target(l) : static_cast<uint32_t>(ka);
    const uint32_t mb = Alpha ? static_cast<uint32_t>(kb) : link_target(l);
    if (do_r) {
      atomicAdd(r_y + at(ma, mb), s * r_bar[(swapped(l) * ld) + k]);
    }
    if (!do_l2) {
      continue;
    }
    // M's alpha string's links, then its beta's.
    const double *const col = l2_bar + (pair(l) * ld) + k;
    const uint64_t *const m_alpha = links + (static_cast<size_t>(ma) * per);
    for (int32_t f = 0; f < per; ++f) {
      const uint64_t o = m_alpha[f];
      if (link_inside(o, m, n)) {
        atomicAdd(l2_y + at(link_target(o), mb), s * link_sign(o) * col[pair(o) * nn * ld]);
      }
    }
    const uint64_t *const m_beta = links + (static_cast<size_t>(mb) * per);
    for (int32_t f = 0; f < per; ++f) {
      const uint64_t o = m_beta[f];
      if (link_inside(o, m, n)) {
        atomicAdd(l2_y + at(ma, link_target(o)), s * link_sign(o) * col[pair(o) * nn * ld]);
      }
    }
  }
}

// y[a, b] and y[b, a] for a >= b both become (y[a, b] + sigma y[b, a]) / 2
// times 1 and sigma: one thread a triangle element, so each pair is read
// and written by one thread alone.
__global__ void __launch_bounds__(kFourWarps)
    mirror_kernel(const int32_t m, const double sigma, double *const y) {
  const int64_t element = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (element >= static_cast<int64_t>(m) * (m + 1) / 2) {
    return;
  }
  int32_t a = 0;
  int32_t b = 0;
  triangle_strings(static_cast<int32_t>(element), a, b);
  const size_t ab = (static_cast<size_t>(a) * static_cast<size_t>(m)) + b;
  const size_t ba = (static_cast<size_t>(b) * static_cast<size_t>(m)) + a;
  const double v = 0.5 * (y[ab] + (sigma * y[ba]));
  y[ab] = v;
  y[ba] = sigma * v;
}

uint32_t blocks(const int64_t items) {
  return static_cast<uint32_t>(math::idivup(items, int64_t{kFourWarps}));
}

uint32_t capped(const int64_t items) {
  const int64_t wanted = math::idivup(items, int64_t{kFourWarps});
  return static_cast<uint32_t>(wanted < 1 ? 1 : (wanted > kMaxBlocks ? kMaxBlocks : wanted));
}

fb_launch_status last() {
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

} // namespace

} // namespace free_breakfast::rdm3_digests::adjoint_combined

using namespace free_breakfast::rdm3_digests::adjoint_combined;

/// The transpose of fb_ci_rdm3_gather, folded, over triangle elements begin to
/// begin + width - 1 of one set of m strings for both spins: r_bar (n² ×
/// width) added onto r_y and l2_bar (n⁴ × width) onto l2_y, m² doubles each
/// in the full layout, each off-diagonal column's adds times sqrt(2); a
/// null bar or target skips its part. The alpha links' launch, then the
/// beta links'. Nothing is zeroed. Returns FB_LAUNCH_INVALID_ARGUMENT,
/// enqueueing nothing, for elements past the triangle's or a bad shape.
extern "C" fb_launch_status
fb_adjoint_combined_fold_gather(const wwr_stream stream, const int32_t n, const int32_t m,
                                const uint64_t *const links, const int32_t per, const int32_t begin,
                                const int32_t width, const double *const r_bar,
                                const double *const l2_bar, double *const r_y, double *const l2_y) {
  if (n < 1 || n > kMaxOrbitals || m < 1 || per < 0 || begin < 0 || width < 0 ||
      int64_t{begin} + width > int64_t{m} * (m + 1) / 2 || links == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (width == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  fold_gather_adjoint_kernel<true>
      <<<capped(int64_t{width} * per), free_breakfast::kFourWarps, 0, on>>>(
          n, m, links, per, begin, width, r_bar, l2_bar, r_y, l2_y);
  if (const fb_launch_status status = last(); status != FB_LAUNCH_SUCCESS) {
    return status;
  }
  fold_gather_adjoint_kernel<false>
      <<<capped(int64_t{width} * per), free_breakfast::kFourWarps, 0, on>>>(
          n, m, links, per, begin, width, r_bar, l2_bar, r_y, l2_y);
  return last();
}

/// The full-layout m × m bar y from the triangle's gradient in place: (y +
/// sigma yᵀ) / 2, sigma the vector's swap parity, +1 or -1. Returns
/// FB_LAUNCH_INVALID_ARGUMENT for an m below 1, a null y or a sigma of
/// neither sign.
extern "C" fb_launch_status fb_adjoint_combined_mirror(const wwr_stream stream, const int32_t m,
                                                       const double sigma, double *const y) {
  if (m < 1 || y == nullptr || (sigma != 1.0 && sigma != -1.0)) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t elements = int64_t{m} * (m + 1) / 2;
  mirror_kernel<<<blocks(elements), free_breakfast::kFourWarps, 0,
                  static_cast<::wwr::wwrStream_t>(stream)>>>(m, sigma, y);
  return last();
}
