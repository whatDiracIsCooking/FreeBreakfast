// Lever 1 of the rdm3 acceleration (#4205): rdm3's and trans_rdm3's gather
// of R and L2 over the spin-swap triangle K_a >= K_b alone, and the pack of a
// full-layout vector onto that triangle. One source for both backends.
//
// Over one string set for both spins (N_a = N_b), every spin-summed E_pq
// commutes with the swap of the two strings, so for vectors of one definite
// swap parity the mirror (b, a) of a determinant K = (a, b) has R and L2
// equal to K's up to the parity, which their product squares away: a sum
// over every K is the triangle's with weight 2 off the diagonal. Each
// off-diagonal column of R and L2 is scaled by sqrt(2), so every digest of
// two of them carries the 2, as ci/kernels/rdm/rdm.cu's symmetric gather of
// D does; a gemv against a vector takes the vector packed with its own
// sqrt(2) (fb_rdm3_fold_pack).
//
// The gather is fb_ci_rdm3_gather's (ci/kernels/rdm/rdm.cu), term for term,
// with column k of the tile triangle element begin + k (ci_symmetric.h's
// order) instead of determinant begin + k: one thread a link of K's own of
// one spin and K, the alpha launch before the beta one, so every element is
// summed in a fixed order and nothing is atomic. The vectors it reads stay
// full-layout, so a link to a determinant below the triangle reads it as
// stored.

#include "block_params.h"
#include "primitives.h"

#include "ci_symmetric.h"
#include "fb_launch.h"

#include "common.h"
#include "runtime_api/wwr_capi_runtime_api.h"

#include <device_guard.h>

#include <runtime.h>

namespace free_breakfast::rdm3_digests::spin_fold {

namespace {

using free_breakfast::ci::device::kSqrt2;
using free_breakfast::ci::device::triangle_strings;

constexpr int32_t kMaxOrbitals = 64;

// A link word's target, sign and orbitals (ci/kernels/sigma/sigma.h's
// layout, as rdm.cu reads it).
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

__global__ void __launch_bounds__(kFourWarps) zero_kernel(const int64_t count, double *const x) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; at < count;
       at += stride) {
    x[at] = 0.0;
  }
}

// What one link of K's own of one spin adds to R and L2 over triangle
// elements [begin, begin + width), each off-diagonal term scaled by sqrt(2):
// rdm3_gather_kernel's sums over one set of m strings for both spins.
template <bool Alpha>
__global__ void __launch_bounds__(kFourWarps)
    fold_gather_kernel(const int32_t n, const int32_t m, const uint64_t *const links,
                       const int32_t per, const int32_t begin, const int32_t width,
                       const double *const bra, const double *const ket, double *const r,
                       double *const l2) {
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
  for (int64_t item = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; item < items;
       item += stride) {
    const int64_t k = item % width;
    const auto e = static_cast<int32_t>(item / width);
    int32_t ka = 0;
    int32_t kb = 0;
    triangle_strings(begin + static_cast<int32_t>(k), ka, kb);
    const double scale = ka != kb ? kSqrt2 : 1.0;
    const uint64_t *const a = links + (static_cast<size_t>(ka) * per);
    const uint64_t *const b = links + (static_cast<size_t>(kb) * per);
    double *const r_col = r + k;
    double *const l2_col = l2 + k;
    if constexpr (Alpha) {
      const uint64_t l = a[e];
      if (!link_inside(l, m, n)) {
        continue;
      }
      r_col[swapped(l) * ld] += scale * (link_sign(l) * ket[at(link_target(l), kb)]);
      const int64_t rs = pair(l);
      const uint32_t ma = link_target(l);
      const uint64_t *const mid = links + (static_cast<size_t>(ma) * per);
      for (int32_t f = 0; f < per; ++f) {
        const uint64_t o = mid[f];
        if (link_inside(o, m, n)) {
          l2_col[((pair(o) * nn) + rs) * ld] +=
              scale * (link_sign(l) * link_sign(o) * bra[at(link_target(o), kb)]);
        }
      }
      for (int32_t f = 0; f < per; ++f) {
        const uint64_t o = b[f];
        if (link_inside(o, m, n)) {
          l2_col[((pair(o) * nn) + rs) * ld] +=
              scale * (link_sign(l) * link_sign(o) * bra[at(ma, link_target(o))]);
        }
      }
    } else {
      const uint64_t l = b[e];
      if (!link_inside(l, m, n)) {
        continue;
      }
      r_col[swapped(l) * ld] += scale * (link_sign(l) * ket[at(ka, link_target(l))]);
      const int64_t rs = pair(l);
      const uint32_t mb = link_target(l);
      for (int32_t f = 0; f < per; ++f) {
        const uint64_t o = a[f];
        if (link_inside(o, m, n)) {
          l2_col[((pair(o) * nn) + rs) * ld] +=
              scale * (link_sign(l) * link_sign(o) * bra[at(link_target(o), mb)]);
        }
      }
      const uint64_t *const mid = links + (static_cast<size_t>(mb) * per);
      for (int32_t f = 0; f < per; ++f) {
        const uint64_t o = mid[f];
        if (link_inside(o, m, n)) {
          l2_col[((pair(o) * nn) + rs) * ld] +=
              scale * (link_sign(l) * link_sign(o) * bra[at(ka, link_target(o))]);
        }
      }
    }
  }
}

// packed[a (a + 1) / 2 + b] = c[a m + b], times sqrt(2) for a > b.
__global__ void __launch_bounds__(kFourWarps)
    fold_pack_kernel(const int32_t m, const double *const c, double *const packed) {
  const int64_t element = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (element >= static_cast<int64_t>(m) * (m + 1) / 2) {
    return;
  }
  int32_t a = 0;
  int32_t b = 0;
  triangle_strings(static_cast<int32_t>(element), a, b);
  const double scale = a != b ? kSqrt2 : 1.0;
  packed[element] = scale * c[(static_cast<size_t>(a) * static_cast<size_t>(m)) + b];
}

uint32_t blocks(const int64_t items) {
  return static_cast<uint32_t>(math::idivup(items, int64_t{kFourWarps}));
}

uint32_t capped(const int64_t items) {
  const int64_t wanted = math::idivup(items, int64_t{kFourWarps});
  return static_cast<uint32_t>(wanted < 1 ? 1 : (wanted > kMaxBlocks ? kMaxBlocks : wanted));
}

} // namespace

} // namespace free_breakfast::rdm3_digests::spin_fold

/// R and L2 of triangle elements begin to begin + width - 1 between the
/// full-layout vectors bra and ket over one set of m strings for both spins,
/// each off-diagonal column scaled by sqrt(2): r is n^2 x width and l2 n^4 x
/// width, row-major, both overwritten. links holds m per words. Returns
/// FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for arguments
/// fb_ci_rdm3_gather would refuse or elements past the triangle's; else the
/// last launch's status.
extern "C" fb_launch_status fb_rdm3_fold_gather(const wwr_stream stream, const int32_t n,
                                                const int32_t m, const uint64_t *const links,
                                                const int32_t per, const int32_t begin,
                                                const int32_t width, const double *const bra,
                                                const double *const ket, double *const r,
                                                double *const l2) {
  using namespace free_breakfast::rdm3_digests::spin_fold;
  if (n < 1 || n > kMaxOrbitals || m < 1 || per < 0 || begin < 0 || width < 0 ||
      int64_t{begin} + width > int64_t{m} * (m + 1) / 2 || links == nullptr || bra == nullptr ||
      ket == nullptr || r == nullptr || l2 == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (width == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  const int64_t nn = int64_t{n} * n;
  const int64_t r_len = nn * width;
  const int64_t l2_len = nn * nn * width;
  zero_kernel<<<capped(r_len), free_breakfast::kFourWarps, 0, on>>>(r_len, r);
  zero_kernel<<<capped(l2_len), free_breakfast::kFourWarps, 0, on>>>(l2_len, l2);
  fold_gather_kernel<true><<<capped(int64_t{width} * per), free_breakfast::kFourWarps, 0, on>>>(
      n, m, links, per, begin, width, bra, ket, r, l2);
  fold_gather_kernel<false><<<capped(int64_t{width} * per), free_breakfast::kFourWarps, 0, on>>>(
      n, m, links, per, begin, width, bra, ket, r, l2);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

/// The full-layout m x m vector c packed onto its triangle, m (m + 1) / 2
/// doubles into packed, each off-diagonal element times sqrt(2). Returns
/// FB_LAUNCH_INVALID_ARGUMENT for an m below 1 or a null pointer.
extern "C" fb_launch_status fb_rdm3_fold_pack(const wwr_stream stream, const int32_t m,
                                              const double *const c, double *const packed) {
  using namespace free_breakfast::rdm3_digests::spin_fold;
  if (m < 1 || c == nullptr || packed == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t elements = int64_t{m} * (m + 1) / 2;
  fold_pack_kernel<<<blocks(elements), free_breakfast::kFourWarps, 0,
                     static_cast<::wwr::wwrStream_t>(stream)>>>(m, c, packed);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}
