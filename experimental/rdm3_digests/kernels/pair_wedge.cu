// Lever 2 of the rdm3 acceleration (#4206): the pair wedge. dm3, f3ca and
// f3ac are each a digest L2 X^T whose rows are L2's composite pairs
// (pq, rs), pq = p n + q; swapping the two bra excitations differs only by
// the commutator [E_pq, E_rs] = d_qr E_ps - d_ps E_rq, so a digest over the
// rows (pq) >= (rs) alone, n^2 (n^2 + 1) / 2 of n^4, holds the whole tensor
// given the 2-index object Y[ab, tu] = <E_ab X_tu>: dm2 for dm3, fdm2 for
// the f3s. Four kernels, one source for both backends:
//
// - the pack: the tile's wedge rows of L2 into a packed tile, pq-major
//   (row pq (pq + 1) / 2 + rs) for the wedge's digests, or rs-major (row
//   o(rs) + pq - rs, o(rs) = rs n^2 - rs (rs - 1) / 2) for the three-pair
//   sort's, whose block of first index r takes columns tu < (r + 1) n;
// - dm2 from the packed dm3, every element: sum_t dm3[pq, tt, rs] =
//   N dm2[pq, rs], each term read from the wedge, the swapped ones through
//   the commutator, whose remainder is dm2[pq, rs] itself times
//   [q > p] - [p > q], so dm2[pq, rs] = S / (N - [q > p] + [p > q]);
// - dm1 from the whole dm2, sum_t dm2[pq, tt] = N dm1[pq];
// - the rebuild of the n^6 tensor from its packed wedge and Y:
//   T[ab, cd, tu] = P[(cd, ab), tu] - d_da Y[cb, tu] + d_cb Y[ad, tu] for
//   (ab) < (cd), the wedge's own element otherwise.
//
// One thread an element, nothing atomic, every sum in a fixed order.

#include "block_params.h"
#include "primitives.h"

#include "fb_launch.h"

#include "common.h"
#include "runtime_api/wwr_capi_runtime_api.h"

#include <device_guard.h>

#include <runtime.h>

namespace free_breakfast::rdm3_digests::pair_wedge {

namespace {

constexpr int32_t kMaxOrbitals = 64;

// The wedge's packed row of (x, y), x >= y.
__device__ int64_t wedge(const int64_t x, const int64_t y) {
  return (x * (x + 1) / 2) + y;
}

__global__ void __launch_bounds__(kFourWarps)
    pack_kernel(const int64_t n, const int64_t width, const bool rs_major, const double *const l2,
                double *const packed) {
  const int64_t nn = n * n;
  const int64_t items = nn * nn * width;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t item = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; item < items;
       item += stride) {
    const int64_t row = item / width;
    const int64_t k = item % width;
    const int64_t pq = row / nn;
    const int64_t rs = row % nn;
    if (rs > pq) {
      continue;
    }
    const int64_t to = rs_major ? (rs * nn) - (rs * (rs - 1) / 2) + (pq - rs) : wedge(pq, rs);
    packed[(to * width) + k] = l2[item];
  }
}

__global__ void __launch_bounds__(kFourWarps)
    dm2_kernel(const int64_t n, const int64_t electrons, const double *const dm3,
               double *const dm2) {
  const int64_t nn = n * n;
  const int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (at >= nn * nn) {
    return;
  }
  const int64_t pq = at / nn;
  const int64_t rs = at % nn;
  const int64_t p = pq / n;
  const int64_t q = pq % n;
  double acc = 0.0;
  for (int64_t t = 0; t < n; ++t) {
    const int64_t tt = t * (n + 1);
    acc += dm3[((tt <= pq ? wedge(pq, tt) : wedge(tt, pq)) * nn) + rs];
  }
  const int64_t s = (q > p ? 1 : 0) - (p > q ? 1 : 0);
  dm2[at] = acc / static_cast<double>(electrons - s);
}

__global__ void __launch_bounds__(kFourWarps)
    dm1_kernel(const int64_t n, const int64_t electrons, const double *const dm2,
               double *const dm1) {
  const int64_t nn = n * n;
  const int64_t pq = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (pq >= nn) {
    return;
  }
  double acc = 0.0;
  for (int64_t t = 0; t < n; ++t) {
    acc += dm2[(pq * nn) + (t * (n + 1))];
  }
  dm1[pq] = acc / static_cast<double>(electrons);
}

__global__ void __launch_bounds__(kFourWarps)
    rebuild_kernel(const int64_t n, const double *const packed, const double *const y,
                   double *const full) {
  const int64_t nn = n * n;
  const int64_t items = nn * nn * nn;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; at < items;
       at += stride) {
    const int64_t ab = at / (nn * nn);
    const int64_t cd = (at / nn) % nn;
    const int64_t tu = at % nn;
    if (ab >= cd) {
      full[at] = packed[(wedge(ab, cd) * nn) + tu];
      continue;
    }
    const int64_t a = ab / n;
    const int64_t b = ab % n;
    const int64_t c = cd / n;
    const int64_t d = cd % n;
    double v = packed[(wedge(cd, ab) * nn) + tu];
    if (d == a) {
      v -= y[(((c * n) + b) * nn) + tu];
    }
    if (c == b) {
      v += y[(((a * n) + d) * nn) + tu];
    }
    full[at] = v;
  }
}

uint32_t blocks(const int64_t items) {
  return static_cast<uint32_t>(math::idivup(items, int64_t{kFourWarps}));
}

uint32_t capped(const int64_t items) {
  const int64_t wanted = math::idivup(items, int64_t{kFourWarps});
  return static_cast<uint32_t>(wanted < 1 ? 1 : (wanted > kMaxBlocks ? kMaxBlocks : wanted));
}

} // namespace

} // namespace free_breakfast::rdm3_digests::pair_wedge

/// The wedge rows (pq) >= (rs) of the tile l2, n^4 x width row-major, into
/// packed, n^2 (n^2 + 1) / 2 x width: pq-major, or rs-major with rs_major.
/// Returns FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for an n outside
/// 1 to 64, a width below 1 or a null pointer; else the launch's status.
extern "C" fb_launch_status pair_wedge_pack(const wwr_stream stream, const int32_t n,
                                            const int32_t width, const bool rs_major,
                                            const double *const l2, double *const packed) {
  using namespace free_breakfast::rdm3_digests::pair_wedge;
  if (n < 1 || n > kMaxOrbitals || width < 1 || l2 == nullptr || packed == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t items = int64_t{n} * n * n * n * width;
  pack_kernel<<<capped(items), free_breakfast::kFourWarps, 0,
                static_cast<::wwr::wwrStream_t>(stream)>>>(n, width, rs_major, l2, packed);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

/// dm2, n^4 row-major, overwritten, from the pq-major packed dm3 of
/// electrons electrons, n^2 (n^2 + 1) / 2 x n^2 row-major. Returns
/// FB_LAUNCH_INVALID_ARGUMENT for an n outside 1 to 64, electrons below 2 or a
/// null pointer.
extern "C" fb_launch_status pair_wedge_dm2(const wwr_stream stream, const int32_t n,
                                           const int32_t electrons, const double *const dm3,
                                           double *const dm2) {
  using namespace free_breakfast::rdm3_digests::pair_wedge;
  if (n < 1 || n > kMaxOrbitals || electrons < 2 || dm3 == nullptr || dm2 == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  dm2_kernel<<<blocks(int64_t{n} * n * n * n), free_breakfast::kFourWarps, 0,
               static_cast<::wwr::wwrStream_t>(stream)>>>(n, electrons, dm3, dm2);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

/// dm1, n^2, overwritten, from the whole dm2, n^4, of electrons electrons.
/// Returns FB_LAUNCH_INVALID_ARGUMENT as pair_wedge_dm2 does.
extern "C" fb_launch_status pair_wedge_dm1(const wwr_stream stream, const int32_t n,
                                           const int32_t electrons, const double *const dm2,
                                           double *const dm1) {
  using namespace free_breakfast::rdm3_digests::pair_wedge;
  if (n < 1 || n > kMaxOrbitals || electrons < 2 || dm2 == nullptr || dm1 == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  dm1_kernel<<<blocks(int64_t{n} * n), free_breakfast::kFourWarps, 0,
               static_cast<::wwr::wwrStream_t>(stream)>>>(n, electrons, dm2, dm1);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

/// The n^6 tensor full, row-major, overwritten, from its pq-major packed
/// wedge, n^2 (n^2 + 1) / 2 x n^2, and the commutator's Y, n^4. Returns
/// FB_LAUNCH_INVALID_ARGUMENT for an n outside 1 to 64 or a null pointer.
extern "C" fb_launch_status pair_wedge_rebuild(const wwr_stream stream, const int32_t n,
                                               const double *const packed, const double *const y,
                                               double *const full) {
  using namespace free_breakfast::rdm3_digests::pair_wedge;
  if (n < 1 || n > kMaxOrbitals || packed == nullptr || y == nullptr || full == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t items = int64_t{n} * n * n * n * n * n;
  rebuild_kernel<<<capped(items), free_breakfast::kFourWarps, 0,
                   static_cast<::wwr::wwrStream_t>(stream)>>>(n, packed, y, full);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}
