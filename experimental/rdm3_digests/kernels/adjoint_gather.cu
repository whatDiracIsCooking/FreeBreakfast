// rdm3's transposed gather over the tile's own links (#4208, section 7.2 of
// the acceleration page): fb_ci_rdm3_gather's rdm3_gather_kernel run
// backwards, one thread a pair (link e of K's own, tile determinant K), K
// fastest, as #3698 made the forward. Where the forward read ket[M] into
// R[tu, K] and bra[J] into L2[pqrs, K], this adds R̄[tu, K] onto r_y[M] and
// L2̄[pqrs, K] onto l2_y[J], so it walks the tile's own links alone, where
// fb_ci_rdm3_gather_adjoint walks every determinant's for every tile. The
// targets of one launch repeat across threads, so every add is an fp64
// atomicAdd: the sum's order follows the schedule, a reordering of a sum
// over at most a few hundred terms an element, roundoff alone (no bitwise
// pursuit). One source for both backends.

#include "block_params.h"
#include "primitives.h"

// wwr_stream and fb_launch_status.
#include "rdm/rdm.h"

#include "runtime_api/wwr_capi_runtime_api.h"

#include <device_guard.h>

#include <runtime.h>

namespace free_breakfast::rdm3_adjoint_gather {

namespace {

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

// The transpose of rdm3_gather_kernel<Alpha> over determinants [begin,
// begin + width): r_bar (n² × width) onto r_y and l2_bar (n⁴ × width) onto
// l2_y, either pair null to skip it. Each thread reads the bars' column k
// where the forward wrote it, so a warp's reads are coalesced.
template <bool Alpha>
__global__ void __launch_bounds__(kFourWarps)
    gather_kernel(const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                  const uint64_t *const alpha_links, const int32_t alpha_per,
                  const uint64_t *const beta_links, const int32_t beta_per, const int32_t begin,
                  const int32_t width, const double *const r_bar, const double *const l2_bar,
                  double *const r_y, double *const l2_y) {
  const int64_t items = static_cast<int64_t>(width) * (Alpha ? alpha_per : beta_per);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const auto at = [n_beta](const uint32_t a, const uint32_t b) {
    return (static_cast<size_t>(a) * static_cast<size_t>(n_beta)) + static_cast<size_t>(b);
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
    const int32_t det = begin + static_cast<int32_t>(k);
    const int32_t ka = det / n_beta;
    const int32_t kb = det % n_beta;
    const uint64_t *const a = alpha_links + (static_cast<size_t>(ka) * alpha_per);
    const uint64_t *const b = beta_links + (static_cast<size_t>(kb) * beta_per);
    const uint64_t l = Alpha ? a[e] : b[e];
    if (!link_inside(l, Alpha ? n_alpha : n_beta, n)) {
      continue;
    }
    const double s = link_sign(l);
    // M, the link's target: (ma, kb) for an alpha link, (ka, mb) for beta.
    const uint32_t ma = Alpha ? link_target(l) : static_cast<uint32_t>(ka);
    const uint32_t mb = Alpha ? static_cast<uint32_t>(kb) : link_target(l);
    // R[tu, K] += s ket[M]: ket_bar[M] += s R̄[tu, K].
    if (do_r) {
      atomicAdd(r_y + at(ma, mb), s * r_bar[(swapped(l) * ld) + k]);
    }
    if (!do_l2) {
      continue;
    }
    // L2[pq rs, K] += s s' bra[J] over M's links (p, q) to J: bra_bar[J]
    // += s s' L2̄[pq rs, K]. M's alpha string's links, then its beta's.
    const double *const col = l2_bar + (pair(l) * ld) + k;
    const uint64_t *const m_alpha = alpha_links + (static_cast<size_t>(ma) * alpha_per);
    for (int32_t f = 0; f < alpha_per; ++f) {
      const uint64_t o = m_alpha[f];
      if (link_inside(o, n_alpha, n)) {
        atomicAdd(l2_y + at(link_target(o), mb), s * link_sign(o) * col[pair(o) * nn * ld]);
      }
    }
    const uint64_t *const m_beta = beta_links + (static_cast<size_t>(mb) * beta_per);
    for (int32_t f = 0; f < beta_per; ++f) {
      const uint64_t o = m_beta[f];
      if (link_inside(o, n_beta, n)) {
        atomicAdd(l2_y + at(ma, link_target(o)), s * link_sign(o) * col[pair(o) * nn * ld]);
      }
    }
  }
}

uint32_t capped(const int64_t items) {
  const int64_t wanted = math::idivup(items, int64_t{kFourWarps});
  return static_cast<uint32_t>(wanted < 1 ? 1 : (wanted > kMaxBlocks ? kMaxBlocks : wanted));
}

fb_launch_status last() {
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

} // namespace

} // namespace free_breakfast::rdm3_adjoint_gather

using namespace free_breakfast::rdm3_adjoint_gather;

// The transposed gather of one tile [begin, begin + width) of the full
// layout: r_bar (n² × width) added onto r_y and l2_bar (n⁴ × width) onto
// l2_y, each n_alpha n_beta doubles; a null bar or target skips its part.
// One vector's bar passes its vector for both targets; between two vectors
// r_y is the ket's bar and l2_y the bra's, in one pass over the links. The
// alpha links' launch, then the beta links'. Nothing is zeroed.
extern "C" fb_launch_status
fb_adjoint_gather(const wwr_stream stream, const int32_t n, const int32_t n_alpha,
                  const int32_t n_beta, const uint64_t *const alpha_links, const int32_t alpha_per,
                  const uint64_t *const beta_links, const int32_t beta_per, const int32_t begin,
                  const int32_t width, const double *const r_bar, const double *const l2_bar,
                  double *const r_y, double *const l2_y) {
  if (n < 1 || n > kMaxOrbitals || n_alpha < 1 || n_beta < 1 || alpha_per < 0 || beta_per < 0 ||
      begin < 0 || width < 0 || int64_t{begin} + width > int64_t{n_alpha} * n_beta ||
      alpha_links == nullptr || beta_links == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (width == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  gather_kernel<true><<<capped(int64_t{width} * alpha_per), free_breakfast::kFourWarps, 0, on>>>(
      n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, begin, width, r_bar, l2_bar,
      r_y, l2_y);
  if (const fb_launch_status status = last(); status != FB_LAUNCH_SUCCESS) {
    return status;
  }
  gather_kernel<false><<<capped(int64_t{width} * beta_per), free_breakfast::kFourWarps, 0, on>>>(
      n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, begin, width, r_bar, l2_bar,
      r_y, l2_y);
  return last();
}
