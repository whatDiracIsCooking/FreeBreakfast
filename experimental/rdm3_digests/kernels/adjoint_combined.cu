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
//
// Lever 2, the pair wedge (#4408): the forward digests run over L2's
// wedge rows (pq) >= (rs) alone (pair_wedge.cu's pair_wedge_pack), and each
// n^6 tensor T is pair_wedge_rebuild(P, Y) of its packed wedge P and the
// commutator's Y, dm3's Y being pair_wedge_dm2(P). Their transposes here,
// each a gather, one thread an output element, nothing atomic: the
// rebuild's onto P-bar and Y-bar, the dm2 trace's onto P-bar, and the
// pack's, the packed tile's bar added onto its rows of the full L2-bar.
//
// Lever 3, Phi and the one-hop gathers (#4409): the transposes of
// fused.cu's forwards and of fb-ci's gather of D, standalone, each checked
// against its forward by the dot product. D[pq, J] = sum over J's links
// (p, q, M, s) of s c[M]; Phi[J, pq] = D[pq, J] and Phi+[(xy), J] = D[xy,
// J] + [x > y] D[yx, J]; Phi~ = Phi+ (wu|xy) over the pairs (two gemms
// back, onto Phi+-bar and the pairs' bar, and the pairs' transpose onto
// the integrals' bar); B = [R | W_ca | W_ac] and L2 by one hop from c, Phi~
// and Phi. A string's links are symmetric (a link (p, q, M, s) of J has
// its reverse (q, p, J, s) in M's list), so D's transpose is a gather over
// M's own links, one thread a determinant; the one-hop gathers' transposes
// add onto a link's target, which links of other determinants share, by
// fp64 atomics.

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

// The wedge's packed row of (x, y), x >= y.
__device__ int64_t wedge(const int64_t x, const int64_t y) {
  return (x * (x + 1) / 2) + y;
}

// The transpose of pair_wedge.cu's rebuild_kernel onto the packed wedge:
// P-bar[(x, y), tu] = T-bar[x, y, tu] + [x > y] T-bar[y, x, tu], every
// element written.
__global__ void __launch_bounds__(kFourWarps)
    rebuild_adjoint_packed_kernel(const int64_t n, const double *const full_bar,
                                  double *const packed_bar) {
  const int64_t nn = n * n;
  const int64_t items = nn * nn * nn;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; at < items;
       at += stride) {
    const int64_t x = at / (nn * nn);
    const int64_t y = (at / nn) % nn;
    const int64_t tu = at % nn;
    if (y > x) {
      continue;
    }
    double v = full_bar[at];
    if (x > y) {
      v += full_bar[(((y * nn) + x) * nn) + tu];
    }
    packed_bar[(wedge(x, y) * nn) + tu] = v;
  }
}

// The transpose of rebuild_kernel onto Y: for (ab) < (cd), T[ab, cd, tu]
// took -Y[cb, tu] when d = a and +Y[ad, tu] when c = b, so Y-bar[ij, tu] =
// -sum_a [(a j) < (i a)] T-bar[(a j), (i a), tu]
// + sum_c [(i c) < (c j)] T-bar[(i c), (c j), tu], every element written.
__global__ void __launch_bounds__(kFourWarps)
    rebuild_adjoint_y_kernel(const int64_t n, const double *const full_bar, double *const y_bar) {
  const int64_t nn = n * n;
  const int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (at >= nn * nn) {
    return;
  }
  const int64_t i = at / (nn * n);
  const int64_t j = (at / nn) % n;
  const int64_t tu = at % nn;
  double v = 0.0;
  for (int64_t a = 0; a < n; ++a) {
    const int64_t ab = (a * n) + j;
    const int64_t cd = (i * n) + a;
    if (ab < cd) {
      v -= full_bar[(((ab * nn) + cd) * nn) + tu];
    }
  }
  for (int64_t c = 0; c < n; ++c) {
    const int64_t ab = (i * n) + c;
    const int64_t cd = (c * n) + j;
    if (ab < cd) {
      v += full_bar[(((ab * nn) + cd) * nn) + tu];
    }
  }
  y_bar[at] = v;
}

// The transpose of pair_wedge.cu's dm2_kernel, added onto the packed dm3's
// bar: dm2[pq, rs] summed P[(pq, tt) in the wedge's order, rs] over t and
// divided by N - [q > p] + [p > q], so row (x, y) takes dm2-bar[x, rs] when
// y is a diagonal pair and dm2-bar[y, rs] when x is one and x > y.
__global__ void __launch_bounds__(kFourWarps)
    dm2_adjoint_kernel(const int64_t n, const int64_t electrons, const double *const dm2_bar,
                       double *const packed_bar) {
  const int64_t nn = n * n;
  const int64_t items = nn * nn * nn;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const auto diagonal = [n](const int64_t pq) { return pq / n == pq % n; };
  const auto scale = [n, electrons](const int64_t pq) {
    const int64_t p = pq / n;
    const int64_t q = pq % n;
    const int64_t s = (q > p ? 1 : 0) - (p > q ? 1 : 0);
    return 1.0 / static_cast<double>(electrons - s);
  };
  for (int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; at < items;
       at += stride) {
    const int64_t x = at / (nn * nn);
    const int64_t y = (at / nn) % nn;
    const int64_t rs = at % nn;
    if (y > x) {
      continue;
    }
    double v = 0.0;
    if (diagonal(y)) {
      v += dm2_bar[(x * nn) + rs] * scale(x);
    }
    if (x > y && diagonal(x)) {
      v += dm2_bar[(y * nn) + rs] * scale(y);
    }
    packed_bar[(wedge(x, y) * nn) + rs] += v;
  }
}

// The transpose of pair_wedge.cu's pq-major pack_kernel: the packed tile's
// bar (n^2 (n^2 + 1) / 2 x width) added onto its rows of l2_bar (n^4 x
// width).
__global__ void __launch_bounds__(kFourWarps)
    unpack_add_kernel(const int64_t n, const int64_t width, const double *const packed_bar,
                      double *const l2_bar) {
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
    l2_bar[item] += packed_bar[(wedge(pq, rs) * width) + k];
  }
}

// The triangle index of the pair (w, u), either order.
__device__ int64_t tri(const int64_t w, const int64_t u) {
  return w >= u ? ((w * (w + 1)) / 2) + u : ((u * (u + 1)) / 2) + w;
}

// The transpose of fb-ci's rdm_gather_d_kernel<false> over every
// determinant: c-bar[M] = sum over M's links (p', q', J, s) of s D-bar[q'
// p', J], D-bar column-major n_det x n^2, added onto c-bar. One thread a
// determinant.
__global__ void __launch_bounds__(kFourWarps)
    gather_d_adjoint_kernel(const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                            const uint64_t *const alpha_links, const int32_t alpha_per,
                            const uint64_t *const beta_links, const int32_t beta_per,
                            const double *const d_bar, double *const c_bar) {
  const int64_t n_det = static_cast<int64_t>(n_alpha) * n_beta;
  const int64_t m = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (m >= n_det) {
    return;
  }
  const int64_t ma = m / n_beta;
  const int64_t mb = m % n_beta;
  // The forward's column of the reverse link: (q', p') of M's link.
  const auto column = [n](const uint64_t word) {
    return (static_cast<int64_t>(link_q(word)) * n) + link_p(word);
  };
  double v = 0.0;
  const uint64_t *const a = alpha_links + (ma * alpha_per);
  for (int32_t e = 0; e < alpha_per; ++e) {
    const uint64_t l = a[e];
    if (link_inside(l, n_alpha, n)) {
      const int64_t j = (static_cast<int64_t>(link_target(l)) * n_beta) + mb;
      v += link_sign(l) * d_bar[(column(l) * n_det) + j];
    }
  }
  const uint64_t *const b = beta_links + (mb * beta_per);
  for (int32_t e = 0; e < beta_per; ++e) {
    const uint64_t l = b[e];
    if (link_inside(l, n_beta, n)) {
      const int64_t j = (ma * n_beta) + link_target(l);
      v += link_sign(l) * d_bar[(column(l) * n_det) + j];
    }
  }
  c_bar[m] += v;
}

// The transpose of fused.cu's phi_kernel: D-bar[pq, J] = Phi-bar[J, pq] +
// Phi+-bar[(pq as a pair), J], both orders of an off-diagonal pair reading
// the one Phi+ element. One thread an element, J fastest, every element
// written.
__global__ void __launch_bounds__(kFourWarps)
    phi_adjoint_kernel(const int64_t n, const int64_t n_det, const double *const phi_bar,
                       const double *const phi_plus_bar, double *const d_bar) {
  const int64_t nn = n * n;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; at < nn * n_det;
       at += stride) {
    const int64_t pq = at / n_det;
    const int64_t j = at % n_det;
    d_bar[at] = phi_bar[(j * nn) + pq] +
                (phi_plus_bar != nullptr ? phi_plus_bar[(tri(pq / n, pq % n) * n_det) + j] : 0.0);
  }
}

// The transpose of fused.cu's eri_pairs_kernel: eri-bar[w, u, x, y] =
// pairs-bar[(wu), (xy)] for w >= u and x >= y, added onto eri-bar; the
// forward reads no other element. One thread an element of eri.
__global__ void __launch_bounds__(kFourWarps)
    eri_pairs_adjoint_kernel(const int64_t n, const double *const pairs_bar,
                             double *const eri_bar) {
  const int64_t nn = n * n;
  const int64_t t_pairs = (n * (n + 1)) / 2;
  const int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (at >= nn * nn) {
    return;
  }
  const int64_t w = at / (nn * n);
  const int64_t u = (at / nn) % n;
  const int64_t x = (at / n) % n;
  const int64_t y = at % n;
  if (w >= u && x >= y) {
    eri_bar[at] += pairs_bar[(tri(w, u) * t_pairs) + tri(x, y)];
  }
}

// The strings (ka, kb) of column element e over n_beta beta strings, and
// the column's weight: determinant e, or under the fold the triangle
// element e (n_alpha = n_beta), off the diagonal times sqrt(2), as
// combined.cu's columns.
__device__ double column_strings(const bool fold, const int32_t n_beta, const int64_t e,
                                 int64_t &ka, int64_t &kb) {
  if (fold) {
    int32_t a = 0;
    int32_t b = 0;
    triangle_strings(static_cast<int32_t>(e), a, b);
    ka = a;
    kb = b;
    return a != b ? kSqrt2 : 1.0;
  }
  ka = e / n_beta;
  kb = e % n_beta;
  return 1.0;
}

// combined.cu's rs-major wedge row of (pq, rs), pq >= rs, over nn pairs.
__device__ int64_t rs_major(const int64_t nn, const int64_t pq, const int64_t rs) {
  return (rs * nn) - ((rs * (rs - 1)) / 2) + (pq - rs);
}

// The transpose of fused.cu's gather_b_kernel over determinants [begin,
// begin + width): one thread a pair (link e of K's own, K), K fastest, the
// alpha links' launch then the beta links'. A link (p, q, J, s) took s
// c[J] into R[qp], s Phi~[J, (u p)] into W_ca[q, u] and s Phi~[J, (t q)]
// into W_ac[t, p], so it adds s B-bar[K, R qp] onto c-bar[J] and its 2 n
// terms onto Phi~-bar's row J, by atomics. B-bar is width x 3 n^2
// row-major, Phi~-bar n_det x T row-major. With fold, column k is the
// triangle element begin + k and its adds take its weight, as
// combined.cu's gather_b_kernel scales its row; without with_w, B-bar is
// R-bar alone, width x n^2, and Phi~-bar is not touched (trans_rdm3's B).
template <bool Alpha>
__global__ void __launch_bounds__(kFourWarps)
    gather_b_adjoint_kernel(const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                            const uint64_t *const alpha_links, const int32_t alpha_per,
                            const uint64_t *const beta_links, const int32_t beta_per,
                            const int32_t begin, const int32_t width, const bool fold,
                            const bool with_w, const double *const b_bar, double *const c_bar,
                            double *const phi_tilde_bar) {
  const int32_t per = Alpha ? alpha_per : beta_per;
  const int64_t items = static_cast<int64_t>(width) * per;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t nn = static_cast<int64_t>(n) * n;
  const int64_t t_pairs = (static_cast<int64_t>(n) * (n + 1)) / 2;
  for (int64_t item = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; item < items;
       item += stride) {
    const int64_t k = item % width;
    const auto e = static_cast<int32_t>(item / width);
    int64_t ka = 0;
    int64_t kb = 0;
    const double scale = column_strings(fold, n_beta, begin + k, ka, kb);
    const uint64_t l = Alpha ? alpha_links[(ka * alpha_per) + e] : beta_links[(kb * beta_per) + e];
    if (!link_inside(l, Alpha ? n_alpha : n_beta, n)) {
      continue;
    }
    const int64_t j = Alpha ? (static_cast<int64_t>(link_target(l)) * n_beta) + kb
                            : (ka * n_beta) + link_target(l);
    const double s = scale * link_sign(l);
    const int64_t p = link_p(l);
    const int64_t q = link_q(l);
    const double *const row = b_bar + (k * (with_w ? 3 : 1) * nn);
    atomicAdd(c_bar + j, s * row[(q * n) + p]);
    if (!with_w) {
      continue;
    }
    double *const tilde = phi_tilde_bar + (j * t_pairs);
    for (int64_t i = 0; i < n; ++i) {
      atomicAdd(tilde + tri(i, p), s * row[nn + (q * n) + i]);
      atomicAdd(tilde + tri(i, q), s * row[(2 * nn) + (i * n) + p]);
    }
  }
}

// The transpose of fused.cu's gather_l2_kernel over determinants [begin,
// begin + width): L2[k, rs, pq] took s Phi[J, pq] from K's link of pair rs
// of each spin, so each link (p, q, J, s) of K adds s L2-bar[k, (p q), ·]
// onto Phi-bar's row J. One thread an element of that row, (K, link) the
// outer index and pq fastest, so a warp reads a contiguous run of L2-bar
// and adds into one of Phi-bar; the alpha links' launch, then the beta
// links'. With fold, column k is the triangle element begin + k and its
// adds take its weight; with wedge, L2-bar holds the rs-major wedge rows
// (pq) >= (rs) alone, width x n^2 (n^2 + 1) / 2, as combined.cu's
// gather_l2_kernel writes them.
template <bool Alpha>
__global__ void __launch_bounds__(kFourWarps)
    gather_l2_adjoint_kernel(const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                             const uint64_t *const alpha_links, const int32_t alpha_per,
                             const uint64_t *const beta_links, const int32_t beta_per,
                             const int32_t begin, const int32_t width, const bool fold,
                             const bool wedge, const double *const l2_bar, double *const phi_bar) {
  const int32_t per = Alpha ? alpha_per : beta_per;
  const int64_t nn = static_cast<int64_t>(n) * n;
  const int64_t items = static_cast<int64_t>(width) * per * nn;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; at < items;
       at += stride) {
    const int64_t pq = at % nn;
    const int64_t link = at / nn;
    const int64_t k = link / per;
    const auto e = static_cast<int32_t>(link % per);
    int64_t ka = 0;
    int64_t kb = 0;
    const double scale = column_strings(fold, n_beta, begin + k, ka, kb);
    const uint64_t l = Alpha ? alpha_links[(ka * alpha_per) + e] : beta_links[(kb * beta_per) + e];
    if (!link_inside(l, Alpha ? n_alpha : n_beta, n)) {
      continue;
    }
    const int64_t rs = (static_cast<int64_t>(link_p(l)) * n) + link_q(l);
    if (wedge && pq < rs) {
      continue;
    }
    const int64_t j = Alpha ? (static_cast<int64_t>(link_target(l)) * n_beta) + kb
                            : (ka * n_beta) + link_target(l);
    const int64_t row_len = wedge ? (nn * (nn + 1)) / 2 : nn * nn;
    const int64_t row = wedge ? rs_major(nn, pq, rs) : (rs * nn) + pq;
    atomicAdd(phi_bar + (j * nn) + pq, scale * link_sign(l) * l2_bar[(k * row_len) + row]);
  }
}

// The transpose of combined.cu's scatter_kernel for one or three blocks:
// Out-bar (column-major blocks n^2 x columns) from the tensors' bars, every
// element written. Without the wedge the bars are n^6 row-major and column
// rs n^2 + pq; with it pq-major packed, n^2 (n^2 + 1) / 2 x n^2, and the
// column the rs-major wedge row of (pq, rs), pq >= rs.
__global__ void __launch_bounds__(kFourWarps)
    scatter_adjoint_kernel(const int64_t n, const int32_t blocks, const bool wedge,
                           const double *const x0, const double *const x1, const double *const x2,
                           double *const out_bar) {
  const int64_t nn = n * n;
  const int64_t n6 = nn * nn * nn;
  const int64_t ld = blocks * nn;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; at < n6;
       at += stride) {
    const int64_t pq = at / (nn * nn);
    const int64_t rs = (at / nn) % nn;
    const int64_t tu = at % nn;
    if (wedge && pq < rs) {
      continue;
    }
    const int64_t column = wedge ? rs_major(nn, pq, rs) : (rs * nn) + pq;
    const int64_t from = wedge ? (((pq * (pq + 1)) / 2 + rs) * nn) + tu : at;
    double *const to = out_bar + (column * ld) + tu;
    to[0] = x0[from];
    if (blocks == 3) {
      to[nn] = x1[from];
      to[2 * nn] = x2[from];
    }
  }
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

/// The transpose of pair_wedge_rebuild: from the n^6 tensor's bar full_bar,
/// the packed wedge's bar into packed_bar, n^2 (n^2 + 1) / 2 x n^2, and Y's
/// into y_bar, n^4, both overwritten. Returns FB_LAUNCH_INVALID_ARGUMENT for
/// an n outside 1 to 64 or a null pointer.
extern "C" fb_launch_status fb_adjoint_combined_rebuild_adjoint(const wwr_stream stream,
                                                                const int32_t n,
                                                                const double *const full_bar,
                                                                double *const packed_bar,
                                                                double *const y_bar) {
  if (n < 1 || n > kMaxOrbitals || full_bar == nullptr || packed_bar == nullptr ||
      y_bar == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  const int64_t n4 = int64_t{n} * n * n * n;
  rebuild_adjoint_packed_kernel<<<capped(n4 * n * n), free_breakfast::kFourWarps, 0, on>>>(
      n, full_bar, packed_bar);
  if (const fb_launch_status status = last(); status != FB_LAUNCH_SUCCESS) {
    return status;
  }
  rebuild_adjoint_y_kernel<<<blocks(n4), free_breakfast::kFourWarps, 0, on>>>(n, full_bar, y_bar);
  return last();
}

/// The transpose of pair_wedge_dm2 over electrons electrons: dm2_bar, n^4,
/// added onto the packed dm3's bar packed_bar. Returns
/// FB_LAUNCH_INVALID_ARGUMENT for an n outside 1 to 64, electrons below 2 or
/// a null pointer.
extern "C" fb_launch_status
fb_adjoint_combined_dm2_adjoint(const wwr_stream stream, const int32_t n, const int32_t electrons,
                                const double *const dm2_bar, double *const packed_bar) {
  if (n < 1 || n > kMaxOrbitals || electrons < 2 || dm2_bar == nullptr || packed_bar == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t items = int64_t{n} * n * n * n * n * n;
  dm2_adjoint_kernel<<<capped(items), free_breakfast::kFourWarps, 0,
                       static_cast<::wwr::wwrStream_t>(stream)>>>(n, electrons, dm2_bar,
                                                                  packed_bar);
  return last();
}

/// The transpose of pair_wedge_pack, pq-major: packed_bar, n^2 (n^2 + 1) / 2
/// x width, added onto its rows of l2_bar, n^4 x width. Returns
/// FB_LAUNCH_INVALID_ARGUMENT for an n outside 1 to 64, a width below 1 or a
/// null pointer.
extern "C" fb_launch_status fb_adjoint_combined_unpack_add(const wwr_stream stream, const int32_t n,
                                                           const int32_t width,
                                                           const double *const packed_bar,
                                                           double *const l2_bar) {
  if (n < 1 || n > kMaxOrbitals || width < 1 || packed_bar == nullptr || l2_bar == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t items = int64_t{n} * n * n * n * width;
  unpack_add_kernel<<<capped(items), free_breakfast::kFourWarps, 0,
                      static_cast<::wwr::wwrStream_t>(stream)>>>(n, width, packed_bar, l2_bar);
  return last();
}

/// The transpose of fb_ci_rdm_gather_d over every determinant of the full
/// layout (symmetric false): d_bar, column-major n_det x n^2, added onto
/// c_bar, n_alpha n_beta. Relies on each set's links being symmetric.
/// Returns FB_LAUNCH_INVALID_ARGUMENT for a bad shape or a null pointer.
extern "C" fb_launch_status fb_adjoint_combined_gather_d_adjoint(
    const wwr_stream stream, const int32_t n, const int32_t n_alpha, const int32_t n_beta,
    const uint64_t *const alpha_links, const int32_t alpha_per, const uint64_t *const beta_links,
    const int32_t beta_per, const double *const d_bar, double *const c_bar) {
  if (n < 1 || n > kMaxOrbitals || n_alpha < 1 || n_beta < 1 || alpha_per < 0 || beta_per < 0 ||
      alpha_links == nullptr || beta_links == nullptr || d_bar == nullptr || c_bar == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  gather_d_adjoint_kernel<<<blocks(int64_t{n_alpha} * n_beta), free_breakfast::kFourWarps, 0,
                            static_cast<::wwr::wwrStream_t>(stream)>>>(
      n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, d_bar, c_bar);
  return last();
}

/// The transpose of fb_fused_phi: d_bar, column-major n_det x n^2,
/// overwritten from phi_bar (n_det x n^2 row-major) and phi_plus_bar
/// (column-major n_det x T), a null phi_plus_bar a zero one (trans_rdm3's
/// adjoint, which reads no Phi+). Returns FB_LAUNCH_INVALID_ARGUMENT for an
/// n outside 1 to 64, an n_det below 1 or a null phi_bar or d_bar.
extern "C" fb_launch_status fb_adjoint_combined_phi_adjoint(const wwr_stream stream,
                                                            const int32_t n, const int32_t n_det,
                                                            const double *const phi_bar,
                                                            const double *const phi_plus_bar,
                                                            double *const d_bar) {
  if (n < 1 || n > kMaxOrbitals || n_det < 1 || phi_bar == nullptr || d_bar == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t items = int64_t{n} * n * n_det;
  phi_adjoint_kernel<<<capped(items), free_breakfast::kFourWarps, 0,
                       static_cast<::wwr::wwrStream_t>(stream)>>>(n, n_det, phi_bar, phi_plus_bar,
                                                                  d_bar);
  return last();
}

/// The transpose of fb_fused_eri_pairs: pairs_bar, T x T, added onto the
/// stored elements w >= u, x >= y of eri_bar, n^4. Returns FB_LAUNCH_INVALID_ARGUMENT for an n outside 1
/// to 64 or a null pointer.
extern "C" fb_launch_status fb_adjoint_combined_eri_pairs_adjoint(const wwr_stream stream,
                                                                  const int32_t n,
                                                                  const double *const pairs_bar,
                                                                  double *const eri_bar) {
  if (n < 1 || n > kMaxOrbitals || pairs_bar == nullptr || eri_bar == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  eri_pairs_adjoint_kernel<<<blocks(int64_t{n} * n * n * n), free_breakfast::kFourWarps, 0,
                             static_cast<::wwr::wwrStream_t>(stream)>>>(n, pairs_bar, eri_bar);
  return last();
}

/// The transpose of fb_fused_gather_b over determinants [begin, begin +
/// width), or with fold of combined_gather_b over triangle elements (n_alpha
/// = n_beta): b_bar (width x 3 n^2, or without with_w width x n^2, R-bar
/// alone) added onto c_bar (n_det) and, with with_w, phi_tilde_bar (n_det x
/// T row-major) by atomics. Nothing is zeroed. Returns
/// FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for a bad shape or a
/// null pointer.
extern "C" fb_launch_status fb_adjoint_combined_gather_b_adjoint(
    const wwr_stream stream, const int32_t n, const int32_t n_alpha, const int32_t n_beta,
    const uint64_t *const alpha_links, const int32_t alpha_per, const uint64_t *const beta_links,
    const int32_t beta_per, const int32_t begin, const int32_t width, const bool fold,
    const bool with_w, const double *const b_bar, double *const c_bar,
    double *const phi_tilde_bar) {
  const int64_t columns = fold ? (int64_t{n_alpha} * (n_alpha + 1)) / 2 : int64_t{n_alpha} * n_beta;
  if (n < 1 || n > kMaxOrbitals || n_alpha < 1 || n_beta < 1 || (fold && n_alpha != n_beta) ||
      alpha_per < 0 || beta_per < 0 || begin < 0 || width < 0 || int64_t{begin} + width > columns ||
      alpha_links == nullptr || beta_links == nullptr || b_bar == nullptr || c_bar == nullptr ||
      (with_w && phi_tilde_bar == nullptr)) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (width == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  gather_b_adjoint_kernel<true>
      <<<capped(int64_t{width} * alpha_per), free_breakfast::kFourWarps, 0, on>>>(
          n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, begin, width, fold,
          with_w, b_bar, c_bar, phi_tilde_bar);
  if (const fb_launch_status status = last(); status != FB_LAUNCH_SUCCESS) {
    return status;
  }
  gather_b_adjoint_kernel<false>
      <<<capped(int64_t{width} * beta_per), free_breakfast::kFourWarps, 0, on>>>(
          n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, begin, width, fold,
          with_w, b_bar, c_bar, phi_tilde_bar);
  return last();
}

/// The transpose of fb_fused_gather_l2 over determinants [begin, begin +
/// width), or of combined_gather_l2 with fold over triangle elements
/// (n_alpha = n_beta) and with wedge over its rs-major wedge rows: l2_bar
/// (width x n^4 row-major (k, rs, pq), or width x n^2 (n^2 + 1) / 2 under
/// the wedge) added onto phi_bar (n_det x n^2 row-major) by atomics. Nothing is zeroed. Returns
/// FB_LAUNCH_INVALID_ARGUMENT, enqueueing nothing, for a bad shape or a
/// null pointer.
extern "C" fb_launch_status fb_adjoint_combined_gather_l2_adjoint(
    const wwr_stream stream, const int32_t n, const int32_t n_alpha, const int32_t n_beta,
    const uint64_t *const alpha_links, const int32_t alpha_per, const uint64_t *const beta_links,
    const int32_t beta_per, const int32_t begin, const int32_t width, const bool fold,
    const bool wedge, const double *const l2_bar, double *const phi_bar) {
  const int64_t columns = fold ? (int64_t{n_alpha} * (n_alpha + 1)) / 2 : int64_t{n_alpha} * n_beta;
  if (n < 1 || n > kMaxOrbitals || n_alpha < 1 || n_beta < 1 || (fold && n_alpha != n_beta) ||
      alpha_per < 0 || beta_per < 0 || begin < 0 || width < 0 || int64_t{begin} + width > columns ||
      alpha_links == nullptr || beta_links == nullptr || l2_bar == nullptr || phi_bar == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (width == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  const int64_t nn = int64_t{n} * n;
  gather_l2_adjoint_kernel<true>
      <<<capped(int64_t{width} * alpha_per * nn), free_breakfast::kFourWarps, 0, on>>>(
          n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, begin, width, fold,
          wedge, l2_bar, phi_bar);
  if (const fb_launch_status status = last(); status != FB_LAUNCH_SUCCESS) {
    return status;
  }
  gather_l2_adjoint_kernel<false>
      <<<capped(int64_t{width} * beta_per * nn), free_breakfast::kFourWarps, 0, on>>>(
          n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, begin, width, fold,
          wedge, l2_bar, phi_bar);
  return last();
}

/// The transpose of combined_scatter for blocks (1 or 3) blocks: out_bar,
/// column-major blocks n^2 x (n^4, or under the wedge n^2 (n^2 + 1) / 2),
/// overwritten from the tensors' bars x0, x1, x2 (n^6 row-major, or
/// pq-major packed under the wedge), x1 and x2 unread for one block.
/// Returns FB_LAUNCH_INVALID_ARGUMENT for an n outside 1 to 64, another
/// block count or a null pointer read.
extern "C" fb_launch_status fb_adjoint_combined_scatter_adjoint(
    const wwr_stream stream, const int32_t n, const int32_t blocks, const bool wedge,
    const double *const x0, const double *const x1, const double *const x2, double *const out_bar) {
  if (n < 1 || n > kMaxOrbitals || (blocks != 1 && blocks != 3) || x0 == nullptr ||
      (blocks == 3 && (x1 == nullptr || x2 == nullptr)) || out_bar == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t n6 = int64_t{n} * n * n * n * n * n;
  scatter_adjoint_kernel<<<capped(n6), free_breakfast::kFourWarps, 0,
                           static_cast<::wwr::wwrStream_t>(stream)>>>(n, blocks, wedge, x0, x1, x2,
                                                                      out_bar);
  return last();
}
