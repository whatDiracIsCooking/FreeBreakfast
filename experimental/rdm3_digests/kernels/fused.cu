// rdm3 through Φ̃ (#4207): levers 3 and 4 of the acceleration page. Once a
// vector, Φ[J, pq] = <c| E_pq |J> (fb-ci's gather of D, transposed here to
// rows) and Φ⁺, its pair-symmetric half; Φ̃ = Φ⁺ (wu|xy) is the bin's one
// gemm. Per tile, B = [R | W_ca | W_ac] by a one-hop gather over K's own
// links from c and Φ̃, and L2 by one-hop reads of Φ's contiguous rows, two
// launches #4209's compaction can sit between; then the bin's one gemm
// Out += B L2ᵀ. After the last tile, one scatter into dm3, f3ca and f3ac,
// before fb-ci's fdm2 and wedge.
//
// For a link a+_p a_q |K> = s |J> of K, <K| E_qp |J> = s, so
//   R[qp, K]     += s c_J
//   W_ca[q, u, K] += s Φ̃[J, (u p)]  for every u
//   W_ac[t, p, K] += s Φ̃[J, (t q)]  for every t
//   L2[pq, rs, K] += s Φ[J, pq]     for every pq, rs = (p_link, q_link)
// with Φ̃[J, (wu)] = Σ_{x>=y} (wu|xy) Φ⁺[J, (xy)], symmetric in (w, u):
// W_ca[t, u, K] = Σ_ijk (ki|uj) <K| E_tj E_ki |c> and W_ac[t, u, K] =
// Σ_ijk (ik|jt) <K| E_ju E_ik |c>, fb-ci's two consumes, by one hop each.
//
// Nothing is atomic and every element's sum has one order: the alpha links
// in table order, then the beta links. One source for both backends.

#include "block_params.h"
#include "primitives.h"

// wwr_stream and fb_launch_status.
#include "rdm/rdm.h"

#include "runtime_api/wwr_capi_runtime_api.h"

#include <device_guard.h>

#include <runtime.h>

namespace free_breakfast::rdm3_fused {

namespace {

// The most orbitals these kernels take: B's row of one determinant, 3 n²
// doubles, four warps' of it in shared memory.
constexpr int32_t kMaxOrbitals = 16;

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

// The triangle index of the pair (w, u), either order.
__device__ int64_t tri(const int64_t w, const int64_t u) {
  return w >= u ? ((w * (w + 1)) / 2) + u : ((u * (u + 1)) / 2) + w;
}

// Φ[J, pq] (rows of n², row-major) and Φ⁺[(xy), J] (column-major n_det × T,
// x >= y) from D[pq, J] (fb_ci_rdm_gather_d's, column-major n_det × n²).
// One thread an element of D, J fastest.
__global__ void __launch_bounds__(kFourWarps)
    phi_kernel(const int64_t n, const int64_t n_det, const double *const d, double *const phi,
               double *const phi_plus) {
  const int64_t nn = n * n;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; at < nn * n_det;
       at += stride) {
    const int64_t pq = at / n_det;
    const int64_t j = at % n_det;
    const int64_t p = pq / n;
    const int64_t q = pq % n;
    const double v = d[at];
    phi[(j * nn) + pq] = v;
    if (p >= q) {
      phi_plus[(tri(p, q) * n_det) + j] = p == q ? v : v + d[(((q * n) + p) * n_det) + j];
    }
  }
}

// pairs[(wu), (xy)] = (wu|xy) over w >= u and x >= y, T × T, from eri, n⁴
// row-major chemists'.
__global__ void __launch_bounds__(kFourWarps)
    eri_pairs_kernel(const int64_t n, const double *const eri, double *const pairs) {
  const int64_t t_pairs = (n * (n + 1)) / 2;
  const int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (at >= t_pairs * t_pairs) {
    return;
  }
  const int64_t i = at / t_pairs;
  const int64_t j = at % t_pairs;
  // The pair of a triangle index: w the largest with w (w + 1) / 2 <= i.
  const auto unpair = [](const int64_t k, int64_t &w, int64_t &u) {
    w = 0;
    while (((w + 1) * (w + 2)) / 2 <= k) {
      ++w;
    }
    u = k - ((w * (w + 1)) / 2);
  };
  int64_t w = 0;
  int64_t u = 0;
  int64_t x = 0;
  int64_t y = 0;
  unpair(i, w, u);
  unpair(j, x, y);
  pairs[at] = eri[(((((w * n) + u) * n) + x) * n) + y];
}

// index[string, rs] = the link of the string's list whose pair (p, q) is
// rs, or -1: one thread an element. A string's links of one spin replace
// distinct pairs, so there is at most one.
__global__ void __launch_bounds__(kFourWarps)
    pair_index_kernel(const int32_t n, const int32_t count, const uint64_t *const links,
                      const int32_t per, int32_t *const index) {
  const int64_t nn = static_cast<int64_t>(n) * n;
  const int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (at >= nn * count) {
    return;
  }
  const int64_t string = at / nn;
  const int64_t rs = at % nn;
  const uint64_t *const list = links + (string * per);
  int32_t found = -1;
  for (int32_t e = 0; e < per; ++e) {
    const uint64_t l = list[e];
    if (link_inside(l, count, n) && (static_cast<int64_t>(link_p(l)) * n) + link_q(l) == rs) {
      found = e;
    }
  }
  index[at] = found;
}

// B's row of determinant begin + k, [R | W_ca | W_ac], 3 n² doubles, k <
// width: one warp a determinant, walking its alpha links then its beta
// links, each link's 2 n + 1 terms one lane each. The lane of an element
// is fixed (W_ca[q, u] lane u, W_ac[t, p] lane n + t, R lane 2 n, modulo
// the warp), so a lane alone adds into an element, in link order, in
// shared memory; the row is then written whole.
__global__ void __launch_bounds__(kFourWarps)
    gather_b_kernel(const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                    const uint64_t *const alpha_links, const int32_t alpha_per,
                    const uint64_t *const beta_links, const int32_t beta_per, const int32_t begin,
                    const int32_t width, const double *const c, const double *const phi_tilde,
                    double *const b) {
  // 3 n² doubles a warp: sized for n = 16 at compile time, a block would
  // take 24 KiB where CAS(12,12) needs 13.5, and an SM hold fewer.
  extern __shared__ double rows[]; // dynamic-smem-ok: n is known at run time
  const int64_t nn = static_cast<int64_t>(n) * n;
  const int64_t t_pairs = (static_cast<int64_t>(n) * (n + 1)) / 2;
  const int32_t lane = static_cast<int32_t>(threadIdx.x % kWarpSize);
  const int32_t warp_in_block = static_cast<int32_t>(threadIdx.x / kWarpSize);
  double *const row = rows + (warp_in_block * 3 * nn);
  const int64_t warps = (static_cast<int64_t>(gridDim.x) * blockDim.x) / kWarpSize;
  const int32_t terms = (2 * n) + 1;
  for (int64_t k = ((static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x) / kWarpSize;
       k < width; k += warps) {
    for (int64_t i = lane; i < 3 * nn; i += kWarpSize) {
      row[i] = 0.0;
    }
    __syncwarp();
    const int32_t det = begin + static_cast<int32_t>(k);
    const int32_t ka = det / n_beta;
    const int32_t kb = det % n_beta;
    // One link (p, q, J, s) of K: its 2 n + 1 terms.
    const auto add = [&](const uint64_t l, const int64_t target) {
      const double s = link_sign(l);
      const int64_t p = link_p(l);
      const int64_t q = link_q(l);
      const double *const tilde = phi_tilde + (target * t_pairs);
      for (int32_t i = lane; i < terms; i += static_cast<int32_t>(kWarpSize)) {
        if (i < n) {
          row[nn + (q * n) + i] += s * tilde[tri(i, p)];
        } else if (i < 2 * n) {
          const int64_t t = i - n;
          row[(2 * nn) + (t * n) + p] += s * tilde[tri(t, q)];
        } else {
          row[(q * n) + p] += s * c[target];
        }
      }
    };
    const uint64_t *const a = alpha_links + (static_cast<int64_t>(ka) * alpha_per);
    for (int32_t e = 0; e < alpha_per; ++e) {
      const uint64_t l = a[e];
      if (link_inside(l, n_alpha, n)) {
        add(l, (static_cast<int64_t>(link_target(l)) * n_beta) + kb);
      }
    }
    const uint64_t *const bl = beta_links + (static_cast<int64_t>(kb) * beta_per);
    for (int32_t e = 0; e < beta_per; ++e) {
      const uint64_t l = bl[e];
      if (link_inside(l, n_beta, n)) {
        add(l, (static_cast<int64_t>(ka) * n_beta) + link_target(l));
      }
    }
    __syncwarp();
    double *const out = b + (k * 3 * nn);
    for (int64_t i = lane; i < 3 * nn; i += kWarpSize) {
      out[i] = row[i];
    }
    __syncwarp();
  }
}

// L2[k, rs, pq] = <c| E_pq E_rs |K> of determinant begin + k, n⁴ doubles a
// determinant (rs-major), from the alpha and the beta link of K whose pair
// is rs (index), each adding s Φ[J, pq], alpha first. One thread an
// element, pq fastest, so a warp reads a contiguous run of Φ's row and
// writes one of L2's; every element is written once, so nothing is zeroed.
__global__ void __launch_bounds__(kFourWarps)
    gather_l2_kernel(const int32_t n, const int32_t n_beta, const uint64_t *const alpha_links,
                     const int32_t alpha_per, const int32_t *const alpha_index,
                     const uint64_t *const beta_links, const int32_t beta_per,
                     const int32_t *const beta_index, const int32_t begin, const int32_t width,
                     const double *const phi, double *const l2) {
  const int64_t nn = static_cast<int64_t>(n) * n;
  const int64_t n4 = nn * nn;
  const int64_t items = n4 * width;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; at < items;
       at += stride) {
    const int64_t k = at / n4;
    const int64_t rs = (at / nn) % nn;
    const int64_t pq = at % nn;
    const int64_t det = begin + k;
    const int64_t ka = det / n_beta;
    const int64_t kb = det % n_beta;
    double v = 0.0;
    const int32_t ea = alpha_index[(ka * nn) + rs];
    if (ea >= 0) {
      const uint64_t l = alpha_links[(ka * alpha_per) + ea];
      v += link_sign(l) * phi[(((static_cast<int64_t>(link_target(l)) * n_beta) + kb) * nn) + pq];
    }
    const int32_t eb = beta_index[(kb * nn) + rs];
    if (eb >= 0) {
      const uint64_t l = beta_links[(kb * beta_per) + eb];
      v += link_sign(l) * phi[(((ka * n_beta) + link_target(l)) * nn) + pq];
    }
    l2[at] = v;
  }
}

// dm3, f3ca and f3ac[pqrs, tu] (n⁶ row-major each) from Out, column-major
// 3 n² × n⁴, its column rs n² + pq and its row region n² + tu.
__global__ void __launch_bounds__(kFourWarps)
    scatter_kernel(const int64_t n, const double *const out, double *const dm3, double *const f3ca,
                   double *const f3ac) {
  const int64_t nn = n * n;
  const int64_t n6 = nn * nn * nn;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; at < n6;
       at += stride) {
    const int64_t pqrs = at / nn;
    const int64_t tu = at % nn;
    const int64_t column = ((pqrs % nn) * nn) + (pqrs / nn);
    const double *const from = out + (column * 3 * nn) + tu;
    dm3[at] = from[0];
    f3ca[at] = from[nn];
    f3ac[at] = from[2 * nn];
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

} // namespace free_breakfast::rdm3_fused

using namespace free_breakfast::rdm3_fused;

// Φ and Φ⁺ from D, overwritten. n_det rows; every pointer a device pointer.
extern "C" fb_launch_status fb_fused_phi(const wwr_stream stream, const int32_t n,
                                         const int32_t n_det, const double *const d,
                                         double *const phi, double *const phi_plus) {
  if (n < 1 || n > kMaxOrbitals || n_det < 1 || d == nullptr || phi == nullptr ||
      phi_plus == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t items = int64_t{n} * n * n_det;
  phi_kernel<<<capped(items), free_breakfast::kFourWarps, 0,
               static_cast<::wwr::wwrStream_t>(stream)>>>(n, n_det, d, phi, phi_plus);
  return last();
}

// The pair-packed integrals, T × T, overwritten.
extern "C" fb_launch_status fb_fused_eri_pairs(const wwr_stream stream, const int32_t n,
                                               const double *const eri, double *const pairs) {
  if (n < 1 || n > kMaxOrbitals || eri == nullptr || pairs == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t t_pairs = (int64_t{n} * (n + 1)) / 2;
  eri_pairs_kernel<<<blocks(t_pairs * t_pairs), free_breakfast::kFourWarps, 0,
                     static_cast<::wwr::wwrStream_t>(stream)>>>(n, eri, pairs);
  return last();
}

// One set's pair index, count × n² int32, overwritten.
extern "C" fb_launch_status fb_fused_pair_index(const wwr_stream stream, const int32_t n,
                                                const int32_t count, const uint64_t *const links,
                                                const int32_t per, int32_t *const index) {
  if (n < 1 || n > kMaxOrbitals || count < 1 || per < 0 || links == nullptr || index == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  pair_index_kernel<<<blocks(int64_t{n} * n * count), free_breakfast::kFourWarps, 0,
                      static_cast<::wwr::wwrStream_t>(stream)>>>(n, count, links, per, index);
  return last();
}

// B of determinants [begin, begin + width), width × 3 n² row-major,
// overwritten.
extern "C" fb_launch_status
fb_fused_gather_b(const wwr_stream stream, const int32_t n, const int32_t n_alpha,
                  const int32_t n_beta, const uint64_t *const alpha_links, const int32_t alpha_per,
                  const uint64_t *const beta_links, const int32_t beta_per, const int32_t begin,
                  const int32_t width, const double *const c, const double *const phi_tilde,
                  double *const b) {
  if (n < 1 || n > kMaxOrbitals || n_alpha < 1 || n_beta < 1 || alpha_per < 0 || beta_per < 0 ||
      begin < 0 || width < 0 || int64_t{begin} + width > int64_t{n_alpha} * n_beta ||
      alpha_links == nullptr || beta_links == nullptr || c == nullptr || phi_tilde == nullptr ||
      b == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (width == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  constexpr int64_t kWarps = free_breakfast::kFourWarps / free_breakfast::kWarpSize;
  const auto shared = static_cast<size_t>(kWarps * 3 * n * n) * sizeof(double);
  gather_b_kernel<<<capped(int64_t{width} * free_breakfast::kWarpSize), free_breakfast::kFourWarps,
                    shared, static_cast<::wwr::wwrStream_t>(stream)>>>(
      n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, begin, width, c, phi_tilde,
      b);
  return last();
}

// L2 of determinants [begin, begin + width), width × n⁴ row-major (k, rs,
// pq), overwritten.
extern "C" fb_launch_status
fb_fused_gather_l2(const wwr_stream stream, const int32_t n, const int32_t n_alpha,
                   const int32_t n_beta, const uint64_t *const alpha_links, const int32_t alpha_per,
                   const int32_t *const alpha_index, const uint64_t *const beta_links,
                   const int32_t beta_per, const int32_t *const beta_index, const int32_t begin,
                   const int32_t width, const double *const phi, double *const l2) {
  if (n < 1 || n > kMaxOrbitals || n_alpha < 1 || n_beta < 1 || alpha_per < 0 || beta_per < 0 ||
      begin < 0 || width < 0 || int64_t{begin} + width > int64_t{n_alpha} * n_beta ||
      alpha_links == nullptr || alpha_index == nullptr || beta_links == nullptr ||
      beta_index == nullptr || phi == nullptr || l2 == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (width == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  const int64_t items = int64_t{n} * n * n * n * width;
  gather_l2_kernel<<<capped(items), free_breakfast::kFourWarps, 0,
                     static_cast<::wwr::wwrStream_t>(stream)>>>(n, n_beta, alpha_links, alpha_per,
                                                                alpha_index, beta_links, beta_per,
                                                                beta_index, begin, width, phi, l2);
  return last();
}

// dm3, f3ca and f3ac from Out, each n⁶, overwritten.
extern "C" fb_launch_status fb_fused_scatter(const wwr_stream stream, const int32_t n,
                                             const double *const out, double *const dm3,
                                             double *const f3ca, double *const f3ac) {
  if (n < 1 || n > kMaxOrbitals || out == nullptr || dm3 == nullptr || f3ca == nullptr ||
      f3ac == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t n6 = int64_t{n} * n * n * n * n * n;
  scatter_kernel<<<capped(n6), free_breakfast::kFourWarps, 0,
                   static_cast<::wwr::wwrStream_t>(stream)>>>(n, out, dm3, f3ca, f3ac);
  return last();
}
