// The determinant CI's state-averaged 2-RDM on the device: the gather of D,
// D_K(pq) = <c| E_pq |K>, over each determinant's own replacement lists, and
// Gamma's assembly from M and gamma, with their launch wrappers (rdm.h). The
// products between the two, M += w D^T D (a syrk) and gamma += w D^T c (a
// gemv), are on the crate's side. Forked from cpp-final:src/ci/rdm/ci_rdm.cu;
// one source for both backends -- nvcc under CUDA, clang -x hip under HIP.
//
// The gather is one thread per row, walking the row's alpha links (its beta
// string held) and then its beta links (its alpha string held):
// a+_p a_q |K> = s |J> is <J| E_pq |K> = s, so K's own links reach every c_J
// that D_K takes. Adjacent threads are adjacent determinants, so every write
// to a column of D is coalesced. A thread owns its row, so nothing is atomic
// and the summation order is fixed.
//
// One vector's 3-RDM and contracted 4-RDMs, and two vectors' transition
// 3-RDM, whose gather reads L2 over the bra and R over the ket (forked from
// cpp-final:src/nevpt2/rdm/nevpt2_rdm.cu, the same sums in the same order over
// this library's link words) are four more: the gather of R and L2, one thread
// a determinant over K's own lists and, for L2, the intermediate string's
// after them; the consume's copy of (tu|vw); and once after the tiles, fdm2
// and PySCF's wedge reconstruction, one thread an element or a pair. The
// gemms between them are on the crate's side. A link a+_p a_q |K> = s |J> of
// K is <J| E_pq |K> = s and also <K| E_qp |J> = s, so R reads K's own lists
// and no reverse table exists.
//
// It comes in the two layouts, as a template on Symmetric: in the symmetric
// one a row is a triangle element (a, b), a >= b, and a link to a determinant
// below the triangle reads its mirror (ci_symmetric.h).
//
// Under rdm.h's extern "C", enqueue-only launch wrappers (docs/gpu_layer.md,
// "From bridge to C ABI"), so the status is the C ABI's wwr_get_last_error()
// and no vendor code crosses.

// Standard headers (via block_params.h and primitives.h) before the vendor
// runtime header, which under HIP must not precede libc++.
#include "block_params.h"
#include "primitives.h"

#include "ci_symmetric.h"
#include "rdm/rdm.h"

// wwr_get_last_error(): the launch status, already mapped onto wwr_status.
#include "runtime_api/wwr_capi_runtime_api.h"

// The device-pass gate: #errors outside a CUDA or HIP device compile.
#include <device_guard.h>

#include <runtime.h>

namespace free_breakfast::ci::device {

namespace {

// The most orbitals a string's uint64_t spans.
constexpr int32_t kMaxOrbitals = 64;

// A link word's target, sign and orbitals (sigma/sigma.h's layout).
__device__ uint32_t link_target(const uint64_t word) {
  return static_cast<uint32_t>(word & 0xffffffffU);
}
__device__ int32_t link_sign(const uint64_t word) {
  return static_cast<int32_t>(static_cast<int16_t>((word >> 32) & 0xffffU));
}
__device__ int32_t link_p(const uint64_t word) {
  return static_cast<int32_t>((word >> 48) & 0xffU);
}
__device__ int32_t link_q(const uint64_t word) {
  return static_cast<int32_t>(word >> 56);
}

// c(a, b) of the unpacked vector: in the symmetric layout the triangle's
// element of (a, b) or its mirror, divided by √2 off the diagonal.
template <bool Symmetric>
__device__ double unpacked(const double *const c, const int32_t a, const int32_t b,
                           const int32_t n_beta) {
  if constexpr (Symmetric) {
    const double stored = c[triangle(a, b)];
    return a == b ? stored : kInvSqrt2 * stored;
  } else {
    return c[(static_cast<size_t>(a) * static_cast<size_t>(n_beta)) + static_cast<size_t>(b)];
  }
}

// D of rows [row_begin, row_begin + rows). A link outside its set or the
// orbitals is skipped, so a table's contents never index past a buffer.
template <bool Symmetric>
__global__ void __launch_bounds__(kFourWarps)
    rdm_gather_d_kernel(const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                        const uint64_t *const alpha_links, const int32_t alpha_per,
                        const uint64_t *const beta_links, const int32_t beta_per,
                        const int32_t row_begin, const int32_t rows, const double *const c,
                        double *const d) {
  const int64_t r = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (r >= rows) {
    return;
  }
  const int32_t row = row_begin + static_cast<int32_t>(r);
  int32_t a = 0;
  int32_t b = 0;
  if constexpr (Symmetric) {
    triangle_strings(row, a, b);
  } else {
    a = row / n_beta;
    b = row % n_beta;
  }
  const double scale = Symmetric && a != b ? kSqrt2 : 1.0;
  // α and β links can name the same pair (the diagonal p == q), so the row
  // accumulates. A link's column is its unpacked pair p n + q.
  double *const d_row = d + r;
  const auto ld = static_cast<size_t>(rows);
  const auto column = [&](const uint64_t word) {
    return (static_cast<size_t>(link_p(word)) * static_cast<size_t>(n)) +
           static_cast<size_t>(link_q(word));
  };
  const uint64_t *const from_a = alpha_links + (static_cast<size_t>(a) * alpha_per);
  for (int32_t e = 0; e < alpha_per; ++e) {
    const uint64_t word = from_a[e];
    const uint32_t target = link_target(word);
    if (target >= static_cast<uint32_t>(n_alpha) || link_p(word) >= n || link_q(word) >= n) {
      continue;
    }
    d_row[column(word) * ld] +=
        static_cast<double>(link_sign(word)) *
        (scale * unpacked<Symmetric>(c, static_cast<int32_t>(target), b, n_beta));
  }
  const uint64_t *const from_b = beta_links + (static_cast<size_t>(b) * beta_per);
  for (int32_t e = 0; e < beta_per; ++e) {
    const uint64_t word = from_b[e];
    const uint32_t target = link_target(word);
    if (target >= static_cast<uint32_t>(n_beta) || link_p(word) >= n || link_q(word) >= n) {
      continue;
    }
    d_row[column(word) * ld] +=
        static_cast<double>(link_sign(word)) *
        (scale * unpacked<Symmetric>(c, a, static_cast<int32_t>(target), n_beta));
  }
}

__global__ void __launch_bounds__(kFourWarps)
    rdm_assemble_kernel(const int32_t n, const double *const m, const double *const gamma,
                        double *const gamma2) {
  const int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  const int64_t nn = static_cast<int64_t>(n) * n;
  if (at >= nn * nn) {
    return;
  }
  // at = (t u) n² + (v w), each pair row-major.
  const int64_t tu = at / nn;
  const int64_t vw = at % nn;
  const int64_t t = tu / n;
  const int64_t u = tu % n;
  const int64_t v = vw / n;
  const int64_t w = vw % n;
  // M(tu, wv), read from the lower triangle M is symmetric about.
  const int64_t wv = (w * n) + v;
  const int64_t hi = tu > wv ? tu : wv;
  const int64_t lo = tu > wv ? wv : tu;
  const double delta = u == v ? gamma[(t * n) + w] : 0.0;
  gamma2[at] = m[hi + (lo * nn)] - delta;
}

// Whether a link word stays inside its set of `count` strings and the n
// orbitals: one that does not is skipped, so a table's contents never index
// past a buffer.
__device__ bool link_inside(const uint64_t word, const int32_t count, const int32_t n) {
  return link_target(word) < static_cast<uint32_t>(count) && link_p(word) < n && link_q(word) < n;
}

// R and L2 of determinants [begin, begin + width), full layout: R over the
// ket, L2 over the bra, the same vector for one vector's.
__global__ void __launch_bounds__(kFourWarps)
    rdm3_gather_kernel(const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                       const uint64_t *const alpha_links, const int32_t alpha_per,
                       const uint64_t *const beta_links, const int32_t beta_per,
                       const int32_t begin, const int32_t width, const double *const bra,
                       const double *const ket, double *const r, double *const l2) {
  const int64_t k = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (k >= width) {
    return;
  }
  const int32_t det = begin + static_cast<int32_t>(k);
  const int32_t ka = det / n_beta;
  const int32_t kb = det % n_beta;
  const auto at = [n_beta](const uint32_t a, const uint32_t b) {
    return (static_cast<size_t>(a) * static_cast<size_t>(n_beta)) + static_cast<size_t>(b);
  };
  // The unpacked pair (p, q) of a link, p n + q, and its swap.
  const auto pair = [n](const uint64_t word) {
    return (static_cast<int64_t>(link_p(word)) * n) + link_q(word);
  };
  const auto swapped = [n](const uint64_t word) {
    return (static_cast<int64_t>(link_q(word)) * n) + link_p(word);
  };
  const auto sign = [](const uint64_t word) { return static_cast<double>(link_sign(word)); };
  const int64_t nn = static_cast<int64_t>(n) * n;
  const int64_t ld = width;
  const uint64_t *const a = alpha_links + (static_cast<size_t>(ka) * alpha_per);
  const uint64_t *const b = beta_links + (static_cast<size_t>(kb) * beta_per);

  // R[tu, K] = <K| E_tu |ket>: each link (p, q, J, s) of K is <K| E_qp |J> = s.
  double *const r_col = r + k;
  for (int64_t tu = 0; tu < nn; ++tu) {
    r_col[tu * ld] = 0.0;
  }
  for (int32_t e = 0; e < alpha_per; ++e) {
    const uint64_t l = a[e];
    if (link_inside(l, n_alpha, n)) {
      r_col[swapped(l) * ld] += sign(l) * ket[at(link_target(l), kb)];
    }
  }
  for (int32_t e = 0; e < beta_per; ++e) {
    const uint64_t l = b[e];
    if (link_inside(l, n_beta, n)) {
      r_col[swapped(l) * ld] += sign(l) * ket[at(ka, link_target(l))];
    }
  }

  // L2[pqrs, K] = <bra| E_pq E_rs |K>: E_rs over K's links to M, then E_pq
  // over M's to J, each pair of links adding s s' bra_J.
  double *const l2_col = l2 + k;
  for (int64_t pqrs = 0; pqrs < nn * nn; ++pqrs) {
    l2_col[pqrs * ld] = 0.0;
  }
  for (int32_t e = 0; e < alpha_per; ++e) {
    const uint64_t l = a[e];
    if (!link_inside(l, n_alpha, n)) {
      continue;
    }
    const int64_t rs = pair(l);
    const uint32_t ma = link_target(l);
    const uint64_t *const m = alpha_links + (static_cast<size_t>(ma) * alpha_per);
    for (int32_t f = 0; f < alpha_per; ++f) {
      const uint64_t o = m[f];
      if (link_inside(o, n_alpha, n)) {
        l2_col[((pair(o) * nn) + rs) * ld] += sign(l) * sign(o) * bra[at(link_target(o), kb)];
      }
    }
    for (int32_t f = 0; f < beta_per; ++f) {
      const uint64_t o = b[f];
      if (link_inside(o, n_beta, n)) {
        l2_col[((pair(o) * nn) + rs) * ld] += sign(l) * sign(o) * bra[at(ma, link_target(o))];
      }
    }
  }
  for (int32_t e = 0; e < beta_per; ++e) {
    const uint64_t l = b[e];
    if (!link_inside(l, n_beta, n)) {
      continue;
    }
    const int64_t rs = pair(l);
    const uint32_t mb = link_target(l);
    for (int32_t f = 0; f < alpha_per; ++f) {
      const uint64_t o = a[f];
      if (link_inside(o, n_alpha, n)) {
        l2_col[((pair(o) * nn) + rs) * ld] += sign(l) * sign(o) * bra[at(link_target(o), mb)];
      }
    }
    const uint64_t *const m = beta_links + (static_cast<size_t>(mb) * beta_per);
    for (int32_t f = 0; f < beta_per; ++f) {
      const uint64_t o = m[f];
      if (link_inside(o, n_beta, n)) {
        l2_col[((pair(o) * nn) + rs) * ld] += sign(l) * sign(o) * bra[at(ka, link_target(o))];
      }
    }
  }
}

__global__ void __launch_bounds__(kFourWarps)
    rdm3_consume_eri_kernel(const int64_t n, const double *const eri, double *const consume) {
  const int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  const int64_t nn = n * n;
  if (at >= nn * nn) {
    return;
  }
  // at = ((x n + a) n + p) n + q, and consume[x, a, p, q] = (ax|qp).
  const int64_t x = at / (nn * n);
  const int64_t a = (at / nn) % n;
  const int64_t p = (at / n) % n;
  const int64_t q = at % n;
  consume[at] = eri[(((a * n + x) * n + q) * n) + p];
}

__global__ void __launch_bounds__(kFourWarps)
    rdm3_fdm2_kernel(const bool ac, const int64_t n, const double *const eri,
                     const double *const dm3, double *const fdm2) {
  const int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  const int64_t nn = n * n;
  if (at >= nn * nn) {
    return;
  }
  const int64_t i = at / (nn * n);
  const int64_t j = (at / nn) % n;
  const int64_t k = (at / n) % n;
  const int64_t l = at % n;
  double acc = 0.0;
  if (ac) {
    // sum_cef (kc|ef) dm3[i, j, c, l, e, f].
    for (int64_t c = 0; c < n; ++c) {
      for (int64_t e = 0; e < n; ++e) {
        for (int64_t f = 0; f < n; ++f) {
          acc += eri[(((k * n + c) * n + e) * n) + f] *
                 dm3[(((((i * n + j) * n + c) * n + l) * n + e) * n) + f];
        }
      }
    }
  } else {
    // sum_abc (lc|ba) dm3[a, b, c, k, j, i].
    for (int64_t c = 0; c < n; ++c) {
      for (int64_t b = 0; b < n; ++b) {
        for (int64_t a = 0; a < n; ++a) {
          acc += eri[(((l * n + c) * n + b) * n) + a] *
                 dm3[(((((a * n + b) * n + c) * n + k) * n + j) * n) + i];
        }
      }
    }
  }
  fdm2[at] = acc;
}

// One thread a pair (i, j); only j < i writes, so no two threads touch the same
// (first, third) index pair, and what one reads (first index i above the third
// j) no thread writes.
__global__ void __launch_bounds__(kFourWarps)
    rdm3_wedge_kernel(const int64_t n, const double *const fdm2, double *const f3) {
  const int64_t ij = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (ij >= n * n) {
    return;
  }
  const int64_t i = ij / n;
  const int64_t j = ij % n;
  if (j >= i) {
    return;
  }
  const auto at6 = [n](const int64_t p, const int64_t q, const int64_t r, const int64_t s,
                       const int64_t t, const int64_t u) {
    return (((((((p * n + q) * n + r) * n + s) * n) + t) * n) + u);
  };
  const auto at4 = [n](const int64_t p, const int64_t q, const int64_t r, const int64_t s) {
    return (((p * n + q) * n + r) * n) + s;
  };
  // f3[j, :, i] = f3[i, :, j] with its two free middle axes swapped.
  for (int64_t b = 0; b < n; ++b) {
    for (int64_t c = 0; c < n; ++c) {
      for (int64_t d = 0; d < n; ++d) {
        for (int64_t e = 0; e < n; ++e) {
          f3[at6(j, b, i, c, d, e)] = f3[at6(i, c, j, b, d, e)];
        }
      }
    }
  }
  for (int64_t c = 0; c < n; ++c) {
    for (int64_t d = 0; d < n; ++d) {
      for (int64_t e = 0; e < n; ++e) {
        f3[at6(j, i, i, c, d, e)] += fdm2[at4(j, c, d, e)];
      }
    }
  }
  for (int64_t b = 0; b < n; ++b) {
    for (int64_t d = 0; d < n; ++d) {
      for (int64_t e = 0; e < n; ++e) {
        f3[at6(j, b, i, j, d, e)] -= fdm2[at4(i, b, d, e)];
      }
    }
  }
}

// The blocks of a one-thread-per-item launch over items, at most 2^24 for
// the items these wrappers launch over (64^4, or 2^31 rows).
uint32_t blocks(const int64_t items) {
  return static_cast<uint32_t>(math::idivup(items, int64_t{kFourWarps}));
}

// The rows of a vector in the layout: its every determinant, or the
// triangle's. Under 2^63 for counts under 2^31.
int64_t vector_rows(const bool symmetric, const int32_t n_alpha, const int32_t n_beta) {
  return symmetric ? static_cast<int64_t>(n_alpha) * (n_alpha + 1) / 2
                   : static_cast<int64_t>(n_alpha) * n_beta;
}

} // namespace

} // namespace free_breakfast::ci::device

extern "C" fb_launch_status
fb_ci_rdm_gather_d(const wwr_stream stream, const bool symmetric, const int32_t n,
                   const int32_t n_alpha, const int32_t n_beta, const uint64_t *const alpha_links,
                   const int32_t alpha_per, const uint64_t *const beta_links,
                   const int32_t beta_per, const int32_t row_begin, const int32_t rows,
                   const double *const c, double *const d) {
  using namespace free_breakfast::ci::device;
  if (n < 1 || n > kMaxOrbitals || n_alpha < 1 || n_beta < 1 || (symmetric && n_alpha != n_beta) ||
      alpha_per < 0 || beta_per < 0 || row_begin < 0 || rows < 0 ||
      int64_t{row_begin} + rows > vector_rows(symmetric, n_alpha, n_beta) ||
      alpha_links == nullptr || beta_links == nullptr || c == nullptr || d == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (rows == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  // The C ABI's stream is the runtime's, behind a void *.
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  if (symmetric) {
    rdm_gather_d_kernel<true><<<blocks(rows), free_breakfast::kFourWarps, 0, on>>>(
        n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, row_begin, rows, c, d);
  } else {
    rdm_gather_d_kernel<false><<<blocks(rows), free_breakfast::kFourWarps, 0, on>>>(
        n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, row_begin, rows, c, d);
  }
  // The launch just enqueued, as a status: the C ABI's own
  // wwr_get_last_error(), whose wwr_status values are fb_launch_status's
  // positive range.
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status fb_ci_rdm_assemble(const wwr_stream stream, const int32_t n,
                                               const double *const m, const double *const gamma,
                                               double *const gamma2) {
  using namespace free_breakfast::ci::device;
  if (n < 1 || n > kMaxOrbitals || m == nullptr || gamma == nullptr || gamma2 == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t elements = int64_t{n} * n * n * n;
  rdm_assemble_kernel<<<blocks(elements), free_breakfast::kFourWarps, 0,
                        static_cast<::wwr::wwrStream_t>(stream)>>>(n, m, gamma, gamma2);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status
fb_ci_rdm3_gather(const wwr_stream stream, const int32_t n, const int32_t n_alpha,
                  const int32_t n_beta, const uint64_t *const alpha_links, const int32_t alpha_per,
                  const uint64_t *const beta_links, const int32_t beta_per, const int32_t begin,
                  const int32_t width, const double *const bra, const double *const ket,
                  double *const r, double *const l2) {
  using namespace free_breakfast::ci::device;
  if (n < 1 || n > kMaxOrbitals || n_alpha < 1 || n_beta < 1 || alpha_per < 0 || beta_per < 0 ||
      begin < 0 || width < 0 || int64_t{begin} + width > vector_rows(false, n_alpha, n_beta) ||
      alpha_links == nullptr || beta_links == nullptr || bra == nullptr || ket == nullptr ||
      r == nullptr || l2 == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (width == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  rdm3_gather_kernel<<<blocks(width), free_breakfast::kFourWarps, 0,
                       static_cast<::wwr::wwrStream_t>(stream)>>>(n, n_alpha, n_beta, alpha_links,
                                                                  alpha_per, beta_links, beta_per,
                                                                  begin, width, bra, ket, r, l2);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status fb_ci_rdm3_consume_eri(const wwr_stream stream, const int32_t n,
                                                   const double *const eri, double *const consume) {
  using namespace free_breakfast::ci::device;
  if (n < 1 || n > kMaxOrbitals || eri == nullptr || consume == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t elements = int64_t{n} * n * n * n;
  rdm3_consume_eri_kernel<<<blocks(elements), free_breakfast::kFourWarps, 0,
                            static_cast<::wwr::wwrStream_t>(stream)>>>(n, eri, consume);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status fb_ci_rdm3_fdm2(const wwr_stream stream, const bool ac, const int32_t n,
                                            const double *const eri, const double *const dm3,
                                            double *const fdm2) {
  using namespace free_breakfast::ci::device;
  if (n < 1 || n > kMaxOrbitals || eri == nullptr || dm3 == nullptr || fdm2 == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t elements = int64_t{n} * n * n * n;
  rdm3_fdm2_kernel<<<blocks(elements), free_breakfast::kFourWarps, 0,
                     static_cast<::wwr::wwrStream_t>(stream)>>>(ac, n, eri, dm3, fdm2);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status fb_ci_rdm3_wedge(const wwr_stream stream, const int32_t n,
                                             const double *const fdm2, double *const f3) {
  using namespace free_breakfast::ci::device;
  if (n < 1 || n > kMaxOrbitals || fdm2 == nullptr || f3 == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  rdm3_wedge_kernel<<<blocks(int64_t{n} * n), free_breakfast::kFourWarps, 0,
                      static_cast<::wwr::wwrStream_t>(stream)>>>(n, fdm2, f3);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}
