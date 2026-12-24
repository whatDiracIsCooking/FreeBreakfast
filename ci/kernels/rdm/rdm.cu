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
// a link of K's own and, for L2, the intermediate string's links after it, an
// alpha launch then a beta one, each element summed in a determinant's
// thread's order; the consume's copy of (tu|vw); and once after the tiles, fdm2,
// one thread an element. The
// gemms between them are on the crate's side. A link a+_p a_q |K> = s |J> of
// K is <J| E_pq |K> = s and also <K| E_qp |J> = s, so R reads K's own lists
// and no reverse table exists.
//
// The adjoints run the build backwards over the pair wedge (#4668, the port
// of experimental/rdm3_digests' adjoint_combined.cu, lever 2): each n⁶
// bar once through the rebuild's transpose onto Out's bar and y's, dm2's
// through the trace's onto Out's and dm1's, and dm1's onto the vectors by
// the one-body product; the fdm2s' transpose onto dm3 and the bar on
// (tu|vw) from the fdm2s' and the consume's (forked from the same file's
// *_adjoint kernels). Without the f3 bars the tiles are the two-hop gather
// over the wedge, run backwards over the tile's own links (#4233, the port
// of adjoint_gather.cu); with them the one-hop gathers of Φ, B and L2
// (#4667, lever 3). Every transposed gather adds by fp64 atomics, so its
// sum's order follows the schedule. The wedge kernels, PySCF's
// reconstruction and its transpose, stay for the prototypes alone.
//
// The gather of D comes in three shapes, a template on Shape (ci_space.h):
// the full layout; the symmetric one, where a row is a triangle element
// (a, b), a >= b, and a link to a determinant below the triangle reads its
// mirror (ci_symmetric.h); and a restricted space (docs/rasscf.md, "The
// space"), where a row's determinant is placed by its row space's block
// table and a link's target read through the read space's lookup, one the
// space does not hold read as zero. The full layout keeps its own path, so a
// CAS's numbers do not move.
//
// The gather of R and L2 folds the same way, as a template on Folded (#4234,
// the port of experimental/rdm3_digests' spin_fold.cu): over one set for both
// spins and vectors of one declared swap parity, a column is a triangle
// element, each off-diagonal one scaled by sqrt(2), while the vectors stay in
// the full layout; the one-hop gathers' Φ and Φ̃ hold the triangle's rows
// alone, a row below it read at its mirror's times the parity.
//
// The forward builds run one hop at a time (#4235, the port of
// experimental/rdm3_digests' fused.cu and combined.cu): Φ[J, pq] =
// <c| E_pq |J> of every determinant over its own links once, then per tile
// B = [R | W_ca | W_ac] (or R alone) over a column's own links, one warp a
// column summing in shared memory, each W term a row of Φ̃ = Φ consume^T,
// and L2 from a column's alpha and beta link of each pair, found through
// a pair index, each a row of Φ, over the pair wedge's rows (pq) >= (rs)
// alone (#4236, the port of experimental/rdm3_digests' pair_wedge.cu); after
// the tiles dm2 is traced from the one gemm's Out and every n⁶ tensor is
// rebuilt from Out, the rows (pq) < (rs) from the commutator. The two-hop
// gather stays for the adjoints of dm3 alone.
//
// Under rdm.h's extern "C", enqueue-only launch wrappers (docs/gpu_layer.md,
// "From bridge to C ABI"), so the status is the C ABI's wwr_get_last_error()
// and no vendor code crosses.

// Standard headers (via block_params.h and primitives.h) before the vendor
// runtime header, which under HIP must not precede libc++.
#include "block_params.h"
#include "primitives.h"

#include "ci_space.h"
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
// element of (a, b) or its mirror, divided by √2 off the diagonal; over a
// restricted space the element read_element finds in its read space, and
// 0 for a determinant the space does not hold.
template <Shape S>
__device__ double unpacked(const double *const c, const int32_t a, const int32_t b,
                           const int32_t n_beta, const fb_ci_space &space) {
  if constexpr (S == Shape::Symmetric) {
    const double stored = c[triangle(a, b)];
    return a == b ? stored : kInvSqrt2 * stored;
  } else if constexpr (S == Shape::Restricted) {
    const int64_t at = read_element(space, a, b);
    return at < 0 ? 0.0 : c[at];
  } else {
    return c[(static_cast<size_t>(a) * static_cast<size_t>(n_beta)) + static_cast<size_t>(b)];
  }
}

// D of rows [row_begin, row_begin + rows). A link outside its set or the
// orbitals is skipped, so a table's contents never index past a buffer. Over
// a restricted space the rows are its row space's, each placed by its block,
// and c is over its read space.
template <Shape S>
__global__ void __launch_bounds__(kFourWarps)
    rdm_gather_d_kernel(const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                        const uint64_t *const alpha_links, const int32_t alpha_per,
                        const uint64_t *const beta_links, const int32_t beta_per,
                        const fb_ci_space space, const int32_t row_begin, const int32_t rows,
                        const double *const c, double *const d) {
  const int64_t r = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (r >= rows) {
    return;
  }
  const int32_t row = row_begin + static_cast<int32_t>(r);
  int32_t a = 0;
  int32_t b = 0;
  if constexpr (S == Shape::Symmetric) {
    triangle_strings(row, a, b);
  } else if constexpr (S == Shape::Restricted) {
    if (!place_in_blocks(space.row_pairs, space.n_row_pairs, row, n_alpha, n_beta, a, b)) {
      return;
    }
  } else {
    a = row / n_beta;
    b = row % n_beta;
  }
  const double scale = S == Shape::Symmetric && a != b ? kSqrt2 : 1.0;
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
        (scale * unpacked<S>(c, static_cast<int32_t>(target), b, n_beta, space));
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
        (scale * unpacked<S>(c, a, static_cast<int32_t>(target), n_beta, space));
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

// Zero x[0, count), one thread an element, the grid capped at kMaxBlocks and
// striding the rest.
__global__ void __launch_bounds__(kFourWarps) zero_kernel(const int64_t count, double *const x) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; at < count;
       at += stride) {
    x[at] = 0.0;
  }
}

// The wedge's row of the pair (pq, rs), pq >= rs, rs-major over nn = n²
// pairs: o(rs) + pq - rs, o(rs) = rs nn - rs (rs - 1) / 2, so a run of rows
// is one rs and consecutive pq.
__device__ int64_t wedge_row(const int64_t nn, const int64_t pq, const int64_t rs) {
  return (rs * nn) - ((rs * (rs - 1)) / 2) + (pq - rs);
}

// The pair (pq, rs) of the wedge's row j, the inverse of wedge_row: rs the
// largest with o(rs) <= j, from the quadratic's root and corrected by one
// either way for its rounding.
__device__ void wedge_pairs(const int64_t nn, const int64_t j, int64_t &pq, int64_t &rs) {
  const auto b = static_cast<double>((2 * nn) + 1);
  rs = static_cast<int64_t>((b - sqrt((b * b) - (8.0 * static_cast<double>(j)))) / 2.0);
  const auto o = [nn](const int64_t r) { return (r * nn) - ((r * (r - 1)) / 2); };
  rs = rs < 0 ? 0 : (rs >= nn ? nn - 1 : rs);
  while (rs > 0 && o(rs) > j) {
    --rs;
  }
  while (rs + 1 < nn && o(rs + 1) <= j) {
    ++rs;
  }
  pq = rs + (j - o(rs));
}

// The pair (pq, rs) of L2's row j: the wedge's, rs-major (wedge_pairs), or
// every pair, pq-major, j = pq n² + rs.
template <bool Wedge>
__device__ void l2_pairs(const int64_t nn, const int64_t j, int64_t &pq, int64_t &rs) {
  if constexpr (Wedge) {
    wedge_pairs(nn, j, pq, rs);
  } else {
    pq = j / nn;
    rs = j % nn;
  }
}

// The rows of L2 a column: the wedge's n² (n² + 1) / 2, or every pair's n⁴.
__device__ int64_t l2_rows(const bool wedge, const int64_t nn) {
  return wedge ? (nn * (nn + 1)) / 2 : nn * nn;
}

// The two-hop L2's row of the pair (pq, rs): the wedge's (wedge_row), -1
// for a pair below it, or every pair's, pq-major, pq n² + rs.
template <bool Wedge>
__device__ int64_t l2_row(const int64_t nn, const int64_t pq, const int64_t rs) {
  if constexpr (Wedge) {
    return pq >= rs ? wedge_row(nn, pq, rs) : -1;
  } else {
    return (pq * nn) + rs;
  }
}

// What one link of K's own of one spin adds to R and L2 over determinants
// [begin, begin + width), full layout: R over the ket, L2 over the bra, the
// same vector for one vector's. One thread a pair (link e, determinant K),
// K fastest, the grid capped at kMaxBlocks and striding the rest. K's links
// of one spin replace distinct pairs, so no two threads of a launch touch
// one element; the alpha launch precedes the beta one on the stream, and
// each thread adds in the order one thread a determinant did, so every
// element's sum is that thread's, term for term, from R and L2 zeroed.
// Folded, over one set for both spins, column k is triangle element
// begin + k, (a, b) with a >= b (ci_symmetric.h's order), and every term of
// an off-diagonal one is scaled by sqrt(2): for vectors of one swap parity a
// determinant's mirror has R and L2 equal to its own times the parity, so
// the sum over every K of a product of two of them is the triangle's with
// weight 2 off the diagonal. The vectors stay in the full layout. With
// Wedge, L2 holds the pair wedge's rows (pq) >= (rs) alone (wedge_row,
// #4668), and a term of a row below it is not taken.
template <bool Alpha, bool Folded, bool Wedge>
__global__ void __launch_bounds__(kFourWarps)
    rdm3_gather_kernel(const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                       const uint64_t *const alpha_links, const int32_t alpha_per,
                       const uint64_t *const beta_links, const int32_t beta_per,
                       const int32_t begin, const int32_t width, const double *const bra,
                       const double *const ket, double *const r, double *const l2) {
  const int64_t items = static_cast<int64_t>(width) * (Alpha ? alpha_per : beta_per);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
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
  const auto row = [nn](const int64_t pq, const int64_t rs) { return l2_row<Wedge>(nn, pq, rs); };
  for (int64_t item = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; item < items;
       item += stride) {
    const int64_t k = item % width;
    const auto e = static_cast<int32_t>(item / width);
    const int32_t det = begin + static_cast<int32_t>(k);
    int32_t ka = 0;
    int32_t kb = 0;
    if constexpr (Folded) {
      triangle_strings(det, ka, kb);
    } else {
      ka = det / n_beta;
      kb = det % n_beta;
    }
    const double scale = Folded && ka != kb ? kSqrt2 : 1.0;
    const uint64_t *const a = alpha_links + (static_cast<size_t>(ka) * alpha_per);
    const uint64_t *const b = beta_links + (static_cast<size_t>(kb) * beta_per);
    double *const r_col = r + k;
    double *const l2_col = l2 + k;
    if constexpr (Alpha) {
      const uint64_t l = a[e];
      if (!link_inside(l, n_alpha, n)) {
        continue;
      }
      // R[tu, K] = <K| E_tu |ket>: each link (p, q, J, s) of K is
      // <K| E_qp |J> = s.
      r_col[swapped(l) * ld] += scale * (sign(l) * ket[at(link_target(l), kb)]);
      // L2[pqrs, K] = <bra| E_pq E_rs |K>: E_rs over K's link to M, then
      // E_pq over M's links to J, each pair of links adding s s' bra_J.
      const int64_t rs = pair(l);
      const uint32_t ma = link_target(l);
      const uint64_t *const m = alpha_links + (static_cast<size_t>(ma) * alpha_per);
      for (int32_t f = 0; f < alpha_per; ++f) {
        const uint64_t o = m[f];
        const int64_t w = row(pair(o), rs);
        if (link_inside(o, n_alpha, n) && w >= 0) {
          l2_col[w * ld] += scale * (sign(l) * sign(o) * bra[at(link_target(o), kb)]);
        }
      }
      for (int32_t f = 0; f < beta_per; ++f) {
        const uint64_t o = b[f];
        const int64_t w = row(pair(o), rs);
        if (link_inside(o, n_beta, n) && w >= 0) {
          l2_col[w * ld] += scale * (sign(l) * sign(o) * bra[at(ma, link_target(o))]);
        }
      }
    } else {
      const uint64_t l = b[e];
      if (!link_inside(l, n_beta, n)) {
        continue;
      }
      r_col[swapped(l) * ld] += scale * (sign(l) * ket[at(ka, link_target(l))]);
      const int64_t rs = pair(l);
      const uint32_t mb = link_target(l);
      for (int32_t f = 0; f < alpha_per; ++f) {
        const uint64_t o = a[f];
        const int64_t w = row(pair(o), rs);
        if (link_inside(o, n_alpha, n) && w >= 0) {
          l2_col[w * ld] += scale * (sign(l) * sign(o) * bra[at(link_target(o), mb)]);
        }
      }
      const uint64_t *const m = beta_links + (static_cast<size_t>(mb) * beta_per);
      for (int32_t f = 0; f < beta_per; ++f) {
        const uint64_t o = m[f];
        const int64_t w = row(pair(o), rs);
        if (link_inside(o, n_beta, n) && w >= 0) {
          l2_col[w * ld] += scale * (sign(l) * sign(o) * bra[at(ka, link_target(o))]);
        }
      }
    }
  }
}

// The most orbitals the one-hop kernels take (#4235): B's row of one
// determinant, 3 n² doubles, four warps' of it in shared memory, 24 KiB at
// the bound.
constexpr int32_t kMaxOneHopOrbitals = 16;

// What a one-hop gather writes a column: R alone (n² rows, <K| E_tu |c>),
// B = [R | W_ca | W_ac] (3 n²), or Φ (n², <c| E_pq |K>, R's row transposed).
enum class OneHop : uint8_t { kR, kB, kPhi };

// The strings (ka, kb) of column element e and the column's weight: the
// determinant e over n_beta beta strings, or folded, over one set for both
// spins, the triangle element e, sqrt(2) off the diagonal.
template <bool Folded>
__device__ double column_strings(const int32_t e, const int32_t n_beta, int32_t &ka, int32_t &kb) {
  if constexpr (Folded) {
    triangle_strings(e, ka, kb);
    return ka != kb ? kSqrt2 : 1.0;
  } else {
    ka = e / n_beta;
    kb = e % n_beta;
    return 1.0;
  }
}

// The row of Φ (or Φ̃) holding determinant (a, b), and the sign it is read
// with, multiplied into sign: (a, b)'s own row over n_beta beta strings, or
// folded, the triangle's row of (a, b) or of its mirror, read times the
// vectors' swap parity sigma below the triangle (a < b), since every
// spin-summed E_pq commutes with the swap.
template <bool Folded>
__device__ int64_t phi_row(const int32_t a, const int32_t b, const int32_t n_beta,
                           const double sigma, double &sign) {
  if constexpr (Folded) {
    if (a < b) {
      sign *= sigma;
    }
    return static_cast<int64_t>(triangle(a, b));
  } else {
    return (static_cast<int64_t>(a) * n_beta) + b;
  }
}

// The one-hop gather of columns [begin, begin + width) (#4235, the port of
// experimental/rdm3_digests' fused.cu and combined.cu): one warp a column,
// walking its K's alpha links then its beta links, each link a+_p a_q |K> =
// s |J> adding its terms one lane each,
//   R[qp]        += s c_J                     (<K| E_qp |J> = s)
//   W_ca[q, a]   += s Φ̃[J, p n + a]  for every a
//   W_ac[a, p]   += s Φ̃[J, q n + a]  for every a
//   Φ[pq]        += s c_J                     (<J| E_pq |K> = s)
// with Φ̃[J, x n + a] = Σ_pq consume[x, a, p, q] Φ[J, pq], so W_ca and W_ac
// are the consume of the two-hop L2 for each order, by one hop each.
// Folded, Φ and Φ̃ hold the triangle's rows alone (phi_row), and Φ's own
// gather writes a triangle element's row unweighted. An
// element's lane is fixed by its term, so one lane alone adds into it, in
// link order, in shared memory; the row is then written whole, times the
// column's weight. The loop runs the same count in every warp of a block,
// so its barriers are uniform; a link outside its set or the orbitals is
// skipped. Restricted (docs/rasscf.md, "The extended space"), Φ or R alone:
// a column is a row of the space's row table, placed by its block, and c is
// over its read space, a target it does not hold read as zero.
template <OneHop Rows, bool Folded, bool Restricted>
__global__ void __launch_bounds__(kFourWarps)
    rdm3_one_hop_kernel(const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                        const uint64_t *const alpha_links, const int32_t alpha_per,
                        const uint64_t *const beta_links, const int32_t beta_per,
                        const fb_ci_space space, const int32_t begin, const int32_t width,
                        const double sigma, const double *const c, const double *const phi_tilde,
                        double *const out) {
  // A row is 3 n² doubles: the bound's 24 KiB a block would keep blocks off
  // an SM that CAS(12,12)'s 13.5 KiB lets on.
  // dynamic-smem-ok: a runtime size where the bound would cost occupancy
  extern __shared__ double rows[];
  const int64_t nn = static_cast<int64_t>(n) * n;
  const int64_t row_len = Rows == OneHop::kB ? 3 * nn : nn;
  const auto lane = static_cast<int32_t>(threadIdx.x % kWarpSize);
  const auto warp = static_cast<int64_t>(threadIdx.x / kWarpSize);
  constexpr int64_t kWarps = kFourWarps / kWarpSize;
  double *const row = rows + (warp * row_len);
  // R's (or Φ's) term is the last of 2 n + 1 with W, the only one without.
  const int32_t first = Rows == OneHop::kB ? 0 : 2 * n;
  const int32_t terms = (2 * n) + 1;
  for (int64_t base = static_cast<int64_t>(blockIdx.x) * kWarps; base < width;
       base += static_cast<int64_t>(gridDim.x) * kWarps) {
    const int64_t k = base + warp;
    const bool live = k < width;
    for (int64_t i = lane; i < row_len; i += kWarpSize) {
      row[i] = 0.0;
    }
    __syncthreads();
    int32_t ka = 0;
    int32_t kb = 0;
    double scale = 1.0;
    bool placed = live;
    if (live) {
      if constexpr (Restricted) {
        placed = place_in_blocks(space.row_pairs, space.n_row_pairs,
                                 begin + static_cast<int32_t>(k), n_alpha, n_beta, ka, kb);
      } else {
        scale = column_strings<Folded>(begin + static_cast<int32_t>(k), n_beta, ka, kb);
        if constexpr (Rows == OneHop::kPhi) {
          scale = 1.0;
        }
      }
    }
    if (placed) {
      const auto add = [&](const uint64_t l, const int32_t ja, const int32_t jb) {
        const double s = static_cast<double>(link_sign(l));
        const int64_t p = link_p(l);
        const int64_t q = link_q(l);
        int64_t target = 0;
        if constexpr (Restricted) {
          target = read_element(space, ja, jb);
          if (target < 0) {
            return;
          }
        } else {
          target = (static_cast<int64_t>(ja) * n_beta) + jb;
        }
        double st = s;
        const double *tilde = phi_tilde;
        if constexpr (Rows == OneHop::kB) {
          tilde = phi_tilde + (phi_row<Folded>(ja, jb, n_beta, sigma, st) * nn);
        }
        for (int32_t i = first + lane; i < terms; i += static_cast<int32_t>(kWarpSize)) {
          if constexpr (Rows == OneHop::kB) {
            if (i < n) {
              row[nn + (q * n) + i] += st * tilde[(p * n) + i];
              continue;
            }
            if (i < 2 * n) {
              const int64_t a = i - n;
              row[(2 * nn) + (a * n) + p] += st * tilde[(q * n) + a];
              continue;
            }
          }
          if constexpr (Rows == OneHop::kPhi) {
            row[(p * n) + q] += s * c[target];
          } else {
            row[(q * n) + p] += s * c[target];
          }
        }
      };
      const uint64_t *const a = alpha_links + (static_cast<int64_t>(ka) * alpha_per);
      for (int32_t e = 0; e < alpha_per; ++e) {
        const uint64_t l = a[e];
        if (link_inside(l, n_alpha, n)) {
          add(l, static_cast<int32_t>(link_target(l)), kb);
        }
      }
      const uint64_t *const b = beta_links + (static_cast<int64_t>(kb) * beta_per);
      for (int32_t e = 0; e < beta_per; ++e) {
        const uint64_t l = b[e];
        if (link_inside(l, n_beta, n)) {
          add(l, ka, static_cast<int32_t>(link_target(l)));
        }
      }
    }
    __syncthreads();
    if (live) {
      double *const to = out + (k * row_len);
      for (int64_t i = lane; i < row_len; i += kWarpSize) {
        to[i] = scale * row[i];
      }
    }
    __syncthreads();
  }
}

// index[string, rs] = s (target + 1) of the string's link whose pair (p, q)
// is rs, or 0 for none, as a double (exact below 2^53): one thread an
// element. A string's links of one spin replace distinct pairs, so there is
// at most one; a link outside the set or the orbitals is none.
__global__ void __launch_bounds__(kFourWarps)
    rdm3_pair_index_kernel(const int32_t n, const int32_t count, const uint64_t *const links,
                           const int32_t per, double *const index) {
  const int64_t nn = static_cast<int64_t>(n) * n;
  const int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (at >= nn * count) {
    return;
  }
  const int64_t rs = at % nn;
  const uint64_t *const list = links + ((at / nn) * per);
  double found = 0.0;
  for (int32_t e = 0; e < per; ++e) {
    const uint64_t l = list[e];
    if (link_inside(l, count, n) && (static_cast<int64_t>(link_p(l)) * n) + link_q(l) == rs) {
      found = static_cast<double>(link_sign(l)) * (static_cast<double>(link_target(l)) + 1.0);
    }
  }
  index[at] = found;
}

// The target string of an index entry, or -1 for none or one past count
// (a NaN among them), and its sign.
__device__ int64_t indexed(const double entry, const int32_t count, double &sign) {
  const double magnitude = fabs(entry);
  if (!(magnitude >= 1.0 && magnitude <= static_cast<double>(count))) {
    return -1;
  }
  sign = entry < 0.0 ? -1.0 : 1.0;
  return static_cast<int64_t>(magnitude) - 1;
}

// L2[k, w(pq, rs)] = <c| E_pq E_rs |K> of column begin + k, times its
// weight, over the wedge's rows alone, pq >= rs (#4236), n² (n² + 1) / 2
// doubles a column, rs-major (wedge_row), or over every pair, n⁴ a column,
// pq-major (the adjoint's, #4667): from K's alpha and then its beta link of
// pair rs (the pair indices), each adding s Φ[J, pq], J's row as phi_row
// reads it. One thread an element; over the wedge a warp reads a
// contiguous run of one of Φ's rows and writes one of L2's, over every pair
// it writes a run of L2's and reads its column K's link targets' rows,
// which the cache holds. Every element is written once. Restricted, a
// column is a row of the space's row table, placed by its block, and Φ is
// over its read space, a J it does not hold read as zero.
template <bool Folded, bool Wedge, bool Restricted>
__global__ void __launch_bounds__(kFourWarps)
    rdm3_one_hop_l2_kernel(const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                           const double *const alpha_index, const double *const beta_index,
                           const fb_ci_space space, const int32_t begin, const int32_t width,
                           const double sigma, const double *const phi, double *const l2) {
  const int64_t nn = static_cast<int64_t>(n) * n;
  const int64_t rows = l2_rows(Wedge, nn);
  const int64_t items = rows * width;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; at < items;
       at += stride) {
    const int64_t k = at / rows;
    int64_t pq = 0;
    int64_t rs = 0;
    l2_pairs<Wedge>(nn, at % rows, pq, rs);
    int32_t ka = 0;
    int32_t kb = 0;
    double scale = 1.0;
    if constexpr (Restricted) {
      if (!place_in_blocks(space.row_pairs, space.n_row_pairs, begin + static_cast<int32_t>(k),
                           n_alpha, n_beta, ka, kb)) {
        l2[at] = 0.0;
        continue;
      }
    } else {
      scale = column_strings<Folded>(begin + static_cast<int32_t>(k), n_beta, ka, kb);
    }
    // J's row of Φ, or -1 for a J the read space does not hold.
    const auto row_of = [&](const int32_t a, const int32_t b, double &sign) -> int64_t {
      if constexpr (Restricted) {
        return read_element(space, a, b);
      } else {
        return phi_row<Folded>(a, b, n_beta, sigma, sign);
      }
    };
    double v = 0.0;
    double s = 1.0;
    const int64_t ta = indexed(alpha_index[(static_cast<int64_t>(ka) * nn) + rs], n_alpha, s);
    if (ta >= 0) {
      const int64_t j = row_of(static_cast<int32_t>(ta), kb, s);
      if (j >= 0) {
        v += s * phi[(j * nn) + pq];
      }
    }
    const int64_t tb = indexed(beta_index[(static_cast<int64_t>(kb) * nn) + rs], n_beta, s);
    if (tb >= 0) {
      const int64_t j = row_of(ka, static_cast<int32_t>(tb), s);
      if (j >= 0) {
        v += s * phi[(j * nn) + pq];
      }
    }
    l2[at] = scale * v;
  }
}

// Out's element of tensor `tensor` at (pq, rs, tu), pq >= rs: Out is
// column-major tensors n² × n² (n² + 1) / 2, one column a wedge row.
__device__ double out_at(const double *const out, const int64_t nn, const int64_t ld,
                         const int64_t tensor, const int64_t pq, const int64_t rs,
                         const int64_t tu) {
  return out[(wedge_row(nn, pq, rs) * ld) + (tensor * nn) + tu];
}

// The n⁶ tensor x[ab, cd, tu] of Out's tensor `tensor` and the commutator's
// Y, n⁴: Out's own element for ab >= cd, and for ab < cd, from
// [E_ab, E_cd] = δ_bc E_ad − δ_da E_cb,
//   x[ab, cd, tu] = x[cd, ab, tu] − δ_da Y[cb, tu] + δ_bc Y[ad, tu].
// One thread an element.
__global__ void __launch_bounds__(kFourWarps)
    rdm3_rebuild_kernel(const int64_t n, const int32_t tensors, const int32_t tensor,
                        const double *const out, const double *const y, double *const x) {
  const int64_t nn = n * n;
  const int64_t n6 = nn * nn * nn;
  const int64_t ld = tensors * nn;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; at < n6;
       at += stride) {
    const int64_t ab = at / (nn * nn);
    const int64_t cd = (at / nn) % nn;
    const int64_t tu = at % nn;
    if (ab >= cd) {
      x[at] = out_at(out, nn, ld, tensor, ab, cd, tu);
      continue;
    }
    const int64_t a = ab / n;
    const int64_t b = ab % n;
    const int64_t c = cd / n;
    const int64_t d = cd % n;
    double v = out_at(out, nn, ld, tensor, cd, ab, tu);
    if (d == a) {
      v -= y[(((c * n) + b) * nn) + tu];
    }
    if (b == c) {
      v += y[(((a * n) + d) * nn) + tu];
    }
    x[at] = v;
  }
}

// dm2[ab, cd], n⁴, of N electrons in the ket from Out's tensor 0, its dm3,
// and dm1: for ab >= cd, the trace over the last pair,
// Σ_t dm3[ab, cd, tt] / N (E_tt summed is N̂ on the ket); for ab < cd, from
// the commutator with dm1 as dm3's rebuild takes it with dm2. Zero for no
// electrons. One thread an element.
__global__ void __launch_bounds__(kFourWarps)
    rdm3_traced_dm2_kernel(const int64_t n, const int32_t electrons, const int32_t tensors,
                           const double *const out, const double *const dm1, double *const dm2) {
  const int64_t nn = n * n;
  const int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (at >= nn * nn) {
    return;
  }
  if (electrons == 0) {
    dm2[at] = 0.0;
    return;
  }
  const int64_t ld = tensors * nn;
  const int64_t ab = at / nn;
  const int64_t cd = at % nn;
  const int64_t hi = ab >= cd ? ab : cd;
  const int64_t lo = ab >= cd ? cd : ab;
  double trace = 0.0;
  for (int64_t t = 0; t < n; ++t) {
    trace += out_at(out, nn, ld, 0, hi, lo, t * (n + 1));
  }
  double v = trace / static_cast<double>(electrons);
  if (ab < cd) {
    const int64_t a = ab / n;
    const int64_t b = ab % n;
    const int64_t c = cd / n;
    const int64_t d = cd % n;
    if (d == a) {
      v -= dm1[(c * n) + b];
    }
    if (b == c) {
      v += dm1[(a * n) + d];
    }
  }
  dm2[at] = v;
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
    rdm3_fdm2_kernel(const bool ac, const bool transition, const int64_t n, const double *const eri,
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
  } else if (transition) {
    // sum_abc (ba|lc) dm3[i, j, k, c, b, a], dm3 as it stands: a transition
    // dm3 is not its own reverse.
    for (int64_t c = 0; c < n; ++c) {
      for (int64_t b = 0; b < n; ++b) {
        for (int64_t a = 0; a < n; ++a) {
          acc += eri[(((b * n + a) * n + l) * n) + c] *
                 dm3[(((((i * n + j) * n + k) * n + c) * n + b) * n) + a];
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

// The adjoint's kernels, forked from cpp-final:src/nevpt2/rdm/nevpt2_rdm.cu's
// *_adjoint kernels over this library's link words and (tu|vw) row-major:
// the transposes of the two-hop gather, the consume and fdm2 above, and of
// PySCF's wedge reconstruction, f3's rows of first index below its third
// from the rows above through each order's fdm2. The forward build takes
// those rows, and the ones of equal first and third index and second below
// fourth, from the same commutator over the pair wedge; the function is the
// same, so these are its transposes as they were.

// The wedge's transpose onto f3 before it: one thread an element. The wedge
// copied raw[i, c, j, b, d, e] (i > j) onto f3[j, b, i, c, d, e] and overwrote
// every element whose first index is below its third, so those raw elements
// reached nothing, and the ones above reached two places.
__global__ void __launch_bounds__(kFourWarps)
    rdm3_wedge_raw_adjoint_kernel(const int64_t n, const double *const f3_bar,
                                  double *const raw_bar) {
  const int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  const int64_t nn = n * n;
  const int64_t n4 = nn * nn;
  if (at >= n4 * nn) {
    return;
  }
  // at is (i, c, j, b, d, e), row-major.
  const int64_t i = at / (n4 * n);
  const int64_t c = (at / n4) % n;
  const int64_t j = (at / (nn * n)) % n;
  const int64_t b = (at / nn) % n;
  const int64_t de = at % nn;
  if (i < j) {
    raw_bar[at] = 0.0;
  } else if (i == j) {
    raw_bar[at] = f3_bar[at];
  } else {
    raw_bar[at] = f3_bar[at] + f3_bar[(((((j * n) + b) * n + i) * n + c) * nn) + de];
  }
}

// The wedge's transpose onto fdm2: one thread an element fdm2[i, b, d, e]. The
// wedge added fdm2[j, c, d, e] to f3[j, i, i, c, d, e] for every i > j, and
// took fdm2[i, b, d, e] from f3[j, b, i, j, d, e] for every j < i.
__global__ void __launch_bounds__(kFourWarps)
    rdm3_wedge_fdm2_adjoint_kernel(const int64_t n, const double *const f3_bar,
                                   double *const fdm2_bar) {
  const int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  const int64_t nn = n * n;
  if (at >= nn * nn) {
    return;
  }
  const int64_t i = at / (nn * n);
  const int64_t b = (at / nn) % n;
  const int64_t de = at % nn;
  // The start of f3's row (p, q, r, s, ., .).
  const auto row = [n, nn](const int64_t p, const int64_t q, const int64_t r, const int64_t s) {
    return ((((p * n + q) * n + r) * n + s) * nn);
  };
  double acc = 0.0;
  for (int64_t j = i + 1; j < n; ++j) {
    acc += f3_bar[row(i, j, j, b) + de];
  }
  for (int64_t j = 0; j < i; ++j) {
    acc -= f3_bar[row(j, b, i, j) + de];
  }
  fdm2_bar[at] = acc;
}

// The two fdm2s' transpose onto dm3, beside the caller's bar: one thread an
// element P = (p0, ..., p5), each fdm2's sum over the one index the element
// leaves free.
__global__ void __launch_bounds__(kFourWarps)
    rdm3_fdm2_adjoint_kernel(const int64_t n, const double *const eri,
                             const double *const fdm2_ca_bar, const double *const fdm2_ac_bar,
                             const double *const dm3_bar, double *const dm3_total_bar) {
  const int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  const int64_t nn = n * n;
  if (at >= nn * nn * nn) {
    return;
  }
  const int64_t p0 = at / (nn * nn * n);
  const int64_t p1 = (at / (nn * nn)) % n;
  const int64_t p2 = (at / (nn * n)) % n;
  const int64_t p3 = (at / nn) % n;
  const int64_t p4 = (at / n) % n;
  const int64_t p5 = at % n;
  const auto at4 = [n](const int64_t p, const int64_t q, const int64_t r, const int64_t s) {
    return (((p * n + q) * n + r) * n) + s;
  };
  double acc = dm3_bar[at];
  // ca: dm3[a, b, c, k, j, i] met (lc|ba) fdm2_ca[i, j, k, l].
  for (int64_t l = 0; l < n; ++l) {
    acc += eri[at4(l, p2, p1, p0)] * fdm2_ca_bar[at4(p5, p4, p3, l)];
  }
  // ac: dm3[i, j, c, l, e, f] met (kc|ef) fdm2_ac[i, j, k, l].
  for (int64_t k = 0; k < n; ++k) {
    acc += eri[at4(k, p2, p4, p5)] * fdm2_ac_bar[at4(p0, p1, k, p3)];
  }
  dm3_total_bar[at] = acc;
}

// The bar on (tu|vw), one thread an element at = ((t n + u) n + v) n + w:
// what the build read it as, consume[u, t, w, v] and, through the two fdm2s,
// eri[t, u, v, w].
__global__ void __launch_bounds__(kFourWarps)
    rdm3_eri_adjoint_kernel(const int64_t n, const double *const dm3,
                            const double *const fdm2_ca_bar, const double *const fdm2_ac_bar,
                            const double *const consume_bar, double *const eri_bar) {
  const int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  const int64_t nn = n * n;
  if (at >= nn * nn) {
    return;
  }
  const int64_t t = at / (nn * n);
  const int64_t u = (at / nn) % n;
  const int64_t v = (at / n) % n;
  const int64_t w = at % n;
  const auto at4 = [n](const int64_t p, const int64_t q, const int64_t r, const int64_t s) {
    return (((p * n + q) * n + r) * n) + s;
  };
  const auto at6 = [n, nn](const int64_t p, const int64_t q, const int64_t r, const int64_t s,
                           const int64_t x, const int64_t y) {
    return ((((p * n + q) * n + r) * n + s) * nn) + (x * n) + y;
  };
  double acc = consume_bar[at4(u, t, w, v)];
  // ca: (tu|vw) met fdm2_ca[i, j, k, t] dm3[w, v, u, k, j, i]; ac: met
  // fdm2_ac[i, j, t, k] dm3[i, j, u, k, v, w].
  for (int64_t i = 0; i < n; ++i) {
    for (int64_t j = 0; j < n; ++j) {
      for (int64_t k = 0; k < n; ++k) {
        acc += fdm2_ca_bar[at4(i, j, k, t)] * dm3[at6(w, v, u, k, j, i)];
        acc += fdm2_ac_bar[at4(i, j, t, k)] * dm3[at6(i, j, u, k, v, w)];
      }
    }
  }
  eri_bar[at] = acc;
}

// The gather's transpose, rdm3_gather_kernel<Alpha> run backwards over the
// same pairs (link e of K's own, tile determinant K), K fastest: where the
// forward read ket[M] into R[tu, K] and bra[J] into L2[pqrs, K], this adds
// R's bar at [tu, K] onto r_y[M] and L2's at [pqrs, K] onto l2_y[J]. So a
// tile walks its own determinants' links alone, not every determinant's,
// and a warp reads the bars' column k where the forward wrote it,
// coalesced. Threads share targets, so every add is an fp64 atomicAdd: the
// sum's order follows the schedule, a reordering of the few hundred terms
// an element gains at most, roundoff alone. That is few terms an address
// spread over a vector, not many lanes on one (docs/style.md, "Atomics").
// One vector's bar passes its vector as both targets; between two vectors
// r_y is the ket's bar and l2_y the bra's, one pass for both. Folded, column
// k is the triangle element begin + k and every add of an off-diagonal one is
// scaled by sqrt(2), as the forward's terms are: that is the gradient of the
// triangle's sum, which rdm3_mirror_kernel turns into the full one. With
// Wedge, L2's bar holds the pair wedge's rows alone, as the forward's L2.
template <bool Alpha, bool Folded, bool Wedge>
__global__ void __launch_bounds__(kFourWarps)
    rdm3_gather_adjoint_kernel(const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                               const uint64_t *const alpha_links, const int32_t alpha_per,
                               const uint64_t *const beta_links, const int32_t beta_per,
                               const int32_t begin, const int32_t width, const double *const r_bar,
                               const double *const l2_bar, double *const r_y, double *const l2_y) {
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
  const auto sign = [](const uint64_t word) { return static_cast<double>(link_sign(word)); };
  const int64_t nn = static_cast<int64_t>(n) * n;
  const int64_t ld = width;
  for (int64_t item = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; item < items;
       item += stride) {
    const int64_t k = item % width;
    const auto e = static_cast<int32_t>(item / width);
    int32_t ka = 0;
    int32_t kb = 0;
    const double scale = column_strings<Folded>(begin + static_cast<int32_t>(k), n_beta, ka, kb);
    const uint64_t l = Alpha ? alpha_links[(static_cast<size_t>(ka) * alpha_per) + e]
                             : beta_links[(static_cast<size_t>(kb) * beta_per) + e];
    if (!link_inside(l, Alpha ? n_alpha : n_beta, n)) {
      continue;
    }
    const double s = scale * sign(l);
    // M, the link's target: (ma, kb) by an alpha link, (ka, mb) by a beta.
    const uint32_t ma = Alpha ? link_target(l) : static_cast<uint32_t>(ka);
    const uint32_t mb = Alpha ? static_cast<uint32_t>(kb) : link_target(l);
    // R[tu, K] += s ket[M], so ket_bar[M] += s R_bar[tu, K], s the link's
    // sign times the column's weight.
    atomicAdd(r_y + at(ma, mb), s * r_bar[(swapped(l) * ld) + k]);
    // L2[pq rs, K] += s s' bra[J] over M's links (p, q) to J, so
    // bra_bar[J] += s s' L2_bar[pq rs, K]: M's alpha string's links, then
    // its beta string's.
    const int64_t rs = pair(l);
    const uint64_t *const m_alpha = alpha_links + (static_cast<size_t>(ma) * alpha_per);
    for (int32_t f = 0; f < alpha_per; ++f) {
      const uint64_t o = m_alpha[f];
      const int64_t w = l2_row<Wedge>(nn, pair(o), rs);
      if (link_inside(o, n_alpha, n) && w >= 0) {
        atomicAdd(l2_y + at(link_target(o), mb), s * sign(o) * l2_bar[(w * ld) + k]);
      }
    }
    const uint64_t *const m_beta = beta_links + (static_cast<size_t>(mb) * beta_per);
    for (int32_t f = 0; f < beta_per; ++f) {
      const uint64_t o = m_beta[f];
      const int64_t w = l2_row<Wedge>(nn, pair(o), rs);
      if (link_inside(o, n_beta, n) && w >= 0) {
        atomicAdd(l2_y + at(ma, link_target(o)), s * sign(o) * l2_bar[(w * ld) + k]);
      }
    }
  }
}

// The full-layout bar of a vector of swap parity sigma over one set of m
// strings, from the gradient y of the triangle's sum in place: y[a, b] and
// y[b, a], a >= b, both become (y[a, b] + sigma y[b, a]) / 2, times 1 and
// sigma, so the diagonal counts once. One thread a triangle element, so
// each pair is read and written by one thread alone.
__global__ void __launch_bounds__(kFourWarps)
    rdm3_mirror_kernel(const int32_t m, const double sigma, double *const y) {
  const int64_t element = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (element >= static_cast<int64_t>(m) * (m + 1) / 2) {
    return;
  }
  int32_t a = 0;
  int32_t b = 0;
  triangle_strings(static_cast<int32_t>(element), a, b);
  const size_t ab = (static_cast<size_t>(a) * static_cast<size_t>(m)) + static_cast<size_t>(b);
  const size_t ba = (static_cast<size_t>(b) * static_cast<size_t>(m)) + static_cast<size_t>(a);
  const double v = 0.5 * (y[ab] + (sigma * y[ba]));
  y[ab] = v;
  y[ba] = sigma * v;
}

// The transpose of the one-hop gather of Φ (OneHop::kPhi) over rows
// [0, rows): a link a+_p a_q |J> = s |I> of row J took s c_I into Φ[J, pq],
// so it adds s Φ̄[J, pq] onto c̄_I, I in the full layout. One thread a link
// of a row's own, its alpha links then its beta links, every add an fp64
// atomic; a link outside its set or the orbitals is skipped.
template <bool Folded>
__global__ void __launch_bounds__(kFourWarps)
    rdm3_gather_phi_adjoint_kernel(const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                                   const uint64_t *const alpha_links, const int32_t alpha_per,
                                   const uint64_t *const beta_links, const int32_t beta_per,
                                   const int64_t rows, const double *const phi_bar,
                                   double *const c_bar) {
  const int64_t nn = static_cast<int64_t>(n) * n;
  const int64_t per = static_cast<int64_t>(alpha_per) + beta_per;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t item = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
       item < rows * per; item += stride) {
    const int64_t j = item / per;
    const auto e = static_cast<int32_t>(item % per);
    int32_t ja = 0;
    int32_t jb = 0;
    column_strings<Folded>(static_cast<int32_t>(j), n_beta, ja, jb);
    const bool alpha = e < alpha_per;
    const uint64_t l = alpha ? alpha_links[(static_cast<int64_t>(ja) * alpha_per) + e]
                             : beta_links[(static_cast<int64_t>(jb) * beta_per) + e - alpha_per];
    if (!link_inside(l, alpha ? n_alpha : n_beta, n)) {
      continue;
    }
    const int64_t ia = alpha ? static_cast<int64_t>(link_target(l)) : ja;
    const int64_t ib = alpha ? jb : static_cast<int64_t>(link_target(l));
    const int64_t pq = (static_cast<int64_t>(link_p(l)) * n) + link_q(l);
    atomicAdd(c_bar + (ia * n_beta) + ib,
              static_cast<double>(link_sign(l)) * phi_bar[(j * nn) + pq]);
  }
}

// The transpose of the one-hop gather of B (OneHop::kB with WithW, kR
// without) over columns [begin, begin + width): a link a+_p a_q |K> = s |J>
// of column K took s c_J into R[K, qp], s Φ̃[J, p n + a] into W_ca[K, q, a]
// and s Φ̃[J, q n + a] into W_ac[K, a, p], the row times its weight, so it
// adds the weight times s B̄[K, R qp] onto c̄_J and its 2 n W terms onto
// Φ̃̄'s row of J, read as phi_row reads it. One thread a link of a column's
// own, the column fastest, its alpha links then its beta links, every add
// an fp64 atomic.
template <bool Folded, bool WithW>
__global__ void __launch_bounds__(kFourWarps)
    rdm3_gather_b_adjoint_kernel(const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                                 const uint64_t *const alpha_links, const int32_t alpha_per,
                                 const uint64_t *const beta_links, const int32_t beta_per,
                                 const int32_t begin, const int32_t width, const double sigma,
                                 const double *const b_bar, double *const c_bar,
                                 double *const phi_tilde_bar) {
  const int64_t nn = static_cast<int64_t>(n) * n;
  const int64_t row_len = WithW ? 3 * nn : nn;
  const int64_t per = static_cast<int64_t>(alpha_per) + beta_per;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t item = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
       item < width * per; item += stride) {
    const int64_t k = item % width;
    const auto e = static_cast<int32_t>(item / width);
    int32_t ka = 0;
    int32_t kb = 0;
    const double scale = column_strings<Folded>(begin + static_cast<int32_t>(k), n_beta, ka, kb);
    const bool alpha = e < alpha_per;
    const uint64_t l = alpha ? alpha_links[(static_cast<int64_t>(ka) * alpha_per) + e]
                             : beta_links[(static_cast<int64_t>(kb) * beta_per) + e - alpha_per];
    if (!link_inside(l, alpha ? n_alpha : n_beta, n)) {
      continue;
    }
    const auto ja = alpha ? static_cast<int32_t>(link_target(l)) : ka;
    const auto jb = alpha ? kb : static_cast<int32_t>(link_target(l));
    const double s = scale * static_cast<double>(link_sign(l));
    const int64_t p = link_p(l);
    const int64_t q = link_q(l);
    const double *const row = b_bar + (k * row_len);
    atomicAdd(c_bar + (static_cast<int64_t>(ja) * n_beta) + jb, s * row[(q * n) + p]);
    if constexpr (WithW) {
      double st = s;
      double *const tilde = phi_tilde_bar + (phi_row<Folded>(ja, jb, n_beta, sigma, st) * nn);
      for (int64_t i = 0; i < n; ++i) {
        atomicAdd(tilde + (p * n) + i, st * row[nn + (q * n) + i]);
        atomicAdd(tilde + (q * n) + i, st * row[(2 * nn) + (i * n) + p]);
      }
    }
  }
}

// The transpose of rdm3_one_hop_l2_kernel: element (k, pq, rs) of L2 took
// the column's weight times s Φ[J, pq] from each of K's links of pair rs,
// so it adds the weight times s L̄2[k, row] onto Φ̄'s row of J at pq. One
// thread an element, as the forward's, every add an fp64 atomic.
template <bool Folded, bool Wedge>
__global__ void __launch_bounds__(kFourWarps)
    rdm3_gather_l2_adjoint_kernel(const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                                  const double *const alpha_index, const double *const beta_index,
                                  const int32_t begin, const int32_t width, const double sigma,
                                  const double *const l2_bar, double *const phi_bar) {
  const int64_t nn = static_cast<int64_t>(n) * n;
  const int64_t rows = l2_rows(Wedge, nn);
  const int64_t items = rows * width;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; at < items;
       at += stride) {
    const int64_t k = at / rows;
    int64_t pq = 0;
    int64_t rs = 0;
    l2_pairs<Wedge>(nn, at % rows, pq, rs);
    int32_t ka = 0;
    int32_t kb = 0;
    const double v =
        column_strings<Folded>(begin + static_cast<int32_t>(k), n_beta, ka, kb) * l2_bar[at];
    double s = 1.0;
    const int64_t ta = indexed(alpha_index[(static_cast<int64_t>(ka) * nn) + rs], n_alpha, s);
    if (ta >= 0) {
      const int64_t j = phi_row<Folded>(static_cast<int32_t>(ta), kb, n_beta, sigma, s);
      atomicAdd(phi_bar + (j * nn) + pq, s * v);
    }
    s = 1.0;
    const int64_t tb = indexed(beta_index[(static_cast<int64_t>(kb) * nn) + rs], n_beta, s);
    if (tb >= 0) {
      const int64_t j = phi_row<Folded>(ka, static_cast<int32_t>(tb), n_beta, sigma, s);
      atomicAdd(phi_bar + (j * nn) + pq, s * v);
    }
  }
}

// The transposes of the pair wedge's rebuild and trace (#4668, the port of
// experimental/rdm3_digests' adjoint_combined.cu, lever 2), each writing an
// element in one thread alone.

// rdm3_rebuild_kernel transposed onto Out's bar, column-major tensors n² x
// the wedge's rows, tensor `tensor`'s rows overwritten: Out's element (pq,
// rs, tu), pq >= rs, went to x[pq, rs, tu] and, for pq > rs, to x[rs, pq,
// tu] too. One thread an element of the tensor's rows, tu fastest.
__global__ void __launch_bounds__(kFourWarps)
    rdm3_rebuild_adjoint_out_kernel(const int64_t n, const int32_t tensors, const int32_t tensor,
                                    const double *const x_bar, double *const out_bar) {
  const int64_t nn = n * n;
  const int64_t ld = tensors * nn;
  const int64_t items = l2_rows(true, nn) * nn;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; at < items;
       at += stride) {
    const int64_t w = at / nn;
    const int64_t tu = at % nn;
    int64_t pq = 0;
    int64_t rs = 0;
    wedge_pairs(nn, w, pq, rs);
    double v = x_bar[(((pq * nn) + rs) * nn) + tu];
    if (pq > rs) {
      v += x_bar[(((rs * nn) + pq) * nn) + tu];
    }
    out_bar[(w * ld) + (tensor * nn) + tu] = v;
  }
}

// The commutator's terms of rdm3_rebuild_kernel transposed onto y's bar, n²
// x inner, overwritten, from x's bar, n⁴ x inner: for (ab) < (cd), x[ab,
// cd, .] took -y[cb, .] when d = a and +y[ad, .] when c = b, so
//   y_bar[ij, .] = -Σ_a [(a j) < (i a)] x_bar[(a j), (i a), .]
//                  + Σ_c [(i c) < (c j)] x_bar[(i c), (c j), .].
// inner is n² for a tensor's y (dm2, an fdm2) and 1 for dm2's own dm1
// (rdm3_traced_dm2_kernel's, the same commutator). One thread an element.
__global__ void __launch_bounds__(kFourWarps)
    rdm3_commutator_adjoint_kernel(const int64_t n, const int64_t inner, const double *const x_bar,
                                   double *const y_bar) {
  const int64_t nn = n * n;
  const int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (at >= nn * inner) {
    return;
  }
  const int64_t i = at / (n * inner);
  const int64_t j = (at / inner) % n;
  const int64_t tu = at % inner;
  double v = 0.0;
  for (int64_t a = 0; a < n; ++a) {
    const int64_t ab = (a * n) + j;
    const int64_t cd = (i * n) + a;
    if (ab < cd) {
      v -= x_bar[(((ab * nn) + cd) * inner) + tu];
    }
  }
  for (int64_t c = 0; c < n; ++c) {
    const int64_t ab = (i * n) + c;
    const int64_t cd = (c * n) + j;
    if (ab < cd) {
      v += x_bar[(((ab * nn) + cd) * inner) + tu];
    }
  }
  y_bar[at] = v;
}

// rdm3_traced_dm2_kernel's trace transposed, added onto Out's bar (tensor
// 0 of `tensors`): dm2[ab, cd] read sum_t Out[(hi, lo), tt] / N, (hi, lo)
// the pair sorted, so Out's (pq, rs, tt) takes (dm2_bar[pq, rs] + [pq > rs]
// dm2_bar[rs, pq]) / N for every t. One thread a (wedge row, t), each
// adding to its own element.
__global__ void __launch_bounds__(kFourWarps)
    rdm3_trace_adjoint_kernel(const int64_t n, const int32_t electrons, const int32_t tensors,
                              const double *const dm2_bar, double *const out_bar) {
  const int64_t nn = n * n;
  const int64_t ld = tensors * nn;
  const int64_t items = l2_rows(true, nn) * n;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; at < items;
       at += stride) {
    const int64_t w = at / n;
    const int64_t t = at % n;
    int64_t pq = 0;
    int64_t rs = 0;
    wedge_pairs(nn, w, pq, rs);
    double v = dm2_bar[(pq * nn) + rs];
    if (pq > rs) {
      v += dm2_bar[(rs * nn) + pq];
    }
    out_bar[(w * ld) + (t * (n + 1))] += v / static_cast<double>(electrons);
  }
}

// The one-body product y += Σ_pq X[pq] E_pq v (X = dm1_bar), or with
// transpose X[qp], over every determinant J of the full layout: a link
// a+_p a_q |J> = s |I> of J's own adds s X[pq] v_J onto y_I, so the bar of
// dm1[pq] = <bra| E_pq |ket> is this product on the ket into the bra's bar
// and, transposed, on the bra into the ket's. One thread a link of a row's
// own, its alpha links then its beta links, every add an fp64 atomic.
template <bool Transpose>
__global__ void __launch_bounds__(kFourWarps)
    rdm3_dm1_adjoint_kernel(const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                            const uint64_t *const alpha_links, const int32_t alpha_per,
                            const uint64_t *const beta_links, const int32_t beta_per,
                            const double *const dm1_bar, const double *const v, double *const y) {
  const int64_t per = static_cast<int64_t>(alpha_per) + beta_per;
  const int64_t rows = static_cast<int64_t>(n_alpha) * n_beta;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t item = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
       item < rows * per; item += stride) {
    const int64_t j = item / per;
    const auto e = static_cast<int32_t>(item % per);
    const int64_t ja = j / n_beta;
    const int64_t jb = j % n_beta;
    const bool alpha = e < alpha_per;
    const uint64_t l =
        alpha ? alpha_links[(ja * alpha_per) + e] : beta_links[(jb * beta_per) + e - alpha_per];
    if (!link_inside(l, alpha ? n_alpha : n_beta, n)) {
      continue;
    }
    const int64_t ia = alpha ? static_cast<int64_t>(link_target(l)) : ja;
    const int64_t ib = alpha ? jb : static_cast<int64_t>(link_target(l));
    const int64_t p = link_p(l);
    const int64_t q = link_q(l);
    const double x = Transpose ? dm1_bar[(q * n) + p] : dm1_bar[(p * n) + q];
    atomicAdd(y + (ia * n_beta) + ib, static_cast<double>(link_sign(l)) * x * v[j]);
  }
}

// The blocks of a one-thread-per-item launch over items, at most 2^29 for
// the items these wrappers launch over (64^6, or 2^31 rows).
uint32_t blocks(const int64_t items) {
  return static_cast<uint32_t>(math::idivup(items, int64_t{kFourWarps}));
}

// The blocks of a one-thread-per-item launch that strides past kMaxBlocks,
// at least one.
uint32_t capped(const int64_t items) {
  const int64_t wanted = math::idivup(items, int64_t{kFourWarps});
  return static_cast<uint32_t>(wanted < 1 ? 1 : (wanted > kMaxBlocks ? kMaxBlocks : wanted));
}

// The rows of a vector in the layout: its every determinant, or the
// triangle's. Under 2^63 for counts under 2^31.
int64_t vector_rows(const bool symmetric, const int32_t n_alpha, const int32_t n_beta) {
  return symmetric ? static_cast<int64_t>(n_alpha) * (n_alpha + 1) / 2
                   : static_cast<int64_t>(n_alpha) * n_beta;
}

// The rows of a two-hop L2 column over nn = n² pairs: the wedge's
// nn (nn + 1) / 2, or every pair's nn².
int64_t l2_row_count(const bool wedge, const int64_t nn) {
  return wedge ? (nn * (nn + 1)) / 2 : nn * nn;
}

} // namespace

} // namespace free_breakfast::ci::device

extern "C" fb_launch_status
fb_ci_rdm_gather_d(const wwr_stream stream, const bool symmetric, const int32_t n,
                   const int32_t n_alpha, const int32_t n_beta, const uint64_t *const alpha_links,
                   const int32_t alpha_per, const uint64_t *const beta_links,
                   const int32_t beta_per, const fb_ci_space *const space, const int32_t row_begin,
                   const int32_t rows, const double *const c, double *const d) {
  using namespace free_breakfast::ci::device;
  Shape shape = Shape::Full;
  if (n < 1 || n > kMaxOrbitals || n_alpha < 1 || n_beta < 1 || (symmetric && n_alpha != n_beta) ||
      !shape_of(symmetric, space, shape) || alpha_per < 0 || beta_per < 0 || row_begin < 0 ||
      rows < 0 ||
      int64_t{row_begin} + rows > (space != nullptr ? int64_t{space->row_dimension}
                                                    : vector_rows(symmetric, n_alpha, n_beta)) ||
      alpha_links == nullptr || beta_links == nullptr || c == nullptr || d == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (rows == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  // The C ABI's stream is the runtime's, behind a void *.
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  // The plain layouts read no table: a zero space.
  const fb_ci_space tables = space != nullptr ? *space : fb_ci_space{};
  if (shape == Shape::Restricted) {
    rdm_gather_d_kernel<Shape::Restricted><<<blocks(rows), free_breakfast::kFourWarps, 0, on>>>(
        n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, tables, row_begin, rows,
        c, d);
  } else if (shape == Shape::Symmetric) {
    rdm_gather_d_kernel<Shape::Symmetric><<<blocks(rows), free_breakfast::kFourWarps, 0, on>>>(
        n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, tables, row_begin, rows,
        c, d);
  } else {
    rdm_gather_d_kernel<Shape::Full><<<blocks(rows), free_breakfast::kFourWarps, 0, on>>>(
        n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, tables, row_begin, rows,
        c, d);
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

namespace free_breakfast::ci::device {
namespace {

// The two-hop gather's launches for one fold and one choice of L2's rows:
// the alpha links' terms before the beta links', each element's order.
template <bool Folded, bool Wedge>
fb_launch_status two_hop(const wwr_stream stream, const int32_t n, const int32_t n_alpha,
                         const int32_t n_beta, const uint64_t *const alpha_links,
                         const int32_t alpha_per, const uint64_t *const beta_links,
                         const int32_t beta_per, const int32_t begin, const int32_t width,
                         const double *const bra, const double *const ket, double *const r,
                         double *const l2) {
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  rdm3_gather_kernel<true, Folded, Wedge>
      <<<capped(int64_t{width} * alpha_per), kFourWarps, 0, on>>>(n, n_alpha, n_beta, alpha_links,
                                                                  alpha_per, beta_links, beta_per,
                                                                  begin, width, bra, ket, r, l2);
  if (const auto status = static_cast<fb_launch_status>(wwr_get_last_error());
      status != FB_LAUNCH_SUCCESS) {
    return status;
  }
  rdm3_gather_kernel<false, Folded, Wedge>
      <<<capped(int64_t{width} * beta_per), kFourWarps, 0, on>>>(n, n_alpha, n_beta, alpha_links,
                                                                 alpha_per, beta_links, beta_per,
                                                                 begin, width, bra, ket, r, l2);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

// The two-hop gather's transposes, as two_hop's.
template <bool Folded, bool Wedge>
fb_launch_status two_hop_adjoint(const wwr_stream stream, const int32_t n, const int32_t n_alpha,
                                 const int32_t n_beta, const uint64_t *const alpha_links,
                                 const int32_t alpha_per, const uint64_t *const beta_links,
                                 const int32_t beta_per, const int32_t begin, const int32_t width,
                                 const double *const r_bar, const double *const l2_bar,
                                 double *const r_y, double *const l2_y) {
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  rdm3_gather_adjoint_kernel<true, Folded, Wedge>
      <<<capped(int64_t{width} * alpha_per), kFourWarps, 0, on>>>(
          n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, begin, width, r_bar,
          l2_bar, r_y, l2_y);
  if (const auto status = static_cast<fb_launch_status>(wwr_get_last_error());
      status != FB_LAUNCH_SUCCESS) {
    return status;
  }
  rdm3_gather_adjoint_kernel<false, Folded, Wedge>
      <<<capped(int64_t{width} * beta_per), kFourWarps, 0, on>>>(
          n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, begin, width, r_bar,
          l2_bar, r_y, l2_y);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

} // namespace
} // namespace free_breakfast::ci::device

extern "C" fb_launch_status
fb_ci_rdm3_gather(const wwr_stream stream, const bool folded, const bool wedge, const int32_t n,
                  const int32_t n_alpha, const int32_t n_beta, const uint64_t *const alpha_links,
                  const int32_t alpha_per, const uint64_t *const beta_links, const int32_t beta_per,
                  const int32_t begin, const int32_t width, const double *const bra,
                  const double *const ket, double *const r, double *const l2) {
  using namespace free_breakfast::ci::device;
  if (n < 1 || n > kMaxOrbitals || n_alpha < 1 || n_beta < 1 || (folded && n_alpha != n_beta) ||
      alpha_per < 0 || beta_per < 0 || begin < 0 || width < 0 ||
      int64_t{begin} + width > vector_rows(folded, n_alpha, n_beta) || alpha_links == nullptr ||
      beta_links == nullptr || bra == nullptr || ket == nullptr || r == nullptr || l2 == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (width == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  const int64_t nn = int64_t{n} * n;
  const int64_t r_len = nn * width;
  const int64_t l2_len = l2_row_count(wedge, nn) * width;
  zero_kernel<<<capped(r_len), free_breakfast::kFourWarps, 0, on>>>(r_len, r);
  zero_kernel<<<capped(l2_len), free_breakfast::kFourWarps, 0, on>>>(l2_len, l2);
  if (const auto status = static_cast<fb_launch_status>(wwr_get_last_error());
      status != FB_LAUNCH_SUCCESS) {
    return status;
  }
  const auto args = [&](auto launch) {
    return launch(stream, n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, begin,
                  width, bra, ket, r, l2);
  };
  if (wedge) {
    return folded ? args(two_hop<true, true>) : args(two_hop<false, true>);
  }
  return folded ? args(two_hop<true, false>) : args(two_hop<false, false>);
}

namespace free_breakfast::ci::device {
namespace {

// The one-hop gather's launch for one choice of rows, fold and space: one
// warp a column, a row of four warps' shared memory a block.
template <OneHop Rows, bool Folded, bool Restricted>
fb_launch_status one_hop(const wwr_stream stream, const int32_t n, const int32_t n_alpha,
                         const int32_t n_beta, const uint64_t *const alpha_links,
                         const int32_t alpha_per, const uint64_t *const beta_links,
                         const int32_t beta_per, const fb_ci_space &space, const int32_t begin,
                         const int32_t width, const double sigma, const double *const c,
                         const double *const phi_tilde, double *const out) {
  constexpr int64_t kWarps = kFourWarps / kWarpSize;
  const int64_t row = (Rows == OneHop::kB ? 3 : 1) * int64_t{n} * n;
  const auto shared = static_cast<size_t>(kWarps * row) * sizeof(double);
  rdm3_one_hop_kernel<Rows, Folded, Restricted>
      <<<capped(int64_t{width} * kWarpSize), kFourWarps, shared,
         static_cast<::wwr::wwrStream_t>(stream)>>>(n, n_alpha, n_beta, alpha_links, alpha_per,
                                                    beta_links, beta_per, space, begin, width,
                                                    sigma, c, phi_tilde, out);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

// one_hop over the plain layouts, folded or not, or over a space.
template <OneHop Rows>
fb_launch_status one_hop_of(const wwr_stream stream, const bool folded,
                            const fb_ci_space *const space, const int32_t n, const int32_t n_alpha,
                            const int32_t n_beta, const uint64_t *const alpha_links,
                            const int32_t alpha_per, const uint64_t *const beta_links,
                            const int32_t beta_per, const int32_t begin, const int32_t width,
                            const double sigma, const double *const c,
                            const double *const phi_tilde, double *const out) {
  // The plain layouts read no table: a zero space.
  const fb_ci_space tables = space != nullptr ? *space : fb_ci_space{};
  // B's W is not built over a space: its wrapper refuses one.
  if constexpr (Rows != OneHop::kB) {
    if (space != nullptr) {
      return one_hop<Rows, false, true>(stream, n, n_alpha, n_beta, alpha_links, alpha_per,
                                        beta_links, beta_per, tables, begin, width, sigma, c,
                                        phi_tilde, out);
    }
  }
  return folded ? one_hop<Rows, true, false>(stream, n, n_alpha, n_beta, alpha_links, alpha_per,
                                             beta_links, beta_per, tables, begin, width, sigma, c,
                                             phi_tilde, out)
                : one_hop<Rows, false, false>(stream, n, n_alpha, n_beta, alpha_links, alpha_per,
                                              beta_links, beta_per, tables, begin, width, sigma, c,
                                              phi_tilde, out);
}

// The columns a one-hop launch may walk: the space's row dimension, or the
// plain layout's rows.
int64_t one_hop_columns(const bool folded, const fb_ci_space *const space, const int32_t n_alpha,
                        const int32_t n_beta) {
  return space != nullptr ? int64_t{space->row_dimension} : vector_rows(folded, n_alpha, n_beta);
}

} // namespace
} // namespace free_breakfast::ci::device

extern "C" fb_launch_status
fb_ci_rdm3_gather_phi(const wwr_stream stream, const bool folded, const int32_t n,
                      const int32_t n_alpha, const int32_t n_beta,
                      const uint64_t *const alpha_links, const int32_t alpha_per,
                      const uint64_t *const beta_links, const int32_t beta_per,
                      const fb_ci_space *const space, const double *const c, double *const phi) {
  using namespace free_breakfast::ci::device;
  if (n < 1 || n > kMaxOneHopOrbitals || n_alpha < 1 || n_beta < 1 ||
      (folded && n_alpha != n_beta) || (space != nullptr && (folded || !space_ok(*space))) ||
      alpha_per < 0 || beta_per < 0 || int64_t{n_alpha} * n_beta > INT32_MAX ||
      alpha_links == nullptr || beta_links == nullptr || c == nullptr || phi == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const auto rows = static_cast<int32_t>(one_hop_columns(folded, space, n_alpha, n_beta));
  if (rows == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  return one_hop_of<OneHop::kPhi>(stream, folded, space, n, n_alpha, n_beta, alpha_links, alpha_per,
                                  beta_links, beta_per, 0, rows, 1.0, c, nullptr, phi);
}

extern "C" fb_launch_status fb_ci_rdm3_pair_index(const wwr_stream stream, const int32_t n,
                                                  const int32_t count, const uint64_t *const links,
                                                  const int32_t per, double *const index) {
  using namespace free_breakfast::ci::device;
  if (n < 1 || n > kMaxOneHopOrbitals || count < 1 || per < 0 || links == nullptr ||
      index == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  rdm3_pair_index_kernel<<<blocks(int64_t{n} * n * count), free_breakfast::kFourWarps, 0,
                           static_cast<::wwr::wwrStream_t>(stream)>>>(n, count, links, per, index);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status
fb_ci_rdm3_gather_b(const wwr_stream stream, const int32_t parity, const bool with_w,
                    const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                    const uint64_t *const alpha_links, const int32_t alpha_per,
                    const uint64_t *const beta_links, const int32_t beta_per,
                    const fb_ci_space *const space, const int32_t begin, const int32_t width,
                    const double *const c, const double *const phi_tilde, double *const b) {
  using namespace free_breakfast::ci::device;
  const bool folded = parity != 0;
  const auto sigma = static_cast<double>(parity);
  if (n < 1 || n > kMaxOneHopOrbitals || n_alpha < 1 || n_beta < 1 || parity < -1 || parity > 1 ||
      (folded && n_alpha != n_beta) ||
      (space != nullptr && (folded || with_w || !space_ok(*space))) || alpha_per < 0 ||
      beta_per < 0 || begin < 0 || width < 0 ||
      int64_t{begin} + width > one_hop_columns(folded, space, n_alpha, n_beta) ||
      alpha_links == nullptr || beta_links == nullptr || c == nullptr ||
      (with_w && phi_tilde == nullptr) || b == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (width == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  if (with_w) {
    return one_hop_of<OneHop::kB>(stream, folded, nullptr, n, n_alpha, n_beta, alpha_links,
                                  alpha_per, beta_links, beta_per, begin, width, sigma, c,
                                  phi_tilde, b);
  }
  return one_hop_of<OneHop::kR>(stream, folded, space, n, n_alpha, n_beta, alpha_links, alpha_per,
                                beta_links, beta_per, begin, width, sigma, c, nullptr, b);
}

extern "C" fb_launch_status
fb_ci_rdm3_gather_l2(const wwr_stream stream, const int32_t parity, const bool wedge,
                     const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                     const double *const alpha_index, const double *const beta_index,
                     const fb_ci_space *const space, const int32_t begin, const int32_t width,
                     const double *const phi, double *const l2) {
  using namespace free_breakfast::ci::device;
  const bool folded = parity != 0;
  const auto sigma = static_cast<double>(parity);
  if (n < 1 || n > kMaxOneHopOrbitals || n_alpha < 1 || n_beta < 1 || parity < -1 || parity > 1 ||
      (folded && n_alpha != n_beta) || (space != nullptr && (folded || !space_ok(*space))) ||
      begin < 0 || width < 0 ||
      int64_t{begin} + width > one_hop_columns(folded, space, n_alpha, n_beta) ||
      alpha_index == nullptr || beta_index == nullptr || phi == nullptr || l2 == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (width == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  const int64_t items = int64_t{n} * n * n * n * width;
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  const uint32_t grid = capped(items);
  constexpr auto kBlock = free_breakfast::kFourWarps;
  // The plain layouts read no table: a zero space.
  const fb_ci_space tables = space != nullptr ? *space : fb_ci_space{};
  if (space != nullptr && wedge) {
    rdm3_one_hop_l2_kernel<false, true, true><<<grid, kBlock, 0, on>>>(
        n, n_alpha, n_beta, alpha_index, beta_index, tables, begin, width, sigma, phi, l2);
  } else if (space != nullptr) {
    rdm3_one_hop_l2_kernel<false, false, true><<<grid, kBlock, 0, on>>>(
        n, n_alpha, n_beta, alpha_index, beta_index, tables, begin, width, sigma, phi, l2);
  } else if (folded && wedge) {
    rdm3_one_hop_l2_kernel<true, true, false><<<grid, kBlock, 0, on>>>(
        n, n_alpha, n_beta, alpha_index, beta_index, tables, begin, width, sigma, phi, l2);
  } else if (folded) {
    rdm3_one_hop_l2_kernel<true, false, false><<<grid, kBlock, 0, on>>>(
        n, n_alpha, n_beta, alpha_index, beta_index, tables, begin, width, sigma, phi, l2);
  } else if (wedge) {
    rdm3_one_hop_l2_kernel<false, true, false><<<grid, kBlock, 0, on>>>(
        n, n_alpha, n_beta, alpha_index, beta_index, tables, begin, width, sigma, phi, l2);
  } else {
    rdm3_one_hop_l2_kernel<false, false, false><<<grid, kBlock, 0, on>>>(
        n, n_alpha, n_beta, alpha_index, beta_index, tables, begin, width, sigma, phi, l2);
  }
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status fb_ci_rdm3_rebuild(const wwr_stream stream, const int32_t n,
                                               const int32_t tensors, const int32_t tensor,
                                               const double *const out, const double *const y,
                                               double *const x) {
  using namespace free_breakfast::ci::device;
  if (n < 1 || n > kMaxOneHopOrbitals || (tensors != 1 && tensors != 3) || tensor < 0 ||
      tensor >= tensors || out == nullptr || y == nullptr || x == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t n6 = int64_t{n} * n * n * n * n * n;
  rdm3_rebuild_kernel<<<capped(n6), free_breakfast::kFourWarps, 0,
                        static_cast<::wwr::wwrStream_t>(stream)>>>(n, tensors, tensor, out, y, x);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status fb_ci_rdm3_traced_dm2(const wwr_stream stream, const int32_t n,
                                                  const int32_t electrons, const int32_t tensors,
                                                  const double *const out, const double *const dm1,
                                                  double *const dm2) {
  using namespace free_breakfast::ci::device;
  if (n < 1 || n > kMaxOneHopOrbitals || electrons < 0 || (tensors != 1 && tensors != 3) ||
      out == nullptr || dm1 == nullptr || dm2 == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  rdm3_traced_dm2_kernel<<<blocks(int64_t{n} * n * n * n), free_breakfast::kFourWarps, 0,
                           static_cast<::wwr::wwrStream_t>(stream)>>>(n, electrons, tensors, out,
                                                                      dm1, dm2);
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

extern "C" fb_launch_status fb_ci_rdm3_fdm2(const wwr_stream stream, const bool ac,
                                            const bool transition, const int32_t n,
                                            const double *const eri, const double *const dm3,
                                            double *const fdm2) {
  using namespace free_breakfast::ci::device;
  if (n < 1 || n > kMaxOrbitals || eri == nullptr || dm3 == nullptr || fdm2 == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t elements = int64_t{n} * n * n * n;
  rdm3_fdm2_kernel<<<blocks(elements), free_breakfast::kFourWarps, 0,
                     static_cast<::wwr::wwrStream_t>(stream)>>>(ac, transition, n, eri, dm3, fdm2);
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

extern "C" fb_launch_status fb_ci_rdm3_wedge_adjoint(const wwr_stream stream, const int32_t n,
                                                     const double *const f3_bar,
                                                     double *const raw_bar,
                                                     double *const fdm2_bar) {
  using namespace free_breakfast::ci::device;
  if (n < 1 || n > kMaxOrbitals || f3_bar == nullptr || raw_bar == nullptr || fdm2_bar == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  const int64_t n4 = int64_t{n} * n * n * n;
  rdm3_wedge_raw_adjoint_kernel<<<blocks(n4 * n * n), free_breakfast::kFourWarps, 0, on>>>(
      n, f3_bar, raw_bar);
  const auto raw = static_cast<fb_launch_status>(wwr_get_last_error());
  if (raw != FB_LAUNCH_SUCCESS) {
    return raw;
  }
  rdm3_wedge_fdm2_adjoint_kernel<<<blocks(n4), free_breakfast::kFourWarps, 0, on>>>(n, f3_bar,
                                                                                    fdm2_bar);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status
fb_ci_rdm3_fdm2_adjoint(const wwr_stream stream, const int32_t n, const double *const eri,
                        const double *const fdm2_ca_bar, const double *const fdm2_ac_bar,
                        const double *const dm3_bar, double *const dm3_total_bar) {
  using namespace free_breakfast::ci::device;
  if (n < 1 || n > kMaxOrbitals || eri == nullptr || fdm2_ca_bar == nullptr ||
      fdm2_ac_bar == nullptr || dm3_bar == nullptr || dm3_total_bar == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t elements = int64_t{n} * n * n * n * n * n;
  rdm3_fdm2_adjoint_kernel<<<blocks(elements), free_breakfast::kFourWarps, 0,
                             static_cast<::wwr::wwrStream_t>(stream)>>>(
      n, eri, fdm2_ca_bar, fdm2_ac_bar, dm3_bar, dm3_total_bar);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status
fb_ci_rdm3_eri_adjoint(const wwr_stream stream, const int32_t n, const double *const dm3,
                       const double *const fdm2_ca_bar, const double *const fdm2_ac_bar,
                       const double *const consume_bar, double *const eri_bar) {
  using namespace free_breakfast::ci::device;
  if (n < 1 || n > kMaxOrbitals || dm3 == nullptr || fdm2_ca_bar == nullptr ||
      fdm2_ac_bar == nullptr || consume_bar == nullptr || eri_bar == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t elements = int64_t{n} * n * n * n;
  rdm3_eri_adjoint_kernel<<<blocks(elements), free_breakfast::kFourWarps, 0,
                            static_cast<::wwr::wwrStream_t>(stream)>>>(
      n, dm3, fdm2_ca_bar, fdm2_ac_bar, consume_bar, eri_bar);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status
fb_ci_rdm3_gather_adjoint(const wwr_stream stream, const bool folded, const bool wedge,
                          const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                          const uint64_t *const alpha_links, const int32_t alpha_per,
                          const uint64_t *const beta_links, const int32_t beta_per,
                          const int32_t begin, const int32_t width, const double *const r_bar,
                          const double *const l2_bar, double *const r_y, double *const l2_y) {
  using namespace free_breakfast::ci::device;
  if (n < 1 || n > kMaxOrbitals || n_alpha < 1 || n_beta < 1 || (folded && n_alpha != n_beta) ||
      alpha_per < 0 || beta_per < 0 || begin < 0 || width < 0 ||
      int64_t{begin} + width > vector_rows(folded, n_alpha, n_beta) || alpha_links == nullptr ||
      beta_links == nullptr || r_bar == nullptr || l2_bar == nullptr || r_y == nullptr ||
      l2_y == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (width == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  const auto args = [&](auto launch) {
    return launch(stream, n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, begin,
                  width, r_bar, l2_bar, r_y, l2_y);
  };
  if (wedge) {
    return folded ? args(two_hop_adjoint<true, true>) : args(two_hop_adjoint<false, true>);
  }
  return folded ? args(two_hop_adjoint<true, false>) : args(two_hop_adjoint<false, false>);
}

extern "C" fb_launch_status fb_ci_rdm3_mirror(const wwr_stream stream, const int32_t parity,
                                              const int32_t m, double *const y) {
  using namespace free_breakfast::ci::device;
  if ((parity != 1 && parity != -1) || m < 1 || y == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t elements = int64_t{m} * (m + 1) / 2;
  rdm3_mirror_kernel<<<blocks(elements), free_breakfast::kFourWarps, 0,
                       static_cast<::wwr::wwrStream_t>(stream)>>>(m, static_cast<double>(parity),
                                                                  y);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status
fb_ci_rdm3_gather_phi_adjoint(const wwr_stream stream, const bool folded, const int32_t n,
                              const int32_t n_alpha, const int32_t n_beta,
                              const uint64_t *const alpha_links, const int32_t alpha_per,
                              const uint64_t *const beta_links, const int32_t beta_per,
                              const double *const phi_bar, double *const c_bar) {
  using namespace free_breakfast::ci::device;
  if (n < 1 || n > kMaxOneHopOrbitals || n_alpha < 1 || n_beta < 1 ||
      (folded && n_alpha != n_beta) || alpha_per < 0 || beta_per < 0 ||
      int64_t{n_alpha} * n_beta > INT32_MAX || alpha_links == nullptr || beta_links == nullptr ||
      phi_bar == nullptr || c_bar == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t rows = vector_rows(folded, n_alpha, n_beta);
  const uint32_t grid = capped(rows * (int64_t{alpha_per} + beta_per));
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  if (folded) {
    rdm3_gather_phi_adjoint_kernel<true><<<grid, free_breakfast::kFourWarps, 0, on>>>(
        n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, rows, phi_bar, c_bar);
  } else {
    rdm3_gather_phi_adjoint_kernel<false><<<grid, free_breakfast::kFourWarps, 0, on>>>(
        n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, rows, phi_bar, c_bar);
  }
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

namespace free_breakfast::ci::device {
namespace {

// The transposed one-hop gather of B's launch for one fold and one choice
// of rows.
template <bool Folded, bool WithW>
fb_launch_status b_adjoint(const wwr_stream stream, const int32_t n, const int32_t n_alpha,
                           const int32_t n_beta, const uint64_t *const alpha_links,
                           const int32_t alpha_per, const uint64_t *const beta_links,
                           const int32_t beta_per, const int32_t begin, const int32_t width,
                           const double sigma, const double *const b_bar, double *const c_bar,
                           double *const phi_tilde_bar) {
  const uint32_t grid = capped(int64_t{width} * (int64_t{alpha_per} + beta_per));
  rdm3_gather_b_adjoint_kernel<Folded, WithW>
      <<<grid, kFourWarps, 0, static_cast<::wwr::wwrStream_t>(stream)>>>(
          n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, begin, width, sigma,
          b_bar, c_bar, phi_tilde_bar);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

// The transposed one-hop gather of L2's launch for one fold and one choice
// of rows.
template <bool Folded, bool Wedge>
fb_launch_status l2_adjoint(const wwr_stream stream, const int32_t n, const int32_t n_alpha,
                            const int32_t n_beta, const double *const alpha_index,
                            const double *const beta_index, const int32_t begin,
                            const int32_t width, const double sigma, const double *const l2_bar,
                            double *const phi_bar) {
  const int64_t nn = int64_t{n} * n;
  const uint32_t grid = capped((Wedge ? (nn * (nn + 1)) / 2 : nn * nn) * width);
  rdm3_gather_l2_adjoint_kernel<Folded, Wedge>
      <<<grid, kFourWarps, 0, static_cast<::wwr::wwrStream_t>(stream)>>>(
          n, n_alpha, n_beta, alpha_index, beta_index, begin, width, sigma, l2_bar, phi_bar);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

} // namespace
} // namespace free_breakfast::ci::device

extern "C" fb_launch_status
fb_ci_rdm3_gather_b_adjoint(const wwr_stream stream, const int32_t parity, const bool with_w,
                            const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                            const uint64_t *const alpha_links, const int32_t alpha_per,
                            const uint64_t *const beta_links, const int32_t beta_per,
                            const int32_t begin, const int32_t width, const double *const b_bar,
                            double *const c_bar, double *const phi_tilde_bar) {
  using namespace free_breakfast::ci::device;
  const bool folded = parity != 0;
  const auto sigma = static_cast<double>(parity);
  if (n < 1 || n > kMaxOneHopOrbitals || n_alpha < 1 || n_beta < 1 || parity < -1 || parity > 1 ||
      (folded && n_alpha != n_beta) || alpha_per < 0 || beta_per < 0 || begin < 0 || width < 0 ||
      int64_t{begin} + width > vector_rows(folded, n_alpha, n_beta) || alpha_links == nullptr ||
      beta_links == nullptr || b_bar == nullptr || c_bar == nullptr ||
      (with_w && phi_tilde_bar == nullptr)) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (width == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  const auto args = [&](auto launch) {
    return launch(stream, n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, begin,
                  width, sigma, b_bar, c_bar, phi_tilde_bar);
  };
  if (with_w) {
    return folded ? args(b_adjoint<true, true>) : args(b_adjoint<false, true>);
  }
  return folded ? args(b_adjoint<true, false>) : args(b_adjoint<false, false>);
}

extern "C" fb_launch_status
fb_ci_rdm3_gather_l2_adjoint(const wwr_stream stream, const int32_t parity, const bool wedge,
                             const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                             const double *const alpha_index, const double *const beta_index,
                             const int32_t begin, const int32_t width, const double *const l2_bar,
                             double *const phi_bar) {
  using namespace free_breakfast::ci::device;
  const bool folded = parity != 0;
  const auto sigma = static_cast<double>(parity);
  if (n < 1 || n > kMaxOneHopOrbitals || n_alpha < 1 || n_beta < 1 || parity < -1 || parity > 1 ||
      (folded && n_alpha != n_beta) || begin < 0 || width < 0 ||
      int64_t{begin} + width > vector_rows(folded, n_alpha, n_beta) || alpha_index == nullptr ||
      beta_index == nullptr || l2_bar == nullptr || phi_bar == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (width == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  const auto args = [&](auto launch) {
    return launch(stream, n, n_alpha, n_beta, alpha_index, beta_index, begin, width, sigma, l2_bar,
                  phi_bar);
  };
  if (wedge) {
    return folded ? args(l2_adjoint<true, true>) : args(l2_adjoint<false, true>);
  }
  return folded ? args(l2_adjoint<true, false>) : args(l2_adjoint<false, false>);
}

extern "C" fb_launch_status fb_ci_rdm3_rebuild_adjoint(const wwr_stream stream, const int32_t n,
                                                       const int32_t tensors, const int32_t tensor,
                                                       const double *const x_bar,
                                                       double *const out_bar, double *const y_bar) {
  using namespace free_breakfast::ci::device;
  if (n < 1 || n > kMaxOneHopOrbitals || (tensors != 1 && tensors != 3) || tensor < 0 ||
      tensor >= tensors || x_bar == nullptr || out_bar == nullptr || y_bar == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  const int64_t nn = int64_t{n} * n;
  rdm3_rebuild_adjoint_out_kernel<<<capped(l2_row_count(true, nn) * nn), free_breakfast::kFourWarps,
                                    0, on>>>(n, tensors, tensor, x_bar, out_bar);
  if (const auto status = static_cast<fb_launch_status>(wwr_get_last_error());
      status != FB_LAUNCH_SUCCESS) {
    return status;
  }
  rdm3_commutator_adjoint_kernel<<<blocks(nn * nn), free_breakfast::kFourWarps, 0, on>>>(
      n, nn, x_bar, y_bar);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status
fb_ci_rdm3_traced_dm2_adjoint(const wwr_stream stream, const int32_t n, const int32_t electrons,
                              const int32_t tensors, const double *const dm2_bar,
                              double *const out_bar, double *const dm1_bar) {
  using namespace free_breakfast::ci::device;
  if (n < 1 || n > kMaxOneHopOrbitals || electrons < 0 || (tensors != 1 && tensors != 3) ||
      dm2_bar == nullptr || out_bar == nullptr || dm1_bar == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  const int64_t nn = int64_t{n} * n;
  if (electrons == 0) {
    zero_kernel<<<capped(nn), free_breakfast::kFourWarps, 0, on>>>(nn, dm1_bar);
    return static_cast<fb_launch_status>(wwr_get_last_error());
  }
  rdm3_trace_adjoint_kernel<<<capped(l2_row_count(true, nn) * n), free_breakfast::kFourWarps, 0,
                              on>>>(n, electrons, tensors, dm2_bar, out_bar);
  if (const auto status = static_cast<fb_launch_status>(wwr_get_last_error());
      status != FB_LAUNCH_SUCCESS) {
    return status;
  }
  rdm3_commutator_adjoint_kernel<<<blocks(nn), free_breakfast::kFourWarps, 0, on>>>(n, 1, dm2_bar,
                                                                                    dm1_bar);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status
fb_ci_rdm3_dm1_adjoint(const wwr_stream stream, const bool transpose, const int32_t n,
                       const int32_t n_alpha, const int32_t n_beta,
                       const uint64_t *const alpha_links, const int32_t alpha_per,
                       const uint64_t *const beta_links, const int32_t beta_per,
                       const double *const dm1_bar, const double *const v, double *const y) {
  using namespace free_breakfast::ci::device;
  if (n < 1 || n > kMaxOrbitals || n_alpha < 1 || n_beta < 1 || alpha_per < 0 || beta_per < 0 ||
      alpha_links == nullptr || beta_links == nullptr || dm1_bar == nullptr || v == nullptr ||
      y == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t items = int64_t{n_alpha} * n_beta * (static_cast<int64_t>(alpha_per) + beta_per);
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  if (transpose) {
    rdm3_dm1_adjoint_kernel<true><<<capped(items), free_breakfast::kFourWarps, 0, on>>>(
        n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, dm1_bar, v, y);
  } else {
    rdm3_dm1_adjoint_kernel<false><<<capped(items), free_breakfast::kFourWarps, 0, on>>>(
        n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, dm1_bar, v, y);
  }
  return static_cast<fb_launch_status>(wwr_get_last_error());
}
