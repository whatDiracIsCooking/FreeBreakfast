// The determinant CI's sigma on the device: the gather of D from c, the
// gather of σ from G, the diagonal of H, the 1-RDM's unpacking, and the
// symmetric layout's pack and unpack, with their launch wrappers (sigma.h).
// The contraction G = D W between the two gathers is one gemm, on the
// crate's side. Forked from cpp-final:src/ci/sigma/ci_sigma.cu, fp64 alone;
// one source for both backends -- nvcc under CUDA, clang -x hip under HIP.
//
// Both gathers are one thread per row, walking the row's α links (its β
// string held) and then its β links (its α string held). Adjacent threads are
// adjacent determinants, mostly sharing an α string, so the α walk reads c (or
// G) contiguously across a warp and every write to a column of D is
// coalesced. A thread owns its row, so nothing is atomic and the summation
// order is fixed.
//
// Both come in three shapes, a template on Shape: the full layout; the
// symmetric one, where a row is a triangle element (a, b), a >= b, and a link
// to a determinant below the triangle reads its mirror (ci_symmetric.h); and a
// restricted space (docs/rasscf.md, "The space"), where a row's determinant is
// found by a search over its space's block firsts and a link's target through
// the class-pair lookup of the space it reads, a target outside that space
// skipped. The full layout is the restricted one's single block, and keeps its
// own path, so a CAS's numbers do not move.
//
// Each gather also comes blocked, for a G too big to hold for a whole vector
// (sigma.h's fb_ci_gather_d_strings and fb_ci_sigma_from_g_strings): a string
// block is strings [first, first + count) of one spin against every string
// of the other, and the σ gather takes from one block's G only the links that
// block serves. A restricted space is not blocked.
//
// And each comes over a singlet's pivots alone (sigma.h's
// fb_ci_gather_d_pivots and fb_ci_sigma_from_g_pivots): a row is a pivot, D and
// G are held times its parity, and G at any other determinant is read through
// the singlets' tables (ci_singlets.h).
//
// Under sigma.h's extern "C", enqueue-only launch wrappers (docs/gpu_layer.md,
// "From bridge to C ABI"), so the status is the C ABI's wwr_get_last_error()
// and no vendor code crosses.

// Standard headers (via block_params.h and primitives.h) before the vendor
// runtime header, which under HIP must not precede libc++.
#include "block_params.h"
#include "primitives.h"

#include "ci_singlets.h"
#include "ci_space.h"
#include "ci_symmetric.h"
#include "sigma/sigma.h"

// item_blocks, after the standard headers.
#include "launch.cuh"

// The device-pass gate: #errors outside a CUDA or HIP device compile.
#include <device_guard.h>

#include <runtime.h>

namespace free_breakfast::ci::device {

using free_breakfast::device::item_blocks;
using free_breakfast::device::launched;

namespace {

// The most orbitals a string's uint64_t spans.
constexpr int32_t kMaxOrbitals = 64;

// One replacement, a†_p a_q |I> = sign |target>, decoded from its word
// (fb_ci::strings::Replacement::word): target in bits 0-31, sign an int16_t
// in bits 32-47, p in 48-55 and q in 56-63. Shifts, not a cast to a struct,
// so the decoding is the word's whatever the card's byte order.
struct Link {
  uint32_t target;
  int32_t sign;
  int32_t p;
  int32_t q;
};

__device__ Link decode(const uint64_t word) {
  return Link{static_cast<uint32_t>(word & 0xffffffffU),
              static_cast<int32_t>(static_cast<int16_t>((word >> 32) & 0xffffU)),
              static_cast<int32_t>((word >> 48) & 0xffU), static_cast<int32_t>(word >> 56)};
}

// One row's determinant (a, b): the triangle's element in the symmetric
// layout, the row's block's in a restricted space, else a n_beta + b. False
// when a restricted space's tables cannot place it.
template <Shape S>
__device__ bool place(const int32_t row, const int32_t n_alpha, const int32_t n_beta,
                      const fb_ci_space &space, int32_t &a, int32_t &b) {
  if constexpr (S == Shape::Symmetric) {
    triangle_strings(row, a, b);
  } else if constexpr (S == Shape::Restricted) {
    return place_in_blocks(space.row_pairs, space.n_row_pairs, row, n_alpha, n_beta, a, b);
  } else {
    a = row / n_beta;
    b = row % n_beta;
  }
  return true;
}

// The element of determinant (a, b) in the vector, and the factor its stored
// value is multiplied by for c(a, b): 1/√2 off the diagonal in the symmetric
// layout, where (a, b) below the triangle is its mirror. -1 when a
// restricted space does not hold it.
template <Shape S>
__device__ int64_t element(const int32_t a, const int32_t b, const int32_t n_beta,
                           const fb_ci_space &space, double &weight) {
  if constexpr (S == Shape::Symmetric) {
    weight = a == b ? 1.0 : kInvSqrt2;
    return static_cast<int64_t>(triangle(a, b));
  } else if constexpr (S == Shape::Restricted) {
    weight = 1.0;
    return read_element(space, a, b);
  } else {
    weight = 1.0;
    return (int64_t{a} * n_beta) + b;
  }
}

// For each of (a, b)'s links, f(element, pair, sign, weight): element is the
// linked determinant's in the vector, pair the packed (p, q) and weight the
// element's factor, as element() gives them. A link outside its set or the
// orbitals is skipped, and so is a target a restricted space does not hold,
// so a table's contents never index past a buffer.
template <Shape S, typename F>
__device__ void walk_links(const int32_t a, const int32_t b, const int32_t n, const int32_t n_alpha,
                           const int32_t n_beta, const uint64_t *const alpha_links,
                           const int32_t alpha_per, const uint64_t *const beta_links,
                           const int32_t beta_per, const fb_ci_space &space, F &&f) {
  double weight = 1.0;
  const uint64_t *const from_a = alpha_links + (static_cast<size_t>(a) * alpha_per);
  for (int32_t e = 0; e < alpha_per; ++e) {
    const Link l = decode(from_a[e]);
    if (l.target >= static_cast<uint32_t>(n_alpha) || l.p >= n || l.q >= n) {
      continue;
    }
    const int64_t at = element<S>(static_cast<int32_t>(l.target), b, n_beta, space, weight);
    if (at < 0) {
      continue;
    }
    f(static_cast<size_t>(at), static_cast<int32_t>(triangle(l.p, l.q)), l.sign, weight);
  }
  const uint64_t *const from_b = beta_links + (static_cast<size_t>(b) * beta_per);
  for (int32_t e = 0; e < beta_per; ++e) {
    const Link l = decode(from_b[e]);
    if (l.target >= static_cast<uint32_t>(n_beta) || l.p >= n || l.q >= n) {
      continue;
    }
    const int64_t at = element<S>(a, static_cast<int32_t>(l.target), n_beta, space, weight);
    if (at < 0) {
      continue;
    }
    f(static_cast<size_t>(at), static_cast<int32_t>(triangle(l.p, l.q)), l.sign, weight);
  }
}

// D of rows [row_begin, row_begin + rows): in the symmetric layout D_K is of
// c itself, each stored element times its weight, and with
// scale_off_diagonal an off-diagonal row is D_K times √2 (the 1-RDM's). Over
// a restricted space the rows are its row space's and c is over its read
// space.
template <Shape S>
__global__ void __launch_bounds__(kFourWarps)
    gather_d_kernel(const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                    const uint64_t *const alpha_links, const int32_t alpha_per,
                    const uint64_t *const beta_links, const int32_t beta_per,
                    const fb_ci_space space, const int32_t row_begin, const int32_t rows,
                    const bool scale_off_diagonal, const double *const c, double *const d) {
  const int64_t r = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (r >= rows) {
    return;
  }
  int32_t a = 0;
  int32_t b = 0;
  if (!place<S>(row_begin + static_cast<int32_t>(r), n_alpha, n_beta, space, a, b)) {
    return;
  }
  const double scale = S == Shape::Symmetric && scale_off_diagonal && a != b ? kSqrt2 : 1.0;
  // α and β links can name the same pair, so the row accumulates: at most
  // one link of each spin a pair, since E_vw and E_wv cannot both act on a
  // string.
  double *const d_row = d + r;
  const auto ld = static_cast<size_t>(rows);
  walk_links<S>(a, b, n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, space,
                [&](const size_t at, const int32_t pair, const int32_t sign, const double weight) {
                  d_row[static_cast<size_t>(pair) * ld] +=
                      static_cast<double>(sign) * (scale * (weight * c[at]));
                });
}

// σ from G. In the symmetric layout G_J of a J below the triangle is G of its
// mirror, since c, and so D and G, are symmetric under the swap; σ_I is
// stored times √2 off the diagonal, and c_I's own scaling cancels in e_core's
// term. Over a restricted space the rows are the space's and G is over the
// read space's rows, the extended space's, I's own among them.
template <Shape S>
__global__ void __launch_bounds__(kFourWarps)
    sigma_from_g_kernel(const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                        const int32_t rows, const uint64_t *const alpha_links,
                        const int32_t alpha_per, const uint64_t *const beta_links,
                        const int32_t beta_per, const fb_ci_space space, const double e_core,
                        const double *const c, const double *const g, double *const sigma) {
  const int64_t r = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (r >= rows) {
    return;
  }
  const auto row = static_cast<size_t>(r);
  auto ld = static_cast<size_t>(rows);
  auto own = row;
  const auto n_pairs = math::triangle_len(static_cast<size_t>(n));
  int32_t a = 0;
  int32_t b = 0;
  if (!place<S>(static_cast<int32_t>(r), n_alpha, n_beta, space, a, b)) {
    return;
  }
  if constexpr (S == Shape::Restricted) {
    // The space's determinants are the extended space's, so I has a row of
    // G; tables that say otherwise give e_core's term alone.
    const int64_t at = read_element(space, a, b);
    if (at < 0) {
      sigma[row] = e_core * c[row];
      return;
    }
    ld = static_cast<size_t>(space.read_dimension);
    own = static_cast<size_t>(at);
  }
  // <I|E_qp|J> = <J|E_pq|I> = s for each of I's own links (p, q, J, s), and G
  // is symmetric in its pair, so I's links reach every G_J[tu] σ_I takes.
  double sum = g[(n_pairs * ld) + own];
  walk_links<S>(a, b, n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, space,
                [&](const size_t at, const int32_t pair, const int32_t sign, const double) {
                  sum += static_cast<double>(sign) * g[(static_cast<size_t>(pair) * ld) + at];
                });
  if constexpr (S == Shape::Symmetric) {
    sigma[row] = (e_core * c[row]) + (a == b ? sum : kSqrt2 * sum);
  } else {
    sigma[row] = (e_core * c[row]) + sum;
  }
}

// A string block's row r: major string first + r / n_minor of the block's
// spin (β with beta_major, else α) against minor string r % n_minor of the
// other, as the determinant (a, b).
__device__ void block_strings(const int32_t r, const int32_t first, const int32_t n_minor,
                              const bool beta_major, int32_t &a, int32_t &b) {
  const int32_t major = first + (r / n_minor);
  const int32_t minor = r % n_minor;
  a = beta_major ? minor : major;
  b = beta_major ? major : minor;
}

// D of rows [row_begin, row_begin + rows) of a string block: gather_d_kernel's
// sum, a row's determinant the block's (block_strings). In the symmetric
// layout it is an unpacked determinant of either order, c read through the
// mirror, and D is unscaled.
template <Shape S>
__global__ void __launch_bounds__(kFourWarps)
    gather_d_strings_kernel(const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                            const uint64_t *const alpha_links, const int32_t alpha_per,
                            const uint64_t *const beta_links, const int32_t beta_per,
                            const bool beta_major, const int32_t first, const int32_t n_minor,
                            const int32_t row_begin, const int32_t rows, const double *const c,
                            double *const d) {
  const int64_t r = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (r >= rows) {
    return;
  }
  int32_t a = 0;
  int32_t b = 0;
  block_strings(row_begin + static_cast<int32_t>(r), first, n_minor, beta_major, a, b);
  double *const d_row = d + r;
  const auto ld = static_cast<size_t>(rows);
  const fb_ci_space none{};
  walk_links<S>(a, b, n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, none,
                [&](const size_t at, const int32_t pair, const int32_t sign, const double weight) {
                  d_row[static_cast<size_t>(pair) * ld] +=
                      static_cast<double>(sign) * (weight * c[at]);
                });
}

// σ's share from one string block's G, added to sigma: a row (a, b) takes
// its β links, which reach (a, b'), and with them e_core c and the
// one-electron term, from the block holding a; its α links, which reach
// (a', b), from the block holding b. G's row of (x, y), x in the block, is
// (x - first) n_minor + y, so both reads have one form. In the full layout an
// α block serves only β links and a β block only α links, and the threads
// are the block's rows; in the symmetric layout G of (a', b) is G of its
// mirror (b, a'), so one block of the one set serves both, and the threads
// are the triangle's rows from (first, 0) on, each taking what the block
// serves it. A link outside its set or the orbitals is skipped, as
// walk_links skips it.
template <Shape S>
__global__ void __launch_bounds__(kFourWarps)
    sigma_from_g_strings_kernel(const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                                const uint64_t *const alpha_links, const int32_t alpha_per,
                                const uint64_t *const beta_links, const int32_t beta_per,
                                const bool beta_major, const int32_t first, const int32_t count,
                                const int32_t rows, const double e_core, const double *const c,
                                const double *const g, double *const sigma) {
  const int64_t r = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (r >= rows) {
    return;
  }
  const int32_t n_minor = beta_major ? n_alpha : n_beta;
  int32_t a = 0;
  int32_t b = 0;
  size_t at = 0;
  bool beta_part = false;
  bool alpha_part = false;
  if constexpr (S == Shape::Symmetric) {
    at = math::lower_index(static_cast<size_t>(first), static_cast<size_t>(r));
    triangle_strings(static_cast<int32_t>(at), a, b);
    beta_part = a < first + count;
    alpha_part = b >= first && b < first + count;
    if (!beta_part && !alpha_part) {
      return;
    }
  } else {
    block_strings(static_cast<int32_t>(r), first, n_minor, beta_major, a, b);
    at = (static_cast<size_t>(a) * static_cast<size_t>(n_beta)) + static_cast<size_t>(b);
    beta_part = !beta_major;
    alpha_part = beta_major;
  }
  const auto ld = static_cast<size_t>(count) * static_cast<size_t>(n_minor);
  const auto g_at = [&](const size_t pair, const int32_t x, const int32_t y) {
    const size_t row =
        (static_cast<size_t>(x - first) * static_cast<size_t>(n_minor)) + static_cast<size_t>(y);
    return g[(pair * ld) + row];
  };
  const auto n_pairs = math::triangle_len(static_cast<size_t>(n));
  // As sigma_from_g_kernel: <I|E_qp|J> = s for each of I's own links.
  double sum = 0.0;
  if (beta_part) {
    sum += g_at(n_pairs, a, b);
    const uint64_t *const from_b = beta_links + (static_cast<size_t>(b) * beta_per);
    for (int32_t e = 0; e < beta_per; ++e) {
      const Link l = decode(from_b[e]);
      if (l.target >= static_cast<uint32_t>(n_beta) || l.p >= n || l.q >= n) {
        continue;
      }
      sum +=
          static_cast<double>(l.sign) * g_at(triangle(l.p, l.q), a, static_cast<int32_t>(l.target));
    }
  }
  if (alpha_part) {
    const uint64_t *const from_a = alpha_links + (static_cast<size_t>(a) * alpha_per);
    for (int32_t e = 0; e < alpha_per; ++e) {
      const Link l = decode(from_a[e]);
      if (l.target >= static_cast<uint32_t>(n_alpha) || l.p >= n || l.q >= n) {
        continue;
      }
      sum +=
          static_cast<double>(l.sign) * g_at(triangle(l.p, l.q), b, static_cast<int32_t>(l.target));
    }
  }
  if constexpr (S == Shape::Symmetric) {
    if (a != b) {
      sum *= kSqrt2;
    }
  }
  sigma[at] += beta_part ? (e_core * c[at]) + sum : sum;
}

// D of pivots [row_begin, row_begin + rows) of a singlet: gather_d_kernel's
// symmetric sum at the pivot's determinant, times the pivot's parity.
__global__ void __launch_bounds__(kFourWarps)
    gather_d_pivots_kernel(const int32_t n, const int32_t n_strings, const uint64_t *const links,
                           const int32_t per, const int32_t n_rows, const uint64_t *const pivots,
                           const int32_t row_begin, const int32_t rows, const double *const c,
                           double *const d) {
  const int64_t r = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (r >= rows) {
    return;
  }
  const uint64_t word = pivots[row_begin + r];
  if (low(word) >= static_cast<uint32_t>(n_rows)) {
    return;
  }
  int32_t a = 0;
  int32_t b = 0;
  triangle_strings(static_cast<int32_t>(low(word)), a, b);
  const double scale = parity(word);
  double *const d_row = d + r;
  const auto ld = static_cast<size_t>(rows);
  const fb_ci_space none{};
  walk_links<Shape::Symmetric>(
      a, b, n, n_strings, n_strings, links, per, links, per, none,
      [&](const size_t at, const int32_t pair, const int32_t sign, const double weight) {
        d_row[static_cast<size_t>(pair) * ld] +=
            static_cast<double>(sign) * (scale * (weight * c[at]));
      });
}

// A singlet's σ at its pivots from G there: sigma_from_g_kernel's symmetric
// sum at the pivot's determinant, each G_J interpolated from its own
// configuration's pivots. σ is written at the pivots' elements alone.
__global__ void __launch_bounds__(kFourWarps)
    sigma_from_g_pivots_kernel(const int32_t n, const int32_t n_strings,
                               const uint64_t *const links, const int32_t per,
                               const SingletTables tables, const double e_core,
                               const double *const c, const double *const g, double *const sigma) {
  const int64_t r = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (r >= tables.n_pivots) {
    return;
  }
  const uint64_t word = tables.pivots[r];
  const size_t row = low(word);
  if (row >= static_cast<size_t>(tables.n_rows)) {
    return;
  }
  int32_t a = 0;
  int32_t b = 0;
  triangle_strings(static_cast<int32_t>(row), a, b);
  const auto ld = static_cast<size_t>(tables.n_pivots);
  const auto n_pairs = math::triangle_len(static_cast<size_t>(n));
  double sum = parity(word) * g[(n_pairs * ld) + static_cast<size_t>(r)];
  const fb_ci_space none{};
  walk_links<Shape::Symmetric>(
      a, b, n, n_strings, n_strings, links, per, links, per, none,
      [&](const size_t at, const int32_t pair, const int32_t sign, const double) {
        const double *const column = g + (static_cast<size_t>(pair) * ld);
        sum += static_cast<double>(sign) *
               interpolate(tables, at, [&](const size_t pivot) { return column[pivot]; });
      });
  sigma[row] = (e_core * c[row]) + (a == b ? sum : kSqrt2 * sum);
}

// Whether spin orbital s (orbital s % n, α for s < n) is occupied.
__device__ bool occupied(const uint64_t alpha, const uint64_t beta, const int32_t n,
                         const int32_t s) {
  return s < n ? ((alpha >> s) & 1U) != 0 : ((beta >> (s - n)) & 1U) != 0;
}

// One thread a determinant: every one of the full layout, or the rows of a
// restricted space's row blocks, rows of them.
template <Shape S>
__global__ void __launch_bounds__(kFourWarps)
    diagonal_kernel(const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                    const uint64_t *const strings_alpha, const uint64_t *const strings_beta,
                    const fb_ci_space space, const int64_t rows, const double e_core,
                    const double *const terms, double *const diagonal) {
  const int64_t det = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (det >= rows) {
    return;
  }
  int32_t a = 0;
  int32_t b = 0;
  if constexpr (S == Shape::Restricted) {
    if (!place<S>(static_cast<int32_t>(det), n_alpha, n_beta, space, a, b)) {
      return;
    }
  } else {
    a = static_cast<int32_t>(det / n_beta);
    b = static_cast<int32_t>(det % n_beta);
  }
  const uint64_t sa = strings_alpha[a];
  const uint64_t sb = strings_beta[b];
  const auto m = static_cast<size_t>(n);
  const double *const coulomb = terms + m;
  const double *const exchange = terms + m + (m * m);
  // The one-electron terms over the occupied spin orbitals ascending, then
  // the pairs x < y in the same order.
  double sum = e_core;
  for (int32_t x = 0; x < 2 * n; ++x) {
    if (occupied(sa, sb, n, x)) {
      sum += terms[x % n];
    }
  }
  for (int32_t x = 0; x < 2 * n; ++x) {
    if (!occupied(sa, sb, n, x)) {
      continue;
    }
    const auto i = static_cast<size_t>(x % n);
    for (int32_t y = x + 1; y < 2 * n; ++y) {
      if (!occupied(sa, sb, n, y)) {
        continue;
      }
      const auto j = static_cast<size_t>(y % n);
      sum += coulomb[(i * m) + j];
      if ((x < n) == (y < n)) {
        sum -= exchange[(i * m) + j];
      }
    }
  }
  diagonal[det] = sum;
}

__global__ void __launch_bounds__(kFourWarps)
    unpack_rdm1_kernel(const int32_t n, const double *const packed, double *const gamma) {
  const int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (at >= static_cast<int64_t>(n) * n) {
    return;
  }
  const auto t = static_cast<int32_t>(at / n);
  const auto u = static_cast<int32_t>(at % n);
  // An off-diagonal packed entry is γ_tu + γ_ut = 2 γ_tu.
  const double x = packed[triangle(t, u)];
  gamma[at] = t == u ? x : 0.5 * x;
}

__global__ void __launch_bounds__(kFourWarps)
    unpack_kernel(const int32_t n_strings, const int64_t elements, const double *const x,
                  double *const y) {
  const int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (at >= elements) {
    return;
  }
  const int64_t dim = static_cast<int64_t>(n_strings) * n_strings;
  const int64_t column = at / dim;
  const auto det = static_cast<int32_t>(at - (column * dim));
  const int32_t a = det / n_strings;
  const int32_t b = det % n_strings;
  const size_t packed = math::triangle_len(static_cast<size_t>(n_strings));
  const double stored = x[(static_cast<size_t>(column) * packed) + triangle(a, b)];
  y[at] = a == b ? stored : kInvSqrt2 * stored;
}

// One thread per triangle element of one column: x is k full vectors of
// n_strings², y the packed ones.
__global__ void __launch_bounds__(kFourWarps)
    pack_kernel(const int32_t n_strings, const int64_t elements, const double *const x,
                double *const y) {
  const int64_t at = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (at >= elements) {
    return;
  }
  const int64_t packed = math::triangle_len(static_cast<int64_t>(n_strings));
  const int64_t column = at / packed;
  int32_t a = 0;
  int32_t b = 0;
  triangle_strings(static_cast<int32_t>(at - (column * packed)), a, b);
  const double *const v = x + (static_cast<size_t>(column) * static_cast<size_t>(n_strings) *
                               static_cast<size_t>(n_strings));
  const size_t ab =
      (static_cast<size_t>(a) * static_cast<size_t>(n_strings)) + static_cast<size_t>(b);
  const size_t ba =
      (static_cast<size_t>(b) * static_cast<size_t>(n_strings)) + static_cast<size_t>(a);
  // unpack's adjoint: √2 times the mean of (a, b) and its mirror.
  y[at] = a == b ? v[ab] : kInvSqrt2 * (v[ab] + v[ba]);
}

// The orbitals and the two sets' counts every table wrapper takes, and the
// one set the symmetric layout asks for.
bool shape_ok(const bool symmetric, const int32_t n, const int32_t n_alpha, const int32_t n_beta) {
  return n >= 1 && n <= kMaxOrbitals && n_alpha >= 1 && n_beta >= 1 &&
         (!symmetric || n_alpha == n_beta);
}

// The rows of a vector in the layout: its every determinant, or the
// triangle's. Under 2^63 for counts under 2^31.
int64_t vector_rows(const bool symmetric, const int32_t n_alpha, const int32_t n_beta) {
  return symmetric ? math::triangle_len(static_cast<int64_t>(n_alpha))
                   : static_cast<int64_t>(n_alpha) * n_beta;
}

// A string block the two block wrappers take: its spin's strings and the
// other's, n_major and n_minor, hold it, and its count n_minor rows fit an
// int32_t, so a block row's index does.
bool block_ok(const bool symmetric, const bool beta_major, const int32_t n_alpha,
              const int32_t n_beta, const int32_t first, const int32_t count) {
  const int32_t n_major = beta_major ? n_beta : n_alpha;
  const int32_t n_minor = beta_major ? n_alpha : n_beta;
  return !(symmetric && beta_major) && first >= 0 && count >= 1 &&
         int64_t{first} + count <= n_major && int64_t{count} * n_minor <= int64_t{0x7fffffff};
}

} // namespace

extern "C" fb_launch_status
fb_ci_gather_d(const wwr_stream stream, const bool symmetric, const int32_t n,
               const int32_t n_alpha, const int32_t n_beta, const uint64_t *const alpha_links,
               const int32_t alpha_per, const uint64_t *const beta_links, const int32_t beta_per,
               const fb_ci_space *const space, const int32_t row_begin, const int32_t rows,
               const bool scale_off_diagonal, const double *const c, double *const d) {
  Shape shape = Shape::Full;
  if (!shape_ok(symmetric, n, n_alpha, n_beta) || !shape_of(symmetric, space, shape) ||
      alpha_per < 0 || beta_per < 0 || row_begin < 0 || rows < 0 ||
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
    gather_d_kernel<Shape::Restricted><<<item_blocks(rows), free_breakfast::kFourWarps, 0, on>>>(
        n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, tables, row_begin, rows,
        scale_off_diagonal, c, d);
  } else if (shape == Shape::Symmetric) {
    gather_d_kernel<Shape::Symmetric><<<item_blocks(rows), free_breakfast::kFourWarps, 0, on>>>(
        n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, tables, row_begin, rows,
        scale_off_diagonal, c, d);
  } else {
    gather_d_kernel<Shape::Full><<<item_blocks(rows), free_breakfast::kFourWarps, 0, on>>>(
        n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, tables, row_begin, rows,
        scale_off_diagonal, c, d);
  }
  return launched();
}

extern "C" fb_launch_status
fb_ci_sigma_from_g(const wwr_stream stream, const bool symmetric, const int32_t n,
                   const int32_t n_alpha, const int32_t n_beta, const uint64_t *const alpha_links,
                   const int32_t alpha_per, const uint64_t *const beta_links,
                   const int32_t beta_per, const fb_ci_space *const space, const double e_core,
                   const double *const c, const double *const g, double *const sigma) {
  Shape shape = Shape::Full;
  if (!shape_ok(symmetric, n, n_alpha, n_beta) || !shape_of(symmetric, space, shape) ||
      alpha_per < 0 || beta_per < 0 || alpha_links == nullptr || beta_links == nullptr ||
      c == nullptr || g == nullptr || sigma == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t rows =
      space != nullptr ? int64_t{space->row_dimension} : vector_rows(symmetric, n_alpha, n_beta);
  if (rows > int64_t{0x7fffffff}) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (rows == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  const fb_ci_space tables = space != nullptr ? *space : fb_ci_space{};
  if (shape == Shape::Restricted) {
    sigma_from_g_kernel<Shape::Restricted>
        <<<item_blocks(rows), free_breakfast::kFourWarps, 0, on>>>(
            n, n_alpha, n_beta, static_cast<int32_t>(rows), alpha_links, alpha_per, beta_links,
            beta_per, tables, e_core, c, g, sigma);
  } else if (shape == Shape::Symmetric) {
    sigma_from_g_kernel<Shape::Symmetric><<<item_blocks(rows), free_breakfast::kFourWarps, 0, on>>>(
        n, n_alpha, n_beta, static_cast<int32_t>(rows), alpha_links, alpha_per, beta_links,
        beta_per, tables, e_core, c, g, sigma);
  } else {
    sigma_from_g_kernel<Shape::Full><<<item_blocks(rows), free_breakfast::kFourWarps, 0, on>>>(
        n, n_alpha, n_beta, static_cast<int32_t>(rows), alpha_links, alpha_per, beta_links,
        beta_per, tables, e_core, c, g, sigma);
  }
  return launched();
}

extern "C" fb_launch_status
fb_ci_gather_d_strings(const wwr_stream stream, const bool symmetric, const bool beta_major,
                       const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                       const uint64_t *const alpha_links, const int32_t alpha_per,
                       const uint64_t *const beta_links, const int32_t beta_per,
                       const int32_t first, const int32_t count, const int32_t row_begin,
                       const int32_t rows, const double *const c, double *const d) {
  if (!shape_ok(symmetric, n, n_alpha, n_beta) ||
      !block_ok(symmetric, beta_major, n_alpha, n_beta, first, count) || alpha_per < 0 ||
      beta_per < 0 || row_begin < 0 || rows < 0 ||
      int64_t{row_begin} + rows > int64_t{count} * (beta_major ? n_alpha : n_beta) ||
      alpha_links == nullptr || beta_links == nullptr || c == nullptr || d == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (rows == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  const int32_t n_minor = beta_major ? n_alpha : n_beta;
  if (symmetric) {
    gather_d_strings_kernel<Shape::Symmetric>
        <<<item_blocks(rows), free_breakfast::kFourWarps, 0, on>>>(
            n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, beta_major, first,
            n_minor, row_begin, rows, c, d);
  } else {
    gather_d_strings_kernel<Shape::Full><<<item_blocks(rows), free_breakfast::kFourWarps, 0, on>>>(
        n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, beta_major, first,
        n_minor, row_begin, rows, c, d);
  }
  return launched();
}

extern "C" fb_launch_status
fb_ci_sigma_from_g_strings(const wwr_stream stream, const bool symmetric, const bool beta_major,
                           const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                           const uint64_t *const alpha_links, const int32_t alpha_per,
                           const uint64_t *const beta_links, const int32_t beta_per,
                           const int32_t first, const int32_t count, const double e_core,
                           const double *const c, const double *const g, double *const sigma) {
  if (!shape_ok(symmetric, n, n_alpha, n_beta) ||
      !block_ok(symmetric, beta_major, n_alpha, n_beta, first, count) || alpha_per < 0 ||
      beta_per < 0 || vector_rows(symmetric, n_alpha, n_beta) > int64_t{0x7fffffff} ||
      alpha_links == nullptr || beta_links == nullptr || c == nullptr || g == nullptr ||
      sigma == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  // The block's rows, or in the symmetric layout the triangle's from
  // (first, 0) on.
  const int64_t rows = symmetric ? vector_rows(true, n_alpha, n_beta) -
                                       math::triangle_len(static_cast<int64_t>(first))
                                 : int64_t{count} * (beta_major ? n_alpha : n_beta);
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  if (symmetric) {
    sigma_from_g_strings_kernel<Shape::Symmetric>
        <<<item_blocks(rows), free_breakfast::kFourWarps, 0, on>>>(
            n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, beta_major, first,
            count, static_cast<int32_t>(rows), e_core, c, g, sigma);
  } else {
    sigma_from_g_strings_kernel<Shape::Full>
        <<<item_blocks(rows), free_breakfast::kFourWarps, 0, on>>>(
            n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, beta_major, first,
            count, static_cast<int32_t>(rows), e_core, c, g, sigma);
  }
  return launched();
}

extern "C" fb_launch_status
fb_ci_gather_d_pivots(const wwr_stream stream, const int32_t n, const int32_t n_strings,
                      const uint64_t *const links, const int32_t per, const int32_t n_pivots,
                      const uint64_t *const pivots, const int32_t row_begin, const int32_t rows,
                      const double *const c, double *const d) {
  if (!shape_ok(true, n, n_strings, n_strings) || per < 0 || n_pivots < 0 || row_begin < 0 ||
      rows < 0 || int64_t{row_begin} + rows > n_pivots ||
      vector_rows(true, n_strings, n_strings) > int64_t{0x7fffffff} || links == nullptr ||
      pivots == nullptr || c == nullptr || d == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (rows == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  const auto n_rows = static_cast<int32_t>(vector_rows(true, n_strings, n_strings));
  gather_d_pivots_kernel<<<item_blocks(rows), free_breakfast::kFourWarps, 0,
                           static_cast<::wwr::wwrStream_t>(stream)>>>(
      n, n_strings, links, per, n_rows, pivots, row_begin, rows, c, d);
  return launched();
}

extern "C" fb_launch_status fb_ci_sigma_from_g_pivots(
    const wwr_stream stream, const int32_t n, const int32_t n_strings, const uint64_t *const links,
    const int32_t per, const int32_t n_rows, const uint64_t *const rows, const int32_t n_pivots,
    const uint64_t *const pivots, const int32_t n_patterns, const uint64_t *const patterns,
    const int32_t n_entries, const uint64_t *const entries, const double e_core,
    const double *const c, const double *const g, double *const sigma) {
  const SingletTables tables{n_rows,     rows,     n_pivots,  pivots,
                             n_patterns, patterns, n_entries, entries};
  if (!shape_ok(true, n, n_strings, n_strings) || per < 0 || !tables_ok(tables) ||
      n_rows != vector_rows(true, n_strings, n_strings) || links == nullptr || c == nullptr ||
      g == nullptr || sigma == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (n_pivots == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  sigma_from_g_pivots_kernel<<<item_blocks(n_pivots), free_breakfast::kFourWarps, 0,
                               static_cast<::wwr::wwrStream_t>(stream)>>>(
      n, n_strings, links, per, tables, e_core, c, g, sigma);
  return launched();
}

extern "C" fb_launch_status fb_ci_diagonal(const wwr_stream stream, const int32_t n,
                                           const int32_t n_alpha, const int32_t n_beta,
                                           const uint64_t *const strings_alpha,
                                           const uint64_t *const strings_beta,
                                           const fb_ci_space *const space, const double e_core,
                                           const double *const terms, double *const diagonal) {
  Shape shape = Shape::Full;
  if (!shape_ok(false, n, n_alpha, n_beta) || !shape_of(false, space, shape) ||
      strings_alpha == nullptr || strings_beta == nullptr || terms == nullptr ||
      diagonal == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t dets =
      space != nullptr ? int64_t{space->row_dimension} : vector_rows(false, n_alpha, n_beta);
  if (dets == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  const uint32_t grid = item_blocks(dets);
  if (grid == 0) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  if (shape == Shape::Restricted) {
    diagonal_kernel<Shape::Restricted><<<grid, free_breakfast::kFourWarps, 0, on>>>(
        n, n_alpha, n_beta, strings_alpha, strings_beta, *space, dets, e_core, terms, diagonal);
  } else {
    diagonal_kernel<Shape::Full><<<grid, free_breakfast::kFourWarps, 0, on>>>(
        n, n_alpha, n_beta, strings_alpha, strings_beta, fb_ci_space{}, dets, e_core, terms,
        diagonal);
  }
  return launched();
}

extern "C" fb_launch_status fb_ci_unpack_rdm1(const wwr_stream stream, const int32_t n,
                                              const double *const packed, double *const gamma) {
  if (n < 1 || n > kMaxOrbitals || packed == nullptr || gamma == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  unpack_rdm1_kernel<<<item_blocks(int64_t{n} * n), free_breakfast::kFourWarps, 0,
                       static_cast<::wwr::wwrStream_t>(stream)>>>(n, packed, gamma);
  return launched();
}

extern "C" fb_launch_status fb_ci_unpack(const wwr_stream stream, const int32_t n_strings,
                                         const int32_t k, const double *const x, double *const y) {
  if (n_strings < 1 || k < 0 || x == nullptr || y == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t elements = int64_t{n_strings} * n_strings * k;
  if (elements == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  const uint32_t grid = item_blocks(elements);
  if (grid == 0) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  unpack_kernel<<<grid, free_breakfast::kFourWarps, 0, static_cast<::wwr::wwrStream_t>(stream)>>>(
      n_strings, elements, x, y);
  return launched();
}

extern "C" fb_launch_status fb_ci_pack(const wwr_stream stream, const int32_t n_strings,
                                       const int32_t k, const double *const x, double *const y) {
  if (n_strings < 1 || k < 0 || x == nullptr || y == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t elements = math::triangle_len(int64_t{n_strings}) * k;
  if (elements == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  const uint32_t grid = item_blocks(elements);
  if (grid == 0) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  pack_kernel<<<grid, free_breakfast::kFourWarps, 0, static_cast<::wwr::wwrStream_t>(stream)>>>(
      n_strings, elements, x, y);
  return launched();
}

} // namespace free_breakfast::ci::device
