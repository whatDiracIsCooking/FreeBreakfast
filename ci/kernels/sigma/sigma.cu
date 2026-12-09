// The determinant CI's sigma on the device: the gather of D from c, the
// gather of σ from G, the diagonal of H, the 1-RDM's unpacking, and the
// symmetric layout's pack and unpack, with their launch wrappers (sigma.h).
// The contraction G = D W between the two gathers is one gemm, on the
// crate's side. Forked from cpp-final:src/ci/sigma/ci_sigma.cu, fp64 alone
// and without its string blocks; one source for both backends -- nvcc under
// CUDA, clang -x hip under HIP.
//
// Both gathers are one thread per row, walking the row's α links (its β
// string held) and then its β links (its α string held). Adjacent threads are
// adjacent determinants, mostly sharing an α string, so the α walk reads c (or
// G) contiguously across a warp and every write to a column of D is
// coalesced. A thread owns its row, so nothing is atomic and the summation
// order is fixed.
//
// Both come in the two layouts, as a template on Symmetric: in the symmetric
// one a row is a triangle element (a, b), a >= b, and a link to a determinant
// below the triangle reads its mirror (ci_symmetric.h).
//
// Under sigma.h's extern "C", enqueue-only launch wrappers (docs/gpu_layer.md,
// "From bridge to C ABI"), so the status is the C ABI's wwr_get_last_error()
// and no vendor code crosses.

// Standard headers (via block_params.h and primitives.h) before the vendor
// runtime header, which under HIP must not precede libc++.
#include "block_params.h"
#include "primitives.h"

#include "ci_symmetric.h"
#include "sigma/sigma.h"

// wwr_get_last_error(): the launch status, already mapped onto wwr_status.
#include "runtime_api/wwr_capi_runtime_api.h"

// The device-pass gate: #errors outside a CUDA or HIP device compile.
#include <device_guard.h>

#include <runtime.h>

namespace free_breakfast::ci::device {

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
// layout, else a n_beta + b.
template <bool Symmetric>
__device__ void place(const int32_t row, const int32_t n_beta, int32_t &a, int32_t &b) {
  if constexpr (Symmetric) {
    triangle_strings(row, a, b);
  } else {
    a = row / n_beta;
    b = row % n_beta;
  }
}

// The element of determinant (a, b) in the vector, and the factor its stored
// value is multiplied by for c(a, b): 1/√2 off the diagonal in the symmetric
// layout, where (a, b) below the triangle is its mirror.
template <bool Symmetric>
__device__ size_t element(const int32_t a, const int32_t b, const int32_t n_beta, double &weight) {
  if constexpr (Symmetric) {
    weight = a == b ? 1.0 : kInvSqrt2;
    return triangle(a, b);
  } else {
    weight = 1.0;
    return (static_cast<size_t>(a) * static_cast<size_t>(n_beta)) + static_cast<size_t>(b);
  }
}

// For each of (a, b)'s links, f(element, pair, sign, weight): element is the
// linked determinant's in the vector, pair the packed (p, q) and weight the
// element's factor, as element() gives them. A link outside its set or the
// orbitals is skipped, so a table's contents never index past a buffer.
template <bool Symmetric, typename F>
__device__ void walk_links(const int32_t a, const int32_t b, const int32_t n, const int32_t n_alpha,
                           const int32_t n_beta, const uint64_t *const alpha_links,
                           const int32_t alpha_per, const uint64_t *const beta_links,
                           const int32_t beta_per, F &&f) {
  double weight = 1.0;
  const uint64_t *const from_a = alpha_links + (static_cast<size_t>(a) * alpha_per);
  for (int32_t e = 0; e < alpha_per; ++e) {
    const Link l = decode(from_a[e]);
    if (l.target >= static_cast<uint32_t>(n_alpha) || l.p >= n || l.q >= n) {
      continue;
    }
    const size_t at = element<Symmetric>(static_cast<int32_t>(l.target), b, n_beta, weight);
    f(at, static_cast<int32_t>(triangle(l.p, l.q)), l.sign, weight);
  }
  const uint64_t *const from_b = beta_links + (static_cast<size_t>(b) * beta_per);
  for (int32_t e = 0; e < beta_per; ++e) {
    const Link l = decode(from_b[e]);
    if (l.target >= static_cast<uint32_t>(n_beta) || l.p >= n || l.q >= n) {
      continue;
    }
    const size_t at = element<Symmetric>(a, static_cast<int32_t>(l.target), n_beta, weight);
    f(at, static_cast<int32_t>(triangle(l.p, l.q)), l.sign, weight);
  }
}

// D of rows [row_begin, row_begin + rows): in the symmetric layout D_K is of
// c itself, each stored element times its weight, and with
// scale_off_diagonal an off-diagonal row is D_K times √2 (the 1-RDM's).
template <bool Symmetric>
__global__ void __launch_bounds__(kFourWarps)
    gather_d_kernel(const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                    const uint64_t *const alpha_links, const int32_t alpha_per,
                    const uint64_t *const beta_links, const int32_t beta_per,
                    const int32_t row_begin, const int32_t rows, const bool scale_off_diagonal,
                    const double *const c, double *const d) {
  const int64_t r = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (r >= rows) {
    return;
  }
  int32_t a = 0;
  int32_t b = 0;
  place<Symmetric>(row_begin + static_cast<int32_t>(r), n_beta, a, b);
  const double scale = Symmetric && scale_off_diagonal && a != b ? kSqrt2 : 1.0;
  // α and β links can name the same pair, so the row accumulates: at most
  // one link of each spin a pair, since E_vw and E_wv cannot both act on a
  // string.
  double *const d_row = d + r;
  const auto ld = static_cast<size_t>(rows);
  walk_links<Symmetric>(
      a, b, n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per,
      [&](const size_t at, const int32_t pair, const int32_t sign, const double weight) {
        d_row[static_cast<size_t>(pair) * ld] +=
            static_cast<double>(sign) * (scale * (weight * c[at]));
      });
}

// σ from G. In the symmetric layout G_J of a J below the triangle is G of its
// mirror, since c, and so D and G, are symmetric under the swap; σ_I is
// stored times √2 off the diagonal, and c_I's own scaling cancels in e_core's
// term.
template <bool Symmetric>
__global__ void __launch_bounds__(kFourWarps)
    sigma_from_g_kernel(const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                        const int32_t rows, const uint64_t *const alpha_links,
                        const int32_t alpha_per, const uint64_t *const beta_links,
                        const int32_t beta_per, const double e_core, const double *const c,
                        const double *const g, double *const sigma) {
  const int64_t r = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (r >= rows) {
    return;
  }
  const auto row = static_cast<size_t>(r);
  const auto ld = static_cast<size_t>(rows);
  const auto n_pairs = static_cast<size_t>(n) * static_cast<size_t>(n + 1) / 2;
  int32_t a = 0;
  int32_t b = 0;
  place<Symmetric>(static_cast<int32_t>(r), n_beta, a, b);
  // <I|E_qp|J> = <J|E_pq|I> = s for each of I's own links (p, q, J, s), and G
  // is symmetric in its pair, so I's links reach every G_J[tu] σ_I takes.
  double sum = g[(n_pairs * ld) + row];
  walk_links<Symmetric>(a, b, n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per,
                        [&](const size_t at, const int32_t pair, const int32_t sign, const double) {
                          sum +=
                              static_cast<double>(sign) * g[(static_cast<size_t>(pair) * ld) + at];
                        });
  if constexpr (Symmetric) {
    sigma[row] = (e_core * c[row]) + (a == b ? sum : kSqrt2 * sum);
  } else {
    sigma[row] = (e_core * c[row]) + sum;
  }
}

// Whether spin orbital s (orbital s % n, α for s < n) is occupied.
__device__ bool occupied(const uint64_t alpha, const uint64_t beta, const int32_t n,
                         const int32_t s) {
  return s < n ? ((alpha >> s) & 1U) != 0 : ((beta >> (s - n)) & 1U) != 0;
}

__global__ void __launch_bounds__(kFourWarps)
    diagonal_kernel(const int32_t n, const int32_t n_alpha, const int32_t n_beta,
                    const uint64_t *const strings_alpha, const uint64_t *const strings_beta,
                    const double e_core, const double *const terms, double *const diagonal) {
  const int64_t det = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (det >= static_cast<int64_t>(n_alpha) * n_beta) {
    return;
  }
  const uint64_t sa = strings_alpha[det / n_beta];
  const uint64_t sb = strings_beta[det % n_beta];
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
  const size_t packed = static_cast<size_t>(n_strings) * static_cast<size_t>(n_strings + 1) / 2;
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
  const int64_t packed = static_cast<int64_t>(n_strings) * (n_strings + 1) / 2;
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

// The blocks of a one-thread-per-item launch over items, or 0 past the
// grid's first axis.
uint32_t blocks(const int64_t items) {
  const int64_t count = math::idivup(items, int64_t{kFourWarps});
  return count > int64_t{0x7fffffff} ? 0U : static_cast<uint32_t>(count);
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
  return symmetric ? static_cast<int64_t>(n_alpha) * (n_alpha + 1) / 2
                   : static_cast<int64_t>(n_alpha) * n_beta;
}

} // namespace

} // namespace free_breakfast::ci::device

extern "C" fb_launch_status
fb_ci_gather_d(const wwr_stream stream, const bool symmetric, const int32_t n,
               const int32_t n_alpha, const int32_t n_beta, const uint64_t *const alpha_links,
               const int32_t alpha_per, const uint64_t *const beta_links, const int32_t beta_per,
               const int32_t row_begin, const int32_t rows, const bool scale_off_diagonal,
               const double *const c, double *const d) {
  using namespace free_breakfast::ci::device;
  if (!shape_ok(symmetric, n, n_alpha, n_beta) || alpha_per < 0 || beta_per < 0 || row_begin < 0 ||
      rows < 0 || int64_t{row_begin} + rows > vector_rows(symmetric, n_alpha, n_beta) ||
      alpha_links == nullptr || beta_links == nullptr || c == nullptr || d == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (rows == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  // The C ABI's stream is the runtime's, behind a void *.
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  if (symmetric) {
    gather_d_kernel<true><<<blocks(rows), free_breakfast::kFourWarps, 0, on>>>(
        n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, row_begin, rows,
        scale_off_diagonal, c, d);
  } else {
    gather_d_kernel<false><<<blocks(rows), free_breakfast::kFourWarps, 0, on>>>(
        n, n_alpha, n_beta, alpha_links, alpha_per, beta_links, beta_per, row_begin, rows,
        scale_off_diagonal, c, d);
  }
  // The launch just enqueued, as a status: the C ABI's own
  // wwr_get_last_error(), whose wwr_status values are fb_launch_status's
  // positive range.
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status
fb_ci_sigma_from_g(const wwr_stream stream, const bool symmetric, const int32_t n,
                   const int32_t n_alpha, const int32_t n_beta, const uint64_t *const alpha_links,
                   const int32_t alpha_per, const uint64_t *const beta_links,
                   const int32_t beta_per, const double e_core, const double *const c,
                   const double *const g, double *const sigma) {
  using namespace free_breakfast::ci::device;
  if (!shape_ok(symmetric, n, n_alpha, n_beta) || alpha_per < 0 || beta_per < 0 ||
      alpha_links == nullptr || beta_links == nullptr || c == nullptr || g == nullptr ||
      sigma == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t rows = vector_rows(symmetric, n_alpha, n_beta);
  if (rows > int64_t{0x7fffffff}) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  if (symmetric) {
    sigma_from_g_kernel<true><<<blocks(rows), free_breakfast::kFourWarps, 0, on>>>(
        n, n_alpha, n_beta, static_cast<int32_t>(rows), alpha_links, alpha_per, beta_links,
        beta_per, e_core, c, g, sigma);
  } else {
    sigma_from_g_kernel<false><<<blocks(rows), free_breakfast::kFourWarps, 0, on>>>(
        n, n_alpha, n_beta, static_cast<int32_t>(rows), alpha_links, alpha_per, beta_links,
        beta_per, e_core, c, g, sigma);
  }
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status fb_ci_diagonal(const wwr_stream stream, const int32_t n,
                                           const int32_t n_alpha, const int32_t n_beta,
                                           const uint64_t *const strings_alpha,
                                           const uint64_t *const strings_beta, const double e_core,
                                           const double *const terms, double *const diagonal) {
  using namespace free_breakfast::ci::device;
  if (!shape_ok(false, n, n_alpha, n_beta) || strings_alpha == nullptr || strings_beta == nullptr ||
      terms == nullptr || diagonal == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t dets = vector_rows(false, n_alpha, n_beta);
  const uint32_t grid = blocks(dets);
  if (grid == 0) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  diagonal_kernel<<<grid, free_breakfast::kFourWarps, 0, static_cast<::wwr::wwrStream_t>(stream)>>>(
      n, n_alpha, n_beta, strings_alpha, strings_beta, e_core, terms, diagonal);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status fb_ci_unpack_rdm1(const wwr_stream stream, const int32_t n,
                                              const double *const packed, double *const gamma) {
  using namespace free_breakfast::ci::device;
  if (n < 1 || n > kMaxOrbitals || packed == nullptr || gamma == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  unpack_rdm1_kernel<<<blocks(int64_t{n} * n), free_breakfast::kFourWarps, 0,
                       static_cast<::wwr::wwrStream_t>(stream)>>>(n, packed, gamma);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status fb_ci_unpack(const wwr_stream stream, const int32_t n_strings,
                                         const int32_t k, const double *const x, double *const y) {
  using namespace free_breakfast::ci::device;
  if (n_strings < 1 || k < 0 || x == nullptr || y == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t elements = int64_t{n_strings} * n_strings * k;
  if (elements == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  const uint32_t grid = blocks(elements);
  if (grid == 0) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  unpack_kernel<<<grid, free_breakfast::kFourWarps, 0, static_cast<::wwr::wwrStream_t>(stream)>>>(
      n_strings, elements, x, y);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status fb_ci_pack(const wwr_stream stream, const int32_t n_strings,
                                       const int32_t k, const double *const x, double *const y) {
  using namespace free_breakfast::ci::device;
  if (n_strings < 1 || k < 0 || x == nullptr || y == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t elements = int64_t{n_strings} * (n_strings + 1) / 2 * k;
  if (elements == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  const uint32_t grid = blocks(elements);
  if (grid == 0) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  pack_kernel<<<grid, free_breakfast::kFourWarps, 0, static_cast<::wwr::wwrStream_t>(stream)>>>(
      n_strings, elements, x, y);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}
