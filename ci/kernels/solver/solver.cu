// The determinant CI solver's spin on the device: S² on a block of CI
// vectors, the penalized diagonal and the preconditioner over it, with their
// launch wrappers (solver.h).
// Forked from cpp-final:src/ci/solver/ci_solver.cu: its S², its diagonal and
// its preconditioner, the beta slot table it uploaded replaced by a read of
// the beta list by position, and the preconditioner's per-root theta by one
// shift; Olsen's correction, the lowest select, the guesses and the P-space
// are not carried (fb_ci::solver says why). One source for both backends --
// nvcc under CUDA, clang -x hip under HIP.
//
// S² is a gather, one thread per row: (Σ_pq E^β_qp E^α_pq x)_J walks J's α
// links a†_p a_q and, for each, the β partner a†_q a_p of J's β string. S² is
// real symmetric, so J's own links reach every K with <J|S²|K> nonzero. A
// thread owns its row, so nothing is atomic and the summation order is fixed.
//
// Both come in three shapes, a template on Shape (ci_space.h): the full
// layout; the symmetric one, where a row is a triangle element (a, b), a >= b,
// and a link below the triangle reads its mirror (ci_symmetric.h); and a
// restricted space (docs/rasscf.md, "The space"), where a row's determinant is
// found from the space's block table and a link's target through its lookup.
// S² leaves every orbital's occupation, so over a space it reads the space
// itself: no extended rows. The full layout keeps its own path, so a CAS's
// numbers do not move.
//
// Under solver.h's extern "C", enqueue-only launch wrappers (docs/gpu_layer.md,
// "From bridge to C ABI"), so the status is the C ABI's wwr_get_last_error()
// and no vendor code crosses.

// Standard headers (via block_params.h and primitives.h) before the vendor
// runtime header, which under HIP must not precede libc++.
#include "block_params.h"
#include "primitives.h"

#include "ci_space.h"
#include "ci_symmetric.h"
#include "solver/solver.h"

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

// The bits of string below orbital k.
__device__ int32_t below(const uint64_t string, const int32_t k) {
  return __popcll(string & ((uint64_t{1} << static_cast<uint32_t>(k)) - 1U));
}

// The position of a†_q a_p in the list of the β string `string`, or -1 when
// it annihilates the string: p occupied, and q empty or p itself.
__device__ int32_t partner(const uint64_t string, const int32_t n, const int32_t p,
                           const int32_t q) {
  if (((string >> static_cast<uint32_t>(p)) & 1U) == 0) {
    return -1;
  }
  const int32_t occupied = __popcll(string);
  if (p == q) {
    return below(string, p);
  }
  if (((string >> static_cast<uint32_t>(q)) & 1U) != 0) {
    return -1;
  }
  return occupied + (below(string, p) * (n - occupied)) + (q - below(string, q));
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

template <Shape S>
__global__ void __launch_bounds__(kFourWarps)
    spin_square_kernel(const int32_t rows, const int32_t n_det, const int32_t n,
                       const int32_t n_alpha, const int32_t n_beta,
                       const uint64_t *const alpha_links, const int32_t alpha_per,
                       const uint64_t *const beta_strings, const uint64_t *const beta_links,
                       const int32_t beta_per, const fb_ci_space space, const double constant,
                       const double shift, const double scale, const bool accumulate,
                       const double *const x, double *const y) {
  const int64_t r = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (r >= rows) {
    return;
  }
  const auto row = static_cast<size_t>(r);
  const auto det = static_cast<int32_t>(row % static_cast<size_t>(n_det));
  const size_t base = row - static_cast<size_t>(det);
  int32_t ja = 0;
  int32_t jb = 0;
  if (!place<S>(det, n_alpha, n_beta, space, ja, jb)) {
    // A row the tables cannot place: no term but what the caller had.
    y[row] = accumulate ? y[row] : 0.0;
    return;
  }
  const uint64_t string_b = beta_strings[jb];
  const uint64_t *const from_a = alpha_links + (static_cast<size_t>(ja) * alpha_per);
  const uint64_t *const from_b = beta_links + (static_cast<size_t>(jb) * beta_per);

  // Σ s_α s_β c_K over J's links. In the symmetric layout c_K is K's stored
  // element (its mirror's, below the triangle) over √2 off the diagonal, and
  // the row's own is stored times √2 off the diagonal. Over a space, K's
  // element is the space's, and a K the space does not hold is skipped.
  double links = 0.0;
  for (int32_t e = 0; e < alpha_per; ++e) {
    const uint64_t word = from_a[e];
    const uint32_t ka = link_target(word);
    const int32_t p = link_p(word);
    const int32_t q = link_q(word);
    if (ka >= static_cast<uint32_t>(n_alpha) || p >= n || q >= n) {
      continue;
    }
    const int32_t at = partner(string_b, n, p, q);
    if (at < 0 || at >= beta_per) {
      continue;
    }
    const uint64_t partner_word = from_b[at];
    const uint32_t kb = link_target(partner_word);
    if (kb >= static_cast<uint32_t>(n_beta) || link_p(partner_word) != q ||
        link_q(partner_word) != p) {
      continue;
    }
    const auto sign = static_cast<double>(link_sign(word) * link_sign(partner_word));
    if constexpr (S == Shape::Symmetric) {
      const double weight = ka == kb ? 1.0 : kInvSqrt2;
      links +=
          sign * (weight * x[base + triangle(static_cast<int32_t>(ka), static_cast<int32_t>(kb))]);
    } else if constexpr (S == Shape::Restricted) {
      const int64_t k = read_element(space, static_cast<int32_t>(ka), static_cast<int32_t>(kb));
      if (k < 0) {
        continue;
      }
      links += sign * x[base + static_cast<size_t>(k)];
    } else {
      links += sign * x[base + (static_cast<size_t>(ka) * static_cast<size_t>(n_beta)) +
                        static_cast<size_t>(kb)];
    }
  }
  double sum = (constant - shift) * x[row];
  if constexpr (S == Shape::Symmetric) {
    sum -= ja == jb ? links : kSqrt2 * links;
  } else {
    sum -= links;
  }
  y[row] = (accumulate ? y[row] : 0.0) + (scale * sum);
}

template <Shape S>
__global__ void __launch_bounds__(kFourWarps)
    spin_diagonal_kernel(const int32_t rows, const int32_t n_alpha, const int32_t n_beta,
                         const uint64_t *const strings_alpha, const uint64_t *const strings_beta,
                         const fb_ci_space space, const double constant, const double shift,
                         const double scale, const double *const diagonal, double *const shifted) {
  const int64_t r = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (r >= rows) {
    return;
  }
  int32_t a = 0;
  int32_t b = 0;
  if (!place<S>(static_cast<int32_t>(r), n_alpha, n_beta, space, a, b)) {
    shifted[r] = diagonal[r];
    return;
  }
  const int32_t doubles = __popcll(strings_alpha[a] & strings_beta[b]);
  // diag(H) is the full layout's, or over a space the space's own.
  const size_t at =
      S == Shape::Restricted
          ? static_cast<size_t>(r)
          : (static_cast<size_t>(a) * static_cast<size_t>(n_beta)) + static_cast<size_t>(b);
  shifted[r] = diagonal[at] + (scale * (constant - static_cast<double>(doubles) - shift));
}

__global__ void __launch_bounds__(kFourWarps)
    precondition_kernel(const int32_t n, const double shift, const double floor,
                        const double *const shifted, double *const out) {
  const int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (i >= n) {
    return;
  }
  const double denominator = shifted[i] - shift;
  out[i] = 1.0 / (denominator > floor ? denominator : floor);
}

// The blocks of a one-thread-per-item launch over items, or 0 past the
// grid's first axis.
uint32_t blocks(const int64_t items) {
  const int64_t count = math::idivup(items, int64_t{kFourWarps});
  return count > int64_t{0x7fffffff} ? 0U : static_cast<uint32_t>(count);
}

// The orbitals and the two sets' counts every wrapper takes, and the one set
// the symmetric layout asks for.
bool shape_ok(const bool symmetric, const int32_t n, const int32_t n_alpha, const int32_t n_beta) {
  return n >= 1 && n <= kMaxOrbitals && n_alpha >= 1 && n_beta >= 1 &&
         (!symmetric || n_alpha == n_beta);
}

// The rows of a vector in the layout. Under 2^63 for counts under 2^31.
int64_t vector_rows(const bool symmetric, const int32_t n_alpha, const int32_t n_beta) {
  return symmetric ? static_cast<int64_t>(n_alpha) * (n_alpha + 1) / 2
                   : static_cast<int64_t>(n_alpha) * n_beta;
}

} // namespace

} // namespace free_breakfast::ci::device

extern "C" fb_launch_status fb_ci_spin_square(
    const wwr_stream stream, const bool symmetric, const int32_t n, const int32_t n_alpha,
    const int32_t n_beta, const uint64_t *const alpha_links, const int32_t alpha_per,
    const uint64_t *const beta_strings, const uint64_t *const beta_links, const int32_t beta_per,
    const fb_ci_space *const space, const double constant, const double shift, const double scale,
    const bool accumulate, const int32_t k, const double *const x, double *const y) {
  using namespace free_breakfast::ci::device;
  Shape shape = Shape::Full;
  if (!shape_ok(symmetric, n, n_alpha, n_beta) || !shape_of(symmetric, space, shape) ||
      (space != nullptr && space->read_dimension != space->row_dimension) || alpha_per < 0 ||
      beta_per < 0 || k < 0 || alpha_links == nullptr || beta_strings == nullptr ||
      beta_links == nullptr || x == nullptr || y == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t n_det =
      space != nullptr ? int64_t{space->row_dimension} : vector_rows(symmetric, n_alpha, n_beta);
  const int64_t rows = n_det * k;
  if (n_det > int64_t{0x7fffffff} || rows > int64_t{0x7fffffff}) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (rows == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  // The C ABI's stream is the runtime's, behind a void *.
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  const auto r = static_cast<int32_t>(rows);
  const auto d = static_cast<int32_t>(n_det);
  // The plain layouts read no table: a zero space.
  const fb_ci_space tables = space != nullptr ? *space : fb_ci_space{};
  if (shape == Shape::Restricted) {
    spin_square_kernel<Shape::Restricted><<<blocks(rows), free_breakfast::kFourWarps, 0, on>>>(
        r, d, n, n_alpha, n_beta, alpha_links, alpha_per, beta_strings, beta_links, beta_per,
        tables, constant, shift, scale, accumulate, x, y);
  } else if (shape == Shape::Symmetric) {
    spin_square_kernel<Shape::Symmetric><<<blocks(rows), free_breakfast::kFourWarps, 0, on>>>(
        r, d, n, n_alpha, n_beta, alpha_links, alpha_per, beta_strings, beta_links, beta_per,
        tables, constant, shift, scale, accumulate, x, y);
  } else {
    spin_square_kernel<Shape::Full><<<blocks(rows), free_breakfast::kFourWarps, 0, on>>>(
        r, d, n, n_alpha, n_beta, alpha_links, alpha_per, beta_strings, beta_links, beta_per,
        tables, constant, shift, scale, accumulate, x, y);
  }
  // The launch just enqueued, as a status: the C ABI's own
  // wwr_get_last_error(), whose wwr_status values are fb_launch_status's
  // positive range.
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status
fb_ci_spin_diagonal(const wwr_stream stream, const bool symmetric, const int32_t n,
                    const int32_t n_alpha, const int32_t n_beta,
                    const uint64_t *const strings_alpha, const uint64_t *const strings_beta,
                    const fb_ci_space *const space, const double constant, const double shift,
                    const double scale, const double *const diagonal, double *const shifted) {
  using namespace free_breakfast::ci::device;
  Shape shape = Shape::Full;
  if (!shape_ok(symmetric, n, n_alpha, n_beta) || !shape_of(symmetric, space, shape) ||
      strings_alpha == nullptr || strings_beta == nullptr || diagonal == nullptr ||
      shifted == nullptr) {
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
  const auto r = static_cast<int32_t>(rows);
  const fb_ci_space tables = space != nullptr ? *space : fb_ci_space{};
  if (shape == Shape::Restricted) {
    spin_diagonal_kernel<Shape::Restricted><<<blocks(rows), free_breakfast::kFourWarps, 0, on>>>(
        r, n_alpha, n_beta, strings_alpha, strings_beta, tables, constant, shift, scale, diagonal,
        shifted);
  } else if (shape == Shape::Symmetric) {
    spin_diagonal_kernel<Shape::Symmetric><<<blocks(rows), free_breakfast::kFourWarps, 0, on>>>(
        r, n_alpha, n_beta, strings_alpha, strings_beta, tables, constant, shift, scale, diagonal,
        shifted);
  } else {
    spin_diagonal_kernel<Shape::Full><<<blocks(rows), free_breakfast::kFourWarps, 0, on>>>(
        r, n_alpha, n_beta, strings_alpha, strings_beta, tables, constant, shift, scale, diagonal,
        shifted);
  }
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status fb_ci_precondition(const wwr_stream stream, const int32_t n,
                                               const double shift, const double floor,
                                               const double *const shifted, double *const out) {
  using namespace free_breakfast::ci::device;
  if (n < 0 || !(floor > 0.0) || shifted == nullptr || out == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  if (n == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  precondition_kernel<<<blocks(n), free_breakfast::kFourWarps, 0,
                        static_cast<::wwr::wwrStream_t>(stream)>>>(n, shift, floor, shifted, out);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}
