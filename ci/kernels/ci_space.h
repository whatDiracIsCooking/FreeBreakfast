/// @file
/// @brief A restricted space's block tables, for the CI's device code: the
/// sigma's gathers and the solver's S² and penalized diagonal over a space
/// (docs/rasscf.md, "The space"; sigma/sigma.h's fb_ci_space).
///
/// A vector over a space is the concatenation of its allowed class-pair
/// blocks, each alpha-major over its two classes' strings. A row's
/// determinant is found by a bisection over its space's block firsts
/// (place_in_blocks), and a determinant's element through the class-pair
/// lookup of the space a launch reads (read_element), -1 for one the space
/// does not hold. Neither trusts a table's contents to stay inside the
/// dimensions the space names.

#pragma once

// Standard (via integral_types.h) before runtime.h: under HIP a libc++ header
// must not follow the vendor runtime header (see primitives.h).
#include "integral_types.h"

#include "sigma/sigma.h"

#include <runtime.h>

namespace free_breakfast::ci::device {

/// @brief The most classes a set's one-byte class can name.
inline constexpr int32_t kMaxClasses = 256;

/// @brief The int32_t of one block of a block table: its first row, its
/// alpha class's first string and count, its beta class's first string and
/// count.
inline constexpr int32_t kBlockWords = 5;

/// @brief What a vector's rows are: every determinant, the symmetric
/// triangle (ci_symmetric.h), or the blocks of a restricted space.
enum class Shape { Full, Symmetric, Restricted };

/// @brief The determinant (a, b) of @p row in a space's block table: the
/// block whose first row is the last at or below row, by bisection, then
/// alpha-major within it. False, with a and b unset, when the block's counts
/// cannot place it among the @p n_alpha and @p n_beta strings.
__device__ inline bool place_in_blocks(const int32_t *const blocks, const int32_t n_blocks,
                                       const int32_t row, const int32_t n_alpha,
                                       const int32_t n_beta, int32_t &a, int32_t &b) {
  int32_t lo = 0;
  int32_t hi = n_blocks - 1;
  while (lo < hi) {
    const int32_t mid = lo + ((hi - lo + 1) / 2);
    if (blocks[static_cast<size_t>(mid) * kBlockWords] <= row) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  const int32_t *const k = blocks + (static_cast<size_t>(lo) * kBlockWords);
  const int32_t offset = row - k[0];
  if (offset < 0 || k[4] < 1) {
    return false;
  }
  a = k[1] + (offset / k[4]);
  b = k[3] + (offset % k[4]);
  return a >= 0 && a < n_alpha && b >= 0 && b < n_beta;
}

/// @brief The element of determinant (a, b), each an address of its set, in
/// the space a launch reads, or -1 when the space does not hold it: its class
/// pair's block through the lookup, then alpha-major within the block.
__device__ inline int64_t read_element(const fb_ci_space &space, const int32_t a, const int32_t b) {
  // A set of one class carries no class array: every string is class 0.
  const int32_t ca = space.alpha_classes != nullptr ? space.alpha_classes[a] : 0;
  const int32_t cb = space.beta_classes != nullptr ? space.beta_classes[b] : 0;
  if (ca >= space.n_classes_alpha || cb >= space.n_classes_beta) {
    return -1;
  }
  const int32_t block = space.read_lookup[(static_cast<size_t>(ca) * space.n_classes_beta) + cb];
  if (block < 0 || block >= space.n_read_pairs) {
    return -1;
  }
  const int32_t *const k = space.read_pairs + (static_cast<size_t>(block) * kBlockWords);
  const int32_t da = a - k[1];
  const int32_t db = b - k[3];
  if (da < 0 || da >= k[2] || db < 0 || db >= k[4]) {
    return -1;
  }
  const int64_t at = int64_t{k[0]} + (int64_t{da} * k[4]) + db;
  return at >= 0 && at < space.read_dimension ? at : -1;
}

/// @brief A space's tables present and its counts in their ranges: what a
/// wrapper checks before it launches over one.
inline bool space_ok(const fb_ci_space &space) {
  return space.row_pairs != nullptr && space.read_pairs != nullptr &&
         space.read_lookup != nullptr && space.n_classes_alpha >= 1 &&
         space.n_classes_alpha <= kMaxClasses && space.n_classes_beta >= 1 &&
         space.n_classes_beta <= kMaxClasses && space.n_row_pairs >= 1 && space.n_read_pairs >= 1 &&
         space.row_dimension >= 0 && space.read_dimension >= 0;
}

/// @brief The shape of a launch over @p space, NULL the plain layouts, and
/// whether its arguments are ones the wrappers take: a symmetric layout is
/// not over a space.
inline bool shape_of(const bool symmetric, const fb_ci_space *const space, Shape &shape) {
  if (space == nullptr) {
    shape = symmetric ? Shape::Symmetric : Shape::Full;
    return true;
  }
  shape = Shape::Restricted;
  return !symmetric && space_ok(*space);
}

} // namespace free_breakfast::ci::device
