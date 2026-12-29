/// @file
/// @brief The symmetric layout's triangle, for the CI's device code: the
/// sigma's gathers, pack and unpack, and the solver's S² after them. Forked
/// from cpp-final:src/ci/sigma/ci_symmetric.h.
///
/// Determinant (a, b), a ≥ b, of a vector over one set for both spins is
/// triangle element a (a + 1) / 2 + b (math::lower_index); one below the
/// triangle, a < b, is read from its mirror (b, a), and every off-diagonal
/// element is stored scaled by √2 (kSqrt2, and kInvSqrt2 to undo it).

#pragma once

// Standard (via integral_types.h and primitives.h) before runtime.h: under HIP
// a libc++ header must not follow the vendor runtime header (see primitives.h).
#include "integral_types.h"
#include "primitives.h"

#include <runtime.h>

namespace free_breakfast::ci::device {

/// @brief √2, the scale of a triangle element off the diagonal.
inline constexpr double kSqrt2 = 1.4142135623730951;

/// @brief 1/√2, which undoes it.
inline constexpr double kInvSqrt2 = 0.7071067811865476;

/// @brief The triangle element of determinant (a, b) or its mirror.
///
/// fb_core::primitives::lower_index(max(a, b), min(a, b)), through
/// math::lower_index, the same formula.
__device__ inline size_t triangle(const int32_t a, const int32_t b) {
  const auto hi = static_cast<size_t>(a > b ? a : b);
  const auto lo = static_cast<size_t>(a > b ? b : a);
  return math::lower_index(hi, lo);
}

/// @brief The determinant (a, b), a ≥ b, of triangle element @p element.
///
/// The inverse of triangle(a, b): fb_core::primitives has no host twin.
__device__ inline void triangle_strings(const int32_t element, int32_t &a, int32_t &b) {
  // The root of a (a + 1) / 2 = element, then one step either way for the
  // double's rounding.
  a = static_cast<int32_t>((sqrt((8.0 * static_cast<double>(element)) + 1.0) - 1.0) * 0.5);
  while (math::triangle_len(static_cast<int64_t>(a)) > element) {
    --a;
  }
  while (math::triangle_len(static_cast<int64_t>(a + 1)) <= element) {
    ++a;
  }
  b = element - static_cast<int32_t>(math::triangle_len(static_cast<int64_t>(a)));
}

} // namespace free_breakfast::ci::device
