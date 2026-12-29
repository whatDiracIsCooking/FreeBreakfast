/// @file
/// @brief Integer rounding and a few element-wise functions in
/// free_breakfast::math, written once for host and device code.
///
/// Forked from cpp-final:src/core/primitives/primitives.h and trimmed to what
/// the workspace's launch wrappers use: idivup, pow, fma, sqrt, sin, cos and
/// atan2, with the packed triangle's length and two indices, triangle_len,
/// lower_index and lower_column_index, the workspace's own. The
/// other element-wise functions, the combinatorics and align_up come back with
/// the first wrapper that names them; the host side's are Rust's own
/// (fb_core::primitives).
///
/// The element-wise functions call the C math library's global names, as the
/// C++ tree's do: both vendors declare them __host__ __device__, so in a device
/// pass they resolve to the vendor's device implementation. Each accepts
/// exactly float or double, dispatching to the f-suffixed name for float, so an
/// int argument is rejected rather than promoted.

#pragma once

// Standard headers first, before wwr's runtime.h below pulls in the vendor
// runtime header: under HIP, host_defines.h poisons __noinline__ for libc++'s
// __config, so a libc++ header reached after it fails to compile.
// <math.h>, not <cmath>: the bodies call the global C names, which <math.h> is
// what declares.
#include <math.h>

#include <concepts>
#include <type_traits>

// FBF_HOST_DEVICE: __host__ __device__ __forceinline__ in a device pass. The
// runtime header is needed explicitly because clang's HIP mode pre-includes
// only __host__/__device__, and __forceinline__ comes from hip_runtime.h; it is
// reached through WarpWraps' neutral runtime.h, never a vendor header by name.
#if defined(__CUDACC__) || defined(__HIP__) || defined(__HIPCC__)
#include <runtime.h>
#define FBF_HOST_DEVICE __host__ __device__ __forceinline__
#else
#define FBF_HOST_DEVICE
#endif

namespace free_breakfast::math {

/// @brief Ceiling of @p a / @p b: the number of @p b -sized chunks needed to
/// cover @p a
///
/// Assumes non-negative operands; undefined for @p b == 0. The quotient plus
/// one for a remainder, rather than the C++ tree's (a + b - 1) / b: the same
/// value wherever that one does not overflow, and none near the top of T's
/// range. It also keeps devtools/check-ceil-div.py, which exempts no file,
/// meaning what it says here.
template <std::integral T>
[[nodiscard]] FBF_HOST_DEVICE constexpr T idivup(const T a, const T b) {
  return static_cast<T>(a / b + (a % b != 0 ? 1 : 0));
}

/// @brief The entries of the packed lower triangle of side @p n:
/// n (n + 1) / 2
///
/// fb_core::primitives::triangle_len's count.
template <std::integral T>
[[nodiscard]] FBF_HOST_DEVICE constexpr T triangle_len(const T n) {
  return static_cast<T>((n * (n + 1)) / 2);
}

/// @brief Where (@p p, @p q), q <= p, sits in the packed lower triangle
/// stored row by row, row p holding its p + 1 entries: p (p + 1) / 2 + q
///
/// fb_core::primitives::lower_index's layout, and the one the host writes a
/// packed triangle in. A triangle of side n holds triangle_len(n) entries.
template <std::integral T>
[[nodiscard]] FBF_HOST_DEVICE constexpr T lower_index(const T p, const T q) {
  return static_cast<T>(((p * (p + 1)) / 2) + q);
}

/// @brief Where (@p p, @p q), q <= p, sits in the packed lower triangle of
/// side @p n stored column by column, column q holding its n - q entries:
/// q n - q (q - 1) / 2 + p - q
///
/// The CI's pair wedge, whose run of rows at one q is consecutive p.
template <std::integral T>
[[nodiscard]] FBF_HOST_DEVICE constexpr T lower_column_index(const T n, const T p, const T q) {
  return static_cast<T>((q * n) - ((q * (q - 1)) / 2) + (p - q));
}

static_assert(triangle_len(0) == 0 && triangle_len(1) == 1 && triangle_len(4) == 10,
              "triangle_len counts rows of 1 to n entries");
static_assert(lower_index(0, 0) == 0 && lower_index(1, 0) == 1 && lower_index(1, 1) == 2 &&
                  lower_index(2, 0) == 3,
              "lower_index is row-major: row p starts at p (p + 1) / 2");
static_assert(lower_column_index(3, 0, 0) == 0 && lower_column_index(3, 2, 0) == 2 &&
                  lower_column_index(3, 1, 1) == 3 && lower_column_index(3, 2, 2) == 5,
              "lower_column_index is column-major: column q holds n - q entries");

/// @brief @p x raised to the power @p y
template <typename T>
  requires(std::is_same_v<T, float> || std::is_same_v<T, double>)
[[nodiscard]] FBF_HOST_DEVICE T pow(const T x, const T y) {
  if constexpr (std::is_same_v<T, float>) {
    return ::powf(x, y);
  } else {
    return ::pow(x, y);
  }
}

/// @brief @p x * @p y + @p z, rounded once
template <typename T>
  requires(std::is_same_v<T, float> || std::is_same_v<T, double>)
[[nodiscard]] FBF_HOST_DEVICE T fma(const T x, const T y, const T z) {
  if constexpr (std::is_same_v<T, float>) {
    return ::fmaf(x, y, z);
  } else {
    return ::fma(x, y, z);
  }
}

/// @brief The square root of @p x
template <typename T>
  requires(std::is_same_v<T, float> || std::is_same_v<T, double>)
[[nodiscard]] FBF_HOST_DEVICE T sqrt(const T x) {
  if constexpr (std::is_same_v<T, float>) {
    return ::sqrtf(x);
  } else {
    return ::sqrt(x);
  }
}

/// @brief The sine of @p x, in radians
template <typename T>
  requires(std::is_same_v<T, float> || std::is_same_v<T, double>)
[[nodiscard]] FBF_HOST_DEVICE T sin(const T x) {
  if constexpr (std::is_same_v<T, float>) {
    return ::sinf(x);
  } else {
    return ::sin(x);
  }
}

/// @brief The cosine of @p x, in radians
template <typename T>
  requires(std::is_same_v<T, float> || std::is_same_v<T, double>)
[[nodiscard]] FBF_HOST_DEVICE T cos(const T x) {
  if constexpr (std::is_same_v<T, float>) {
    return ::cosf(x);
  } else {
    return ::cos(x);
  }
}

/// @brief The angle of the point (@p x, @p y), in [-pi, pi]
template <typename T>
  requires(std::is_same_v<T, float> || std::is_same_v<T, double>)
[[nodiscard]] FBF_HOST_DEVICE T atan2(const T y, const T x) {
  if constexpr (std::is_same_v<T, float>) {
    return ::atan2f(y, x);
  } else {
    return ::atan2(y, x);
  }
}

} // namespace free_breakfast::math

#undef FBF_HOST_DEVICE
