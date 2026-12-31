/// @file
/// @brief The singlets' tables (singlets/singlets.h's words) for the CI's
/// device code: an element of a singlet from its values at the pivots, the
/// put-back's and the sigma's over the pivots.

#pragma once

// Standard (via integral_types.h) before runtime.h, as ci_symmetric.h.
#include "integral_types.h"

#include <runtime.h>

namespace free_breakfast::ci::device {

/// @brief The four tables and their counts, device pointers.
struct SingletTables {
  int32_t n_rows;
  const uint64_t *rows;
  int32_t n_pivots;
  const uint64_t *pivots;
  int32_t n_patterns;
  const uint64_t *patterns;
  int32_t n_entries;
  const uint64_t *entries;
};

/// @brief Whether a wrapper takes @p t: no negative count, no null pointer.
inline bool tables_ok(const SingletTables &t) {
  return t.n_rows >= 0 && t.n_pivots >= 0 && t.n_patterns >= 0 && t.n_entries >= 0 &&
         t.rows != nullptr && t.pivots != nullptr && t.patterns != nullptr && t.entries != nullptr;
}

/// @brief A word's low half, an index.
__device__ inline uint32_t low(const uint64_t word) {
  return static_cast<uint32_t>(word & 0xffffffffU);
}

/// @brief A row's or a pivot's parity, bit 63's.
__device__ inline double parity(const uint64_t word) {
  return (word >> 63) != 0 ? -1.0 : 1.0;
}

/// @brief A singlet at triangle element @p row, below t.n_rows, from
/// @p at_pivot(p), its value at pivot p times the pivot's parity.
///
/// An index outside its table is skipped, so at_pivot sees p < t.n_pivots.
template <typename F>
__device__ double interpolate(const SingletTables &t, const size_t row, F &&at_pivot) {
  const uint64_t word = t.rows[row];
  const auto pattern = static_cast<uint32_t>((word >> 32) & 0xffffU);
  if (pattern >= static_cast<uint32_t>(t.n_patterns)) {
    return 0.0;
  }
  const size_t first = low(t.patterns[pattern]);
  const size_t count = t.patterns[pattern] >> 32;
  double sum = 0.0;
  for (size_t e = first; e < first + count && e < static_cast<size_t>(t.n_entries); ++e) {
    const uint64_t entry = t.entries[e];
    const size_t pivot = static_cast<size_t>(low(word)) + low(entry);
    if (pivot < static_cast<size_t>(t.n_pivots)) {
      sum += static_cast<double>(static_cast<int32_t>(entry >> 32)) * at_pivot(pivot);
    }
  }
  return parity(word) * sum;
}

} // namespace free_breakfast::ci::device
