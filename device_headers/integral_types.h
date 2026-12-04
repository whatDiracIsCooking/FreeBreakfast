/// @file
/// @brief Fixed-width integer types and size_t for host and device code,
/// declared into namespace free_breakfast.
///
/// Forked from cpp-final:src/core/types/integral_types.h, unchanged: the workspace's
/// launch wrappers include this copy and never the C++ tree's
/// (docs/crates.md, "What it depends on").
#pragma once

#include <cstddef>
#include <cstdint>

namespace free_breakfast {

using std::int16_t;
using std::int32_t;
using std::int64_t;
using std::int8_t;
using std::size_t;
using std::uint16_t;
using std::uint32_t;
using std::uint64_t;
using std::uint8_t;

} // namespace free_breakfast
