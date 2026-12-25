/// @file
/// @brief A one-thread-per-item launch's side of a launch wrapper, for the
/// kernel libraries' .cu: the grid of a launch of kFourWarps a block, a
/// thread's item, and the status of the launch just enqueued.
///
/// The workspace's own, with no C++ counterpart: what the hand-written
/// wrappers of the kernel libraries had each written for themselves. C++ and
/// device-only, so it is never a header the bindings read; fb_launch.h is
/// the plain-C half (docs/gpu_layer.md, "Statuses"). #include it into a .cu
/// after the standard headers, as the others here say, linking wwr::device
/// and the C ABI's runtime.
///
/// Usage:
///   #include "launch.cuh"
///
///   using free_breakfast::device::item;
///   ...
///   kernel<<<item_blocks(n), kFourWarps, 0, on>>>(n, x);
///   return launched();

#pragma once

#include "block_params.h"
#include "fb_launch.h"
#include "integral_types.h"
#include "primitives.h"

// wwr_get_last_error(): the launch status, already mapped onto wwr_status.
#include "runtime_api/wwr_capi_runtime_api.h"

#include <runtime.h>

namespace free_breakfast::device {

/// @brief The blocks of a one-thread-per-item launch of kFourWarps a block
/// over @p items, non-negative, on the grid's first axis; 0, which no launch
/// takes, past kMaxBlocksX
[[nodiscard]] constexpr uint32_t item_blocks(const int64_t items) {
  const int64_t count = math::idivup(items, int64_t{kFourWarps});
  return count > int64_t{kMaxBlocksX} ? 0U : static_cast<uint32_t>(count);
}

/// @brief The blocks of a one-thread-per-item launch of kFourWarps a block
/// over @p items that strides the rest past kMaxBlocks: at least one and at
/// most kMaxBlocks
[[nodiscard]] constexpr uint32_t strided_blocks(const int64_t items) {
  const int64_t wanted = math::idivup(items, int64_t{kFourWarps});
  return static_cast<uint32_t>(
      wanted < 1 ? 1 : (wanted > int64_t{kMaxBlocks} ? int64_t{kMaxBlocks} : wanted));
}

static_assert(item_blocks(0) == 0 && item_blocks(1) == 1 &&
                  item_blocks(int64_t{kFourWarps} + 1) == 2 &&
                  item_blocks(int64_t{kMaxBlocksX} * kFourWarps) == kMaxBlocksX &&
                  item_blocks((int64_t{kMaxBlocksX} * kFourWarps) + 1) == 0,
              "item_blocks covers its items, and refuses past the first axis");
static_assert(strided_blocks(0) == 1 && strided_blocks(int64_t{kFourWarps} + 1) == 2 &&
                  strided_blocks(int64_t{kMaxBlocks} * kFourWarps * 3) == kMaxBlocks,
              "strided_blocks covers its items, capped at kMaxBlocks");

/// @brief This thread's item of a one-dimensional launch, in 64 bits:
/// blockIdx.x blockDim.x + threadIdx.x
[[nodiscard]] __device__ __forceinline__ int64_t item() {
  return (static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x)) +
         static_cast<int64_t>(threadIdx.x);
}

/// @brief The launch just enqueued, as a status: the C ABI's own
/// wwr_get_last_error(), whose wwr_status values are fb_launch_status's
/// positive range
[[nodiscard]] inline fb_launch_status launched() {
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

} // namespace free_breakfast::device
