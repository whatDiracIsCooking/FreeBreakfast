// A square device matrix made symmetric in place: one triangle mirrored onto
// the other. One source for both backends -- nvcc under CUDA, clang -x hip
// under HIP.
//
// Forked from cpp-final:src/recipes/symmetrize/symmetrize.cu: the mirror's tile
// kernel is unchanged, and the average's, which had no Rust caller, is not
// carried. The launcher is rewritten as symmetrize.h's extern "C", enqueue-only
// launch wrapper (rust/docs/gpu_layer.md, "From bridge to C ABI"): the C++
// module's argument checks move into them as refusals, lda is the module's
// int32_t, widened here, and the status is the C ABI's wwr_get_last_error(), so
// no vendor code crosses.

// Standard headers, and ours (which include only standard headers), before the
// wwr headers below: under HIP the vendor runtime header they pull in must not
// precede libc++ (primitives.h has why).
#include "block_params.h"
#include "primitives.h"

#include "symmetrize/symmetrize.h"

// wwr_get_last_error(): the launch status, already mapped onto wwr_status.
#include "runtime_api/wwr_capi_runtime_api.h"

// The device-pass gate: #errors outside a CUDA or HIP device compile.
#include <device_guard.h>

#include <runtime.h>

namespace free_breakfast::device {

namespace {

// A tile is kTile x kTile elements, fixed rather than kWarpSize, as the C++
// module's, whose average held two of them (2 x 32 x 33 doubles, 16.5 KiB;
// a 64-wide tile on a wave64 build would be 66 KiB, past CDNA's 64 KiB of
// LDS). The extra column keeps a read along a tile's row (stride kTile + 1)
// off a single bank.
//
// kTileRows threads down each column, each taking every kTileRows-th column of
// the tile: eight warps per block, so a block's loads are in flight together.
// One warp per block would leave the SM bound by its resident-block limit (16
// on sm_86), at a third of its threads.
constexpr int32_t kTile = 32;
constexpr int32_t kTileRows = 8;
static_assert((kTile * kTileRows) % kWarpSize == 0, "a block must be whole warps");
static_assert(kTile * kTileRows <= kMaxThreads);

// Block (bi, bj) of a T x T grid of tiles copies source tile (bi, bj) when
// FromLower, (bj, bi) when not, transposed onto its mirror; the blocks above
// the diagonal leave at once. The source is read whole, and only the strict
// other triangle is written: on a diagonal tile, the half of it across the
// diagonal; off it, the whole destination, which no other block reads or
// writes.
template <bool FromLower>
__global__ void mirror_triangle_kernel(const int32_t n, double *__restrict__ a, const int64_t lda) {
  const uint32_t bi = blockIdx.x;
  const uint32_t bj = blockIdx.y;
  if (bi < bj) {
    return;
  }
  __shared__ double tile[kTile][kTile + 1];
  const int64_t row0 = int64_t{FromLower ? bi : bj} * kTile;
  const int64_t col0 = int64_t{FromLower ? bj : bi} * kTile;
  const auto r = static_cast<int32_t>(threadIdx.x);

  for (auto c = static_cast<int32_t>(threadIdx.y); c < kTile; c += kTileRows) {
    if (row0 + r < n && col0 + c < n) {
      tile[c][r] = a[(row0 + r) + ((col0 + c) * lda)];
    }
  }
  __syncthreads();

  // Destination (col0 + r, row0 + c) is source (row0 + c, col0 + r).
  for (auto c = static_cast<int32_t>(threadIdx.y); c < kTile; c += kTileRows) {
    const int64_t i = col0 + r;
    const int64_t j = row0 + c;
    if (i < n && j < n && (FromLower ? i < j : i > j)) {
      a[i + (j * lda)] = tile[r][c];
    }
  }
}

// The side T of the T x T tile grid over an n x n matrix, n positive, or 0
// when T passes the grid's y limit (2^16 - 1, the tighter of the two on both
// backends): a matrix of order 2,097,121 or more, 35 TB of doubles.
uint32_t tiles(const int32_t n) {
  constexpr int32_t kMaxGridY = 65535;
  const int32_t t = math::idivup(n, kTile);
  return t > kMaxGridY ? 0 : static_cast<uint32_t>(t);
}

// The wrapper's refusals: 0 tiles, after which nothing may launch, for an
// argument it refuses or for n 0, where *status is success whatever lda and a
// are, as the C++ module's.
uint32_t checked_tiles(const int32_t n, const double *a, const int32_t lda,
                       fb_launch_status *status) {
  *status = FB_LAUNCH_SUCCESS;
  if (n == 0) {
    return 0;
  }
  const uint32_t t = n < 1 ? 0 : tiles(n);
  if (t == 0 || lda < n || a == nullptr) {
    *status = FB_LAUNCH_INVALID_ARGUMENT;
    return 0;
  }
  return t;
}

} // namespace

} // namespace free_breakfast::device

extern "C" fb_launch_status fb_mirror_triangle(const wwr_stream stream, const bool from_lower,
                                               const int32_t n, double *a, const int32_t lda) {
  using namespace free_breakfast::device;
  fb_launch_status status = FB_LAUNCH_SUCCESS;
  const uint32_t t = checked_tiles(n, a, lda, &status);
  if (t == 0) {
    return status;
  }
  // The C ABI's stream is the runtime's, behind a void *.
  const auto vendor_stream = static_cast<wwr::wwrStream_t>(stream);
  if (from_lower) {
    mirror_triangle_kernel<true>
        <<<dim3{t, t}, dim3{kTile, kTileRows}, 0, vendor_stream>>>(n, a, int64_t{lda});
  } else {
    mirror_triangle_kernel<false>
        <<<dim3{t, t}, dim3{kTile, kTileRows}, 0, vendor_stream>>>(n, a, int64_t{lda});
  }
  // The launch just enqueued, as a status: the C ABI's own wwr_get_last_error(),
  // whose wwr_status values are fb_launch_status's positive range.
  return static_cast<fb_launch_status>(wwr_get_last_error());
}
