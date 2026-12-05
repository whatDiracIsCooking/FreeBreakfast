// The closed-shell DF-MP2 density phase's two in-place passes over a row of
// tiles, the response phase's general one, and their launch wrappers
// (amplitudes.h). One source for both backends -- nvcc under CUDA, clang
// -x hip under HIP.
//
// A tile is one pair of occupied orbitals' n_vir x n_vir block, T_ab, and
// each pass replaces it by a combination of itself and its transpose,
//
//     T_ab <- (direct T_ab + exchange T_ba) / D_ab,
//
// D_ab symmetric in a and b, so the elements (a, b) and (b, a) are read and
// written together by one thread and no second buffer is needed:
//
//   - the amplitudes: (ia|jb) into 2 t - t^T, t = (ia|jb) / D_ab, with
//     D_ab = eps_i + eps_j - eps_a - eps_b: direct 2, exchange -1;
//   - the density's factors: 2 t - t^T into X = s + sqrt(3) u, s and u the
//     symmetric and the antisymmetric part of t: direct 1/2 + sqrt(3)/6,
//     exchange 1/2 - sqrt(3)/6, D_ab one. Then sum_ab X_ab X'_ab is
//     sum_ab t_ab (2 t' - t'^T)_ab for two tiles, the cross terms of a
//     symmetric against an antisymmetric tile being zero;
//   - the response phase's (fb_mp2_combine_tiles): any direct and exchange,
//     divided by D_ab or by one.
//
// The workspace's own, with no C++ ancestor, under amplitudes.h's
// extern "C", enqueue-only launch wrappers (docs/gpu_layer.md, "From bridge
// to C ABI"), so the status is the C ABI's wwr_get_last_error() and no
// vendor code crosses.

// block_reduce.cuh first: it orders its standard headers ahead of the vendor
// runtime header, which under HIP must not precede libc++. It brings
// block_params.h with it.
#include "block_reduce.cuh"

#include "amplitudes/amplitudes.h"

// wwr_get_last_error(): the launch status, already mapped onto wwr_status.
#include "runtime_api/wwr_capi_runtime_api.h"

// The device-pass gate: #errors outside a CUDA or HIP device compile.
#include <device_guard.h>

#include <runtime.h>

namespace free_breakfast::device {

namespace {

// One block per tile, blockIdx.x = jl + nj il, kFourWarps threads: tile
// (il, jl) is the one n_vir^2 (jl + row_tiles il) doubles past tiles. A
// thread takes the rows a a stride of the block apart, and for each the
// elements (a, b) and (b, a) for b >= a, so every unordered pair of
// virtuals is one thread's and the tile is turned in place with no shared
// memory and no barrier.
//
// With eps_vir null the divisor is one and eps_i and eps_j are not read;
// otherwise it is eps_i[il] + eps_j[jl] - eps_vir[a] - eps_vir[b].
__global__ void __launch_bounds__(kFourWarps)
    tiles_kernel(const int32_t n_vir, const int32_t nj, const int32_t row_tiles,
                 const double direct, const double exchange, const double *const eps_i,
                 const double *const eps_j, const double *const eps_vir, double *const tiles) {
  const auto il = static_cast<size_t>(blockIdx.x / static_cast<uint32_t>(nj));
  const auto jl = static_cast<size_t>(blockIdx.x % static_cast<uint32_t>(nj));
  const auto nv = static_cast<size_t>(n_vir);
  // 64-bit: a row of tiles passes 2^31 elements long before its sides do.
  double *const tile = tiles + (nv * nv * (jl + (static_cast<size_t>(row_tiles) * il)));
  const bool divide = eps_vir != nullptr;
  const double e_ij = divide ? eps_i[il] + eps_j[jl] : 0.0;

  for (size_t a = threadIdx.x; a < nv; a += kFourWarps) {
    const double e_ija = divide ? e_ij - eps_vir[a] : 0.0;
    for (size_t b = a; b < nv; ++b) {
      const double t_ab = tile[a + (nv * b)];
      const double t_ba = tile[b + (nv * a)];
      const double over = divide ? e_ija - eps_vir[b] : 1.0;
      tile[a + (nv * b)] = ((direct * t_ab) + (exchange * t_ba)) / over;
      tile[b + (nv * a)] = ((direct * t_ba) + (exchange * t_ab)) / over;
    }
  }
}

} // namespace

} // namespace free_breakfast::device

extern "C" fb_launch_status fb_mp2_amplitudes(const wwr_stream stream, const int32_t n_occ,
                                              const int32_t n_vir, const int32_t i0,
                                              const int32_t ni, const int32_t j0, const int32_t nj,
                                              const double *const eps_occ,
                                              const double *const eps_vir, double *const row) {
  using namespace free_breakfast;
  // Subtractions, so no sum of two counts can overflow.
  if (n_occ < 1 || n_vir < 1 || ni < 1 || nj < 1 || i0 < 0 || j0 < 0 || ni > n_occ - i0 ||
      nj > n_occ - j0 || eps_occ == nullptr || eps_vir == nullptr || row == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  // One block a tile, on the grid's first axis, which takes 2^31 - 1 blocks.
  const int64_t tiles = int64_t{ni} * int64_t{nj};
  if (tiles > int64_t{0x7fffffff}) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  // The block pair's first tile: column j0 of the row's first orbital.
  const size_t tile = static_cast<size_t>(n_vir) * static_cast<size_t>(n_vir);
  double *const first = row + (tile * static_cast<size_t>(j0));
  // The C ABI's stream is the runtime's, behind a void *.
  device::tiles_kernel<<<static_cast<uint32_t>(tiles), kFourWarps, 0,
                         static_cast<wwr::wwrStream_t>(stream)>>>(
      n_vir, nj, n_occ, 2.0, -1.0, eps_occ + i0, eps_occ + j0, eps_vir, first);
  // The launch just enqueued, as a status: the C ABI's own wwr_get_last_error(),
  // whose wwr_status values are fb_launch_status's positive range.
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status fb_mp2_combine_tiles(const wwr_stream stream, const int32_t n_occ,
                                                 const int32_t n_vir, const int32_t i0,
                                                 const int32_t ni, const int32_t j0,
                                                 const int32_t nj, const double direct,
                                                 const double exchange, const double *const eps_occ,
                                                 const double *const eps_vir, double *const row) {
  using namespace free_breakfast;
  if (n_occ < 1 || n_vir < 1 || ni < 1 || nj < 1 || i0 < 0 || j0 < 0 || ni > n_occ - i0 ||
      nj > n_occ - j0 || (eps_occ == nullptr) != (eps_vir == nullptr) || row == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t tiles = int64_t{ni} * int64_t{nj};
  if (tiles > int64_t{0x7fffffff}) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const size_t tile = static_cast<size_t>(n_vir) * static_cast<size_t>(n_vir);
  double *const first = row + (tile * static_cast<size_t>(j0));
  // With no energies the kernel reads neither eps_i nor eps_j.
  const bool divide = eps_vir != nullptr;
  device::tiles_kernel<<<static_cast<uint32_t>(tiles), kFourWarps, 0,
                         static_cast<wwr::wwrStream_t>(stream)>>>(
      n_vir, nj, n_occ, direct, exchange, divide ? eps_occ + i0 : nullptr,
      divide ? eps_occ + j0 : nullptr, eps_vir, first);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status fb_mp2_density_factors(const wwr_stream stream, const int32_t n_vir,
                                                   const int32_t n_tiles, double *const tiles) {
  using namespace free_breakfast;
  if (n_vir < 1 || n_tiles < 1 || tiles == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  // sqrt(3) / 6, to the last bit of a double.
  constexpr double kRootThreeOverSix = 0.28867513459481288225;
  // One row of n_tiles tiles, no divisor: the orbital energies are not read.
  device::tiles_kernel<<<static_cast<uint32_t>(n_tiles), kFourWarps, 0,
                         static_cast<wwr::wwrStream_t>(stream)>>>(
      n_vir, n_tiles, 0, 0.5 + kRootThreeOverSix, 0.5 - kRootThreeOverSix, nullptr, nullptr,
      nullptr, tiles);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}
