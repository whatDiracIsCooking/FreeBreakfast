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
// D_ab symmetric in a and b, so the elements (a, b) and (b, a) are turned
// together by one thread, staged in shared memory a 32 x 32 piece and its
// mirror at a time, and no second buffer is needed:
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
// primitives.h's math::, cooperative groups and block_params.h with it.
#include "block_reduce.cuh"

#include "amplitudes/amplitudes.h"

// wwr_get_last_error(): the launch status, already mapped onto wwr_status.
#include "runtime_api/wwr_capi_runtime_api.h"

// The device-pass gate: #errors outside a CUDA or HIP device compile.
#include <device_guard.h>

#include <runtime.h>

namespace free_breakfast::device {

namespace {

namespace cg = cooperative_groups;

// The side of the square pieces a tile is turned in: a piece and its
// mirror are each kPiece columns of kPiece contiguous doubles, a warp's
// coalesced reads and writes, so neither T_ab nor T_ba is touched a column
// apart a lane. Reading and writing T_ba straight from the tile, a lane a
// column apart, took a cache line for each double, as it did in
// pair_energies (#2763, #2770).
constexpr uint32_t kPiece = 32;
static_assert(kPiece * kPiece % kFourWarps == 0, "a piece is whole rounds of the block");

// One block per tile, blockIdx.x = jl + nj il, kFourWarps threads: tile
// (il, jl) is the one n_vir^2 (jl + row_tiles il) doubles past tiles. The
// tile is walked a pair of pieces at a time, P = T[A, B] and Q = T[B, A]
// for the row piece A at or before the column piece B, each staged in
// shared memory with coalesced reads. A thread takes an element of P and
// its mirror in Q, which share one D_ab, and turns both in shared memory;
// the pair is then written back, coalesced, before the next is staged.
// So every unordered pair of virtuals is one thread's and the tile is
// turned in place with no second buffer. On a diagonal piece P and Q are
// two copies of one piece, the mirror of (a, b) another thread's (b, a),
// which turns them to the same two values; P alone is written back.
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
  const auto block = cg::this_thread_block();

  // Column c of a piece is p[c][0..kPiece); the padding staggers a column
  // read across a warp, Q's, over the banks.
  __shared__ double p[kPiece][kPiece + 1];
  __shared__ double q[kPiece][kPiece + 1];
  const size_t pieces = math::idivup(nv, size_t{kPiece});

  for (size_t bp = 0; bp < pieces; ++bp) {
    for (size_t ap = 0; ap <= bp; ++ap) {
      const size_t a0 = ap * kPiece;
      const size_t b0 = bp * kPiece;
      for (uint32_t e = threadIdx.x; e < kPiece * kPiece; e += kFourWarps) {
        const uint32_t r = e % kPiece;
        const uint32_t c = e / kPiece;
        const bool in_p = a0 + r < nv && b0 + c < nv;
        const bool in_q = b0 + r < nv && a0 + c < nv;
        p[c][r] = in_p ? tile[(a0 + r) + (nv * (b0 + c))] : 0.0;
        q[c][r] = in_q ? tile[(b0 + r) + (nv * (a0 + c))] : 0.0;
      }
      block.sync();
      for (uint32_t e = threadIdx.x; e < kPiece * kPiece; e += kFourWarps) {
        const uint32_t r = e % kPiece;
        const uint32_t c = e / kPiece;
        const size_t a = a0 + r;
        const size_t b = b0 + c;
        if (a < nv && b < nv) {
          // T_ab and T_ba, a = a0 + r and b = b0 + c: p[c][r] and q[r][c]
          // are this thread's alone, read before either is written.
          const double t_ab = p[c][r];
          const double t_ba = q[r][c];
          const double over = divide ? e_ij - eps_vir[a] - eps_vir[b] : 1.0;
          p[c][r] = ((direct * t_ab) + (exchange * t_ba)) / over;
          q[r][c] = ((direct * t_ba) + (exchange * t_ab)) / over;
        }
      }
      block.sync();
      for (uint32_t e = threadIdx.x; e < kPiece * kPiece; e += kFourWarps) {
        const uint32_t r = e % kPiece;
        const uint32_t c = e / kPiece;
        if (a0 + r < nv && b0 + c < nv) {
          tile[(a0 + r) + (nv * (b0 + c))] = p[c][r];
        }
        if (ap != bp && b0 + r < nv && a0 + c < nv) {
          tile[(b0 + r) + (nv * (a0 + c))] = q[c][r];
        }
      }
      // The next pair's staging overwrites what this one wrote back.
      block.sync();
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
