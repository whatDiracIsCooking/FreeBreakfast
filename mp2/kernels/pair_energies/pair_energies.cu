// The closed-shell DF-MP2 pair energies of one block pair of occupied
// orbitals, reduced on the card from the block pair's (ia|jb), and their
// launch wrapper (pair_energies.h). One source for both backends -- nvcc
// under CUDA, clang -x hip under HIP.
//
// With T_ab = (ia|jb) for a pair of occupied orbitals i and j, the pair's
// share of the correlation energy is, in its two spin parts,
//
//     e_os(i, j) = sum_ab T_ab^2 / D_ab,
//     e_ss(i, j) = sum_ab T_ab (T_ab - T_ba) / D_ab,
//     D_ab = eps_i + eps_j - eps_a - eps_b,
//
// the exchange integral (ib|ja) being T_ba, an element of the same
// n_vir x n_vir tile. So a tile is reduced with no second tile in reach, by
// one block of threads, and two numbers leave it.
//
// The workspace's own, with no C++ ancestor: the reduction the deleted
// prototype (docs/measured/mp2.md, "Measured") ran on the host after
// bringing every (ia|jb) down, here
// under pair_energies.h's extern "C", enqueue-only launch wrapper
// (docs/gpu_layer.md, "From bridge to C ABI"), so the status is the C ABI's
// wwr_get_last_error() and no vendor code crosses.

// block_reduce.cuh first: it orders its standard headers ahead of the vendor
// runtime header, which under HIP must not precede libc++. It brings
// primitives.h's math:: and block_params.h with it.
#include "block_reduce.cuh"

#include "pair_energies/pair_energies.h"

// wwr_get_last_error(): the launch status, already mapped onto wwr_status.
#include "runtime_api/wwr_capi_runtime_api.h"

// The device-pass gate: #errors outside a CUDA or HIP device compile.
#include <device_guard.h>

#include <runtime.h>

namespace free_breakfast::device {

namespace {

namespace cg = cooperative_groups;

// A tile's block: four warps, kFourWarps threads.
constexpr uint32_t kTileWarps = 4;
static_assert(kTileWarps * kWarpSize == kFourWarps, "a tile's block is kFourWarps threads");

// The side of the square pieces a tile is read in: a piece and its
// transpose's partner are each kPiece columns of kPiece contiguous doubles,
// a warp's coalesced reads, so neither T_ab nor T_ba is read a column apart
// a lane. Reading T_ba straight from v, a lane a column of the tile apart,
// took a cache line for each double, and the lines a block revisits across
// b stopped fitting in cache once a launch had more than about a hundred
// tiles in flight: 150 us a tile at 64 tiles a launch, 420 to 460 us at
// 256 to 1024, at any leading dimension, on the gfx1200 (#2763).
constexpr uint32_t kPiece = 32;
static_assert(kPiece * kPiece % kFourWarps == 0, "a piece is whole rounds of the block");

struct PairAdd {
  __device__ double operator()(const double a, const double b) const { return a + b; }
};

// One block per tile, blockIdx.x = (i - i0) + ni (j - j0): the block folds
// the tile's two sums and thread 0 writes them. The tile is walked a pair
// of pieces at a time, P = T[A, B] and Q = T[B, A] for the row piece A at or
// before the column piece B, each staged in shared memory with coalesced
// reads; an element of P and its mirror in Q share one D_ab, and give both
// (a, b) and (b, a)'s terms, so the tile is read once. Every thread makes
// both block_reduce calls (they are collectives), each into its own
// partials array, so no barrier is needed between them.
//
// The sums' order is fixed by the launch shape alone: a thread adds its
// elements' terms piece pair by piece pair, the block folds its threads in
// thread order.
__global__ void __launch_bounds__(kFourWarps)
    pair_energies_kernel(const int32_t n_occ, const int32_t n_vir, const int32_t i0,
                         const int32_t ni, const int32_t j0, const double *const v,
                         const double *const eps_occ, const double *const eps_vir,
                         double *const pairs) {
  const auto il = static_cast<int32_t>(blockIdx.x % static_cast<uint32_t>(ni));
  const auto jl = static_cast<int32_t>(blockIdx.x / static_cast<uint32_t>(ni));
  const auto i = static_cast<size_t>(i0 + il);
  const auto j = static_cast<size_t>(j0 + jl);
  const auto nv = static_cast<size_t>(n_vir);
  // v's leading dimension, and the tile's first element in it. 64-bit: a
  // block pair's (ia|jb) pass 2^31 elements long before its sides do.
  const size_t ld = static_cast<size_t>(ni) * nv;
  const double *const tile =
      v + (nv * static_cast<size_t>(il)) + (ld * nv * static_cast<size_t>(jl));
  const double e_ij = eps_occ[i] + eps_occ[j];
  const auto block = cg::this_thread_block();

  // Column c of a piece is p[c][0..kPiece); the padding staggers a column
  // read across a warp, Q's, over the banks.
  __shared__ double p[kPiece][kPiece + 1];
  __shared__ double q[kPiece][kPiece + 1];
  const size_t pieces = math::idivup(nv, size_t{kPiece});

  double os{0};
  double ss{0};
  for (size_t bp = 0; bp < pieces; ++bp) {
    for (size_t ap = 0; ap <= bp; ++ap) {
      const size_t a0 = ap * kPiece;
      const size_t b0 = bp * kPiece;
      for (uint32_t e = threadIdx.x; e < kPiece * kPiece; e += kFourWarps) {
        const uint32_t r = e % kPiece;
        const uint32_t c = e / kPiece;
        const bool in_p = a0 + r < nv && b0 + c < nv;
        const bool in_q = b0 + r < nv && a0 + c < nv;
        p[c][r] = in_p ? tile[(a0 + r) + (ld * (b0 + c))] : 0.0;
        q[c][r] = in_q ? tile[(b0 + r) + (ld * (a0 + c))] : 0.0;
      }
      block.sync();
      for (uint32_t e = threadIdx.x; e < kPiece * kPiece; e += kFourWarps) {
        const uint32_t r = e % kPiece;
        const uint32_t c = e / kPiece;
        const size_t a = a0 + r;
        const size_t b = b0 + c;
        if (a < nv && b < nv) {
          // T_ab and T_ba, a = a0 + r and b = b0 + c.
          const double t_ab = p[c][r];
          const double t_ba = q[r][c];
          const double over = 1.0 / (e_ij - eps_vir[a] - eps_vir[b]);
          os += t_ab * t_ab * over;
          ss += (t_ab - t_ba) * t_ab * over;
          // On a diagonal piece P is Q, and (b, a) is another thread's
          // element; off it, (b, a) is in no other piece pair.
          if (ap != bp) {
            os += t_ba * t_ba * over;
            ss += (t_ba - t_ab) * t_ba * over;
          }
        }
      }
      // The next pair's staging overwrites what this one read.
      block.sync();
    }
  }

  __shared__ double partials_os[kTileWarps];
  __shared__ double partials_ss[kTileWarps];
  const PairAdd add{};
  os = block_reduce<kTileWarps>(block, partials_os, os, add);
  ss = block_reduce<kTileWarps>(block, partials_ss, ss, add);

  if (threadIdx.x == 0) {
    const auto no = static_cast<size_t>(n_occ);
    const size_t at = i + (no * j);
    pairs[at] = os;
    pairs[(no * no) + at] = ss;
  }
}

} // namespace

} // namespace free_breakfast::device

extern "C" fb_launch_status fb_mp2_pair_energies(const wwr_stream stream, const int32_t n_occ,
                                                 const int32_t n_vir, const int32_t i0,
                                                 const int32_t ni, const int32_t j0,
                                                 const int32_t nj, const double *const v,
                                                 const double *const eps_occ,
                                                 const double *const eps_vir, double *const pairs) {
  using namespace free_breakfast;
  // Subtractions, so no sum of two counts can overflow.
  if (n_occ < 1 || n_vir < 1 || ni < 1 || nj < 1 || i0 < 0 || j0 < 0 || ni > n_occ - i0 ||
      nj > n_occ - j0 || v == nullptr || eps_occ == nullptr || eps_vir == nullptr ||
      pairs == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  // One block a tile, on the grid's first axis, which takes 2^31 - 1 blocks.
  const int64_t tiles = int64_t{ni} * int64_t{nj};
  if (tiles > int64_t{0x7fffffff}) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  // The C ABI's stream is the runtime's, behind a void *.
  device::pair_energies_kernel<<<static_cast<uint32_t>(tiles), kFourWarps, 0,
                                 static_cast<wwr::wwrStream_t>(stream)>>>(
      n_occ, n_vir, i0, ni, j0, v, eps_occ, eps_vir, pairs);
  // The launch just enqueued, as a status: the C ABI's own wwr_get_last_error(),
  // whose wwr_status values are fb_launch_status's positive range.
  return static_cast<fb_launch_status>(wwr_get_last_error());
}
