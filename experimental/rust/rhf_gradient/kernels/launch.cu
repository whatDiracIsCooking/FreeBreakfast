// The one C entry point of libfb_rhf_gradient_kernels.so: a launch of the
// generated ssgeri3<la, lb, lP> over one class's cells, as the C++ tree's
// cpp-final:src/integrals/eri/density_fitting/gradient/gradient_launch.cu
// launches its Cartesian geri3 (three_center_gradient_class), with the
// vendor's last error as the status.

#include "felizjueves/runtime.h"

#include <cstddef>
#include <cstdint>

#include "block_params.h"
#include "primitives.h"

#include "ssgeri3.h"

namespace {

constexpr int32_t kMaxL = 3;    // the orbital shells' ladder, f
constexpr int32_t kMaxAuxL = 6; // the aux shells', i
constexpr int32_t kInvalid = -1;

static_assert(sizeof(ssgeri3_kernels) / sizeof(ssgeri3_kernels[0]) == kMaxL + 1);
static_assert(sizeof(ssgeri3_kernels[0][0]) / sizeof(ssgeri3_kernels[0][0][0]) == kMaxAuxL + 1);

#if defined(__HIP__)
using Stream = hipStream_t;
int32_t last_error() {
  return static_cast<int32_t>(hipGetLastError());
}
#else
using Stream = cudaStream_t;
int32_t last_error() {
  return static_cast<int32_t>(cudaGetLastError());
}
#endif

} // namespace

/// Add class (la, lb, lp)'s share of sum_mnP gamma_mnP d(mn|P)/dR into the
/// n_atom x 3 g, on stream: one thread per cell, each adding atomically.
///
/// bra: 13 segments of n_bra_rec doubles (zeta, P, P - A, P - B, s, alpha,
/// beta: the mmd records); aux: 5 segments of n_aux_rec (the centre, the
/// exponent, the weight); cells: 10 segments of n_cell int32s (the pair's
/// record range, the aux shell's, off_a, off_b, off_p, atom_a, atom_b,
/// atom_p, each offset a spherical one). gamma is in real solid harmonics on
/// all three indices, (m, n, P) at (m n_ao + n) n_aux + P, n_ao and n_aux the
/// spherical counts.
///
/// Returns 0, the vendor's launch error, or -1 for arguments no kernel
/// takes.
extern "C" int32_t fb_rhf_gradient_three_center_class(
    void *stream, int32_t la, int32_t lb, int32_t lp, int32_t n_bra_rec, const double *bra,
    int32_t n_aux_rec, const double *aux, int32_t n_cell, const int32_t *cells, int32_t n_ao,
    int32_t n_aux, int32_t n_atom, const double *gamma, double *g) {
  if (la < 0 || lb < la || lb > kMaxL || lp < 0 || lp > kMaxAuxL || n_bra_rec < 1 ||
      n_aux_rec < 1 || n_cell < 1 || n_ao < 1 || n_aux < 1 || n_atom < 1 || bra == nullptr ||
      aux == nullptr || cells == nullptr || gamma == nullptr || g == nullptr) {
    return kInvalid;
  }
  const auto b = [&](const int32_t f) { return bra + (static_cast<size_t>(f) * n_bra_rec); };
  const auto a = [&](const int32_t f) { return aux + (static_cast<size_t>(f) * n_aux_rec); };
  const auto c = [&](const int32_t f) { return cells + (static_cast<size_t>(f) * n_cell); };
  const auto kernel = ssgeri3_kernels[la][lb][lp];
  const uint32_t blocks =
      free_breakfast::math::idivup(static_cast<uint32_t>(n_cell), free_breakfast::kFourWarps);
  kernel<<<blocks, free_breakfast::kFourWarps, 0, static_cast<Stream>(stream)>>>(
      n_cell, n_bra_rec, n_aux_rec, n_ao, n_aux, n_atom, b(0), b(1), b(2), b(3), b(4), b(5), b(6),
      b(7), b(8), b(9), b(10), b(11), b(12), a(0), a(1), a(2), a(3), a(4), c(0), c(1), c(2), c(3),
      c(4), c(5), c(6), c(7), c(8), c(9), gamma, g);
  return last_error();
}
