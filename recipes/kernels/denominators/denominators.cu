// Amplitudes' division by their orbital-energy denominators, a
// perturbative or Jacobi step's, and their launch wrappers
// (denominators.h). Ported from the CCSD prototype's
// experimental/ccsd/ccsd.cu by way of the coupled-cluster library, its parallel_for functors turned into kernels
// of one thread an amplitude at kFourWarps, and its one array of every
// orbital's energy into the active occupied and the virtual ones apart, so
// a frozen core is a pointer past it. One source for both backends -- nvcc
// under CUDA, clang -x hip under HIP.
//
// Under denominators.h's extern "C", enqueue-only launch wrappers
// (docs/gpu_layer.md, "From bridge to C ABI"), so the status is the C ABI's
// wwr_get_last_error() and no vendor code crosses.

// Standard headers (via block_params.h and primitives.h) before the vendor
// runtime header, which under HIP must not precede libc++.
#include "block_params.h"
#include "primitives.h"

#include "denominators/denominators.h"

// wwr_get_last_error(): the launch status, already mapped onto wwr_status.
#include "runtime_api/wwr_capi_runtime_api.h"

// The device-pass gate: #errors outside a CUDA or HIP device compile.
#include <device_guard.h>

#include <runtime.h>

namespace free_breakfast::device {

namespace {

// The amplitude this thread divides, of n.
__device__ int64_t amplitude() {
  return (static_cast<int64_t>(blockIdx.x) * int64_t{kFourWarps}) +
         static_cast<int64_t>(threadIdx.x);
}

// t1[i, a] /= e_i - e_a over the n_occ x n_vir singles.
__global__ void __launch_bounds__(kFourWarps)
    divide_t1_kernel(const int64_t n_vir, const int64_t n, const double *const eps_occ,
                     const double *const eps_vir, double *const t1) {
  const int64_t x = amplitude();
  if (x >= n) {
    return;
  }
  t1[x] /= eps_occ[x / n_vir] - eps_vir[x % n_vir];
}

// t2[i, j, a, b] /= e_i + e_j - e_a - e_b over the n_occ^2 n_vir^2 doubles.
__global__ void __launch_bounds__(kFourWarps)
    divide_t2_kernel(const int64_t n_occ, const int64_t n_vir, const int64_t n,
                     const double *const eps_occ, const double *const eps_vir, double *const t2) {
  const int64_t x = amplitude();
  if (x >= n) {
    return;
  }
  int64_t rest = x;
  const int64_t b = rest % n_vir;
  rest /= n_vir;
  const int64_t a = rest % n_vir;
  rest /= n_vir;
  const int64_t j = rest % n_occ;
  const int64_t i = rest / n_occ;
  t2[x] /= eps_occ[i] + eps_occ[j] - eps_vir[a] - eps_vir[b];
}

// The blocks of kFourWarps threads n amplitudes take, or 0 past the grid's
// first axis, 2^31 - 1 blocks.
int64_t blocks_for(const int64_t n) {
  const int64_t blocks = math::idivup(n, int64_t{kFourWarps});
  return blocks > int64_t{0x7fffffff} ? 0 : blocks;
}

} // namespace

} // namespace free_breakfast::device

extern "C" fb_launch_status fb_recipes_divide_t1(const wwr_stream stream, const int32_t n_occ,
                                                 const int32_t n_vir, const double *const eps_occ,
                                                 const double *const eps_vir, double *const t1) {
  using namespace free_breakfast;
  if (n_occ < 1 || n_vir < 1 || eps_occ == nullptr || eps_vir == nullptr || t1 == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  // Two positive int32_t: the product fits.
  const int64_t n = int64_t{n_occ} * int64_t{n_vir};
  const int64_t blocks = device::blocks_for(n);
  if (blocks == 0) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  // The C ABI's stream is the runtime's, behind a void *.
  device::divide_t1_kernel<<<static_cast<uint32_t>(blocks), kFourWarps, 0,
                             static_cast<wwr::wwrStream_t>(stream)>>>(int64_t{n_vir}, n, eps_occ,
                                                                      eps_vir, t1);
  // The launch just enqueued, as a status: the C ABI's own
  // wwr_get_last_error(), whose wwr_status values are fb_launch_status's
  // positive range.
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status fb_recipes_divide_t2(const wwr_stream stream, const int32_t n_occ,
                                                 const int32_t n_vir, const double *const eps_occ,
                                                 const double *const eps_vir, double *const t2) {
  using namespace free_breakfast;
  if (n_occ < 1 || n_vir < 1 || eps_occ == nullptr || eps_vir == nullptr || t2 == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  // (n_occ n_vir)^2 < 2^62: no overflow.
  const int64_t pair = int64_t{n_occ} * int64_t{n_vir};
  const int64_t n = pair * pair;
  const int64_t blocks = device::blocks_for(n);
  if (blocks == 0) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  device::divide_t2_kernel<<<static_cast<uint32_t>(blocks), kFourWarps, 0,
                             static_cast<wwr::wwrStream_t>(stream)>>>(
      int64_t{n_occ}, int64_t{n_vir}, n, eps_occ, eps_vir, t2);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}
