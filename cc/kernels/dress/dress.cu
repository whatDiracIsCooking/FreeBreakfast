// The coupled-cluster t1-dressing of a batch of three-index rows and its
// launch wrapper (dress.h): the dress phase's B~_Q = (1 - t) B_Q (1 + t) by
// its blocks, n_mo n_act n_vir multiply-adds a row a side where the dense
// (1 +- t) products take n_mo^3. Written for this tree beside the
// permute-add, two kernels of one thread an output element at kFourWarps.
// One source for both backends -- nvcc under CUDA, clang -x hip under HIP.
//
// Each element's sum runs in ascending order on its own thread, so a row's
// dressing does not depend on the batch it is in: a gemm's would, its
// algorithm the library's choice by shape.
//
// Under dress.h's extern "C", an enqueue-only launch wrapper
// (docs/gpu_layer.md, "From bridge to C ABI"), so the status is the C ABI's
// wwr_get_last_error() and no vendor code crosses.

// Standard headers (via block_params.h and primitives.h) before the vendor
// runtime header, which under HIP must not precede libc++.
#include "block_params.h"
#include "primitives.h"

#include "dress/dress.h"

// wwr_get_last_error(): the launch status, already mapped onto wwr_status.
#include "runtime_api/wwr_capi_runtime_api.h"

// The device-pass gate: #errors outside a CUDA or HIP device compile.
#include <device_guard.h>

#include <runtime.h>

namespace free_breakfast::cc::device {

namespace {

// The orbital counts and t's leading dimension, by value.
struct Orbitals {
  int64_t frz;
  int64_t act;
  int64_t vir;
  int64_t n;
  int64_t ld_t;
};

// This thread's element, of a launch of kFourWarps a block.
__device__ int64_t element() {
  return (static_cast<int64_t>(blockIdx.x) * int64_t{kFourWarps}) +
         static_cast<int64_t>(threadIdx.x);
}

// bt = X = B (1 + t) over the m n^2 elements, count of them.
__global__ void __launch_bounds__(kFourWarps)
    right_kernel(const Orbitals o, const int64_t count, const double *const t,
                 const double *const b, double *const bt) {
  const int64_t e = element();
  if (e >= count) {
    return;
  }
  const int64_t q = e % o.n;
  const int64_t j = q - o.frz;
  double x = b[e];
  if (j >= 0 && j < o.act) {
    const double *const row = b + (e - q) + o.frz + o.act;
    for (int64_t v = 0; v < o.vir; ++v) {
      x += row[v] * t[(v * o.ld_t) + j];
    }
  }
  bt[e] = x;
}

// bt's virtual rows, X_aq - sum_k t_k^a X_kq, in place over the m n_vir n
// elements, count of them: the active rows it reads are not written.
__global__ void __launch_bounds__(kFourWarps)
    left_kernel(const Orbitals o, const int64_t count, const double *const t, double *const bt) {
  const int64_t e = element();
  if (e >= count) {
    return;
  }
  const int64_t q = e % o.n;
  const int64_t rest = e / o.n;
  const int64_t a = rest % o.vir;
  const int64_t row = (rest / o.vir) * o.n * o.n;
  const int64_t at = row + ((o.frz + o.act + a) * o.n) + q;
  double x = bt[at];
  for (int64_t k = 0; k < o.act; ++k) {
    x -= t[(a * o.ld_t) + k] * bt[row + ((o.frz + k) * o.n) + q];
  }
  bt[at] = x;
}

} // namespace

} // namespace free_breakfast::cc::device

extern "C" fb_launch_status fb_cc_dress(const wwr_stream stream, const int64_t m,
                                        const int32_t n_frz, const int32_t n_act,
                                        const int32_t n_vir, const double *const t,
                                        const int64_t ld_t, const double *const b,
                                        double *const bt) {
  using namespace free_breakfast;
  if (m < 0 || n_frz < 0 || n_act < 0 || n_vir < 0 || ld_t < int64_t{n_act} || t == nullptr ||
      b == nullptr || bt == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const int64_t n = int64_t{n_frz} + int64_t{n_act} + int64_t{n_vir};
  if (m == 0 || n == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  // One block of threads per kFourWarps elements, on the grid's first axis,
  // which takes 2^31 - 1 blocks: m is checked against that bound over n^2,
  // which fits, so the product cannot overflow.
  constexpr int64_t kMaxElements = int64_t{0x7fffffff} * int64_t{kFourWarps};
  if (m > kMaxElements / (n * n)) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const cc::device::Orbitals o{int64_t{n_frz}, int64_t{n_act}, int64_t{n_vir}, n, ld_t};
  // The C ABI's stream is the runtime's, behind a void *.
  const auto raw = static_cast<wwr::wwrStream_t>(stream);
  const int64_t all = m * n * n;
  cc::device::right_kernel<<<static_cast<uint32_t>(math::idivup(all, int64_t{kFourWarps})),
                             kFourWarps, 0, raw>>>(o, all, t, b, bt);
  // The launch just enqueued, as a status: the C ABI's own
  // wwr_get_last_error(), whose wwr_status values are fb_launch_status's
  // positive range.
  const auto right = static_cast<fb_launch_status>(wwr_get_last_error());
  const int64_t virtual_rows = m * int64_t{n_vir} * n;
  if (right != FB_LAUNCH_SUCCESS || virtual_rows == 0 || n_act == 0) {
    return right;
  }
  cc::device::left_kernel<<<static_cast<uint32_t>(math::idivup(virtual_rows, int64_t{kFourWarps})),
                            kFourWarps, 0, raw>>>(o, virtual_rows, t, bt);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}
