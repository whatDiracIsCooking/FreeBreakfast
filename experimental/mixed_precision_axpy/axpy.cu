// y <- alpha x + y with alpha and y fp64 and x fp32: each x[i] is widened to
// fp64 (exact) and folded in by one fused multiply-add, so every element is the
// correctly rounded alpha * x[i] + y[i], the host's f64::mul_add bit for bit.
//
// One source for both backends, compiled by build.rs as the kernel libraries'
// .cu are (nvcc under CUDA, clang -x hip under HIP), and launched through
// WarpWraps' parallel_for: one index per thread, four warps a block.

#include <cstddef>
#include <cstdint>

#include "extension/parallel_for/parallel_for.cuh"
#include "wrappers/math/math.cuh"

namespace {

// parallel_for's device_functor: trivially copyable, and not copy-assignable
// through its const scalar members. alpha is a scalar, so it may be const too.
struct axpy_functor {
  const double alpha;
  const float *const x;
  double *const y;

  __device__ void operator()(const std::size_t i) const {
    y[i] = wwr::fma(alpha, static_cast<double>(x[i]), y[i]);
  }
};

} // namespace

// The C ABI's stream is the runtime's, behind a void *. Returns the launch's
// status, the vendor's error code as an int32_t: 0 when the grid was queued (or n is 0).
extern "C" int32_t fb_mp_axpy(void *const stream, const uint64_t n, const double alpha,
                              const float *const x, double *const y) {
  return static_cast<int32_t>(wwr::extension::parallel_for<std::size_t>(
      static_cast<wwr::wwrStream_t>(stream), static_cast<std::size_t>(n),
      axpy_functor{alpha, x, y}));
}
