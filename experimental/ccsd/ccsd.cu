// The element-wise half of the CCSD prototype: what a GEMM cannot do.
//
// - fb_ccsd_permute: out = alpha * permute(in) + beta * out, for a
//   row-major tensor of rank at most 4, into the whole of out or a block
//   of it. It is how the einsum on the Rust side lays an operand out for
//   its GEMM, how a GEMM's result is added into a target in another index
//   order, and how the gradient's whole-orbital tensors are assembled from
//   their occupied and virtual blocks.
// - fb_ccsd_divide_t1, fb_ccsd_divide_t2: the Jacobi step, each new
//   amplitude divided by its orbital-energy denominator.
//
// One source for both backends, compiled by build.rs as the kernel
// libraries' .cu are (nvcc under CUDA, clang -x hip under HIP), and
// launched through WarpWraps' parallel_for, one output element a thread.
// Each entry point returns the launch's status, the vendor's error code as
// an int32_t: 0 when the grid was queued (or there was nothing to do).

#include <cstddef>
#include <cstdint>

#include "extension/parallel_for/parallel_for.cuh"

namespace {

constexpr std::int32_t max_rank = 4;

struct shape {
  std::uint64_t dims[max_rank];        // the block's extents, slowest first
  std::uint64_t strides[max_rank];     // the input's stride along each block axis
  std::uint64_t out_strides[max_rank]; // the output's stride along each block axis
};

// parallel_for's device_functor: trivially copyable, and not copy-assignable
// through const scalar members (never a const member of class type).
struct permute_functor {
  shape s;
  const std::int32_t rank;
  const double alpha;
  const double beta;
  const double *const in;
  double *const out;

  __device__ void operator()(const std::uint64_t o) const {
    std::uint64_t rest = o;
    std::uint64_t src = 0;
    std::uint64_t dst = 0;
    for (std::int32_t k = rank - 1; k >= 0; --k) {
      const std::uint64_t x = rest % s.dims[k];
      rest /= s.dims[k];
      src += x * s.strides[k];
      dst += x * s.out_strides[k];
    }
    const double v = alpha * in[src];
    // beta == 0 overwrites, so an uninitialised target is never read.
    out[dst] = beta == 0.0 ? v : v + beta * out[dst];
  }
};

struct divide_t1_functor {
  const std::uint64_t nocc;
  const std::uint64_t nvir;
  const double *const eps;
  double *const t1;

  __device__ void operator()(const std::uint64_t x) const {
    const std::uint64_t a = x % nvir;
    const std::uint64_t i = x / nvir;
    t1[x] /= eps[i] - eps[nocc + a];
  }
};

struct divide_t2_functor {
  const std::uint64_t nocc;
  const std::uint64_t nvir;
  const double *const eps;
  double *const t2;

  __device__ void operator()(const std::uint64_t x) const {
    std::uint64_t rest = x;
    const std::uint64_t b = rest % nvir;
    rest /= nvir;
    const std::uint64_t a = rest % nvir;
    rest /= nvir;
    const std::uint64_t j = rest % nocc;
    const std::uint64_t i = rest / nocc;
    t2[x] /= eps[i] + eps[j] - eps[nocc + a] - eps[nocc + b];
  }
};

} // namespace

// out[dst(x)] = alpha * in[src(x)] + beta * out[dst(x)] over the
// n = prod(dims) multi-indices x of a block, row-major over dims[0..rank);
// src(x) = sum_k x_k strides[k], dst(x) = sum_k x_k out_strides[k]. With
// out_strides the block's own row-major strides it is a permute into a
// whole tensor; with a larger tensor's, an add into a block of it. rank is
// 0 to 4 (0: one element).
extern "C" int32_t fb_ccsd_permute(void *const stream, const int32_t rank,
                                   const uint64_t *const dims, const uint64_t *const strides,
                                   const uint64_t *const out_strides, const double alpha,
                                   const double *const in, const double beta, double *const out) {
  if (rank < 0 || rank > max_rank) {
    return -1;
  }
  shape s{};
  std::uint64_t n = 1;
  for (std::int32_t k = 0; k < rank; ++k) {
    s.dims[k] = dims[k];
    s.strides[k] = strides[k];
    s.out_strides[k] = out_strides[k];
    n *= dims[k];
  }
  return static_cast<int32_t>(wwr::extension::parallel_for<std::uint64_t>(
      static_cast<wwr::wwrStream_t>(stream), n, permute_functor{s, rank, alpha, beta, in, out}));
}

// t1[i, a] /= eps[i] - eps[nocc + a], t1 nocc x nvir row-major.
extern "C" int32_t fb_ccsd_divide_t1(void *const stream, const uint64_t nocc, const uint64_t nvir,
                                     const double *const eps, double *const t1) {
  return static_cast<int32_t>(wwr::extension::parallel_for<std::uint64_t>(
      static_cast<wwr::wwrStream_t>(stream), nocc * nvir, divide_t1_functor{nocc, nvir, eps, t1}));
}

// t2[i, j, a, b] /= eps[i] + eps[j] - eps[nocc + a] - eps[nocc + b],
// t2 nocc x nocc x nvir x nvir row-major.
extern "C" int32_t fb_ccsd_divide_t2(void *const stream, const uint64_t nocc, const uint64_t nvir,
                                     const double *const eps, double *const t2) {
  return static_cast<int32_t>(wwr::extension::parallel_for<std::uint64_t>(
      static_cast<wwr::wwrStream_t>(stream), nocc * nocc * nvir * nvir,
      divide_t2_functor{nocc, nvir, eps, t2}));
}
