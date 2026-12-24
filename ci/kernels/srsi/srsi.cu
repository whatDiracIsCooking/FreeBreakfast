// PC-NEVPT2's Srsi reverse walk on the device (srsi.h): a batch's finish and
// its multipliers' seed-free terms, the two host loops
// mcscf/gpu/src/nevpt2/pc.rs's finish_shifted and pc_adjoint.rs's Terms::walk
// ran at Class::Srsi. Ported from experimental/srsi_reverse's
// kernels/finish.cu and kernels/terms.cu, each element bitwise the host's.
// One source for both backends -- nvcc under CUDA, clang -x hip under HIP.
//
// finish puts one thread on each tuple, grid-strided over at most
// kFinishBlocks blocks of kFourWarps; each block folds its threads' sums in
// shared memory into one row of partials, and one block folds the rows into
// out. terms puts one thread on each tuple, writing its rows and its dots into
// scratch, then one block on each sum, which folds its tuples' dots in a fixed
// order and adds them onto the caller's running total. Nothing is atomic, so
// a result is the same on every run. Each product by 2 or 4 is exact, so each
// written element is the host's to the bit whether or not the compiler fuses
// it.
//
// Under srsi.h's extern "C", enqueue-only launch wrappers (docs/gpu_layer.md,
// "From bridge to C ABI"), so the status is the C ABI's wwr_get_last_error()
// and no vendor code crosses.

// Standard headers (via block_params.h and primitives.h) before the vendor
// runtime header, which under HIP must not precede libc++.
#include "block_params.h"
#include "primitives.h"

#include "srsi/srsi.h"

// wwr_get_last_error(): the launch status, already mapped onto wwr_status.
#include "runtime_api/wwr_capi_runtime_api.h"

// The device-pass gate: #errors outside a CUDA or HIP device compile.
#include <device_guard.h>

#include <runtime.h>

namespace free_breakfast::ci::device {

namespace {

constexpr int32_t kFields = FB_CI_SRSI_FINISH_FIELDS;
// The most blocks finish launches, so its partials' rows.
constexpr int64_t kFinishBlocks = 2048;
// The most blocks the terms' grid strides over.
constexpr int64_t kTermsBlocks = 65535;

__device__ bool is_nan(const double x) {
  return x != x;
}

__device__ double magnitude(const double x) {
  return x < 0.0 ? -x : x;
}

// The larger, a NaN ignored: f64::max, Poles::add's largest.
__device__ double num_max(const double a, const double b) {
  return is_nan(b) ? a : (is_nan(a) ? b : (b > a ? b : a));
}

// A pole: its D and its amplitude y / D.
struct Pole {
  double den;
  double g;
};

// finish's fields, in out's order.
struct Sums {
  double terms;
  double scale;
  double live;
  Pole nearest;
  Pole strongest;
  double largest;
};

// Poles::add's rule: a later pole is the nearest when its D is a NaN or
// nearer zero, the strongest when its amplitude is a NaN or larger.
__device__ Pole nearer(const Pole &a, const Pole &b) {
  return (is_nan(b.den) || magnitude(b.den) < magnitude(a.den)) ? b : a;
}
__device__ Pole stronger(const Pole &a, const Pole &b) {
  return (is_nan(b.g) || magnitude(b.g) > magnitude(a.g)) ? b : a;
}

__device__ Sums empty() {
  // Poles::new(): an infinite nearest, a zero strongest and largest.
  return Sums{0.0, 0.0, 0.0, Pole{__builtin_huge_val(), 0.0}, Pole{0.0, 0.0}, 0.0};
}

__device__ Sums fold(const Sums &a, const Sums &b) {
  return Sums{a.terms + b.terms,
              a.scale + b.scale,
              a.live + b.live,
              nearer(a.nearest, b.nearest),
              stronger(a.strongest, b.strongest),
              num_max(a.largest, b.largest)};
}

__device__ void store(double *const row, const Sums &s) {
  row[0] = s.terms;
  row[1] = s.scale;
  row[2] = s.live;
  row[3] = s.nearest.den;
  row[4] = s.nearest.g;
  row[5] = s.strongest.den;
  row[6] = s.strongest.g;
  row[7] = s.largest;
}

__device__ Sums load(const double *const row) {
  return Sums{row[0], row[1], row[2], Pole{row[3], row[4]}, Pole{row[5], row[6]}, row[7]};
}

// The block's sums folded onto thread 0's, a tree over kFourWarps, the lower
// thread's first.
__device__ Sums block_fold(Sums mine) {
  __shared__ double shared[kFields][kFourWarps];
  const uint32_t t = threadIdx.x;
  for (uint32_t offset = kFourWarps / 2; offset > 0; offset /= 2) {
    if (t >= offset && t < 2 * offset) {
      double row[kFields];
      store(row, mine);
      for (int32_t f = 0; f < kFields; ++f) {
        shared[f][t] = row[f];
      }
    }
    __syncthreads();
    if (t < offset) {
      double row[kFields];
      for (int32_t f = 0; f < kFields; ++f) {
        row[f] = shared[f][t + offset];
      }
      mine = fold(mine, load(row));
    }
    __syncthreads();
  }
  return mine;
}

__global__ void __launch_bounds__(kFourWarps)
    finish_kernel(const int64_t tuples, const int32_t nv, const int32_t nc, const int32_t m,
                  const double *const y, const double *const lambda, const double *const ev_batch,
                  const double *const ev, const double *const ec, const bool has_dead,
                  const double dead, double *const partials) {
  Sums mine = empty();
  const int64_t stride = int64_t{gridDim.x} * kFourWarps;
  const int64_t rows = tuples * m;
  for (int64_t t = (int64_t{blockIdx.x} * kFourWarps) + threadIdx.x; t < tuples; t += stride) {
    const int64_t i = t % nc;
    const int64_t s = (t / nc) % nv;
    const int64_t r = t / (int64_t{nc} * nv);
    const double delta = ev_batch[r] + ev[s] - ec[i];
    const double *const own = y + (t * m);
    const double *const partner = y + rows + (t * m);
    double floor = 0.0;
    if (has_dead) {
      double scale = 0.0;
      for (int32_t k = 0; k < m; ++k) {
        scale = num_max(scale, magnitude(own[k]));
      }
      for (int32_t k = 0; k < m; ++k) {
        scale = num_max(scale, magnitude(partner[k]));
      }
      floor = dead * scale;
    }
    for (int32_t k = 0; k < m; ++k) {
      const double yk = own[k];
      const double pk = partner[k];
      if (has_dead && !(magnitude(yk) > floor || magnitude(pk) > floor || is_nan(yk))) {
        continue;
      }
      const double den = lambda[k] + delta;
      const double yp = yk * pk;
      mine.terms += (2.0 * yk * yk - yp) / den;
      mine.scale += (2.0 * yk * yk + magnitude(yp)) / magnitude(den);
      mine.live += 1.0;
      const Pole pole{den, yk / den};
      mine.nearest = nearer(mine.nearest, pole);
      mine.strongest = stronger(mine.strongest, pole);
      mine.largest = num_max(mine.largest, magnitude(den));
    }
  }
  mine = block_fold(mine);
  if (threadIdx.x == 0) {
    store(partials + (int64_t{blockIdx.x} * kFields), mine);
  }
}

// The blocks' rows folded into out, one block.
__global__ void __launch_bounds__(kFourWarps)
    finish_fold_kernel(const int64_t blocks, const double *const partials, double *const out) {
  Sums mine = empty();
  for (int64_t b = threadIdx.x; b < blocks; b += kFourWarps) {
    mine = fold(mine, load(partials + (b * kFields)));
  }
  mine = block_fold(mine);
  if (threadIdx.x == 0) {
    store(out, mine);
  }
}

__global__ void __launch_bounds__(kFourWarps)
    terms_kernel(const int64_t tuples, const int32_t nv, const int32_t nc, const int32_t m,
                 const int32_t nbra, const double *const y, const double *const ys,
                 const double *const lambda, const double *const ev_batch, const double *const ev,
                 const double *const ec, double *const a_terms, double *const y_terms,
                 double *const w_out, double *const delta_out, double *const dots) {
  const int64_t stride = int64_t{gridDim.x} * kFourWarps;
  const int64_t rows = tuples * m;
  const int64_t dot_rows = 1 + (2 * int64_t{nbra});
  double *const abs_dots = dots + (dot_rows * tuples);
  for (int64_t t = (int64_t{blockIdx.x} * kFourWarps) + threadIdx.x; t < tuples; t += stride) {
    const int64_t i = t % nc;
    const int64_t s = (t / nc) % nv;
    const int64_t r = t / (int64_t{nc} * nv);
    const double delta = ev_batch[r] + ev[s] - ec[i];
    delta_out[t] = delta;
    const int64_t o = t * m;
    double own = 0.0;
    double own_abs = 0.0;
    for (int32_t k = 0; k < m; ++k) {
      const double den = lambda[k] + delta;
      const double g = y[o + k] / den;
      const double gx = y[rows + o + k] / den;
      const double w = 2.0 * g - gx;
      a_terms[o + k] = g;
      w_out[o + k] = w;
      y_terms[o + k] = -(4.0 * g - gx);
      own += g * w;
      own_abs += magnitude(g * w);
    }
    dots[t] = own;
    abs_dots[t] = own_abs;
    for (int32_t b = 0; b < nbra; ++b) {
      const int64_t at = (int64_t{b} * rows) + o;
      double bra = 0.0;
      double bra_abs = 0.0;
      double coupling = 0.0;
      double coupling_abs = 0.0;
      for (int32_t k = 0; k < m; ++k) {
        const double yb = ys[at + k];
        const double gb = yb / (lambda[k] + delta);
        const double w = w_out[o + k];
        a_terms[rows + at + k] = gb;
        y_terms[rows + at + k] = -2.0 * gb;
        bra += gb * w;
        bra_abs += magnitude(gb * w);
        coupling += yb * w;
        coupling_abs += magnitude(yb * w);
      }
      dots[((1 + b) * tuples) + t] = bra;
      abs_dots[((1 + b) * tuples) + t] = bra_abs;
      dots[((1 + nbra + b) * tuples) + t] = coupling;
      abs_dots[((1 + nbra + b) * tuples) + t] = coupling_abs;
    }
  }
}

// One block a sum: its tuples' dots summed, with their absolute sums, and
// added onto its running totals.
__global__ void __launch_bounds__(kFourWarps)
    terms_sums_kernel(const int64_t tuples, const int32_t nb, const int32_t nv, const int32_t nc,
                      const int32_t b0, const int32_t nbra, const double *const dots,
                      double *const sums) {
  __shared__ double shared[2][kFourWarps];
  const int64_t e = blockIdx.x;
  const int64_t sets = 1 + int64_t{nbra};
  const int64_t outputs = (sets * (int64_t{nc} + nv)) + nbra;
  const double *const abs_dots = dots + ((1 + (2 * int64_t{nbra})) * tuples);
  // The sum's dot row, its count of tuples, and its sign: core i (-sum over
  // r, s), virtual v (over its r's s, i, then over its s's r, i), or a bra's
  // coupling (-sum over every tuple).
  int64_t row = 0;
  int64_t count = 0;
  double sign = 1.0;
  int64_t i = 0;
  int64_t v = 0;
  int64_t own_count = 0;
  int32_t kind = 0;
  if (e < sets * nc) {
    row = e / nc;
    i = e % nc;
    count = int64_t{nb} * nv;
    sign = -1.0;
  } else if (e < sets * (int64_t{nc} + nv)) {
    kind = 1;
    row = (e - (sets * nc)) / nv;
    v = (e - (sets * nc)) % nv;
    own_count = (v >= b0 && v < int64_t{b0} + nb) ? int64_t{nv} * nc : 0;
    count = own_count + (int64_t{nb} * nc);
  } else {
    kind = 2;
    row = sets + (e - (sets * (int64_t{nc} + nv)));
    count = tuples;
    sign = -1.0;
  }
  double sum = 0.0;
  double abs_sum = 0.0;
  for (int64_t u = threadIdx.x; u < count; u += kFourWarps) {
    int64_t t = u;
    if (kind == 0) {
      t = (u * nc) + i;
    } else if (kind == 1) {
      t = u < own_count ? ((v - b0) * nv * nc) + u
                        : (((((u - own_count) / nc) * nv) + v) * nc) + ((u - own_count) % nc);
    }
    sum += dots[(row * tuples) + t];
    abs_sum += abs_dots[(row * tuples) + t];
  }
  const uint32_t x = threadIdx.x;
  for (uint32_t offset = kFourWarps / 2; offset > 0; offset /= 2) {
    if (x >= offset && x < 2 * offset) {
      shared[0][x] = sum;
      shared[1][x] = abs_sum;
    }
    __syncthreads();
    if (x < offset) {
      sum += shared[0][x + offset];
      abs_sum += shared[1][x + offset];
    }
    __syncthreads();
  }
  if (x == 0 && e < outputs) {
    sums[e] += sign * sum;
    sums[outputs + e] += abs_sum;
  }
}

// The blocks finish launches over tuples: one a kFourWarps of them, at
// least one and at most kFinishBlocks.
int64_t finish_blocks(const int64_t tuples) {
  const int64_t wanted = free_breakfast::math::idivup(tuples, int64_t{kFourWarps});
  return wanted < 1 ? 1 : (wanted > kFinishBlocks ? kFinishBlocks : wanted);
}

// A batch's shape, refused as srsi.h says.
bool shape_ok(const int32_t nb, const int32_t nv, const int32_t nc, const int32_t m,
              const int32_t b0) {
  return nb >= 0 && nv >= 1 && nc >= 1 && m >= 0 && b0 >= 0 && int64_t{b0} + nb <= nv;
}

} // namespace

} // namespace free_breakfast::ci::device

extern "C" size_t fb_ci_srsi_finish_workspace_bytes(const int32_t nb, const int32_t nv,
                                                    const int32_t nc) {
  using namespace free_breakfast::ci::device;
  if (nb < 0 || nv < 0 || nc < 0) {
    return 0;
  }
  const int64_t blocks = finish_blocks(int64_t{nb} * nv * nc);
  return static_cast<size_t>(blocks) * kFields * sizeof(double);
}

extern "C" fb_launch_status fb_ci_srsi_finish(const wwr_stream stream, const int32_t nb,
                                              const int32_t nv, const int32_t nc, const int32_t m,
                                              const int32_t b0, const double *const y,
                                              const double *const lambda, const double *const ev,
                                              const double *const ec, const bool has_dead,
                                              const double dead, double *const partials,
                                              const size_t partials_bytes, double *const out) {
  using namespace free_breakfast::ci::device;
  using free_breakfast::kFourWarps;
  if (!shape_ok(nb, nv, nc, m, b0) || y == nullptr || lambda == nullptr || ev == nullptr ||
      ec == nullptr || partials == nullptr || out == nullptr ||
      partials_bytes < fb_ci_srsi_finish_workspace_bytes(nb, nv, nc)) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  // The C ABI's stream is the runtime's, behind a void *.
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  const int64_t tuples = int64_t{nb} * nv * nc;
  const int64_t blocks = finish_blocks(tuples);
  finish_kernel<<<static_cast<uint32_t>(blocks), kFourWarps, 0, on>>>(
      tuples, nv, nc, m, y, lambda, ev + b0, ev, ec, has_dead, dead, partials);
  finish_fold_kernel<<<1, kFourWarps, 0, on>>>(blocks, partials, out);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

extern "C" fb_launch_status
fb_ci_srsi_terms(const wwr_stream stream, const int32_t nb, const int32_t nv, const int32_t nc,
                 const int32_t m, const int32_t b0, const int32_t nbra, const double *const y,
                 const double *const ys, const double *const lambda, const double *const ev,
                 const double *const ec, double *const a_terms, double *const y_terms,
                 double *const w, double *const delta, double *const dots, double *const sums) {
  using namespace free_breakfast::ci::device;
  using free_breakfast::kFourWarps;
  if (!shape_ok(nb, nv, nc, m, b0) || nbra < 0 || y == nullptr || (nbra > 0 && ys == nullptr) ||
      lambda == nullptr || ev == nullptr || ec == nullptr || a_terms == nullptr ||
      y_terms == nullptr || w == nullptr || delta == nullptr || dots == nullptr ||
      sums == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  const int64_t tuples = int64_t{nb} * nv * nc;
  const int64_t outputs = ((1 + int64_t{nbra}) * (int64_t{nc} + nv)) + nbra;
  if (tuples > 0) {
    const int64_t wanted = free_breakfast::math::idivup(tuples, int64_t{kFourWarps});
    const int64_t blocks = wanted > kTermsBlocks ? kTermsBlocks : wanted;
    terms_kernel<<<static_cast<uint32_t>(blocks), kFourWarps, 0, on>>>(
        tuples, nv, nc, m, nbra, y, ys, lambda, ev + b0, ev, ec, a_terms, y_terms, w, delta, dots);
  }
  terms_sums_kernel<<<static_cast<uint32_t>(outputs), kFourWarps, 0, on>>>(tuples, nb, nv, nc, b0,
                                                                           nbra, dots, sums);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}
