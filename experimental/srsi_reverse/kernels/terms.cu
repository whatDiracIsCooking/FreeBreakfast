// Srsi's multipliers' seed-free terms on the device (#6015):
// mcscf/gpu/src/nevpt2/pc_adjoint.rs's Terms::walk at Class::Srsi over one
// batch of y and the bras' y where the walk's einsums leave them, its
// outputs left where the seeds' gemms read them. One source for both
// backends.
//
// y is the batch's direct rows, nb nv nc tuples t = (r nv + s) nc + i of m
// modes, the exchange rows after them; ys is each bra's rows, bra I's at
// I rows. Over every tuple and mode, with D = lambda_k + (e_r + e_s - e_i)
// in the host's order:
//
//   g = y / D, w = 2 g - g_x, p = -(4 g - g_x)       (the ket's own)
//   g_I = y_I / D, q_I = -2 g_I                       (each bra's)
//
// laid as the walk's host end lays them: a_terms is g then each g_I,
// y_terms p then each q_I, w its own, and delta each tuple's
// e_r + e_s - e_i. Each product by 2 or 4 is exact, so each element is the
// host's to the bit whether or not the compiler fuses it.
//
// The sums the host adds onto its accumulators are two launches: the first
// writes each tuple's sum g.w, each bra's g_I.w and y_I.w (and their
// absolute sums, the scale of their bars) into dots; the second puts one
// block on each output, the ket's then each bra's core orbitals' bars
// (-sum over r, s), their virtual orbitals' (r's sum over s, i, plus s's
// over r, i) and each bra's coupling (-sum over every tuple), folded in
// shared memory in a fixed order, so the result is the same on every run.
// Nothing is atomic.

#include "block_params.h"
#include "fb_launch.h"
#include "primitives.h"

#include "runtime_api/wwr_capi_runtime_api.h"

#include <runtime.h>

#include "terms.h"

namespace free_breakfast::srsi_reverse::device {

namespace {

__device__ double magnitude(const double x) {
  return x < 0.0 ? -x : x;
}

__global__ void __launch_bounds__(kFourWarps)
    terms_kernel(const int64_t tuples, const int32_t nv, const int32_t nc, const int32_t m,
                 const int32_t nbra, const double *const y, const double *const ys,
                 const double *const lambda, const double *const ev_batch, const double *const ev,
                 const double *const ec, double *const a_terms, double *const y_terms,
                 double *const w_out, double *const delta_out, double *const dots) {
  const int64_t stride = int64_t{gridDim.x} * kFourWarps;
  const int64_t rows = tuples * m;
  const int64_t dot_rows = FB_SRSI_TERMS_DOT_ROWS(int64_t{nbra});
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

// One block an output: its tuples' dots summed, with their absolute sums.
__global__ void __launch_bounds__(kFourWarps)
    sums_kernel(const int64_t tuples, const int32_t nb, const int32_t nv, const int32_t nc,
                const int32_t b0, const int32_t nbra, const double *const dots,
                double *const sums) {
  __shared__ double shared[2][kFourWarps];
  const int64_t e = blockIdx.x;
  const int64_t sets = 1 + int64_t{nbra};
  const int64_t outputs = (sets * (nc + nv)) + nbra;
  const double *const abs_dots = dots + (FB_SRSI_TERMS_DOT_ROWS(int64_t{nbra}) * tuples);
  // The output's dot row, its count of tuples, and its sign.
  int64_t row = 0;
  int64_t count = 0;
  double sign = 1.0;
  // Core i (-sum over r, s), virtual v (sum over its r's s, i, then over
  // its s's r, i), or a bra's coupling (-sum over every tuple).
  int64_t i = 0;
  int64_t v = 0;
  int64_t own_count = 0;
  int32_t kind = 0;
  if (e < sets * nc) {
    row = e / nc;
    i = e % nc;
    count = int64_t{nb} * nv;
    sign = -1.0;
  } else if (e < sets * (nc + nv)) {
    kind = 1;
    row = (e - (sets * nc)) / nv;
    v = (e - (sets * nc)) % nv;
    own_count = (v >= b0 && v < int64_t{b0} + nb) ? int64_t{nv} * nc : 0;
    count = own_count + (int64_t{nb} * nc);
  } else {
    kind = 2;
    row = sets + (e - (sets * (nc + nv)));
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
    sums[e] = sign * sum;
    sums[outputs + e] = abs_sum;
  }
}

} // namespace

} // namespace free_breakfast::srsi_reverse::device

extern "C" fb_launch_status
fb_srsi_terms(const wwr_stream stream, const int32_t nb, const int32_t nv, const int32_t nc,
              const int32_t m, const int32_t b0, const int32_t nbra, const double *const y,
              const double *const ys, const double *const lambda, const double *const ev,
              const double *const ec, double *const a_terms, double *const y_terms, double *const w,
              double *const delta, double *const dots, double *const sums) {
  using namespace free_breakfast::srsi_reverse::device;
  using free_breakfast::kFourWarps;
  if (nb < 0 || nv < 1 || nc < 1 || m < 0 || b0 < 0 || nbra < 0 || int64_t{b0} + nb > nv ||
      y == nullptr || (nbra > 0 && ys == nullptr) || lambda == nullptr || ev == nullptr ||
      ec == nullptr || a_terms == nullptr || y_terms == nullptr || w == nullptr ||
      delta == nullptr || dots == nullptr || sums == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  const int64_t tuples = int64_t{nb} * nv * nc;
  const int64_t outputs = ((1 + int64_t{nbra}) * (int64_t{nc} + nv)) + nbra;
  if (tuples > 0) {
    constexpr int64_t kMostBlocks = 65535;
    const int64_t wanted = free_breakfast::math::idivup(tuples, int64_t{kFourWarps});
    const int64_t blocks = wanted > kMostBlocks ? kMostBlocks : wanted;
    terms_kernel<<<static_cast<uint32_t>(blocks), kFourWarps, 0, on>>>(
        tuples, nv, nc, m, nbra, y, ys, lambda, ev + b0, ev, ec, a_terms, y_terms, w, delta, dots);
  }
  sums_kernel<<<static_cast<uint32_t>(outputs), kFourWarps, 0, on>>>(tuples, nb, nv, nc, b0, nbra,
                                                                     dots, sums);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}
