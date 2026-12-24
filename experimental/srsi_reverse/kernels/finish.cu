// Srsi's finish on the device (#6012): mcscf/gpu/src/nevpt2/pc.rs's
// finish_shifted at Class::Srsi with no amplitudes, bra or shift kept (the
// reverse walk's call), over one batch of y where the walk's einsum leaves
// it. One source for both backends.
//
// y is the batch's direct rows, nb nv nc tuples (r, s, i) of m modes, the
// exchange rows after them in the same order. Over every tuple t and mode k
// it forms D = lambda_k + (e_r + e_s - e_i), the live test of Poles::live
// (with dead, a mode whose y and exchange y are both at most dead times the
// tuple's largest |y| carries nothing), and over the live modes
// sum (2 y^2 - y y_x) / D, sum (2 y^2 + |y y_x|) / |D| (the scale of the
// energy's bar), their count, the smallest and largest |D| and the largest
// |y / D|: Poles::add's nearest, largest and strongest, each a NaN where
// the host's would be.
//
// One thread a tuple, grid-strided over kFinishBlocks blocks of kFourWarps;
// each block folds its threads' sums in shared memory into one row of
// partials, and one block folds the rows into out in a fixed order, so the
// result is the same on every run. Nothing is atomic.

#include "block_params.h"
#include "fb_launch.h"
#include "primitives.h"

#include "runtime_api/wwr_capi_runtime_api.h"

#include <runtime.h>

#include "finish.h"

namespace free_breakfast::srsi_reverse::device {

namespace {

constexpr int32_t kFields = FB_SRSI_FINISH_FIELDS;
constexpr int64_t kBlocks = FB_SRSI_FINISH_BLOCKS;

// A sum's fields, in out's order.
struct Sums {
  double terms;
  double scale;
  double live;
  double nearest;
  double strongest;
  double largest;
};

__device__ bool is_nan(const double x) {
  return x != x;
}

// The smaller, a NaN if either is: Poles::add's nearest.
__device__ double nan_min(const double a, const double b) {
  return (is_nan(a) || is_nan(b)) ? (is_nan(a) ? a : b) : (b < a ? b : a);
}

// The larger, a NaN if either is: Poles::add's strongest.
__device__ double nan_max(const double a, const double b) {
  return (is_nan(a) || is_nan(b)) ? (is_nan(a) ? a : b) : (b > a ? b : a);
}

// The larger, a NaN ignored: f64::max, Poles::add's largest.
__device__ double num_max(const double a, const double b) {
  return is_nan(b) ? a : (is_nan(a) ? b : (b > a ? b : a));
}

__device__ Sums empty() {
  // INFINITY is the host's nearest before any mode.
  return Sums{0.0, 0.0, 0.0, __builtin_huge_val(), 0.0, 0.0};
}

__device__ Sums fold(const Sums &a, const Sums &b) {
  return Sums{a.terms + b.terms,
              a.scale + b.scale,
              a.live + b.live,
              nan_min(a.nearest, b.nearest),
              nan_max(a.strongest, b.strongest),
              num_max(a.largest, b.largest)};
}

// The block's sums folded onto thread 0's, a tree over kFourWarps.
__device__ Sums block_fold(Sums mine) {
  __shared__ double shared[kFields][kFourWarps];
  const uint32_t t = threadIdx.x;
  for (uint32_t offset = kFourWarps / 2; offset > 0; offset /= 2) {
    if (t >= offset && t < 2 * offset) {
      shared[0][t] = mine.terms;
      shared[1][t] = mine.scale;
      shared[2][t] = mine.live;
      shared[3][t] = mine.nearest;
      shared[4][t] = mine.strongest;
      shared[5][t] = mine.largest;
    }
    __syncthreads();
    if (t < offset) {
      const uint32_t u = t + offset;
      mine = fold(mine, Sums{shared[0][u], shared[1][u], shared[2][u], shared[3][u], shared[4][u],
                             shared[5][u]});
    }
    __syncthreads();
  }
  return mine;
}

__device__ void store(double *const row, const Sums &s) {
  row[0] = s.terms;
  row[1] = s.scale;
  row[2] = s.live;
  row[3] = s.nearest;
  row[4] = s.strongest;
  row[5] = s.largest;
}

__device__ Sums load(const double *const row) {
  return Sums{row[0], row[1], row[2], row[3], row[4], row[5]};
}

__global__ void __launch_bounds__(kFourWarps)
    finish_kernel(const int64_t tuples, const int32_t nv, const int32_t nc, const int32_t m,
                  const double *const y, const double *const lambda, const double *const ev_batch,
                  const double *const ev, const double *const ec, const int32_t has_dead,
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
    if (has_dead != 0) {
      double scale = 0.0;
      for (int32_t k = 0; k < m; ++k) {
        scale = num_max(scale, own[k] < 0.0 ? -own[k] : own[k]);
      }
      for (int32_t k = 0; k < m; ++k) {
        scale = num_max(scale, partner[k] < 0.0 ? -partner[k] : partner[k]);
      }
      floor = dead * scale;
    }
    for (int32_t k = 0; k < m; ++k) {
      const double yk = own[k];
      const double pk = partner[k];
      const double ay = yk < 0.0 ? -yk : yk;
      const double ap = pk < 0.0 ? -pk : pk;
      if (has_dead != 0 && !(ay > floor || ap > floor || is_nan(yk))) {
        continue;
      }
      const double den = lambda[k] + delta;
      const double aden = den < 0.0 ? -den : den;
      const double yp = yk * pk;
      mine.terms += (2.0 * yk * yk - yp) / den;
      mine.scale += (2.0 * yk * yk + (yp < 0.0 ? -yp : yp)) / aden;
      mine.live += 1.0;
      const double g = yk / den;
      mine.nearest = nan_min(mine.nearest, is_nan(den) ? den : aden);
      mine.strongest = nan_max(mine.strongest, is_nan(g) ? g : (g < 0.0 ? -g : g));
      mine.largest = num_max(mine.largest, aden);
    }
  }
  mine = block_fold(mine);
  if (threadIdx.x == 0) {
    store(partials + (int64_t{blockIdx.x} * kFields), mine);
  }
}

// The blocks' rows folded into out, one block.
__global__ void __launch_bounds__(kFourWarps)
    fold_kernel(const int64_t blocks, const double *const partials, double *const out) {
  Sums mine = empty();
  for (int64_t b = threadIdx.x; b < blocks; b += kFourWarps) {
    mine = fold(mine, load(partials + (b * kFields)));
  }
  mine = block_fold(mine);
  if (threadIdx.x == 0) {
    store(out, mine);
  }
}

} // namespace

} // namespace free_breakfast::srsi_reverse::device

extern "C" fb_launch_status
fb_srsi_finish(const wwr_stream stream, const int32_t nb, const int32_t nv, const int32_t nc,
               const int32_t m, const int32_t b0, const double *const y, const double *const lambda,
               const double *const ev, const double *const ec, const int32_t has_dead,
               const double dead, double *const partials, double *const out) {
  using namespace free_breakfast::srsi_reverse::device;
  using free_breakfast::kFourWarps;
  if (nb < 0 || nv < 1 || nc < 1 || m < 0 || b0 < 0 || int64_t{b0} + nb > nv || y == nullptr ||
      lambda == nullptr || ev == nullptr || ec == nullptr || partials == nullptr ||
      out == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  const auto on = static_cast<::wwr::wwrStream_t>(stream);
  const int64_t tuples = int64_t{nb} * nv * nc;
  const int64_t wanted = free_breakfast::math::idivup(tuples, int64_t{kFourWarps});
  const int64_t blocks = wanted < 1 ? 1 : (wanted > kBlocks ? kBlocks : wanted);
  finish_kernel<<<static_cast<uint32_t>(blocks), kFourWarps, 0, on>>>(
      tuples, nv, nc, m, y, lambda, ev + b0, ev, ec, has_dead, dead, partials);
  fold_kernel<<<1, kFourWarps, 0, on>>>(blocks, partials, out);
  return static_cast<fb_launch_status>(wwr_get_last_error());
}
