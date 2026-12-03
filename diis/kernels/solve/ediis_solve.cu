// The EDIIS coefficient solve and its blend with the CDIIS coefficients:
// the simplex QP solved exactly in one block by enumerating its faces. One
// source for both backends -- nvcc under CUDA, clang -x hip under HIP.
//
// New here, not forked: the C++ tree's SCF had CDIIS alone. ediis_solve.h
// is the contract; the launch wrapper refuses what the kernel cannot take
// (a history past its shared arrays, an index outside it, null pointers,
// thresholds out of order) before anything is enqueued, and the status is
// the C ABI's wwr_get_last_error(), so no vendor code crosses.

// Standard headers, and ours (which include only standard headers), before the
// wwr headers below: under HIP the vendor runtime header they pull in must not
// precede libc++ (primitives.h has why).
#include "block_params.h"
#include "primitives.h"

#include "solve/ediis_solve.h"

// wwr_get_last_error(): the launch status, already mapped onto wwr_status.
#include "runtime_api/wwr_capi_runtime_api.h"

// The device-pass gate: #errors outside a CUDA or HIP device compile.
#include <device_guard.h>

#include <runtime.h>

namespace free_breakfast::device {

namespace {

// The largest history, the header's constant: the shared arrays and each
// thread's system are sized by it.
constexpr int32_t kMaxHistory = FB_EDIIS_SOLVE_MAX_HISTORY;
// A face's bordered system: its coefficients and the multiplier.
constexpr int32_t kMaxOrder = kMaxHistory + 1;
// The block: four warps share the faces, a 2^m - 1 that is at most 65,535.
constexpr int32_t kThreads = static_cast<int32_t>(kFourWarps);

// A pivot under this fraction of the system's largest element makes a face
// singular: its stationary point is not unique, and E(c) is then least on
// the face's boundary, which a smaller face covers.
constexpr double kSingularPivot = 1e-13;

// The stationary point of E(c) on the face `mask` (bit i: pair i is in it)
// with its coefficients summing to 1, by Gauss-Jordan elimination with
// partial pivoting of the bordered system
//
//   [ -M_SS / 2  -1 ] [ c ]   [ -E_S ]
//   [    1^T      0 ] [ l ] = [  1   ]
//
// (the gradient E_i - (M c)_i / 2 equal to the multiplier on the face), M
// the shared m x m of tr[(F_i - F_j)(D_i - D_j)] and E the shifted
// energies. Writes c into `c` at the face's pairs, 0 elsewhere, and returns
// whether the point is in the simplex (unique, every c_i >= 0); its E(c)
// into `value`.
__device__ bool solve_face(const uint32_t mask, const int32_t m, const double *model_m,
                           const double *energy, double *c, double *value) {
  int32_t members[kMaxHistory];
  int32_t k = 0;
  for (int32_t i = 0; i < m; ++i) {
    c[i] = 0.0;
    if ((mask >> i) & 1U) {
      members[k] = i;
      ++k;
    }
  }
  if (k == 1) {
    c[members[0]] = 1.0;
    *value = energy[members[0]];
    return true;
  }
  const int32_t dim = k + 1;
  double a[kMaxOrder * kMaxOrder];
  double rhs[kMaxOrder];
  double largest = 1.0;
  for (int32_t p = 0; p < k; ++p) {
    for (int32_t q = 0; q < k; ++q) {
      const double v = -0.5 * model_m[(members[p] * m) + members[q]];
      a[(p * dim) + q] = v;
      largest = fmax(largest, fabs(v));
    }
    a[(p * dim) + k] = -1.0;
    a[(k * dim) + p] = 1.0;
    rhs[p] = -energy[members[p]];
  }
  a[(k * dim) + k] = 0.0;
  rhs[k] = 1.0;
  for (int32_t col = 0; col < dim; ++col) {
    int32_t pivot = col;
    double best = fabs(a[(col * dim) + col]);
    for (int32_t r = col + 1; r < dim; ++r) {
      const double candidate = fabs(a[(r * dim) + col]);
      if (candidate > best) {
        best = candidate;
        pivot = r;
      }
    }
    if (best < kSingularPivot * largest) {
      return false;
    }
    if (pivot != col) {
      for (int32_t j = 0; j < dim; ++j) {
        const double t = a[(col * dim) + j];
        a[(col * dim) + j] = a[(pivot * dim) + j];
        a[(pivot * dim) + j] = t;
      }
      const double t = rhs[col];
      rhs[col] = rhs[pivot];
      rhs[pivot] = t;
    }
    const double diag = a[(col * dim) + col];
    for (int32_t r = 0; r < dim; ++r) {
      const double factor = a[(r * dim) + col] / diag;
      if (r == col || factor == 0.0) {
        continue;
      }
      for (int32_t j = col; j < dim; ++j) {
        a[(r * dim) + j] -= factor * a[(col * dim) + j];
      }
      rhs[r] -= factor * rhs[col];
    }
  }
  double sum = 0.0;
  for (int32_t p = 0; p < k; ++p) {
    const double cp = rhs[p] / a[(p * dim) + p];
    // A face whose point has a negative coefficient, or none at all, is
    // left to the faces inside its boundary.
    if (!(cp >= 0.0)) {
      return false;
    }
    c[members[p]] = cp;
    sum += cp;
  }
  // The elimination meets the border row to its rounding, which a nearly
  // singular face amplifies: the point is put back on the simplex, so every
  // coefficient set the solve returns sums to 1 to an ulp or two.
  if (!(sum > 0.0)) {
    return false;
  }
  for (int32_t p = 0; p < k; ++p) {
    c[members[p]] /= sum;
  }
  // E(c) evaluated at the point itself, so a face's value is the model's at
  // a point of the simplex however the elimination rounded.
  double e = 0.0;
  for (int32_t p = 0; p < k; ++p) {
    const int32_t i = members[p];
    double mc = 0.0;
    for (int32_t q = 0; q < k; ++q) {
      mc += model_m[(i * m) + members[q]] * c[members[q]];
    }
    e += c[i] * (energy[i] - 0.25 * mc);
  }
  *value = e;
  return true;
}

// One block: M and the shifted energies into shared memory; each thread
// the faces at its stride, keeping its least E(c), lowest face first on a
// tie; the block's least by thread 0, which solves that face again into
// ediis and blends.
__global__ void ediis_solve_kernel(const int32_t m, const int32_t ld, const int32_t newest,
                                   const double *__restrict__ energies,
                                   const double *__restrict__ traces,
                                   const double *__restrict__ gram, const double scale,
                                   const double cdiis_below, const double ediis_above,
                                   double *__restrict__ coeff, double *__restrict__ ediis,
                                   double *__restrict__ model) {
  __shared__ double model_m[kMaxHistory * kMaxHistory];
  __shared__ double energy[kMaxHistory];
  __shared__ double best_value[kThreads];
  __shared__ uint32_t best_face[kThreads];
  const auto tid = static_cast<int32_t>(threadIdx.x);
  const auto stride = static_cast<int32_t>(blockDim.x);
  // The energies shifted by the newest's: a constant on the simplex, which
  // keeps the right-hand sides at the energies' differences, not their
  // magnitude.
  const double shift = energies[newest];

  for (int32_t idx = tid; idx < m * m; idx += stride) {
    const int32_t i = idx / m;
    const int32_t j = idx % m;
    // tr[(F_i - F_j)(D_i - D_j)] = T_ii + T_jj - T_ij - T_ji.
    model_m[idx] =
        traces[(i * ld) + i] + traces[(j * ld) + j] - traces[i + (j * ld)] - traces[j + (i * ld)];
  }
  for (int32_t i = tid; i < m; i += stride) {
    energy[i] = energies[i] - shift;
  }
  __syncthreads();

  const uint32_t faces = (1U << static_cast<uint32_t>(m)) - 1U;
  double c[kMaxHistory];
  double mine = 0.0;
  uint32_t mine_face = 0U;
  for (uint32_t face = static_cast<uint32_t>(tid) + 1U; face <= faces;
       face += static_cast<uint32_t>(stride)) {
    double value = 0.0;
    if (solve_face(face, m, model_m, energy, c, &value) && (mine_face == 0U || value < mine)) {
      mine = value;
      mine_face = face;
    }
  }
  best_value[tid] = mine;
  best_face[tid] = mine_face;
  __syncthreads();

  if (tid != 0) {
    return;
  }
  // Every vertex is a face in the simplex, so some thread holds one.
  double least = 0.0;
  uint32_t least_face = 0U;
  for (int32_t t = 0; t < stride; ++t) {
    const uint32_t face = best_face[t];
    if (face == 0U) {
      continue;
    }
    const double value = best_value[t];
    if (least_face == 0U || value < least || (value == least && face < least_face)) {
      least = value;
      least_face = face;
    }
  }
  double value = 0.0;
  solve_face(least_face, m, model_m, energy, c, &value);
  *model = value + shift;
  for (int32_t i = 0; i < m; ++i) {
    ediis[i] = c[i];
  }

  // The blend, by the newest residual's Frobenius norm.
  const double eps = sqrt(gram[(newest * ld) + newest]) / scale;
  if (eps < cdiis_below) {
    return;
  }
  if (eps > ediis_above) {
    for (int32_t i = 0; i < m; ++i) {
      coeff[i] = c[i];
    }
    return;
  }
  const double w = eps / ediis_above;
  for (int32_t i = 0; i < m; ++i) {
    coeff[i] = (w * c[i]) + ((1.0 - w) * coeff[i]);
  }
}

} // namespace

} // namespace free_breakfast::device

extern "C" fb_launch_status fb_ediis_solve(const wwr_stream stream, const int32_t m,
                                           const int32_t ld, const int32_t newest,
                                           const double *energies, const double *traces,
                                           const double *gram, const double scale,
                                           const double cdiis_below, const double ediis_above,
                                           double *coeff, double *ediis, double *model) {
  using namespace free_breakfast;
  using namespace free_breakfast::device;
  const bool ordered = cdiis_below > 0.0 && cdiis_below <= ediis_above;
  if (m < 1 || ld < m || ld > kMaxHistory || newest < 0 || newest >= m || !(scale > 0.0) ||
      !ordered || energies == nullptr || traces == nullptr || gram == nullptr || coeff == nullptr ||
      ediis == nullptr || model == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  // The C ABI's stream is the runtime's, behind a void *. One block: M and
  // the energies are in its shared memory.
  ediis_solve_kernel<<<1, kThreads, 0, static_cast<wwr::wwrStream_t>(stream)>>>(
      m, ld, newest, energies, traces, gram, scale, cdiis_below, ediis_above, coeff, ediis, model);
  // The launch just enqueued, as a status: the C ABI's own wwr_get_last_error(),
  // whose wwr_status values are fb_launch_status's positive range.
  return static_cast<fb_launch_status>(wwr_get_last_error());
}
