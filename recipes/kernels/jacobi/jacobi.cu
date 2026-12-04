// The eigendecomposition of a small symmetric matrix by cyclic Jacobi, in one
// block of one warp, the matrix in shared memory.
// One source for both backends -- nvcc under CUDA, clang -x hip under HIP.
//
// Nothing of the C++ tree: the method is the Davidson's host jacobi (the
// same rotation, threshold and sweep cap), put
// on the device so a loop that needs a projected problem's eigenpairs need
// not read it to the host. What differs from the host's is the order of a
// sweep, which here is a round-robin: the n (or n + 1) indices are paired
// off n / 2 disjoint pairs at a time, a round, and a round's rotations
// commute, so each lane takes one. The launcher is jacobi.h's extern "C",
// enqueue-only launch wrapper (docs/gpu_layer.md, "From bridge to C ABI").

// Standard headers, and ours (which include only standard headers), before the
// wwr headers below: under HIP the vendor runtime header they pull in must not
// precede libc++ (primitives.h has why).
#include "block_params.h"
#include "primitives.h"

#include "jacobi/jacobi.h"

// wwr_get_last_error(): the launch status, already mapped onto wwr_status.
#include "runtime_api/wwr_capi_runtime_api.h"

// The device-pass gate: #errors outside a CUDA or HIP device compile.
#include <device_guard.h>

#include <runtime.h>

namespace free_breakfast::device {

namespace {

// The largest order, the header's constant: the shared arrays are sized by it.
constexpr int32_t kJacobiOrder = FB_JACOBI_MAX_ORDER;

// The host jacobi's stopping rule: the strict upper triangle's squared norm at
// or under this much of the whole matrix's, or this many sweeps.
constexpr double kJacobiTolerance = 1e-32;
constexpr int32_t kJacobiSweeps = 100;

// The kernel's block is one warp, and its lanes are counted in the index type.
constexpr int32_t kJacobiLanes = static_cast<int32_t>(kWarpSize);

static_assert((kJacobiOrder + 1) / 2 <= kJacobiLanes,
              "a round's disjoint pairs, one to a lane, within one warp");
static_assert((kJacobiOrder * kJacobiOrder + kJacobiOrder + kJacobiLanes) * sizeof(double) +
                      kJacobiOrder * sizeof(int32_t) <=
                  48 * 1024,
              "the kernel's arrays within CUDA's 48 KiB of static shared memory");

// The lanes' partial sums, folded in lane order: every lane that calls this
// after the barrier gets the same double, so a branch on it is uniform.
__device__ double fold(const double *const partial) {
  double sum = 0.0;
  for (int32_t lane = 0; lane < kJacobiLanes; ++lane) {
    sum += partial[lane];
  }
  return sum;
}

// `m[j][i]` is element (i, j), so a column is contiguous. The eigenvectors do
// not fit beside the matrix (64 KiB together), so they are rotated where they
// land, in the caller's `vectors`; once the sweeps are over the matrix's
// shared memory is free, and the columns pass through it to be put in order.
//
// A round pairs the indices by the circle method: with `even` the order
// rounded up to even and `last = even - 1`, round r pairs `last` with r, and
// (r + k) mod last with (r - k) mod last for k = 1 .. even / 2 - 1. The pairs
// of a round are disjoint and the `last` rounds meet every pair once. Lane k
// takes pair k, so the lanes used are even / 2, whatever the warp's width;
// the rest of a wider warp only loads, sums and stores. With n odd, index n
// is no row: its pair, lane 0's, sits the round out.
//
// One rotation is A <- J^T A J over columns p and q then rows p and q. Within
// a round each lane first rotates its two columns, which no other lane
// touches and which hold the three elements its angle is from; a barrier;
// then its two rows, and its two columns of the vectors.
__global__ void jacobi_kernel(const int32_t n, const double *__restrict__ a, const int64_t lda,
                              double *__restrict__ values, double *__restrict__ vectors,
                              const int64_t ldv) {
  __shared__ double m[kJacobiOrder][kJacobiOrder];
  __shared__ double diagonal[kJacobiOrder];
  __shared__ int32_t rank[kJacobiOrder];
  __shared__ double partial[kJacobiLanes];

  const auto tid = static_cast<int32_t>(threadIdx.x);
  const int32_t elements = n * n;

  // The matrix symmetrized, the vectors the identity, and the squared norm
  // the threshold is relative to.
  for (int32_t e = tid; e < elements; e += kJacobiLanes) {
    const int32_t i = e % n;
    const int32_t j = e / n;
    m[j][i] = 0.5 * (a[i + (j * lda)] + a[j + (i * lda)]);
    vectors[i + (j * ldv)] = i == j ? 1.0 : 0.0;
  }
  __syncthreads();
  double mine = 0.0;
  for (int32_t e = tid; e < elements; e += kJacobiLanes) {
    const double x = m[e / n][e % n];
    mine += x * x;
  }
  partial[tid] = mine;
  __syncthreads();
  // DBL_MIN, so a zero matrix stops at once with no division anywhere.
  const double norm = fold(partial);
  const double scale = norm > 2.2250738585072014e-308 ? norm : 2.2250738585072014e-308;

  const int32_t even = n + (n % 2);
  const int32_t pairs = even / 2;
  const int32_t last = even - 1;

  for (int32_t sweep = 0; sweep < kJacobiSweeps; ++sweep) {
    // Every lane has folded the last sums before any lane writes its next.
    __syncthreads();
    mine = 0.0;
    for (int32_t j = tid; j < n; j += kJacobiLanes) {
      for (int32_t i = 0; i < j; ++i) {
        mine += m[j][i] * m[j][i];
      }
    }
    partial[tid] = mine;
    __syncthreads();
    // Uniform: every lane folded the same sums in the same order. A NaN is
    // not under the threshold, and runs the sweeps out.
    if (fold(partial) <= kJacobiTolerance * scale) {
      break;
    }

    for (int32_t round = 0; round < last; ++round) {
      // This lane's pair, p < q; a lane with none, and the pair of the
      // index past an odd order, rotate nothing.
      int32_t p = n;
      int32_t q = n;
      if (tid < pairs) {
        const int32_t first = tid == 0 ? last : (round + tid) % last;
        const int32_t second = tid == 0 ? round : (round + last - tid) % last;
        p = first < second ? first : second;
        q = first < second ? second : first;
      }
      double apq = 0.0;
      if (q < n) {
        apq = m[q][p];
      }
      // An exact zero has nothing to annihilate. (q < n is implied.)
      const bool rotate = apq != 0.0;
      double c = 1.0;
      double s = 0.0;
      double app = 0.0;
      double aqq = 0.0;
      if (rotate) {
        // The smaller root of t^2 + 2 theta t - 1 = 0, so |t| <= 1 and the
        // rotation is the stable one. A theta whose square overflows gives
        // t = 0: no rotation is needed to working precision, and the
        // element is dropped below.
        const double theta = (m[q][q] - m[p][p]) / (2.0 * apq);
        const double t = (theta < 0.0 ? -1.0 : 1.0) / (fabs(theta) + sqrt((theta * theta) + 1.0));
        c = 1.0 / sqrt((t * t) + 1.0);
        s = t * c;
        app = m[p][p] - (t * apq);
        aqq = m[q][q] + (t * apq);
        for (int32_t r = 0; r < n; ++r) {
          const double arp = m[p][r];
          const double arq = m[q][r];
          m[p][r] = (c * arp) - (s * arq);
          m[q][r] = (s * arp) + (c * arq);
        }
      }
      __syncthreads();
      if (rotate) {
        for (int32_t r = 0; r < n; ++r) {
          const double apr = m[r][p];
          const double aqr = m[r][q];
          m[r][p] = (c * apr) - (s * aqr);
          m[r][q] = (s * apr) + (c * aqr);
        }
        // The rotated 2 x 2 block in closed form: the annihilated element an
        // exact zero, and the diagonal without the cancellation of the
        // two-sided product.
        m[p][p] = app;
        m[q][q] = aqq;
        m[q][p] = 0.0;
        m[p][q] = 0.0;
        double *const vp = vectors + (p * ldv);
        double *const vq = vectors + (q * ldv);
        for (int32_t r = 0; r < n; ++r) {
          const double vrp = vp[r];
          const double vrq = vq[r];
          vp[r] = (c * vrp) - (s * vrq);
          vq[r] = (s * vrp) + (c * vrq);
        }
      }
      __syncthreads();
    }
  }

  // Ascending: each eigenvalue's rank is the count of those before it, ties
  // by index, so the ranks of finite values are a permutation.
  for (int32_t j = tid; j < n; j += kJacobiLanes) {
    diagonal[j] = m[j][j];
  }
  __syncthreads();
  for (int32_t j = tid; j < n; j += kJacobiLanes) {
    const double dj = diagonal[j];
    int32_t before = 0;
    for (int32_t i = 0; i < n; ++i) {
      const double di = diagonal[i];
      if (di < dj || (di == dj && i < j)) {
        ++before;
      }
    }
    rank[j] = before;
    values[before] = dj;
  }
  __syncthreads();
  // The vectors' columns through the matrix's shared memory, each to its
  // rank: nothing reads the matrix again.
  for (int32_t e = tid; e < elements; e += kJacobiLanes) {
    const int32_t i = e % n;
    const int32_t j = e / n;
    m[rank[j]][i] = vectors[i + (j * ldv)];
  }
  __syncthreads();
  for (int32_t e = tid; e < elements; e += kJacobiLanes) {
    const int32_t i = e % n;
    const int32_t j = e / n;
    vectors[i + (j * ldv)] = m[j][i];
  }
}

} // namespace

} // namespace free_breakfast::device

extern "C" fb_launch_status fb_jacobi(const wwr_stream stream, const int32_t n, const double *a,
                                      const int32_t lda, double *values, double *vectors,
                                      const int32_t ldv) {
  using namespace free_breakfast;
  using namespace free_breakfast::device;
  if (n < 1 || n > kJacobiOrder || lda < n || ldv < n || a == nullptr || values == nullptr ||
      vectors == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  // The C ABI's stream is the runtime's, behind a void *. One block of one
  // warp: the matrix is in its shared memory, and a round's pairs are its
  // lanes.
  jacobi_kernel<<<1, kWarpSize, 0, static_cast<wwr::wwrStream_t>(stream)>>>(
      n, a, int64_t{lda}, values, vectors, int64_t{ldv});
  // The launch just enqueued, as a status: the C ABI's own wwr_get_last_error(),
  // whose wwr_status values are fb_launch_status's positive range.
  return static_cast<fb_launch_status>(wwr_get_last_error());
}
