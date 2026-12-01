// An array converted between floating-point precisions, element by element:
// double to and from float and IEEE half. One source for both backends --
// nvcc under CUDA, clang -x hip under HIP.
//
// The workspace's own, with no C++ ancestor: one kernel template over the
// source and destination types, and cast.h's extern "C", enqueue-only launch
// wrappers, one per instantiation (docs/gpu_layer.md, "From bridge to C
// ABI"), the status the C ABI's wwr_get_last_error(), so no vendor code
// crosses. A half crosses as the C ABI's wwr_half, its bits; the conversions
// to and from float are WarpWraps' wwrFloat2Half and wwrHalf2Float.

// Standard headers, and ours (which include only standard headers), before the
// wwr headers below: under HIP the vendor runtime header they pull in must not
// precede libc++ (primitives.h has why).
#include "block_params.h"
#include "primitives.h"

#include "cast/cast.h"

// wwr_get_last_error(): the launch status, already mapped onto wwr_status.
#include "runtime_api/wwr_capi_runtime_api.h"

// The device-pass gate: #errors outside a CUDA or HIP device compile.
#include <device_guard.h>

// wwrHalf with the device wwrFloat2Half and wwrHalf2Float.
#include <fp16.h>
#include <runtime.h>

namespace free_breakfast::device {

namespace {

// x as To: specialized below for the four pairs cast.h exports, and defined
// for no other.
template <typename To, typename From>
__device__ To convert(From x);

template <>
__device__ __forceinline__ float convert<float, double>(const double x) {
  return static_cast<float>(x);
}

template <>
__device__ __forceinline__ double convert<double, float>(const float x) {
  return static_cast<double>(x);
}

// Rounded once, to nearest even, from the double, though the only device
// conversion to half is from float: x goes to float rounded to odd (toward
// zero, then the last bit set when inexact), and that float to half to
// nearest even. A float has 13 bits more than a half's 11 at every exponent
// a half reaches, its subnormals included, so the odd bit stands for every
// bit of x below it, and the second rounding sees a tie only where x is one
// (Boldo and Melquiond, IEEE Trans. Comput. 57, 462 (2008)). Rounding to
// nearest twice instead rounds 1 + 2^-11 + 2^-40 to float's 1 + 2^-11, a
// tie, and that to 1 rather than to 1 + 2^-10.
//
// The float to odd: x to nearest; when that is not x, the float toward zero
// is it or the one below it in magnitude, and its bits set odd. An overflow
// to infinity steps back to the largest float, which is odd and rounds to a
// half infinity as x does; a NaN compares unequal, is not larger in
// magnitude, and keeps a NaN's exponent with its last bit set.
template <>
__device__ __forceinline__ wwr_half convert<wwr_half, double>(const double x) {
  const float nearest = static_cast<float>(x);
  float odd = nearest;
  if (static_cast<double>(nearest) != x) {
    uint32_t bits = __float_as_uint(nearest);
    if (fabs(static_cast<double>(nearest)) > fabs(x)) {
      --bits;
    }
    odd = __uint_as_float(bits | 1U);
  }
  return wwr_half{__half_as_ushort(wwr::wwrFloat2Half(odd))};
}

template <>
__device__ __forceinline__ double convert<double, wwr_half>(const wwr_half x) {
  return static_cast<double>(wwr::wwrHalf2Float(__ushort_as_half(x.bits)));
}

// dst[i] <- convert(src[i]), for i below count. The index is 64-bit: the
// grid covers count rounded up to a whole block, which for a count near 2^32
// passes a 32-bit index's range.
template <typename From, typename To>
__global__ void cast_kernel(const From *__restrict__ src, To *__restrict__ dst,
                            const uint32_t count) {
  const uint64_t i = (uint64_t{blockIdx.x} * blockDim.x) + threadIdx.x;
  if (i >= count) {
    return;
  }
  dst[i] = convert<To>(src[i]);
}

// The one launch every entry makes: nothing for count 0, a refusal for a null
// pointer, otherwise one thread per element, four warps a block.
template <typename From, typename To>
fb_launch_status launch(const wwr_stream stream, const uint32_t count, const From *src, To *dst) {
  if (count == 0) {
    return FB_LAUNCH_SUCCESS;
  }
  if (src == nullptr || dst == nullptr) {
    return FB_LAUNCH_INVALID_ARGUMENT;
  }
  // The C ABI's stream is the runtime's, behind a void *.
  cast_kernel<From, To>
      <<<math::idivup(count, kFourWarps), kFourWarps, 0, static_cast<wwr::wwrStream_t>(stream)>>>(
          src, dst, count);
  // The launch just enqueued, as a status: the C ABI's own wwr_get_last_error(),
  // whose wwr_status values are fb_launch_status's positive range.
  return static_cast<fb_launch_status>(wwr_get_last_error());
}

} // namespace

} // namespace free_breakfast::device

extern "C" fb_launch_status fb_cast_f64_f32(const wwr_stream stream, const uint32_t count,
                                            const double *src, float *dst) {
  return free_breakfast::device::launch(stream, count, src, dst);
}

extern "C" fb_launch_status fb_cast_f32_f64(const wwr_stream stream, const uint32_t count,
                                            const float *src, double *dst) {
  return free_breakfast::device::launch(stream, count, src, dst);
}

extern "C" fb_launch_status fb_cast_f64_f16(const wwr_stream stream, const uint32_t count,
                                            const double *src, wwr_half *dst) {
  return free_breakfast::device::launch(stream, count, src, dst);
}

extern "C" fb_launch_status fb_cast_f16_f64(const wwr_stream stream, const uint32_t count,
                                            const wwr_half *src, double *dst) {
  return free_breakfast::device::launch(stream, count, src, dst);
}
