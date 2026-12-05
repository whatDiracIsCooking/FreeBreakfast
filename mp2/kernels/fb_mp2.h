/* libfb_mp2_kernels.so's one C header: every DF-MP2 launch wrapper, and the
 * header devtools/rust-bindings.py reads into fb-mp2's committed bindings
 * (docs/gpu_layer.md, "From bridge to C ABI"). */
#pragma once

#include "amplitudes/amplitudes.h"
#include "pair_energies/pair_energies.h"

#include <stdint.h>

#include "fb_launch.h"

#ifdef __cplusplus
extern "C" {
#endif

/// The version of this header's ABI. Bump it with any change to a
/// declaration here or in a header this one includes, so that fb-mp2
/// refuses a library built from another version of them.
#define FB_MP2_ABI_VERSION ((uint32_t)2)

/// FB_MP2_ABI_VERSION as this library was compiled. A plain host function:
/// it calls no runtime and needs no device.
uint32_t fb_mp2_abi_version(void);

/// The backend this library was built for, FB_BACKEND_CUDA or
/// FB_BACKEND_HIP. A plain host function: it calls no runtime and needs no
/// device.
fb_backend fb_mp2_backend(void);

#ifdef __cplusplus
}
#endif
