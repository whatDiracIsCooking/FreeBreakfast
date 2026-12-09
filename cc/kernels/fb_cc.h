/* libfb_cc_kernels.so's one C header: every coupled-cluster launch wrapper,
 * and the header devtools/rust-bindings.py reads into fb-cc's committed
 * bindings (docs/gpu_layer.md, "From bridge to C ABI"). */
#pragma once

#include "denominators/denominators.h"
#include "dress/dress.h"
#include "permute/permute.h"
#include "unpack/unpack.h"

#include <stdint.h>

#include "fb_launch.h"

#ifdef __cplusplus
extern "C" {
#endif

/// The version of this header's ABI. Bump it with any change to a
/// declaration here or in a header this one includes, so that fb-cc
/// refuses a library built from another version of them.
#define FB_CC_ABI_VERSION ((uint32_t)2)

/// FB_CC_ABI_VERSION as this library was compiled. A plain host function:
/// it calls no runtime and needs no device.
uint32_t fb_cc_abi_version(void);

/// The backend this library was built for, FB_BACKEND_CUDA or
/// FB_BACKEND_HIP. A plain host function: it calls no runtime and needs no
/// device.
fb_backend fb_cc_backend(void);

#ifdef __cplusplus
}
#endif
