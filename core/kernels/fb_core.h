/* libfb_core_kernels.so's one C header: what the runtime's own kernel
 * library holds, the load-time setting of the vendor BLAS's environment and
 * its query, and the unpack of a packed lower triangle the runtime's
 * upload of one launches, and the header devtools/rust-bindings.py
 * reads into fb-core-gpu's committed bindings (docs/gpu_layer.md, "From
 * bridge to C ABI"). */
#pragma once

#include "blas_env/blas_env.h"
#include "triangle/unpack_lower.h"

#include <stdint.h>

#include "fb_launch.h"

#ifdef __cplusplus
extern "C" {
#endif

/// The version of this header's ABI. Bump it with any change to a
/// declaration here or in a header this one includes, so that fb-core-gpu
/// refuses a library built from another version of them.
#define FB_CORE_ABI_VERSION ((uint32_t)2)

/// FB_CORE_ABI_VERSION as this library was compiled. A plain host function:
/// it calls no runtime and needs no device.
uint32_t fb_core_abi_version(void);

/// The backend this library was built for, FB_BACKEND_CUDA or
/// FB_BACKEND_HIP. A plain host function: it calls no runtime and needs no
/// device.
fb_backend fb_core_backend(void);

#ifdef __cplusplus
}
#endif
