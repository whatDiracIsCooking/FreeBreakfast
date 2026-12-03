/* libfb_diis_kernels.so's one C header: every DIIS launch wrapper the
 * workspace has, and the header devtools/rust-bindings.py reads into
 * fb-diis's committed bindings (docs/gpu_layer.md, "From bridge to C
 * ABI"). */
#pragma once

#include "solve/diis_solve.h"
#include "solve/ediis_solve.h"

#include <stdint.h>

#include "fb_launch.h"

#ifdef __cplusplus
extern "C" {
#endif

/// The version of this header's ABI. Bump it with any change to a
/// declaration here or in a header this one includes, so that fb-diis
/// refuses a library built from another version of them.
#define FB_DIIS_ABI_VERSION ((uint32_t)2)

/// FB_DIIS_ABI_VERSION as this library was compiled. A plain host function:
/// it calls no runtime and needs no device.
uint32_t fb_diis_abi_version(void);

/// The backend this library was built for, FB_BACKEND_CUDA or
/// FB_BACKEND_HIP. A plain host function: it calls no runtime and needs no
/// device.
fb_backend fb_diis_backend(void);

#ifdef __cplusplus
}
#endif
