/* libfb_integrals_kernels.so's one C header: every integrals launch wrapper
 * the workspace has forked, and the header devtools/rust-bindings.py reads into
 * fb-integrals-sys's committed bindings (docs/gpu_layer.md, "From bridge
 * to C ABI"). */
#pragma once

#include "eri/conventional/conventional.h"
#include "eri/density_fitting/cubic/cubic.h"
#include "eri/density_fitting/gradient/gradient.h"
#include "eri/density_fitting/hessian/hessian.h"
#include "eri/density_fitting/packed/packed.h"
#include "eri/density_fitting/three_center/three_center.h"
#include "mmd/mmd.h"
#include "triangle/transpose_squares.h"
#include "triangle/unpack_lower.h"

#include <stdint.h>

#include "fb_launch.h"

#ifdef __cplusplus
extern "C" {
#endif

/// The version of this header's ABI. Bump it with any change to a
/// declaration here or in a header this one includes, so that fb-integrals-sys
/// refuses a library built from another version of them.
#define FB_INTEGRALS_ABI_VERSION ((uint32_t)36)

/// FB_INTEGRALS_ABI_VERSION as this library was compiled. A plain host
/// function: it calls no runtime and needs no device.
uint32_t fb_integrals_abi_version(void);

/// The backend this library was built for, FB_BACKEND_CUDA or
/// FB_BACKEND_HIP. A plain host function: it calls no runtime and needs no
/// device.
fb_backend fb_integrals_backend(void);

#ifdef __cplusplus
}
#endif
