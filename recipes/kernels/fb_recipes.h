/* libfb_recipes_kernels.so's one C header: every recipes launch wrapper
 * the workspace has forked, and the header devtools/rust-bindings.py reads into
 * fb-recipes's committed bindings (docs/gpu_layer.md, "From bridge
 * to C ABI"). */
#pragma once

#include "axpy/axpy.h"
#include "cast/cast.h"
#include "cholesky/cholesky.h"
#include "denominators/denominators.h"
#include "diis/diis_solve.h"
#include "diis/ediis_solve.h"
#include "dot/dot.h"
#include "hessenberg_qr/hessenberg_qr.h"
#include "identity/identity.h"
#include "jacobi/jacobi.h"
#include "orient/orient.h"
#include "orthogonalize/inverse_sqrt.h"
#include "permute/permute.h"
#include "symmetrize/symmetrize.h"
#include "trsm/trsm.h"

#include <stdint.h>

#include "fb_launch.h"

#ifdef __cplusplus
extern "C" {
#endif

/// The version of this header's ABI. Bump it with any change to a
/// declaration here or in a header this one includes, so that fb-recipes
/// refuses a library built from another version of them.
#define FB_RECIPES_ABI_VERSION ((uint32_t)22)

/// FB_RECIPES_ABI_VERSION as this library was compiled. A plain host
/// function: it calls no runtime and needs no device.
uint32_t fb_recipes_abi_version(void);

/// The backend this library was built for, FB_BACKEND_CUDA or
/// FB_BACKEND_HIP. A plain host function: it calls no runtime and needs no
/// device.
fb_backend fb_recipes_backend(void);

#ifdef __cplusplus
}
#endif
