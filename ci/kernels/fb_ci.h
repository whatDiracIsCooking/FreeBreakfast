// libfb_ci_kernels.so's one C header: every determinant-CI launch wrapper,
// one header a kernel family, and the header devtools/rust-bindings.py reads
// into fb-ci's committed bindings (docs/gpu_layer.md, "From bridge to C
// ABI").
#pragma once

#include "rdm/rdm.h"
#include "sigma/sigma.h"
#include "singlets/singlets.h"
#include "solver/solver.h"
#include "srsi/srsi.h"

#include <stdint.h>

#include "fb_launch.h"

#ifdef __cplusplus
extern "C" {
#endif

/// The version of this header's ABI. Bump it with any change to a
/// declaration here or in a header this one includes, so that fb-ci
/// refuses a library built from another version of them.
#define FB_CI_ABI_VERSION ((uint32_t)25)

/// FB_CI_ABI_VERSION as this library was compiled. A plain host function:
/// it calls no runtime and needs no device.
uint32_t fb_ci_abi_version(void);

/// The backend this library was built for, FB_BACKEND_CUDA or
/// FB_BACKEND_HIP. A plain host function: it calls no runtime and needs no
/// device.
fb_backend fb_ci_backend(void);

#ifdef __cplusplus
}
#endif
