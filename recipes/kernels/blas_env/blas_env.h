/* What libfb_recipes_kernels.so sets in the process's environment at load,
 * for the vendor BLAS (#2231). blas_env.cu defines it; fb_recipes.h includes
 * this, and devtools/rust_bindings.py reads it into fb-recipes-sys. Plain C:
 * a host query, no launch. */
#pragma once

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Whether loading this library set ROCBLAS_USE_HIPBLASLT to 0, turning
/// off rocBLAS's routing of its fp64 gemm and syrk through hipBLASLt for
/// the process: true on a HIP build when the process had no value for it
/// at load, false on a CUDA build and on a HIP one whose environment
/// already named a value, which is left as it was. A plain host function:
/// it calls no runtime and needs no device. The setting itself happens at
/// load, before main, since rocBLAS reads the variable when a handle is
/// created; a process that makes its handles through fb_core_gpu calls
/// this so that every binary that makes one loads this library.
bool fb_recipes_hipblaslt_off(void);

#ifdef __cplusplus
}
#endif
