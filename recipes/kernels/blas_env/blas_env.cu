// rocBLAS's hipBLASLt routing turned off for the process at load, on a HIP
// build alone (#2231). One source for both backends -- nvcc under CUDA,
// clang -x hip under HIP -- with no device code: under CUDA it defines the
// query alone, which answers false.
//
// Why: unless ROCBLAS_USE_HIPBLASLT is 0, rocBLAS sends every fp64 gemm, and
// every off-diagonal block of a dsyrk, through hipBLASLt, which has no tuned
// kernel for the J/K pass's shapes and picks one per process, on the gfx1200
// usually a slow one. With the variable at 0 rocBLAS runs its own Tensile
// kernels, fast every time: gly10 cc-pVDZ's SCF iteration 2.94 s with K by
// syrk against 4.19 s as HIP shipped, K by gemm with the routing on (#2233;
// docs/gpu_layer.md, "The runtime"). Measured on the gfx1200 alone, and
// applied to every HIP build: the card is not known before the runtime
// starts, and a user who wants the routing sets the variable to 1.
//
// Why at load: rocBLAS reads the variable when a handle is created (a raw
// rocBLAS program that set it after rocblas_create_handle stayed slow), so
// it must be set before fb_core_gpu's first GpuResources::new. And setenv
// races any getenv on another thread, of which the HIP runtime has some by
// then. A constructor of a library the binary needs runs before main, while
// no thread of the tree's or of the runtime's is reading the environment.

#include "blas_env/blas_env.h"

#include <stdlib.h>

namespace free_breakfast::device {

namespace {

// Whether this library's constructor set the variable. Zero-initialised
// before any constructor runs, so a CUDA build's query reads false.
bool g_set_at_load = false;

#if defined(__HIP__)
// overwrite 0, and only where the variable is unset, so a value the user
// gave, 1 included, stands.
__attribute__((constructor)) void hipblaslt_routing_off() {
  g_set_at_load =
      getenv("ROCBLAS_USE_HIPBLASLT") == nullptr && setenv("ROCBLAS_USE_HIPBLASLT", "0", 0) == 0;
}
#endif

} // namespace

} // namespace free_breakfast::device

extern "C" bool fb_recipes_hipblaslt_off(void) {
  return free_breakfast::device::g_set_at_load;
}
