// Every kernel library's two ABI entries, fb_<module>_abi_version() and
// fb_<module>_backend(), which its -sys crate's check_library() reads at load
// (docs/gpu_layer.md, "What the port changes"). One source, compiled into
// each libfb_<module>_kernels.so by CMakeLists.txt's
// fb_add_kernel_library, which passes the module's names as definitions:
// FB_ABI_MODULE (recipes), FB_ABI_HEADER ("fb_recipes.h", found on the
// library's own include path) and FB_ABI_VERSION (FB_RECIPES_ABI_VERSION,
// which that header defines). Host functions alone: nothing here launches.
//
// The header is named by a macro, so devtools/gpu-object-cache.sh cannot key
// it by content and compiles this file uncached, every time (#2205); the
// compiler's own depfile, not the launcher's, then tells ninja the header is
// a dependency.

#if !defined(FB_ABI_MODULE) || !defined(FB_ABI_HEADER) || !defined(FB_ABI_VERSION)
#error "abi.cu is compiled by fb_add_kernel_library, which names its module"
#endif

#include FB_ABI_HEADER

// The compiler says which backend this is, not a definition the build passes,
// so a library compiled for one cannot report the other. clang's HIP mode
// defines __HIP__; nvcc defines __CUDACC__.
#if defined(__HIP__)
#define FB_BACKEND_BUILT FB_BACKEND_HIP
#elif defined(__CUDACC__)
#define FB_BACKEND_BUILT FB_BACKEND_CUDA
#else
#error "abi.cu must be compiled as CUDA (nvcc) or as HIP (clang -x hip)"
#endif

// fb_ ## module ## suffix, after the module's name is expanded.
#define FB_ABI_NAME_(module, suffix) fb_##module##suffix
#define FB_ABI_NAME(module, suffix) FB_ABI_NAME_(module, suffix)

// The header declares both with C linkage, so a name pasted wrong is a
// definition nothing declares, and the -sys crate's link fails on it.
extern "C" uint32_t FB_ABI_NAME(FB_ABI_MODULE, _abi_version)(void) {
  return FB_ABI_VERSION;
}

extern "C" fb_backend FB_ABI_NAME(FB_ABI_MODULE, _backend)(void) {
  return FB_BACKEND_BUILT;
}
