# libfb_recipes_kernels.so: the recipes launch wrappers the workspace has forked
# from cpp-final:src/recipes, one shared object with its own device link, which
# fb-recipes-sys (../sys) links (docs/gpu_layer.md, "Build"). Built from these
# forked sources and device_headers alone: nothing of the C++ tree is compiled
# or included. What every kernel library shares (its ABI entries, includes,
# links and per-backend properties) is ../../CMakeLists.txt's
# fb_add_kernel_library.
fb_add_kernel_library(
  recipes axpy/axpy.cu blas_env/blas_env.cu cast/cast.cu cholesky/cholesky.cu
  diis/diis_solve.cu orthogonalize/inverse_sqrt.cu symmetrize/symmetrize.cu
  trsm/trsm.cu
)
