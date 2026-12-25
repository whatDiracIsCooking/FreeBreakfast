# libfb_recipes_kernels.so: the recipes launch wrappers the workspace has
# forked from cpp-final:src/recipes, and the permute-add and denominator
# divides hoisted from the coupled-cluster library, one shared object, each
# unit its own module, which fb-recipes (../gpu) links (docs/gpu_layer.md,
# "Build"). Built from these forked sources and device_headers alone:
# nothing of the C++ tree is compiled or included. What every kernel
# library shares (its ABI entries, includes, links and per-backend
# properties) is ../../CMakeLists.txt's fb_add_kernel_library.
fb_add_kernel_library(
  recipes axpy/axpy.cu cast/cast.cu cholesky/cholesky.cu
  denominators/denominators.cu diis/diis_solve.cu diis/ediis_solve.cu
  dot/dot.cu hessenberg_qr/hessenberg_qr.cu identity/identity.cu
  jacobi/jacobi.cu orient/orient.cu orthogonalize/inverse_sqrt.cu
  permute/permute.cu symmetrize/symmetrize.cu trsm/trsm.cu
)
