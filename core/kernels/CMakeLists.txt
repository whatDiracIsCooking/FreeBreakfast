# libfb_core_kernels.so: the runtime's own kernel library, which fb-core-gpu
# (../gpu) links (docs/gpu_layer.md, "Build"): the load-time constructor that
# turns off rocBLAS's hipBLASLt routing on a HIP build, and its query
# (#2231), with no device code; and the unpack of a packed lower triangle
# into its square, which fb_core_gpu::flow::upload_triangle launches. Every
# binary that creates a BLAS handle through fb-core-gpu needs it, and so
# loads it before main. What every kernel library shares is
# ../../CMakeLists.txt's fb_add_kernel_library.
fb_add_kernel_library(
  core blas_env/blas_env.cu triangle/unpack_lower_launch.cu
)
