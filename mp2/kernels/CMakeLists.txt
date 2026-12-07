# libfb_mp2_kernels.so: the DF-MP2 launch wrappers, the workspace's own with
# no C++ ancestor (the pair energies of a block pair's (ia|jb), and the
# density phase's two in-place passes over a row of them), one shared
# object, each unit its own module, which fb-mp2 (../gpu) links
# (docs/gpu_layer.md, "Build"). Built from these sources and device_headers
# alone. What every kernel library shares is ../../CMakeLists.txt's
# fb_add_kernel_library.
fb_add_kernel_library(
  mp2 amplitudes/amplitudes.cu pair_energies/pair_energies.cu
)
