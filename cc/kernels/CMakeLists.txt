# libfb_cc_kernels.so: the coupled-cluster launch wrappers, the dress
# phase's unpack and dressing, written for this tree, one shared object,
# each unit its own module, which fb-cc (../gpu) links (docs/gpu_layer.md,
# "Build"); the permute-add and the denominators it was ported with from
# experimental/ccsd/ccsd.cu are fb-recipes' now. Built from these sources
# and device_headers alone. What every kernel library shares is
# ../../CMakeLists.txt's fb_add_kernel_library.
fb_add_kernel_library(cc dress/dress.cu unpack/unpack.cu)
