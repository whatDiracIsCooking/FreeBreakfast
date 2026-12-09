# libfb_cc_kernels.so: the coupled-cluster launch wrappers, ported from the
# CCSD prototype's experimental/ccsd/ccsd.cu (the permute-add a contraction
# lays its operands out by, and the amplitudes' division by their
# denominators) and the dress phase's unpack and dressing, written
# for this tree, one shared object, each unit its own module, which fb-cc
# (../gpu) links (docs/gpu_layer.md, "Build"). Built from these sources and
# device_headers alone. What every kernel library shares is
# ../../CMakeLists.txt's fb_add_kernel_library.
fb_add_kernel_library(cc denominators/denominators.cu dress/dress.cu
                      permute/permute.cu unpack/unpack.cu)
