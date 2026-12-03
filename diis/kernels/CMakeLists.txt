# libfb_diis_kernels.so: the DIIS launch wrappers, the bordered coefficient
# solve forked from cpp-final:src/recipes/diis and the EDIIS solve and blend,
# one shared object with its own device link, which fb-diis (../gpu) links
# (docs/gpu_layer.md, "Build").
# Built from these forked sources and device_headers alone: nothing of the
# C++ tree is compiled or included. What every kernel library shares is
# ../../CMakeLists.txt's fb_add_kernel_library.
fb_add_kernel_library(diis solve/diis_solve.cu solve/ediis_solve.cu)
