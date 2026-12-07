# libfb_localization_kernels.so: the localization launch wrappers the workspace
# has forked from cpp-final:src/localization (Pipek-Mezey's populations, pair
# angles, rotations, functional and identity), one shared object, each unit
# its own module, which fb-localization-sys (../sys) links (docs/gpu_layer.md,
# "Build"). Built from these forked sources and device_headers alone: nothing of
# the C++ tree is compiled or included. What every kernel library shares is
# ../../CMakeLists.txt's fb_add_kernel_library.
fb_add_kernel_library(localization pipek_mezey/pipek_mezey.cu)
