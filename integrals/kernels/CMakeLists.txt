# libfb_integrals_kernels.so: the integrals launch wrappers the workspace has
# forked from cpp-final:src/integrals -- mmd's records and dressed bound, the
# workspace's own packed three-center integrals (the fully spherical ssperi3),
# the gather over density fitting's packed shell-pair map, the conventional
# ERI's summing pack of a square into a lower triangle, the in-place
# transpose of the Hessian's X and the conventional ERI's row batches, with
# no C++ launcher behind them -- with the
# FelizJueves units they launch, one shared object, each unit its own module,
# which fb-integrals-sys (../sys) links (docs/gpu_layer.md, "Build"). Built from
# these forked sources, device_headers and FelizJueves's include/ alone: nothing
# of the C++ tree is compiled or included.
#
# The emitted units (mmd/kernels/record_bound/,
# eri/density_fitting/three_center/spherical/kernels/,
# eri/density_fitting/gradient/kernels/, eri/density_fitting/hessian/kernels/,
# eri/density_fitting/cubic/kernels/, eri/conventional/kernels/ and shared/'s
# Boys routine) are tools/emit/exchange_kernels.py's,
# tools/emit/packed_three_center_kernels.py's,
# tools/emit/df_gradient_kernels.py's,
# tools/emit/df_hessian_kernels.py's, tools/emit/df_cubic_kernels.py's,
# tools/emit/conventional_kernels.py's and tools/emit/one_electron_kernels.py's,
# copied here byte for byte (docs/build.md, "Build and test"). The gradient's
# ssgeri3 units are launched by eri/density_fitting/gradient/gradient_launch.cu,
# the second derivative's ssd2eri3 units by
# eri/density_fitting/hessian/hessian_launch.cu, the third derivative's
# ssd3eri3 units by eri/density_fitting/cubic/cubic_launch.cu, the conventional
# ERI's seri units by eri/conventional/conventional_launch.cu.
#
# The density-fitting patterns are relative, to fit 80 columns: GLOB reads
# them from this directory and returns absolute paths, as for the rest.
#
# What every kernel library shares (its ABI entries, includes, links and
# per-backend properties) is ../../CMakeLists.txt's fb_add_kernel_library;
# what is added after it here is this library's own. It links no other kernel
# library: the C++ records' order is not forked (mmd/mmd_launch.cu has why),
# nor the recipes' merge sort it called.
file(GLOB _fb_integrals_units CONFIGURE_DEPENDS
     ${CMAKE_CURRENT_SOURCE_DIR}/mmd/kernels/record_bound/*.cu
     eri/density_fitting/three_center/spherical/kernels/*.cu
     eri/density_fitting/gradient/kernels/*.cu
     eri/density_fitting/hessian/kernels/*.cu
     eri/density_fitting/cubic/kernels/*.cu
     eri/conventional/kernels/*.cu
)
fb_add_kernel_library(
  integrals mmd/mmd_launch.cu
  eri/density_fitting/three_center/three_center_launch.cu
  eri/density_fitting/gradient/gradient_launch.cu
  eri/density_fitting/packed/packed_launch.cu
  triangle/pack_lower_launch.cu
  triangle/transpose_squares_launch.cu
  eri/density_fitting/hessian/hessian_launch.cu
  eri/density_fitting/cubic/cubic_launch.cu
  eri/conventional/conventional_launch.cu ${_fb_integrals_units}
)

# FelizJueves's runtime.h, which every emitted unit includes, and the warp
# width its units static-assert against: wwr's, mirrored here, never set
# anywhere else. shared/ is eval_boys.h, the
# Boys routine density fitting's units include by bare name.
set(_fb_felizjueves_include
    "${CMAKE_CURRENT_SOURCE_DIR}/../../deps/FelizJueves/include"
)
if(NOT EXISTS "${_fb_felizjueves_include}/felizjueves/runtime.h")
  message(
    FATAL_ERROR
      "deps/FelizJueves is empty -- the submodule has not been initialised. "
      "Run `git submodule update --init --recursive` and configure again."
  )
endif()
target_include_directories(
  fb_integrals_kernels PRIVATE ${_fb_felizjueves_include}
                               ${CMAKE_CURRENT_SOURCE_DIR}/shared
)
target_compile_definitions(
  fb_integrals_kernels PRIVATE FJ_WAVEFRONT=${WWR_WARP_SIZE}
)
