# libfb_rhf_gradient_kernels.so: the three-center DF gradient kernels
# geri3<la, lb, lP> that FelizJueves emits (tools/emit/df_gradient_kernels.py),
# compiled in place from src/'s committed copy -- src/ is frozen, so nothing
# is forked here -- behind one C entry point, launch.cu's
# fb_rhf_gradient_three_center_class. The crate's build.rs links it.
#
# A project of its own, as rust/'s is: it needs the vendor runtime,
# FelizJueves's runtime.h and the Boys routine rust/integrals/kernels/shared
# carries, and nothing of WarpWraps (the launcher reads the vendor's last
# error itself).
#
#   cmake -S kernels -B build-cuda -G Ninja -DFREE_BREAKFAST_GPU_BACKEND=CUDA
#   cmake --build build-cuda
cmake_minimum_required(VERSION 3.28)
if(NOT DEFINED FREE_BREAKFAST_GPU_BACKEND)
  message(FATAL_ERROR "FREE_BREAKFAST_GPU_BACKEND must be set to CUDA or HIP")
endif()
project(fb-rhf-gradient-kernels LANGUAGES CXX)

set(_root "${CMAKE_CURRENT_SOURCE_DIR}/../../../..")
set(_units_dir "${_root}/src/integrals/eri/density_fitting/gradient/kernels")
set(_fj_include "${_root}/deps/FelizJueves/include")
set(_boys "${_root}/rust/integrals/kernels/shared")
if(NOT EXISTS "${_fj_include}/felizjueves/runtime.h")
  message(
    FATAL_ERROR
      "deps/FelizJueves is empty: run `git submodule update --init --recursive`"
  )
endif()
# The wave width the units static-assert against: 32 on NVIDIA and on RDNA.
set(FB_WAVEFRONT
    32
    CACHE STRING "Lanes per warp or wavefront of the target"
)

if(FREE_BREAKFAST_GPU_BACKEND STREQUAL "CUDA")
  # Before the target, which snapshots the architectures when it is made.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  enable_language(CUDA)
else()
  find_package(hip CONFIG REQUIRED)
endif()

file(GLOB _units CONFIGURE_DEPENDS "${_units_dir}/geri3_*.cu")
set(_sources launch.cu ${_units})
add_library(fb_rhf_gradient_kernels SHARED ${_sources})
# rust/device_headers for the launcher's kFourWarps and math::idivup, which
# reach WarpWraps' neutral runtime.h and read its warp width.
target_include_directories(
  fb_rhf_gradient_kernels
  PRIVATE ${_units_dir} ${_fj_include} ${_boys} ${_root}/rust/device_headers
          ${_root}/deps/WarpWraps/src
)
target_compile_definitions(
  fb_rhf_gradient_kernels PRIVATE FJ_WAVEFRONT=${FB_WAVEFRONT}
                                  WWR_WARP_SIZE=${FB_WAVEFRONT}
)
set_target_properties(
  fb_rhf_gradient_kernels PROPERTIES POSITION_INDEPENDENT_CODE ON
)

if(FREE_BREAKFAST_GPU_BACKEND STREQUAL "CUDA")
  # The launcher's table names specializations the units define.
  set_target_properties(
    fb_rhf_gradient_kernels
    PROPERTIES CUDA_STANDARD 20
               CUDA_STANDARD_REQUIRED ON
               CUDA_SEPARABLE_COMPILATION ON
               CUDA_RESOLVE_DEVICE_SYMBOLS ON
               CUDA_RUNTIME_LIBRARY Shared
  )
else()
  set_source_files_properties(${_sources} PROPERTIES LANGUAGE CXX)
  target_link_libraries(fb_rhf_gradient_kernels PRIVATE hip::device)
  set_target_properties(
    fb_rhf_gradient_kernels PROPERTIES CXX_STANDARD 20 CXX_SCAN_FOR_MODULES OFF
  )
endif()
