cmake_minimum_required(VERSION 4.2)

# What the crates here link, built without the C++ tree: WarpWraps' C ABI
# libraries libwwr_capi_runtime_api.so, libwwr_capi_blas.so,
# libwwr_capi_solver.so, libwwr_capi_ccl.so and libwwr_capi_tx.so, and the
# per-module kernel shared objects, libfb_core_kernels.so,
# libfb_recipes_kernels.so, libfb_integrals_kernels.so,
# libfb_localization_kernels.so, libfb_mp2_kernels.so, libfb_ci_kernels.so
# and libfb_cc_kernels.so so far ("The kernel shared objects" below). It is
# the tree's one CMake project.
#
#   cmake --preset cuda        # or hip; from the repository root
#   cmake --build --preset cuda
#
# capi_dir.rs finds the library under <build>/deps/WarpWraps/src/capi.

# ========================================================================
# GPU backend
# ========================================================================
# No default: it decides whether the CUDA language is enabled at all, so a
# silent default would require a CUDA toolkit on a HIP-only host, or ROCm on
# a CUDA-only one. Each preset carries it.
if(NOT DEFINED FREE_BREAKFAST_GPU_BACKEND)
  message(
    FATAL_ERROR
      "FREE_BREAKFAST_GPU_BACKEND must be set explicitly to CUDA or HIP (e.g. "
      "`cmake --preset cuda` or `--preset hip`). It is not "
      "defaulted: it decides whether the CUDA language is enabled at all."
  )
endif()
set(FREE_BREAKFAST_GPU_BACKEND
    "${FREE_BREAKFAST_GPU_BACKEND}"
    CACHE STRING "GPU backend to build against: CUDA or HIP"
)
set_property(CACHE FREE_BREAKFAST_GPU_BACKEND PROPERTY STRINGS CUDA HIP)
if(NOT FREE_BREAKFAST_GPU_BACKEND MATCHES "^(CUDA|HIP)$")
  message(
    FATAL_ERROR "FREE_BREAKFAST_GPU_BACKEND must be CUDA or HIP, got "
                "'${FREE_BREAKFAST_GPU_BACKEND}'"
  )
endif()

# Mirrored onto wwr's own switch before it is added, so the two can never
# disagree. Set nowhere else.
set(WWR_GPU_BACKEND
    "${FREE_BREAKFAST_GPU_BACKEND}"
    CACHE STRING "WarpWraps GPU backend (follows FREE_BREAKFAST_GPU_BACKEND)"
          FORCE
)

# No languages here: wwr's own project() enables CXX (and CUDA) after its
# toolchain prelude -- clang, libc++, clang-scan-deps and the `import std`
# gate -- which a language enabled first, here, would bypass.
project(
  free-breakfast-rust
  LANGUAGES NONE
  DESCRIPTION "The native libraries the free-breakfast Rust crates link"
)
message(STATUS "GPU backend: ${FREE_BREAKFAST_GPU_BACKEND}")

# The architecture floor is wwr's sm_80 (bf16 WMMA), checked here too,
# so the message names this project. `native` and the `all*` keywords
# pass through; an `NN-real`/`NN-virtual` suffix keeps its leading digits.
if(FREE_BREAKFAST_GPU_BACKEND STREQUAL "CUDA")
  foreach(_fb_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
    if(_fb_arch MATCHES "^([0-9]+)" AND CMAKE_MATCH_1 LESS 80)
      message(
        FATAL_ERROR
          "free-breakfast requires CUDA architecture 80 (Ampere) or newer -- "
          "its WarpWraps dependency wraps bf16 WMMA -- got '${_fb_arch}' in "
          "CMAKE_CUDA_ARCHITECTURES"
      )
    endif()
  endforeach()
endif()

# ========================================================================
# WarpWraps
# ========================================================================
# Its tests, examples and install rules off, set explicitly rather than left
# to the nested-build defaults. WWR_COMPILE_TIME_ONLY's one effect outside
# wwr's test tree is skipping the GoogleTest fetch, which nothing here uses.
foreach(_fb_off WWR_BUILD_TESTS WWR_BUILD_EXAMPLES WWR_INSTALL)
  set(${_fb_off}
      OFF
      CACHE BOOL "" FORCE
  )
endforeach()
set(WWR_COMPILE_TIME_ONLY
    ON
    CACHE BOOL "" FORCE
)
# The collectives (NCCL on CUDA, RCCL on HIP), which reduce the J and K
# fragments of the run's GPUs onto GPU 0 (docs/programming_model.md, "The
# EriManager"). Off by default in wwr, so set here: fb-core-gpu links them
# (wwr-sys's `ccl` feature).
set(WWR_WITH_CCL
    ON
    CACHE BOOL "" FORCE
)

# AddressSanitizer over the libraries' host C++, for the weekly's ASan leg
# (docs/testing.md, "Sanitizers"): the cuda-asan preset sets it, into
# build-cuda-asan, never a gate's build directory. Mirrored onto wwr's own
# switch here, as the backend is, which instruments its C ABI's C++; the
# kernel libraries' C++ take the same flags (fb_add_kernel_library). Their
# .cu under CUDA are nvcc's and stay uninstrumented. Release, as the other
# presets: a kernel object's flags are unchanged, so the object cache
# serves it.
option(FREE_BREAKFAST_ASAN
       "AddressSanitizer over the host C++ of the libraries the crates link"
       OFF
)
set(WWR_ENABLE_ASAN
    ${FREE_BREAKFAST_ASAN}
    CACHE BOOL "WarpWraps ASan (follows FREE_BREAKFAST_ASAN)" FORCE
)

set(_fb_wwr "${CMAKE_CURRENT_SOURCE_DIR}/deps/WarpWraps")
if(NOT EXISTS "${_fb_wwr}/CMakeLists.txt")
  message(
    FATAL_ERROR
      "deps/WarpWraps is empty -- the submodule has not been initialised. "
      "Run `git submodule update --init --recursive` and configure again."
  )
endif()
# The binary directory mirrors the root build's, so a library is at
# <build>/deps/WarpWraps/src/capi in either.
add_subdirectory("${_fb_wwr}" deps/WarpWraps EXCLUDE_FROM_ALL)

# `all` is what the crates link, and nothing else of wwr: the runtime, BLAS
# for fb_core_gpu::device's dense products, the SCF's and the fit's among them
# (wwr-sys's `blas` feature), the dense solver for the eigensolver
# (`solver`), the collectives between the run's devices (`ccl`), and the
# profiler ranges fb-core-gpu's `tx` feature links (`tx`: NVTX under CUDA,
# header-only, rocTX under HIP).
add_custom_target(
  rust_native_libs ALL COMMENT "The libraries the crates link"
)
add_dependencies(
  rust_native_libs wwr.capi.runtime_api wwr.capi.blas wwr.capi.solver
  wwr.capi.ccl wwr.capi.tx
)

# ========================================================================
# The kernel shared objects
# ========================================================================
# One per module, each forked from the C++ tree (cpp-final:src) with the
# device headers it needs (device_headers/), never including or compiling
# anything of it (docs/gpu_layer.md, "Build"). The languages are enabled
# here, after wwr's project() ran its toolchain prelude and cached the
# compilers, because the targets below compile .cu in this directory's tree;
# the backend's package is found again for the same reason, its imported
# targets being directory-scoped.
if(FREE_BREAKFAST_GPU_BACKEND STREQUAL "CUDA")
  enable_language(CXX)
  enable_language(CUDA)
  find_package(CUDAToolkit 13.0.0 REQUIRED)
else()
  enable_language(CXX)
  find_package(hip CONFIG REQUIRED)
endif()

# The kernel object cache: every .cu of the kernel libraries is compiled
# through devtools/gpu-object-cache.sh, which keys an object on the content
# of its source and of each header of this checkout it includes, the
# compiler's version, its flags and the salt below, never on a path. A
# kernel another worktree or build directory has compiled is a copy. It
# fronts the kernel libraries' targets alone (fb_add_kernel_library), never
# wwr's.
#
# The salt is what makes the store safe to copy to another machine
# (devtools/vm-cache-push.sh). Under CUDA an object carries host code, so
# the processor goes in; and `native` reaches nvcc as a literal
# `-arch=native`, the same on a 3080 and an H100, so the arch CMake resolved
# goes in too. Under HIP the compiler is clang and the headers are ROCm's,
# which clang's version does not name, so ROCm's goes in.
set(FB_KERNEL_OBJECT_CACHE
    "${CMAKE_CURRENT_SOURCE_DIR}/devtools/gpu-object-cache.sh"
)
if(FREE_BREAKFAST_GPU_BACKEND STREQUAL "CUDA")
  set(_fb_salt "cuda-${CMAKE_SYSTEM_PROCESSOR}")
  if("native" IN_LIST CMAKE_CUDA_ARCHITECTURES)
    string(REPLACE ";" "," _fb_native "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
    string(APPEND _fb_salt "-${_fb_native}")
    unset(_fb_native)
  endif()
else()
  set(_fb_salt "hip-${hip_VERSION}")
endif()
list(APPEND FB_KERNEL_OBJECT_CACHE "--salt=${_fb_salt}")
unset(_fb_salt)

set(FB_RUST_DEVICE_HEADERS "${CMAKE_CURRENT_SOURCE_DIR}/device_headers")
# The C ABI's generated headers: common.h (wwr_stream) and runtime_api's.
set(FB_RUST_CAPI_GEN "${_fb_wwr}/src/capi/gen")

# fb_add_kernel_library(<module> <source>...)
#
# libfb_<module>_kernels.so, target fb_<module>_kernels, from the sources
# given (relative to the calling kernels/ directory, or absolute) and
# core/kernel_abi/abi.cu, the two ABI entries every library exports, compiled
# with the module's names: FB_ABI_MODULE, FB_ABI_HEADER (fb_<module>.h, in the
# calling directory) and FB_ABI_VERSION (FB_<MODULE>_ABI_VERSION). Called
# from each <module>/kernels/CMakeLists.txt, which adds what is its own
# after it (integrals' FelizJueves include, say).
#
# Included: the calling directory, device_headers and the C ABI's
# generated headers. Linked: wwr::device PRIVATE for runtime.h,
# device_guard.h, cooperative_groups.h and WWR_WARP_SIZE; the C ABI's
# runtime_api library PRIVATE for wwr_get_last_error(), so a status is mapped
# by the very library the crates already load. The vendor runtime is the
# shared one, so the launches here and that query read the same per-thread
# error. A library links no other (docs/gpu_layer.md, "Build").
function(fb_add_kernel_library module)
  set(name fb_${module}_kernels)
  set(abi "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/core/kernel_abi/abi.cu")
  set(sources ${ARGN} "${abi}")
  add_library(${name} SHARED ${sources})
  string(TOUPPER "${module}" module_upper)
  target_compile_definitions(
    ${name} PRIVATE FB_ABI_MODULE=${module} FB_ABI_HEADER="fb_${module}.h"
                    FB_ABI_VERSION=FB_${module_upper}_ABI_VERSION
  )
  target_include_directories(
    ${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${FB_RUST_DEVICE_HEADERS}
                    ${FB_RUST_CAPI_GEN}
  )
  target_link_libraries(${name} PRIVATE wwr::device wwr::capi::runtime_api)
  set_target_properties(${name} PROPERTIES POSITION_INDEPENDENT_CODE ON)
  if(FREE_BREAKFAST_ASAN)
    target_compile_options(
      ${name} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address>
                      $<$<COMPILE_LANGUAGE:CXX>:-fno-omit-frame-pointer>
    )
    target_link_options(
      ${name} PRIVATE $<$<LINK_LANGUAGE:CXX>:-fsanitize=address>
    )
  endif()

  if(FREE_BREAKFAST_GPU_BACKEND STREQUAL "CUDA")
    # Each unit whole, its own module, with no device link: the runtime loads
    # a module whole at its first launch, and one device link made the
    # integrals library one 434 MB image loaded in every process's first
    # integral (#2863). A launcher launches a specialization another unit
    # defines through that unit's host stub, made public by
    # -static-global-template-stub=false, and --no-undefined fails the link
    # when no unit defines it (docs/gpu_layer.md, "Build"). The shared
    # cudart, not CMake's static default: a static copy here would keep its
    # own last error, which wwr_get_last_error() could never read.
    target_compile_options(
      ${name}
      PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-static-global-template-stub=false>
    )
    if(NOT FREE_BREAKFAST_ASAN)
      target_link_options(${name} PRIVATE LINKER:--no-undefined)
    endif()
    set_target_properties(
      ${name}
      PROPERTIES CUDA_STANDARD 20
                 CUDA_STANDARD_REQUIRED ON
                 CUDA_SEPARABLE_COMPILATION OFF
                 CUDA_RUNTIME_LIBRARY Shared
                 CUDA_COMPILER_LAUNCHER "${FB_KERNEL_OBJECT_CACHE}"
    )
  else()
    # A HIP build enables no CUDA language: every .cu is CXX, and
    # hip::device's -x hip reaches this target's own sources only (PRIVATE,
    # never PUBLIC). No -fgpu-rdc, as the C++ tree's device libraries had
    # none: a HIP launch names the kernel's host stub, and the unit defining
    # it registers its own code. A source property is the calling
    # directory's, which is the target's, as a function opens no directory
    # scope.
    set_source_files_properties(${sources} PROPERTIES LANGUAGE CXX)
    target_link_libraries(${name} PRIVATE hip::device)
    # A .cu imports nothing, so there is nothing to scan for modules.
    set_target_properties(
      ${name}
      PROPERTIES CXX_STANDARD 20
                 CXX_SCAN_FOR_MODULES OFF
                 CXX_COMPILER_LAUNCHER "${FB_KERNEL_OBJECT_CACHE}"
    )
  endif()

  add_dependencies(rust_native_libs ${name})
endfunction()

add_subdirectory(core/kernels)
add_subdirectory(recipes/kernels)
add_subdirectory(integrals/kernels)
add_subdirectory(localization/kernels)
add_subdirectory(mp2/kernels)
add_subdirectory(ci/kernels)
add_subdirectory(cc/kernels)
