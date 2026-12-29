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
# The emitted units are tools/emit's, written by devtools/emit-kernels.py
# (docs/build.md, "Build and test"), and emitted.sha256 lists every one with
# its hash. Those under eri/ (the density-fitted three-center integrals, their
# gradient, Hessian and cubic, and the conventional ERI) are no files of the
# checkout: the configure asks the driver for the generation cache's entry,
# which `--verify` holds to that manifest, and compiles them from the entry's
# path, the same in every worktree. The manifest gives the list, so a unit
# is a source because it is listed, never because a directory holds it.
# mmd/kernels/record_bound/ and shared/'s Boys routine are still tracked,
# and the first still globbed. Each family is launched by the handwritten
# *_launch.cu of its directory here.
#
# What every kernel library shares (its ABI entries, includes, links and
# per-backend properties) is ../../CMakeLists.txt's fb_add_kernel_library;
# what is added after it here is this library's own. It links no other kernel
# library: the C++ records' order is not forked (mmd/mmd_launch.cu has why),
# nor the recipes' merge sort it called.

# FelizJueves's runtime.h, which every emitted unit includes: without the
# submodule neither the driver nor a unit can be read.
set(_fb_felizjueves "${CMAKE_SOURCE_DIR}/deps/FelizJueves")
set(_fb_felizjueves_include "${_fb_felizjueves}/include")
if(NOT EXISTS "${_fb_felizjueves_include}/felizjueves/runtime.h")
  message(
    FATAL_ERROR
      "deps/FelizJueves is empty -- the submodule has not been initialised. "
      "Run `git submodule update --init --recursive` and configure again."
  )
endif()

# The entry. The driver emits on a miss, minutes of FelizJueves, and reads
# the cache on a hit; either way it hashes the entry against the manifest. A
# failure is the configure's, with the driver's own message, and nothing
# falls back to files of the checkout. The generators need Python 3.12 and
# its standard library alone.
find_package(Python3 3.12 COMPONENTS Interpreter)
if(NOT Python3_Interpreter_FOUND)
  message(
    FATAL_ERROR
      "No Python 3.12 or later: devtools/emit-kernels.py, which emits the "
      "FelizJueves units this library compiles, cannot run "
      "(docs/build.md, \"Build and test\")."
  )
endif()
set(_fb_emit_driver "${CMAKE_SOURCE_DIR}/devtools/emit-kernels.py")
set(_fb_emit_manifest "${CMAKE_CURRENT_SOURCE_DIR}/emitted.sha256")
message(STATUS "emit-kernels: the FelizJueves units (a miss is minutes)")
execute_process(
  COMMAND "${Python3_EXECUTABLE}" "${_fb_emit_driver}" --verify
  RESULT_VARIABLE _fb_emit_status
  OUTPUT_VARIABLE _fb_emit_entry
  ERROR_VARIABLE _fb_emit_said
  OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_STRIP_TRAILING_WHITESPACE
)
if(NOT _fb_emit_status EQUAL 0)
  message(
    FATAL_ERROR
      "devtools/emit-kernels.py --verify exited ${_fb_emit_status}, so "
      "there are no emitted units to build:\n${_fb_emit_said}"
  )
endif()
message(STATUS "${_fb_emit_said}")
message(STATUS "emit-kernels: entry ${_fb_emit_entry}")
set(_fb_emitted "${_fb_emit_entry}/integrals/kernels")

# What moves the entry or the manifest configures again: the manifest, the
# driver, and every Python source under the two roots the driver's key reads
# from, a superset of the keyed ones.
file(GLOB_RECURSE _fb_emit_inputs CONFIGURE_DEPENDS
     "${CMAKE_SOURCE_DIR}/tools/emit/*.py" "${_fb_felizjueves}/src/*.py"
)
set_property(
  DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_fb_emit_manifest}"
                            "${_fb_emit_driver}" ${_fb_emit_inputs}
)

# The manifest's lines are `<sha256>  <path from the checkout's root>`.
file(STRINGS "${_fb_emit_manifest}" _fb_emit_lines)
set(_fb_emitted_units ${_fb_emit_lines})
list(FILTER _fb_emitted_units INCLUDE REGEX "  integrals/kernels/eri/.*\\.cu$")
list(TRANSFORM _fb_emitted_units
     REPLACE "^[0-9a-f]+  (.*)$" "${_fb_emit_entry}/\\1"
)

# The object cache keys a unit on its own bytes and on those of the headers
# of this checkout it includes (devtools/gpu-object-cache.sh). The entry is
# outside the checkout, so neither an emitted header nor anything an emitted
# unit includes is among them: the manifest's lines for the emitted headers
# and the bytes of FelizJueves's include/ go into this library's salt
# instead, and a change to either compiles every unit of it again.
set(_fb_emit_salt ${_fb_emit_lines})
list(FILTER _fb_emit_salt INCLUDE REGEX "\\.h$")
file(GLOB_RECURSE _fb_felizjueves_headers CONFIGURE_DEPENDS
     "${_fb_felizjueves_include}/*"
)
foreach(_fb_header IN LISTS _fb_felizjueves_headers)
  file(SHA256 "${_fb_header}" _fb_hash)
  list(APPEND _fb_emit_salt "${_fb_hash}")
endforeach()
string(SHA256 _fb_emit_salt "${_fb_emit_salt}")
list(TRANSFORM FB_KERNEL_OBJECT_CACHE APPEND "-emitted-${_fb_emit_salt}"
                                             REGEX "^--salt="
)

file(GLOB _fb_tracked_units CONFIGURE_DEPENDS
     ${CMAKE_CURRENT_SOURCE_DIR}/mmd/kernels/record_bound/*.cu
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
  eri/conventional/conventional_launch.cu ${_fb_tracked_units}
  ${_fb_emitted_units}
)

# The entry's tree, for the emitted headers a launcher includes by its path
# from here (eri/conventional/kernels/seri.h); a unit finds its own beside
# it. shared/ is eval_boys.h, the Boys routine the units include by bare
# name, the entry's, emitted with them. And the warp width the units
# static-assert against: wwr's, mirrored here, never set anywhere else.
target_include_directories(
  fb_integrals_kernels PRIVATE ${_fb_felizjueves_include} ${_fb_emitted}
                               ${_fb_emitted}/shared
)
target_compile_definitions(
  fb_integrals_kernels PRIVATE FJ_WAVEFRONT=${WWR_WARP_SIZE}
)
