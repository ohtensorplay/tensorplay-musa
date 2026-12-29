cmake_minimum_required(VERSION 3.20)
project(tensorplay_musa LANGUAGES CXX)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

find_package(Python COMPONENTS Interpreter REQUIRED)
include(EnvVarForwarding)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT WIN32)
  set(CMAKE_SKIP_BUILD_RPATH FALSE)
  set(CMAKE_BUILD_WITH_INSTALL_RPATH FALSE)
endif()

# ---------------------------------------------------------------------------
# 1. Build Acceleration & Packaging Options
# ---------------------------------------------------------------------------
option(TP_MUSA_REQUIRE_SDK "Fail configure if MUSA SDK is not found" OFF)
option(TP_MUSA_SKIP_NATIVE "Skip native C++/MUSA targets (pure-Python packaging)" OFF)
option(TP_MUSA_FAST_BUILD "Use -O1 -g0 on host C++ glue for fast dev iteration" OFF)
option(TP_MUSA_UNITY_BUILD "Enable CMake Unity builds on thin host kernel glue TUs" OFF)
option(TP_MUSA_USE_CCACHE "Enable ccache launcher for host C++ and mcc" ON)
option(TP_MUSA_ENABLE_MUSIFY "Run incremental CUDA->MUSA musify staging pass" OFF)
option(WERROR "Treat compiler warnings as errors" OFF)

if(TP_MUSA_SKIP_NATIVE)
  message(STATUS "TP_MUSA_SKIP_NATIVE=ON: skipping native C++/MUSA build.")
  return()
endif()

# Compiler-aware PCH default (empirical rule from tensorplay-npu A3 benchmarks):
#   Clang -> ON (lazy AST PCH), GCC -> OFF (monolithic .gch hurts ccache reuse)
if(NOT DEFINED TP_MUSA_USE_PCH OR "${TP_MUSA_USE_PCH}" STREQUAL "")
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    set(_tp_pch_default ON)
  else()
    set(_tp_pch_default OFF)
  endif()
else()
  set(_tp_pch_default "${TP_MUSA_USE_PCH}")
endif()
option(TP_MUSA_USE_PCH "Use precompiled headers for pure-C++ host TUs" ${_tp_pch_default})

# ---------------------------------------------------------------------------
# 2. Compiler Cache (`ccache` 4.x preferred; preserves -MMD -MF depfiles)
# ---------------------------------------------------------------------------
if(TP_MUSA_USE_CCACHE)
  find_program(TP_MUSA_CCACHE_BIN ccache)
  if(TP_MUSA_CCACHE_BIN)
    set(CMAKE_CXX_COMPILER_LAUNCHER
        "${CMAKE_COMMAND};-E;env;CCACHE_COMPILERCHECK=content;CCACHE_NOHASHDIR=1;CCACHE_SLOPPINESS=pch_defines,time_macros,include_file_mtime;${TP_MUSA_CCACHE_BIN}"
        CACHE STRING "CXX compiler launcher" FORCE)
    set(CMAKE_CXX_USE_RESPONSE_FILE_FOR_INCLUDES 0)
    message(STATUS "Host C++ compiler cache: ccache (${TP_MUSA_CCACHE_BIN})")
  else()
    message(STATUS "TP_MUSA_USE_CCACHE=ON but ccache not found; host builds uncached.")
  endif()
endif()

# Fast ELF linker (mold > ld.lld --threads=32 > ld.gold --threads > ld.bfd)
include(FastLinker)

if(CMAKE_GENERATOR MATCHES "Ninja")
  set_property(GLOBAL APPEND PROPERTY JOB_POOLS "tp_musa_link=2")
endif()

# ---------------------------------------------------------------------------
# 3. Discover Real MUSA SDK (`LoadMUSA.cmake`)
# ---------------------------------------------------------------------------
include(LoadMUSA)
if(NOT TP_MUSA_FOUND)
  if(TP_MUSA_REQUIRE_SDK)
    message(FATAL_ERROR
      "TP_MUSA_REQUIRE_SDK=ON but MUSA SDK was not found. "
      "Install the Moore Threads MUSA toolkit or set MUSA_HOME.")
  else()
    message(STATUS "MUSA SDK absent: skipping native build (pure-Python install).")
    return()
  endif()
endif()

# ---------------------------------------------------------------------------
# 4. Resolve TensorPlay (`libp10.so` + headers) via installed package or overrides
# ---------------------------------------------------------------------------
if(NOT DEFINED TP_INCLUDE_DIRS OR NOT DEFINED TP_LIBRARY_DIRS)
  execute_process(
    COMMAND ${CMAKE_COMMAND} -E env TENSORPLAY_DEVICE_BACKEND_AUTOLOAD=0
            "${Python_EXECUTABLE}" -c
            "from tensorplay.utils import cpp_extension as e; print('|'.join(e.include_paths())); print('|'.join(e.library_paths()))"
    RESULT_VARIABLE _tp_probe_rc
    OUTPUT_VARIABLE _tp_probe_out
    ERROR_VARIABLE _tp_probe_err
    OUTPUT_STRIP_TRAILING_WHITESPACE)

  if(NOT _tp_probe_rc EQUAL 0)
    message(FATAL_ERROR
      "Installed `tensorplay` package headers/libp10 not found via ${Python_EXECUTABLE}:\n${_tp_probe_err}\n"
      "You may also pass -DTP_INCLUDE_DIRS=... -DTP_LIBRARY_DIRS=... explicitly.")
  endif()

  string(REPLACE "\n" ";" _tp_probe_lines "${_tp_probe_out}")
  list(GET _tp_probe_lines 0 _tp_inc_raw)
  list(GET _tp_probe_lines 1 _tp_lib_raw)
  string(REPLACE "|" ";" TP_INCLUDE_DIRS "${_tp_inc_raw}")
  string(REPLACE "|" ";" TP_LIBRARY_DIRS "${_tp_lib_raw}")
endif()

find_library(TP_P10_LIBRARY
  NAMES p10
  PATHS ${TP_LIBRARY_DIRS}
  NO_DEFAULT_PATH)
if(NOT TP_P10_LIBRARY)
  find_library(TP_P10_LIBRARY NAMES p10 HINTS ${TP_LIBRARY_DIRS})
endif()
if(NOT TP_P10_LIBRARY)
  message(FATAL_ERROR "libp10.so not found in ${TP_LIBRARY_DIRS}")
endif()
message(STATUS "Found TensorPlay p10: ${TP_P10_LIBRARY}")

# ---------------------------------------------------------------------------
# 5. Optional Incremental CUDA -> MUSA (`musify`) Staging Pass
# ---------------------------------------------------------------------------
include(MusifyStage)
set(TP_MUSA_NATIVE_OVERRIDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tensorplay_musa/kernels")
set(TP_MUSA_STAGING_DIR "${CMAKE_BINARY_DIR}/musified")
if(TP_MUSA_ENABLE_MUSIFY)
  if(NOT DEFINED TP_MUSA_MAIN_DIR OR "${TP_MUSA_MAIN_DIR}" STREQUAL "")
    set(TP_MUSA_MAIN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../tensorplay-main")
  endif()
  if(EXISTS "${TP_MUSA_MAIN_DIR}/p10/src/backend/cuda")
    execute_process(
      COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/musify/musify.py"
              --input-root "${TP_MUSA_MAIN_DIR}"
              --output-dir "${TP_MUSA_STAGING_DIR}"
              --subdir "p10/src/backend/cuda"
              --incremental
      RESULT_VARIABLE _musify_rc)
    if(NOT _musify_rc EQUAL 0)
      message(FATAL_ERROR "musify staging failed with exit code ${_musify_rc}")
    endif()
  else()
    message(STATUS "TP_MUSA_ENABLE_MUSIFY=ON but ${TP_MUSA_MAIN_DIR}/p10/src/backend/cuda not found; skipping.")
  endif()
endif()

# ---------------------------------------------------------------------------
# 6. Host C++20 Compilation Units (Modular OBJECT Libraries for Fast Rebuilds)
# ---------------------------------------------------------------------------
set(TP_MUSA_CSRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tensorplay_musa/csrc")
set(TP_MUSA_KERNELS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tensorplay_musa/kernels")

set(TP_MUSA_RUNTIME_SOURCES
  "${TP_MUSA_CSRC_DIR}/Module.cpp"
  "${TP_MUSA_CSRC_DIR}/MusaHooks.cpp"
  "${TP_MUSA_CSRC_DIR}/MusaRuntime.cpp"
  "${TP_MUSA_CSRC_DIR}/MusaAllocator.cpp"
  "${TP_MUSA_CSRC_DIR}/GraphCapture.cpp"
  "${TP_MUSA_CSRC_DIR}/MusaBlas.cpp"
  "${TP_MUSA_CSRC_DIR}/Mudnn.cpp"
  "${TP_MUSA_CSRC_DIR}/MusaKernels.cpp"
  "${TP_MUSA_CSRC_DIR}/MusaRandom.cpp"
  "${TP_MUSA_CSRC_DIR}/MusaProfiler.cpp"
  "${TP_MUSA_CSRC_DIR}/MusaActivity.cpp"
  "${TP_MUSA_CSRC_DIR}/Mccl.cpp"
)

file(GLOB TP_MUSA_ALL_CSRC CONFIGURE_DEPENDS "${TP_MUSA_CSRC_DIR}/*.cpp")
set(TP_MUSA_KERNEL_GLUE_SOURCES "")
foreach(_f IN LISTS TP_MUSA_ALL_CSRC)
  list(FIND TP_MUSA_RUNTIME_SOURCES "${_f}" _idx)
  if(_idx EQUAL -1)
    list(APPEND TP_MUSA_KERNEL_GLUE_SOURCES "${_f}")
  endif()
endforeach()
list(SORT TP_MUSA_KERNEL_GLUE_SOURCES)

set(_host_opt_flags -O3 -DNDEBUG)
if(TP_MUSA_FAST_BUILD)
  set(_host_opt_flags -O1)
endif()

set(_host_common_flags
  ${_host_opt_flags}
  -fPIC
  -pipe
  -Wall
  -Wextra
  -Wno-unused-parameter
  -Wno-missing-field-initializers
  -Wno-unused-but-set-variable
  -Wno-deprecated-declarations
  -Wno-unknown-pragmas
)
if(WERROR)
  list(APPEND _host_common_flags -Werror)
endif()

set(_host_defs "TP_MUSA=1" "MARCH_TYPE=${TP_MUSA_MARCH_TYPE}")
set(_common_include_dirs
  "${TP_MUSA_CSRC_DIR}"
  "${TP_MUSA_KERNELS_DIR}"
  ${TP_MUSA_INCLUDE_DIRS}
  ${TP_INCLUDE_DIRS}
)
if(EXISTS "${TP_MUSA_STAGING_DIR}")
  list(APPEND _common_include_dirs "${TP_MUSA_STAGING_DIR}")
endif()

# Runtime/Infra object library (never unity-batched: contains static registrars)
add_library(musa_runtime_obj OBJECT ${TP_MUSA_RUNTIME_SOURCES})
target_include_directories(musa_runtime_obj PRIVATE ${_common_include_dirs})
target_compile_definitions(musa_runtime_obj PRIVATE ${_host_defs})
target_compile_options(musa_runtime_obj PRIVATE ${_host_common_flags})

# Kernel dispatch glue object library (optional Unity build in release/CI)
add_library(musa_kernels_host_obj OBJECT ${TP_MUSA_KERNEL_GLUE_SOURCES})
target_include_directories(musa_kernels_host_obj PRIVATE ${_common_include_dirs})
target_compile_definitions(musa_kernels_host_obj PRIVATE ${_host_defs})
target_compile_options(musa_kernels_host_obj PRIVATE ${_host_common_flags})
if(TP_MUSA_UNITY_BUILD)
  set_target_properties(musa_kernels_host_obj PROPERTIES
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 8)
endif()

# Precompiled headers (Clang ON by default, GCC OFF by default)
if(TP_MUSA_USE_PCH)
  set(_tp_pch_list
    <algorithm>
    <array>
    <atomic>
    <cmath>
    <cstdint>
    <cstring>
    <limits>
    <memory>
    <mutex>
    <optional>
    <string>
    <tuple>
    <utility>
    <vector>
    <musa_runtime.h>
    "Tensor.h"
    "Dispatcher.h"
    "tensorplay/ops/KernelSignatures.h"
    "MusaRuntime.h"
    "MusaAllocator.h"
  )
  target_precompile_headers(musa_runtime_obj PRIVATE ${_tp_pch_list})
  target_precompile_headers(musa_kernels_host_obj REUSE_FROM musa_runtime_obj)
  message(STATUS "Host C++ PCH: ENABLED")
else()
  message(STATUS "Host C++ PCH: DISABLED (set TP_MUSA_USE_PCH=ON to enable)")
endif()

# ---------------------------------------------------------------------------
# 7. Device Kernels (`.mu` compiled with `mcc` + ccache + Ninja JOB_POOL)
# ---------------------------------------------------------------------------
file(GLOB TP_MUSA_DEVICE_SOURCES CONFIGURE_DEPENDS "${TP_MUSA_KERNELS_DIR}/*.mu")
list(SORT TP_MUSA_DEVICE_SOURCES)
set(_device_objs "")
foreach(_mu_src IN LISTS TP_MUSA_DEVICE_SOURCES)
  tp_musa_compile_device(_mu_obj "${_mu_src}" ${_common_include_dirs})
  list(APPEND _device_objs "${_mu_obj}")
endforeach()
add_custom_target(musa_kernels_device DEPENDS ${_device_objs})

# ---------------------------------------------------------------------------
# 8. Final Shared Library: `_C_musa.so`
# ---------------------------------------------------------------------------
set(_rpath_dirs "${TP_MUSA_LIBRARY_DIR}" ${TP_LIBRARY_DIRS})
add_library(_C_musa SHARED
  $<TARGET_OBJECTS:musa_runtime_obj>
  $<TARGET_OBJECTS:musa_kernels_host_obj>
  ${_device_objs}
)
set_target_properties(_C_musa PROPERTIES
  PREFIX ""
  OUTPUT_NAME "_C_musa"
  SUFFIX ".so"
  BUILD_RPATH "${_rpath_dirs}"
  INSTALL_RPATH "\$ORIGIN;${_rpath_dirs}"
)
target_link_libraries(_C_musa PRIVATE "${TP_P10_LIBRARY}" ${TP_MUSA_LIBRARIES} pthread dl)
if(TP_MUSA_HOST_LINKER_FLAGS)
  target_link_options(_C_musa PRIVATE ${TP_MUSA_HOST_LINKER_FLAGS})
endif()
target_link_options(_C_musa PRIVATE "-Wl,--disable-new-dtags")
if(CMAKE_GENERATOR MATCHES "Ninja")
  set_property(TARGET _C_musa PROPERTY JOB_POOL_LINK tp_musa_link)
endif()

# Convenience incremental targets
add_custom_target(musa_runtime_only DEPENDS musa_runtime_obj)

# Install `_C_musa.so` into the Python package directory (consumed by scikit-build-core)
install(TARGETS _C_musa LIBRARY DESTINATION tensorplay_musa)
