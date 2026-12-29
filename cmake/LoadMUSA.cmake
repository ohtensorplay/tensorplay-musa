# Locate the Moore Threads MUSA SDK, resolve target offload architectures
# (mp_22 S4000 / mp_31 S5000 / mp_32 PH1S), probe ccache compatibility with
# `mcc` (falling back to content-hash wrapper if needed), probe
# `--offload-compress`, and configure memory/cgroup-aware Ninja JOB_POOLS.
#
# Sets:
#   TP_MUSA_FOUND               TRUE when a usable MUSA SDK is present
#   TP_MUSA_HOME                MUSA SDK installation root
#   TP_MUSA_MCC                 MUSA device compiler driver (mcc)
#   TP_MUSA_INCLUDE_DIRS        SDK include directories
#   TP_MUSA_LIBRARY_DIR         SDK library directory (lib or lib64)
#   TP_MUSA_LIBRARIES           MUSA runtime, math, DNN, and MCCL libraries
#   TP_MUSA_ARCH_LIST           resolved arch numbers (e.g. "31" or "22;31")
#   TP_MUSA_ARCH_FLAGS          --offload-arch=mp_XX flag list
#   TP_MUSA_MARCH_TYPE          integer arch level for host code (e.g. 310, 220)
#   TP_MUSA_HAS_OFFLOAD_COMPRESS TRUE when mcc supports --offload-compress
#   TP_MUSA_DEVICE_LAUNCHER     compiler cache launcher for mcc (ccache or fallback)
#   TP_MUSA_JOBS                max concurrent mcc compiles in Ninja tp_musa_device pool

set(TP_MUSA_FOUND FALSE)
set(TP_MUSA_HAS_OFFLOAD_COMPRESS FALSE)
set(TP_MUSA_DEVICE_LAUNCHER "")

# ---------------------------------------------------------------------------
# 1. Discover MUSA SDK root
# ---------------------------------------------------------------------------
set(_tp_musa_candidates "")
foreach(_env_var IN ITEMS MUSA_HOME MUSA_PATH)
  if(DEFINED ${_env_var} AND NOT "${${_env_var}}" STREQUAL "")
    list(APPEND _tp_musa_candidates "${${_env_var}}")
  elseif(DEFINED ENV{${_env_var}} AND NOT "$ENV{${_env_var}}" STREQUAL "")
    list(APPEND _tp_musa_candidates "$ENV{${_env_var}}")
  endif()
endforeach()
list(APPEND _tp_musa_candidates "/usr/local/musa")

set(_tp_musa_home "")
foreach(_cand IN LISTS _tp_musa_candidates)
  file(TO_CMAKE_PATH "${_cand}" _cand_clean)
  if(EXISTS "${_cand_clean}/include/musa_runtime.h")
    set(_tp_musa_home "${_cand_clean}")
    break()
  endif()
endforeach()

if(NOT _tp_musa_home)
  message(STATUS "MUSA SDK not found (checked ${_tp_musa_candidates}); hardware MUSA build unavailable.")
  return()
endif()

set(TP_MUSA_HOME "${_tp_musa_home}" CACHE PATH "Moore Threads MUSA SDK root" FORCE)

# Locate mcc compiler driver
set(_tp_mcc "")
if(DEFINED TP_MUSA_MCC AND NOT "${TP_MUSA_MCC}" STREQUAL "")
  set(_tp_mcc "${TP_MUSA_MCC}")
elseif(EXISTS "${TP_MUSA_HOME}/bin/mcc")
  set(_tp_mcc "${TP_MUSA_HOME}/bin/mcc")
else()
  find_program(_tp_mcc mcc HINTS "${TP_MUSA_HOME}/bin")
endif()

if(NOT _tp_mcc OR NOT EXISTS "${_tp_mcc}")
  message(STATUS "MUSA device compiler `mcc` not found under ${TP_MUSA_HOME}/bin.")
  return()
endif()
set(TP_MUSA_MCC "${_tp_mcc}" CACHE FILEPATH "MUSA device compiler driver" FORCE)

# ---------------------------------------------------------------------------
# 2. Target Architecture Pruning (mp_22 S4000 / mp_31 S5000 / mp_32 PH1S)
#    Never default to empty "all 5 arches" in dev! Drop legacy desktop mp_10/mp_21.
# ---------------------------------------------------------------------------
set(_tp_valid_arches "22" "31" "32")
set(_tp_arch_raw "")
if(DEFINED TP_MUSA_ARCH_LIST AND NOT "${TP_MUSA_ARCH_LIST}" STREQUAL "")
  set(_tp_arch_raw "${TP_MUSA_ARCH_LIST}")
elseif(DEFINED TP_MUSA_ARCH AND NOT "${TP_MUSA_ARCH}" STREQUAL "")
  set(_tp_arch_raw "${TP_MUSA_ARCH}")
else()
  # Attempt live MTT GPU probe via mthreads-gmi
  find_program(_tp_mthreads_gmi mthreads-gmi HINTS "${TP_MUSA_HOME}/bin" "/usr/bin")
  if(_tp_mthreads_gmi)
    execute_process(
      COMMAND "${_tp_mthreads_gmi}" -L
      RESULT_VARIABLE _gmi_rc
      OUTPUT_VARIABLE _gmi_out
      ERROR_QUIET
      OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(_gmi_rc EQUAL 0 AND NOT "${_gmi_out}" STREQUAL "")
      if(_gmi_out MATCHES "S5000|PH1|MP31|mp_31")
        set(_tp_arch_raw "31")
      elseif(_gmi_out MATCHES "S4000|S3000|MP22|mp_22")
        set(_tp_arch_raw "22")
      endif()
    endif()
  endif()
  if(NOT _tp_arch_raw)
    message(STATUS "No live MTT GPU detected at configure time; defaulting TP_MUSA_ARCH_LIST to 31 (S5000 mp_31).")
    set(_tp_arch_raw "31")
  endif()
endif()

string(REPLACE "," ";" _tp_arch_tokens "${_tp_arch_raw}")
string(REPLACE " " ";" _tp_arch_tokens "${_tp_arch_tokens}")
set(_tp_arch_clean "")
foreach(_tok IN LISTS _tp_arch_tokens)
  string(STRIP "${_tok}" _tok)
  if("${_tok}" STREQUAL "")
    continue()
  endif()
  string(REGEX REPLACE "^mp_" "" _num "${_tok}")
  list(FIND _tp_valid_arches "${_num}" _idx)
  if(_idx EQUAL -1)
    message(FATAL_ERROR
      "Unsupported MUSA architecture '${_tok}'. Next-gen tensorplay-musa targets: mp_22 (S4000), mp_31 (S5000), mp_32 (PH1S).")
  endif()
  list(APPEND _tp_arch_clean "${_num}")
endforeach()
list(REMOVE_DUPLICATES _tp_arch_clean)
list(SORT _tp_arch_clean)

set(TP_MUSA_ARCH_LIST "${_tp_arch_clean}" CACHE STRING "MUSA offload architectures (e.g. 31 or 22;31)" FORCE)
set(_tp_arch_flags "")
set(_tp_max_arch 0)
foreach(_num IN LISTS TP_MUSA_ARCH_LIST)
  list(APPEND _tp_arch_flags "--offload-arch=mp_${_num}")
  if(_num GREATER _tp_max_arch)
    set(_tp_max_arch ${_num})
  endif()
endforeach()
set(TP_MUSA_ARCH_FLAGS "${_tp_arch_flags}" CACHE INTERNAL "mcc --offload-arch flags" FORCE)

if(NOT DEFINED TP_MUSA_MARCH_TYPE OR "${TP_MUSA_MARCH_TYPE}" STREQUAL "")
  math(EXPR _tp_march_val "${_tp_max_arch} * 10")
  set(TP_MUSA_MARCH_TYPE "${_tp_march_val}" CACHE STRING "MUSA MARCH_TYPE macro value" FORCE)
endif()

# ---------------------------------------------------------------------------
# 3. Resolve Include & Library Paths
# ---------------------------------------------------------------------------
set(TP_MUSA_INCLUDE_DIRS "${TP_MUSA_HOME}/include" CACHE INTERNAL "MUSA SDK include dirs" FORCE)

if(EXISTS "${TP_MUSA_HOME}/lib/libmusart.so")
  set(TP_MUSA_LIBRARY_DIR "${TP_MUSA_HOME}/lib" CACHE INTERNAL "MUSA SDK library dir" FORCE)
elseif(EXISTS "${TP_MUSA_HOME}/lib64/libmusart.so")
  set(TP_MUSA_LIBRARY_DIR "${TP_MUSA_HOME}/lib64" CACHE INTERNAL "MUSA SDK library dir" FORCE)
else()
  message(STATUS "libmusart.so not found under ${TP_MUSA_HOME}/lib or lib64.")
  return()
endif()

set(_tp_musa_libs "")
foreach(_lib IN ITEMS musart musa mublas mublasLt mufft mudnn mudnncxx musolver musparse murand mccl)
  find_library(TP_MUSA_LIB_${_lib}
    NAMES ${_lib}
    PATHS "${TP_MUSA_LIBRARY_DIR}" "${TP_MUSA_LIBRARY_DIR}/stubs"
    NO_DEFAULT_PATH)
  if(NOT TP_MUSA_LIB_${_lib})
    find_library(TP_MUSA_LIB_${_lib}
      NAMES ${_lib}
      HINTS "${TP_MUSA_LIBRARY_DIR}" "/usr/lib/x86_64-linux-gnu" "/usr/local/musa/lib")
  endif()
  if(TP_MUSA_LIB_${_lib})
    list(APPEND _tp_musa_libs "${TP_MUSA_LIB_${_lib}}")
  else()
    message(WARNING "Optional/expected MUSA library missing: lib${_lib}.so")
  endif()
endforeach()
set(TP_MUSA_LIBRARIES "${_tp_musa_libs}" CACHE INTERNAL "MUSA SDK libraries" FORCE)

# ---------------------------------------------------------------------------
# 4. Probe `--offload-compress` (3-4x smaller device fatbin with 0 runtime cost)
# ---------------------------------------------------------------------------
option(TP_MUSA_OFFLOAD_COMPRESS "Compress bundled MUSA device fatbins when supported by mcc" ON)
if(TP_MUSA_OFFLOAD_COMPRESS)
  set(_probe_src "${CMAKE_BINARY_DIR}/tp_musa_compress_probe.mu")
  set(_probe_obj "${CMAKE_BINARY_DIR}/tp_musa_compress_probe.o")
  file(WRITE "${_probe_src}" "__global__ void _tp_musa_compress_probe() {}\n")
  list(GET TP_MUSA_ARCH_FLAGS 0 _first_arch_flag)
  execute_process(
    COMMAND "${TP_MUSA_MCC}" ${_first_arch_flag} --offload-compress -fPIC
            -c "${_probe_src}" -o "${_probe_obj}"
    RESULT_VARIABLE _comp_rc
    OUTPUT_QUIET ERROR_QUIET)
  file(REMOVE "${_probe_src}" "${_probe_obj}")
  if(_comp_rc EQUAL 0)
    set(TP_MUSA_HAS_OFFLOAD_COMPRESS TRUE)
  endif()
endif()

# ---------------------------------------------------------------------------
# 5. Probe `ccache` + `mcc` Direct-Mode + Depfile Preservation (Fallback to Wrapper)
# ---------------------------------------------------------------------------
option(TP_MUSA_USE_CCACHE "Cache host C++ and MUSA mcc compilations with ccache" ON)
if(TP_MUSA_USE_CCACHE)
  find_program(TP_MUSA_CCACHE_EXE ccache)
  if(TP_MUSA_CCACHE_EXE)
    set(_probe_cc_src "${CMAKE_BINARY_DIR}/tp_musa_ccache_probe.mu")
    set(_probe_cc_obj "${CMAKE_BINARY_DIR}/tp_musa_ccache_probe.o")
    set(_probe_cc_dep "${CMAKE_BINARY_DIR}/tp_musa_ccache_probe.o.d")
    set(_probe_cc_dir "${CMAKE_BINARY_DIR}/.ccache_mcc_probe")
    file(WRITE "${_probe_cc_src}" "#include <stdint.h>\n__global__ void _tp_cc_probe(int32_t* x) { if (x) x[0] = 1; }\n")
    list(GET TP_MUSA_ARCH_FLAGS 0 _first_arch_flag)
    file(REMOVE_RECURSE "${_probe_cc_dir}")
    file(MAKE_DIRECTORY "${_probe_cc_dir}")
    # Compile twice: first populates cache, second verifies hit + depfile preservation.
    execute_process(
      COMMAND ${CMAKE_COMMAND} -E env
              CCACHE_DIR=${_probe_cc_dir}
              CCACHE_COMPILERCHECK=content
              CCACHE_NOHASHDIR=1
              CCACHE_SLOPPINESS=pch_defines,time_macros,include_file_mtime
              "${TP_MUSA_CCACHE_EXE}" "${TP_MUSA_MCC}"
              ${_first_arch_flag} -fPIC -MMD -MF "${_probe_cc_dep}" -MT "${_probe_cc_obj}"
              -c "${_probe_cc_src}" -o "${_probe_cc_obj}"
      RESULT_VARIABLE _cc1_rc OUTPUT_QUIET ERROR_QUIET)
    file(REMOVE "${_probe_cc_obj}" "${_probe_cc_dep}")
    set(_cc2_rc 1)
    if(_cc1_rc EQUAL 0)
      execute_process(
        COMMAND ${CMAKE_COMMAND} -E env
                CCACHE_DIR=${_probe_cc_dir}
                CCACHE_COMPILERCHECK=content
                CCACHE_NOHASHDIR=1
                CCACHE_SLOPPINESS=pch_defines,time_macros,include_file_mtime
                "${TP_MUSA_CCACHE_EXE}" "${TP_MUSA_MCC}"
                ${_first_arch_flag} -fPIC -MMD -MF "${_probe_cc_dep}" -MT "${_probe_cc_obj}"
                -c "${_probe_cc_src}" -o "${_probe_cc_obj}"
        RESULT_VARIABLE _cc2_rc OUTPUT_QUIET ERROR_QUIET)
    endif()
    set(_cc_hits_ok FALSE)
    if(_cc2_rc EQUAL 0 AND EXISTS "${_probe_cc_dep}")
      file(SIZE "${_probe_cc_dep}" _dep_sz)
      execute_process(
        COMMAND ${CMAKE_COMMAND} -E env CCACHE_DIR=${_probe_cc_dir} "${TP_MUSA_CCACHE_EXE}" --print-stats
        OUTPUT_VARIABLE _cc_stats ERROR_QUIET)
      if(_dep_sz GREATER 0 AND _cc_stats MATCHES "direct_cache_hit[ \t]+[1-9]")
        set(_cc_hits_ok TRUE)
      endif()
    endif()
    file(REMOVE "${_probe_cc_src}" "${_probe_cc_obj}" "${_probe_cc_dep}")
    file(REMOVE_RECURSE "${_probe_cc_dir}")
    if(_cc_hits_ok)
      set(TP_MUSA_DEVICE_LAUNCHER
          "${CMAKE_COMMAND};-E;env;CCACHE_COMPILERCHECK=content;CCACHE_NOHASHDIR=1;CCACHE_SLOPPINESS=pch_defines,time_macros,include_file_mtime;${TP_MUSA_CCACHE_EXE}"
          CACHE INTERNAL "Verified ccache launcher for mcc" FORCE)
      message(STATUS "MUSA mcc cache: ccache direct mode VERIFIED (depfiles preserved)")
    else()
      if(DEFINED ENV{TP_MUSA_OBJ_CACHE_DIR} AND NOT "$ENV{TP_MUSA_OBJ_CACHE_DIR}" STREQUAL "")
        set(_default_obj_cache "$ENV{TP_MUSA_OBJ_CACHE_DIR}")
      else()
        set(_default_obj_cache "${CMAKE_BINARY_DIR}/musa_obj_cache")
      endif()
      set(TP_MUSA_OBJ_CACHE_DIR "${_default_obj_cache}" CACHE PATH "Fallback mcc object cache dir")
      set(_wrapper "${CMAKE_BINARY_DIR}/bin/musa_obj_cache.sh")
      file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/bin" "${TP_MUSA_OBJ_CACHE_DIR}")
      configure_file("${CMAKE_CURRENT_LIST_DIR}/musa_obj_cache.sh.in" "${_wrapper}" @ONLY)
      execute_process(COMMAND chmod 755 "${_wrapper}")
      set(TP_MUSA_DEVICE_LAUNCHER "${_wrapper}" CACHE INTERNAL "Content-hash fallback cache wrapper for mcc" FORCE)
      message(STATUS "MUSA mcc cache: ccache direct probe failed; using content-hash wrapper (${_wrapper}, cache=${TP_MUSA_OBJ_CACHE_DIR})")
    endif()
  endif()
endif()

# ---------------------------------------------------------------------------
# 6. Memory-, Slurm-, and Cgroup-Aware Ninja JOB_POOLS (`tp_musa_device`)
# ---------------------------------------------------------------------------
if(NOT DEFINED TP_MUSA_MB_PER_JOB OR "${TP_MUSA_MB_PER_JOB}" STREQUAL "")
  set(TP_MUSA_MB_PER_JOB 3072 CACHE STRING "Estimated RAM (MiB) per concurrent mcc compile")
endif()
if(NOT DEFINED TP_MUSA_JOBS OR "${TP_MUSA_JOBS}" STREQUAL "")
  cmake_host_system_information(RESULT _mem_mb QUERY TOTAL_PHYSICAL_MEMORY)
  cmake_host_system_information(RESULT _nproc QUERY NUMBER_OF_LOGICAL_CORES)

  if(DEFINED ENV{SLURM_MEM_PER_NODE} AND "$ENV{SLURM_MEM_PER_NODE}" MATCHES "^[0-9]+$")
    if(_mem_mb LESS_EQUAL 0 OR "$ENV{SLURM_MEM_PER_NODE}" LESS _mem_mb)
      set(_mem_mb "$ENV{SLURM_MEM_PER_NODE}")
    endif()
  endif()
  if(EXISTS "/sys/fs/cgroup/memory.max")
    file(READ "/sys/fs/cgroup/memory.max" _cg_mem)
    string(STRIP "${_cg_mem}" _cg_mem)
    if(_cg_mem MATCHES "^[0-9]+$")
      math(EXPR _cg_mb "${_cg_mem} / 1048576")
      if(_cg_mb GREATER 0 AND _cg_mb LESS _mem_mb)
        set(_mem_mb "${_cg_mb}")
      endif()
    endif()
  elseif(EXISTS "/sys/fs/cgroup/memory/memory.limit_in_bytes")
    file(READ "/sys/fs/cgroup/memory/memory.limit_in_bytes" _cg_mem)
    string(STRIP "${_cg_mem}" _cg_mem)
    if(_cg_mem MATCHES "^[0-9]+$" AND _cg_mem LESS 9000000000000000000)
      math(EXPR _cg_mb "${_cg_mem} / 1048576")
      if(_cg_mb GREATER 0 AND _cg_mb LESS _mem_mb)
        set(_mem_mb "${_cg_mb}")
      endif()
    endif()
  endif()

  if(DEFINED ENV{SLURM_CPUS_PER_TASK} AND "$ENV{SLURM_CPUS_PER_TASK}" MATCHES "^[0-9]+$")
    if(_nproc LESS_EQUAL 0 OR "$ENV{SLURM_CPUS_PER_TASK}" LESS _nproc)
      set(_nproc "$ENV{SLURM_CPUS_PER_TASK}")
    endif()
  endif()
  set(_cg_cpus 0)
  if(EXISTS "/sys/fs/cgroup/cpu.max")
    file(READ "/sys/fs/cgroup/cpu.max" _cg_cpu)
    string(STRIP "${_cg_cpu}" _cg_cpu)
    if(_cg_cpu MATCHES "^([0-9]+)[ \t]+([0-9]+)$")
      math(EXPR _cg_cpus "(${CMAKE_MATCH_1} + ${CMAKE_MATCH_2} - 1) / ${CMAKE_MATCH_2}")
    endif()
  elseif(EXISTS "/sys/fs/cgroup/cpu/cpu.cfs_quota_us" AND
         EXISTS "/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    file(READ "/sys/fs/cgroup/cpu/cpu.cfs_quota_us" _q)
    file(READ "/sys/fs/cgroup/cpu/cpu.cfs_period_us" _p)
    string(STRIP "${_q}" _q)
    string(STRIP "${_p}" _p)
    if(_q MATCHES "^[0-9]+$" AND _p MATCHES "^[0-9]+$" AND _q GREATER 0 AND _p GREATER 0)
      math(EXPR _cg_cpus "(${_q} + ${_p} - 1) / ${_p}")
    endif()
  endif()
  if(_cg_cpus GREATER 0 AND (_nproc LESS_EQUAL 0 OR _cg_cpus LESS _nproc))
    set(_nproc "${_cg_cpus}")
  endif()

  math(EXPR _jobs "${_mem_mb} / ${TP_MUSA_MB_PER_JOB}")
  if(_nproc GREATER 0 AND _jobs GREATER _nproc)
    set(_jobs "${_nproc}")
  endif()
  if(_jobs LESS 1)
    set(_jobs 1)
  elseif(_jobs GREATER 32)
    set(_jobs 32)
  endif()
  set(TP_MUSA_JOBS "${_jobs}" CACHE STRING "Max concurrent mcc compiles in Ninja tp_musa_device pool" FORCE)
endif()

if(CMAKE_GENERATOR MATCHES "Ninja")
  set_property(GLOBAL APPEND PROPERTY JOB_POOLS "tp_musa_device=${TP_MUSA_JOBS}")
  message(STATUS "MUSA Ninja device pool: tp_musa_device=${TP_MUSA_JOBS}")
endif()

# ---------------------------------------------------------------------------
# 7. Helper: Compile one `.mu` device TU with depfile + Ninja job pool + cache
# ---------------------------------------------------------------------------
# Device `.mu` kernels ALWAYS compile with `-O3 -DNDEBUG` even when
# `TP_MUSA_FAST_BUILD=ON` compiles host C++ glue at `-O1`.
set(TP_MUSA_DEVICE_COMPILE_FLAGS
  -std=c++20
  -O3
  -DNDEBUG
  -fPIC
  -g0
  -DTP_MUSA=1
  -DMARCH_TYPE=${TP_MUSA_MARCH_TYPE}
  ${TP_MUSA_ARCH_FLAGS}
)
if(TP_MUSA_HAS_OFFLOAD_COMPRESS)
  list(APPEND TP_MUSA_DEVICE_COMPILE_FLAGS --offload-compress)
endif()

function(tp_musa_compile_device out_obj src)
  cmake_policy(PUSH)
  if(POLICY CMP0116)
    cmake_policy(SET CMP0116 NEW)
  endif()
  set(_includes "")
  foreach(_dir IN LISTS ARGN)
    list(APPEND _includes "-I${_dir}")
  endforeach()
  if(IS_ABSOLUTE "${src}")
    set(_src_abs "${src}")
    file(RELATIVE_PATH _rel "${CMAKE_CURRENT_SOURCE_DIR}" "${src}")
    if(_rel MATCHES "^\\.\\.")
      get_filename_component(_rel "${src}" NAME)
    endif()
  else()
    set(_src_abs "${CMAKE_CURRENT_SOURCE_DIR}/${src}")
    set(_rel "${src}")
  endif()
  string(REPLACE "/" "_" _safe_name "${_rel}")
  set(_obj_dir "${CMAKE_CURRENT_BINARY_DIR}/musa_device_objects")
  set(_obj "${_obj_dir}/${_safe_name}.o")
  file(RELATIVE_PATH _obj_rel "${CMAKE_BINARY_DIR}" "${_obj}")

  if(TP_MUSA_DEVICE_LAUNCHER)
    set(_cmd ${TP_MUSA_DEVICE_LAUNCHER} "${TP_MUSA_MCC}")
  else()
    set(_cmd "${TP_MUSA_MCC}")
  endif()

  add_custom_command(
    OUTPUT "${_obj}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${_obj_dir}"
    COMMAND ${_cmd} ${TP_MUSA_DEVICE_COMPILE_FLAGS} ${_includes}
            -MMD -MF "${_obj}.d" -MT "${_obj_rel}"
            -c "${_src_abs}" -o "${_obj}"
    DEPENDS "${_src_abs}"
    DEPFILE "${_obj}.d"
    JOB_POOL tp_musa_device
    VERBATIM
    COMMENT "mcc ${_rel}")
  cmake_policy(POP)
  set(${out_obj} "${_obj}" PARENT_SCOPE)
endfunction()

set(TP_MUSA_FOUND TRUE)
message(STATUS "MUSA SDK ready: home=${TP_MUSA_HOME}, mcc=${TP_MUSA_MCC}, arches=${TP_MUSA_ARCH_LIST}, march=${TP_MUSA_MARCH_TYPE}, compress=${TP_MUSA_HAS_OFFLOAD_COMPRESS}")
