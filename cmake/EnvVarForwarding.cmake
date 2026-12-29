# Forward selected environment variables into the CMake cache so `TP_MUSA_*`,
# `USE_*`, `BUILD_*`, and `CMAKE_*` knobs behave identically under both direct
# `cmake` invocations and `pip install` / `scikit-build-core`.

set(_TP_MUSA_ENV_PASSTHROUGH
  MUSA_HOME
  MUSA_PATH
  TP_MUSA_MCC
  TP_MUSA_ARCH
  TP_MUSA_ARCH_LIST
  TP_MUSA_MARCH_TYPE
  TP_MUSA_JOBS
  TP_MUSA_MB_PER_JOB
  TP_MUSA_USE_CCACHE
  TP_MUSA_USE_PCH
  TP_MUSA_UNITY_BUILD
  TP_MUSA_FAST_BUILD
  TP_MUSA_FAST_LINKER
  TP_MUSA_OFFLOAD_COMPRESS
  TP_MUSA_REQUIRE_SDK
  TP_MUSA_SKIP_NATIVE
  TP_MUSA_ENABLE_MUSIFY
  TP_MUSA_MAIN_DIR
  WERROR
)

foreach(_var IN LISTS _TP_MUSA_ENV_PASSTHROUGH)
  if(DEFINED ENV{${_var}} AND NOT "$ENV{${_var}}" STREQUAL "")
    set(_tp_apply_env FALSE)
    if(NOT DEFINED ${_var})
      set(_tp_apply_env TRUE)
    else()
      get_property(_tp_help CACHE ${_var} PROPERTY HELPSTRING)
      if("${_tp_help}" STREQUAL "Forwarded from ENV{${_var}}")
        set(_tp_apply_env TRUE)
      endif()
    endif()
    if(_tp_apply_env)
      set(${_var} "$ENV{${_var}}" CACHE STRING "Forwarded from ENV{${_var}}" FORCE)
    endif()
  endif()
endforeach()

function(_tp_musa_envfwd_apply _name _value)
  set(_tp_apply_env FALSE)
  if(NOT DEFINED ${_name})
    set(_tp_apply_env TRUE)
  else()
    get_property(_tp_help CACHE ${_name} PROPERTY HELPSTRING)
    if("${_tp_help}" STREQUAL "From environment")
      set(_tp_apply_env TRUE)
    endif()
  endif()
  if(_tp_apply_env)
    set(${_name} "${_value}" CACHE STRING "From environment" FORCE)
  endif()
endfunction()

set(_tp_musa_envfwd_script [==[
import os, re, sys

select = re.compile(r"^(BUILD_|USE_|CMAKE_)")
exclude = {"CMAKE_BUILD_PARALLEL_LEVEL"}

def q(s):
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$")

lines = []
for name, value in sorted(os.environ.items()):
    if select.search(name) and name not in exclude:
        lines.append('_tp_musa_envfwd_apply("%s" "%s")' % (q(name), q(value)))
sys.stdout.write("\n".join(lines))
]==])

execute_process(
  COMMAND "${Python_EXECUTABLE}" -c "${_tp_musa_envfwd_script}"
  OUTPUT_VARIABLE _tp_musa_envfwd_code
  RESULT_VARIABLE _tp_musa_envfwd_rc
)
if(NOT _tp_musa_envfwd_rc EQUAL 0)
  message(FATAL_ERROR
    "EnvVarForwarding: failed to inspect environment via Python (exit ${_tp_musa_envfwd_rc}).")
endif()
cmake_language(EVAL CODE "${_tp_musa_envfwd_code}")
