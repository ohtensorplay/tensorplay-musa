# Helpers for compiling incrementally musify-staged CUDA -> MUSA sources.
#
# Follows the same native-first staging pattern as tensorplay-main/cmake/HipifyStage.cmake:
# if a hand-tuned native MUSA file exists under `TP_MUSA_NATIVE_OVERRIDE_DIR`
# (e.g. tensorplay_musa/kernels/), it cleanly supersedes the musified copy.
#
# Path translation rules (identical to tools/musify/musify.py):
#   - directory component: cuda/CUDA -> musa/MUSA
#   - file stem:           cuda/CUDA -> musa/MUSA
#   - extension:           .cu -> .mu, .cuh -> .muh

function(tp_musify_path out_var path)
  cmake_path(GET path PARENT_PATH _dir)
  cmake_path(GET path STEM _stem)
  cmake_path(GET path EXTENSION _ext)

  string(REPLACE "cuda" "musa" _dir "${_dir}")
  string(REPLACE "CUDA" "MUSA" _dir "${_dir}")
  string(REPLACE "cuda" "musa" _stem "${_stem}")
  string(REPLACE "CUDA" "MUSA" _stem "${_stem}")

  if(_ext STREQUAL ".cu")
    set(_ext ".mu")
  elseif(_ext STREQUAL ".cuh")
    set(_ext ".muh")
  endif()

  if(_dir STREQUAL "")
    set(${out_var} "${_stem}${_ext}" PARENT_SCOPE)
  else()
    set(${out_var} "${_dir}/${_stem}${_ext}" PARENT_SCOPE)
  endif()
endfunction()

function(tp_map_musa_sources out_var)
  set(_mapped "")
  foreach(_src IN LISTS ARGN)
    if(IS_ABSOLUTE "${_src}")
      list(APPEND _mapped "${_src}")
      continue()
    endif()
    tp_musify_path(_musa_rel "${_src}")
    get_filename_component(_musa_base "${_musa_rel}" NAME)

    # 1. Native hand-tuned override takes top priority
    if(DEFINED TP_MUSA_NATIVE_OVERRIDE_DIR AND
       EXISTS "${TP_MUSA_NATIVE_OVERRIDE_DIR}/${_musa_base}")
      list(APPEND _mapped "${TP_MUSA_NATIVE_OVERRIDE_DIR}/${_musa_base}")
    # 2. Musify-staged translated file
    elseif(DEFINED TP_MUSA_STAGING_DIR AND
           EXISTS "${TP_MUSA_STAGING_DIR}/${_musa_rel}")
      list(APPEND _mapped "${TP_MUSA_STAGING_DIR}/${_musa_rel}")
    elseif(DEFINED TP_MUSA_STAGING_DIR AND
           EXISTS "${TP_MUSA_STAGING_DIR}/${_src}")
      list(APPEND _mapped "${TP_MUSA_STAGING_DIR}/${_src}")
    # 3. Direct source tree fallback
    else()
      list(APPEND _mapped "${CMAKE_CURRENT_SOURCE_DIR}/${_src}")
    endif()
  endforeach()
  set(${out_var} "${_mapped}" PARENT_SCOPE)
endfunction()
