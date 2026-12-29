# Fast ELF linker auto-detection on Linux:
#   mold  >  ld.lld (--threads=32)  >  ld.gold (--threads)  >  default ld.bfd
#
# Note: LLD 20 rejects `--threads=0`, so we explicitly cap threads at 32
# (matching tensorplay-npu v0.2.0 empirical findings).
#
# Exports:
#   TP_MUSA_HOST_LINKER_FLAGS  list of link flags for host C++ shared libs/tests
#   TP_MUSA_SELECTED_LINKER    human-readable summary string

include(CheckLinkerFlag)

set(TP_MUSA_HOST_LINKER_FLAGS "" CACHE INTERNAL "Fast linker flags for host C++ links")
set(TP_MUSA_SELECTED_LINKER "default (ld.bfd)" CACHE INTERNAL "Selected fast linker")

if(NOT DEFINED TP_MUSA_FAST_LINKER)
  set(TP_MUSA_FAST_LINKER ON)
endif()
option(TP_MUSA_FAST_LINKER "Use fast ELF linker (mold/lld/gold) when available" ${TP_MUSA_FAST_LINKER})

if(TP_MUSA_FAST_LINKER AND UNIX AND NOT APPLE)
  set(_tp_lld_hints
    "/usr/local/llvm-install/bin"
    "/usr/lib/llvm-20/bin"
    "/usr/lib/llvm-19/bin"
    "/usr/lib/llvm-18/bin")
  if(DEFINED TP_MUSA_HOME AND EXISTS "${TP_MUSA_HOME}/bin")
    list(PREPEND _tp_lld_hints "${TP_MUSA_HOME}/bin")
  endif()

  find_program(TP_MUSA_MOLD_EXE mold)
  find_program(TP_MUSA_LLD_EXE ld.lld HINTS ${_tp_lld_hints})
  find_program(TP_MUSA_GOLD_EXE ld.gold)

  set(_tp_flags "")
  set(_tp_label "")

  if(TP_MUSA_MOLD_EXE)
    get_filename_component(_mold_dir "${TP_MUSA_MOLD_EXE}" DIRECTORY)
    check_linker_flag(CXX "-B${_mold_dir};-fuse-ld=mold" TP_MUSA_HAVE_MOLD)
    if(TP_MUSA_HAVE_MOLD)
      set(_tp_flags "-B${_mold_dir}" "-fuse-ld=mold")
      set(_tp_label "mold (${TP_MUSA_MOLD_EXE})")
    endif()
  endif()

  if(NOT _tp_flags AND TP_MUSA_LLD_EXE)
    get_filename_component(_lld_dir "${TP_MUSA_LLD_EXE}" DIRECTORY)
    check_linker_flag(CXX "-B${_lld_dir};-fuse-ld=lld;-Wl,--threads=32" TP_MUSA_HAVE_LLD_T32)
    if(TP_MUSA_HAVE_LLD_T32)
      set(_tp_flags "-B${_lld_dir}" "-fuse-ld=lld" "-Wl,--threads=32")
      set(_tp_label "ld.lld (${TP_MUSA_LLD_EXE}, --threads=32)")
    else()
      check_linker_flag(CXX "-B${_lld_dir};-fuse-ld=lld" TP_MUSA_HAVE_LLD)
      if(TP_MUSA_HAVE_LLD)
        set(_tp_flags "-B${_lld_dir}" "-fuse-ld=lld")
        set(_tp_label "ld.lld (${TP_MUSA_LLD_EXE})")
      endif()
    endif()
  endif()

  if(NOT _tp_flags AND TP_MUSA_GOLD_EXE)
    check_linker_flag(CXX "-fuse-ld=gold;-Wl,--threads" TP_MUSA_HAVE_GOLD_T)
    if(TP_MUSA_HAVE_GOLD_T)
      set(_tp_flags "-fuse-ld=gold" "-Wl,--threads")
      set(_tp_label "ld.gold (${TP_MUSA_GOLD_EXE}, --threads)")
    else()
      check_linker_flag(CXX "-fuse-ld=gold" TP_MUSA_HAVE_GOLD)
      if(TP_MUSA_HAVE_GOLD)
        set(_tp_flags "-fuse-ld=gold")
        set(_tp_label "ld.gold (${TP_MUSA_GOLD_EXE})")
      endif()
    endif()
  endif()

  if(_tp_flags)
    set(TP_MUSA_HOST_LINKER_FLAGS "${_tp_flags}" CACHE INTERNAL "Fast linker flags for host C++ links" FORCE)
    set(TP_MUSA_SELECTED_LINKER "${_tp_label}" CACHE INTERNAL "Selected fast linker" FORCE)
  endif()
endif()

message(STATUS "MUSA host linker: ${TP_MUSA_SELECTED_LINKER}")
