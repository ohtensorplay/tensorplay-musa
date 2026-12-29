#!/usr/bin/env bash
# Environment setup for Moore Threads MTT S4000 (mp_22) / S5000 (mp_31) dev hosts.
# Source before building: `source tools/musa_env.sh`

export MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
if [ -d "${MUSA_HOME}/bin" ]; then
    case ":$PATH:" in
        *":${MUSA_HOME}/bin:"*) ;;
        *) export PATH="${MUSA_HOME}/bin:$PATH" ;;
    esac
fi
if [ -d "${MUSA_HOME}/lib" ]; then
    export LD_LIBRARY_PATH="${MUSA_HOME}/lib:${LD_LIBRARY_PATH:-}"
fi

# Centralized cache roots (override TP_MUSA_CACHE_ROOT on remote pods with /workspace)
_TP_CACHE_ROOT="${TP_MUSA_CACHE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/tensorplay-musa}"
export CCACHE_DIR="${CCACHE_DIR:-${_TP_CACHE_ROOT}/ccache}"
export CCACHE_COMPILERCHECK="${CCACHE_COMPILERCHECK:-content}"
export CCACHE_SLOPPINESS="${CCACHE_SLOPPINESS:-pch_defines,time_macros,include_file_mtime}"
export CCACHE_COMPRESS="${CCACHE_COMPRESS:-1}"
export CCACHE_COMPRESSLEVEL="${CCACHE_COMPRESSLEVEL:-1}"
export CCACHE_NOHASHDIR="${CCACHE_NOHASHDIR:-1}"
export TENSORPLAY_EXTENSIONS_DIR="${TENSORPLAY_EXTENSIONS_DIR:-${_TP_CACHE_ROOT}/tp_ext}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${_TP_CACHE_ROOT}/triton}"

# Parallelism & build defaults
export MAX_JOBS="${MAX_JOBS:-$(nproc 2>/dev/null || echo 16)}"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-$MAX_JOBS}"
export CMAKE_GENERATOR="${CMAKE_GENERATOR:-Ninja}"

# Compiler-aware PCH: ON for Clang (lazy AST), OFF for GCC (monolithic .gch)
if [ -z "${TP_MUSA_USE_PCH+x}" ]; then
    case "${CXX:-g++}" in
        *clang*) export TP_MUSA_USE_PCH=ON ;;
        *) export TP_MUSA_USE_PCH=OFF ;;
    esac
fi

# Default single dev arch (override with TP_MUSA_ARCH_LIST="22;31" for release fatbins)
export TP_MUSA_ARCH_LIST="${TP_MUSA_ARCH_LIST:-31}"
export TP_MUSA_FAST_LINKER="${TP_MUSA_FAST_LINKER:-ON}"
export TP_MUSA_USE_CCACHE="${TP_MUSA_USE_CCACHE:-ON}"

mkdir -p "$CCACHE_DIR" "$TENSORPLAY_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" 2>/dev/null || true
unset _TP_CACHE_ROOT
