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

# Centralized cache roots (override TP_MUSA_CACHE_ROOT on remote pods with persistent data volume)
_TP_CACHE_ROOT="${TP_MUSA_CACHE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/tensorplay-musa}"
export CCACHE_DIR="${CCACHE_DIR:-${_TP_CACHE_ROOT}/ccache}"
export CCACHE_COMPILERCHECK="${CCACHE_COMPILERCHECK:-content}"
export CCACHE_SLOPPINESS="${CCACHE_SLOPPINESS:-pch_defines,time_macros,include_file_mtime}"
export CCACHE_COMPRESS="${CCACHE_COMPRESS:-1}"
export CCACHE_COMPRESSLEVEL="${CCACHE_COMPRESSLEVEL:-1}"
export CCACHE_NOHASHDIR="${CCACHE_NOHASHDIR:-1}"
export TP_MUSA_OBJ_CACHE_DIR="${TP_MUSA_OBJ_CACHE_DIR:-${_TP_CACHE_ROOT}/mcc_obj}"
export TENSORPLAY_EXTENSIONS_DIR="${TENSORPLAY_EXTENSIONS_DIR:-${_TP_CACHE_ROOT}/tp_ext}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${_TP_CACHE_ROOT}/triton}"

# Cgroup v2/v1 CPU & memory-aware parallelism (prevents oversubscribing throttled containers)
_tp_detect_jobs() {
    local cpus
    cpus="$(nproc 2>/dev/null || echo 4)"
    if [ -r /sys/fs/cgroup/cpu.max ]; then
        local quota period
        read -r quota period < /sys/fs/cgroup/cpu.max || true
        if [[ "$quota" =~ ^[0-9]+$ ]] && [[ "$period" =~ ^[0-9]+$ ]] && [ "$period" -gt 0 ]; then
            local cg_cpus=$(( (quota + period - 1) / period ))
            [ "$cg_cpus" -lt 1 ] && cg_cpus=1
            [ "$cg_cpus" -lt "$cpus" ] && cpus="$cg_cpus"
        fi
    elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ] && [ -r /sys/fs/cgroup/cpu/cpu.cfs_period_us ]; then
        local quota period
        quota="$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null || echo -1)"
        period="$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us 2>/dev/null || echo 100000)"
        if [[ "$quota" =~ ^[0-9]+$ ]] && [[ "$period" =~ ^[0-9]+$ ]] && [ "$quota" -gt 0 ] && [ "$period" -gt 0 ]; then
            local cg_cpus=$(( (quota + period - 1) / period ))
            [ "$cg_cpus" -lt 1 ] && cg_cpus=1
            [ "$cg_cpus" -lt "$cpus" ] && cpus="$cg_cpus"
        fi
    fi
    if [ -r /sys/fs/cgroup/memory.max ]; then
        local mem_max
        mem_max="$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo max)"
        if [[ "$mem_max" =~ ^[0-9]+$ ]]; then
            local mem_jobs=$(( mem_max / 1073741824 ))
            [ "$mem_jobs" -lt 1 ] && mem_jobs=1
            [ "$mem_jobs" -lt "$cpus" ] && cpus="$mem_jobs"
        fi
    fi
    echo "$cpus"
}

export MAX_JOBS="${MAX_JOBS:-$(_tp_detect_jobs)}"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-$MAX_JOBS}"
export CMAKE_GENERATOR="${CMAKE_GENERATOR:-Ninja}"
unset -f _tp_detect_jobs

# Compiler-aware PCH: ON for Clang (lazy AST), OFF for GCC (monolithic .gch)
if [ -z "${TP_MUSA_USE_PCH+x}" ]; then
    case "${CXX:-g++}" in
        *clang*) export TP_MUSA_USE_PCH=ON ;;
        *) export TP_MUSA_USE_PCH=OFF ;;
    esac
fi

# Default single dev arch (override with TP_MUSA_ARCH_LIST="22;31" for release fatbins)
export TP_MUSA_ARCH_LIST="${TP_MUSA_ARCH_LIST:-22}"
export TP_MUSA_FAST_LINKER="${TP_MUSA_FAST_LINKER:-ON}"
export TP_MUSA_USE_CCACHE="${TP_MUSA_USE_CCACHE:-ON}"

mkdir -p "$CCACHE_DIR" "$TP_MUSA_OBJ_CACHE_DIR" "$TENSORPLAY_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" 2>/dev/null || true
unset _TP_CACHE_ROOT
