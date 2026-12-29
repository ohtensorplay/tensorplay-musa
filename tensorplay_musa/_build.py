"""Build and load the native MUSA backend (`_C_musa.so`).

Resolution order (zero first-import compile latency when prebuilt):
  1. Explicit ``TP_MUSA_LIBRARY_PATH`` override.
  2. Prebuilt ``_C_musa.so`` bundled in ``tensorplay_musa/`` (from CMake /
     scikit-build-core wheel install).
  3. Local CMake preset build tree (``build/musa-release/_C_musa.so``,
     ``build/musa-perf-mp31/_C_musa.so``, ``build/musa-perf-mp22/_C_musa.so``,
     ``build/musa-dev-mp31/_C_musa.so``, ``build/musa-dev-mp22/_C_musa.so``,
     or ``build/skbuild/_C_musa.so``).
  4. Fallback incremental JIT compile via :mod:`tensorplay_musa.utils.cpp_extension`
     (per-object depfile cache + ccache + fast linker + Clang PCH — never
     triggers a full-tree rebuild on a 1-file edit!).

All toolchain facts live here so the backend build, ``MUSAExtension``, and
``load_inline`` never drift apart.
"""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import threading
from collections.abc import Sequence

__all__ = [
    "arch_flags",
    "arch_list",
    "available",
    "build",
    "include_dirs",
    "library_dirs",
    "link_flags",
    "link_libraries",
    "march_type",
    "mcc",
    "musa_home",
    "require_toolchain",
]

_LOADED: dict[str, ctypes.CDLL] = {}
_LOCK = threading.Lock()

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_DIR = os.path.dirname(_PKG_DIR)
_CSRC = os.path.join(_PKG_DIR, "csrc")
_KERNELS = os.path.join(_PKG_DIR, "kernels")

# Next-gen MUSA processor generations (mp_22 S4000, mp_31 S5000/PH1, mp_32 PH1S).
# Legacy desktop mp_10/mp_21 are intentionally dropped.
_ARCHES = ("22", "31", "32")

_LIBRARIES = (
    "p10",
    "musart",
    "musa",
    "mublas",
    "mublasLt",
    "mufft",
    "mudnn",
    "mudnncxx",
    "musolver",
    "musparse",
    "murand",
    "mccl",
)

_PCH_HEADERS = (
    "<algorithm>",
    "<array>",
    "<atomic>",
    "<cmath>",
    "<cstdint>",
    "<cstring>",
    "<limits>",
    "<memory>",
    "<mutex>",
    "<optional>",
    "<string>",
    "<tuple>",
    "<utility>",
    "<vector>",
    "<musa_runtime.h>",
    "Tensor.h",
    "Dispatcher.h",
    "tensorplay/ops/KernelSignatures.h",
    "MusaRuntime.h",
    "MusaAllocator.h",
)


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def musa_home() -> str:
    """Root of the MUSA SDK the backend builds against."""
    return os.environ.get("MUSA_HOME") or os.environ.get("MUSA_PATH") or "/usr/local/musa"


def mcc() -> str:
    """The MUSA device compiler driver."""
    return os.environ.get("TP_MUSA_MCC") or os.path.join(musa_home(), "bin", "mcc")


def _find_prebuilt_library() -> str | None:
    """Locate an already-built ``_C_musa.so`` without invoking a compiler."""
    explicit = os.environ.get("TP_MUSA_LIBRARY_PATH", "").strip()
    if explicit:
        path = os.path.abspath(explicit)
        if os.path.isfile(path):
            return path
        raise RuntimeError(f"TP_MUSA_LIBRARY_PATH={explicit!r} does not exist")

    for cand in (
        os.path.join(_PKG_DIR, "_C_musa.so"),
        os.path.join(_REPO_DIR, "build", "musa-release", "_C_musa.so"),
        os.path.join(_REPO_DIR, "build", "musa-perf-mp31", "_C_musa.so"),
        os.path.join(_REPO_DIR, "build", "musa-perf-mp22", "_C_musa.so"),
        os.path.join(_REPO_DIR, "build", "musa-dev-mp31", "_C_musa.so"),
        os.path.join(_REPO_DIR, "build", "musa-dev-mp31-clang", "_C_musa.so"),
        os.path.join(_REPO_DIR, "build", "musa-dev-mp22", "_C_musa.so"),
        os.path.join(_REPO_DIR, "build", "skbuild", "_C_musa.so"),
    ):
        if os.path.isfile(cand):
            return cand
    return None


def available() -> bool:
    """True when the MUSA SDK (or a prebuilt ``_C_musa.so``) is present."""
    if os.path.isfile(os.path.join(musa_home(), "include", "musa_runtime.h")):
        return True
    return os.path.isfile(os.path.join(_PKG_DIR, "_C_musa.so"))


def require_toolchain() -> None:
    """Fail early, naming the missing SDK path, instead of at first compile."""
    home = musa_home()
    if not os.path.isfile(os.path.join(home, "include", "musa_runtime.h")):
        raise RuntimeError(
            f"MUSA SDK not found under {home}: missing include/musa_runtime.h. "
            "Install the MUSA toolkit or set MUSA_HOME."
        )
    compiler = mcc()
    if not (os.path.isfile(compiler) and os.access(compiler, os.X_OK)):
        raise RuntimeError(
            f"MUSA device compiler not found at {compiler}. "
            "Set TP_MUSA_MCC or install the toolkit under MUSA_HOME."
        )


def _host_compiler() -> str:
    raw = os.environ.get("CXX", "").strip()
    if raw:
        return raw
    for cand in ("g++", "c++", "clang++"):
        found = shutil.which(cand)
        if found:
            return found
    raise RuntimeError("no C++ compiler found (set CXX or install g++/clang++)")


def _detect_live_arch() -> str | None:
    gmi = shutil.which("mthreads-gmi") or os.path.join(musa_home(), "bin", "mthreads-gmi")
    if not (gmi and os.path.isfile(gmi) and os.access(gmi, os.X_OK)):
        return None
    try:
        proc = subprocess.run(
            [gmi, "-L"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            out = proc.stdout
            if any(tag in out for tag in ("S5000", "PH1", "MP31", "mp_31")):
                return "31"
            if any(tag in out for tag in ("S4000", "S3000", "MP22", "mp_22")):
                return "22"
    except Exception:
        pass
    return None


def arch_list() -> list[str]:
    """Target MUSA offload architectures (pruned to a single arch by default in dev).

    Resolution priority:
      1. ``TP_MUSA_ARCH_LIST`` (e.g. ``"22;31"`` for release fatbins)
      2. ``TP_MUSA_ARCH`` (e.g. ``"mp_31"``)
      3. Live GPU auto-detect via ``mthreads-gmi``
      4. Default single dev arch ``["31"]`` (MTT S5000 ``mp_31``)
    """
    raw = (os.environ.get("TP_MUSA_ARCH_LIST") or "").strip()
    single_arch = (os.environ.get("TP_MUSA_ARCH") or "").strip()
    if raw:
        values = [value for value in re.split(r"[;,\s]+", raw) if value]
    elif single_arch:
        values = [single_arch]
    else:
        detected = _detect_live_arch()
        return [detected] if detected else ["31"]

    found: list[str] = []
    for value in values:
        arch = value.removeprefix("mp_")
        if arch not in _ARCHES:
            raise ValueError(
                f"unsupported MUSA architecture {value!r}; next-gen targets: "
                + ", ".join(f"mp_{item}" for item in _ARCHES)
            )
        if arch not in found:
            found.append(arch)
    return sorted(found)


def arch_flags() -> list[str]:
    """``--offload-arch=mp_XX`` flags for the configured architecture set."""
    return [f"--offload-arch=mp_{arch}" for arch in arch_list()]


def march_type() -> int:
    """Integer ``MARCH_TYPE`` macro host code compiles with (e.g. 310 for mp_31)."""
    explicit = os.environ.get("TP_MUSA_MARCH_TYPE")
    if explicit:
        if not explicit.isdigit():
            raise ValueError(f"TP_MUSA_MARCH_TYPE must be an integer, got {explicit!r}")
        return int(explicit)
    found = arch_list()
    return max(int(arch) * 10 for arch in found) if found else 310


def include_dirs(extra: Sequence[str] = ()) -> list[str]:
    """Header search path: caller directories, MUSA SDK, csrc/kernels, TensorPlay."""
    from tensorplay.utils import cpp_extension as tp_ext

    paths = [os.path.abspath(path) for path in extra]
    for path in (os.path.join(musa_home(), "include"), _CSRC, _KERNELS):
        if path not in paths:
            paths.append(path)
    for path in tp_ext.include_paths():
        if path not in paths:
            paths.append(path)
    return paths


def library_dirs(extra: Sequence[str] = ()) -> list[str]:
    """Library search path: caller directories, MUSA SDK lib/lib64, TensorPlay."""
    from tensorplay.utils import cpp_extension as tp_ext

    paths = [os.path.abspath(path) for path in extra]
    for sub in ("lib", "lib64"):
        cand = os.path.join(musa_home(), sub)
        if os.path.isdir(cand) and cand not in paths:
            paths.append(cand)
    for path in tp_ext.library_paths():
        if path not in paths:
            paths.append(path)
    return paths


def link_libraries() -> list[str]:
    return list(_LIBRARIES)


def link_flags(
    extra_libraries: Sequence[str] = (),
    extra_dirs: Sequence[str] = (),
    extra: Sequence[str] = (),
    rpath: bool = True,
) -> list[str]:
    dirs = library_dirs(extra_dirs)
    libraries = link_libraries()
    for library in extra_libraries:
        if library not in libraries:
            libraries.append(library)
    flags = [f"-L{path}" for path in dirs]
    flags.append("-Wl,--disable-new-dtags")
    if rpath:
        flags.extend(f"-Wl,-rpath,{path}" for path in dirs)
    flags.extend(f"-l{library}" for library in libraries)
    flags.extend(extra)
    return flags


def _cache_root() -> str:
    base = os.environ.get("TENSORPLAY_EXTENSIONS_DIR")
    if base:
        return base
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(
        os.path.expanduser("~"), ".cache"
    )
    return os.path.join(cache, "tensorplay_extensions")


def _jobs() -> int:
    value = os.environ.get("MAX_JOBS")
    if value and value.isdigit() and int(value) > 0:
        return int(value)
    return max(1, min(os.cpu_count() or 1, 64))


def _load_cdll(path: str) -> ctypes.CDLL:
    with _LOCK:
        if path in _LOADED:
            return _LOADED[path]
        # Open RTLD_GLOBAL so Triton/TileLang/custom extensions resolve
        # tp_musa_raw_alloc / tp_musa_raw_delete via dlsym(RTLD_DEFAULT, ...).
        lib = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
        _LOADED[path] = lib
        return lib


def build(name: str = "tensorplay_musa", verbose: bool = False) -> ctypes.CDLL:
    """Load prebuilt ``_C_musa.so`` or incrementally build via cpp_extension."""
    prebuilt = _find_prebuilt_library()
    if prebuilt is not None:
        return _load_cdll(prebuilt)

    require_toolchain()
    from .utils import cpp_extension

    sources = sorted(
        os.path.join(_CSRC, entry)
        for entry in os.listdir(_CSRC)
        if entry.endswith(".cpp")
    )
    sources += sorted(
        os.path.join(_KERNELS, entry)
        for entry in os.listdir(_KERNELS)
        if entry.endswith(".mu")
    )
    if not sources:
        raise RuntimeError("no native MUSA sources found")

    opt_flag = "-O1" if _env_truthy("TP_MUSA_FAST_BUILD") else "-O3"
    return cpp_extension.load(
        name,
        sources,
        extra_cflags=[opt_flag, "-DNDEBUG", "-Wno-deprecated-declarations"],
        extra_include_paths=[_CSRC, _KERNELS],
        verbose=verbose,
        is_python_module=False,
        pch_headers=_PCH_HEADERS,
    )
