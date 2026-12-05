"""Build and load the native MUSA backend.

The backend is a plain shared library that links against ``libp10`` and the
MUSA runtime.  Host translation units compile with the system C++ compiler;
``.mu`` translation units compile with the MUSA device compiler.  The result
is cached per source text and flag set, so an unchanged checkout loads
instantly and an edit rebuilds only the objects that changed.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import sys
import tempfile
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

__all__ = ["build", "musa_home", "mcc", "available"]

_LOADED: dict[str, ctypes.CDLL] = {}
_LOCK = threading.Lock()

_C_SRC = os.path.dirname(os.path.abspath(__file__))
_CSRC = os.path.join(_C_SRC, "csrc")
_KERNELS = os.path.join(_C_SRC, "kernels")


def musa_home() -> str:
    """Root of the MUSA SDK the backend builds against."""
    return os.environ.get("MUSA_HOME") or "/usr/local/musa"


def mcc() -> str:
    """The MUSA device compiler driver."""
    return os.environ.get("TP_MUSA_MCC") or os.path.join(musa_home(), "bin", "mcc")


def available() -> bool:
    return os.path.isfile(os.path.join(musa_home(), "include", "musa_runtime.h"))


def _host_compiler() -> str:
    from tensorplay.compiler.backends.stax.cpp_builder import get_cpp_compiler

    compiler = os.environ.get("CXX") or get_cpp_compiler()
    if not compiler:
        raise RuntimeError("no C++ compiler found (set CXX or install g++/clang++)")
    return compiler


def _arch() -> str:
    """Optional offload architecture; empty bundles every supported one.

    ``mcc`` can emit a fat binary with one device image per architecture and
    the runtime selects the one matching the card, so an unset override is
    both portable and safe.  Set ``TP_MUSA_ARCH`` (for example ``mp_22``) to
    build a single image for a known fleet.
    """
    return os.environ.get("TP_MUSA_ARCH", "")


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
    return max(1, min(os.cpu_count() or 1, 16))


def _run(command: list[str], name: str, verbose: bool) -> None:
    if verbose:
        print(" ".join(command), file=sys.stderr)
    proc = subprocess.run(command, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"building extension '{name}' failed:\n{' '.join(command)}\n"
            f"{proc.stdout}{proc.stderr}"
        )


def _native_headers() -> list[str]:
    found = []
    for directory in (_CSRC, _KERNELS):
        for entry in sorted(os.listdir(directory)):
            if entry.endswith((".h", ".hpp", ".cuh", ".muh")):
                found.append(os.path.join(directory, entry))
    return found


def _key(sources: Sequence[str], flags: str, headers: Sequence[str]) -> str:
    digest = hashlib.sha256()
    digest.update(flags.encode())
    for path in headers:
        digest.update(path.encode())
        with open(path, "rb") as handle:
            digest.update(handle.read())
    for path in sources:
        digest.update(path.encode())
        with open(path, "rb") as handle:
            digest.update(handle.read())
    return digest.hexdigest()[:16]


def _object_key(path: str, flags: str, headers: Sequence[str]) -> str:
    digest = hashlib.sha256()
    digest.update(flags.encode())
    for header in headers:
        digest.update(header.encode())
        with open(header, "rb") as handle:
            digest.update(handle.read())
    digest.update(path.encode())
    with open(path, "rb") as handle:
        digest.update(handle.read())
    return digest.hexdigest()[:16]


def build(name: str = "tensorplay_musa", verbose: bool = False) -> ctypes.CDLL:
    """Compile every native source and load the extension."""
    from tensorplay.utils import cpp_extension

    home = musa_home()
    if not available():
        raise RuntimeError(f"MUSA SDK not found under {home} (set MUSA_HOME)")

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
        raise RuntimeError("no native sources found")

    includes = [os.path.join(home, "include"), _CSRC, _KERNELS]
    includes += cpp_extension.include_paths()
    libdirs = [os.path.join(home, "lib")] + cpp_extension.library_paths()

    host_compiler = _host_compiler()
    device_compiler = mcc()
    include_flags = " ".join(f"-I{path}" for path in includes)
    arch = _arch()
    arch_flag = f"--offload-arch={arch} " if arch else ""
    host_flags = (
        f"-std=c++20 -O2 -fPIC -pthread -DTP_MUSA=1 {include_flags}"
    )
    device_flags = (
        f"-std=c++20 -O3 -fPIC {arch_flag}-DTP_MUSA=1 {include_flags}"
    )
    link_dirs = " ".join(f"-L{path}" for path in libdirs)
    link_libs = "-lp10 -lmusart -lmublas -lmublasLt -lmufft -lmudnn -lmccl"
    link_rpaths = " ".join(f"-Wl,-rpath,{path}" for path in libdirs)
    # Libraries must follow the objects: with ``--as-needed`` (the default on
    # this toolchain) a library listed before them is dropped, leaving the
    # produced shared object with unresolved symbols.
    link_flags = f"-shared -pthread {link_dirs} {link_libs} {link_rpaths}"
    headers = _native_headers()
    key = _key(sources, host_flags + "|" + device_flags + "|" + link_flags, headers)

    directory = os.path.join(_cache_root(), name, key)
    os.makedirs(directory, exist_ok=True)
    output = os.path.join(directory, f"lib{name}.so")

    with _LOCK:
        if output in _LOADED:
            return _LOADED[output]
        if not os.path.exists(output):
            objects = []
            pending = []
            for path in sources:
                stem = os.path.splitext(os.path.basename(path))[0]
                okey = _object_key(path, host_flags + "|" + device_flags, headers)
                obj = os.path.join(directory, f"{stem}_{okey}.o")
                objects.append(obj)
                if not os.path.exists(obj):
                    pending.append((path, obj))

            def compile_one(item: tuple[str, str]) -> None:
                path, obj = item
                flags = device_flags if path.endswith(".mu") else host_flags
                compiler = device_compiler if path.endswith(".mu") else host_compiler
                fd, partial = tempfile.mkstemp(prefix=".obj_", suffix=".o", dir=directory)
                os.close(fd)
                try:
                    _run(
                        [compiler, *flags.split(), "-c", path, "-o", partial],
                        name,
                        verbose,
                    )
                    os.replace(partial, obj)
                finally:
                    if os.path.exists(partial):
                        os.unlink(partial)

            if pending:
                with ThreadPoolExecutor(max_workers=min(_jobs(), len(pending))) as pool:
                    for future in [pool.submit(compile_one, item) for item in pending]:
                        future.result()

            fd, partial = tempfile.mkstemp(prefix=f".{name}_", suffix=".so", dir=directory)
            os.close(fd)
            try:
                _run(
                    [
                        host_compiler,
                        "-shared",
                        "-pthread",
                        *objects,
                        *link_dirs.split(),
                        *link_libs.split(),
                        *link_rpaths.split(),
                        "-o",
                        partial,
                    ],
                    name,
                    verbose,
                )
                os.replace(partial, output)
            finally:
                if os.path.exists(partial):
                    os.unlink(partial)

        library = ctypes.CDLL(output, mode=ctypes.RTLD_GLOBAL)
        _LOADED[output] = library
        return library