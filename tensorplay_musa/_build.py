"""Build and load the native MUSA backend.

The backend is a plain shared library that links against ``libp10`` and the
MUSA runtime.  Host translation units compile with the system C++ compiler;
``.mu`` translation units compile with the MUSA device compiler.  The result
is cached per source text and flag set, so an unchanged checkout loads
instantly and an edit rebuilds only the objects that changed.

The toolchain facts live here and nowhere else: the SDK root, the two
compilers, the include/library search paths, the link libraries, the
offload architecture list and the ``MARCH_TYPE`` the host code sees.  Custom
extensions (:mod:`tensorplay_musa.utils.cpp_extension`) and the backend
itself therefore cannot drift apart.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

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
]

_LOADED: dict[str, ctypes.CDLL] = {}
_LOCK = threading.Lock()

_C_SRC = os.path.dirname(os.path.abspath(__file__))
_CSRC = os.path.join(_C_SRC, "csrc")
_KERNELS = os.path.join(_C_SRC, "kernels")

# MUSA processor generations ``mcc`` accepts behind ``--offload-arch``.
_ARCHES = ("10", "21", "22", "31", "32")

# One link line for the backend and for user extensions.  The order matters:
# ``--as-needed`` drops libraries that appear before the objects that need
# them, so callers must put the objects first.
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


def musa_home() -> str:
    """Root of the MUSA SDK the backend builds against."""
    return os.environ.get("MUSA_HOME") or "/usr/local/musa"


def mcc() -> str:
    """The MUSA device compiler driver."""
    return os.environ.get("TP_MUSA_MCC") or os.path.join(musa_home(), "bin", "mcc")


def available() -> bool:
    return os.path.isfile(os.path.join(musa_home(), "include", "musa_runtime.h"))


def require_toolchain() -> None:
    """Fail early, with the missing path named, instead of at first compile."""
    home = musa_home()
    if not available():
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
    from tensorplay.compiler.backends.stax.cpp_builder import get_cpp_compiler

    compiler = os.environ.get("CXX") or get_cpp_compiler()
    if not compiler:
        raise RuntimeError("no C++ compiler found (set CXX or install g++/clang++)")
    return compiler


def arch_list() -> list[str]:
    """Offload architectures to build device images for.

    Empty means "let ``mcc`` bundle every architecture it supports", which is
    portable but slow to compile.  ``TP_MUSA_ARCH_LIST`` (``"22;31"``) or the
    legacy single-valued ``TP_MUSA_ARCH`` (``"mp_22"``) pin the fleet instead.
    Invalid values raise rather than silently building for the wrong card.
    """
    raw = (os.environ.get("TP_MUSA_ARCH_LIST") or "").strip()
    legacy = (os.environ.get("TP_MUSA_ARCH") or "").strip()
    if raw:
        values = [value for value in re.split(r"[;,\s]+", raw) if value]
    elif legacy:
        values = [legacy]
    else:
        return []
    found: list[str] = []
    for value in values:
        arch = value.removeprefix("mp_")
        if arch not in _ARCHES:
            raise ValueError(
                f"unknown MUSA architecture {value!r}; supported: "
                + ", ".join(f"mp_{item}" for item in _ARCHES)
            )
        if arch not in found:
            found.append(arch)
    return sorted(found)


def arch_flags() -> list[str]:
    """``--offload-arch`` arguments for the configured architecture set."""
    return [f"--offload-arch=mp_{arch}" for arch in arch_list()]


def _arch() -> str:
    """Single ``mp_XX`` architecture, or empty when the default fat binary is used."""
    found = arch_list()
    return f"mp_{found[0]}" if found else ""


def march_type() -> int:
    """Value of the ``MARCH_TYPE`` macro host code is compiled with.

    ``Mccl.cpp`` gates features on ``MARCH_TYPE >= 220``.  An explicit
    ``TP_MUSA_MARCH_TYPE`` wins; otherwise the newest configured architecture
    decides; with no configured set the historical default (``220``, mp_22)
    keeps the backend's features enabled.
    """
    explicit = os.environ.get("TP_MUSA_MARCH_TYPE")
    if explicit:
        if not explicit.isdigit():
            raise ValueError(f"TP_MUSA_MARCH_TYPE must be an integer, got {explicit!r}")
        return int(explicit)
    found = arch_list()
    return max(int(arch) * 10 for arch in found) if found else 220


def include_dirs(extra: Sequence[str] = ()) -> list[str]:
    """Header search path: caller's directories, the SDK, then TensorPlay."""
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
    """Library search path: caller's directories, the SDK, then TensorPlay."""
    from tensorplay.utils import cpp_extension as tp_ext

    paths = [os.path.abspath(path) for path in extra]
    for path in (os.path.join(musa_home(), "lib"), *tp_ext.library_paths()):
        if path not in paths:
            paths.append(path)
    return paths


def link_libraries() -> list[str]:
    """The MUSA runtime, math and communication libraries an extension needs."""
    return list(_LIBRARIES)


def link_flags(
    extra_libraries: Sequence[str] = (),
    extra_dirs: Sequence[str] = (),
    extra: Sequence[str] = (),
    rpath: bool = True,
) -> list[str]:
    """Linker arguments, with the objects supplied by the caller first.

    ``extra_libraries`` are appended after the default set; ``extra_dirs``
    extend the search path; ``extra`` is passed through verbatim (for
    ``-Wl,...`` options).  Rpaths use ``--disable-new-dtags`` so the
    ``DT_RPATH`` (not ``DT_RUNPATH``) reaches transitive dependencies.
    """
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
    return max(1, min(os.cpu_count() or 1, 16))


def _run(command: list[str], name: str, verbose: bool) -> None:
    if verbose:
        print(" ".join(command), file=sys.stderr)
    proc = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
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
    require_toolchain()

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

    includes = include_dirs()
    libdirs = library_dirs()
    host_compiler = _host_compiler()
    device_compiler = mcc()
    include_flags = " ".join(f"-I{path}" for path in includes)
    host_flags = (
        f"-std=c++20 -O2 -fPIC -pthread -DTP_MUSA=1 "
        f"-DMARCH_TYPE={march_type()} {include_flags}"
    )
    device_flags = (
        f"-std=c++20 -O3 -fPIC -DTP_MUSA=1 "
        f"{' '.join(arch_flags())} {include_flags}"
    )
    link_dirs = " ".join(f"-L{path}" for path in libdirs)
    link_libs = " ".join(f"-l{library}" for library in link_libraries())
    link_rpaths = "-Wl,--disable-new-dtags " + " ".join(
        f"-Wl,-rpath,{path}" for path in libdirs
    )
    link_command_flags = f"-shared -pthread {link_dirs} {link_libs} {link_rpaths}"
    headers = _native_headers()
    key = _key(
        sources,
        host_flags + "|" + device_flags + "|" + link_command_flags,
        headers,
    )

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
