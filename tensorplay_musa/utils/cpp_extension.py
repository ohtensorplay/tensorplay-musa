"""Custom C++ and MUSA (``.mu``) extensions for TensorPlay on MUSA.

Three entry points, sharing the exact build-acceleration stack with CMake:

* :class:`MUSAExtension` + :class:`BuildExtension` -- ``setup.py`` builds.
* :func:`load` / :func:`load_inline` -- JIT builds with per-object depfile
  caching, automatic ``ccache`` (host C++ and ``mcc``), fast ELF linker
  (``mold`` > ``ld.lld --threads=32`` > ``ld.gold``), compiler-aware PCH
  (Clang lazy AST PCH ON by default, GCC monolithic ``.gch`` OFF), ``-pipe``,
  and ``TP_MUSA_FAST_BUILD=1`` (``-O1``).
* :func:`load_custom_ops` -- runtime registration of pre-built operator
  libraries (e.g. ``MATE`` / ``MUTLASS`` / custom ``.so`` plugins).
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .. import _build

try:
    from setuptools.command.build_ext import build_ext as _build_ext_base
except ImportError:  # pragma: no cover
    _build_ext_base = object

__all__ = [
    "BuildExtension",
    "MUSAExtension",
    "include_paths",
    "library_paths",
    "load",
    "load_custom_ops",
    "load_inline",
    "resolve_symbol",
]

_DEVICE_SUFFIXES = (".mu", ".cu")
_LOADED: dict[str, object] = {}
_CUSTOM_HANDLES: dict[str, ctypes.CDLL] = {}
_LOCK = threading.RLock()


# ---------------------------------------------------------------------------
# Build-acceleration helpers (ccache, fast linker, compiler-aware PCH)
# ---------------------------------------------------------------------------


def _env_disabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("0", "false", "no", "off")


def _env_enabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _wrap_ccache(compiler: tuple[str, ...]) -> tuple[str, ...]:
    if _env_disabled("TP_MUSA_USE_CCACHE") or _env_enabled("TP_MUSA_NO_CCACHE"):
        return compiler
    if len(compiler) == 1 and os.path.basename(compiler[0]) != "ccache":
        ccache = shutil.which("ccache")
        if ccache:
            return (ccache, compiler[0])
    return compiler


def _raw_compiler(cmd: Sequence[str]) -> str:
    if len(cmd) >= 2 and os.path.basename(cmd[0]) == "ccache":
        return cmd[1]
    return cmd[-1]


def _host_compiler_cmd() -> tuple[str, ...]:
    raw = os.environ.get("CXX", "").strip()
    if not raw:
        raw = _build._host_compiler()
    parts = tuple(shlex.split(raw))
    if not parts:
        raise RuntimeError("no C++ compiler found (set CXX or install g++/clang++)")
    return _wrap_ccache(parts)


def _device_compiler_cmd() -> tuple[str, ...]:
    return _wrap_ccache((_build.mcc(),))


def _should_use_pch(host_cmd: Sequence[str]) -> bool:
    raw = os.environ.get("TP_MUSA_USE_PCH", "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return "clang" in os.path.basename(_raw_compiler(host_cmd)).lower()


def _fast_linker_flags() -> list[str]:
    if _env_disabled("TP_MUSA_FAST_LINKER") or _env_enabled("TP_MUSA_NO_FAST_LINKER"):
        return []
    mold = shutil.which("mold")
    if mold:
        return [f"-B{os.path.dirname(mold)}", "-fuse-ld=mold"]
    lld = shutil.which("ld.lld")
    if lld is None and os.path.isfile("/usr/local/llvm-install/bin/ld.lld"):
        lld = "/usr/local/llvm-install/bin/ld.lld"
    if lld:
        return [f"-B{os.path.dirname(lld)}", "-fuse-ld=lld", "-Wl,--threads=32"]
    gold = shutil.which("ld.gold")
    if gold:
        return ["-fuse-ld=gold", "-Wl,--threads"]
    return []


def _ccache_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("CCACHE_COMPILERCHECK", "content")
    env.setdefault("CCACHE_SLOPPINESS", "pch_defines,time_macros,include_file_mtime")
    env.setdefault("CCACHE_NOHASHDIR", "1")
    env.setdefault("CCACHE_COMPRESS", "1")
    env.setdefault("CCACHE_COMPRESSLEVEL", "1")
    return env


@dataclass(frozen=True)
class _Toolchain:
    host: tuple[str, ...]
    device: tuple[str, ...]
    host_flags: tuple[str, ...]
    device_flags: tuple[str, ...]
    library_dirs: tuple[str, ...]
    libraries: tuple[str, ...]

    def link_flags(self, extra_libraries: Sequence[str] = ()) -> list[str]:
        libraries = list(self.libraries)
        for library in extra_libraries:
            if library not in libraries:
                libraries.append(library)
        flags: list[str] = list(_fast_linker_flags())
        flags.extend(f"-L{path}" for path in self.library_dirs)
        flags.append("-Wl,--disable-new-dtags")
        flags.extend(f"-Wl,-rpath,{path}" for path in self.library_dirs)
        flags.append("-Wl,-rpath,$ORIGIN")
        flags.extend(f"-l{library}" for library in libraries)
        return flags


def _runtime_stamp() -> list[list[object]]:
    stamp: list[list[object]] = []
    for path in _build.library_dirs():
        candidate = os.path.join(path, "libp10.so")
        if os.path.exists(candidate):
            stat = os.stat(candidate)
            stamp.append([candidate, stat.st_size, stat.st_mtime_ns])
    return stamp


def _toolchain(extra_include_paths: Sequence[str] = ()) -> _Toolchain:
    _build.require_toolchain()
    includes = [f"-I{path}" for path in _build.include_dirs(extra_include_paths)]
    fast_host = _env_enabled("TP_MUSA_FAST_BUILD")
    host_opt = ("-O1",) if fast_host else ("-O3", "-DNDEBUG")
    return _Toolchain(
        host=_host_compiler_cmd(),
        device=_device_compiler_cmd(),
        host_flags=(
            "-std=c++20",
            *host_opt,
            "-fPIC",
            "-pipe",
            "-pthread",
            "-DTP_MUSA=1",
            f"-DMARCH_TYPE={_build.march_type()}",
            *includes,
        ),
        device_flags=(
            "-std=c++20",
            "-O3",
            "-DNDEBUG",
            "-fPIC",
            "-g0",
            "-DTP_MUSA=1",
            f"-DMARCH_TYPE={_build.march_type()}",
            *_build.arch_flags(),
            *includes,
        ),
        library_dirs=tuple(_build.library_dirs()),
        libraries=tuple(_build.link_libraries()),
    )


# ---------------------------------------------------------------------------
# Compile units & PCH
# ---------------------------------------------------------------------------


@dataclass
class _Unit:
    source: str
    object: str
    language: str
    compiler: tuple[str, ...]
    flags: list[str] = field(default_factory=list)
    key: str = ""
    extra_deps: tuple[str, ...] = ()


def _is_device_source(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in _DEVICE_SUFFIXES


def _run(command: Sequence[str], name: str, verbose: bool) -> None:
    if verbose:
        print(" ".join(command), file=sys.stderr)
    proc = subprocess.run(
        list(command),
        env=_ccache_env(),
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


def _parse_depfile(text: str) -> list[str]:
    text = text.replace("\\\r\n", "").replace("\\\n", "")
    escaped = False
    for index, character in enumerate(text):
        if escaped:
            escaped = False
        elif character == "\\":
            escaped = True
        elif character == ":":
            break
    else:
        return []
    dependencies: list[str] = []
    token: list[str] = []
    position = index + 1
    while position < len(text):
        character = text[position]
        if character == "\\" and position + 1 < len(text):
            position += 1
            token.append(text[position])
        elif character.isspace():
            if token:
                dependencies.append("".join(token))
                token = []
        else:
            token.append(character)
        position += 1
    if token:
        dependencies.append("".join(token))
    return dependencies


def _unit_key(source: str, flags: Sequence[str], compiler: Sequence[str]) -> str:
    digest = hashlib.sha256()
    digest.update(" ".join(compiler).encode())
    digest.update(" ".join(flags).encode())
    digest.update(repr(_runtime_stamp()).encode())
    with open(source, "rb") as handle:
        digest.update(handle.read())
    return digest.hexdigest()[:16]


def _meta_path(obj: str) -> str:
    return obj + ".json"


def _object_is_current(unit: _Unit) -> bool:
    if not os.path.exists(unit.object):
        return False
    try:
        with open(_meta_path(unit.object), encoding="utf-8") as handle:
            meta = json.load(handle)
    except (OSError, ValueError):
        return False
    if meta.get("source") != unit.source or meta.get("key") != unit.key:
        return False
    for path, (size, mtime) in (meta.get("deps") or {}).items():
        try:
            stat = os.stat(path)
        except OSError:
            return False
        if stat.st_size != size or stat.st_mtime_ns != mtime:
            return False
    return True


def _depfile_dependencies(
    depfile: str, source: str, extra_deps: Sequence[str] = ()
) -> dict[str, tuple[int, int]]:
    paths = [source]
    if os.path.exists(depfile):
        with open(depfile, encoding="utf-8") as handle:
            for path in _parse_depfile(handle.read()):
                if path not in paths and os.path.exists(path):
                    paths.append(path)
        os.unlink(depfile)
    for extra in extra_deps:
        if extra and extra not in paths and os.path.exists(extra):
            paths.append(extra)
    deps: dict[str, tuple[int, int]] = {}
    for path in paths:
        try:
            stat = os.stat(path)
        except OSError:
            continue
        deps[path] = (stat.st_size, stat.st_mtime_ns)
    return deps


def _compile_unit(unit: _Unit, name: str, verbose: bool) -> None:
    directory = os.path.dirname(unit.object)
    os.makedirs(directory, exist_ok=True)
    suffix = ".gch" if unit.language == "pch" else ".o"
    fd, partial = tempfile.mkstemp(prefix=".obj_", suffix=suffix, dir=directory)
    os.close(fd)
    depfile = partial + ".d"
    try:
        extra = ["-x", "c++-header"] if unit.language == "pch" else []
        _run(
            [
                *unit.compiler,
                *extra,
                *unit.flags,
                "-MMD",
                "-MF",
                depfile,
                "-MT",
                unit.object,
                "-c",
                unit.source,
                "-o",
                partial,
            ],
            name,
            verbose,
        )
        os.replace(partial, unit.object)
    finally:
        if os.path.exists(partial):
            os.unlink(partial)
    meta = {
        "source": unit.source,
        "key": unit.key,
        "deps": _depfile_dependencies(depfile, unit.source, unit.extra_deps),
    }
    meta_tmp = _meta_path(unit.object) + ".tmp"
    with open(meta_tmp, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, sort_keys=True)
    os.replace(meta_tmp, _meta_path(unit.object))


def _format_pch_include(header: str) -> str:
    text = header.strip()
    if (text.startswith("<") and text.endswith(">")) or (
        text.startswith('"') and text.endswith('"')
    ):
        return f"#include {text}"
    return f'#include "{text}"'


def _prepare_pch(
    pch_headers: Sequence[str],
    build_directory: str,
    toolchain: _Toolchain,
    cxx_flags: Sequence[str],
    name: str,
    verbose: bool,
) -> tuple[str, str]:
    raw_compiler = _raw_compiler(toolchain.host)
    flags = [*toolchain.host_flags, *cxx_flags]
    lines = ["#ifndef TP_MUSA_PCH_H", "#define TP_MUSA_PCH_H"]
    lines.extend(_format_pch_include(h) for h in pch_headers)
    lines.append("#endif  // TP_MUSA_PCH_H\n")
    content = "\n".join(lines)

    digest = hashlib.sha256()
    digest.update(raw_compiler.encode())
    digest.update(" ".join(flags).encode())
    digest.update(content.encode("utf-8"))
    pch_key = digest.hexdigest()[:16]

    pch_dir = os.path.join(build_directory, "pch")
    os.makedirs(pch_dir, exist_ok=True)
    pch_hpp = os.path.join(pch_dir, f"tp_pch_{pch_key}.hpp")
    pch_gch = pch_hpp + ".gch"
    _write_if_changed(pch_hpp, content)

    pch_unit = _Unit(
        source=pch_hpp,
        object=pch_gch,
        language="pch",
        compiler=(raw_compiler,),
        flags=flags,
        key=pch_key,
    )
    if not _object_is_current(pch_unit):
        _compile_unit(pch_unit, f"{name}[pch]", verbose)
    return pch_hpp, pch_gch


def _prepare_units(
    sources: Sequence[str],
    build_directory: str,
    toolchain: _Toolchain,
    cxx_flags: Sequence[str],
    mcc_flags: Sequence[str],
    force_mcc: bool,
    *,
    pch_hpp: str | None = None,
    pch_gch: str | None = None,
) -> list[_Unit]:
    units: list[_Unit] = []
    object_dir = os.path.join(build_directory, "obj")
    seen: set[str] = set()
    pch_flags = (
        ["-fpch-preprocess", "-include", pch_hpp, "-Winvalid-pch"]
        if pch_hpp is not None
        else []
    )
    extra_deps = (pch_gch,) if pch_gch is not None else ()
    for source in sources:
        absolute = os.path.abspath(source)
        if not os.path.isfile(absolute):
            raise RuntimeError(f"extension source does not exist: {absolute}")
        real = os.path.realpath(absolute)
        if real in seen:
            raise RuntimeError(f"duplicate extension source: {absolute}")
        seen.add(real)
        if _is_device_source(absolute):
            language = "mcc"
            compiler = toolchain.device
            flags = [*toolchain.device_flags, *mcc_flags]
            unit_extra: tuple[str, ...] = ()
        elif force_mcc:
            language = "mcc"
            compiler = toolchain.device
            flags = ["-x", "musa", *toolchain.device_flags, *cxx_flags]
            unit_extra = ()
        else:
            language = "cxx"
            compiler = toolchain.host
            flags = [*toolchain.host_flags, *cxx_flags, *pch_flags]
            unit_extra = extra_deps
        key = _unit_key(absolute, flags, compiler)
        stem = os.path.splitext(os.path.basename(absolute))[0]
        obj = os.path.join(object_dir, f"{stem}_{key}.o")
        units.append(_Unit(absolute, obj, language, compiler, flags, key, extra_deps=unit_extra))
    return units


def _compile_units(units: Sequence[_Unit], name: str, verbose: bool) -> bool:
    pending = [unit for unit in units if not _object_is_current(unit)]
    if not pending:
        return False
    with ThreadPoolExecutor(max_workers=min(_build._jobs(), len(pending))) as pool:
        for future in [pool.submit(_compile_unit, unit, name, verbose) for unit in pending]:
            future.result()
    return True


# ---------------------------------------------------------------------------
# Link, dlink, load
# ---------------------------------------------------------------------------


def _device_link(
    units: Sequence[_Unit],
    toolchain: _Toolchain,
    build_directory: str,
    name: str,
    verbose: bool,
    dlink_flags: Sequence[str] = (),
    dlink_libraries: Sequence[str] = (),
) -> str:
    device_objects = [unit.object for unit in units if unit.language == "mcc"]
    if not device_objects:
        raise RuntimeError("dlink=True but the extension has no MUSA sources")
    raw_mcc = _raw_compiler(toolchain.device)
    key = hashlib.sha256(
        repr(
            (
                device_objects,
                list(dlink_flags),
                list(dlink_libraries),
                os.stat(raw_mcc).st_mtime_ns,
            )
        ).encode()
    ).hexdigest()[:12]
    output = os.path.join(build_directory, f"dlink_{key}.o")
    if os.path.exists(output):
        return output
    flags = [f"-L{path}" for path in toolchain.library_dirs]
    flags.extend(f"-l{library}" for library in dlink_libraries)
    flags.extend(dlink_flags)
    fd, partial = tempfile.mkstemp(prefix=".dlink_", suffix=".o", dir=build_directory)
    os.close(fd)
    try:
        _run(
            [raw_mcc, "-dlink", *device_objects, "-o", partial, *flags],
            name,
            verbose,
        )
        os.replace(partial, output)
    finally:
        if os.path.exists(partial):
            os.unlink(partial)
    return output


def _dedupe(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def _link(
    objects: Sequence[str],
    output: str,
    toolchain: _Toolchain,
    link_flags: Sequence[str],
    name: str,
    verbose: bool,
) -> None:
    directory = os.path.dirname(output) or "."
    os.makedirs(directory, exist_ok=True)
    fd, partial = tempfile.mkstemp(prefix=".link_", suffix=".so", dir=directory)
    os.close(fd)
    try:
        linker = _raw_compiler(toolchain.host)
        _run(
            [linker, "-shared", "-pthread", *objects, *link_flags, "-o", partial],
            name,
            verbose,
        )
        os.replace(partial, output)
    finally:
        if os.path.exists(partial):
            os.unlink(partial)


def _link_is_current(output: str, objects: Sequence[str], flags: Sequence[str]) -> bool:
    if not os.path.exists(output):
        return False
    try:
        with open(output + ".link.json", encoding="utf-8") as handle:
            meta = json.load(handle)
    except (OSError, ValueError):
        return False
    if meta.get("objects") != [os.path.basename(obj) for obj in objects]:
        return False
    if meta.get("flags") != list(flags):
        return False
    newest = max(os.stat(obj).st_mtime_ns for obj in objects)
    return os.stat(output).st_mtime_ns >= newest


def _mark_link(output: str, objects: Sequence[str], flags: Sequence[str]) -> None:
    with open(output + ".link.json.tmp", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "objects": [os.path.basename(obj) for obj in objects],
                "flags": list(flags),
            },
            handle,
            sort_keys=True,
        )
    os.replace(output + ".link.json.tmp", output + ".link.json")


def _has_pyinit(path: str, name: str) -> bool:
    module = name.rsplit(".", 1)[-1]
    try:
        with open(path, "rb") as handle:
            return handle.read().find(f"PyInit_{module}".encode()) != -1
    except OSError:
        return False


def _import_module(path: str, name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import extension module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_library(path: str, name: str, is_python_module: bool):
    with _LOCK:
        if path in _LOADED:
            return _LOADED[path]
        if is_python_module:
            if not _has_pyinit(path, name):
                raise RuntimeError(
                    f"{path} does not export PyInit_{name.rsplit('.', 1)[-1]}; "
                    "build with is_python_module=False to load it through ctypes"
                )
            loaded = _import_module(path, name)
        else:
            loaded = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
        _LOADED[path] = loaded
        return loaded


# ---------------------------------------------------------------------------
# Public: setup.py and JIT
# ---------------------------------------------------------------------------


def include_paths() -> list[str]:
    paths = _build.include_dirs()
    python_include = sysconfig.get_path("include")
    if python_include and python_include not in paths:
        paths.append(python_include)
    return paths


def library_paths() -> list[str]:
    return _build.library_dirs()


def MUSAExtension(name: str, sources: Sequence[str], *args, **kwargs):
    from setuptools import Extension

    dlink = bool(kwargs.pop("dlink", False))
    dlink_libraries = list(kwargs.pop("dlink_libraries", ()))
    if dlink_libraries:
        dlink = True

    include_dirs = list(kwargs.pop("include_dirs", ())) + include_paths()
    library_dirs = list(kwargs.pop("library_dirs", ())) + library_paths()
    libraries = list(kwargs.pop("libraries", ()))
    for library in _build.link_libraries():
        if library not in libraries:
            libraries.append(library)

    runtime_library_dirs = list(kwargs.pop("runtime_library_dirs", ()))
    for path in _build.library_dirs():
        if path not in runtime_library_dirs:
            runtime_library_dirs.append(path)

    extension = Extension(
        name,
        list(sources),
        *args,
        include_dirs=include_dirs,
        library_dirs=library_dirs,
        libraries=libraries,
        runtime_library_dirs=runtime_library_dirs,
        language="c++",
        **kwargs,
    )
    extension._musa_dlink = dlink
    extension._musa_dlink_libraries = dlink_libraries
    return extension


def _macro_flags(extension) -> list[str]:
    flags: list[str] = []
    for name, value in extension.define_macros or ():
        flags.append(f"-D{name}" if value is None else f"-D{name}={value}")
    for name in extension.undef_macros or ():
        flags.append(f"-U{name}")
    return flags


def _split_compile_args(value) -> tuple[list[str], list[str], list[str]]:
    if value is None:
        return [], [], []
    if isinstance(value, dict):
        unknown = set(value) - {"cxx", "mcc", "mcc_dlink"}
        if unknown:
            raise TypeError(
                "extra_compile_args keys must be 'cxx', 'mcc' or 'mcc_dlink', "
                f"got {sorted(unknown)}"
            )
        return (
            list(value.get("cxx", ())),
            list(value.get("mcc", ())),
            list(value.get("mcc_dlink", ())),
        )
    if isinstance(value, (list, tuple)):
        flags = list(value)
        return flags, flags, []
    raise TypeError("extra_compile_args must be a list, tuple, dict or None")


class BuildExtension(_build_ext_base):
    def __init__(self, *args, **kwargs) -> None:
        if _build_ext_base is object:
            raise RuntimeError("BuildExtension requires setuptools")
        super().__init__(*args, **kwargs)

    def build_extensions(self) -> None:
        for extension in self.extensions:
            self._build_musa_extension(extension)

    def build_extension(self, extension) -> None:
        self._build_musa_extension(extension)

    def _build_musa_extension(self, extension) -> None:
        output = os.path.abspath(self.get_ext_fullpath(extension.name))
        build_directory = os.path.abspath(
            os.path.join(self.build_temp, extension.name.replace(".", "_"))
        )
        os.makedirs(build_directory, exist_ok=True)

        cxx_flags, mcc_flags, dlink_flags = _split_compile_args(extension.extra_compile_args)
        force_mcc = "force_mcc" in cxx_flags
        if force_mcc:
            cxx_flags = [flag for flag in cxx_flags if flag != "force_mcc"]
        macros = _macro_flags(extension)
        cxx_flags = macros + cxx_flags
        mcc_flags = macros + mcc_flags

        toolchain = _toolchain(list(extension.include_dirs or ()))
        units = _prepare_units(
            extension.sources,
            build_directory,
            toolchain,
            cxx_flags,
            mcc_flags,
            force_mcc,
        )
        _compile_units(units, extension.name, bool(self.verbose))

        objects = [unit.object for unit in units]
        if getattr(extension, "_musa_dlink", False):
            objects.append(
                _device_link(
                    units,
                    toolchain,
                    build_directory,
                    extension.name,
                    bool(self.verbose),
                    dlink_flags,
                    getattr(extension, "_musa_dlink_libraries", ()),
                )
            )

        objects.extend(extension.extra_objects or ())
        link_flags = toolchain.link_flags(list(extension.libraries or ()))
        for path in extension.library_dirs or ():
            link_flags.append(f"-L{os.path.abspath(path)}")
        for path in extension.runtime_library_dirs or ():
            link_flags.append(f"-Wl,-rpath,{os.path.abspath(path)}")
        link_flags.extend(extension.extra_link_args or ())
        link_flags = _dedupe(link_flags)
        if _link_is_current(output, objects, link_flags):
            return
        _link(objects, output, toolchain, link_flags, extension.name, bool(self.verbose))
        _mark_link(output, objects, link_flags)


def load(
    name: str,
    sources: Sequence[str] | str,
    extra_cflags: Sequence[str] | None = None,
    extra_musa_cflags: Sequence[str] | None = None,
    extra_ldflags: Sequence[str] | None = None,
    extra_include_paths: Sequence[str] | None = None,
    build_directory: str | None = None,
    verbose: bool = False,
    is_python_module: bool = True,
    dlink: bool = False,
    dlink_libraries: Sequence[str] | None = None,
    pch_headers: Sequence[str] | None = None,
):
    if not name.isidentifier():
        raise ValueError(f"extension name must be an identifier, got {name!r}")
    if isinstance(sources, str):
        sources = [sources]
    sources = [os.path.abspath(source) for source in sources]
    if not sources:
        raise ValueError("sources must be non-empty")

    cflags = list(extra_cflags or ())
    musa_flags = list(extra_musa_cflags or ())
    ldflags = list(extra_ldflags or ())
    toolchain = _toolchain(list(extra_include_paths or ()))

    directory = build_directory or os.path.join(_build._cache_root(), f"custom_{name}")
    os.makedirs(directory, exist_ok=True)

    pch_hpp: str | None = None
    pch_gch: str | None = None
    if pch_headers and _should_use_pch(toolchain.host):
        pch_hpp, pch_gch = _prepare_pch(pch_headers, directory, toolchain, cflags, name, verbose)

    units = _prepare_units(
        sources,
        directory,
        toolchain,
        cflags,
        musa_flags,
        False,
        pch_hpp=pch_hpp,
        pch_gch=pch_gch,
    )
    rebuilt = _compile_units(units, name, verbose)

    objects = [unit.object for unit in units]
    if dlink or dlink_libraries:
        objects.append(
            _device_link(
                units,
                toolchain,
                directory,
                name,
                verbose,
                (),
                dlink_libraries or (),
            )
        )

    link_flags = toolchain.link_flags() + ldflags
    stamp = []
    for obj in objects:
        stat = os.stat(obj)
        stamp.append((os.path.basename(obj), stat.st_size, stat.st_mtime_ns))
    key = hashlib.sha256(repr((stamp, link_flags)).encode()).hexdigest()[:16]
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    output = os.path.join(directory, f"{name}_{key}{suffix}")
    if rebuilt or not _link_is_current(output, objects, link_flags):
        _link(objects, output, toolchain, link_flags, name, verbose)
        _mark_link(output, objects, link_flags)
    return _load_library(output, name, is_python_module)


def _write_if_changed(path: str, content: str) -> None:
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            if handle.read() == content:
                return
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        handle.write(content)
    os.replace(temporary, path)


def load_inline(
    name: str,
    cpp_sources: str | Sequence[str] = "",
    musa_sources: str | Sequence[str] = "",
    extra_cflags: Sequence[str] | None = None,
    extra_musa_cflags: Sequence[str] | None = None,
    extra_ldflags: Sequence[str] | None = None,
    extra_include_paths: Sequence[str] | None = None,
    build_directory: str | None = None,
    verbose: bool = False,
    is_python_module: bool = True,
    dlink: bool = False,
    dlink_libraries: Sequence[str] | None = None,
):
    cpp_list = [cpp_sources] if isinstance(cpp_sources, str) else list(cpp_sources)
    mu_list = [musa_sources] if isinstance(musa_sources, str) else list(musa_sources)
    cpp_list = [source for source in cpp_list if source and source.strip()]
    mu_list = [source for source in mu_list if source and source.strip()]
    if not cpp_list and not mu_list:
        raise ValueError("at least one of cpp_sources or musa_sources must be non-empty")

    digest = hashlib.sha256()
    for source in (*cpp_list, *mu_list):
        digest.update(source.encode("utf-8"))
    source_dir = build_directory or os.path.join(
        _build._cache_root(), f"inline_{name}", digest.hexdigest()[:16]
    )
    os.makedirs(source_dir, exist_ok=True)

    paths: list[str] = []
    for index, source in enumerate(cpp_list):
        path = os.path.join(source_dir, f"inline_{index}.cpp")
        _write_if_changed(path, source)
        paths.append(path)
    for index, source in enumerate(mu_list):
        path = os.path.join(source_dir, f"inline_{index}.mu")
        _write_if_changed(path, source)
        paths.append(path)

    return load(
        name=name,
        sources=paths,
        extra_cflags=extra_cflags,
        extra_musa_cflags=extra_musa_cflags,
        extra_ldflags=extra_ldflags,
        extra_include_paths=extra_include_paths,
        build_directory=source_dir,
        verbose=verbose,
        is_python_module=is_python_module,
        dlink=dlink,
        dlink_libraries=dlink_libraries,
    )


# ---------------------------------------------------------------------------
# Public: runtime registration of pre-built libraries (MATE / MUTLASS / custom ops)
# ---------------------------------------------------------------------------


def _global_namespace() -> ctypes.CDLL:
    return ctypes.CDLL(None)


def _custom_search_dirs() -> list[str]:
    dirs = [os.path.join(_build.musa_home(), "lib"), *library_paths()]
    for entry in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
        if entry and entry not in dirs:
            dirs.append(entry)
    return dirs


def load_custom_ops(*paths: str, verbose: bool = False) -> list[str]:
    """Load one or more pre-built shared libraries with ``RTLD_GLOBAL``.

    Returns the resolved paths of the loaded libraries while keeping their
    ``ctypes.CDLL`` handles alive for the lifetime of the process.
    """
    loaded: list[str] = []
    for raw in paths:
        if not raw:
            continue
        resolved = os.path.abspath(raw)
        if not os.path.isfile(resolved):
            for base in _custom_search_dirs():
                cand = os.path.join(base, raw)
                if os.path.isfile(cand):
                    resolved = cand
                    break
        if not os.path.isfile(resolved):
            raise FileNotFoundError(f"custom op library not found: {raw}")
        with _LOCK:
            if resolved not in _CUSTOM_HANDLES:
                if verbose:
                    print(f"loading custom MUSA ops: {resolved}", file=sys.stderr)
                _CUSTOM_HANDLES[resolved] = ctypes.CDLL(resolved, mode=ctypes.RTLD_GLOBAL)
        loaded.append(resolved)
    return loaded


def resolve_symbol(name: str, library: ctypes.CDLL | None = None):
    """Resolve a C symbol from ``library`` or the global ``RTLD_DEFAULT`` scope."""
    target = library if library is not None else _global_namespace()
    fn = getattr(target, name, None)
    if fn is None:
        raise AttributeError(f"symbol {name!r} is not loaded in the current process")
    return fn
