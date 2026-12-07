"""Custom C++ and MUSA (``.mu``) extensions for TensorPlay on MUSA.

Three entry points, matching what a CUDA-derived toolchain is expected to
offer:

* :class:`MUSAExtension` + :class:`BuildExtension` -- ``setup.py`` builds.
  ``.mu``/``.cu`` translation units go through ``mcc``, ``.cpp`` through the
  host compiler, ``force_mcc`` moves a ``.cpp`` that mentions ``half`` to
  ``mcc``, and ``dlink`` runs the ``mcc -dlink`` device-link step.
* :func:`load` / :func:`load_inline` -- JIT builds, one object per source,
  rebuilt only when the source, a header from its depfile, the flags, the
  compiler or the TensorPlay runtime changed.
* :func:`load_custom_ops` -- register a pre-built shared library at runtime,
  the TensorPlay counterpart of the NPU backend's ``load_custom_ops``.

Every object is compiled into a temporary file and renamed, so concurrent
loaders never observe a half-written object.  A failed compile never
invalidates a previously good object.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import subprocess
import sys
import sysconfig
import tempfile
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .. import _build

try:  # setup.py builds have setuptools; a runtime-only install may not.
    from setuptools.command.build_ext import build_ext as _build_ext_base
except ImportError:  # pragma: no cover - exercised only without setuptools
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
# Toolchain
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Toolchain:
    host: str
    device: str
    host_flags: tuple[str, ...]
    device_flags: tuple[str, ...]
    library_dirs: tuple[str, ...]
    libraries: tuple[str, ...]

    def link_flags(self, extra_libraries: Sequence[str] = ()) -> list[str]:
        libraries = list(self.libraries)
        for library in extra_libraries:
            if library not in libraries:
                libraries.append(library)
        flags = [f"-L{path}" for path in self.library_dirs]
        flags.append("-Wl,--disable-new-dtags")
        flags.extend(f"-Wl,-rpath,{path}" for path in self.library_dirs)
        flags.append("-Wl,-rpath,$ORIGIN")
        flags.extend(f"-l{library}" for library in libraries)
        return flags


def _runtime_stamp() -> list[list[object]]:
    """Identity of ``libp10``: a rebuilt runtime invalidates every object."""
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
    return _Toolchain(
        host=_build._host_compiler(),
        device=_build.mcc(),
        host_flags=(
            "-std=c++20",
            "-O2",
            "-fPIC",
            "-pthread",
            "-DTP_MUSA=1",
            f"-DMARCH_TYPE={_build.march_type()}",
            *includes,
        ),
        device_flags=(
            "-std=c++20",
            "-O3",
            "-fPIC",
            "-DTP_MUSA=1",
            *_build.arch_flags(),
            *includes,
        ),
        library_dirs=tuple(_build.library_dirs()),
        libraries=tuple(_build.link_libraries()),
    )


# ---------------------------------------------------------------------------
# Compile units
# ---------------------------------------------------------------------------


@dataclass
class _Unit:
    source: str
    object: str
    language: str
    compiler: str
    flags: list[str] = field(default_factory=list)
    key: str = ""


def _is_device_source(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in _DEVICE_SUFFIXES


def _run(command: Sequence[str], name: str, verbose: bool) -> None:
    if verbose:
        print(" ".join(command), file=sys.stderr)
    proc = subprocess.run(
        list(command),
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
    """Dependencies from a make-format depfile, honouring escaped spaces."""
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


def _unit_key(source: str, flags: Sequence[str], compiler: str) -> str:
    digest = hashlib.sha256()
    digest.update(compiler.encode())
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
    deps = meta.get("deps") or {}
    for path, (size, mtime) in deps.items():
        try:
            stat = os.stat(path)
        except OSError:
            return False
        if stat.st_size != size or stat.st_mtime_ns != mtime:
            return False
    return True


def _depfile_dependencies(depfile: str, source: str) -> dict[str, tuple[int, int]]:
    paths = [source]
    if os.path.exists(depfile):
        with open(depfile, encoding="utf-8") as handle:
            for path in _parse_depfile(handle.read()):
                if path not in paths:
                    paths.append(path)
        os.unlink(depfile)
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
    fd, partial = tempfile.mkstemp(prefix=".obj_", suffix=".o", dir=directory)
    os.close(fd)
    depfile = partial + ".d"
    try:
        _run(
            [
                unit.compiler,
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
        "deps": _depfile_dependencies(depfile, unit.source),
    }
    meta_tmp = _meta_path(unit.object) + ".tmp"
    with open(meta_tmp, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, sort_keys=True)
    os.replace(meta_tmp, _meta_path(unit.object))


def _prepare_units(
    sources: Sequence[str],
    build_directory: str,
    toolchain: _Toolchain,
    cxx_flags: Sequence[str],
    mcc_flags: Sequence[str],
    force_mcc: bool,
) -> list[_Unit]:
    units: list[_Unit] = []
    object_dir = os.path.join(build_directory, "obj")
    seen: set[str] = set()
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
        elif force_mcc:
            language = "mcc"
            compiler = toolchain.device
            flags = ["-x", "musa", *toolchain.device_flags, *cxx_flags]
        else:
            language = "cxx"
            compiler = toolchain.host
            flags = [*toolchain.host_flags, *cxx_flags]
        key = _unit_key(absolute, flags, compiler)
        stem = os.path.splitext(os.path.basename(absolute))[0]
        obj = os.path.join(object_dir, f"{stem}_{key}.o")
        units.append(_Unit(absolute, obj, language, compiler, flags, key))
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
    key = hashlib.sha256(
        repr(
            (
                device_objects,
                list(dlink_flags),
                list(dlink_libraries),
                os.stat(toolchain.device).st_mtime_ns,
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
            [toolchain.device, "-dlink", *device_objects, "-o", partial, *flags],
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
        _run(
            [toolchain.host, "-shared", "-pthread", *objects, *link_flags, "-o", partial],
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
    """Include directories needed to build C++/MUSA extensions for TensorPlay."""
    paths = _build.include_dirs()
    python_include = sysconfig.get_path("include")
    if python_include and python_include not in paths:
        paths.append(python_include)
    return paths


def library_paths() -> list[str]:
    """Library search directories for linking against MUSA and ``libp10``."""
    return _build.library_dirs()


def MUSAExtension(name: str, sources: Sequence[str], *args, **kwargs):
    """Create a ``setuptools.Extension`` configured for MUSA + TensorPlay.

    Extra keyword arguments understood by :class:`BuildExtension`:

    ``dlink``
        Run ``mcc -dlink`` over the device objects before linking.
    ``dlink_libraries``
        Libraries the device-link step resolves (implies ``dlink``).
    """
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
    """``build_ext`` that compiles ``.mu`` sources with ``mcc``.

    ``extra_compile_args`` may be a dict keyed by ``cxx`` / ``mcc`` /
    ``mcc_dlink``.  The literal ``force_mcc`` in ``cxx`` compiles plain
    ``.cpp`` sources with ``mcc -x musa`` (needed when they mention ``half``).
    """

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

        cxx_flags, mcc_flags, dlink_flags = _split_compile_args(
            extension.extra_compile_args
        )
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
):
    """JIT-compile and load a custom C++/MUSA extension.

    Objects are cached per source text, flag set, compiler identity and
    ``libp10`` identity.  Header edits are picked up from the compiler's
    depfile, so changing a shared header rebuilds exactly the objects that
    include it.  Loading uses ``RTLD_GLOBAL`` so static
    ``TENSORPLAY_LIBRARY_IMPL`` registrations take effect.
    """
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
    units = _prepare_units(sources, directory, toolchain, cflags, musa_flags, False)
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
    """Compile inline C++ and MUSA (``.mu``) source strings into an extension."""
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
# Public: runtime registration of pre-built libraries
# ---------------------------------------------------------------------------


def _global_namespace() -> ctypes.CDLL:
    """Handle for ``dlsym`` in the global scope (``RTLD_DEFAULT``)."""
    return ctypes.CDLL(None)


def _custom_search_dirs() -> list[str]:
    dirs = [os.path.join(_build.musa_home(), "lib"), *library_paths()]
    for entry in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
        if entry:
            dirs.append(entry)
    for entry in os.environ.get("TP_MUSA_CUSTOM_OPS_DIRS", "").split(":"):
        if entry:
            dirs.append(entry)
    return [path for path in dirs if os.path.isdir(path)]


def _resolve_custom_path(spec: str) -> str:
    if os.path.sep in spec or spec.startswith("."):
        path = os.path.abspath(spec)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"custom operator library not found: {spec}")
        return path
    for directory in _custom_search_dirs():
        candidate = os.path.join(directory, spec)
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        f"custom operator library {spec!r} not found in "
        + ", ".join(_custom_search_dirs())
    )


def load_custom_ops(*paths: str, verbose: bool = False) -> list[str]:
    """Load pre-built operator libraries and make their symbols visible.

    The library is opened with ``RTLD_GLOBAL``, so its static
    ``TENSORPLAY_LIBRARY_IMPL`` registrations run immediately and its
    ``tp_musa_*`` entry points become reachable through :func:`resolve_symbol`.
    Paths may be absolute files or bare library names searched next to the
    MUSA runtime.  Loading errors are reported, never swallowed.
    """
    if not paths:
        raise ValueError("load_custom_ops() needs at least one library path")
    loaded: list[str] = []
    with _LOCK:
        for spec in paths:
            path = _resolve_custom_path(spec)
            if path in _CUSTOM_HANDLES:
                loaded.append(path)
                continue
            if verbose:
                print(f"loading custom operators from {path}", file=sys.stderr)
            try:
                handle = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            except OSError as error:
                raise RuntimeError(
                    f"cannot load custom operator library {path}: {error}"
                ) from error
            _CUSTOM_HANDLES[path] = handle
            loaded.append(path)
    return loaded


def resolve_symbol(name: str):
    """Resolve a function symbol through the global dynamic scope.

    Finds the backend and any library registered with :func:`load_custom_ops`
    without requiring a handle, mirroring ``dlsym(RTLD_DEFAULT, name)``.
    """
    try:
        return getattr(_global_namespace(), name)
    except AttributeError as error:
        raise RuntimeError(f"symbol {name!r} is not visible in the global scope") from error
