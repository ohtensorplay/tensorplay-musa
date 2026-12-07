"""Triton-MUSA (`mtgpu`) Bridge & Native CPython `.mubin` Launcher.

Enables upstream TensorPlay STAX (`tensorplay.compiler.backends.stax`) to reuse
its full Triton scheduling, codegen, reduction/norm/softmax fusion, broadcast &
strided indexing, dynamic SymInt, GEMM/Conv templates, and autotuning on MUSA
GPUs in BOTH environments:

1. **Native mode**: Current Python interpreter can directly `import triton` with
   the `mtgpu` (or `musa`) backend.
2. **Bridge mode**: Current Python (e.g. Python 3.12) cannot load an ABI-different
   `libtriton.so` (e.g. system Python 3.10 `triton 3.2.0 mtgpu`). In this mode:
   - Compilation (`triton.compile`) delegates to a persistent lightweight worker
     running the host's `triton` (`mtgpu`) Python interpreter and caches `.mubin`
     binaries + metadata on disk.
   - Execution (`CompiledKernel._init_handles` / `.run`) loads `.mubin` in-process
     via a native CPython C extension (`muModuleLoadData` + `muModuleGetFunction`
     + `muLaunchKernel` directly on `musaStream_t`), matching native `triton_musa`
     kernel launch speed with zero runtime IPC overhead.
"""

from __future__ import annotations

import atexit
import dataclasses
import hashlib
import inspect
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import textwrap
import threading
import types
from collections import namedtuple
from typing import Any, Callable

from . import _build

_LOCK = threading.Lock()
_INSTALLED_MODE: str | None = None  # None | "native" | "bridge" | "unavailable"
_TRITON_PYTHON: str | None = None
_TRITON_KEY_CACHE: str | None = None
_BACKEND_OPTIONS_CACHE: dict[str, Any] | None = None
_WORKER: _TritonCompilerWorker | None = None
_MUSA_UTILS_MOD: Any = None
_LAUNCHER_CACHE: dict[tuple[Any, ...], Any] = {}
_BINARY_HANDLE_CACHE: dict[tuple[str, int], tuple[int, int, int, int]] = {}


# ---------------------------------------------------------------------------
# 1. Environment Probing
# ---------------------------------------------------------------------------


def _probe_python_for_triton_mtgpu(py_exe: str) -> tuple[bool, str, dict[str, Any]]:
    env = os.environ.copy()
    musa_lib = os.path.join(_build.musa_home(), "lib")
    cur_ld = env.get("LD_LIBRARY_PATH", "")
    if musa_lib not in cur_ld.split(":"):
        env["LD_LIBRARY_PATH"] = f"{musa_lib}:{cur_ld}" if cur_ld else musa_lib

    probe_code = textwrap.dedent(
        """
        import json, triton
        backends = getattr(getattr(triton, "backends", None), "backends", {})
        if not isinstance(backends, dict) or ("mtgpu" not in backends and "musa" not in backends):
            raise SystemExit(2)
        from triton.backends.compiler import GPUTarget
        from triton.compiler.compiler import make_backend
        try:
            from triton.runtime.cache import triton_key
            tkey = triton_key()
        except Exception:
            tkey = getattr(triton, "__version__", "3.2.0")
        b = make_backend(GPUTarget("musa", 22, 128))
        def _jsonable(v):
            if isinstance(v, (bool, int, float, str, type(None))):
                return v
            if isinstance(v, (list, tuple)):
                return [_jsonable(x) for x in v]
            return repr(v)
        opts = {k: _jsonable(v) for k, v in b.parse_options({}).__dict__.items()}
        print(json.dumps({"ok": True, "triton_key": tkey, "options": opts}))
        """
    )
    try:
        proc = subprocess.run(
            [py_exe, "-c", probe_code],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode != 0:
            return False, "", {}
        for line in reversed(proc.stdout.strip().splitlines()):
            line = line.strip()
            if line.startswith("{"):
                data = json.loads(line)
                if data.get("ok"):
                    return True, str(data.get("triton_key", "3.2.0")), dict(data.get("options", {}))
    except Exception:
        pass
    return False, "", {}


def _find_triton_python() -> tuple[str | None, str, dict[str, Any]]:
    candidates: list[str] = []
    env_py = os.environ.get("TP_MUSA_TRITON_PYTHON")
    if env_py:
        candidates.append(env_py)
    for name in ("/usr/bin/python3", "python3.10", "python3.11", "python3.12", "python3"):
        p = shutil.which(name) if not os.path.isabs(name) else (name if os.path.exists(name) else None)
        if p and os.path.realpath(p) != os.path.realpath(sys.executable) and p not in candidates:
            candidates.append(p)
    for py_exe in candidates:
        ok, tkey, opts = _probe_python_for_triton_mtgpu(py_exe)
        if ok:
            return py_exe, tkey, opts
    return None, "", {}


def is_triton_musa_available() -> bool:
    mode = ensure_triton_musa_installed()
    return mode in ("native", "bridge")


def triton_musa_mode() -> str:
    return ensure_triton_musa_installed()


# ---------------------------------------------------------------------------
# 2. Native CPython C Extensions for Loading & Launching `.mubin` on MUSA
# ---------------------------------------------------------------------------


def _compile_cpython_musa_ext(name: str, src: str) -> Any:
    cache_dir = os.path.join(_build._cache_root(), "triton_musa_ext")
    os.makedirs(cache_dir, exist_ok=True)
    py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
    key = hashlib.sha256(f"{py_tag}:{name}:{src}".encode("utf-8")).hexdigest()[:20]
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    so_path = os.path.join(cache_dir, f"{name}_{key}{suffix}")

    if not os.path.exists(so_path):
        musa_home = _build.musa_home()
        mu_inc = os.path.join(musa_home, "include")
        mu_lib = os.path.join(musa_home, "lib")
        scheme = sysconfig.get_default_scheme()
        if scheme == "posix_local":
            scheme = "posix_prefix"
        py_inc = sysconfig.get_paths(scheme=scheme)["include"]
        cc = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or "g++"

        fd_src, src_path = tempfile.mkstemp(prefix=f".{name}_", suffix=".cpp", dir=cache_dir)
        fd_out, tmp_so = tempfile.mkstemp(prefix=f".{name}_", suffix=suffix, dir=cache_dir)
        os.close(fd_out)
        try:
            with os.fdopen(fd_src, "w", encoding="utf-8") as fh:
                fh.write(src)
            cmd = [
                cc,
                src_path,
                "-O3",
                "-shared",
                "-fPIC",
                f"-I{mu_inc}",
                f"-I{py_inc}",
                f"-L{mu_lib}",
                f"-Wl,-rpath,{mu_lib}",
                "-lmusa",
                "-o",
                tmp_so,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Failed to compile MUSA Triton C extension {name}:\n{proc.stdout}{proc.stderr}"
                )
            os.replace(tmp_so, so_path)
        finally:
            if os.path.exists(src_path):
                os.unlink(src_path)
            if os.path.exists(tmp_so):
                os.unlink(tmp_so)

    import importlib.util

    spec = importlib.util.spec_from_file_location(name, so_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_MUSA_UTILS_C_SRC = r"""
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <musa.h>
#include <stdint.h>
#include <string.h>

static bool musa_check(MUresult code, const char* file, int line) {
    if (code == MUSA_SUCCESS) return true;
    const char* msg = "unknown MUSA error";
    muGetErrorString(code, &msg);
    PyErr_Format(PyExc_RuntimeError, "Triton-MUSA driver error at %s:%d: %s (%d)", file, line, msg, (int)code);
    return false;
}

static PyObject* load_binary(PyObject* self, PyObject* args) {
    const char* name = nullptr;
    const char* data = nullptr;
    Py_ssize_t data_size = 0;
    int shared = 0;
    int device = 0;
    if (!PyArg_ParseTuple(args, "sy#ii", &name, &data, &data_size, &shared, &device)) {
        return nullptr;
    }

    MUmodule mod = nullptr;
    MUfunction fun = nullptr;
    int32_t n_regs = 0;
    int32_t n_spills = 0;
    MUresult rc = MUSA_SUCCESS;

    Py_BEGIN_ALLOW_THREADS;
    MUcontext pctx = nullptr;
    rc = muCtxGetCurrent(&pctx);
    if (rc == MUSA_SUCCESS && !pctx) {
        MUdevice dev = 0;
        rc = muDeviceGet(&dev, device);
        if (rc == MUSA_SUCCESS) rc = muDevicePrimaryCtxRetain(&pctx, dev);
        if (rc == MUSA_SUCCESS) rc = muCtxSetCurrent(pctx);
    }
    if (rc == MUSA_SUCCESS) rc = muModuleLoadData(&mod, data);
    if (rc == MUSA_SUCCESS) rc = muModuleGetFunction(&fun, mod, name);
    if (rc == MUSA_SUCCESS) rc = muFuncGetAttribute(&n_regs, MU_FUNC_ATTRIBUTE_NUM_REGS, fun);
    if (rc == MUSA_SUCCESS) rc = muFuncGetAttribute(&n_spills, MU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fun);
    if (rc == MUSA_SUCCESS && shared > 0) {
        // Best-effort dynamic shared memory attribute (matches mtgpu/driver.c)
        muFuncSetAttribute(fun, MU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared);
    }
    Py_END_ALLOW_THREADS;

    if (!musa_check(rc, __FILE__, __LINE__)) {
        return nullptr;
    }
    n_spills /= 4;
    return Py_BuildValue("(KKii)", (unsigned long long)(uintptr_t)mod,
                         (unsigned long long)(uintptr_t)fun, (int)n_regs, (int)n_spills);
}

static PyMethodDef Methods[] = {
    {"load_binary", load_binary, METH_VARARGS, "Load a .mubin ELF into MUSA driver"},
    {nullptr, nullptr, 0, nullptr},
};

static struct PyModuleDef ModuleDef = {
    PyModuleDef_HEAD_INIT,
    "tp_musa_triton_utils",
    nullptr,
    -1,
    Methods,
};

PyMODINIT_FUNC PyInit_tp_musa_triton_utils(void) {
    return PyModule_Create(&ModuleDef);
}
"""


def _get_musa_utils() -> Any:
    global _MUSA_UTILS_MOD
    if _MUSA_UTILS_MOD is None:
        _MUSA_UTILS_MOD = _compile_cpython_musa_ext("tp_musa_triton_utils", _MUSA_UTILS_C_SRC)
    return _MUSA_UTILS_MOD


def _ty_to_cpp(ty: str) -> str:
    if ty.startswith("*"):
        return "MUdeviceptr"
    return {
        "i1": "int32_t",
        "i8": "int8_t",
        "i16": "int16_t",
        "i32": "int32_t",
        "i64": "int64_t",
        "u1": "uint32_t",
        "u8": "uint8_t",
        "u16": "uint16_t",
        "u32": "uint32_t",
        "u64": "uint64_t",
        "fp16": "float",
        "bf16": "float",
        "fp32": "float",
        "f32": "float",
        "fp64": "double",
    }[ty]


def _get_or_compile_launcher(
    signature: list[tuple[int, str]],
    constant_indices: frozenset[int],
    warp_size: int,
) -> Any:
    """Compile (once per signature + warp_size) a zero-overhead CPython `.mubin` launcher."""
    key = (tuple(signature), tuple(sorted(constant_indices)), warp_size)
    cached = _LAUNCHER_CACHE.get(key)
    if cached is not None:
        return cached

    def _extracted_type(ty: str) -> str:
        return "PyObject*" if ty.startswith("*") else _ty_to_cpp(ty)

    def _fmt(cpp_ty: str) -> str:
        return {
            "PyObject*": "O",
            "float": "f",
            "double": "d",
            "int8_t": "b",
            "int16_t": "h",
            "int32_t": "i",
            "int64_t": "L",
            "uint8_t": "B",
            "uint16_t": "H",
            "uint32_t": "I",
            "uint64_t": "K",
        }[cpp_ty]

    # Non-constant params passed to launch(...)
    runtime_sig = [(i, ty) for i, ty in signature if i not in constant_indices]
    arg_decls = ", ".join(f"{_ty_to_cpp(ty)} arg{i}" for i, ty in runtime_sig)
    args_fmt = "".join(_fmt(_extracted_type(ty)) for _, ty in runtime_sig)
    full_fmt = "iiiKKOOOO" + args_fmt
    var_decls = "\n  ".join(f"{_extracted_type(ty)} _arg{i};" for i, ty in runtime_sig)
    parse_refs = (
        ", " + ", ".join(f"&_arg{i}" for i, _ in runtime_sig) if runtime_sig else ""
    )

    ptr_extract_lines: list[str] = []
    call_args: list[str] = []
    for i, ty in runtime_sig:
        if ty.startswith("*"):
            ptr_extract_lines.append(
                f"  DevicePtrInfo ptr_info{i} = getPointer(_arg{i}, {i});\n"
                f"  if (!ptr_info{i}.valid) return nullptr;"
            )
            call_args.append(f"ptr_info{i}.dev_ptr")
        else:
            call_args.append(f"_arg{i}")

    params_init = ", ".join(f"&arg{i}" for i, _ in runtime_sig)
    params_decl = f"void* params[] = {{ {params_init} }};" if runtime_sig else "void* params[] = { nullptr };"

    src = f"""
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <musa.h>
#include <stdint.h>
#include <stdbool.h>

static inline void gpuAssert(MUresult code, const char* file, int line) {{
    if (code != MUSA_SUCCESS) {{
        const char* str = "unknown MUSA error";
        muGetErrorString(code, &str);
        PyErr_Format(PyExc_RuntimeError, "Triton Error [MUSA] at %s:%d: %s (%d)", file, line, str, (int)code);
    }}
}}

#define MUSA_CHECK(ans) gpuAssert((ans), __FILE__, __LINE__)

struct DevicePtrInfo {{
    MUdeviceptr dev_ptr;
    bool valid;
}};

static inline DevicePtrInfo getPointer(PyObject* obj, int idx) {{
    DevicePtrInfo info{{0, true}};
    if (PyLong_Check(obj)) {{
        info.dev_ptr = (MUdeviceptr)PyLong_AsUnsignedLongLong(obj);
        return info;
    }}
    if (obj == Py_None) {{
        return info;
    }}
    PyObject* method = PyObject_GetAttrString(obj, "data_ptr");
    if (method) {{
        PyObject* ret = PyObject_CallNoArgs(method);
        Py_DECREF(method);
        if (!ret) {{
            info.valid = false;
            return info;
        }}
        if (!PyLong_Check(ret)) {{
            Py_DECREF(ret);
            PyErr_SetString(PyExc_TypeError, "data_ptr() must return an integer");
            info.valid = false;
            return info;
        }}
        info.dev_ptr = (MUdeviceptr)PyLong_AsUnsignedLongLong(ret);
        Py_DECREF(ret);
        return info;
    }}
    PyErr_Format(PyExc_TypeError, "Pointer argument %d must be int or Tensor with data_ptr()", idx);
    info.valid = false;
    return info;
}}

static void _launch(
    int gridX, int gridY, int gridZ, int num_warps, int shared_memory,
    MUstream stream, MUfunction function{', ' + arg_decls if arg_decls else ''}
) {{
    {params_decl}
    if (gridX > 0 && gridY > 0 && gridZ > 0) {{
        MUSA_CHECK(muLaunchKernel(
            function, gridX, gridY, gridZ, {warp_size} * num_warps, 1, 1,
            shared_memory, stream, params, nullptr
        ));
    }}
}}

static PyObject* launch(PyObject* self, PyObject* args) {{
    int gridX, gridY, gridZ;
    unsigned long long _stream = 0;
    unsigned long long _function = 0;
    PyObject* kernel_metadata = nullptr;
    PyObject* launch_metadata = nullptr;
    PyObject* launch_enter_hook = nullptr;
    PyObject* launch_exit_hook = nullptr;
    {var_decls}
    if (!PyArg_ParseTuple(args, "{full_fmt}",
            &gridX, &gridY, &gridZ, &_stream, &_function,
            &kernel_metadata, &launch_metadata, &launch_enter_hook, &launch_exit_hook{parse_refs})) {{
        return nullptr;
    }}

    int num_warps = 4, num_ctas = 1, shared_memory = 0, cx = 1, cy = 1, cz = 1;
    if (PyTuple_Check(kernel_metadata) && PyTuple_Size(kernel_metadata) >= 6) {{
        if (!PyArg_ParseTuple(kernel_metadata, "iiiiii", &num_warps, &num_ctas, &shared_memory, &cx, &cy, &cz)) {{
            return nullptr;
        }}
    }}

    if (launch_enter_hook && launch_enter_hook != Py_None) {{
        PyObject* ret = PyObject_CallOneArg(launch_enter_hook, launch_metadata);
        if (!ret) return nullptr;
        Py_DECREF(ret);
    }}

{chr(10).join(ptr_extract_lines)}

    Py_BEGIN_ALLOW_THREADS;
    _launch(
        gridX, gridY, gridZ, num_warps, shared_memory,
        (MUstream)(uintptr_t)_stream, (MUfunction)(uintptr_t)_function{', ' + ', '.join(call_args) if call_args else ''}
    );
    Py_END_ALLOW_THREADS;

    if (PyErr_Occurred()) return nullptr;

    if (launch_exit_hook && launch_exit_hook != Py_None) {{
        PyObject* ret = PyObject_CallOneArg(launch_exit_hook, launch_metadata);
        if (!ret) return nullptr;
        Py_DECREF(ret);
    }}
    Py_RETURN_NONE;
}}

static PyMethodDef Methods[] = {{
    {{"launch", launch, METH_VARARGS, "Launch Triton-MUSA .mubin kernel"}},
    {{nullptr, nullptr, 0, nullptr}},
}};

static struct PyModuleDef ModuleDef = {{
    PyModuleDef_HEAD_INIT,
    "tp_musa_triton_launcher",
    nullptr,
    -1,
    Methods,
}};

PyMODINIT_FUNC PyInit_tp_musa_triton_launcher(void) {{
    return PyModule_Create(&ModuleDef);
}}
"""
    mod = _compile_cpython_musa_ext("tp_musa_triton_launcher", src)
    _LAUNCHER_CACHE[key] = mod.launch
    return mod.launch


# ---------------------------------------------------------------------------
# 3. Persistent Python 3.10 Triton (`mtgpu`) Compiler Worker
# ---------------------------------------------------------------------------

_WORKER_SCRIPT = textwrap.dedent(
    r"""
    import hashlib
    import json
    import os
    import sys
    import types
    import traceback

    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import ASTSource, AttrsDescriptor

    # Activate mtgpu driver once
    try:
        import triton.backends
        import triton.runtime.driver as _tdrv
        _mtgpu = triton.backends.backends.get("mtgpu") or triton.backends.backends.get("musa")
        if _mtgpu is not None:
            _tdrv.driver.set_active(_mtgpu.driver())
    except Exception:
        pass

    _HELPERS_LOADED = False

    def _ensure_stax_helpers(triton_helpers_path: str):
        global _HELPERS_LOADED
        if _HELPERS_LOADED or not triton_helpers_path or not os.path.exists(triton_helpers_path):
            return
        _HELPERS_LOADED = True

        # Create minimal dummy `tensorplay` package tree so `triton_helpers.py`
        # loads all of STAX's `@triton.jit` helpers with REAL Python 3.10 triton/tl!
        def _mkpkg(name):
            m = sys.modules.get(name)
            if m is None:
                m = types.ModuleType(name)
                m.__path__ = []
                sys.modules[name] = m
            return m

        tp_mod = _mkpkg("tensorplay")
        class _Dummy: pass
        tp_mod.Tensor = _Dummy
        tp_mod.SymInt = _Dummy
        tp_mod.SymFloat = _Dummy
        tp_mod.SymBool = _Dummy
        tp_mod.cuda = types.SimpleNamespace(is_available=lambda: False)
        tp_mod.version = types.SimpleNamespace(hip=None)

        _mkpkg("tensorplay.compiler")
        _mkpkg("tensorplay.compiler.backends")
        _mkpkg("tensorplay.compiler.backends.stax")
        rt_pkg = _mkpkg("tensorplay.compiler.backends.stax.runtime")

        tc = types.ModuleType("tensorplay.compiler.backends.stax.runtime.triton_compat")
        tc.triton = triton
        tc.tl = tl
        tc.JITFunction = triton.runtime.jit.JITFunction
        tc.KernelInterface = triton.runtime.jit.KernelInterface
        tc.Config = triton.Config
        tc.ASTSource = ASTSource
        tc.GPUTarget = GPUTarget
        try:
            from triton.language.standard import _log2
        except Exception:
            _log2 = None
        tc._log2 = _log2
        try:
            from triton.language.extra import libdevice as _ld
            tc.libdevice = _ld
        except Exception:
            tc.libdevice = getattr(getattr(tl, "extra", None), "libdevice", tl.math)
        tc.math = tl.math
        import inspect as _insp
        tc.builtins_use_semantic_kwarg = "_semantic" in _insp.signature(tl.core.view).parameters
        sys.modules["tensorplay.compiler.backends.stax.runtime.triton_compat"] = tc
        rt_pkg.triton_compat = tc

        th = types.ModuleType("tensorplay.compiler.backends.stax.runtime.triton_helpers")
        th.__file__ = triton_helpers_path
        th.__package__ = "tensorplay.compiler.backends.stax.runtime"
        sys.modules["tensorplay.compiler.backends.stax.runtime.triton_helpers"] = th
        rt_pkg.triton_helpers = th
        with open(triton_helpers_path, "r", encoding="utf-8") as fh:
            code = compile(fh.read(), triton_helpers_path, "exec")
        exec(code, th.__dict__)

    def _compile_one(req: dict) -> dict:
        _ensure_stax_helpers(req.get("triton_helpers_path", ""))

        ns = {
            "triton": triton,
            "tl": tl,
        }
        th = sys.modules.get("tensorplay.compiler.backends.stax.runtime.triton_helpers")
        if th is not None:
            ns["triton_helpers"] = th
            ns["libdevice"] = th.libdevice
            ns["tl_math"] = th.math
            ns["math"] = th.math

        out_dir = req["out_dir"]
        os.makedirs(out_dir, exist_ok=True)

        # Execute any extra local @triton.jit helpers first
        for idx, h_src in enumerate(req.get("extra_helpers", [])):
            h_path = os.path.join(out_dir, f"_helper_{idx}.py")
            with open(h_path, "w", encoding="utf-8") as hf:
                hf.write(h_src)
            exec(compile(h_src, h_path, "exec"), ns)

        fn_src = req["fn_src"]
        fn_name = req["fn_name"]
        fn_path = os.path.join(out_dir, f"{fn_name}_src.py")
        with open(fn_path, "w", encoding="utf-8") as ff:
            ff.write(fn_src)
        exec(compile(fn_src, fn_path, "exec"), ns)
        fn = ns[fn_name]
        if not isinstance(fn, triton.runtime.jit.JITFunction):
            fn = triton.jit(fn)

        sig_in = req["signature"]
        # Triton 3.2 ASTSource expects signature keyed by arg_name (str -> type str)
        signature = {str(k): str(v) for k, v in sig_in.items()}
        constants = {}
        for k, v in req.get("constants", {}).items():
            # Convert string keys if needed; preserve int/float/bool/None
            constants[str(k)] = v

        div16 = tuple(int(x) for x in req.get("divisible_by_16", []))
        eq1 = tuple(int(x) for x in req.get("equal_to_1", []))
        attrs = AttrsDescriptor(
            params={"tt.divisibility": div16, "tt.equal_to_1": eq1},
            values={"tt.divisibility": 16, "tt.equal_to_1": 1},
        )

        src = ASTSource(fn, signature=signature, constants=constants, attrs=attrs)
        tgt = req["target"]
        target = GPUTarget(tgt["backend"], int(tgt["arch"]), int(tgt["warp_size"]))
        options = dict(req.get("options", {}))
        # Filter options to only those accepted by mtgpu backend
        from triton.compiler.compiler import make_backend
        valid_keys = set(make_backend(target).parse_options({}).__dict__.keys())
        options = {k: v for k, v in options.items() if k in valid_keys}
        options.setdefault("sanitize_overflow", False)

        binary = triton.compile(src, target=target, options=options)

        mubin = binary.asm.get("mubin")
        if mubin is None:
            # Fallback to first binary blob
            for k, v in binary.asm.items():
                if isinstance(v, (bytes, bytearray)):
                    mubin = bytes(v)
                    break
        if isinstance(mubin, str):
            mubin = mubin.encode("latin1")
        if not isinstance(mubin, (bytes, bytearray)):
            raise RuntimeError(f"triton.compile produced no mubin bytes: keys={list(binary.asm.keys())}")

        out_dir = req["out_dir"]
        os.makedirs(out_dir, exist_ok=True)
        mubin_path = os.path.join(out_dir, f"{binary.metadata.name}.mubin")
        with open(mubin_path, "wb") as fh:
            fh.write(mubin)

        md = binary.metadata
        cluster_dims = list(getattr(md, "cluster_dims", (1, 1, 1)))
        # Build positional signature list for the C launcher
        arg_names = list(fn.arg_names)
        pos_sig = []
        const_indices = []
        for idx, aname in enumerate(arg_names):
            if aname in signature:
                pos_sig.append([idx, signature[aname]])
            if aname in constants or idx in getattr(fn, "constexprs", ()):
                const_indices.append(idx)

        return {
            "ok": True,
            "mubin_path": mubin_path,
            "hash": str(binary.hash),
            "name": str(md.name),
            "shared": int(getattr(md, "shared", 0)),
            "num_warps": int(getattr(md, "num_warps", options.get("num_warps", 4))),
            "num_ctas": int(getattr(md, "num_ctas", 1)),
            "cluster_dims": cluster_dims,
            "warp_size": int(getattr(md, "warp_size", tgt["warp_size"])),
            "global_scratch_size": int(getattr(md, "global_scratch_size", 0)),
            "profile_scratch_size": int(getattr(md, "profile_scratch_size", 0)),
            "pos_sig": pos_sig,
            "const_indices": const_indices,
        }

    # Persistent request loop (JSON lines over stdin/stdout)
    for raw_line in sys.stdin:
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        try:
            req = json.loads(raw_line)
            resp = _compile_one(req)
        except Exception as e:
            resp = {"ok": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    """
)


class _TritonCompilerWorker:
    def __init__(self, py_exe: str) -> None:
        self._py_exe = py_exe
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        env = os.environ.copy()
        musa_lib = os.path.join(_build.musa_home(), "lib")
        cur_ld = env.get("LD_LIBRARY_PATH", "")
        if musa_lib not in cur_ld.split(":"):
            env["LD_LIBRARY_PATH"] = f"{musa_lib}:{cur_ld}" if cur_ld else musa_lib
        self._proc = subprocess.Popen(
            [self._py_exe, "-u", "-c", _WORKER_SCRIPT],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        return self._proc

    def compile(self, req: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            proc = self._ensure_started()
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps(req) + "\n")
            proc.stdin.flush()
            while True:
                line = proc.stdout.readline()
                if not line:
                    err = proc.stderr.read() if proc.stderr else ""
                    self._proc = None
                    raise RuntimeError(f"Triton-MUSA compiler worker exited unexpectedly:\n{err}")
                line = line.strip()
                if line.startswith("{"):
                    return json.loads(line)

    def close(self) -> None:
        with self._lock:
            if self._proc is not None:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=2)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
                self._proc = None


def _get_worker() -> _TritonCompilerWorker:
    global _WORKER
    if _WORKER is None:
        assert _TRITON_PYTHON is not None
        _WORKER = _TritonCompilerWorker(_TRITON_PYTHON)
        atexit.register(_WORKER.close)
    return _WORKER


# ---------------------------------------------------------------------------
# 4. Bridge `triton` Module Objects (Matching Triton 3.2 API Expected by STAX)
# ---------------------------------------------------------------------------

GPUTarget = namedtuple("GPUTarget", ["backend", "arch", "warp_size"])

KernelMetadata = namedtuple(
    "KernelMetadata",
    [
        "name",
        "shared",
        "num_warps",
        "num_ctas",
        "cluster_dims",
        "warp_size",
        "global_scratch_size",
        "profile_scratch_size",
        "hash",
    ],
)


@dataclasses.dataclass
class AttrsDescriptor:
    divisible_by_16: tuple[int, ...] = ()
    equal_to_1: tuple[int, ...] = ()


class KernelInterface:
    def run(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError


class Config:
    def __init__(
        self,
        kwargs: dict[str, Any],
        num_warps: int = 4,
        num_stages: int = 1,
        num_ctas: int = 1,
        maxnreg: int | None = None,
        pre_hook: Any = None,
        **extra: Any,
    ) -> None:
        self.kwargs = dict(kwargs)
        self.num_warps = num_warps
        self.num_stages = num_stages
        self.num_ctas = num_ctas
        self.maxnreg = maxnreg
        self.pre_hook = pre_hook
        for k, v in extra.items():
            setattr(self, k, v)

    def all_kwargs(self) -> dict[str, Any]:
        return {
            **self.kwargs,
            "num_warps": self.num_warps,
            "num_stages": self.num_stages,
            "num_ctas": self.num_ctas,
        }

    def __repr__(self) -> str:
        return (
            f"Config(kwargs={self.kwargs!r}, num_warps={self.num_warps}, "
            f"num_stages={self.num_stages}, num_ctas={self.num_ctas})"
        )


@dataclasses.dataclass
class _KernelParam:
    num: int
    name: str
    is_constexpr: bool


class JITFunction(KernelInterface):
    def __init__(self, fn: Callable[..., Any]) -> None:
        self.fn = fn
        self.__name__ = fn.__name__
        self.__module__ = fn.__module__
        self.__doc__ = fn.__doc__
        self.src = self._extract_source(fn)
        sig = inspect.signature(fn)
        self.arg_names: list[str] = []
        self.params: list[_KernelParam] = []
        self.constexprs: list[int] = []
        for idx, (pname, param) in enumerate(sig.parameters.items()):
            self.arg_names.append(pname)
            ann = param.annotation
            is_ce = (
                ann is _TLConstexpr
                or (isinstance(ann, str) and "constexpr" in ann)
                or getattr(ann, "__name__", "") == "constexpr"
            )
            self.params.append(_KernelParam(idx, pname, is_ce))
            if is_ce:
                self.constexprs.append(idx)
        self.hash = hashlib.sha256(self.src.encode("utf-8")).hexdigest()[:32]

    @staticmethod
    def _extract_source(fn: Callable[..., Any]) -> str:
        try:
            raw = textwrap.dedent(inspect.getsource(fn))
            # Strip leading decorator lines (@triton.jit, @triton_heuristics.*, etc.)
            lines = raw.splitlines()
            start = 0
            for i, ln in enumerate(lines):
                if ln.lstrip().startswith("def "):
                    start = i
                    break
            return "\n".join(lines[start:])
        except Exception:
            return f"def {fn.__name__}(): pass"

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.fn(*args, **kwargs)


class ASTSource:
    def __init__(
        self,
        fn: JITFunction,
        signature: dict[str, str],
        constants: dict[str, Any] | None = None,
        attrs: AttrsDescriptor | None = None,
    ) -> None:
        self.fn = fn
        self.signature = dict(signature)
        self.constants = dict(constants or {})
        self.attrs = attrs if attrs is not None else AttrsDescriptor()


class CompiledKernel:
    launch_enter_hook: Any = None
    launch_exit_hook: Any = None

    def __init__(
        self,
        src: ASTSource,
        metadata: KernelMetadata,
        mubin_path: str,
        pos_sig: list[tuple[int, str]],
        const_indices: list[int],
    ) -> None:
        self.src = src
        self.metadata = metadata
        self.hash = metadata.hash
        self.name = metadata.name
        self.shared = metadata.shared
        self.num_warps = metadata.num_warps
        self.num_ctas = metadata.num_ctas
        self.cluster_dims = metadata.cluster_dims
        self.packed_metadata = (
            metadata.num_warps,
            metadata.num_ctas,
            metadata.shared,
            metadata.cluster_dims[0],
            metadata.cluster_dims[1],
            metadata.cluster_dims[2],
        )
        self._mubin_path = mubin_path
        self._pos_sig = [(int(i), str(t)) for i, t in pos_sig]
        self._const_indices = frozenset(int(i) for i in const_indices)
        with open(mubin_path, "rb") as fh:
            self._mubin_bytes = fh.read()
        self.asm: dict[str, Any] = {"mubin": self._mubin_bytes}
        self.module: int | None = None
        self.function: int | None = None
        self.n_regs: int = 0
        self.n_spills: int = 0
        self.run: Any = None

    def launch_metadata(self, grid: Any, stream: Any, *args: Any) -> None:
        return None

    def _init_handles(self) -> None:
        if self.function is not None and self.run is not None:
            return
        import tensorplay as tp

        dev = int(tp.musa.current_device()) if tp.musa.is_available() else 0
        bkey = (self.hash, dev)
        cached = _BINARY_HANDLE_CACHE.get(bkey)
        if cached is None:
            utils = _get_musa_utils()
            cached = utils.load_binary(self.name, self._mubin_bytes, int(self.shared), dev)
            _BINARY_HANDLE_CACHE[bkey] = cached
        self.module, self.function, self.n_regs, self.n_spills = cached
        self.run = _get_or_compile_launcher(
            self._pos_sig, self._const_indices, int(self.metadata.warp_size)
        )


def _find_triton_helpers_path() -> str:
    try:
        import tensorplay.compiler.backends.stax.runtime.triton_helpers as _th

        return getattr(_th, "__file__", "") or ""
    except Exception:
        pass
    try:
        import tensorplay as tp

        root = os.path.dirname(os.path.abspath(tp.__file__))
        cand = os.path.join(root, "compiler", "backends", "stax", "runtime", "triton_helpers.py")
        if os.path.exists(cand):
            return cand
    except Exception:
        pass
    return ""


def _collect_extra_jit_helpers(fn: JITFunction) -> list[str]:
    """Collect any local `@triton.jit` helper functions referenced by `fn` in its module globals."""
    helpers: list[str] = []
    globs = getattr(fn.fn, "__globals__", None)
    if not isinstance(globs, dict):
        return helpers
    seen: set[str] = {fn.__name__}
    for name, obj in globs.items():
        if name in seen:
            continue
        if isinstance(obj, JITFunction) and getattr(obj, "__module__", "") == fn.__module__:
            if name in fn.src:
                seen.add(name)
                helpers.append("@triton.jit\n" + obj.src)
    return helpers


def _bridge_compile(
    src: ASTSource,
    target: GPUTarget | None = None,
    options: dict[str, Any] | None = None,
    **kwargs: Any,
) -> CompiledKernel:
    if target is None:
        target = GPUTarget("musa", 22, 128)
    opts = dict(options or {})

    # Convert signature/constants to JSON-safe dicts
    sig_clean = {str(k): str(v) for k, v in src.signature.items()}
    const_clean: dict[str, Any] = {}
    for k, v in src.constants.items():
        if isinstance(v, (bool, int, float, str)) or v is None:
            const_clean[str(k)] = v
        else:
            const_clean[str(k)] = int(v) if hasattr(v, "__int__") else str(v)

    div16 = list(getattr(src.attrs, "divisible_by_16", ()))
    eq1 = list(getattr(src.attrs, "equal_to_1", ()))
    extra_helpers = _collect_extra_jit_helpers(src.fn)

    cache_key_obj = (
        "triton_musa_bridge_v1",
        _TRITON_KEY_CACHE,
        src.fn.src,
        extra_helpers,
        src.fn.__name__,
        sorted(sig_clean.items()),
        sorted(const_clean.items()),
        div16,
        eq1,
        (target.backend, int(target.arch), int(target.warp_size)),
        sorted((k, repr(v)) for k, v in opts.items()),
    )
    key = hashlib.sha256(repr(cache_key_obj).encode("utf-8")).hexdigest()[:24]
    cache_dir = os.path.join(_build._cache_root(), "triton_musa_cache", key)
    meta_path = os.path.join(cache_dir, "meta.json")

    resp: dict[str, Any] | None = None
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as fh:
                cached_resp = json.load(fh)
            if os.path.exists(cached_resp.get("mubin_path", "")):
                resp = cached_resp
        except Exception:
            resp = None

    if resp is None:
        req = {
            "triton_helpers_path": _find_triton_helpers_path(),
            "extra_helpers": extra_helpers,
            "fn_src": src.fn.src,
            "fn_name": src.fn.__name__,
            "signature": sig_clean,
            "constants": const_clean,
            "divisible_by_16": div16,
            "equal_to_1": eq1,
            "target": {
                "backend": "musa" if target.backend in ("musa", "mtgpu") else target.backend,
                "arch": int(target.arch),
                "warp_size": int(target.warp_size),
            },
            "options": {
                k: v for k, v in opts.items() if isinstance(v, (bool, int, float, str, type(None)))
            },
            "out_dir": cache_dir,
        }
        resp = _get_worker().compile(req)
        if not resp.get("ok"):
            raise CompilationError(
                f"Triton-MUSA compilation failed for {src.fn.__name__}: {resp.get('error')}\n"
                f"{resp.get('traceback', '')}"
            )
        os.makedirs(cache_dir, exist_ok=True)
        tmp_meta = meta_path + ".tmp"
        with open(tmp_meta, "w", encoding="utf-8") as fh:
            json.dump(resp, fh)
        os.replace(tmp_meta, meta_path)

    cdims = tuple(int(x) for x in resp.get("cluster_dims", [1, 1, 1]))
    md = KernelMetadata(
        name=str(resp["name"]),
        shared=int(resp["shared"]),
        num_warps=int(resp["num_warps"]),
        num_ctas=int(resp["num_ctas"]),
        cluster_dims=cdims,
        warp_size=int(resp["warp_size"]),
        global_scratch_size=int(resp.get("global_scratch_size", 0)),
        profile_scratch_size=int(resp.get("profile_scratch_size", 0)),
        hash=str(resp["hash"]),
    )
    return CompiledKernel(
        src=src,
        metadata=md,
        mubin_path=str(resp["mubin_path"]),
        pos_sig=resp["pos_sig"],
        const_indices=resp["const_indices"],
    )


class CompilationError(RuntimeError):
    pass


class OutOfResources(RuntimeError):
    pass


class PTXASError(RuntimeError):
    pass


class _TLConstexpr:
    def __init__(self, value: Any = None) -> None:
        self.value = value


class _TLDtype:
    def __init__(self, name: str, primitive_bitwidth: int = 32) -> None:
        self.name = name
        self.primitive_bitwidth = primitive_bitwidth

    def __repr__(self) -> str:
        return f"tl.{self.name}"


class _DummyBackend:
    binary_ext = "mubin"

    def __init__(self, target: GPUTarget) -> None:
        self.target = target

    def hash(self) -> str:
        return f"mtgpu-{self.target.arch}-{self.target.warp_size}-{_TRITON_KEY_CACHE or '3.2.0'}"

    def parse_options(self, options: dict[str, Any]) -> types.SimpleNamespace:
        base = dict(_BACKEND_OPTIONS_CACHE or {
            "num_warps": 4,
            "num_ctas": 1,
            "num_stages": 1,
            "maxnreg": None,
            "cluster_dims": (1, 1, 1),
            "enable_fp_fusion": True,
            "debug": False,
            "sanitize_overflow": False,
        })
        base.update(options)
        if "extern_libs" in base and isinstance(base["extern_libs"], list):
            base["extern_libs"] = tuple(tuple(x) for x in base["extern_libs"] if isinstance(x, (list, tuple)) and len(x) == 2)
        if "cluster_dims" in base and isinstance(base["cluster_dims"], list):
            base["cluster_dims"] = tuple(int(x) for x in base["cluster_dims"])
        return types.SimpleNamespace(**base)


def _install_bridge_modules() -> None:
    """Populate `sys.modules['triton']` and submodules for bridge mode."""
    triton_mod = types.ModuleType("triton")
    triton_mod.__version__ = "3.2.0"
    triton_mod.__path__ = []
    triton_mod.Config = Config
    triton_mod.compile = _bridge_compile
    triton_mod.cdiv = lambda x, y: (x + y - 1) // y
    triton_mod.next_power_of_2 = lambda n: 1 if n <= 1 else 1 << (int(n) - 1).bit_length()

    def _jit(fn: Callable[..., Any] | None = None, **kwargs: Any) -> Any:
        if fn is None:
            return lambda f: JITFunction(f)
        return JITFunction(fn)

    triton_mod.jit = _jit

    # triton.language
    tl_mod = types.ModuleType("triton.language")
    tl_mod.__path__ = []
    tl_mod.constexpr = _TLConstexpr
    tl_mod.dtype = _TLDtype
    for dt_name, bw in [
        ("int1", 1), ("int8", 8), ("int16", 16), ("int32", 32), ("int64", 64),
        ("uint8", 8), ("uint16", 16), ("uint32", 32), ("uint64", 64),
        ("float16", 16), ("bfloat16", 16), ("float32", 32), ("float64", 64),
        ("float8e4nv", 8), ("float8e5", 8), ("float8e4b15", 8),
    ]:
        setattr(tl_mod, dt_name, _TLDtype(dt_name, bw))
    tl_mod.PropagateNan = types.SimpleNamespace(ALL=1, NONE=0)

    tl_core = types.ModuleType("triton.language.core")
    tl_core.view = lambda x, shape, _semantic=None: x
    tl_core.constexpr = _TLConstexpr
    tl_mod.core = tl_core

    tl_std = types.ModuleType("triton.language.standard")
    tl_std._log2 = lambda x: x
    tl_mod.standard = tl_std

    tl_math = types.ModuleType("triton.language.math")
    tl_mod.math = tl_math

    tl_extra = types.ModuleType("triton.language.extra")
    tl_extra.__path__ = []
    tl_libdev = types.ModuleType("triton.language.extra.libdevice")
    tl_extra.libdevice = tl_libdev
    tl_mod.extra = tl_extra
    triton_mod.language = tl_mod

    # triton.compiler
    comp_pkg = types.ModuleType("triton.compiler")
    comp_pkg.__path__ = []
    comp_pkg.CompiledKernel = CompiledKernel
    comp_pkg.ASTSource = ASTSource
    comp_pkg.AttrsDescriptor = AttrsDescriptor

    comp_mod = types.ModuleType("triton.compiler.compiler")
    comp_mod.CompiledKernel = CompiledKernel
    comp_mod.ASTSource = ASTSource
    comp_mod.AttrsDescriptor = AttrsDescriptor
    comp_mod.make_backend = lambda target: _DummyBackend(target)
    comp_mod.triton_key = lambda: _TRITON_KEY_CACHE or "3.2.0-musa-bridge"

    comp_err = types.ModuleType("triton.compiler.errors")
    comp_err.CompilationError = CompilationError
    comp_pkg.compiler = comp_mod
    comp_pkg.errors = comp_err
    triton_mod.compiler = comp_pkg

    # triton.backends
    backends_pkg = types.ModuleType("triton.backends")
    backends_pkg.__path__ = []

    class _MTGPUDriver:
        @staticmethod
        def is_active() -> bool:
            return True

        @staticmethod
        def get_current_device() -> int:
            import tensorplay as tp

            return int(tp.musa.current_device()) if tp.musa.is_available() else 0

        @staticmethod
        def get_current_stream(device: int | None = None) -> int:
            import tensorplay as tp

            idx = int(device) if device is not None else _MTGPUDriver.get_current_device()
            return int(tp.musa.current_stream(idx).musa_stream)

        @staticmethod
        def get_current_target() -> GPUTarget:
            import tensorplay as tp

            if tp.musa.is_available():
                props = tp.musa.get_device_properties(tp.musa.current_device())
                cc = int(props.major) * 10 + int(props.minor)
                ws = int(getattr(props, "warp_size", 128 if cc < 31 else 32))
                return GPUTarget("musa", cc, ws)
            return GPUTarget("musa", 22, 128)

        @staticmethod
        def get_device_interface() -> Any:
            import tensorplay as tp

            return tp.musa

        @property
        def utils(self) -> Any:
            return _get_musa_utils()

    backends_pkg.backends = {
        "mtgpu": types.SimpleNamespace(driver=_MTGPUDriver),
    }
    backends_comp = types.ModuleType("triton.backends.compiler")
    backends_comp.GPUTarget = GPUTarget
    backends_comp.AttrsDescriptor = AttrsDescriptor
    backends_pkg.compiler = backends_comp
    triton_mod.backends = backends_pkg

    # triton.runtime
    rt_pkg = types.ModuleType("triton.runtime")
    rt_pkg.__path__ = []

    rt_jit = types.ModuleType("triton.runtime.jit")
    rt_jit.JITFunction = JITFunction
    rt_jit.KernelInterface = KernelInterface

    rt_auto = types.ModuleType("triton.runtime.autotuner")
    rt_auto.OutOfResources = OutOfResources
    rt_auto.PTXASError = PTXASError

    rt_cache = types.ModuleType("triton.runtime.cache")
    rt_cache.triton_key = lambda: _TRITON_KEY_CACHE or "3.2.0-musa-bridge"

    rt_drv = types.ModuleType("triton.runtime.driver")
    _drv_inst = _MTGPUDriver()
    rt_drv.active = _drv_inst
    rt_drv.set_active = lambda d: None
    rt_drv.driver = types.SimpleNamespace(active=_drv_inst, set_active=lambda d: None)

    rt_err = types.ModuleType("triton.runtime.errors")
    rt_err.OutOfResources = OutOfResources
    rt_err.PTXASError = PTXASError

    rt_pkg.jit = rt_jit
    rt_pkg.autotuner = rt_auto
    rt_pkg.cache = rt_cache
    rt_pkg.driver = rt_drv
    rt_pkg.errors = rt_err
    triton_mod.runtime = rt_pkg

    # triton.testing (used by STAX TritonBenchmarker)
    testing_mod = types.ModuleType("triton.testing")

    def _do_bench(
        fn: Callable[[], Any],
        warmup: int = 25,
        rep: int = 100,
        grad_to_none: Any = None,
        quantiles: Any = None,
        fast_flush: bool = True,
        return_mode: str = "mean",
        device_type: str = "musa",
    ) -> Any:
        import tensorplay as tp

        n_warmup = max(2, min(warmup, 5))
        n_rep = max(5, min(rep, 20))
        for _ in range(n_warmup):
            fn()
        tp.musa.synchronize()
        times: list[float] = []
        for _ in range(n_rep):
            if grad_to_none is not None:
                for x in grad_to_none:
                    x.grad = None
            s = tp.musa.Event(enable_timing=True)
            e = tp.musa.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            e.synchronize()
            times.append(float(s.elapsed_time(e)))
        times.sort()
        if quantiles is not None:
            return [times[min(len(times) - 1, int(q * len(times)))] for q in quantiles]
        if return_mode == "min":
            return times[0]
        if return_mode == "max":
            return times[-1]
        if return_mode == "median":
            return times[len(times) // 2]
        return sum(times) / len(times)

    testing_mod.do_bench = _do_bench
    triton_mod.testing = testing_mod

    import importlib.machinery

    for name, mod in [
        ("triton", triton_mod),
        ("triton.testing", testing_mod),
        ("triton.language", tl_mod),
        ("triton.language.core", tl_core),
        ("triton.language.standard", tl_std),
        ("triton.language.math", tl_math),
        ("triton.language.extra", tl_extra),
        ("triton.language.extra.libdevice", tl_libdev),
        ("triton.compiler", comp_pkg),
        ("triton.compiler.compiler", comp_mod),
        ("triton.compiler.errors", comp_err),
        ("triton.backends", backends_pkg),
        ("triton.backends.compiler", backends_comp),
        ("triton.runtime", rt_pkg),
        ("triton.runtime.jit", rt_jit),
        ("triton.runtime.autotuner", rt_auto),
        ("triton.runtime.cache", rt_cache),
        ("triton.runtime.driver", rt_drv),
        ("triton.runtime.errors", rt_err),
    ]:
        mod.__spec__ = importlib.machinery.ModuleSpec(
            name, loader=None, is_package=hasattr(mod, "__path__")
        )
        sys.modules[name] = mod


def ensure_triton_musa_installed() -> str:
    """Ensure a MUSA-capable `triton` (`native` or `bridge`) is installed in `sys.modules`.

    Returns `"native"`, `"bridge"`, or `"unavailable"`.
    """
    global _INSTALLED_MODE, _TRITON_PYTHON, _TRITON_KEY_CACHE, _BACKEND_OPTIONS_CACHE
    with _LOCK:
        if _INSTALLED_MODE is not None:
            return _INSTALLED_MODE

        # 1. Try native in-process triton with mtgpu/musa backend
        try:
            import triton  # type: ignore[import-not-found]

            if callable(getattr(triton, "jit", None)):
                backends = getattr(getattr(triton, "backends", None), "backends", None)
                if isinstance(backends, dict) and ("mtgpu" in backends or "musa" in backends):
                    _INSTALLED_MODE = "native"
                    return _INSTALLED_MODE
        except Exception:
            pass

        # 2. Try cross-Python bridge to host triton (e.g. Python 3.10 triton 3.2.0 mtgpu)
        py_exe, tkey, opts = _find_triton_python()
        if py_exe is not None:
            _TRITON_PYTHON = py_exe
            _TRITON_KEY_CACHE = tkey
            _BACKEND_OPTIONS_CACHE = opts
            _install_bridge_modules()
            _INSTALLED_MODE = "bridge"
            return _INSTALLED_MODE

        _INSTALLED_MODE = "unavailable"
        return _INSTALLED_MODE
