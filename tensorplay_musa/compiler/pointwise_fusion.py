"""Lean Stage-1 native MUSA FX fusion pass (zero ``triton`` dependency).

Provides two graph-level optimizations that compose directly with Stage-2
``MUSAGraph`` capture/replay:

1. **GEMM-Residual Epilogue Fusion**: rewrites 2-D ``add(matmul(a, b), c)``
   into ``tp.addmm(c, a, b)``, eliminating an extra residual kernel launch and
   full HBM read/write pass.
2. **Contiguous Pointwise Subgraph Fusion**: collapses maximal same-shape
   pointwise FX subgraphs (``>= 2`` ops on MUSA ``fp32`` / ``fp16`` / ``bf16``)
   into a single 128-bit vectorized (``Vec4`` fp32 / ``Vec8`` bf16 & fp16 with
   FP32 register arithmetic) ``.mu`` kernel compiled once with ``mcc -O3`` and
   cached persistently on disk by SHA-256.
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import math
import os
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Sequence
from typing import Any

__all__ = [
    "emit_pointwise_musa_source",
    "fuse_gemm_residual",
    "fuse_musa_graph_module",
    "fuse_pointwise_musa",
]

log = logging.getLogger(__name__)

_COMPILE_LOCK = threading.Lock()
_COMPILED_CACHE: dict[str, tuple[ctypes.CDLL, Any]] = {}

# Canonical op names recognized in pointwise subgraphs.
_UNARY_EXPR: dict[str, str] = {
    "relu": "((x) > 0.0f ? (x) : 0.0f)",
    "neg": "(-(x))",
    "abs": "fabsf(x)",
    "exp": "expf(x)",
    "log": "logf(x)",
    "sqrt": "sqrtf(x)",
    "rsqrt": "rsqrtf(x)",
    "tanh": "tanhf(x)",
    "sigmoid": "(1.0f / (1.0f + expf(-(x))))",
    "silu": "((x) / (1.0f + expf(-(x))))",
    "gelu": "(0.5f * (x) * (1.0f + erff((x) * 0.7071067811865475f)))",
    "square": "((x) * (x))",
    "reciprocal": "(1.0f / (x))",
    "floor": "floorf(x)",
    "ceil": "ceilf(x)",
    "round": "nearbyintf(x)",
}

_BINARY_OPS = frozenset(
    {
        "add",
        "sub",
        "mul",
        "div",
        "truediv",
        "maximum",
        "minimum",
        "pow",
    }
)

_CLAMP_OPS = frozenset({"clamp", "clip"})


def _op_base_name(target: Any) -> str:
    """Normalize an FX node target to its short canonical operator name."""
    if isinstance(target, str):
        name = target
    else:
        raw = getattr(target, "_name", None) or getattr(target, "__name__", None)
        name = str(raw if raw is not None else target)
    # Strip namespaces like "tp.add.Scalar" or "ops.mul.Tensor" -> "add"/"mul".
    if "::" in name:
        name = name.split("::", 1)[1]
    parts = name.split(".")
    if len(parts) >= 2 and parts[0] in ("tp", "ops", "math", "operator", "F"):
        name = parts[1]
    elif parts:
        name = parts[0]
    return name


def _is_scalar_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _fmt_float(val: float) -> str:
    f = float(val)
    if math.isnan(f):
        return "NAN"
    if math.isinf(f):
        return "INFINITY" if f > 0 else "(-INFINITY)"
    text = repr(f)
    if "." not in text and "e" not in text and "E" not in text:
        text += ".0"
    return f"{text}f"


def _device_type_of(dev: Any) -> str:
    if dev is None:
        return ""
    if isinstance(dev, str):
        return dev.split(":", 1)[0].strip().lower()
    t = getattr(dev, "type", None)
    return str(t).strip().lower() if t is not None else ""


def _build_val_map(
    gm: Any, example_inputs: Sequence[Any] = ()
) -> dict[Any, tuple[tuple[int, ...], Any, str]]:
    """Resolve ``(shape, dtype, real_device_type)`` for every FX node.

    During ``tensorplay.compile`` tracing, ``node.meta['val']`` carries ``meta``
    tensors whose ``device.type`` is ``'meta'``.  This pass seeds real device
    types from ``example_inputs`` on placeholders and propagates them in
    topological order so MUSA graphs fuse cleanly even under meta tracing.
    """
    meta_map: dict[Any, tuple[tuple[int, ...], Any, str]] = {}
    if gm is None or not hasattr(gm, "graph"):
        return meta_map

    ph_idx = 0
    for node in gm.graph.nodes:
        val = getattr(node, "meta", {}).get("val")
        ex_val = None
        if node.op == "placeholder":
            if ph_idx < len(example_inputs):
                ex_val = example_inputs[ph_idx]
            ph_idx += 1

        src = ex_val if (ex_val is not None and hasattr(ex_val, "shape") and hasattr(ex_val, "dtype")) else val
        if src is None or not hasattr(src, "shape") or not hasattr(src, "dtype"):
            continue
        shape = tuple(int(s) for s in src.shape)
        dtype = src.dtype
        dev_type = _device_type_of(getattr(src, "device", None))

        if dev_type in ("", "meta"):
            kw_dev = _device_type_of(node.kwargs.get("device")) if node.kwargs else ""
            if kw_dev and kw_dev != "meta":
                dev_type = kw_dev
            else:
                in_devs: set[str] = set()
                for arg in node.args:
                    if arg in meta_map:
                        d = meta_map[arg][2]
                        if d and d != "meta":
                            in_devs.add(d)
                if len(in_devs) == 1:
                    dev_type = next(iter(in_devs))

        meta_map[node] = (shape, dtype, dev_type)
    return meta_map


def _val_meta(
    node: Any,
    val_map: dict[Any, tuple[tuple[int, ...], Any, str]] | None = None,
) -> tuple[tuple[int, ...], Any, str] | None:
    """Return resolved ``(shape, dtype, device_type)`` for ``node``."""
    if val_map is not None and node in val_map:
        return val_map[node]
    val = getattr(node, "meta", {}).get("val")
    if val is None or not hasattr(val, "shape") or not hasattr(val, "dtype"):
        return None
    dev_type = _device_type_of(getattr(val, "device", None))
    return (tuple(int(s) for s in val.shape), val.dtype, dev_type)


def _dtype_tag(dtype: Any) -> str | None:
    text = str(dtype).rsplit(".", 1)[-1].lower()
    if text == "float32":
        return "f32"
    if text == "float16":
        return "f16"
    if text == "bfloat16":
        return "bf16"
    return None


def _is_supported_pointwise_node(
    node: Any,
    expected_shape: tuple[int, ...],
    expected_dtype: Any,
    val_map: dict[Any, Any] | None = None,
) -> bool:
    if node.op not in ("call_function", "call_method"):
        return False
    meta = _val_meta(node, val_map)
    if meta is None:
        return False
    shape, dtype, dev_type = meta
    if dev_type != "musa" or shape != expected_shape or dtype != expected_dtype:
        return False
    if _dtype_tag(dtype) is None:
        return False

    name = _op_base_name(node.target)
    if name in _UNARY_EXPR:
        if len(node.args) != 1:
            return False
        if name == "gelu":
            approx = node.kwargs.get("approximate", "none")
            if approx not in ("none", None):
                return False
        elif node.kwargs:
            return False
        return hasattr(node.args[0], "op")

    if name in _BINARY_OPS:
        if len(node.args) < 2 or len(node.args) > 3:
            return False
        if len(node.args) == 3:
            if name not in ("add", "sub") or not _is_scalar_num(node.args[2]):
                return False
        if node.kwargs:
            if set(node.kwargs) - {"alpha"}:
                return False
            if "alpha" in node.kwargs and not _is_scalar_num(node.kwargs["alpha"]):
                return False
        a, b = node.args[0], node.args[1]
        if name == "pow" and not _is_scalar_num(b):
            return False
        for operand in (a, b):
            if hasattr(operand, "op"):
                om = _val_meta(operand, val_map)
                if om is None or om[0] != expected_shape or om[1] != expected_dtype or om[2] != "musa":
                    return False
            elif not _is_scalar_num(operand):
                return False
        return hasattr(a, "op") or hasattr(b, "op")

    if name in _CLAMP_OPS:
        if len(node.args) < 1 or len(node.args) > 3 or not hasattr(node.args[0], "op"):
            return False
        lo = node.args[1] if len(node.args) >= 2 else node.kwargs.get("min")
        hi = node.args[2] if len(node.args) >= 3 else node.kwargs.get("max")
        if lo is not None and not _is_scalar_num(lo):
            return False
        if hi is not None and not _is_scalar_num(hi):
            return False
        return lo is not None or hi is not None

    return False


def _emit_node_expr(node: Any, var_map: dict[Any, str]) -> str:
    name = _op_base_name(node.target)

    def _ref(arg: Any) -> str:
        if hasattr(arg, "op"):
            return var_map[arg]
        return _fmt_float(float(arg))

    if name in _UNARY_EXPR:
        x = _ref(node.args[0])
        return _UNARY_EXPR[name].replace("(x)", f"({x})")

    if name in _BINARY_OPS:
        a = _ref(node.args[0])
        b = _ref(node.args[1])
        alpha = node.args[2] if len(node.args) == 3 else node.kwargs.get("alpha", 1)
        if name == "add":
            if float(alpha) == 1.0:
                return f"({a} + {b})"
            return f"({a} + ({_fmt_float(float(alpha))} * {b}))"
        if name == "sub":
            if float(alpha) == 1.0:
                return f"({a} - {b})"
            return f"({a} - ({_fmt_float(float(alpha))} * {b}))"
        if name == "mul":
            return f"({a} * {b})"
        if name in ("div", "truediv"):
            return f"({a} / {b})"
        if name == "maximum":
            return f"fmaxf({a}, {b})"
        if name == "minimum":
            return f"fminf({a}, {b})"
        if name == "pow":
            exp_val = float(node.args[1])
            if exp_val == 2.0:
                return f"({a} * {a})"
            if exp_val == 3.0:
                return f"(({a} * {a}) * {a})"
            if exp_val == 0.5:
                return f"sqrtf({a})"
            return f"powf({a}, {_fmt_float(exp_val)})"

    if name in _CLAMP_OPS:
        expr = _ref(node.args[0])
        lo = node.args[1] if len(node.args) >= 2 else node.kwargs.get("min")
        hi = node.args[2] if len(node.args) >= 3 else node.kwargs.get("max")
        if lo is not None:
            expr = f"fmaxf({expr}, {_fmt_float(float(lo))})"
        if hi is not None:
            expr = f"fminf({expr}, {_fmt_float(float(hi))})"
        return expr

    raise ValueError(f"unsupported pointwise op: {name}")


def emit_pointwise_musa_source(
    nodes: Sequence[Any],
    inputs: Sequence[Any],
    dtype_tag: str,
) -> str:
    """Generate a 128-bit vectorized ``.mu`` kernel for a pointwise subgraph."""
    n_inputs = len(inputs)
    var_map: dict[Any, str] = {inp: f"in_{idx}" for idx, inp in enumerate(inputs)}
    body_lines: list[str] = []
    for idx, node in enumerate(nodes):
        var_name = f"v_{idx}"
        expr = _emit_node_expr(node, var_map)
        body_lines.append(f"    float {var_name} = {expr};")
        var_map[node] = var_name
    out_var = f"v_{len(nodes) - 1}"
    body_code = "\n".join(body_lines)

    if dtype_tag == "f32":
        ctype = "float"
        vec_elems = 4
        to_f32 = "x"
        from_f32 = "x"
    elif dtype_tag == "f16":
        ctype = "__half"
        vec_elems = 8
        to_f32 = "__half2float(x)"
        from_f32 = "__float2half_rn(x)"
    elif dtype_tag == "bf16":
        ctype = "__mt_bfloat16"
        vec_elems = 8
        to_f32 = "__bfloat162float(x)"
        from_f32 = "__float2bfloat16_rn(x)"
    else:
        raise ValueError(f"unsupported dtype_tag {dtype_tag!r}")

    fn_params = ", ".join(f"float in_{i}" for i in range(n_inputs))
    call_args_scalar = ", ".join(f"load_f32(in{i}[idx])" for i in range(n_inputs))
    call_args_vec = ", ".join(f"load_f32(v_in{i}.v[j])" for i in range(n_inputs))
    kernel_in_params = ", ".join(f"const {ctype}* __restrict__ in{i}" for i in range(n_inputs))
    vec_load_lines = "\n".join(
        f"        const VecT v_in{i} = reinterpret_cast<const VecT*>(in{i})[vidx];"
        for i in range(n_inputs)
    )
    align_checks = " && ".join(
        f"((reinterpret_cast<uintptr_t>(ptrs[{i}]) & 15u) == 0u)"
        for i in range(n_inputs)
    )
    launch_in_args = ", ".join(
        f"static_cast<const {ctype}*>(ptrs[{i}])" for i in range(n_inputs)
    )

    return f"""#include <cmath>
#include <cstdint>
#include <musa_runtime.h>
#include <musa_fp16.h>
#include <musa_bf16.h>

namespace {{

using ElemT = {ctype};
struct alignas(16) VecT {{
    ElemT v[{vec_elems}];
}};

__device__ __forceinline__ float load_f32(ElemT x) {{ return {to_f32}; }}
__device__ __forceinline__ ElemT store_elem(float x) {{ return {from_f32}; }}

__device__ __forceinline__ float eval_fused({fn_params}) {{
{body_code}
    return {out_var};
}}

__global__ void fused_pw_vec_kernel({kernel_in_params}, ElemT* __restrict__ out, int64_t n_vec) {{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
    for (int64_t vidx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
         vidx < n_vec;
         vidx += stride) {{
{vec_load_lines}
        VecT v_out;
        #pragma unroll
        for (int j = 0; j < {vec_elems}; ++j) {{
            v_out.v[j] = store_elem(eval_fused({call_args_vec}));
        }}
        reinterpret_cast<VecT*>(out)[vidx] = v_out;
    }}
}}

__global__ void fused_pw_scalar_kernel({kernel_in_params}, ElemT* __restrict__ out, int64_t n) {{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
         idx < n;
         idx += stride) {{
        out[idx] = store_elem(eval_fused({call_args_scalar}));
    }}
}}

}} // namespace

extern "C" int musa_jit_pw_launch(
    const void* const* ptrs, void* out_ptr, int64_t n, void* raw_stream) {{
    if (n <= 0) return 0;
    auto stream = static_cast<musaStream_t>(raw_stream);
    auto* out = static_cast<ElemT*>(out_ptr);
    constexpr int kBlock = 256;
    const bool aligned = ((reinterpret_cast<uintptr_t>(out_ptr) & 15u) == 0u) && ({align_checks});
    if (aligned && (n % {vec_elems} == 0)) {{
        const int64_t n_vec = n / {vec_elems};
        int64_t blocks = (n_vec + kBlock - 1) / kBlock;
        if (blocks > 65535) blocks = 65535;
        fused_pw_vec_kernel<<<static_cast<unsigned int>(blocks), kBlock, 0, stream>>>(
            {launch_in_args}, out, n_vec);
    }} else {{
        int64_t blocks = (n + kBlock - 1) / kBlock;
        if (blocks > 65535) blocks = 65535;
        fused_pw_scalar_kernel<<<static_cast<unsigned int>(blocks), kBlock, 0, stream>>>(
            {launch_in_args}, out, n);
    }}
    return static_cast<int>(musaGetLastError());
}}
"""


def _fused_cache_dir() -> str:
    root = os.environ.get("TP_MUSA_CACHE_ROOT")
    if root:
        return os.path.join(root, "fused_kernels")
    xdg = os.environ.get("XDG_CACHE_HOME") or os.path.join(
        os.path.expanduser("~"), ".cache"
    )
    return os.path.join(xdg, "tensorplay_musa", "fused_kernels")


def _active_arch_name() -> str:
    import tensorplay as tp

    musa_mod = getattr(tp, "musa", None)
    if musa_mod is not None and musa_mod.is_available():
        caps_fn = getattr(musa_mod, "get_arch_capabilities", None)
        if callable(caps_fn):
            try:
                return caps_fn().arch_name
            except Exception:
                pass
    return "mp_22"


def _compile_fused_kernel(source: str, arch: str) -> Any:
    """Compile (once) and load a fused pointwise ``.mu`` kernel via ``mcc -O3``."""
    from .. import _build

    mcc_bin = _build.mcc()
    if not (os.path.isfile(mcc_bin) and os.access(mcc_bin, os.X_OK)):
        raise RuntimeError(f"mcc compiler unavailable at {mcc_bin}")

    digest = hashlib.sha256(f"{arch}\n{source}".encode("utf-8")).hexdigest()[:24]
    cached = _COMPILED_CACHE.get(digest)
    if cached is not None:
        return cached[1]

    with _COMPILE_LOCK:
        cached = _COMPILED_CACHE.get(digest)
        if cached is not None:
            return cached[1]

        cache_dir = _fused_cache_dir()
        os.makedirs(cache_dir, exist_ok=True)
        so_path = os.path.join(cache_dir, f"fused_{arch}_{digest}.so")

        if not os.path.isfile(so_path):
            musa_home = _build.musa_home()
            inc_dir = os.path.join(musa_home, "include")
            lib_dir = os.path.join(musa_home, "lib")
            lib64_dir = os.path.join(musa_home, "lib64")

            fd, mu_path = tempfile.mkstemp(
                prefix=f".fused_{digest}_", suffix=".mu", dir=cache_dir
            )
            os.close(fd)
            fd_obj, obj_path = tempfile.mkstemp(
                prefix=f".fused_{digest}_", suffix=".o", dir=cache_dir
            )
            os.close(fd_obj)
            fd2, tmp_so = tempfile.mkstemp(
                prefix=f".fused_{digest}_", suffix=".so", dir=cache_dir
            )
            os.close(fd2)
            try:
                with open(mu_path, "w", encoding="utf-8") as handle:
                    handle.write(source)
                compile_cmd = [
                    mcc_bin,
                    "-std=c++20",
                    "-O3",
                    "-fPIC",
                    "-g0",
                    f"--offload-arch={arch}",
                    f"-I{inc_dir}",
                    "-c",
                    mu_path,
                    "-o",
                    obj_path,
                ]
                proc = subprocess.run(
                    compile_cmd, capture_output=True, text=True, check=False
                )
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"mcc fused kernel compile failed (rc={proc.returncode}):\n"
                        f"{proc.stderr.strip()}"
                    )
                host_cxx = (
                    os.environ.get("CXX")
                    or shutil.which("g++")
                    or shutil.which("c++")
                    or mcc_bin
                )
                link_cmd = [
                    host_cxx,
                    "-shared",
                    "-pthread",
                    obj_path,
                    f"-L{lib_dir}",
                    f"-Wl,-rpath,{lib_dir}",
                ]
                if os.path.isdir(lib64_dir):
                    link_cmd.extend([f"-L{lib64_dir}", f"-Wl,-rpath,{lib64_dir}"])
                if shutil.which("mold"):
                    link_cmd.append("-fuse-ld=mold")
                link_cmd.extend(["-lmusart", "-o", tmp_so])
                link_proc = subprocess.run(
                    link_cmd, capture_output=True, text=True, check=False
                )
                if link_proc.returncode != 0:
                    raise RuntimeError(
                        f"fused kernel link failed (rc={link_proc.returncode}):\n"
                        f"{link_proc.stderr.strip()}"
                    )
                os.replace(tmp_so, so_path)
            finally:
                for p in (mu_path, obj_path, tmp_so):
                    if os.path.exists(p):
                        try:
                            os.unlink(p)
                        except OSError:
                            pass

        lib = ctypes.CDLL(so_path)
        fn = lib.musa_jit_pw_launch
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_void_p,
        ]
        fn.restype = ctypes.c_int
        _COMPILED_CACHE[digest] = (lib, fn)
        return fn


class _FusedPointwiseCallable:
    """Callable inserted into an FX graph to run one compiled 128-bit ``.mu`` kernel."""

    __slots__ = ("_fn", "_n_inputs", "_ptr_buf", "_raw_stream_fn", "_dtype")

    def __init__(self, launch_fn: Any, n_inputs: int, dtype: Any) -> None:
        from .. import _library

        self._fn = launch_fn
        self._n_inputs = int(n_inputs)
        self._ptr_buf = (ctypes.c_void_p * n_inputs)()
        self._raw_stream_fn = _library().tp_musa_current_stream
        self._dtype = dtype

    def __call__(self, *tensors: Any) -> Any:
        import tensorplay as tp

        first = tensors[0]
        dev = first.device
        dev_idx = 0 if dev.index is None or dev.index < 0 else int(dev.index)
        buf = self._ptr_buf
        kept = []
        for idx, t in enumerate(tensors):
            tc = t if t.is_contiguous() else t.contiguous()
            kept.append(tc)
            buf[idx] = ctypes.c_void_p(int(tc.data_ptr()))
        out = tp.empty(first.shape, dtype=self._dtype, device=dev)
        stream_ptr = self._raw_stream_fn(dev_idx)
        rc = self._fn(
            buf,
            ctypes.c_void_p(int(out.data_ptr())),
            int(out.numel()),
            stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"MUSA fused pointwise kernel failed with code {rc}")
        return out


def fuse_gemm_residual(gm: Any, example_inputs: Sequence[Any] = ()) -> bool:
    """Rewrite 2-D ``add(matmul(a, b), c)`` into ``tp.addmm(c, a, b)`` in place."""
    if gm is None or not hasattr(gm, "graph"):
        return False
    import tensorplay as tp

    val_map = _build_val_map(gm, example_inputs)
    changed = False
    for node in list(gm.graph.nodes):
        if node.op != "call_function" or _op_base_name(node.target) != "add":
            continue
        if len(node.args) < 2 or len(node.args) > 3:
            continue
        alpha = node.args[2] if len(node.args) == 3 else node.kwargs.get("alpha", 1)
        if not _is_scalar_num(alpha) or float(alpha) != 1.0:
            continue
        lhs, rhs = node.args[0], node.args[1]
        if not (hasattr(lhs, "op") and hasattr(rhs, "op")):
            continue

        mm_node, other = None, None
        for cand, peer in ((lhs, rhs), (rhs, lhs)):
            if (
                cand.op == "call_function"
                and _op_base_name(cand.target) in ("matmul", "mm")
                and len(cand.args) == 2
                and len(cand.users) == 1
            ):
                mm_node, other = cand, peer
                break
        if mm_node is None or other is None:
            continue

        a_meta = _val_meta(mm_node.args[0], val_map)
        b_meta = _val_meta(mm_node.args[1], val_map)
        o_meta = _val_meta(other, val_map)
        mm_meta = _val_meta(mm_node, val_map)
        if None in (a_meta, b_meta, o_meta, mm_meta):
            continue
        assert a_meta and b_meta and o_meta and mm_meta
        if (
            a_meta[2] != "musa"
            or b_meta[2] != "musa"
            or o_meta[2] != "musa"
            or len(a_meta[0]) != 2
            or len(b_meta[0]) != 2
            or not (a_meta[1] == b_meta[1] == o_meta[1] == mm_meta[1])
        ):
            continue
        m_dim, n_dim = mm_meta[0]
        o_shape = o_meta[0]
        if o_shape not in ((m_dim, n_dim), (1, n_dim), (n_dim,)):
            continue

        with gm.graph.inserting_before(node):
            fused = gm.graph.call_function(
                tp.addmm, args=(other, mm_node.args[0], mm_node.args[1])
            )
            fused.meta = dict(node.meta)
        val_map[fused] = val_map.get(node)
        node.replace_all_uses_with(fused)
        gm.graph.erase_node(node)
        gm.graph.erase_node(mm_node)
        changed = True

    if changed:
        gm.graph.lint()
        gm.recompile()
    return changed


def fuse_pointwise_musa(
    gm: Any,
    example_inputs: Sequence[Any] = (),
    *,
    min_cluster_ops: int = 2,
    pass_through_build_failures: bool = False,
) -> bool:
    """Collapse maximal contiguous MUSA pointwise FX clusters into ``mcc -O3`` kernels."""
    if gm is None or not hasattr(gm, "graph"):
        return False

    val_map = _build_val_map(gm, example_inputs)
    nodes_list = list(gm.graph.nodes)
    consumed: set[Any] = set()
    clusters: list[tuple[list[Any], list[Any], Any]] = []

    for root in reversed(nodes_list):
        if root in consumed or root.op not in ("call_function", "call_method"):
            continue
        root_meta = _val_meta(root, val_map)
        if root_meta is None:
            continue
        r_shape, r_dtype, r_dev = root_meta
        if r_dev != "musa" or _dtype_tag(r_dtype) is None:
            continue
        if not _is_supported_pointwise_node(root, r_shape, r_dtype, val_map):
            continue

        cluster_set: set[Any] = {root}
        frontier = [root]
        while frontier:
            cur = frontier.pop()
            for arg in cur.args:
                if not hasattr(arg, "op") or arg in cluster_set or arg in consumed:
                    continue
                if not _is_supported_pointwise_node(arg, r_shape, r_dtype, val_map):
                    continue
                if all(u in cluster_set for u in arg.users):
                    cluster_set.add(arg)
                    frontier.append(arg)

        if len(cluster_set) < min_cluster_ops:
            continue

        ordered = [n for n in nodes_list if n in cluster_set]
        ext_inputs: list[Any] = []
        ext_seen: set[Any] = set()
        for n in ordered:
            for arg in n.args:
                if hasattr(arg, "op") and arg not in cluster_set and arg not in ext_seen:
                    ext_seen.add(arg)
                    ext_inputs.append(arg)
        if not ext_inputs:
            continue

        consumed.update(cluster_set)
        clusters.append((ordered, ext_inputs, r_dtype))

    if not clusters:
        return False

    arch = _active_arch_name()
    changed = False
    for ordered, ext_inputs, dtype in clusters:
        tag = _dtype_tag(dtype)
        if tag is None:
            continue
        src = emit_pointwise_musa_source(ordered, ext_inputs, tag)
        try:
            launch_fn = _compile_fused_kernel(src, arch)
        except Exception:
            if pass_through_build_failures:
                raise
            log.warning("skipping native MUSA pointwise fusion", exc_info=True)
            continue

        root = ordered[-1]
        callee = _FusedPointwiseCallable(launch_fn, len(ext_inputs), dtype)
        with gm.graph.inserting_before(root):
            fused_node = gm.graph.call_function(callee, args=tuple(ext_inputs))
            fused_node.meta = dict(root.meta)
        root.replace_all_uses_with(fused_node)
        for n in reversed(ordered):
            gm.graph.erase_node(n)
        changed = True

    if changed:
        gm.graph.lint()
        gm.recompile()
    return changed


def fuse_musa_graph_module(
    gm: Any,
    example_inputs: Sequence[Any],
    *,
    pass_through_build_failures: bool = False,
) -> tuple[Any, bool]:
    """Run GEMM-residual + 128-bit ``mcc -O3`` pointwise fusion on ``gm``."""
    if gm is None or not hasattr(gm, "graph"):
        return gm, False
    gemm_fused = fuse_gemm_residual(gm, example_inputs)
    pw_fused = fuse_pointwise_musa(
        gm,
        example_inputs,
        pass_through_build_failures=pass_through_build_failures,
    )
    return gm, (gemm_fused or pw_fused)
