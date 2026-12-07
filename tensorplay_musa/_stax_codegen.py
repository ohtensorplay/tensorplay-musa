"""MUSA STAX `.mu` JIT Kernel Code Generator.

Generates, compiles (via `mcc`), and caches self-contained MUSA GPU kernels for:
1. Pointwise DAGs with 128-bit vectorized contiguous fast paths (`float4` / `uint4`),
   coalesced N-D strided & broadcast indexing (zero `.contiguous()` copies),
   mixed input/output dtypes, multi-output fusion, dynamic `SymInt` scalar args,
   and autograd backward primitives (`threshold_backward`, `gelu_backward`,
   `silu_backward`, `sigmoid_backward`, `tanh_backward`).
2. General Reduction DAGs (`sum`, `mean`, `amax`, `amin`, `prod`) with arbitrary
   prologue & epilogue pointwise fusion, strided/broadcast inputs, multi-axis
   reductions, and two-stage multi-block full reductions.
3. Fused Row Norm & Softmax kernels (`softmax`, `log_softmax`, `softmax_bwd`,
   `log_softmax_bwd`, `layer_norm`, `rms_norm`) with register-cached single-pass
   execution for rows <= 2048, arbitrary prologue & epilogue pointwise fusion,
   optional saved statistics outputs (`mean`, `rstd`) for AOT backward, and full
   strided/broadcast + dynamic `SymInt` support.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import operator
import os
import subprocess
import tempfile
import threading
from typing import Any

import tensorplay as tp

from . import _build

_CACHE_LOCK = threading.Lock()
_LIB_CACHE: dict[str, tuple[ctypes.CDLL, Any]] = {}

# Must match tpm::DCode in tensorplay_musa/kernels/device.h
DTYPE_TO_CODE: dict[Any, int] = {
    tp.float32: 0,
    tp.float16: 1,
    tp.bfloat16: 2,
    tp.int32: 3,
    tp.int64: 4,
    tp.bool: 5,
    tp.float64: 6,
    tp.int16: 7,
    tp.uint8: 8,
    tp.int8: 9,
}

CODE_TO_CTYPE: dict[int, str] = {
    0: "float",
    1: "__half",
    2: "__mt_bfloat16",
    3: "int32_t",
    4: "int64_t",
    5: "bool",
    6: "double",
    7: "int16_t",
    8: "uint8_t",
    9: "int8_t",
}

MAX_DIMS = 8


def op_base_name(target: Any) -> str:
    """Extract canonical base operator name from OpOverload, function, or method."""
    if isinstance(target, str):
        return target
    opname = getattr(target, "_opname", None)
    if isinstance(opname, str) and opname:
        return opname
    name = getattr(target, "__name__", "")
    if isinstance(name, str) and "." in name:
        return name.split(".", 1)[0]
    return name


def float_lit(val: int | float | bool, *, use_double: bool = False) -> str:
    f = float(val)
    if math.isnan(f):
        return "NAN"
    if math.isinf(f):
        return "INFINITY" if f > 0 else "(-INFINITY)"
    s = repr(f)
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s if use_double else f"{s}f"


def _is_node(x: Any) -> bool:
    return hasattr(x, "op") and hasattr(x, "target")


def _is_scalar_const(x: Any) -> bool:
    return isinstance(x, (bool, int, float))


def _dtype_from_arg(x: Any) -> Any:
    if x in DTYPE_TO_CODE:
        return x
    return None


def _is_scalar_node(node: Any) -> bool:
    """True when an FX node produces a runtime Python/SymInt scalar (not a Tensor)."""
    if not _is_node(node):
        return False
    val = node.meta.get("val") if hasattr(node, "meta") else None
    if isinstance(val, (int, float, bool)):
        return True
    tname = type(val).__name__ if val is not None else ""
    if "SymInt" in tname or "SymFloat" in tname:
        return True
    name = op_base_name(node.target)
    if name in ("sym_size", "sym_numel", "sym_stride", "size", "numel"):
        return True
    return False


# ---------------------------------------------------------------------------
# 1. FX Node Classification (Pointwise / Cast / Backward / Reduction / Norm)
# ---------------------------------------------------------------------------

POINTWISE_OPS: frozenset[str] = frozenset(
    {
        # Binary arithmetic
        "add",
        "sub",
        "rsub",
        "mul",
        "div",
        "pow",
        "maximum",
        "minimum",
        "fmod",
        "remainder",
        # Comparisons & logical
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
        "logical_and",
        "logical_or",
        "logical_xor",
        "logical_not",
        "isnan",
        "isinf",
        "isfinite",
        # Ternary
        "where",
        # Unary math
        "neg",
        "abs",
        "exp",
        "exp2",
        "expm1",
        "log",
        "log2",
        "log1p",
        "sqrt",
        "rsqrt",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "sinh",
        "cosh",
        "tanh",
        "erf",
        "erfc",
        "floor",
        "ceil",
        "round",
        "trunc",
        "sign",
        "square",
        "reciprocal",
        "clamp",
        "conj",
        # Activations
        "sigmoid",
        "relu",
        "relu6",
        "silu",
        "gelu",
        "hardswish",
        "hardsigmoid",
        "leaky_relu",
        "elu",
        "selu",
        "mish",
        "softplus",
        "hardtanh",
        # Autograd backward pointwise ops
        "threshold_backward",
        "gelu_backward",
        "silu_backward",
        "sigmoid_backward",
        "tanh_backward",
        # Cast & constant-like
        "to_dtype",
        "zeros_like",
        "ones_like",
        "full_like",
    }
)

_ALIAS_MAP: dict[str, str] = {
    "truediv": "div",
    "true_divide": "div",
    "divide": "div",
    "multiply": "mul",
    "subtract": "sub",
    "negative": "neg",
    "clip": "clamp",
    "bitwise_not": "logical_not",
}

_OP_FUNC_MAP: dict[Any, str] = {
    operator.add: "add",
    operator.sub: "sub",
    operator.mul: "mul",
    operator.truediv: "div",
    operator.neg: "neg",
    operator.pow: "pow",
    operator.abs: "abs",
    operator.eq: "eq",
    operator.ne: "ne",
    operator.lt: "lt",
    operator.le: "le",
    operator.gt: "gt",
    operator.ge: "ge",
    tp.add: "add",
    tp.sub: "sub",
    tp.mul: "mul",
    tp.div: "div",
    tp.neg: "neg",
    tp.pow: "pow",
    tp.abs: "abs",
    tp.eq: "eq",
    tp.ne: "ne",
    tp.lt: "lt",
    tp.le: "le",
    tp.gt: "gt",
    tp.ge: "ge",
    tp.where: "where",
}


def canonical_pointwise_op(node: Any) -> tuple[str, dict[str, Any]] | None:
    """Return ``(canonical_op_name, normalized_meta)`` if ``node`` is a fusible
    pointwise/cast/backward op, else ``None``.
    """
    op = node.op
    target = node.target
    if op == "call_method":
        name = str(target)
    elif op == "call_function":
        name = _OP_FUNC_MAP.get(target, op_base_name(target))
    else:
        return None

    name = _ALIAS_MAP.get(name, name)
    kw = dict(node.kwargs or {})

    # Handle dtype casts: to.dtype, _to_copy, .float(), .half(), .bfloat16(), .double(), .bool()
    if name in ("float", "half", "bfloat16", "double", "bool", "int", "long") and op == "call_method":
        if len(node.args) != 1 or kw:
            return None
        dt_map = {
            "float": tp.float32,
            "half": tp.float16,
            "bfloat16": tp.bfloat16,
            "double": tp.float64,
            "bool": tp.bool,
            "int": tp.int32,
            "long": tp.int64,
        }
        dt = dt_map[name]
        return ("to_dtype", {"dtype_code": DTYPE_TO_CODE[dt]})

    if name in ("to", "_to_copy"):
        # Only fuse pure same-device dtype casts (never CPU<->MUSA transfers!)
        if "device" in kw and kw["device"] is not None:
            return None
        if len(node.args) >= 2 and isinstance(node.args[1], (str, tp.device)):
            return None
        dt = kw.get("dtype")
        if dt is None and len(node.args) >= 2:
            dt = _dtype_from_arg(node.args[1])
        if dt not in DTYPE_TO_CODE:
            return None
        return ("to_dtype", {"dtype_code": DTYPE_TO_CODE[dt]})

    if name not in POINTWISE_OPS:
        return None

    # Reject in-place or out= forms
    if kw.get("inplace", False) or kw.get("out") is not None:
        return None

    # Reject complex conj/ops
    val = node.meta.get("val") if hasattr(node, "meta") else None
    val_dt = getattr(val, "dtype", None)
    if val_dt is not None and val_dt not in DTYPE_TO_CODE:
        return None

    meta: dict[str, Any] = {}

    if name in ("add", "sub", "rsub"):
        alpha = kw.get("alpha", None)
        if alpha is None and len(node.args) >= 3:
            alpha = node.args[2]
        if alpha is None:
            alpha = 1.0
        if not _is_scalar_const(alpha):
            return None
        meta["alpha"] = float(alpha)
        for k in kw:
            if k not in ("alpha",):
                return None
    elif name in ("gelu", "gelu_backward"):
        approx = kw.get("approximate", None)
        if approx is None:
            pos_idx = 2 if name == "gelu_backward" else 1
            approx = node.args[pos_idx] if len(node.args) > pos_idx else "none"
        if approx not in ("none", "tanh"):
            return None
        meta["approximate"] = approx
        for k in kw:
            if k not in ("approximate",):
                return None
    elif name == "clamp":
        lo = kw.get("min", node.args[1] if len(node.args) > 1 else None)
        hi = kw.get("max", node.args[2] if len(node.args) > 2 else None)
        if lo is not None and not _is_scalar_const(lo):
            return None
        if hi is not None and not _is_scalar_const(hi):
            return None
        meta["min"] = None if lo is None else float(lo)
        meta["max"] = None if hi is None else float(hi)
        for k in kw:
            if k not in ("min", "max"):
                return None
    elif name == "leaky_relu":
        slope = kw.get("negative_slope", node.args[1] if len(node.args) > 1 else 0.01)
        if not _is_scalar_const(slope):
            return None
        meta["negative_slope"] = float(slope)
    elif name == "elu":
        alpha = kw.get("alpha", node.args[1] if len(node.args) > 1 else 1.0)
        scale = kw.get("scale", node.args[2] if len(node.args) > 2 else 1.0)
        iscale = kw.get("input_scale", node.args[3] if len(node.args) > 3 else 1.0)
        if not all(_is_scalar_const(v) for v in (alpha, scale, iscale)):
            return None
        meta["alpha"] = float(alpha)
        meta["scale"] = float(scale)
        meta["input_scale"] = float(iscale)
    elif name == "softplus":
        beta = kw.get("beta", node.args[1] if len(node.args) > 1 else 1.0)
        thr = kw.get("threshold", node.args[2] if len(node.args) > 2 else 20.0)
        if not (_is_scalar_const(beta) and _is_scalar_const(thr)):
            return None
        meta["beta"] = float(beta)
        meta["threshold"] = float(thr)
    elif name == "hardtanh":
        lo = kw.get("min_val", node.args[1] if len(node.args) > 1 else -1.0)
        hi = kw.get("max_val", node.args[2] if len(node.args) > 2 else 1.0)
        if not (_is_scalar_const(lo) and _is_scalar_const(hi)):
            return None
        meta["min_val"] = float(lo)
        meta["max_val"] = float(hi)
    elif name == "threshold_backward":
        if len(node.args) < 3 or not _is_scalar_const(node.args[2]):
            return None
        meta["threshold"] = float(node.args[2])
    elif name in ("zeros_like", "ones_like", "full_like"):
        if kw.get("device") is not None:
            return None
        dt = kw.get("dtype")
        if dt is not None and dt != tp.undefined and dt not in DTYPE_TO_CODE:
            return None
        if dt in DTYPE_TO_CODE:
            meta["dtype_code"] = DTYPE_TO_CODE[dt]
        if name == "full_like":
            fv = kw.get("fill_value", node.args[1] if len(node.args) > 1 else None)
            if not _is_scalar_const(fv):
                return None
            meta["fill_value"] = float(fv)
    elif name == "div":
        if kw.get("rounding_mode") is not None:
            return None
        for k in kw:
            if k not in ("rounding_mode",):
                return None
    else:
        for k in kw:
            if k != "inplace":
                return None

    # Determine how many leading positional args are tensor/scalar operands
    operand_count = _operand_arity(name, node)
    if operand_count is None:
        return None
    for a in node.args[:operand_count]:
        if not _is_node(a) and not _is_scalar_const(a):
            return None
    meta["arity"] = operand_count
    return (name, meta)


def _operand_arity(name: str, node: Any) -> int | None:
    n = len(node.args)
    if name == "where":
        return 3 if n == 3 else None
    if name in (
        "add",
        "sub",
        "rsub",
        "mul",
        "div",
        "pow",
        "maximum",
        "minimum",
        "fmod",
        "remainder",
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
        "logical_and",
        "logical_or",
        "logical_xor",
        "threshold_backward",
        "gelu_backward",
        "silu_backward",
        "sigmoid_backward",
        "tanh_backward",
    ):
        return 2 if n >= 2 else None
    return 1 if n >= 1 else None


def is_comparison_op(name: str) -> bool:
    return name in (
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
        "logical_and",
        "logical_or",
        "logical_xor",
        "logical_not",
        "isnan",
        "isinf",
        "isfinite",
    )


def emit_pointwise_expr(
    op_name: str,
    arg_exprs: list[str],
    meta: dict[str, Any],
    *,
    use_double: bool = False,
) -> str:
    """Emit a C++/MUSA device expression for one pointwise IR op."""
    a = arg_exprs[0]
    b = arg_exprs[1] if len(arg_exprs) > 1 else ""
    c = arg_exprs[2] if len(arg_exprs) > 2 else ""
    lit = lambda v: float_lit(v, use_double=use_double)
    sfx = "" if use_double else "f"
    T = "double" if use_double else "float"

    if op_name == "add":
        alpha = meta.get("alpha", 1.0)
        if alpha == 1.0:
            return f"({a} + {b})"
        return f"({a} + ({lit(alpha)} * {b}))"
    if op_name == "sub":
        alpha = meta.get("alpha", 1.0)
        if alpha == 1.0:
            return f"({a} - {b})"
        return f"({a} - ({lit(alpha)} * {b}))"
    if op_name == "rsub":
        alpha = meta.get("alpha", 1.0)
        if alpha == 1.0:
            return f"({b} - {a})"
        return f"({b} - ({lit(alpha)} * {a}))"
    if op_name == "mul":
        return f"({a} * {b})"
    if op_name == "div":
        return f"({a} / {b})"
    if op_name == "pow":
        if b in ("2.0f", "2.0"):
            return f"(({a}) * ({a}))"
        if b in ("1.0f", "1.0"):
            return f"({a})"
        if b in ("3.0f", "3.0"):
            return f"(({a}) * ({a}) * ({a}))"
        return f"pow{sfx}({a}, {b})"
    if op_name == "maximum":
        return f"fmax{sfx}({a}, {b})"
    if op_name == "minimum":
        return f"fmin{sfx}({a}, {b})"
    if op_name == "fmod":
        return f"fmod{sfx}({a}, {b})"
    if op_name == "remainder":
        return f"([]({T} x, {T} y){{ {T} r = fmod{sfx}(x, y); return (r != {lit(0)} && (r < {lit(0)}) != (y < {lit(0)})) ? (r + y) : r; }})({a}, {b})"
    if op_name == "eq":
        return f"(({a} == {b}) ? {lit(1)} : {lit(0)})"
    if op_name == "ne":
        return f"(({a} != {b}) ? {lit(1)} : {lit(0)})"
    if op_name == "lt":
        return f"(({a} < {b}) ? {lit(1)} : {lit(0)})"
    if op_name == "le":
        return f"(({a} <= {b}) ? {lit(1)} : {lit(0)})"
    if op_name == "gt":
        return f"(({a} > {b}) ? {lit(1)} : {lit(0)})"
    if op_name == "ge":
        return f"(({a} >= {b}) ? {lit(1)} : {lit(0)})"
    if op_name == "logical_and":
        return f"((({a} != {lit(0)}) && ({b} != {lit(0)})) ? {lit(1)} : {lit(0)})"
    if op_name == "logical_or":
        return f"((({a} != {lit(0)}) || ({b} != {lit(0)})) ? {lit(1)} : {lit(0)})"
    if op_name == "logical_xor":
        return f"((({a} != {lit(0)}) != ({b} != {lit(0)})) ? {lit(1)} : {lit(0)})"
    if op_name == "logical_not":
        return f"(({a} == {lit(0)}) ? {lit(1)} : {lit(0)})"
    if op_name == "isnan":
        return f"(isnan({a}) ? {lit(1)} : {lit(0)})"
    if op_name == "isinf":
        return f"(isinf({a}) ? {lit(1)} : {lit(0)})"
    if op_name == "isfinite":
        return f"(isfinite({a}) ? {lit(1)} : {lit(0)})"
    if op_name == "where":
        return f"(({a} != {lit(0)}) ? ({b}) : ({c}))"
    if op_name == "neg":
        return f"(-({a}))"
    if op_name == "abs":
        return f"fabs{sfx}({a})"
    if op_name == "exp":
        return f"exp{sfx}({a})"
    if op_name == "exp2":
        return f"exp2{sfx}({a})"
    if op_name == "expm1":
        return f"expm1{sfx}({a})"
    if op_name == "log":
        return f"log{sfx}({a})"
    if op_name == "log2":
        return f"log2{sfx}({a})"
    if op_name == "log1p":
        return f"log1p{sfx}({a})"
    if op_name == "sqrt":
        return f"sqrt{sfx}({a})"
    if op_name == "rsqrt":
        return f"({lit(1)} / sqrt{sfx}({a}))" if use_double else f"rsqrtf({a})"
    if op_name == "sin":
        return f"sin{sfx}({a})"
    if op_name == "cos":
        return f"cos{sfx}({a})"
    if op_name == "tan":
        return f"tan{sfx}({a})"
    if op_name == "asin":
        return f"asin{sfx}({a})"
    if op_name == "acos":
        return f"acos{sfx}({a})"
    if op_name == "atan":
        return f"atan{sfx}({a})"
    if op_name == "sinh":
        return f"sinh{sfx}({a})"
    if op_name == "cosh":
        return f"cosh{sfx}({a})"
    if op_name == "tanh":
        return f"tanh{sfx}({a})"
    if op_name == "erf":
        return f"erf{sfx}({a})"
    if op_name == "erfc":
        return f"erfc{sfx}({a})"
    if op_name == "floor":
        return f"floor{sfx}({a})"
    if op_name == "ceil":
        return f"ceil{sfx}({a})"
    if op_name == "round":
        return f"nearbyint{sfx}({a})"
    if op_name == "trunc":
        return f"trunc{sfx}({a})"
    if op_name == "sign":
        return f"(({a} > {lit(0)}) ? {lit(1)} : (({a} < {lit(0)}) ? {lit(-1)} : {lit(0)}))"
    if op_name == "square":
        return f"(({a}) * ({a}))"
    if op_name == "reciprocal":
        return f"({lit(1)} / ({a}))"
    if op_name == "conj":
        return f"({a})"
    if op_name == "sigmoid":
        return f"({lit(1)} / ({lit(1)} + exp{sfx}(-({a}))))"
    if op_name == "relu":
        return f"fmax{sfx}({a}, {lit(0)})"
    if op_name == "relu6":
        return f"fmin{sfx}(fmax{sfx}({a}, {lit(0)}), {lit(6)})"
    if op_name == "silu":
        return f"(({a}) / ({lit(1)} + exp{sfx}(-({a}))))"
    if op_name == "gelu":
        if meta.get("approximate", "none") == "tanh":
            return (
                f"({lit(0.5)} * ({a}) * ({lit(1)} + tanh{sfx}({lit(0.7978845608028654)} * "
                f"(({a}) + {lit(0.044715)} * ({a}) * ({a}) * ({a})))))"
            )
        return f"({lit(0.5)} * ({a}) * ({lit(1)} + erf{sfx}(({a}) * {lit(0.7071067811865475)})))"
    if op_name == "hardswish":
        return f"([]({T} x){{ return x * (x >= {lit(3)} ? {lit(1)} : (x <= {lit(-3)} ? {lit(0)} : (x + {lit(3)}) / {lit(6)})); }})({a})"
    if op_name == "hardsigmoid":
        return f"([]({T} x){{ return x >= {lit(3)} ? {lit(1)} : (x <= {lit(-3)} ? {lit(0)} : (x + {lit(3)}) / {lit(6)}); }})({a})"
    if op_name == "leaky_relu":
        sl = lit(meta.get("negative_slope", 0.01))
        return f"(({a} >= {lit(0)}) ? ({a}) : ({sl} * ({a})))"
    if op_name == "elu":
        al = lit(meta.get("alpha", 1.0))
        sc = lit(meta.get("scale", 1.0))
        isc = lit(meta.get("input_scale", 1.0))
        return f"(({a} > {lit(0)}) ? ({sc} * ({a})) : ({sc} * {al} * (exp{sfx}(({a}) * {isc}) - {lit(1)})))"
    if op_name == "selu":
        return f"({lit(1.0507009873554805)} * (({a} > {lit(0)}) ? ({a}) : ({lit(1.6732632423543772)} * (exp{sfx}({a}) - {lit(1)}))))"
    if op_name == "mish":
        return f"(({a}) * tanh{sfx}(log1p{sfx}(exp{sfx}({a}))))"
    if op_name == "softplus":
        beta = lit(meta.get("beta", 1.0))
        thr = lit(meta.get("threshold", 20.0))
        return f"([]({T} x){{ {T} bx = {beta} * x; return bx > {thr} ? x : log1p{sfx}(exp{sfx}(bx)) / {beta}; }})({a})"
    if op_name == "hardtanh":
        lo = lit(meta.get("min_val", -1.0))
        hi = lit(meta.get("max_val", 1.0))
        return f"fmin{sfx}(fmax{sfx}({a}, {lo}), {hi})"
    if op_name == "clamp":
        res = a
        if meta.get("min") is not None:
            res = f"fmax{sfx}({res}, {lit(meta['min'])})"
        if meta.get("max") is not None:
            res = f"fmin{sfx}({res}, {lit(meta['max'])})"
        return res
    if op_name == "threshold_backward":
        thr = lit(meta.get("threshold", 0.0))
        return f"(({b} > {thr}) ? ({a}) : {lit(0)})"
    if op_name == "sigmoid_backward":
        return f"(({a}) * ({b}) * ({lit(1)} - ({b})))"
    if op_name == "tanh_backward":
        return f"(({a}) * ({lit(1)} - ({b}) * ({b})))"
    if op_name == "silu_backward":
        return (
            f"([]({T} g, {T} x){{ {T} s = {lit(1)} / ({lit(1)} + exp{sfx}(-x)); "
            f"return g * s * ({lit(1)} + x * ({lit(1)} - s)); }})({a}, {b})"
        )
    if op_name == "gelu_backward":
        if meta.get("approximate", "none") == "tanh":
            return (
                f"([]({T} g, {T} x){{ "
                f"constexpr {T} k = {lit(0.7978845608028654)}; "
                f"constexpr {T} c = {lit(0.044715)}; "
                f"{T} x2 = x * x; "
                f"{T} inner = k * (x + c * x2 * x); "
                f"{T} t = tanh{sfx}(inner); "
                f"{T} dt = ({lit(1)} - t * t) * k * ({lit(1)} + {lit(3.0 * 0.044715)} * x2); "
                f"return g * ({lit(0.5)} * ({lit(1)} + t) + {lit(0.5)} * x * dt); }})({a}, {b})"
            )
        return (
            f"([]({T} g, {T} x){{ "
            f"{T} cdf = {lit(0.5)} * ({lit(1)} + erf{sfx}(x * {lit(0.7071067811865475)})); "
            f"{T} pdf = {lit(0.3989422804014327)} * exp{sfx}({lit(-0.5)} * x * x); "
            f"return g * (cdf + x * pdf); }})({a}, {b})"
        )
    if op_name == "to_dtype":
        dc = meta.get("dtype_code", 0)
        if dc == 1:
            return f"static_cast<{T}>(__half2float(__float2half_rn(static_cast<float>({a}))))"
        if dc == 2:
            return f"static_cast<{T}>(__bfloat162float(__float2bfloat16_rn(static_cast<float>({a}))))"
        if dc == 5:
            return f"(({a} != {lit(0)}) ? {lit(1)} : {lit(0)})"
        if dc in (3, 4, 7, 8, 9):
            return f"static_cast<{T}>(static_cast<int64_t>({a}))"
        return f"({a})"
    if op_name == "zeros_like":
        return lit(0.0)
    if op_name == "ones_like":
        return lit(1.0)
    if op_name == "full_like":
        return lit(meta.get("fill_value", 0.0))
    raise ValueError(f"unsupported fused op: {op_name}")


# ---------------------------------------------------------------------------
# 2. Shared `mcc` JIT Compiler & Disk/Memory Cache
# ---------------------------------------------------------------------------


def compile_mu_so(
    cache_key_obj: Any,
    prefix: str,
    source_fn: Any,
    argtypes: list[Any],
    restype: Any = ctypes.c_int,
) -> Any:
    """Compile (once per IR+arch key) a `.mu` kernel shared object via `mcc`."""
    arch = _build._arch()
    key = hashlib.sha256(repr((prefix, cache_key_obj, arch)).encode()).hexdigest()[:16]
    func_name = f"{prefix}_{key}"

    with _CACHE_LOCK:
        cached = _LIB_CACHE.get(func_name)
        if cached is not None:
            return cached[1]

        cache_dir = os.path.join(_build._cache_root(), "musa_fused")
        os.makedirs(cache_dir, exist_ok=True)
        so_path = os.path.join(cache_dir, f"{func_name}.so")

        if not os.path.exists(so_path):
            source = source_fn(func_name)
            home = _build.musa_home()
            kernels_inc = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
            cmd = [_build.mcc(), "-std=c++20", "-O3", "-shared", "-fPIC"]
            if arch:
                cmd.append(f"--offload-arch={arch}")
            cmd += [
                f"-I{kernels_inc}",
                f"-I{os.path.join(home, 'include')}",
                f"-L{os.path.join(home, 'lib')}",
                "-lmusart",
                f"-Wl,-rpath,{os.path.join(home, 'lib')}",
            ]
            fd_src, src_path = tempfile.mkstemp(prefix=".fused_", suffix=".mu", dir=cache_dir)
            fd_out, tmp_so = tempfile.mkstemp(prefix=".fused_", suffix=".so", dir=cache_dir)
            os.close(fd_out)
            try:
                with os.fdopen(fd_src, "w", encoding="utf-8") as fh:
                    fh.write(source)
                proc = subprocess.run(
                    [*cmd, src_path, "-o", tmp_so], capture_output=True, text=True
                )
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"MUSA JIT kernel compilation failed ({func_name}):\n"
                        f"{proc.stdout}{proc.stderr}\n--- SOURCE ---\n{source}"
                    )
                os.replace(tmp_so, so_path)
            finally:
                if os.path.exists(src_path):
                    os.unlink(src_path)
                if os.path.exists(tmp_so):
                    os.unlink(tmp_so)

        lib = ctypes.CDLL(so_path)
        fn = getattr(lib, func_name)
        fn.argtypes = argtypes
        fn.restype = restype
        _LIB_CACHE[func_name] = (lib, fn)
        return fn


# ---------------------------------------------------------------------------
# 3. Broadcast & Stride Geometry Coalescing Helpers
# ---------------------------------------------------------------------------


def broadcast_shapes(shapes: list[tuple[int, ...]]) -> tuple[int, ...] | None:
    """Compute NumPy/PyTorch broadcast shape, or None if incompatible."""
    if not shapes:
        return ()
    ndim = max(len(s) for s in shapes)
    out = [1] * ndim
    for s in shapes:
        pad = ndim - len(s)
        for i, d in enumerate(s):
            idx = pad + i
            cur = out[idx]
            if cur == 1:
                out[idx] = d
            elif d != 1 and d != cur:
                return None
    return tuple(out)


def aligned_strides(
    shape: tuple[int, ...], strides: tuple[int, ...], out_shape: tuple[int, ...]
) -> list[int]:
    """Right-align ``strides`` to ``out_shape``, setting stride=0 for broadcast dims."""
    ndim = len(out_shape)
    pad = ndim - len(shape)
    res = [0] * ndim
    for i, (sz, st) in enumerate(zip(shape, strides)):
        idx = pad + i
        if sz == 1 and out_shape[idx] > 1:
            res[idx] = 0
        else:
            res[idx] = int(st)
    return res


def coalesce_dims(
    sizes: tuple[int, ...], stride_lists: list[list[int]]
) -> tuple[list[int], list[list[int]]]:
    """Drop size-1 dims and merge adjacent contiguous dims across all operands."""
    # Filter size == 1
    kept_sizes: list[int] = []
    kept_strides: list[list[int]] = [[] for _ in stride_lists]
    for d, sz in enumerate(sizes):
        if sz == 1:
            continue
        kept_sizes.append(int(sz))
        for k, st in enumerate(stride_lists):
            kept_strides[k].append(int(st[d]))

    if not kept_sizes:
        return [1], [[0] for _ in stride_lists]

    merged_sizes = [kept_sizes[0]]
    merged_strides = [[st[0]] for st in kept_strides]
    for d in range(1, len(kept_sizes)):
        sz = kept_sizes[d]
        can_merge = True
        for k in range(len(stride_lists)):
            prev_st = merged_strides[k][-1]
            cur_st = kept_strides[k][d]
            if prev_st != cur_st * sz:
                can_merge = False
                break
        if can_merge:
            merged_sizes[-1] *= sz
            for k in range(len(stride_lists)):
                merged_strides[k][-1] = kept_strides[k][d]
        else:
            merged_sizes.append(sz)
            for k in range(len(stride_lists)):
                merged_strides[k].append(kept_strides[k][d])

    return merged_sizes, merged_strides


# ---------------------------------------------------------------------------
# 4. Pointwise DAG `.mu` Codegen (Vectorized + Strided + Mixed Dtype + Multi-Out)
# ---------------------------------------------------------------------------


def _emit_eval_body(
    ops_ir: list[tuple[str, list[tuple[str, Any]], dict[str, Any]]],
    use_double: bool,
    in_prefix: str = "in_",
    scalar_prefix: str = "sc_",
    tmp_prefix: str = "t_",
) -> list[str]:
    T = "double" if use_double else "float"
    lines: list[str] = []
    for idx, (op_name, arg_refs, meta) in enumerate(ops_ir):
        arg_exprs: list[str] = []
        for kind, val in arg_refs:
            if kind == "in":
                arg_exprs.append(f"{in_prefix}{val}")
            elif kind == "tmp":
                arg_exprs.append(f"{tmp_prefix}{val}")
            elif kind == "scalar":
                arg_exprs.append(f"{scalar_prefix}{val}")
            else:
                arg_exprs.append(float_lit(val, use_double=use_double))
        expr = emit_pointwise_expr(op_name, arg_exprs, meta, use_double=use_double)
        lines.append(f"    const {T} {tmp_prefix}{idx} = {expr};")
    return lines


def _generate_pointwise_mu_source(
    func_name: str,
    in_dcodes: tuple[int, ...],
    out_dcodes: tuple[int, ...],
    num_scalars: int,
    ops_ir: list[tuple[str, list[tuple[str, Any]], dict[str, Any]]],
    out_tmp_indices: tuple[int, ...],
) -> str:
    num_inputs = len(in_dcodes)
    num_outputs = len(out_dcodes)
    use_double = (6 in in_dcodes) or (6 in out_dcodes)
    T = "double" if use_double else "float"

    in_ctypes = [CODE_TO_CTYPE[c] for c in in_dcodes]
    out_ctypes = [CODE_TO_CTYPE[c] for c in out_dcodes]

    lines = [
        "#include <algorithm>",
        "#include <cmath>",
        "#include <cstdint>",
        '#include "device.h"',
        "using namespace tpm;",
        "",
        f"struct StridedDesc_{func_name} {{",
        "    int ndim;",
        f"    int64_t sizes[{MAX_DIMS}];",
        f"    int64_t strides[{max(1, num_inputs)}][{MAX_DIMS}];",
        "};",
        "",
    ]

    # Scalar pack struct (passed by value -> constant memory, MUSAGraph-safe!)
    lines += [
        f"struct ScalarPack_{func_name} {{",
        f"    {T} v[{max(1, num_scalars)}];",
        "};",
        "",
    ]

    # Output tuple struct
    lines += [
        f"struct OutPack_{func_name} {{",
        f"    {T} o[{num_outputs}];",
        "};",
        "",
    ]

    # Device eval function
    eval_params = [f"{T} in_{i}" for i in range(num_inputs)]
    if num_scalars > 0:
        eval_params.append(f"const ScalarPack_{func_name}& sc")
    lines.append(
        f"__device__ __forceinline__ OutPack_{func_name} fused_eval(" + ", ".join(eval_params) + ") {"
    )
    for si in range(num_scalars):
        lines.append(f"    const {T} sc_{si} = sc.v[{si}];")
    lines += _emit_eval_body(ops_ir, use_double=use_double)
    lines.append(f"    OutPack_{func_name} _ret;")
    for oi, tidx in enumerate(out_tmp_indices):
        lines.append(f"    _ret.o[{oi}] = t_{tidx};")
    lines.append("    return _ret;")
    lines.append("}")
    lines.append("")

    # Helper to load typed scalar into T
    def load_as_T(ptr: str, idx: str, dc: int) -> str:
        ct = CODE_TO_CTYPE[dc]
        if dc == 6:
            return f"static_cast<{T}>(Scalar<double>::load({ptr} + ({idx})))"
        if dc == 0:
            return f"static_cast<{T}>(Scalar<float>::load({ptr} + ({idx})))"
        return f"static_cast<{T}>(Scalar<{ct}>::to_float(Scalar<{ct}>::load({ptr} + ({idx}))))"

    def store_from_T(ptr: str, idx: str, val: str, dc: int) -> str:
        ct = CODE_TO_CTYPE[dc]
        if dc == 6:
            return f"Scalar<double>::store({ptr} + ({idx}), static_cast<double>({val}));"
        return f"Scalar<{ct}>::store({ptr} + ({idx}), Scalar<{ct}>::from(static_cast<float>({val})));"

    out_ptr_params = ", ".join(
        f"{out_ctypes[o]}* __restrict__ out_{o}" for o in range(num_outputs)
    )
    in_ptr_params = ", ".join(
        f"const {in_ctypes[i]}* __restrict__ p_{i}" for i in range(num_inputs)
    )
    ptr_sig = out_ptr_params + (", " + in_ptr_params if in_ptr_params else "")
    sc_arg = ", sc" if num_scalars > 0 else ""

    # 1. Contiguous 128-bit vectorized fast path:
    #    - All F32: float4 (4 elems/thread)
    #    - All F16 or all BF16: uint4 (8 elems/thread)
    all_f32 = (not use_double) and all(c == 0 for c in in_dcodes) and all(c == 0 for c in out_dcodes)
    all_f16 = (not use_double) and all(c == 1 for c in in_dcodes) and all(c == 1 for c in out_dcodes)
    all_bf16 = (not use_double) and all(c == 2 for c in in_dcodes) and all(c == 2 for c in out_dcodes)

    if all_f32:
        lines += [
            f"__global__ void fused_vec4_kernel(int64_t n, ScalarPack_{func_name} sc, {ptr_sig}) {{",
            "    const int64_t n4 = n >> 2;",
            "    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;",
        ]
        for o in range(num_outputs):
            lines.append(f"    auto* out4_{o} = reinterpret_cast<float4*>(out_{o});")
        for i in range(num_inputs):
            lines.append(f"    const auto* p4_{i} = reinterpret_cast<const float4*>(p_{i});")
        lines.append(
            "    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {"
        )
        for i in range(num_inputs):
            lines.append(f"        const float4 v_{i} = p4_{i}[i];")
        for lane in ("x", "y", "z", "w"):
            args = ", ".join(f"v_{i}.{lane}" for i in range(num_inputs)) + sc_arg
            lines.append(f"        const auto r_{lane} = fused_eval({args});")
        for o in range(num_outputs):
            lines.append(
                f"        out4_{o}[i] = make_float4(r_x.o[{o}], r_y.o[{o}], r_z.o[{o}], r_w.o[{o}]);"
            )
        lines += [
            "    }",
            "    const int64_t tail = n4 << 2;",
            "    for (int64_t i = tail + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {",
            "        const auto r = fused_eval("
            + ", ".join(f"p_{i}[i]" for i in range(num_inputs))
            + sc_arg
            + ");",
        ]
        for o in range(num_outputs):
            lines.append(f"        out_{o}[i] = r.o[{o}];")
        lines += ["    }", "}", ""]
    elif all_f16 or all_bf16:
        ct = "__half" if all_f16 else "__mt_bfloat16"
        lines += [
            f"__global__ void fused_vec8_kernel(int64_t n, ScalarPack_{func_name} sc, {ptr_sig}) {{",
            "    const int64_t n8 = n >> 3;",
            "    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;",
        ]
        for o in range(num_outputs):
            lines.append(f"    auto* out8_{o} = reinterpret_cast<uint4*>(out_{o});")
        for i in range(num_inputs):
            lines.append(f"    const auto* p8_{i} = reinterpret_cast<const uint4*>(p_{i});")
        lines.append(
            "    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n8; i += stride) {"
        )
        for i in range(num_inputs):
            lines.append(f"        uint4 raw_{i} = p8_{i}[i];")
            lines.append(f"        const {ct}* e_{i} = reinterpret_cast<const {ct}*>(&raw_{i});")
        for o in range(num_outputs):
            lines.append(f"        uint4 oraw_{o};")
            lines.append(f"        {ct}* oe_{o} = reinterpret_cast<{ct}*>(&oraw_{o});")
        lines.append("        #pragma unroll")
        lines.append("        for (int k = 0; k < 8; ++k) {")
        args = (
            ", ".join(f"Scalar<{ct}>::to_float(e_{i}[k])" for i in range(num_inputs))
            + sc_arg
        )
        lines.append(f"            const auto r = fused_eval({args});")
        for o in range(num_outputs):
            lines.append(f"            oe_{o}[k] = Scalar<{ct}>::from(r.o[{o}]);")
        lines.append("        }")
        for o in range(num_outputs):
            lines.append(f"        out8_{o}[i] = oraw_{o};")
        lines += [
            "    }",
            "    const int64_t tail = n8 << 3;",
            "    for (int64_t i = tail + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {",
            "        const auto r = fused_eval("
            + ", ".join(f"Scalar<{ct}>::to_float(p_{i}[i])" for i in range(num_inputs))
            + sc_arg
            + ");",
        ]
        for o in range(num_outputs):
            lines.append(f"        out_{o}[i] = Scalar<{ct}>::from(r.o[{o}]);")
        lines += ["    }", "}", ""]

    # 2. Contiguous generic linear kernel
    lines += [
        f"__global__ void fused_linear_kernel(int64_t n, ScalarPack_{func_name} sc, {ptr_sig}) {{",
        "    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;",
        "    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {",
        "        const auto r = fused_eval("
        + ", ".join(load_as_T(f"p_{i}", "i", in_dcodes[i]) for i in range(num_inputs))
        + sc_arg
        + ");",
    ]
    for o in range(num_outputs):
        lines.append("        " + store_from_T(f"out_{o}", "i", f"r.o[{o}]", out_dcodes[o]))
    lines += ["    }", "}", ""]

    # 3. Coalesced N-D Strided + Broadcast kernel (zero contiguous copies!)
    lines += [
        f"__global__ void fused_strided_kernel(int64_t n, StridedDesc_{func_name} desc, ScalarPack_{func_name} sc, {ptr_sig}) {{",
        "    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;",
        "    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {",
        "        int64_t rem = i;",
    ]
    for k in range(num_inputs):
        lines.append(f"        int64_t off_{k} = 0;")
    lines += [
        "        for (int d = desc.ndim - 1; d >= 0; --d) {",
        "            const int64_t sz = desc.sizes[d];",
        "            const int64_t coord = rem % sz;",
        "            rem /= sz;",
    ]
    for k in range(num_inputs):
        lines.append(f"            off_{k} += coord * desc.strides[{k}][d];")
    lines += [
        "        }",
        "        const auto r = fused_eval("
        + ", ".join(load_as_T(f"p_{k}", f"off_{k}", in_dcodes[k]) for k in range(num_inputs))
        + sc_arg
        + ");",
    ]
    for o in range(num_outputs):
        lines.append("        " + store_from_T(f"out_{o}", "i", f"r.o[{o}]", out_dcodes[o]))
    lines += ["    }", "}", ""]

    # C host entry point
    # Signature: (int64_t n, int is_contig, int ndim, const int64_t* sizes, const int64_t* strides,
    #             const double* scalars, const uintptr_t* out_addrs, const uintptr_t* in_addrs, void* stream_ptr)
    out_cast_args = ", ".join(
        f"reinterpret_cast<{out_ctypes[o]}*>(out_addrs[{o}])" for o in range(num_outputs)
    )
    in_cast_args = ", ".join(
        f"reinterpret_cast<const {in_ctypes[i]}*>(in_addrs[{i}])" for i in range(num_inputs)
    )
    call_ptrs = out_cast_args + (", " + in_cast_args if in_cast_args else "")

    lines += [
        f'extern "C" int {func_name}(',
        "    int64_t n, int is_contig, int ndim,",
        "    const int64_t* sizes, const int64_t* strides,",
        "    const double* scalars,",
        "    const uintptr_t* out_addrs, const uintptr_t* in_addrs, void* stream_ptr",
        ") {",
        "    if (n <= 0) return 0;",
        "    musaStream_t s = static_cast<musaStream_t>(stream_ptr);",
        f"    ScalarPack_{func_name} sc{{}};",
    ]
    for si in range(num_scalars):
        lines.append(f"    sc.v[{si}] = static_cast<{T}>(scalars[{si}]);")
    lines += [
        "    constexpr int kBlock = 256;",
        "    if (is_contig) {",
    ]
    if all_f32:
        lines += [
            "        uintptr_t align_mask = 0;",
            f"        for (int o = 0; o < {num_outputs}; ++o) align_mask |= out_addrs[o];",
            f"        for (int k = 0; k < {num_inputs}; ++k) align_mask |= in_addrs[k];",
            "        if ((align_mask & 15u) == 0 && n >= 1024) {",
            "            int blocks = static_cast<int>(std::min<int64_t>(((n >> 2) + kBlock - 1) / kBlock, 4096));",
            f"            fused_vec4_kernel<<<blocks, kBlock, 0, s>>>(n, sc, {call_ptrs});",
            "            return musaGetLastError() == musaSuccess ? 0 : -1;",
            "        }",
        ]
    elif all_f16 or all_bf16:
        lines += [
            "        uintptr_t align_mask = 0;",
            f"        for (int o = 0; o < {num_outputs}; ++o) align_mask |= out_addrs[o];",
            f"        for (int k = 0; k < {num_inputs}; ++k) align_mask |= in_addrs[k];",
            "        if ((align_mask & 15u) == 0 && n >= 2048) {",
            "            int blocks = static_cast<int>(std::min<int64_t>(((n >> 3) + kBlock - 1) / kBlock, 4096));",
            f"            fused_vec8_kernel<<<blocks, kBlock, 0, s>>>(n, sc, {call_ptrs});",
            "            return musaGetLastError() == musaSuccess ? 0 : -1;",
            "        }",
        ]
    lines += [
        "        int blocks = static_cast<int>(std::min<int64_t>((n + kBlock - 1) / kBlock, 4096));",
        f"        fused_linear_kernel<<<blocks, kBlock, 0, s>>>(n, sc, {call_ptrs});",
        "        return musaGetLastError() == musaSuccess ? 0 : -1;",
        "    }",
        f"    if (ndim < 1 || ndim > {MAX_DIMS}) return -1;",
        f"    StridedDesc_{func_name} desc{{}};",
        "    desc.ndim = ndim;",
        "    for (int d = 0; d < ndim; ++d) desc.sizes[d] = sizes[d];",
        f"    for (int k = 0; k < {num_inputs}; ++k) {{",
        "        for (int d = 0; d < ndim; ++d) desc.strides[k][d] = strides[k * ndim + d];",
        "    }",
        "    int blocks = static_cast<int>(std::min<int64_t>((n + kBlock - 1) / kBlock, 4096));",
        f"    fused_strided_kernel<<<blocks, kBlock, 0, s>>>(n, desc, sc, {call_ptrs});",
        "    return musaGetLastError() == musaSuccess ? 0 : -1;",
        "}",
    ]
    return "\n".join(lines) + "\n"


def compile_pointwise_kernel(
    in_dcodes: tuple[int, ...],
    out_dcodes: tuple[int, ...],
    num_scalars: int,
    ops_ir: list[tuple[str, list[tuple[str, Any]], dict[str, Any]]],
    out_tmp_indices: tuple[int, ...],
) -> Any:
    """Compile and cache a fused pointwise `.mu` kernel (contiguous + strided + broadcast)."""
    cache_key = (in_dcodes, out_dcodes, num_scalars, ops_ir, out_tmp_indices)
    argtypes = [
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
    ]
    return compile_mu_so(
        cache_key,
        "tp_musa_pw",
        lambda fn_name: _generate_pointwise_mu_source(
            fn_name, in_dcodes, out_dcodes, num_scalars, ops_ir, out_tmp_indices
        ),
        argtypes,
    )


# ---------------------------------------------------------------------------
# 5. General Reduction + Prologue + Epilogue `.mu` Codegen
# ---------------------------------------------------------------------------

REDUCE_OP_INIT = {
    "sum": "0.0f",
    "mean": "0.0f",
    "amax": "(-INFINITY)",
    "amin": "INFINITY",
    "prod": "1.0f",
}


def _reduce_combine_expr(red_op: str, a: str, b: str) -> str:
    if red_op in ("sum", "mean"):
        return f"({a} + {b})"
    if red_op == "amax":
        return f"fmax_nan({a}, {b})"
    if red_op == "amin":
        return f"fmin_nan({a}, {b})"
    if red_op == "prod":
        return f"({a} * {b})"
    raise ValueError(f"unsupported reduction op: {red_op}")


def _generate_reduction_mu_source(
    func_name: str,
    red_op: str,
    pro_in_dcodes: tuple[int, ...],
    pro_ops_ir: list[tuple[str, list[tuple[str, Any]], dict[str, Any]]],
    epi_in_dcodes: tuple[int, ...],
    epi_ops_ir: list[tuple[str, list[tuple[str, Any]], dict[str, Any]]],
    out_dcode: int,
    num_scalars: int,
) -> str:
    num_pro_in = len(pro_in_dcodes)
    num_epi_in = len(epi_in_dcodes)
    pro_ctypes = [CODE_TO_CTYPE[c] for c in pro_in_dcodes]
    epi_ctypes = [CODE_TO_CTYPE[c] for c in epi_in_dcodes]
    out_ctype = CODE_TO_CTYPE[out_dcode]
    init_lit = REDUCE_OP_INIT[red_op]

    lines = [
        "#include <algorithm>",
        "#include <cmath>",
        "#include <cstdint>",
        '#include "device.h"',
        "using namespace tpm;",
        "",
        "constexpr int kRedBlock = 256;",
        "",
        f"struct RedDesc_{func_name} {{",
        "    int k_ndim;",
        "    int r_ndim;",
        f"    int64_t k_sizes[{MAX_DIMS}];",
        f"    int64_t r_sizes[{MAX_DIMS}];",
        f"    int64_t p_k_strides[{max(1, num_pro_in)}][{MAX_DIMS}];",
        f"    int64_t p_r_strides[{max(1, num_pro_in)}][{MAX_DIMS}];",
        f"    int64_t e_k_strides[{max(1, num_epi_in)}][{MAX_DIMS}];",
        "};",
        "",
        f"struct RedScalars_{func_name} {{",
        f"    float v[{max(1, num_scalars)}];",
        "};",
        "",
        "__device__ __forceinline__ float red_combine(float a, float b) {",
        f"    return {_reduce_combine_expr(red_op, 'a', 'b')};",
        "}",
        "",
        "__device__ __forceinline__ float block_reduce_f32(float val) {",
        "    __shared__ float sdata[kRedBlock];",
        "    const int tid = threadIdx.x;",
        "    sdata[tid] = val;",
        "    __syncthreads();",
        "    for (int s = kRedBlock >> 1; s > 0; s >>= 1) {",
        "        if (tid < s) sdata[tid] = red_combine(sdata[tid], sdata[tid + s]);",
        "        __syncthreads();",
        "    }",
        "    return sdata[0];",
        "}",
        "",
    ]

    # Prologue eval
    pro_params = [f"float in_{i}" for i in range(num_pro_in)]
    if num_scalars > 0:
        pro_params.append(f"const RedScalars_{func_name}& sc")
    lines.append("__device__ __forceinline__ float pro_eval(" + ", ".join(pro_params) + ") {")
    for si in range(num_scalars):
        lines.append(f"    const float sc_{si} = sc.v[{si}];")
    if pro_ops_ir:
        lines += _emit_eval_body(pro_ops_ir, use_double=False)
        lines.append(f"    return t_{len(pro_ops_ir) - 1};")
    else:
        lines.append("    return in_0;")
    lines.append("}")
    lines.append("")

    # Epilogue eval: in_0 is reduced value, in_1.. are external epilogue inputs
    epi_params = ["float in_0"] + [f"float in_{i + 1}" for i in range(num_epi_in)]
    if num_scalars > 0:
        epi_params.append(f"const RedScalars_{func_name}& sc")
    lines.append("__device__ __forceinline__ float epi_eval(" + ", ".join(epi_params) + ") {")
    for si in range(num_scalars):
        lines.append(f"    const float sc_{si} = sc.v[{si}];")
    if epi_ops_ir:
        lines += _emit_eval_body(epi_ops_ir, use_double=False)
        lines.append(f"    return t_{len(epi_ops_ir) - 1};")
    else:
        lines.append("    return in_0;")
    lines.append("}")
    lines.append("")

    def load_f(ptr: str, idx: str, dc: int) -> str:
        ct = CODE_TO_CTYPE[dc]
        return f"Scalar<{ct}>::to_float(Scalar<{ct}>::load({ptr} + ({idx})))"

    pro_ptr_sig = ", ".join(f"const {pro_ctypes[i]}* __restrict__ p_{i}" for i in range(num_pro_in))
    epi_ptr_sig = ", ".join(f"const {epi_ctypes[i]}* __restrict__ e_{i}" for i in range(num_epi_in))
    all_ptr_sig = f"{out_ctype}* __restrict__ out"
    if pro_ptr_sig:
        all_ptr_sig += ", " + pro_ptr_sig
    if epi_ptr_sig:
        all_ptr_sig += ", " + epi_ptr_sig
    sc_arg = ", sc" if num_scalars > 0 else ""

    # Kernel 1: Per-row / per-kept-element block reduction (handles M >= 1, strided + broadcast)
    lines += [
        f"__global__ void red_rows_kernel(int64_t M, int64_t R, RedDesc_{func_name} desc, RedScalars_{func_name} sc, {all_ptr_sig}) {{",
        "    for (int64_t m = blockIdx.x; m < M; m += gridDim.x) {",
        "        int64_t rem_k = m;",
    ]
    for i in range(num_pro_in):
        lines.append(f"        int64_t p_base_{i} = 0;")
    for i in range(num_epi_in):
        lines.append(f"        int64_t e_off_{i} = 0;")
    lines += [
        "        for (int d = desc.k_ndim - 1; d >= 0; --d) {",
        "            const int64_t sz = desc.k_sizes[d];",
        "            const int64_t coord = rem_k % sz;",
        "            rem_k /= sz;",
    ]
    for i in range(num_pro_in):
        lines.append(f"            p_base_{i} += coord * desc.p_k_strides[{i}][d];")
    for i in range(num_epi_in):
        lines.append(f"            e_off_{i} += coord * desc.e_k_strides[{i}][d];")
    lines += [
        "        }",
        f"        float acc = {init_lit};",
        "        if (desc.r_ndim == 1) {",
        "            for (int64_t r = threadIdx.x; r < R; r += kRedBlock) {",
        "                const float v = pro_eval("
        + ", ".join(
            load_f(f"p_{i}", f"p_base_{i} + r * desc.p_r_strides[{i}][0]", pro_in_dcodes[i])
            for i in range(num_pro_in)
        )
        + sc_arg
        + ");",
        "                acc = red_combine(acc, v);",
        "            }",
        "        } else {",
        "            for (int64_t r = threadIdx.x; r < R; r += kRedBlock) {",
        "                int64_t rem_r = r;",
    ]
    for i in range(num_pro_in):
        lines.append(f"                int64_t po_{i} = p_base_{i};")
    lines += [
        "                for (int d = desc.r_ndim - 1; d >= 0; --d) {",
        "                    const int64_t sz = desc.r_sizes[d];",
        "                    const int64_t coord = rem_r % sz;",
        "                    rem_r /= sz;",
    ]
    for i in range(num_pro_in):
        lines.append(f"                    po_{i} += coord * desc.p_r_strides[{i}][d];")
    lines += [
        "                }",
        "                const float v = pro_eval("
        + ", ".join(load_f(f"p_{i}", f"po_{i}", pro_in_dcodes[i]) for i in range(num_pro_in))
        + sc_arg
        + ");",
        "                acc = red_combine(acc, v);",
        "            }",
        "        }",
        "        acc = block_reduce_f32(acc);",
        "        if (threadIdx.x == 0) {",
    ]
    if red_op == "mean":
        lines.append("            acc = acc / static_cast<float>(R);")
    epi_call_args = (
        ["acc"]
        + [load_f(f"e_{i}", f"e_off_{i}", epi_in_dcodes[i]) for i in range(num_epi_in)]
    )
    lines += [
        f"            const float res = epi_eval({', '.join(epi_call_args)}{sc_arg});",
        f"            Scalar<{out_ctype}>::store(out + m, Scalar<{out_ctype}>::from(res));",
        "        }",
        "    }",
        "}",
        "",
    ]

    # Kernel 2: Two-stage full reduction (M == 1, large R)
    pro_only_sig = ", ".join(f"const {pro_ctypes[i]}* __restrict__ p_{i}" for i in range(num_pro_in))
    epi_only_sig = f"{out_ctype}* __restrict__ out" + (", " + epi_ptr_sig if epi_ptr_sig else "")
    lines += [
        f"__global__ void red_full_stage1_kernel(int64_t R, float* __restrict__ partials, RedDesc_{func_name} desc, RedScalars_{func_name} sc, {pro_only_sig}) {{",
        f"    float acc = {init_lit};",
        "    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;",
        "    const int64_t start = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "    if (desc.r_ndim == 1) {",
        "        for (int64_t r = start; r < R; r += step) {",
        "            const float v = pro_eval("
        + ", ".join(
            load_f(f"p_{i}", f"r * desc.p_r_strides[{i}][0]", pro_in_dcodes[i])
            for i in range(num_pro_in)
        )
        + sc_arg
        + ");",
        "            acc = red_combine(acc, v);",
        "        }",
        "    } else {",
        "        for (int64_t r = start; r < R; r += step) {",
        "            int64_t rem_r = r;",
    ]
    for i in range(num_pro_in):
        lines.append(f"            int64_t po_{i} = 0;")
    lines += [
        "            for (int d = desc.r_ndim - 1; d >= 0; --d) {",
        "                const int64_t sz = desc.r_sizes[d];",
        "                const int64_t coord = rem_r % sz;",
        "                rem_r /= sz;",
    ]
    for i in range(num_pro_in):
        lines.append(f"                po_{i} += coord * desc.p_r_strides[{i}][d];")
    lines += [
        "            }",
        "            const float v = pro_eval("
        + ", ".join(load_f(f"p_{i}", f"po_{i}", pro_in_dcodes[i]) for i in range(num_pro_in))
        + sc_arg
        + ");",
        "            acc = red_combine(acc, v);",
        "        }",
        "    }",
        "    acc = block_reduce_f32(acc);",
        "    if (threadIdx.x == 0) partials[blockIdx.x] = acc;",
        "}",
        "",
        f"__global__ void red_full_stage2_kernel(int num_parts, int64_t R, const float* __restrict__ partials, RedScalars_{func_name} sc, {epi_only_sig}) {{",
        f"    float acc = {init_lit};",
        "    for (int i = threadIdx.x; i < num_parts; i += kRedBlock) {",
        "        acc = red_combine(acc, partials[i]);",
        "    }",
        "    acc = block_reduce_f32(acc);",
        "    if (threadIdx.x == 0) {",
    ]
    if red_op == "mean":
        lines.append("        acc = acc / static_cast<float>(R);")
    epi_call_s2 = ["acc"] + [load_f(f"e_{i}", "0", epi_in_dcodes[i]) for i in range(num_epi_in)]
    lines += [
        f"        const float res = epi_eval({', '.join(epi_call_s2)}{sc_arg});",
        f"        Scalar<{out_ctype}>::store(out, Scalar<{out_ctype}>::from(res));",
        "    }",
        "}",
        "",
    ]

    # C host entry point
    pro_cast = ", ".join(
        f"reinterpret_cast<const {pro_ctypes[i]}*>(pro_addrs[{i}])" for i in range(num_pro_in)
    )
    epi_cast = ", ".join(
        f"reinterpret_cast<const {epi_ctypes[i]}*>(epi_addrs[{i}])" for i in range(num_epi_in)
    )
    all_call = f"reinterpret_cast<{out_ctype}*>(out_addr)"
    if pro_cast:
        all_call += ", " + pro_cast
    if epi_cast:
        all_call += ", " + epi_cast
    epi_s2_call = f"reinterpret_cast<{out_ctype}*>(out_addr)" + (", " + epi_cast if epi_cast else "")

    lines += [
        f'extern "C" int {func_name}(',
        "    int64_t M, int64_t R, int k_ndim, int r_ndim,",
        "    const int64_t* k_sizes, const int64_t* r_sizes,",
        "    const int64_t* p_k_strides, const int64_t* p_r_strides, const int64_t* e_k_strides,",
        "    const double* scalars,",
        "    uintptr_t out_addr, uintptr_t partials_addr, int max_partials,",
        "    const uintptr_t* pro_addrs, const uintptr_t* epi_addrs, void* stream_ptr",
        ") {",
        "    if (M <= 0 || R <= 0) return 0;",
        f"    if (k_ndim < 0 || k_ndim > {MAX_DIMS} || r_ndim < 1 || r_ndim > {MAX_DIMS}) return -1;",
        "    musaStream_t s = static_cast<musaStream_t>(stream_ptr);",
        f"    RedDesc_{func_name} desc{{}};",
        "    desc.k_ndim = k_ndim;",
        "    desc.r_ndim = r_ndim;",
        "    for (int d = 0; d < k_ndim; ++d) desc.k_sizes[d] = k_sizes[d];",
        "    for (int d = 0; d < r_ndim; ++d) desc.r_sizes[d] = r_sizes[d];",
        f"    for (int i = 0; i < {num_pro_in}; ++i) {{",
        "        for (int d = 0; d < k_ndim; ++d) desc.p_k_strides[i][d] = p_k_strides[i * k_ndim + d];",
        "        for (int d = 0; d < r_ndim; ++d) desc.p_r_strides[i][d] = p_r_strides[i * r_ndim + d];",
        "    }",
        f"    for (int i = 0; i < {num_epi_in}; ++i) {{",
        "        for (int d = 0; d < k_ndim; ++d) desc.e_k_strides[i][d] = e_k_strides[i * k_ndim + d];",
        "    }",
        f"    RedScalars_{func_name} sc{{}};",
    ]
    for si in range(num_scalars):
        lines.append(f"    sc.v[{si}] = static_cast<float>(scalars[{si}]);")
    lines += [
        "    if (M == 1 && R >= 8192 && partials_addr != 0 && max_partials > 0) {",
        "        int parts = static_cast<int>(std::min<int64_t>((R + 1023) / 1024, max_partials));",
        "        if (parts < 1) parts = 1;",
        "        float* part_ptr = reinterpret_cast<float*>(partials_addr);",
        f"        red_full_stage1_kernel<<<parts, kRedBlock, 0, s>>>(R, part_ptr, desc, sc, {pro_cast});",
        f"        red_full_stage2_kernel<<<1, kRedBlock, 0, s>>>(parts, R, part_ptr, sc, {epi_s2_call});",
        "        return musaGetLastError() == musaSuccess ? 0 : -1;",
        "    }",
        "    int grid = static_cast<int>(std::min<int64_t>(M, 65535));",
        f"    red_rows_kernel<<<grid, kRedBlock, 0, s>>>(M, R, desc, sc, {all_call});",
        "    return musaGetLastError() == musaSuccess ? 0 : -1;",
        "}",
    ]
    return "\n".join(lines) + "\n"


def compile_reduction_kernel(
    red_op: str,
    pro_in_dcodes: tuple[int, ...],
    pro_ops_ir: list[tuple[str, list[tuple[str, Any]], dict[str, Any]]],
    epi_in_dcodes: tuple[int, ...],
    epi_ops_ir: list[tuple[str, list[tuple[str, Any]], dict[str, Any]]],
    out_dcode: int,
    num_scalars: int,
) -> Any:
    cache_key = (
        red_op,
        pro_in_dcodes,
        pro_ops_ir,
        epi_in_dcodes,
        epi_ops_ir,
        out_dcode,
        num_scalars,
    )
    argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
    ]
    return compile_mu_so(
        cache_key,
        f"tp_musa_red_{red_op}",
        lambda fn_name: _generate_reduction_mu_source(
            fn_name,
            red_op,
            pro_in_dcodes,
            pro_ops_ir,
            epi_in_dcodes,
            epi_ops_ir,
            out_dcode,
            num_scalars,
        ),
        argtypes,
    )


# ---------------------------------------------------------------------------
# 6. Fused Row Norm / Softmax + Prologue + Epilogue `.mu` Codegen
# ---------------------------------------------------------------------------
# Supported kinds:
#   - "softmax":          prologue(x) -> max, sum_exp -> exp(v - max) / sum -> epilogue
#   - "log_softmax":      prologue(x) -> max, sum_exp -> (v - max) - log(sum) -> epilogue
#   - "softmax_bwd":      prologue0(dy), prologue1(y) -> dot=sum(dy*y) -> y*(dy - dot) -> epilogue
#   - "log_softmax_bwd":  prologue0(dy), prologue1(y) -> s=sum(dy) -> dy - exp(y)*s -> epilogue
#   - "layer_norm":       prologue(x) -> mean, rstd -> (x - mean)*rstd * w + b -> epilogue
#                         (+ optional out_mean, out_rstd for AOT backward!)
#   - "rms_norm":         prologue(x) -> rstd=rsqrt(mean(x^2)+eps) -> x * rstd * w -> epilogue
#                         (+ optional out_rstd!)


def _generate_row_norm_softmax_mu_source(
    func_name: str,
    kind: str,
    pro_in_dcodes: tuple[int, ...],
    pro_ops_ir: list[tuple[str, list[tuple[str, Any]], dict[str, Any]]],
    pro_out_idx: int,
    pro_out2_idx: int,  # used for softmax_bwd / log_softmax_bwd second input (y)
    has_weight: bool,
    weight_dcode: int,
    has_bias: bool,
    bias_dcode: int,
    epi_in_dcodes: tuple[int, ...],
    epi_ops_ir: list[tuple[str, list[tuple[str, Any]], dict[str, Any]]],
    out_dcode: int,
    save_stats: bool,
    num_scalars: int,
) -> str:
    num_pro_in = len(pro_in_dcodes)
    num_epi_in = len(epi_in_dcodes)
    pro_ctypes = [CODE_TO_CTYPE[c] for c in pro_in_dcodes]
    epi_ctypes = [CODE_TO_CTYPE[c] for c in epi_in_dcodes]
    out_ctype = CODE_TO_CTYPE[out_dcode]
    w_ctype = CODE_TO_CTYPE[weight_dcode] if has_weight else "float"
    b_ctype = CODE_TO_CTYPE[bias_dcode] if has_bias else "float"
    is_bwd_sm = kind in ("softmax_bwd", "log_softmax_bwd")

    lines = [
        "#include <algorithm>",
        "#include <cmath>",
        "#include <cstdint>",
        '#include "device.h"',
        "using namespace tpm;",
        "",
        "constexpr int kRowBlock = 256;",
        "constexpr int kRegItems = 8;",  # 256 * 8 = 2048 elements cached in registers!
        "",
        f"struct RowDesc_{func_name} {{",
        "    int k_ndim;",
        "    int r_ndim;",
        f"    int64_t k_sizes[{MAX_DIMS}];",
        f"    int64_t r_sizes[{MAX_DIMS}];",
        f"    int64_t p_k_strides[{max(1, num_pro_in)}][{MAX_DIMS}];",
        f"    int64_t p_r_strides[{max(1, num_pro_in)}][{MAX_DIMS}];",
        f"    int64_t e_k_strides[{max(1, num_epi_in)}][{MAX_DIMS}];",
        f"    int64_t e_r_strides[{max(1, num_epi_in)}][{MAX_DIMS}];",
        "    int64_t out_k_stride;",
        "    int64_t out_r_stride;",
        "};",
        "",
        f"struct RowScalars_{func_name} {{",
        f"    float v[{max(1, num_scalars)}];",
        "};",
        "",
        "__device__ __forceinline__ float block_sum_f32(float val) {",
        "    __shared__ float sdata[kRowBlock];",
        "    const int tid = threadIdx.x;",
        "    sdata[tid] = val;",
        "    __syncthreads();",
        "    for (int s = kRowBlock >> 1; s > 0; s >>= 1) {",
        "        if (tid < s) sdata[tid] += sdata[tid + s];",
        "        __syncthreads();",
        "    }",
        "    return sdata[0];",
        "}",
        "",
        "__device__ __forceinline__ float block_max_f32(float val) {",
        "    __shared__ float sdata[kRowBlock];",
        "    const int tid = threadIdx.x;",
        "    sdata[tid] = val;",
        "    __syncthreads();",
        "    for (int s = kRowBlock >> 1; s > 0; s >>= 1) {",
        "        if (tid < s) sdata[tid] = fmax_nan(sdata[tid], sdata[tid + s]);",
        "        __syncthreads();",
        "    }",
        "    return sdata[0];",
        "}",
        "",
    ]

    # Prologue eval (returns float, or float2 for softmax_bwd)
    pro_params = [f"float in_{i}" for i in range(num_pro_in)]
    if num_scalars > 0:
        pro_params.append(f"const RowScalars_{func_name}& sc")
    ret_t = "float2" if is_bwd_sm else "float"
    lines.append(f"__device__ __forceinline__ {ret_t} pro_eval(" + ", ".join(pro_params) + ") {")
    for si in range(num_scalars):
        lines.append(f"    const float sc_{si} = sc.v[{si}];")
    if pro_ops_ir:
        lines += _emit_eval_body(pro_ops_ir, use_double=False)
        if is_bwd_sm:
            e0 = f"t_{pro_out_idx}" if pro_out_idx >= 0 else f"in_{-pro_out_idx - 1}"
            e1 = f"t_{pro_out2_idx}" if pro_out2_idx >= 0 else f"in_{-pro_out2_idx - 1}"
            lines.append(f"    return make_float2({e0}, {e1});")
        else:
            e0 = f"t_{pro_out_idx}" if pro_out_idx >= 0 else f"in_{-pro_out_idx - 1}"
            lines.append(f"    return {e0};")
    else:
        if is_bwd_sm:
            lines.append("    return make_float2(in_0, in_1);")
        else:
            lines.append("    return in_0;")
    lines.append("}")
    lines.append("")

    # Epilogue eval: in_0 is norm/softmax output, in_1.. are external epilogue inputs
    epi_params = ["float in_0"] + [f"float in_{i + 1}" for i in range(num_epi_in)]
    if num_scalars > 0:
        epi_params.append(f"const RowScalars_{func_name}& sc")
    lines.append("__device__ __forceinline__ float epi_eval(" + ", ".join(epi_params) + ") {")
    for si in range(num_scalars):
        lines.append(f"    const float sc_{si} = sc.v[{si}];")
    if epi_ops_ir:
        lines += _emit_eval_body(epi_ops_ir, use_double=False)
        lines.append(f"    return t_{len(epi_ops_ir) - 1};")
    else:
        lines.append("    return in_0;")
    lines.append("}")
    lines.append("")

    def load_f(ptr: str, idx: str, dc: int) -> str:
        ct = CODE_TO_CTYPE[dc]
        return f"Scalar<{ct}>::to_float(Scalar<{ct}>::load({ptr} + ({idx})))"

    pro_ptr_sig = ", ".join(f"const {pro_ctypes[i]}* __restrict__ p_{i}" for i in range(num_pro_in))
    epi_ptr_sig = ", ".join(f"const {epi_ctypes[i]}* __restrict__ e_{i}" for i in range(num_epi_in))
    sc_arg = ", sc" if num_scalars > 0 else ""

    kernel_params = [
        "int64_t M",
        "int64_t R",
        "float eps",
        f"RowDesc_{func_name} desc",
        f"RowScalars_{func_name} sc",
        f"{out_ctype}* __restrict__ out",
        "float* __restrict__ out_stat1",
        "float* __restrict__ out_stat2",
        f"const {w_ctype}* __restrict__ weight_p",
        f"const {b_ctype}* __restrict__ bias_p",
    ]
    if pro_ptr_sig:
        kernel_params.append(pro_ptr_sig)
    if epi_ptr_sig:
        kernel_params.append(epi_ptr_sig)

    lines += [
        f"__global__ void row_fused_kernel({', '.join(kernel_params)}) {{",
        "    for (int64_t m = blockIdx.x; m < M; m += gridDim.x) {",
        "        int64_t rem_k = m;",
    ]
    for i in range(num_pro_in):
        lines.append(f"        int64_t p_base_{i} = 0;")
    for i in range(num_epi_in):
        lines.append(f"        int64_t e_base_{i} = 0;")
    lines += [
        "        for (int d = desc.k_ndim - 1; d >= 0; --d) {",
        "            const int64_t sz = desc.k_sizes[d];",
        "            const int64_t coord = rem_k % sz;",
        "            rem_k /= sz;",
    ]
    for i in range(num_pro_in):
        lines.append(f"            p_base_{i} += coord * desc.p_k_strides[{i}][d];")
    for i in range(num_epi_in):
        lines.append(f"            e_base_{i} += coord * desc.e_k_strides[{i}][d];")
    lines += [
        "        }",
        "        const int64_t out_base = m * desc.out_k_stride;",
    ]

    # Helper macro-like lambda for loading prologue at index r
    lines += [
        "        auto read_pro = [&](int64_t r) {",
        "            if (desc.r_ndim == 1) {",
        "                return pro_eval("
        + ", ".join(
            load_f(f"p_{i}", f"p_base_{i} + r * desc.p_r_strides[{i}][0]", pro_in_dcodes[i])
            for i in range(num_pro_in)
        )
        + sc_arg
        + ");",
        "            }",
        "            int64_t rem_r = r;",
    ]
    for i in range(num_pro_in):
        lines.append(f"            int64_t po_{i} = p_base_{i};")
    lines += [
        "            for (int d = desc.r_ndim - 1; d >= 0; --d) {",
        "                const int64_t sz = desc.r_sizes[d];",
        "                const int64_t coord = rem_r % sz;",
        "                rem_r /= sz;",
    ]
    for i in range(num_pro_in):
        lines.append(f"                po_{i} += coord * desc.p_r_strides[{i}][d];")
    lines += [
        "            }",
        "            return pro_eval("
        + ", ".join(load_f(f"p_{i}", f"po_{i}", pro_in_dcodes[i]) for i in range(num_pro_in))
        + sc_arg
        + ");",
        "        };",
        "        auto write_epi = [&](int64_t r, float norm_v) {",
    ]
    if num_epi_in == 0:
        lines += [
            f"            const float res = epi_eval(norm_v{sc_arg});",
            f"            Scalar<{out_ctype}>::store(out + out_base + r * desc.out_r_stride, Scalar<{out_ctype}>::from(res));",
        ]
    else:
        lines += [
            "            float res;",
            "            if (desc.r_ndim == 1) {",
            "                res = epi_eval(norm_v, "
            + ", ".join(
                load_f(f"e_{i}", f"e_base_{i} + r * desc.e_r_strides[{i}][0]", epi_in_dcodes[i])
                for i in range(num_epi_in)
            )
            + sc_arg
            + ");",
            "            } else {",
            "                int64_t rem_r = r;",
        ]
        for i in range(num_epi_in):
            lines.append(f"                int64_t eo_{i} = e_base_{i};")
        lines += [
            "                for (int d = desc.r_ndim - 1; d >= 0; --d) {",
            "                    const int64_t sz = desc.r_sizes[d];",
            "                    const int64_t coord = rem_r % sz;",
            "                    rem_r /= sz;",
        ]
        for i in range(num_epi_in):
            lines.append(f"                    eo_{i} += coord * desc.e_r_strides[{i}][d];")
        lines += [
            "                }",
            "                res = epi_eval(norm_v, "
            + ", ".join(load_f(f"e_{i}", f"eo_{i}", epi_in_dcodes[i]) for i in range(num_epi_in))
            + sc_arg
            + ");",
            "            }",
            f"            Scalar<{out_ctype}>::store(out + out_base + r * desc.out_r_stride, Scalar<{out_ctype}>::from(res));",
        ]
    lines.append("        };")

    # Emit kind-specific reduction + register-cache fast path (R <= kRowBlock * kRegItems)
    lines.append("        if (R <= kRowBlock * kRegItems) {")
    if kind in ("softmax", "log_softmax"):
        lines += [
            "            float cache[kRegItems];",
            "            float max_v = -INFINITY;",
            "            int cnt = 0;",
            "            for (int64_t r = threadIdx.x; r < R; r += kRowBlock) {",
            "                const float v = read_pro(r);",
            "                cache[cnt++] = v;",
            "                max_v = fmax_nan(max_v, v);",
            "            }",
            "            max_v = block_max_f32(max_v);",
            "            float sum_e = 0.0f;",
            "            for (int j = 0; j < cnt; ++j) {",
            "                sum_e += expf(cache[j] - max_v);",
            "            }",
            "            sum_e = block_sum_f32(sum_e);",
            "            const float log_sum = logf(sum_e);",
            "            const float inv_sum = 1.0f / sum_e;",
            "            int j = 0;",
            "            for (int64_t r = threadIdx.x; r < R; r += kRowBlock, ++j) {",
            "                const float shifted = cache[j] - max_v;",
            (
                "                const float yv = shifted - log_sum;"
                if kind == "log_softmax"
                else "                const float yv = expf(shifted) * inv_sum;"
            ),
            "                write_epi(r, yv);",
            "            }",
        ]
    elif kind == "softmax_bwd":
        lines += [
            "            float2 cache[kRegItems];",
            "            float dot = 0.0f;",
            "            int cnt = 0;",
            "            for (int64_t r = threadIdx.x; r < R; r += kRowBlock) {",
            "                const float2 pair = read_pro(r);",
            "                cache[cnt++] = pair;",
            "                dot += pair.x * pair.y;",
            "            }",
            "            dot = block_sum_f32(dot);",
            "            int j = 0;",
            "            for (int64_t r = threadIdx.x; r < R; r += kRowBlock, ++j) {",
            "                write_epi(r, cache[j].y * (cache[j].x - dot));",
            "            }",
        ]
    elif kind == "log_softmax_bwd":
        lines += [
            "            float2 cache[kRegItems];",
            "            float sum_dy = 0.0f;",
            "            int cnt = 0;",
            "            for (int64_t r = threadIdx.x; r < R; r += kRowBlock) {",
            "                const float2 pair = read_pro(r);",
            "                cache[cnt++] = pair;",
            "                sum_dy += pair.x;",
            "            }",
            "            sum_dy = block_sum_f32(sum_dy);",
            "            int j = 0;",
            "            for (int64_t r = threadIdx.x; r < R; r += kRowBlock, ++j) {",
            "                write_epi(r, cache[j].x - expf(cache[j].y) * sum_dy);",
            "            }",
        ]
    elif kind == "layer_norm":
        lines += [
            "            float cache[kRegItems];",
            "            float sum = 0.0f;",
            "            int cnt = 0;",
            "            for (int64_t r = threadIdx.x; r < R; r += kRowBlock) {",
            "                const float v = read_pro(r);",
            "                cache[cnt++] = v;",
            "                sum += v;",
            "            }",
            "            const float mean = block_sum_f32(sum) / static_cast<float>(R);",
            "            float sq = 0.0f;",
            "            for (int j = 0; j < cnt; ++j) {",
            "                const float d = cache[j] - mean;",
            "                sq += d * d;",
            "            }",
            "            const float rstd = rsqrtf(block_sum_f32(sq) / static_cast<float>(R) + eps);",
        ]
        if save_stats:
            lines += [
                "            if (threadIdx.x == 0) {",
                "                if (out_stat1 != nullptr) out_stat1[m] = mean;",
                "                if (out_stat2 != nullptr) out_stat2[m] = rstd;",
                "            }",
            ]
        lines += [
            "            int j = 0;",
            "            for (int64_t r = threadIdx.x; r < R; r += kRowBlock, ++j) {",
            "                float nv = (cache[j] - mean) * rstd;",
        ]
        if has_weight:
            lines.append(
                f"                nv *= Scalar<{w_ctype}>::to_float(Scalar<{w_ctype}>::load(weight_p + r));"
            )
        if has_bias:
            lines.append(
                f"                nv += Scalar<{b_ctype}>::to_float(Scalar<{b_ctype}>::load(bias_p + r));"
            )
        lines += [
            "                write_epi(r, nv);",
            "            }",
        ]
    elif kind == "rms_norm":
        lines += [
            "            float cache[kRegItems];",
            "            float sq = 0.0f;",
            "            int cnt = 0;",
            "            for (int64_t r = threadIdx.x; r < R; r += kRowBlock) {",
            "                const float v = read_pro(r);",
            "                cache[cnt++] = v;",
            "                sq += v * v;",
            "            }",
            "            const float rstd = rsqrtf(block_sum_f32(sq) / static_cast<float>(R) + eps);",
        ]
        if save_stats:
            lines += [
                "            if (threadIdx.x == 0 && out_stat1 != nullptr) out_stat1[m] = rstd;",
            ]
        lines += [
            "            int j = 0;",
            "            for (int64_t r = threadIdx.x; r < R; r += kRowBlock, ++j) {",
            "                float nv = cache[j] * rstd;",
        ]
        if has_weight:
            lines.append(
                f"                nv *= Scalar<{w_ctype}>::to_float(Scalar<{w_ctype}>::load(weight_p + r));"
            )
        lines += [
            "                write_epi(r, nv);",
            "            }",
        ]

    # Large-row fallback (R > 2048): multi-pass without spilling registers
    lines.append("        } else {")
    if kind in ("softmax", "log_softmax"):
        lines += [
            "            float max_v = -INFINITY;",
            "            for (int64_t r = threadIdx.x; r < R; r += kRowBlock) {",
            "                max_v = fmax_nan(max_v, read_pro(r));",
            "            }",
            "            max_v = block_max_f32(max_v);",
            "            float sum_e = 0.0f;",
            "            for (int64_t r = threadIdx.x; r < R; r += kRowBlock) {",
            "                sum_e += expf(read_pro(r) - max_v);",
            "            }",
            "            sum_e = block_sum_f32(sum_e);",
            "            const float log_sum = logf(sum_e);",
            "            const float inv_sum = 1.0f / sum_e;",
            "            for (int64_t r = threadIdx.x; r < R; r += kRowBlock) {",
            "                const float shifted = read_pro(r) - max_v;",
            (
                "                const float yv = shifted - log_sum;"
                if kind == "log_softmax"
                else "                const float yv = expf(shifted) * inv_sum;"
            ),
            "                write_epi(r, yv);",
            "            }",
        ]
    elif kind == "softmax_bwd":
        lines += [
            "            float dot = 0.0f;",
            "            for (int64_t r = threadIdx.x; r < R; r += kRowBlock) {",
            "                const float2 pair = read_pro(r);",
            "                dot += pair.x * pair.y;",
            "            }",
            "            dot = block_sum_f32(dot);",
            "            for (int64_t r = threadIdx.x; r < R; r += kRowBlock) {",
            "                const float2 pair = read_pro(r);",
            "                write_epi(r, pair.y * (pair.x - dot));",
            "            }",
        ]
    elif kind == "log_softmax_bwd":
        lines += [
            "            float sum_dy = 0.0f;",
            "            for (int64_t r = threadIdx.x; r < R; r += kRowBlock) {",
            "                sum_dy += read_pro(r).x;",
            "            }",
            "            sum_dy = block_sum_f32(sum_dy);",
            "            for (int64_t r = threadIdx.x; r < R; r += kRowBlock) {",
            "                const float2 pair = read_pro(r);",
            "                write_epi(r, pair.x - expf(pair.y) * sum_dy);",
            "            }",
        ]
    elif kind == "layer_norm":
        lines += [
            "            float sum = 0.0f;",
            "            for (int64_t r = threadIdx.x; r < R; r += kRowBlock) {",
            "                sum += read_pro(r);",
            "            }",
            "            const float mean = block_sum_f32(sum) / static_cast<float>(R);",
            "            float sq = 0.0f;",
            "            for (int64_t r = threadIdx.x; r < R; r += kRowBlock) {",
            "                const float d = read_pro(r) - mean;",
            "                sq += d * d;",
            "            }",
            "            const float rstd = rsqrtf(block_sum_f32(sq) / static_cast<float>(R) + eps);",
        ]
        if save_stats:
            lines += [
                "            if (threadIdx.x == 0) {",
                "                if (out_stat1 != nullptr) out_stat1[m] = mean;",
                "                if (out_stat2 != nullptr) out_stat2[m] = rstd;",
                "            }",
            ]
        lines += [
            "            for (int64_t r = threadIdx.x; r < R; r += kRowBlock) {",
            "                float nv = (read_pro(r) - mean) * rstd;",
        ]
        if has_weight:
            lines.append(
                f"                nv *= Scalar<{w_ctype}>::to_float(Scalar<{w_ctype}>::load(weight_p + r));"
            )
        if has_bias:
            lines.append(
                f"                nv += Scalar<{b_ctype}>::to_float(Scalar<{b_ctype}>::load(bias_p + r));"
            )
        lines += [
            "                write_epi(r, nv);",
            "            }",
        ]
    elif kind == "rms_norm":
        lines += [
            "            float sq = 0.0f;",
            "            for (int64_t r = threadIdx.x; r < R; r += kRowBlock) {",
            "                const float v = read_pro(r);",
            "                sq += v * v;",
            "            }",
            "            const float rstd = rsqrtf(block_sum_f32(sq) / static_cast<float>(R) + eps);",
        ]
        if save_stats:
            lines += [
                "            if (threadIdx.x == 0 && out_stat1 != nullptr) out_stat1[m] = rstd;",
            ]
        lines += [
            "            for (int64_t r = threadIdx.x; r < R; r += kRowBlock) {",
            "                float nv = read_pro(r) * rstd;",
        ]
        if has_weight:
            lines.append(
                f"                nv *= Scalar<{w_ctype}>::to_float(Scalar<{w_ctype}>::load(weight_p + r));"
            )
        lines += [
            "                write_epi(r, nv);",
            "            }",
        ]

    lines += ["        }", "    }", "}", ""]

    # Host launcher
    pro_cast = ", ".join(
        f"reinterpret_cast<const {pro_ctypes[i]}*>(pro_addrs[{i}])" for i in range(num_pro_in)
    )
    epi_cast = ", ".join(
        f"reinterpret_cast<const {epi_ctypes[i]}*>(epi_addrs[{i}])" for i in range(num_epi_in)
    )
    call_args = [
        "M",
        "R",
        "eps",
        "desc",
        "sc",
        f"reinterpret_cast<{out_ctype}*>(out_addr)",
        "reinterpret_cast<float*>(stat1_addr)",
        "reinterpret_cast<float*>(stat2_addr)",
        f"reinterpret_cast<const {w_ctype}*>(weight_addr)",
        f"reinterpret_cast<const {b_ctype}*>(bias_addr)",
    ]
    if pro_cast:
        call_args.append(pro_cast)
    if epi_cast:
        call_args.append(epi_cast)

    lines += [
        f'extern "C" int {func_name}(',
        "    int64_t M, int64_t R, float eps, int k_ndim, int r_ndim,",
        "    const int64_t* k_sizes, const int64_t* r_sizes,",
        "    const int64_t* p_k_strides, const int64_t* p_r_strides,",
        "    const int64_t* e_k_strides, const int64_t* e_r_strides,",
        "    int64_t out_k_stride, int64_t out_r_stride,",
        "    const double* scalars,",
        "    uintptr_t out_addr, uintptr_t stat1_addr, uintptr_t stat2_addr,",
        "    uintptr_t weight_addr, uintptr_t bias_addr,",
        "    const uintptr_t* pro_addrs, const uintptr_t* epi_addrs, void* stream_ptr",
        ") {",
        "    if (M <= 0 || R <= 0) return 0;",
        f"    if (k_ndim < 0 || k_ndim > {MAX_DIMS} || r_ndim < 1 || r_ndim > {MAX_DIMS}) return -1;",
        "    musaStream_t s = static_cast<musaStream_t>(stream_ptr);",
        f"    RowDesc_{func_name} desc{{}};",
        "    desc.k_ndim = k_ndim;",
        "    desc.r_ndim = r_ndim;",
        "    desc.out_k_stride = out_k_stride;",
        "    desc.out_r_stride = out_r_stride;",
        "    for (int d = 0; d < k_ndim; ++d) desc.k_sizes[d] = k_sizes[d];",
        "    for (int d = 0; d < r_ndim; ++d) desc.r_sizes[d] = r_sizes[d];",
        f"    for (int i = 0; i < {num_pro_in}; ++i) {{",
        "        for (int d = 0; d < k_ndim; ++d) desc.p_k_strides[i][d] = p_k_strides[i * k_ndim + d];",
        "        for (int d = 0; d < r_ndim; ++d) desc.p_r_strides[i][d] = p_r_strides[i * r_ndim + d];",
        "    }",
        f"    for (int i = 0; i < {num_epi_in}; ++i) {{",
        "        for (int d = 0; d < k_ndim; ++d) desc.e_k_strides[i][d] = e_k_strides[i * k_ndim + d];",
        "        for (int d = 0; d < r_ndim; ++d) desc.e_r_strides[i][d] = e_r_strides[i * r_ndim + d];",
        "    }",
        f"    RowScalars_{func_name} sc{{}};",
    ]
    for si in range(num_scalars):
        lines.append(f"    sc.v[{si}] = static_cast<float>(scalars[{si}]);")
    lines += [
        "    int grid = static_cast<int>(std::min<int64_t>(M, 65535));",
        f"    row_fused_kernel<<<grid, kRowBlock, 0, s>>>({', '.join(call_args)});",
        "    return musaGetLastError() == musaSuccess ? 0 : -1;",
        "}",
    ]
    return "\n".join(lines) + "\n"


def compile_row_norm_softmax_kernel(
    kind: str,
    pro_in_dcodes: tuple[int, ...],
    pro_ops_ir: list[tuple[str, list[tuple[str, Any]], dict[str, Any]]],
    pro_out_idx: int,
    pro_out2_idx: int,
    has_weight: bool,
    weight_dcode: int,
    has_bias: bool,
    bias_dcode: int,
    epi_in_dcodes: tuple[int, ...],
    epi_ops_ir: list[tuple[str, list[tuple[str, Any]], dict[str, Any]]],
    out_dcode: int,
    save_stats: bool,
    num_scalars: int,
) -> Any:
    cache_key = (
        kind,
        pro_in_dcodes,
        pro_ops_ir,
        pro_out_idx,
        pro_out2_idx,
        has_weight,
        weight_dcode,
        has_bias,
        bias_dcode,
        epi_in_dcodes,
        epi_ops_ir,
        out_dcode,
        save_stats,
        num_scalars,
    )
    argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
    ]
    return compile_mu_so(
        cache_key,
        f"tp_musa_row_{kind}",
        lambda fn_name: _generate_row_norm_softmax_mu_source(
            fn_name,
            kind,
            pro_in_dcodes,
            pro_ops_ir,
            pro_out_idx,
            pro_out2_idx,
            has_weight,
            weight_dcode,
            has_bias,
            bias_dcode,
            epi_in_dcodes,
            epi_ops_ir,
            out_dcode,
            save_stats,
            num_scalars,
        ),
        argtypes,
    )
