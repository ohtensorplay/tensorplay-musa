"""MUSA STAX GEMM & Conv2d Autotuner + Fused `.mu` Template Codegen.

Provides:
1. Persistent disk & in-memory autotune decision cache (`_build._cache_root()/musa_autotune`).
2. Hardware MUSA Event benchmarker (`benchmark_musa_fn`).
3. Tiled `.mu` JIT GEMM templates (`32x32x16`, `64x64x16`, `64x128x16`, `128x64x16`, `128x128x16`)
   with inline arbitrary pointwise epilogue fusion (bias, residual add, activations, casts)
   competing against `muBLAS` (`tp.matmul` / `ops.addmm_activation` + epilogue).
4. Conv2d autotuner competing across:
   - `muDNN` `tp_musa_conv2d_fused_algo` (`NCHW` vs `NHWC`, `algo_id` in `(0, 2, 3)`),
     supporting native fused activation (`relu`, `sigmoid`, `tanh`, `silu`, `elu`,
     `hard_swish`, `leaky_relu`) + bias or identity + `.mu` epilogue,
   - `1x1` conv-as-GEMM lowering (for `1x1`, `stride=1`, `pad=0`, `dilation=1`, `groups=1`),
   - JIT `.mu` tiled implicit-GEMM Conv2d templates with inline arbitrary pointwise epilogue.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import tempfile
import threading
from typing import Any, Callable

import tensorplay as tp

from . import _build
from . import _stax_codegen as _cg

_AUTOTUNE_LOCK = threading.Lock()
_MEMORY_DECISIONS: dict[str, dict[str, Any]] = {}
_LOADED_ARCHES: set[str] = set()

# muDNN Convolution::Algorithm values verified on MTT S4000:
# 0 = IMPLICIT_GEMM, 2 = WINOGRAD_NONFUSED, 3 = GEMM (1 = DIRECT unsupported)
MUDNN_CONV_ALGOS = (0, 2, 3)

# muDNN FusedActivationDesc::Mode values matching ConvKernels.cpp
MUDNN_ACT_MODES: dict[str, int] = {
    "identity": 0,
    "relu": 1,
    "sigmoid": 2,
    "tanh": 3,
    "elu": 4,
    "hard_swish": 5,
    "hardswish": 5,
    "silu": 6,
    "leaky_relu": 7,
}

GEMM_TILE_CONFIGS: tuple[tuple[int, int, int, int, int], ...] = (
    (32, 32, 16, 2, 2),
    (64, 64, 16, 4, 4),
    (64, 128, 16, 4, 8),
    (128, 64, 16, 8, 4),
    (128, 128, 16, 8, 8),
)

CONV_TILE_CONFIGS: tuple[tuple[int, int, int, int, int], ...] = (
    (32, 64, 16, 2, 4),
    (64, 64, 16, 4, 4),
    (64, 128, 16, 4, 8),
)


# ---------------------------------------------------------------------------
# 1. Persistent Autotune Cache & Hardware Benchmarker
# ---------------------------------------------------------------------------


def _cache_file_path() -> str:
    arch = _build._arch() or "default"
    d = os.path.join(_build._cache_root(), "musa_autotune")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{arch}.json")


def _ensure_loaded_locked() -> None:
    arch = _build._arch() or "default"
    if arch in _LOADED_ARCHES:
        return
    _LOADED_ARCHES.add(arch)
    path = _cache_file_path()
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                _MEMORY_DECISIONS.update(data)
        except Exception:
            pass


def get_cached_decision(key_obj: Any) -> dict[str, Any] | None:
    key = hashlib.sha256(repr(key_obj).encode()).hexdigest()[:24]
    with _AUTOTUNE_LOCK:
        _ensure_loaded_locked()
        return _MEMORY_DECISIONS.get(key)


def set_cached_decision(key_obj: Any, decision: dict[str, Any]) -> None:
    key = hashlib.sha256(repr(key_obj).encode()).hexdigest()[:24]
    with _AUTOTUNE_LOCK:
        _ensure_loaded_locked()
        _MEMORY_DECISIONS[key] = decision
        path = _cache_file_path()
        d = os.path.dirname(path)
        try:
            fd, tmp = tempfile.mkstemp(prefix=".tune_", suffix=".json", dir=d)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(_MEMORY_DECISIONS, fh, indent=2, sort_keys=True)
            os.replace(tmp, path)
        except Exception:
            pass


def benchmark_musa_fn(
    fn: Callable[[], Any],
    *,
    warmup: int = 2,
    iters: int = 5,
    dev_idx: int = 0,
) -> float:
    """Measure median GPU execution time in milliseconds using MUSA Events."""
    stream = tp.musa.current_stream(dev_idx)
    for _ in range(warmup):
        fn()
    stream.synchronize()

    times: list[float] = []
    for _ in range(iters):
        start = tp.musa.Event(enable_timing=True)
        end = tp.musa.Event(enable_timing=True)
        start.record(stream)
        fn()
        end.record(stream)
        end.synchronize()
        times.append(float(start.elapsed_time(end)))
    times.sort()
    return times[len(times) // 2]


def _extra_strides_2d(t: tp.Tensor, M: int, N: int) -> tuple[int, int]:
    """Return (stride_m, stride_n) for an extra epilogue tensor broadcastable to (M, N)."""
    shape = tuple(t.shape)
    if len(shape) == 0:
        return (0, 0)
    if len(shape) == 1:
        if shape[0] == 1:
            return (0, 0)
        if shape[0] == N:
            return (0, int(t.stride(0)))
        if shape[0] == M:
            return (int(t.stride(0)), 0)
    if len(shape) == 2:
        sm = 0 if shape[0] == 1 else int(t.stride(0))
        sn = 0 if shape[1] == 1 else int(t.stride(1))
        return (sm, sn)
    raise ValueError(f"Incompatible 2D epilogue tensor shape {shape} for ({M}, {N})")


def _extra_strides_4d_nchw(
    t: tp.Tensor, N: int, C: int, H: int, W: int
) -> tuple[int, int, int, int]:
    """Return (sn, sc, sh, sw) for an extra epilogue tensor broadcastable to (N, C, H, W)."""
    shape = tuple(t.shape)
    if len(shape) == 0:
        return (0, 0, 0, 0)
    if len(shape) == 1:
        if shape[0] == 1:
            return (0, 0, 0, 0)
        if shape[0] == C:
            return (0, int(t.stride(0)), 0, 0)
        if shape[0] == W:
            return (0, 0, 0, int(t.stride(0)))
    if len(shape) == 4:
        return (
            0 if shape[0] == 1 else int(t.stride(0)),
            0 if shape[1] == 1 else int(t.stride(1)),
            0 if shape[2] == 1 else int(t.stride(2)),
            0 if shape[3] == 1 else int(t.stride(3)),
        )
    # Right-aligned broadcast for 2D/3D
    pad = 4 - len(shape)
    padded = (1,) * pad + shape
    strides = (0,) * pad + tuple(int(s) for s in t.stride())
    targets = (N, C, H, W)
    out = []
    for d, st, td in zip(padded, strides, targets):
        if d == 1:
            out.append(0)
        elif d == td:
            out.append(st)
        else:
            raise ValueError(f"Incompatible 4D epilogue tensor shape {shape} for {targets}")
    return (out[0], out[1], out[2], out[3])


# ---------------------------------------------------------------------------
# 2. Tiled `.mu` GEMM + Inline Arbitrary Epilogue Codegen
# ---------------------------------------------------------------------------


def _generate_gemm_epilogue_mu_source(
    func_name: str,
    a_dcode: int,
    b_dcode: int,
    out_dcode: int,
    extra_dcodes: tuple[int, ...],
    num_scalars: int,
    ops_ir: list[tuple[str, list[tuple[str, Any]], dict[str, Any]]],
    out_tmp_idx: int,
    trans_a: bool,
    trans_b: bool,
    tile: tuple[int, int, int, int, int],
) -> str:
    BM, BN, BK, TM, TN = tile
    assert BM % TM == 0 and BN % TN == 0
    threads_y = BM // TM
    threads_x = BN // TN
    num_threads = threads_y * threads_x

    use_double = (6 in (a_dcode, b_dcode, out_dcode)) or (6 in extra_dcodes)
    T = "double" if use_double else "float"
    a_ct = _cg.CODE_TO_CTYPE[a_dcode]
    b_ct = _cg.CODE_TO_CTYPE[b_dcode]
    out_ct = _cg.CODE_TO_CTYPE[out_dcode]
    extra_cts = [_cg.CODE_TO_CTYPE[c] for c in extra_dcodes]

    lines = [
        "#include <algorithm>",
        "#include <cmath>",
        "#include <cstdint>",
        '#include "device.h"',
        "using namespace tpm;",
        "",
        f"__global__ void {func_name}_kernel(",
        "    int64_t M, int64_t N, int64_t K,",
        "    int64_t a_s0, int64_t a_s1,",
        "    int64_t b_s0, int64_t b_s1,",
        "    int64_t out_s0, int64_t out_s1,",
        f"    const {a_ct}* __restrict__ A,",
        f"    const {b_ct}* __restrict__ B,",
        f"    {out_ct}* __restrict__ Out",
    ]
    for i, ct in enumerate(extra_cts):
        lines.append(f"    , const {ct}* __restrict__ E{i}, int64_t e{i}_s0, int64_t e{i}_s1")
    for s in range(num_scalars):
        lines.append(f"    , {T} sc_{s}")
    lines.extend([
        ") {",
        f"    __shared__ {T} As[{BM}][{BK + 1}];",
        f"    __shared__ {T} Bs[{BK}][{BN + 1}];",
        "",
        "    const int tx = threadIdx.x;",
        "    const int ty = threadIdx.y;",
        f"    const int tid = ty * {threads_x} + tx;",
        f"    const int64_t row_base = static_cast<int64_t>(blockIdx.y) * {BM};",
        f"    const int64_t col_base = static_cast<int64_t>(blockIdx.x) * {BN};",
        "",
        f"    {T} acc[{TM}][{TN}];",
        f"    for (int tm = 0; tm < {TM}; ++tm)",
        f"        for (int tn = 0; tn < {TN}; ++tn)",
        f"            acc[tm][tn] = static_cast<{T}>(0);",
        "",
        f"    for (int64_t k0 = 0; k0 < K; k0 += {BK}) {{",
        f"        for (int idx = tid; idx < {BM * BK}; idx += {num_threads}) {{",
        f"            const int r = idx / {BK};",
        f"            const int c = idx % {BK};",
        "            const int64_t gm = row_base + r;",
        "            const int64_t gk = k0 + c;",
        f"            {T} val = static_cast<{T}>(0);",
        "            if (gm < M && gk < K) {",
    ])
    if trans_a:
        lines.append(f"                val = static_cast<{T}>(Scalar<{a_ct}>::to_float(Scalar<{a_ct}>::load(A + gk * a_s0 + gm * a_s1)));")
    else:
        lines.append(f"                val = static_cast<{T}>(Scalar<{a_ct}>::to_float(Scalar<{a_ct}>::load(A + gm * a_s0 + gk * a_s1)));")
    lines.extend([
        "            }",
        "            As[r][c] = val;",
        "        }",
        f"        for (int idx = tid; idx < {BK * BN}; idx += {num_threads}) {{",
        f"            const int r = idx / {BN};",
        f"            const int c = idx % {BN};",
        "            const int64_t gk = k0 + r;",
        "            const int64_t gn = col_base + c;",
        f"            {T} val = static_cast<{T}>(0);",
        "            if (gk < K && gn < N) {",
    ])
    if trans_b:
        lines.append(f"                val = static_cast<{T}>(Scalar<{b_ct}>::to_float(Scalar<{b_ct}>::load(B + gn * b_s0 + gk * b_s1)));")
    else:
        lines.append(f"                val = static_cast<{T}>(Scalar<{b_ct}>::to_float(Scalar<{b_ct}>::load(B + gk * b_s0 + gn * b_s1)));")
    lines.extend([
        "            }",
        "            Bs[r][c] = val;",
        "        }",
        "        __syncthreads();",
        "",
        f"        for (int k = 0; k < {BK}; ++k) {{",
        f"            {T} a_reg[{TM}];",
        f"            {T} b_reg[{TN}];",
        f"            for (int tm = 0; tm < {TM}; ++tm)",
        f"                a_reg[tm] = As[ty * {TM} + tm][k];",
        f"            for (int tn = 0; tn < {TN}; ++tn)",
        f"                b_reg[tn] = Bs[k][tx * {TN} + tn];",
        f"            for (int tm = 0; tm < {TM}; ++tm)",
        f"                for (int tn = 0; tn < {TN}; ++tn)",
        "                    acc[tm][tn] += a_reg[tm] * b_reg[tn];",
        "        }",
        "        __syncthreads();",
        "    }",
        "",
        f"    for (int tm = 0; tm < {TM}; ++tm) {{",
        f"        const int64_t gm = row_base + ty * {TM} + tm;",
        "        if (gm >= M) continue;",
        f"        for (int tn = 0; tn < {TN}; ++tn) {{",
        f"            const int64_t gn = col_base + tx * {TN} + tn;",
        "            if (gn >= N) continue;",
        f"            const {T} in_0 = acc[tm][tn];",
    ])
    for i, ct in enumerate(extra_cts):
        lines.append(
            f"            const {T} in_{i + 1} = static_cast<{T}>(Scalar<{ct}>::to_float(Scalar<{ct}>::load(E{i} + gm * e{i}_s0 + gn * e{i}_s1)));"
        )
    if ops_ir:
        eval_lines = _cg._emit_eval_body(ops_ir, use_double=use_double)
        for ln in eval_lines:
            lines.append("        " + ln)
        out_expr = f"t_{out_tmp_idx}"
    else:
        out_expr = "in_0"
    store_stmt = (
        f"            Scalar<double>::store(Out + gm * out_s0 + gn * out_s1, static_cast<double>({out_expr}));"
        if out_dcode == 6
        else f"            Scalar<{out_ct}>::store(Out + gm * out_s0 + gn * out_s1, Scalar<{out_ct}>::from(static_cast<float>({out_expr})));"
    )
    lines.extend([
        store_stmt,
        "        }",
        "    }",
        "}",
        "",
        f'extern "C" int {func_name}(',
        "    int64_t M, int64_t N, int64_t K,",
        "    int64_t a_s0, int64_t a_s1,",
        "    int64_t b_s0, int64_t b_s1,",
        "    int64_t out_s0, int64_t out_s1,",
        "    const void* A, const void* B, void* Out",
    ])
    for i in range(len(extra_cts)):
        lines.append(f"    , const void* E{i}, int64_t e{i}_s0, int64_t e{i}_s1")
    for s in range(num_scalars):
        lines.append(f"    , {T} sc_{s}")
    lines.extend([
        "    , void* stream_ptr",
        ") {",
        "    if (M <= 0 || N <= 0) return 0;",
        f"    dim3 block({threads_x}, {threads_y}, 1);",
        f"    dim3 grid(static_cast<unsigned>((N + {BN - 1}) / {BN}), static_cast<unsigned>((M + {BM - 1}) / {BM}), 1);",
        "    musaStream_t stream = static_cast<musaStream_t>(stream_ptr);",
        f"    {func_name}_kernel<<<grid, block, 0, stream>>>(",
        "        M, N, K, a_s0, a_s1, b_s0, b_s1, out_s0, out_s1,",
        f"        static_cast<const {a_ct}*>(A), static_cast<const {b_ct}*>(B), static_cast<{out_ct}*>(Out)",
    ])
    for i, ct in enumerate(extra_cts):
        lines.append(f"        , static_cast<const {ct}*>(E{i}), e{i}_s0, e{i}_s1")
    for s in range(num_scalars):
        lines.append(f"        , sc_{s}")
    lines.extend([
        "    );",
        "    return static_cast<int>(musaGetLastError());",
        "}",
    ])
    return "\n".join(lines)


def compile_gemm_epilogue_kernel(
    a_dcode: int,
    b_dcode: int,
    out_dcode: int,
    extra_dcodes: tuple[int, ...],
    num_scalars: int,
    ops_ir: list[tuple[str, list[tuple[str, Any]], dict[str, Any]]],
    out_tmp_idx: int,
    trans_a: bool,
    trans_b: bool,
    tile: tuple[int, int, int, int, int],
) -> Any:
    use_double = (6 in (a_dcode, b_dcode, out_dcode)) or (6 in extra_dcodes)
    scalar_ct = ctypes.c_double if use_double else ctypes.c_float
    argtypes: list[Any] = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64,
        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
    ]
    for _ in extra_dcodes:
        argtypes.extend([ctypes.c_size_t, ctypes.c_int64, ctypes.c_int64])
    for _ in range(num_scalars):
        argtypes.append(scalar_ct)
    argtypes.append(ctypes.c_size_t)

    cache_key = (
        "gemm_epi_v1",
        a_dcode,
        b_dcode,
        out_dcode,
        extra_dcodes,
        num_scalars,
        tuple((op, tuple(args), tuple(sorted(meta.items()))) for op, args, meta in ops_ir),
        out_tmp_idx,
        trans_a,
        trans_b,
        tile,
    )
    return _cg.compile_mu_so(
        cache_key,
        "tp_gemm_epi",
        lambda fn: _generate_gemm_epilogue_mu_source(
            fn,
            a_dcode,
            b_dcode,
            out_dcode,
            extra_dcodes,
            num_scalars,
            ops_ir,
            out_tmp_idx,
            trans_a,
            trans_b,
            tile,
        ),
        argtypes,
    )


def _launch_gemm_epilogue(
    fn: Any,
    a: tp.Tensor,
    b: tp.Tensor,
    out: tp.Tensor,
    extra_tensors: list[tp.Tensor],
    scalars: list[float],
    M: int,
    N: int,
    K: int,
    trans_a: bool,
    trans_b: bool,
) -> None:
    a_s0, a_s1 = int(a.stride(0)), int(a.stride(1))
    b_s0, b_s1 = int(b.stride(0)), int(b.stride(1))
    out_s0, out_s1 = int(out.stride(0)), int(out.stride(1))
    args: list[Any] = [
        M, N, K,
        a_s0, a_s1,
        b_s0, b_s1,
        out_s0, out_s1,
        int(a.data_ptr()), int(b.data_ptr()), int(out.data_ptr()),
    ]
    for t in extra_tensors:
        sm, sn = _extra_strides_2d(t, M, N)
        args.extend([int(t.data_ptr()), sm, sn])
    for s in scalars:
        args.append(float(s))
    dev_idx = a.device.index or 0
    stream = int(tp.musa.current_stream(dev_idx).musa_stream)
    args.append(stream)
    rc = fn(*args)
    if rc != 0:
        raise RuntimeError(f"MUSA fused GEMM kernel failed with error {rc}")


def run_autotuned_gemm_epilogue(
    a: tp.Tensor,
    b: tp.Tensor,
    *,
    trans_a: bool,
    trans_b: bool,
    out_dtype: Any,
    extra_tensors: list[tp.Tensor],
    scalars: list[float],
    ops_ir: list[tuple[str, list[tuple[str, Any]], dict[str, Any]]],
    out_tmp_idx: int,
    epilogue_fallback_fn: Callable[[tp.Tensor, list[tp.Tensor], list[float]], tp.Tensor] | None = None,
    cublas_simple_act: str | None = None,
    bias_1d: tp.Tensor | None = None,
    autotune: bool = False,
) -> tp.Tensor:
    """Execute GEMM + arbitrary epilogue using the best backend/tile config."""
    M = int(a.shape[1] if trans_a else a.shape[0])
    K = int(a.shape[0] if trans_a else a.shape[1])
    N = int(b.shape[0] if trans_b else b.shape[1])

    a_dcode = _cg.DTYPE_TO_CODE[a.dtype]
    b_dcode = _cg.DTYPE_TO_CODE[b.dtype]
    out_dcode = _cg.DTYPE_TO_CODE[out_dtype]
    extra_dcodes = tuple(_cg.DTYPE_TO_CODE[t.dtype] for t in extra_tensors)
    epi_sig = hashlib.sha256(
        repr((ops_ir, out_tmp_idx, extra_dcodes, len(scalars))).encode()
    ).hexdigest()[:12]

    tune_key = ("gemm_v1", M, N, K, a_dcode, b_dcode, out_dcode, trans_a, trans_b, epi_sig)
    decision = get_cached_decision(tune_key)

    def _run_cublas() -> tp.Tensor:
        if cublas_simple_act in ("none", "relu", "gelu") and bias_1d is not None and not trans_a and not trans_b and a.dtype == b.dtype == out_dtype:
            from . import ops as _ops
            return _ops.addmm_activation(bias_1d, a, b, activation=cublas_simple_act)
        a2 = a.t() if trans_a else a
        b2 = b.t() if trans_b else b
        gemm_out = tp.matmul(a2, b2)
        if epilogue_fallback_fn is None:
            return gemm_out
        return epilogue_fallback_fn(gemm_out, extra_tensors, scalars)

    def _run_tile(tile: tuple[int, int, int, int, int]) -> tp.Tensor:
        fn = compile_gemm_epilogue_kernel(
            a_dcode, b_dcode, out_dcode, extra_dcodes,
            len(scalars), ops_ir, out_tmp_idx, trans_a, trans_b, tile,
        )
        out = tp.empty((M, N), dtype=out_dtype, device=a.device)
        _launch_gemm_epilogue(fn, a, b, out, extra_tensors, scalars, M, N, K, trans_a, trans_b)
        return out

    if decision is None and autotune:
        candidates: list[tuple[dict[str, Any], Callable[[], tp.Tensor]]] = []
        if epilogue_fallback_fn is not None or not ops_ir or cublas_simple_act is not None:
            candidates.append(({"backend": "cublas"}, _run_cublas))
        for tile in GEMM_TILE_CONFIGS:
            candidates.append(({"backend": "jit_tile", "tile": list(tile)}, lambda t=tile: _run_tile(t)))

        dev_idx = a.device.index or 0
        best_ms = float("inf")
        best_dec: dict[str, Any] = {"backend": "cublas"}
        for dec, fn in candidates:
            try:
                ms = benchmark_musa_fn(fn, dev_idx=dev_idx)
                if ms < best_ms:
                    best_ms = ms
                    best_dec = dec
            except Exception:
                continue
        decision = best_dec
        set_cached_decision(tune_key, decision)

    if decision is not None:
        if decision.get("backend") == "jit_tile":
            tile_t = tuple(int(x) for x in decision["tile"])
            return _run_tile(tile_t)  # type: ignore[arg-type]
        return _run_cublas()

    # Non-autotuned fast path:
    # Use muBLAS for large GEMMs or when cublas_simple_act applies;
    # for small/medium GEMMs with complex epilogues, fused tile_64x64x16 avoids extra global memory traffic.
    if cublas_simple_act is not None or (M * N * K >= 128 * 128 * 128 and epilogue_fallback_fn is not None):
        return _run_cublas()
    if ops_ir:
        return _run_tile((64, 64, 16, 4, 4))
    return _run_cublas()


# ---------------------------------------------------------------------------
# 3. Tiled `.mu` Implicit-GEMM Conv2d + Inline Arbitrary Epilogue Codegen
# ---------------------------------------------------------------------------


def _generate_conv2d_epilogue_mu_source(
    func_name: str,
    x_dcode: int,
    w_dcode: int,
    out_dcode: int,
    extra_dcodes: tuple[int, ...],
    num_scalars: int,
    ops_ir: list[tuple[str, list[tuple[str, Any]], dict[str, Any]]],
    out_tmp_idx: int,
    tile: tuple[int, int, int, int, int],
) -> str:
    BM, BN, BK, TM, TN = tile
    assert BM % TM == 0 and BN % TN == 0
    threads_y = BM // TM
    threads_x = BN // TN
    num_threads = threads_y * threads_x

    use_double = (6 in (x_dcode, w_dcode, out_dcode)) or (6 in extra_dcodes)
    T = "double" if use_double else "float"
    x_ct = _cg.CODE_TO_CTYPE[x_dcode]
    w_ct = _cg.CODE_TO_CTYPE[w_dcode]
    out_ct = _cg.CODE_TO_CTYPE[out_dcode]
    extra_cts = [_cg.CODE_TO_CTYPE[c] for c in extra_dcodes]

    lines = [
        "#include <algorithm>",
        "#include <cmath>",
        "#include <cstdint>",
        '#include "device.h"',
        "using namespace tpm;",
        "",
        f"__global__ void {func_name}_kernel(",
        "    int64_t N, int64_t C_in, int64_t H_in, int64_t W_in,",
        "    int64_t C_out, int64_t H_out, int64_t W_out,",
        "    int64_t kH, int64_t kW, int64_t sh, int64_t sw, int64_t ph, int64_t pw, int64_t dh, int64_t dw,",
        "    int64_t M, int64_t K,",
        f"    const {x_ct}* __restrict__ X,",
        f"    const {w_ct}* __restrict__ W,",
        f"    {out_ct}* __restrict__ Out",
    ]
    for i, ct in enumerate(extra_cts):
        lines.append(
            f"    , const {ct}* __restrict__ E{i}, int64_t e{i}_sn, int64_t e{i}_sc, int64_t e{i}_sh, int64_t e{i}_sw"
        )
    for s in range(num_scalars):
        lines.append(f"    , {T} sc_{s}")
    lines.extend([
        ") {",
        f"    __shared__ {T} As[{BM}][{BK + 1}];",
        f"    __shared__ {T} Bs[{BK}][{BN + 1}];",
        "",
        "    const int tx = threadIdx.x;",
        "    const int ty = threadIdx.y;",
        f"    const int tid = ty * {threads_x} + tx;",
        f"    const int64_t row_base = static_cast<int64_t>(blockIdx.y) * {BM};",
        f"    const int64_t col_base = static_cast<int64_t>(blockIdx.x) * {BN};",
        "    const int64_t hw_out = H_out * W_out;",
        "    const int64_t kh_kw = kH * kW;",
        "",
        f"    {T} acc[{TM}][{TN}];",
        f"    for (int tm = 0; tm < {TM}; ++tm)",
        f"        for (int tn = 0; tn < {TN}; ++tn)",
        f"            acc[tm][tn] = static_cast<{T}>(0);",
        "",
        f"    for (int64_t k0 = 0; k0 < K; k0 += {BK}) {{",
        f"        for (int idx = tid; idx < {BM * BK}; idx += {num_threads}) {{",
        f"            const int r = idx / {BK};",
        f"            const int c = idx % {BK};",
        "            const int64_t gm = row_base + r;",
        "            const int64_t gk = k0 + c;",
        f"            {T} val = static_cast<{T}>(0);",
        "            if (gm < M && gk < K) {",
        "                const int64_t n = gm / hw_out;",
        "                const int64_t hw_rem = gm % hw_out;",
        "                const int64_t oh = hw_rem / W_out;",
        "                const int64_t ow = hw_rem % W_out;",
        "                const int64_t ic = gk / kh_kw;",
        "                const int64_t kr_rem = gk % kh_kw;",
        "                const int64_t kr = kr_rem / kW;",
        "                const int64_t kc = kr_rem % kW;",
        "                const int64_t ih = oh * sh - ph + kr * dh;",
        "                const int64_t iw = ow * sw - pw + kc * dw;",
        "                if (ih >= 0 && ih < H_in && iw >= 0 && iw < W_in) {",
        "                    const int64_t x_off = ((n * C_in + ic) * H_in + ih) * W_in + iw;",
        f"                    val = static_cast<{T}>(Scalar<{x_ct}>::to_float(Scalar<{x_ct}>::load(X + x_off)));",
        "                }",
        "            }",
        "            As[r][c] = val;",
        "        }",
        f"        for (int idx = tid; idx < {BK * BN}; idx += {num_threads}) {{",
        f"            const int r = idx / {BN};",
        f"            const int c = idx % {BN};",
        "            const int64_t gk = k0 + r;",
        "            const int64_t oc = col_base + c;",
        f"            {T} val = static_cast<{T}>(0);",
        "            if (gk < K && oc < C_out) {",
        f"                val = static_cast<{T}>(Scalar<{w_ct}>::to_float(Scalar<{w_ct}>::load(W + oc * K + gk)));",
        "            }",
        "            Bs[r][c] = val;",
        "        }",
        "        __syncthreads();",
        "",
        f"        for (int k = 0; k < {BK}; ++k) {{",
        f"            {T} a_reg[{TM}];",
        f"            {T} b_reg[{TN}];",
        f"            for (int tm = 0; tm < {TM}; ++tm)",
        f"                a_reg[tm] = As[ty * {TM} + tm][k];",
        f"            for (int tn = 0; tn < {TN}; ++tn)",
        f"                b_reg[tn] = Bs[k][tx * {TN} + tn];",
        f"            for (int tm = 0; tm < {TM}; ++tm)",
        f"                for (int tn = 0; tn < {TN}; ++tn)",
        "                    acc[tm][tn] += a_reg[tm] * b_reg[tn];",
        "        }",
        "        __syncthreads();",
        "    }",
        "",
        f"    for (int tm = 0; tm < {TM}; ++tm) {{",
        f"        const int64_t gm = row_base + ty * {TM} + tm;",
        "        if (gm >= M) continue;",
        "        const int64_t n = gm / hw_out;",
        "        const int64_t hw_rem = gm % hw_out;",
        "        const int64_t oh = hw_rem / W_out;",
        "        const int64_t ow = hw_rem % W_out;",
        f"        for (int tn = 0; tn < {TN}; ++tn) {{",
        f"            const int64_t oc = col_base + tx * {TN} + tn;",
        "            if (oc >= C_out) continue;",
        f"            const {T} in_0 = acc[tm][tn];",
    ])
    for i, ct in enumerate(extra_cts):
        lines.append(
            f"            const {T} in_{i + 1} = static_cast<{T}>(Scalar<{ct}>::to_float(Scalar<{ct}>::load(E{i} + n * e{i}_sn + oc * e{i}_sc + oh * e{i}_sh + ow * e{i}_sw)));"
        )
    if ops_ir:
        eval_lines = _cg._emit_eval_body(ops_ir, use_double=use_double)
        for ln in eval_lines:
            lines.append("        " + ln)
        out_expr = f"t_{out_tmp_idx}"
    else:
        out_expr = "in_0"
    store_stmt = (
        f"            Scalar<double>::store(Out + out_off, static_cast<double>({out_expr}));"
        if out_dcode == 6
        else f"            Scalar<{out_ct}>::store(Out + out_off, Scalar<{out_ct}>::from(static_cast<float>({out_expr})));"
    )
    lines.extend([
        "            const int64_t out_off = ((n * C_out + oc) * H_out + oh) * W_out + ow;",
        store_stmt,
        "        }",
        "    }",
        "}",
        "",
        f'extern "C" int {func_name}(',
        "    int64_t N, int64_t C_in, int64_t H_in, int64_t W_in,",
        "    int64_t C_out, int64_t H_out, int64_t W_out,",
        "    int64_t kH, int64_t kW, int64_t sh, int64_t sw, int64_t ph, int64_t pw, int64_t dh, int64_t dw,",
        "    const void* X, const void* W, void* Out",
    ])
    for i in range(len(extra_cts)):
        lines.append(
            f"    , const void* E{i}, int64_t e{i}_sn, int64_t e{i}_sc, int64_t e{i}_sh, int64_t e{i}_sw"
        )
    for s in range(num_scalars):
        lines.append(f"    , {T} sc_{s}")
    lines.extend([
        "    , void* stream_ptr",
        ") {",
        "    const int64_t M = N * H_out * W_out;",
        "    const int64_t K = C_in * kH * kW;",
        "    if (M <= 0 || C_out <= 0) return 0;",
        f"    dim3 block({threads_x}, {threads_y}, 1);",
        f"    dim3 grid(static_cast<unsigned>((C_out + {BN - 1}) / {BN}), static_cast<unsigned>((M + {BM - 1}) / {BM}), 1);",
        "    musaStream_t stream = static_cast<musaStream_t>(stream_ptr);",
        f"    {func_name}_kernel<<<grid, block, 0, stream>>>(",
        "        N, C_in, H_in, W_in, C_out, H_out, W_out,",
        "        kH, kW, sh, sw, ph, pw, dh, dw, M, K,",
        f"        static_cast<const {x_ct}*>(X), static_cast<const {w_ct}*>(W), static_cast<{out_ct}*>(Out)",
    ])
    for i, ct in enumerate(extra_cts):
        lines.append(f"        , static_cast<const {ct}*>(E{i}), e{i}_sn, e{i}_sc, e{i}_sh, e{i}_sw")
    for s in range(num_scalars):
        lines.append(f"        , sc_{s}")
    lines.extend([
        "    );",
        "    return static_cast<int>(musaGetLastError());",
        "}",
    ])
    return "\n".join(lines)


def compile_conv2d_epilogue_kernel(
    x_dcode: int,
    w_dcode: int,
    out_dcode: int,
    extra_dcodes: tuple[int, ...],
    num_scalars: int,
    ops_ir: list[tuple[str, list[tuple[str, Any]], dict[str, Any]]],
    out_tmp_idx: int,
    tile: tuple[int, int, int, int, int],
) -> Any:
    use_double = (6 in (x_dcode, w_dcode, out_dcode)) or (6 in extra_dcodes)
    scalar_ct = ctypes.c_double if use_double else ctypes.c_float
    argtypes: list[Any] = [ctypes.c_int64] * 15 + [ctypes.c_size_t] * 3
    for _ in extra_dcodes:
        argtypes.extend([ctypes.c_size_t, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64])
    for _ in range(num_scalars):
        argtypes.append(scalar_ct)
    argtypes.append(ctypes.c_size_t)

    cache_key = (
        "conv2d_epi_v1",
        x_dcode,
        w_dcode,
        out_dcode,
        extra_dcodes,
        num_scalars,
        tuple((op, tuple(args), tuple(sorted(meta.items()))) for op, args, meta in ops_ir),
        out_tmp_idx,
        tile,
    )
    return _cg.compile_mu_so(
        cache_key,
        "tp_conv_epi",
        lambda fn: _generate_conv2d_epilogue_mu_source(
            fn,
            x_dcode,
            w_dcode,
            out_dcode,
            extra_dcodes,
            num_scalars,
            ops_ir,
            out_tmp_idx,
            tile,
        ),
        argtypes,
    )


def _run_mudnn_conv2d_algo(
    x: tp.Tensor,
    w: tp.Tensor,
    bias: tp.Tensor | None,
    add_tensor: tp.Tensor | None,
    stride: tuple[int, int],
    padding: tuple[int, int],
    dilation: tuple[int, int],
    groups: int,
    *,
    is_nhwc: int,
    algo_id: int,
    act_mode: int,
    alpha: float = 0.0,
) -> tp.Tensor:
    from . import _lib

    lib = _lib()
    N, C_in, H_in, W_in = (int(v) for v in x.shape)
    C_out, _, kH, kW = (int(v) for v in w.shape)
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    H_out = (H_in + 2 * ph - dh * (kH - 1) - 1) // sh + 1
    W_out = (W_in + 2 * pw - dw * (kW - 1) - 1) // sw + 1

    x_in = x.contiguous()
    w_in = w.contiguous()
    if is_nhwc:
        # Convert NCHW -> NHWC by permute+contiguous; output is NHWC then permute back
        x_nhwc = x_in.permute(0, 2, 3, 1).contiguous()
        w_nhwc = w_in.permute(0, 2, 3, 1).contiguous()
        out_nhwc = tp.empty((N, H_out, W_out, C_out), dtype=x.dtype, device=x.device)
        add_nhwc = add_tensor.contiguous().permute(0, 2, 3, 1).contiguous() if add_tensor is not None else None
        x_ptr = int(x_nhwc.data_ptr())
        w_ptr = int(w_nhwc.data_ptr())
        out_ptr = int(out_nhwc.data_ptr())
        add_ptr = int(add_nhwc.data_ptr()) if add_nhwc is not None else 0
    else:
        out_nchw = tp.empty((N, C_out, H_out, W_out), dtype=x.dtype, device=x.device)
        add_nchw = add_tensor.contiguous() if add_tensor is not None else None
        x_ptr = int(x_in.data_ptr())
        w_ptr = int(w_in.data_ptr())
        out_ptr = int(out_nchw.data_ptr())
        add_ptr = int(add_nchw.data_ptr()) if add_nchw is not None else 0

    bias_c = bias.contiguous() if bias is not None else None
    bias_ptr = int(bias_c.data_ptr()) if bias_c is not None else 0
    dev_idx = x.device.index or 0
    stream_ptr = int(tp.musa.current_stream(dev_idx).musa_stream)
    dcode = _cg.DTYPE_TO_CODE[x.dtype]

    rc = lib.tp_musa_conv2d_fused_algo(
        dev_idx,
        dcode,
        is_nhwc,
        algo_id,
        act_mode,
        float(alpha),
        N, C_in, H_in, W_in, C_out, kH, kW, H_out, W_out,
        sh, sw, ph, pw, dh, dw, groups,
        x_ptr, w_ptr, bias_ptr, add_ptr, out_ptr, stream_ptr,
    )
    if rc != 0:
        raise RuntimeError(f"tp_musa_conv2d_fused_algo failed (rc={rc}, nhwc={is_nhwc}, algo={algo_id}, act={act_mode})")
    if is_nhwc:
        return out_nhwc.permute(0, 3, 1, 2).contiguous()
    return out_nchw


def run_autotuned_conv2d_epilogue(
    x: tp.Tensor,
    w: tp.Tensor,
    bias: tp.Tensor | None,
    stride: tuple[int, int],
    padding: tuple[int, int],
    dilation: tuple[int, int],
    groups: int,
    *,
    out_dtype: Any,
    extra_tensors: list[tp.Tensor],
    scalars: list[float],
    ops_ir: list[tuple[str, list[tuple[str, Any]], dict[str, Any]]],
    out_tmp_idx: int,
    epilogue_fallback_fn: Callable[[tp.Tensor, list[tp.Tensor], list[float]], tp.Tensor] | None = None,
    mudnn_act_name: str | None = None,
    mudnn_act_alpha: float = 0.0,
    autotune: bool = False,
) -> tp.Tensor:
    """Execute Conv2d (+ optional bias + arbitrary epilogue) using the best backend/algo/tile."""
    N, C_in, H_in, W_in = (int(v) for v in x.shape)
    C_out, _, kH, kW = (int(v) for v in w.shape)
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    H_out = (H_in + 2 * ph - dh * (kH - 1) - 1) // sh + 1
    W_out = (W_in + 2 * pw - dw * (kW - 1) - 1) // sw + 1

    x_dcode = _cg.DTYPE_TO_CODE[x.dtype]
    w_dcode = _cg.DTYPE_TO_CODE[w.dtype]
    out_dcode = _cg.DTYPE_TO_CODE[out_dtype]
    extra_dcodes = tuple(_cg.DTYPE_TO_CODE[t.dtype] for t in extra_tensors)
    epi_sig = hashlib.sha256(
        repr((ops_ir, out_tmp_idx, extra_dcodes, len(scalars), mudnn_act_name)).encode()
    ).hexdigest()[:12]

    tune_key = (
        "conv2d_v1",
        N, C_in, H_in, W_in, C_out, kH, kW, sh, sw, ph, pw, dh, dw, groups,
        x_dcode, w_dcode, out_dcode, bias is not None, epi_sig,
    )
    decision = get_cached_decision(tune_key)

    can_mudnn_direct_act = (
        mudnn_act_name is not None
        and mudnn_act_name in MUDNN_ACT_MODES
        and groups == 1
        and x.dtype == w.dtype == out_dtype
        and x_dcode in (0, 1, 2)
    )
    can_mudnn_base = (x.dtype == w.dtype) and (x_dcode in (0, 1, 2))
    can_1x1_gemm = (kH == 1 and kW == 1 and sh == 1 and sw == 1 and ph == 0 and pw == 0 and dh == 1 and dw == 1 and groups == 1)
    can_jit_conv = (groups == 1 and len(ops_ir) > 0)

    def _run_mudnn(is_nhwc: int, algo_id: int) -> tp.Tensor:
        if can_mudnn_direct_act:
            act_mode = MUDNN_ACT_MODES[mudnn_act_name]  # type: ignore[index]
            return _run_mudnn_conv2d_algo(
                x, w, bias, None, stride, padding, dilation, groups,
                is_nhwc=is_nhwc, algo_id=algo_id, act_mode=act_mode, alpha=mudnn_act_alpha,
            )
        # Run muDNN conv (identity, optional bias if no custom bias handling in extra_tensors)
        conv_out = _run_mudnn_conv2d_algo(
            x, w, None, None, stride, padding, dilation, groups,
            is_nhwc=is_nhwc, algo_id=algo_id, act_mode=0, alpha=0.0,
        )
        if epilogue_fallback_fn is None:
            if bias is not None:
                return conv_out + bias.view(1, C_out, 1, 1)
            return conv_out
        return epilogue_fallback_fn(conv_out, extra_tensors, scalars)

    def _run_1x1_gemm() -> tp.Tensor:
        # NCHW (N, C_in, H, W) -> (N, H, W, C_in) -> (N*H*W, C_in)
        x_2d = x.permute(0, 2, 3, 1).contiguous().view(N * H_out * W_out, C_in)
        w_2d = w.contiguous().view(C_out, C_in)
        # Extra tensors for 1x1 GEMM: flatten spatial dims if 4D, or keep 1D (C_out,)
        flat_extras: list[tp.Tensor] = []
        for et in extra_tensors:
            es = tuple(et.shape)
            if len(es) == 4 and es == (1, C_out, 1, 1):
                flat_extras.append(et.contiguous().view(C_out))
            elif len(es) == 4:
                # Broadcast (N, C_out, H_out, W_out) -> (N*H_out*W_out, C_out)
                flat_extras.append(et.expand(N, C_out, H_out, W_out).permute(0, 2, 3, 1).contiguous().view(N * H_out * W_out, C_out))
            else:
                flat_extras.append(et)
        out_2d = run_autotuned_gemm_epilogue(
            x_2d, w_2d,
            trans_a=False, trans_b=True,
            out_dtype=out_dtype,
            extra_tensors=flat_extras,
            scalars=scalars,
            ops_ir=ops_ir,
            out_tmp_idx=out_tmp_idx,
            epilogue_fallback_fn=None,
            autotune=autotune,
        )
        return out_2d.view(N, H_out, W_out, C_out).permute(0, 3, 1, 2).contiguous()

    def _run_jit_tile(tile: tuple[int, int, int, int, int]) -> tp.Tensor:
        fn = compile_conv2d_epilogue_kernel(
            x_dcode, w_dcode, out_dcode, extra_dcodes,
            len(scalars), ops_ir, out_tmp_idx, tile,
        )
        x_c = x.contiguous()
        w_c = w.contiguous()
        out = tp.empty((N, C_out, H_out, W_out), dtype=out_dtype, device=x.device)
        args: list[Any] = [
            N, C_in, H_in, W_in, C_out, H_out, W_out,
            kH, kW, sh, sw, ph, pw, dh, dw,
            int(x_c.data_ptr()), int(w_c.data_ptr()), int(out.data_ptr()),
        ]
        for et in extra_tensors:
            sn, sc, sh_s, sw_s = _extra_strides_4d_nchw(et, N, C_out, H_out, W_out)
            args.extend([int(et.data_ptr()), sn, sc, sh_s, sw_s])
        for sc in scalars:
            args.append(float(sc))
        dev_idx = x.device.index or 0
        args.append(int(tp.musa.current_stream(dev_idx).musa_stream))
        rc = fn(*args)
        if rc != 0:
            raise RuntimeError(f"MUSA fused Conv2d JIT kernel failed with error {rc}")
        return out

    if decision is None and autotune:
        candidates: list[tuple[dict[str, Any], Callable[[], tp.Tensor]]] = []
        if can_mudnn_base:
            algos = MUDNN_CONV_ALGOS if groups == 1 else (0,)
            for nhwc in (0, 1):
                for aid in algos:
                    candidates.append(
                        ({"backend": "mudnn", "nhwc": nhwc, "algo": aid}, lambda n=nhwc, a=aid: _run_mudnn(n, a))
                    )
        if can_1x1_gemm and (ops_ir or bias is not None):
            candidates.append(({"backend": "gemm_1x1"}, _run_1x1_gemm))
        if can_jit_conv:
            for tile in CONV_TILE_CONFIGS:
                candidates.append(({"backend": "jit_conv", "tile": list(tile)}, lambda t=tile: _run_jit_tile(t)))

        if candidates:
            dev_idx = x.device.index or 0
            best_ms = float("inf")
            best_dec = candidates[0][0]
            for dec, fn in candidates:
                try:
                    ms = benchmark_musa_fn(fn, dev_idx=dev_idx)
                    if ms < best_ms:
                        best_ms = ms
                        best_dec = dec
                except Exception:
                    continue
            decision = best_dec
            set_cached_decision(tune_key, decision)

    if decision is not None:
        b = decision.get("backend")
        if b == "mudnn":
            return _run_mudnn(int(decision.get("nhwc", 0)), int(decision.get("algo", 0)))
        if b == "gemm_1x1":
            return _run_1x1_gemm()
        if b == "jit_conv":
            return _run_jit_tile(tuple(int(v) for v in decision["tile"]))  # type: ignore[arg-type]

    # Default non-autotuned fast path
    if can_mudnn_direct_act:
        return _run_mudnn(0, -1)
    if can_mudnn_base:
        return _run_mudnn(0, -1)
    if can_1x1_gemm:
        return _run_1x1_gemm()
    if can_jit_conv:
        return _run_jit_tile((64, 64, 16, 4, 4))
    conv_out = tp.conv2d(x, w, bias, stride=stride, padding=padding, dilation=dilation, groups=groups)
    return epilogue_fallback_fn(conv_out, extra_tensors, scalars) if epilogue_fallback_fn else conv_out
