"""High-performance MUSA specialized ops:
  - ``flash_attn_varlen``: native muDNN variable-length FlashAttention (fwd + bwd)
  - ``csr_spmm``: native muSPARSE CSR sparse-matrix x dense-matrix multiplication
  - ``grouped_mm`` / ``scaled_mm`` / ``addmm_activation``: MoE & fused GEMM helpers
"""

from __future__ import annotations

import ctypes
import math
from typing import Optional

import tensorplay as tp

from . import _library

__all__ = [
    "addmm_activation",
    "csr_spmm",
    "flash_attn_varlen",
    "grouped_mm",
    "scaled_mm",
]

_DTYPE_CODE = {
    tp.float32: 0,
    tp.float64: 1,
    tp.float16: 2,
    tp.bfloat16: 3,
}


def _last_error(default: str) -> str:
    raw = _library().tp_musa_last_error()
    if raw:
        text = raw.decode("utf-8", "replace").strip()
        if text:
            return text
    return default


class _FlashAttnVarlenFn(tp.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: tp.Tensor,
        k: tp.Tensor,
        v: tp.Tensor,
        cu_seqlens_q: tp.Tensor,
        cu_seqlens_k: tp.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        is_causal: bool,
        scale: float,
    ) -> tp.Tensor:
        qc = q.contiguous()
        kc = k.contiguous()
        vc = v.contiguous()
        if qc.device.type != "musa":
            raise ValueError(
                f"flash_attn_varlen requires MUSA tensors, got {qc.device.type}"
            )
        cu_q = cu_seqlens_q.to(dtype=tp.int32, device=qc.device).contiguous()
        cu_k = cu_seqlens_k.to(dtype=tp.int32, device=qc.device).contiguous()

        total_q, num_heads, head_dim = qc.shape
        total_k = kc.shape[0]
        batch_size = int(cu_q.shape[0]) - 1
        dt_code = _DTYPE_CODE.get(qc.dtype, -1)
        if dt_code not in (2, 3) or head_dim > 256 or (head_dim % 8 != 0):
            raise ValueError(
                "flash_attn_varlen requires fp16/bf16 and head_dim <= 256 "
                f"(multiple of 8), got dtype={qc.dtype}, head_dim={head_dim}"
            )

        out = tp.empty_like(qc)
        lse = tp.empty(
            (batch_size, num_heads, max_seqlen_q),
            dtype=tp.float32,
            device=qc.device,
        )
        rc = _library().tp_musa_flash_attn_varlen_fwd(
            qc.device.index,
            dt_code,
            int(total_q),
            int(total_k),
            int(batch_size),
            int(num_heads),
            int(head_dim),
            int(max_seqlen_q),
            int(max_seqlen_k),
            float(scale),
            1 if is_causal else 0,
            1 if (q.requires_grad or k.requires_grad or v.requires_grad) else 0,
            ctypes.c_size_t(int(qc.data_ptr())),
            ctypes.c_size_t(int(kc.data_ptr())),
            ctypes.c_size_t(int(vc.data_ptr())),
            ctypes.c_size_t(int(cu_q.data_ptr())),
            ctypes.c_size_t(int(cu_k.data_ptr())),
            ctypes.c_size_t(int(out.data_ptr())),
            ctypes.c_size_t(int(lse.data_ptr())),
        )
        if rc != 0:
            raise RuntimeError(
                f"muDNN flash_attn_varlen forward failed: "
                f"{_last_error('kernel error')}"
            )

        ctx.save_for_backward(qc, kc, vc, out, lse, cu_q, cu_k)
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_k = max_seqlen_k
        ctx.is_causal = is_causal
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad_out: tp.Tensor):
        qc, kc, vc, out, lse, cu_q, cu_k = ctx.saved_tensors
        doc = grad_out.contiguous()
        total_q, num_heads, head_dim = qc.shape
        total_k = kc.shape[0]
        batch_size = int(cu_q.shape[0]) - 1
        dt_code = _DTYPE_CODE[qc.dtype]

        dq = tp.empty_like(qc)
        dk = tp.empty_like(kc)
        dv = tp.empty_like(vc)
        rc = _library().tp_musa_flash_attn_varlen_bwd(
            qc.device.index,
            dt_code,
            int(total_q),
            int(total_k),
            int(batch_size),
            int(num_heads),
            int(head_dim),
            int(ctx.max_seqlen_q),
            int(ctx.max_seqlen_k),
            float(ctx.scale),
            1 if ctx.is_causal else 0,
            ctypes.c_size_t(int(doc.data_ptr())),
            ctypes.c_size_t(int(qc.data_ptr())),
            ctypes.c_size_t(int(kc.data_ptr())),
            ctypes.c_size_t(int(vc.data_ptr())),
            ctypes.c_size_t(int(out.data_ptr())),
            ctypes.c_size_t(int(lse.data_ptr())),
            ctypes.c_size_t(int(cu_q.data_ptr())),
            ctypes.c_size_t(int(cu_k.data_ptr())),
            ctypes.c_size_t(int(dq.data_ptr())),
            ctypes.c_size_t(int(dk.data_ptr())),
            ctypes.c_size_t(int(dv.data_ptr())),
        )
        if rc != 0:
            raise RuntimeError(
                f"muDNN flash_attn_varlen backward failed: "
                f"{_last_error('kernel error')}"
            )
        return dq, dk, dv, None, None, None, None, None, None


def flash_attn_varlen(
    q: tp.Tensor,
    k: tp.Tensor,
    v: tp.Tensor,
    cu_seqlens_q: tp.Tensor,
    cu_seqlens_k: tp.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    is_causal: bool = False,
    softmax_scale: Optional[float] = None,
) -> tp.Tensor:
    """Variable-length FlashAttention via native muDNN FlashVarlen (zero host sync)."""
    scale = (
        float(softmax_scale)
        if softmax_scale is not None
        else (1.0 / math.sqrt(q.shape[-1]))
    )
    return _FlashAttnVarlenFn.apply(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        int(max_seqlen_q),
        int(max_seqlen_k),
        bool(is_causal),
        scale,
    )


def csr_spmm(
    crow_indices: tp.Tensor,
    col_indices: tp.Tensor,
    values: tp.Tensor,
    dense: tp.Tensor,
    shape: tuple[int, int],
) -> tp.Tensor:
    """Sparse CSR @ Dense matrix product executed natively via muSPARSE."""
    m, k = int(shape[0]), int(shape[1])
    if dense.dim() != 2 or dense.shape[0] != k:
        raise ValueError(
            f"csr_spmm: dense shape {tuple(dense.shape)} incompatible with k={k}"
        )
    n = int(dense.shape[1])
    dev = values.device
    if dev.type != "musa":
        raise ValueError("csr_spmm requires MUSA tensors")

    idx_is_i64 = 1 if crow_indices.dtype == tp.int64 else 0
    idx_dt = tp.int64 if idx_is_i64 else tp.int32
    crow_c = crow_indices.to(dtype=idx_dt, device=dev).contiguous()
    col_c = col_indices.to(dtype=idx_dt, device=dev).contiguous()
    vals_c = values.contiguous()
    dense_c = dense.to(dtype=vals_c.dtype, device=dev).contiguous()
    out = tp.empty((m, n), dtype=vals_c.dtype, device=dev)

    dt_code = _DTYPE_CODE.get(vals_c.dtype, -1)
    if dt_code < 0:
        raise ValueError(f"csr_spmm: unsupported dtype {vals_c.dtype}")

    rc = _library().tp_musa_csr_spmm(
        dev.index,
        m,
        k,
        n,
        int(vals_c.numel()),
        dt_code,
        idx_is_i64,
        ctypes.c_size_t(int(crow_c.data_ptr())),
        ctypes.c_size_t(int(col_c.data_ptr())),
        ctypes.c_size_t(int(vals_c.data_ptr())),
        ctypes.c_size_t(int(dense_c.data_ptr())),
        ctypes.c_size_t(int(out.data_ptr())),
    )
    if rc != 0:
        raise RuntimeError(f"muSPARSE csr_spmm failed: {_last_error('kernel error')}")
    return out


def grouped_mm(
    a: tp.Tensor,
    b: tp.Tensor,
    offs: Optional[tp.Tensor] = None,
    bias: Optional[tp.Tensor] = None,
    out_dtype: Optional[tp.dtype] = None,
) -> tp.Tensor:
    """MoE grouped matrix multiplication on MUSA."""
    return tp.ops.tp._grouped_mm(a, b, offs, bias, out_dtype)


def scaled_mm(
    a: tp.Tensor,
    b: tp.Tensor,
    scale_a: tp.Tensor,
    scale_b: tp.Tensor,
    bias: Optional[tp.Tensor] = None,
    scale_result: Optional[tp.Tensor] = None,
    out_dtype: Optional[tp.dtype] = None,
    use_fast_accum: bool = False,
) -> tp.Tensor:
    """FP8 / INT8 scaled GEMM (native muBLASLt FP8 on mp_31+ with device TC fallback)."""
    return tp.ops.tp._scaled_mm(
        a, b, scale_a, scale_b, bias, scale_result, out_dtype, use_fast_accum
    )


def addmm_activation(
    bias_or_c: tp.Tensor,
    mat1: tp.Tensor,
    mat2: tp.Tensor,
    *,
    beta: float = 1.0,
    alpha: float = 1.0,
    use_gelu: bool = False,
) -> tp.Tensor:
    """Fused GEMM + bias + ReLU/GELU via muBLASLt epilogue."""
    return tp.ops.tp._addmm_activation(
        bias_or_c, mat1, mat2, beta=beta, alpha=alpha, use_gelu=use_gelu
    )
