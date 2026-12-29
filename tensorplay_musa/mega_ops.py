# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Layer 0 ``tensorplay.ops.mega``, ``tp.accelerator.Graph``, and VMM registration for MUSA.

Binds Moore Threads MUSA native primitives (``muDNN`` FlashAttention /
``flash_attn_varlen``, ``muBLASLt`` ``grouped_mm`` / FP8 ``scaled_mm``, fused
``rms_norm`` / ``rotary_embedding`` / ``silu_and_mul``, 128-bit ``float4``
multi-tensor ``_fused_adamw_``), ``MUSAGraph``, and MUSA VMM probe into
TensorPlay's Layer 0 registries so every Mega runtime inherits MUSA
acceleration without vendor branches in Layer 1.
"""

from __future__ import annotations

import math
from typing import Any

import tensorplay as tp
import tensorplay.nn.functional as F

__all__ = [
    "MUSA_MEGA_OPS",
    "register_graph_backend",
    "register_mega_backend",
    "register_mega_ops",
    "register_serve_backend",
    "register_tile_backend",
    "register_vmm_backend",
    "unregister_mega_backend",
]

MUSA_MEGA_OPS: tuple[str, ...] = (
    "paged_attention",
    "varlen_flash_attn",
    "rms_norm",
    "fused_rope",
    "swiglu",
    "grouped_mm",
    "w4a16_mm",
    "fp8_mm",
    "fused_ce",
    "fused_adamw",
    "deform_conv2d",
    "pinned_host_alloc",
    "dequantize_nf4",
)


def _musa_rms_norm(
    x: tp.Tensor,
    weight: tp.Tensor | None = None,
    eps: float = 1e-6,
    *,
    normalized_shape: tuple[int, ...] | None = None,
) -> tp.Tensor:
    shape = normalized_shape if normalized_shape is not None else (int(x.shape[-1]),)
    return tp.rms_norm(x, shape, weight=weight, eps=eps)


def _musa_fused_rope(
    query: tp.Tensor,
    key: tp.Tensor,
    cos: tp.Tensor,
    sin: tp.Tensor,
    *,
    position_offset: int = 0,
    interleaved: bool = False,
) -> tuple[tp.Tensor, tp.Tensor]:
    if not interleaved:
        try:
            return tp.fused_rope(query, key, cos, sin, int(position_offset))
        except Exception:
            pass
        half_dim = int(query.shape[-1]) // 2
        if (
            query.device.type == "musa"
            and cos.dim() == 2
            and sin.dim() == 2
            and int(cos.shape[-1]) == half_dim
            and int(sin.shape[-1]) == half_dim
        ):
            rot_fn = getattr(tp, "rotary_embedding", None)
            if callable(rot_fn):
                try:
                    return (
                        rot_fn(query, cos, sin, int(position_offset)),
                        rot_fn(key, cos, sin, int(position_offset)),
                    )
                except Exception:
                    pass
    from tensorplay.ops.mega import _default_fused_rope

    return _default_fused_rope(
        query,
        key,
        cos,
        sin,
        position_offset=position_offset,
        interleaved=interleaved,
    )


def _musa_swiglu(x_or_gate: tp.Tensor, up: tp.Tensor | None = None) -> tp.Tensor:
    tp_ops = getattr(tp.ops, "tp", None)
    if up is None:
        silu_and_mul = (
            getattr(tp_ops, "silu_and_mul", None) if tp_ops is not None else None
        )
        if callable(silu_and_mul):
            try:
                return silu_and_mul(x_or_gate)
            except Exception:
                pass
        gate, up_part = x_or_gate.chunk(2, dim=-1)
        return F.silu(gate) * up_part
    for op_name in ("fused_swiglu", "silu_mul"):
        fn = getattr(tp_ops, op_name, None) if tp_ops is not None else None
        if callable(fn):
            try:
                return fn(x_or_gate, up)
            except Exception:
                pass
    return F.silu(x_or_gate) * up


def _musa_varlen_flash_attn(
    query: tp.Tensor,
    key: tp.Tensor,
    value: tp.Tensor,
    cu_seqlens_q: tp.Tensor,
    cu_seqlens_k: tp.Tensor | None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *,
    scale: float | None = None,
    causal: bool = True,
    window_size: tuple[int, int] = (-1, -1),
    enable_gqa: bool = False,
    seqused_k: tp.Tensor | None = None,
    block_table: tp.Tensor | None = None,
    return_aux: Any = None,
) -> Any:
    """Route packed fp16/bf16 MUSA sequences to native muDNN FlashVarlen."""
    if (
        query.device.type == "musa"
        and query.dtype in (tp.float16, tp.bfloat16)
        and window_size == (-1, -1)
        and block_table is None
        and seqused_k is None
        and return_aux is None
        and int(query.shape[-1]) <= 256
        and int(query.shape[-1]) % 8 == 0
        and int(query.shape[1]) == int(key.shape[1])
    ):
        from . import ops as musa_ops

        cu_k = cu_seqlens_k if cu_seqlens_k is not None else cu_seqlens_q
        return musa_ops.flash_attn_varlen(
            query,
            key,
            value,
            cu_seqlens_q,
            cu_k,
            max_seqlen_q,
            max_seqlen_k,
            is_causal=causal,
            softmax_scale=scale,
        )
    from tensorplay.ops.mega import _default_varlen_flash_attn

    return _default_varlen_flash_attn(
        query,
        key,
        value,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        scale=scale,
        causal=causal,
        window_size=window_size,
        enable_gqa=enable_gqa,
        seqused_k=seqused_k,
        block_table=block_table,
        return_aux=return_aux,
    )


_BLOCK_OFFSET_CACHE: dict[tuple[str, int, int], tp.Tensor] = {}


def _block_offsets(device: tp.device, block_size: int) -> tp.Tensor:
    idx = 0 if device.index is None or device.index < 0 else int(device.index)
    key = (device.type, idx, int(block_size))
    cached = _BLOCK_OFFSET_CACHE.get(key)
    if cached is not None:
        return cached
    # Construct from CPU range + single H2D copy (zero arange host fallback,
    # amortized across all subsequent decode steps).
    t = tp.tensor(list(range(int(block_size))), dtype=tp.int64, device=device)
    _BLOCK_OFFSET_CACHE[key] = t
    return t


def _musa_paged_attention(
    query: tp.Tensor,
    key_cache: tp.Tensor,
    value_cache: tp.Tensor,
    block_table: tp.Tensor,
    seqused_k: tp.Tensor,
    *,
    scale: float | None = None,
    causal: bool = True,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
) -> tp.Tensor:
    """Gather paged KV slots via native ``index_select`` and dispatch to MUSA FlashAttention."""
    squeeze_q = query.dim() == 3
    q4 = query.unsqueeze(2) if squeeze_q else query
    batch, num_heads, q_len, head_dim = q4.shape
    block_size = int(key_cache.shape[1])
    num_kv_heads = int(key_cache.shape[2])
    v_dim = int(value_cache.shape[3])
    attn_scale = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)

    if softcap != 0.0 or window_size != (-1, -1) or head_dim != v_dim:
        from tensorplay.ops.mega import _default_paged_attention

        return _default_paged_attention(
            query,
            key_cache,
            value_cache,
            block_table,
            seqused_k,
            scale=scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
        )

    flat_k = key_cache.reshape(-1, num_kv_heads, head_dim)
    flat_v = value_cache.reshape(-1, num_kv_heads, v_dim)
    seq_lens = [int(x) for x in seqused_k.cpu().reshape(-1).tolist()]
    repeat_factor = num_heads // num_kv_heads if num_heads % num_kv_heads == 0 else 1
    offsets = _block_offsets(q4.device, block_size).unsqueeze(0)
    outputs: list[tp.Tensor] = []

    for b in range(batch):
        kv_len = seq_lens[b]
        if kv_len <= 0:
            outputs.append(
                tp.empty((1, num_heads, q_len, v_dim), dtype=q4.dtype, device=q4.device).zero_()
            )
            continue
        n_blocks = (kv_len + block_size - 1) // block_size
        blocks = block_table[b, :n_blocks].to(tp.int64)
        slots = (blocks.unsqueeze(1) * block_size + offsets).reshape(-1)[:kv_len]
        # Native GPU index_select avoids index.Tensor host fallbacks completely.
        kb = flat_k.index_select(0, slots).transpose(0, 1).unsqueeze(0)
        vb = flat_v.index_select(0, slots).transpose(0, 1).unsqueeze(0)
        qb = q4[b : b + 1]
        use_causal = bool(causal and q_len > 1 and q_len == kv_len)
        if repeat_factor > 1:
            try:
                ob = F.scaled_dot_product_attention(
                    qb, kb, vb, scale=attn_scale, is_causal=use_causal, enable_gqa=True
                )
            except Exception:
                kb_rep = kb.repeat_interleave(repeat_factor, dim=1)
                vb_rep = vb.repeat_interleave(repeat_factor, dim=1)
                ob = F.scaled_dot_product_attention(
                    qb, kb_rep, vb_rep, scale=attn_scale, is_causal=use_causal
                )
        else:
            ob = F.scaled_dot_product_attention(
                qb, kb, vb, scale=attn_scale, is_causal=use_causal
            )
        outputs.append(ob if ob.dtype == q4.dtype else ob.to(q4.dtype))

    result = outputs[0] if len(outputs) == 1 else tp.cat(outputs, dim=0)
    return result.squeeze(2) if squeeze_q else result


def _musa_grouped_mm(
    input: tp.Tensor,
    mat2: tp.Tensor,
    offs: tp.Tensor | None = None,
) -> tp.Tensor:
    if input.device.type == "musa" and offs is not None:
        from . import ops as musa_ops

        try:
            return musa_ops.grouped_mm(input, mat2, offs)
        except Exception:
            pass
    from tensorplay.ops.mega import _default_grouped_mm

    return _default_grouped_mm(input, mat2, offs)


def _musa_fp8_mm(
    x: tp.Tensor,
    weight: tp.Tensor,
    scale_a: tp.Tensor,
    scale_b: tp.Tensor,
    *,
    bias: tp.Tensor | None = None,
    out_dtype: Any = None,
    use_fast_accum: bool = False,
) -> tp.Tensor:
    target_dtype = out_dtype if out_dtype is not None else tp.bfloat16
    if x.device.type == "musa":
        from . import ops as musa_ops

        try:
            return musa_ops.scaled_mm(
                x,
                weight,
                scale_a,
                scale_b,
                bias=bias,
                out_dtype=target_dtype,
                use_fast_accum=use_fast_accum,
            )
        except Exception:
            pass
    from tensorplay.ops.mega import _default_fp8_mm

    return _default_fp8_mm(
        x,
        weight,
        scale_a,
        scale_b,
        bias=bias,
        out_dtype=target_dtype,
        use_fast_accum=use_fast_accum,
    )


def _musa_w4a16_mm(
    x: tp.Tensor,
    qweight: tp.Tensor,
    scales: tp.Tensor,
    zeros: tp.Tensor | None = None,
    *,
    group_size: int = 128,
    bias: tp.Tensor | None = None,
    out_dtype: Any = None,
) -> tp.Tensor:
    from tensorplay.ops.mega import _default_w4a16_mm

    return _default_w4a16_mm(
        x,
        qweight,
        scales,
        zeros=zeros,
        group_size=group_size,
        bias=bias,
        out_dtype=out_dtype,
    )


def _musa_fused_ce(
    input_or_logits: tp.Tensor,
    target: tp.Tensor,
    *,
    linear_weight: tp.Tensor | None = None,
    linear_bias: tp.Tensor | None = None,
    weight: tp.Tensor | None = None,
    reduction: str = "mean",
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
) -> tp.Tensor:
    from tensorplay.ops.mega import _default_fused_ce

    return _default_fused_ce(
        input_or_logits,
        target,
        linear_weight=linear_weight,
        linear_bias=linear_bias,
        weight=weight,
        reduction=reduction,
        ignore_index=ignore_index,
        label_smoothing=label_smoothing,
    )


def _musa_fused_adamw(
    params: list[tp.Tensor],
    grads: list[tp.Tensor],
    exp_avgs: list[tp.Tensor],
    exp_avg_sqs: list[tp.Tensor],
    state_steps: list[tp.Tensor],
    *,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    weight_decay: float = 0.01,
    eps: float = 1e-8,
    amsgrad: bool = False,
    max_exp_avg_sqs: list[tp.Tensor] | None = None,
    maximize: bool = False,
    grad_scale: tp.Tensor | None = None,
    found_inf: tp.Tensor | None = None,
) -> None:
    if not params:
        return
    max_list = max_exp_avg_sqs if max_exp_avg_sqs is not None else []
    fused_fn = getattr(tp, "_fused_adamw_", None)
    if callable(fused_fn) and params[0].device.type == "musa":
        try:
            fused_fn(
                params,
                grads,
                exp_avgs,
                exp_avg_sqs,
                max_list,
                state_steps,
                float(lr),
                float(beta1),
                float(beta2),
                float(weight_decay),
                float(eps),
                bool(amsgrad),
                bool(maximize),
                grad_scale,
                found_inf,
            )
            return
        except Exception:
            pass
    from tensorplay.ops.mega import _default_fused_adamw

    _default_fused_adamw(
        params,
        grads,
        exp_avgs,
        exp_avg_sqs,
        state_steps,
        lr=lr,
        beta1=beta1,
        beta2=beta2,
        weight_decay=weight_decay,
        eps=eps,
        amsgrad=amsgrad,
        max_exp_avg_sqs=max_exp_avg_sqs,
        maximize=maximize,
        grad_scale=grad_scale,
        found_inf=found_inf,
    )


def _musa_deform_conv2d(
    input: tp.Tensor,
    offset: tp.Tensor,
    weight: tp.Tensor,
    bias: tp.Tensor | None = None,
    stride: tuple[int, int] | int = (1, 1),
    padding: tuple[int, int] | int = (0, 0),
    dilation: tuple[int, int] | int = (1, 1),
    mask: tp.Tensor | None = None,
) -> tp.Tensor:
    from tensorplay.ops.mega import _default_deform_conv2d

    return _default_deform_conv2d(
        input,
        offset,
        weight,
        bias=bias,
        stride=stride,
        padding=padding,
        dilation=dilation,
        mask=mask,
    )


def _musa_pinned_host_alloc(
    shape_or_numel: int | tuple[int, ...] | list[int],
    dtype: Any = None,
    *,
    require_pinned: bool = False,
) -> tp.Tensor:
    from tensorplay.ops.mega import _default_pinned_host_alloc

    return _default_pinned_host_alloc(
        shape_or_numel,
        dtype=dtype,
        require_pinned=require_pinned,
    )


def _musa_dequantize_nf4(
    state: dict[str, Any],
    *,
    dtype: Any | None = None,
    codebook: tp.Tensor | None = None,
) -> tp.Tensor:
    from tensorplay.ops.mega import _default_dequantize_nf4

    return _default_dequantize_nf4(state, dtype=dtype, codebook=codebook)


_OP_TABLE: dict[str, Any] = {
    "paged_attention": _musa_paged_attention,
    "varlen_flash_attn": _musa_varlen_flash_attn,
    "rms_norm": _musa_rms_norm,
    "fused_rope": _musa_fused_rope,
    "swiglu": _musa_swiglu,
    "grouped_mm": _musa_grouped_mm,
    "w4a16_mm": _musa_w4a16_mm,
    "fp8_mm": _musa_fp8_mm,
    "fused_ce": _musa_fused_ce,
    "fused_adamw": _musa_fused_adamw,
    "deform_conv2d": _musa_deform_conv2d,
    "pinned_host_alloc": _musa_pinned_host_alloc,
    "dequantize_nf4": _musa_dequantize_nf4,
}


def _probe_musa_vmm(device: Any = None) -> bool:
    from . import _LIB, is_loaded

    if not is_loaded() or _LIB is None:
        return False
    idx = 0
    if isinstance(device, int):
        idx = device
    elif isinstance(device, tp.device) and device.index is not None and device.index >= 0:
        idx = int(device.index)
    elif isinstance(device, str) and ":" in device:
        try:
            idx = int(device.split(":", 1)[1])
        except ValueError:
            idx = 0
    try:
        return bool(_LIB.tp_musa_is_vmm_supported(idx))
    except Exception:
        return False


def register_mega_ops(*, priority: int = 10) -> tuple[str, ...]:
    """Register all canonical MUSA primitives with ``tensorplay.ops.mega``."""
    from tensorplay.ops.mega import register_mega_op

    registered: list[str] = []
    for name, fn in _OP_TABLE.items():
        register_mega_op(name, "musa", fn, priority=priority, overwrite=True)
        registered.append(name)
    return tuple(registered)


def register_graph_backend() -> bool:
    """Register ``MUSAGraph`` with ``tensorplay.accelerator``."""
    register_fn = getattr(tp.accelerator, "register_graph_backend", None)
    if not callable(register_fn):
        return False
    from . import graph as musa_graph

    register_fn(
        "musa",
        musa_graph.MUSAGraph,
        pool_handle_fn=musa_graph.graph_pool_handle,
        is_capturing_fn=musa_graph.is_current_stream_capturing,
        context_fn=musa_graph.graph,
    )
    return True


def register_vmm_backend() -> bool:
    """Register the MUSA VMM probe with ``tensorplay.nn.cache``."""
    from tensorplay.nn import cache as _cache_mod

    register_fn = getattr(_cache_mod, "register_vmm_backend", None)
    if not callable(register_fn):
        return False
    register_fn("musa", _probe_musa_vmm)
    return True


def _compile_musa_serve(
    module: Any,
    *,
    dynamic: bool = False,
    options: dict[str, Any] | None = None,
) -> Any:
    opts = dict(options) if options else {}
    return tp.compile(module, backend="musa", dynamic=dynamic, options=opts or None)


def _musa_serve_available(dev_type: str) -> bool:
    if dev_type != "musa":
        return False
    from . import available, is_loaded

    return bool(is_loaded() or available())


def register_serve_backend(*, priority: int = 50) -> bool:
    """Register MUSA Stax+MUSAGraph compiler with ``tensorplay.serve``."""
    try:
        from tensorplay.serve import backends as _serve_backends
    except Exception:
        return False
    reg_fn = getattr(_serve_backends, "register_serve_backend", None)
    if not callable(reg_fn):
        return False
    reg_fn(
        "musa",
        compile_fn=_compile_musa_serve,
        is_available_fn=_musa_serve_available,
        priority=priority,
        device_types=("musa",),
        supports_graph_capture=True,
    )
    return True


def register_tile_backend(*, eager: bool = False) -> bool:
    """Register :class:`MusaTileProvider` lazily (or eagerly when ``eager=True``).

    When ``eager=False``, installs Stax's lazy registration hook without
    importing ``triton``; if ``dsl_kernels`` is already imported, registers
    immediately.
    """
    import sys

    from .compiler import stax_musa

    dsl_loaded = (
        "tensorplay.compiler.backends.stax.kernel_providers.dsl_kernels"
        in sys.modules
    )
    if eager or dsl_loaded:
        return stax_musa.register_musa_tile_provider()
    stax_musa.register_stax_musa_backend(eager=False)
    return True


def register_mega_backend(*, priority: int = 10) -> dict[str, Any]:
    """Register MUSA ops, MUSAGraph, VMM probe, GraphRuntime, and TileProvider."""
    ops = register_mega_ops(priority=priority)
    graph_ok = register_graph_backend()
    vmm_ok = register_vmm_backend()
    serve_ok = register_serve_backend()
    tile_ok = register_tile_backend(eager=False)
    return {
        "backend": "musa",
        "ops": ops,
        "graph_registered": graph_ok,
        "vmm_registered": vmm_ok,
        "serve_registered": serve_ok,
        "tile_provider_registered": tile_ok,
    }


def unregister_mega_backend() -> None:
    """Remove MUSA registrations from Layer 0 registries."""
    from tensorplay.ops.mega import unregister_mega_op

    for name in _OP_TABLE:
        unregister_mega_op(name, "musa")
    unreg_graph = getattr(tp.accelerator, "unregister_graph_backend", None)
    if callable(unreg_graph):
        unreg_graph("musa")
    from tensorplay.nn import cache as _cache_mod

    unreg_vmm = getattr(_cache_mod, "unregister_vmm_backend", None)
    if callable(unreg_vmm):
        unreg_vmm("musa")
    try:
        from tensorplay.serve import backends as _serve_backends

        unreg_serve = getattr(_serve_backends, "unregister_serve_backend", None)
        if callable(unreg_serve):
            unreg_serve("musa")
    except Exception:
        pass
    from .compiler import stax_musa

    stax_musa.unregister_musa_tile_provider()


# If ``tensorplay_musa.load()`` ran via autoload while this module was mid-import
# (e.g. ``from tensorplay_musa import mega_ops`` before ``import tensorplay``),
# complete Layer 0 registration now that all definitions are ready.
from . import is_loaded as _is_musa_loaded  # noqa: E402

if _is_musa_loaded():
    register_mega_backend()
