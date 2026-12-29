"""Automatic Mixed Precision (AMP) utilities for MUSA devices."""

from __future__ import annotations

import tensorplay as tp

__all__ = ["GradScaler", "autocast", "is_bf16_supported", "is_fp8_supported"]


def is_bf16_supported(device=None) -> bool:
    """MTT S4000 (mp_22) and S5000 (mp_31+) natively support bfloat16."""
    from . import runtime

    if not runtime.is_available():
        return False
    return runtime.get_arch_capabilities(device).has_bf16


def is_fp8_supported(device=None) -> bool:
    """MTT S5000 / PH1 (mp_31+) natively supports FP8 tensor-core GEMM."""
    from . import runtime

    if not runtime.is_available():
        return False
    return runtime.get_arch_capabilities(device).has_fp8


class autocast(tp.amp.autocast):
    """Autocast context manager defaulting to ``device_type='musa'``."""

    def __init__(
        self,
        enabled: bool = True,
        dtype: tp.dtype | None = None,
        cache_enabled: bool = True,
    ) -> None:
        super().__init__(
            device_type="musa",
            dtype=dtype if dtype is not None else tp.float16,
            enabled=enabled,
            cache_enabled=cache_enabled,
        )


class GradScaler(tp.amp.GradScaler):
    """Gradient scaler defaulting to ``device='musa'``."""

    def __init__(
        self,
        init_scale: float = 2.0**16,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 2000,
        enabled: bool = True,
    ) -> None:
        super().__init__(
            device="musa",
            init_scale=init_scale,
            growth_factor=growth_factor,
            backoff_factor=backoff_factor,
            growth_interval=growth_interval,
            enabled=enabled,
        )
