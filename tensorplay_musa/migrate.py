"""One-line migration helper from CUDA code to Moore Threads MUSA.

Calling :func:`transfer_to_musa` redirects ``tensorplay.cuda`` and ``"cuda"``
device strings / ``.cuda()`` tensor & module calls to ``musa`` so existing
CUDA scripts run without source edits.
"""

from __future__ import annotations

import functools
from typing import Any

import tensorplay as tp

from . import load, runtime

__all__ = ["transfer_to_musa", "is_transferred"]

_TRANSFERRED = False


def is_transferred() -> bool:
    return _TRANSFERRED


def _map_device(dev: Any) -> Any:
    if isinstance(dev, str):
        if dev == "cuda":
            return "musa"
        if dev.startswith("cuda:"):
            return "musa:" + dev[5:]
        return dev
    if isinstance(dev, tp.device) and dev.type == "cuda":
        idx = dev.index
        return tp.device(f"musa:{idx}" if idx is not None and idx >= 0 else "musa")
    return dev


def transfer_to_musa() -> None:
    """Redirect CUDA APIs in ``tensorplay`` to the MUSA backend (idempotent)."""
    global _TRANSFERRED
    if _TRANSFERRED:
        return
    load()

    # Alias tensorplay.cuda -> tensorplay.musa runtime module.
    tp.cuda = runtime  # type: ignore[attr-defined]

    # Redirect Tensor.cuda() -> Tensor.musa()
    def _tensor_cuda(self, device=None, non_blocking: bool = False):
        target = _map_device(device) if device is not None else "musa"
        if isinstance(target, int):
            target = f"musa:{target}"
        return self.to(target, non_blocking=non_blocking)

    tp.Tensor.cuda = _tensor_cuda  # type: ignore[attr-defined]

    # Redirect Module.cuda() -> Module.to("musa")
    if hasattr(tp, "nn") and hasattr(tp.nn, "Module"):
        def _module_cuda(self, device=None):
            target = _map_device(device) if device is not None else "musa"
            if isinstance(target, int):
                target = f"musa:{target}"
            return self.to(target)

        tp.nn.Module.cuda = _module_cuda  # type: ignore[attr-defined]

    # Redirect Tensor.to("cuda...") -> Tensor.to("musa...")
    orig_to = tp.Tensor.to

    @functools.wraps(orig_to)
    def _patched_to(self, *args, **kwargs):
        new_args = tuple(_map_device(a) for a in args)
        if "device" in kwargs:
            kwargs = dict(kwargs)
            kwargs["device"] = _map_device(kwargs["device"])
        return orig_to(self, *new_args, **kwargs)

    tp.Tensor.to = _patched_to  # type: ignore[assignment]
    _TRANSFERRED = True
