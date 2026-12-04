"""MCCL collectives for MUSA tensors.

The device-backend registry in :mod:`tensorplay.distributed` is filled here so
that ``init_process_group("mccl")`` resolves to a MUSA-aware implementation::

    import tensorplay.distributed as dist
    import tensorplay_musa  # registers the "mccl" backend

    dist.init_process_group("mccl")
    dist.all_reduce(x)

The native half is not wired yet.  ``register`` therefore leaves the registry
untouched and :func:`is_available` reports ``False`` instead of advertising a
backend whose collectives would fail at the first call.
"""

from __future__ import annotations

__all__ = ["is_available", "register"]


def is_available() -> bool:
    """Whether MCCL collectives are implemented for this backend."""
    return False


def register() -> None:
    """Register the ``mccl`` backend once the native collectives exist."""
    return None