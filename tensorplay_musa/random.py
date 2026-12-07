"""Per-device random number generator state for MUSA devices."""

from __future__ import annotations

import ctypes
import struct
import time

import tensorplay as tp

from . import _library

__all__ = [
    "get_rng_state",
    "get_rng_state_all",
    "initial_seed",
    "manual_seed",
    "manual_seed_all",
    "seed",
    "seed_all",
    "set_rng_state",
    "set_rng_state_all",
]


def _resolve_device(device=None) -> int:
    if device is None:
        return int(tp._C._privateuse1_current_device())
    if isinstance(device, int):
        return device
    idx = tp.device(device).index
    return int(tp._C._privateuse1_current_device()) if idx is None or idx < 0 else int(idx)


def manual_seed(seed_value: int) -> None:
    """Set the Philox RNG seed on the current MUSA device."""
    idx = _resolve_device(None)
    _library().tp_musa_manual_seed(idx, ctypes.c_uint64(int(seed_value) & 0xFFFFFFFFFFFFFFFF))


def manual_seed_all(seed_value: int) -> None:
    """Set the Philox RNG seed on every visible MUSA device."""
    _library().tp_musa_manual_seed_all(ctypes.c_uint64(int(seed_value) & 0xFFFFFFFFFFFFFFFF))


def seed() -> None:
    """Seed the current MUSA device from wall-clock entropy."""
    manual_seed(time.time_ns() & 0xFFFFFFFFFFFFFFFF)


def seed_all() -> None:
    """Seed all MUSA devices from wall-clock entropy."""
    manual_seed_all(time.time_ns() & 0xFFFFFFFFFFFFFFFF)


def initial_seed(device=None) -> int:
    return int(_library().tp_musa_initial_seed(_resolve_device(device)))


def get_rng_state(device=None) -> tp.Tensor:
    """Return the (seed, offset) RNG state as a 16-byte uint8 CPU tensor."""
    out = (ctypes.c_uint64 * 2)()
    _library().tp_musa_get_rng_state(_resolve_device(device), out)
    raw = struct.pack("<QQ", int(out[0]), int(out[1]))
    return tp.tensor(list(raw), dtype=tp.uint8)


def set_rng_state(new_state: tp.Tensor, device=None) -> None:
    """Restore the RNG state from a 16-byte uint8 tensor returned by ``get_rng_state``."""
    data = bytes(int(x) for x in new_state.cpu().reshape(-1).tolist())
    if len(data) != 16:
        raise ValueError(f"MUSA RNG state must have 16 bytes, got {len(data)}")
    seed_val, offset_val = struct.unpack("<QQ", data)
    _library().tp_musa_set_rng_state(
        _resolve_device(device), ctypes.c_uint64(seed_val), ctypes.c_uint64(offset_val)
    )


def get_rng_state_all() -> list[tp.Tensor]:
    n = int(tp._C._privateuse1_device_count())
    return [get_rng_state(i) for i in range(n)]


def set_rng_state_all(new_states: list[tp.Tensor]) -> None:
    for i, st in enumerate(new_states):
        set_rng_state(st, i)
