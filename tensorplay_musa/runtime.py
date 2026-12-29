"""``tensorplay.musa``: device management, arch caps, streams, events, memory, graphs."""

from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import json

import tensorplay as tp

from . import (
    _library,
    amp,
    count_host_fallbacks,
    forbid_host_fallbacks,
    get_forbid_host_fallback,
    get_host_fallback_count,
    get_host_fallback_report,
    reset_host_fallback_count,
    set_forbid_host_fallback,
    set_host_fallback_counting,
)
from .amp import is_bf16_supported, is_fp8_supported
from .graph import (
    Graph,
    MUSAGraph,
    MemPool,
    graph,
    graph_pool_handle,
    is_current_stream_capturing,
    make_graphed_callables,
)
from .random import (
    get_rng_state,
    get_rng_state_all,
    initial_seed,
    manual_seed,
    manual_seed_all,
    seed,
    seed_all,
    set_rng_state,
    set_rng_state_all,
)
from .streams import (
    Event,
    Stream,
    StreamContext,
    current_stream,
    default_stream,
    set_stream,
    stream,
)

__all__ = [
    "ArchCapabilities",
    "DeviceProperties",
    "Event",
    "Graph",
    "MUSAGraph",
    "MemPool",
    "Stream",
    "StreamContext",
    "allow_tf32",
    "amp",
    "caching_allocator_alloc",
    "caching_allocator_delete",
    "can_device_access_peer",
    "count_host_fallbacks",
    "current_device",
    "current_stream",
    "default_stream",
    "device",
    "device_count",
    "empty_cache",
    "empty_host_cache",
    "enable_peer_access",
    "flush_launches",
    "forbid_host_fallbacks",
    "get_allocator_backend",
    "get_allocator_settings",
    "get_arch_capabilities",
    "get_device_capability",
    "get_device_name",
    "get_device_properties",
    "get_forbid_host_fallback",
    "get_host_fallback_count",
    "get_host_fallback_report",
    "get_per_process_memory_fraction",
    "get_rng_state",
    "get_rng_state_all",
    "graph",
    "graph_pool_handle",
    "initial_seed",
    "is_available",
    "is_bf16_supported",
    "is_current_stream_capturing",
    "is_fp8_supported",
    "is_initialized",
    "is_pinned",
    "is_tf32_supported",
    "is_vmm_supported",
    "make_graphed_callables",
    "manual_seed",
    "manual_seed_all",
    "max_memory_allocated",
    "max_memory_reserved",
    "mem_get_info",
    "memory_allocated",
    "memory_reserved",
    "memory_snapshot",
    "memory_stats",
    "memory_summary",
    "musa_backend",
    "pin_memory",
    "record_stream",
    "reset_accumulated_memory_stats",
    "reset_host_fallback_count",
    "reset_peak_memory_stats",
    "seed",
    "seed_all",
    "set_allocator_settings",
    "set_allow_tf32",
    "set_device",
    "set_forbid_host_fallback",
    "set_host_fallback_counting",
    "set_per_process_memory_fraction",
    "set_rng_state",
    "set_rng_state_all",
    "set_stream",
    "stream",
    "synchronize",
]


@dataclasses.dataclass(frozen=True)
class DeviceProperties:
    name: str
    major: int
    minor: int
    total_memory: int
    multi_processor_count: int
    warp_size: int
    max_threads_per_multi_processor: int
    max_threads_per_block: int
    shared_mem_per_block: int
    l2_cache_size: int
    clock_rate: int
    memory_clock_rate: int
    memory_bus_width: int


@dataclasses.dataclass(frozen=True)
class ArchCapabilities:
    """First-class MUSA hardware architecture capabilities (mp_22 vs mp_31/mp_32)."""

    arch_code: int
    warp_size: int
    has_bf16: bool
    has_tf32: bool
    has_fp8: bool
    has_tme: bool
    has_sqmma: bool
    has_vmm: bool

    @property
    def arch_name(self) -> str:
        return f"mp_{self.arch_code}"


def is_available() -> bool:
    return device_count() > 0


def is_initialized() -> bool:
    return True


def device_count() -> int:
    return int(tp._C._privateuse1_device_count())


def current_device() -> int:
    return int(tp._C._privateuse1_current_device())


def _index(device=None) -> int:
    if device is None:
        return current_device()
    if isinstance(device, int):
        return device
    index = tp.device(device).index
    return current_device() if index is None or index < 0 else int(index)


def set_device(device) -> None:
    tp._C._privateuse1_set_device(_index(device))


@contextlib.contextmanager
def device(index):
    """Make ``index`` the current MUSA device inside the block."""
    previous = current_device()
    set_device(index)
    try:
        yield
    finally:
        set_device(previous)


def synchronize(device=None) -> None:
    tp._C._privateuse1_synchronize(_index(device))


def get_device_properties(device=None) -> DeviceProperties:
    idx = _index(device)
    name_buf = ctypes.create_string_buffer(256)
    vals = (ctypes.c_int64 * 12)()
    rc = _library().tp_musa_device_properties(idx, name_buf, 256, vals)
    if rc != 0:
        msg = _library().tp_musa_last_error()
        raise RuntimeError(
            msg.decode("utf-8", "replace") if msg else "device_properties failed"
        )
    return DeviceProperties(
        name=name_buf.value.decode("utf-8", "replace"),
        major=int(vals[0]),
        minor=int(vals[1]),
        total_memory=int(vals[2]),
        multi_processor_count=int(vals[3]),
        warp_size=int(vals[4]),
        max_threads_per_multi_processor=int(vals[5]),
        max_threads_per_block=int(vals[6]),
        shared_mem_per_block=int(vals[7]),
        l2_cache_size=int(vals[8]),
        clock_rate=int(vals[9]),
        memory_clock_rate=int(vals[10]),
        memory_bus_width=int(vals[11]),
    )


def get_arch_capabilities(device=None) -> ArchCapabilities:
    """Query structured MUSA arch capabilities (``mp_22`` vs ``mp_31``/``mp_32``)."""
    idx = _index(device)
    vals = (ctypes.c_int64 * 8)()
    rc = _library().tp_musa_arch_caps(idx, vals)
    if rc != 0:
        msg = _library().tp_musa_last_error()
        raise RuntimeError(
            msg.decode("utf-8", "replace") if msg else "arch_caps failed"
        )
    return ArchCapabilities(
        arch_code=int(vals[0]),
        warp_size=int(vals[1]),
        has_bf16=bool(vals[2]),
        has_tf32=bool(vals[3]),
        has_fp8=bool(vals[4]),
        has_tme=bool(vals[5]),
        has_sqmma=bool(vals[6]),
        has_vmm=bool(vals[7]),
    )


def get_device_name(device=None) -> str:
    return get_device_properties(device).name


def get_device_capability(device=None) -> tuple[int, int]:
    p = get_device_properties(device)
    return (p.major, p.minor)


def is_tf32_supported(device=None) -> bool:
    if not is_available():
        return False
    return get_arch_capabilities(device).has_tf32


def can_device_access_peer(device, peer_device) -> bool:
    return bool(
        _library().tp_musa_can_device_access_peer(_index(device), _index(peer_device))
    )


def enable_peer_access(device, peer_device) -> None:
    rc = _library().tp_musa_enable_peer_access(_index(device), _index(peer_device))
    if rc != 0:
        msg = _library().tp_musa_last_error()
        raise RuntimeError(
            msg.decode("utf-8", "replace") if msg else "enable_peer_access failed"
        )


def allow_tf32() -> bool:
    return bool(_library().tp_musa_allow_tf32_blas())


def set_allow_tf32(enabled: bool) -> None:
    val = 1 if enabled else 0
    _library().tp_musa_set_allow_tf32_blas(val)
    _library().tp_musa_set_allow_tf32_dnn(val)


def memory_stats(device=None) -> dict[str, int]:
    out = (ctypes.c_int64 * 10)()
    _library().tp_musa_memory_stats_ext(_index(device), out)
    return {
        "allocated_bytes": int(out[0]),
        "reserved_bytes": int(out[1]),
        "peak_allocated_bytes": int(out[2]),
        "peak_reserved_bytes": int(out[3]),
        "active_bytes": int(out[4]),
        "inactive_split_bytes": int(out[5]),
        "num_alloc_retries": int(out[6]),
        "num_ooms": int(out[7]),
        "segment_count": int(out[8]),
        "block_count": int(out[9]),
    }


def memory_allocated(device=None) -> int:
    return memory_stats(device)["allocated_bytes"]


def memory_reserved(device=None) -> int:
    return memory_stats(device)["reserved_bytes"]


def max_memory_allocated(device=None) -> int:
    return memory_stats(device)["peak_allocated_bytes"]


def max_memory_reserved(device=None) -> int:
    return memory_stats(device)["peak_reserved_bytes"]


def reset_peak_memory_stats(device=None) -> None:
    _library().tp_musa_reset_peak_memory_stats(_index(device))


def reset_accumulated_memory_stats(device=None) -> None:
    _library().tp_musa_reset_peak_memory_stats(_index(device))


def empty_cache() -> None:
    """Return cached, unused device memory to the driver."""
    _library().tp_musa_empty_cache()


def empty_host_cache() -> None:
    """Return cached, unused pinned host memory to the driver."""
    _library().tp_musa_empty_host_cache()


def set_per_process_memory_fraction(fraction: float, device=None) -> None:
    rc = _library().tp_musa_set_memory_fraction(_index(device), float(fraction))
    if rc != 0:
        msg = _library().tp_musa_last_error()
        raise RuntimeError(
            msg.decode("utf-8", "replace") if msg else "set_memory_fraction failed"
        )


def get_per_process_memory_fraction(device=None) -> float:
    return float(_library().tp_musa_get_memory_fraction(_index(device)))


def get_allocator_backend() -> str:
    """Return ``'native_vmm'`` when expandable segments are active, else ``'native'``."""
    return "native_vmm" if _library().tp_musa_get_expandable_segments() else "native"


def caching_allocator_alloc(size: int, device=None, stream=None) -> int:
    """Allocate a raw caching-allocator block via ``tp_musa_raw_alloc``."""
    del stream
    nbytes = int(size)
    if nbytes <= 0:
        return 0
    ptr = _library().tp_musa_raw_alloc(ctypes.c_size_t(nbytes), _index(device))
    if not ptr:
        msg = _library().tp_musa_last_error()
        raise RuntimeError(
            msg.decode("utf-8", "replace") if msg else "caching_allocator_alloc failed"
        )
    return int(ptr)


def caching_allocator_delete(pointer: int) -> None:
    """Release a raw block returned by :func:`caching_allocator_alloc`."""
    addr = int(pointer)
    if addr:
        _library().tp_musa_raw_delete(ctypes.c_void_p(addr))


def flush_launches(device=None) -> None:
    """Flush any pending MUSA work launches on ``device``."""
    _library().tp_musa_flush_launches(_index(device))


def memory_snapshot(device=None) -> dict:
    raw = _library().tp_musa_memory_snapshot(_index(device))
    return json.loads(raw.decode("utf-8", "replace") if raw else "{}")


def memory_summary(device=None) -> str:
    idx = _index(device)
    st = memory_stats(idx)
    mib = 1024.0 * 1024.0
    lines = [
        f"|=== MUSA Memory Summary (device {idx}) ===|",
        f"  Allocated:      {st['allocated_bytes'] / mib:10.2f} MiB "
        f"(peak {st['peak_allocated_bytes'] / mib:.2f} MiB)",
        f"  Reserved:       {st['reserved_bytes'] / mib:10.2f} MiB "
        f"(peak {st['peak_reserved_bytes'] / mib:.2f} MiB)",
        f"  Active:         {st['active_bytes'] / mib:10.2f} MiB",
        f"  Inactive split: {st['inactive_split_bytes'] / mib:10.2f} MiB",
        f"  Segments/Blks:  {st['segment_count']} / {st['block_count']}",
        f"  Retries / OOMs: {st['num_alloc_retries']} / {st['num_ooms']}",
    ]
    return "\n".join(lines)


def record_stream(tensor: tp.Tensor, s: Stream | None = None) -> None:
    """Mark ``tensor``'s base storage as used on ``s`` to prevent premature reuse."""
    if tensor.device.type != "musa":
        raise TypeError(
            f"record_stream() expects a musa tensor, got {tensor.device.type}"
        )
    target = current_stream(tensor.device) if s is None else s
    ptr = int(tensor.data_ptr())
    if ptr:
        base = ptr - int(tensor.storage_offset()) * int(tensor.element_size())
        _library().tp_musa_record_stream(
            ctypes.c_size_t(base), ctypes.c_void_p(target.musa_stream)
        )


def is_pinned(tensor: tp.Tensor) -> bool:
    if tensor.device.type != "cpu":
        return False
    ptr = int(tensor.data_ptr())
    return bool(ptr and _library().tp_musa_is_pinned_ptr(ctypes.c_size_t(ptr)))


def pin_memory(tensor: tp.Tensor) -> tp.Tensor:
    """Copy a CPU tensor into MUSA page-locked (pinned) host memory."""
    return tp.ops.tp.pin_memory(tensor)


def mem_get_info(device=None) -> tuple[int, int]:
    """(free, total) bytes on the device, as the driver reports them."""
    return tuple(tp._C._accelerator_getMemoryInfo(_index(device)))


def is_vmm_supported(device=None) -> bool:
    """Whether MUSA Virtual Memory Management (expandable_segments) is supported."""
    return bool(_library().tp_musa_is_vmm_supported(_index(device)))


def set_allocator_settings(*, expandable_segments: bool | None = None) -> None:
    """Configure CachingAllocator runtime behavior (e.g. VMM expandable_segments)."""
    if expandable_segments is not None:
        _library().tp_musa_set_expandable_segments(1 if expandable_segments else 0)


def get_allocator_settings() -> dict:
    """Return active CachingAllocator configuration."""
    return {
        "expandable_segments": bool(_library().tp_musa_get_expandable_segments()),
    }


class _MusaMatmulBackend:
    """``tp.backends.musa.matmul`` live C++ TF32 control."""

    @property
    def allow_tf32(self) -> bool:
        return bool(_library().tp_musa_allow_tf32_blas())

    @allow_tf32.setter
    def allow_tf32(self, enabled: bool) -> None:
        _library().tp_musa_set_allow_tf32_blas(1 if enabled else 0)


class _MusaMudnnBackend:
    """``tp.backends.musa.mudnn`` live C++ TF32 control."""

    @property
    def allow_tf32(self) -> bool:
        return bool(_library().tp_musa_allow_tf32_dnn())

    @allow_tf32.setter
    def allow_tf32(self, enabled: bool) -> None:
        _library().tp_musa_set_allow_tf32_dnn(1 if enabled else 0)


class _MusaBackendNamespace:
    """Live C++-backed namespace mounted at ``tp.backends.musa``."""

    matmul = _MusaMatmulBackend()
    mudnn = _MusaMudnnBackend()

    @staticmethod
    def is_built() -> bool:
        return True

    @staticmethod
    def flash_sdp_enabled() -> bool:
        return bool(_library().tp_musa_flash_sdp_enabled())

    @staticmethod
    def enable_flash_sdp(enabled: bool) -> None:
        _library().tp_musa_set_flash_sdp_enabled(1 if enabled else 0)

    @staticmethod
    def mem_efficient_sdp_enabled() -> bool:
        return bool(_library().tp_musa_mem_efficient_sdp_enabled())

    @staticmethod
    def enable_mem_efficient_sdp(enabled: bool) -> None:
        _library().tp_musa_set_mem_efficient_sdp_enabled(1 if enabled else 0)

    @staticmethod
    def math_sdp_enabled() -> bool:
        return bool(_library().tp_musa_math_sdp_enabled())

    @staticmethod
    def enable_math_sdp(enabled: bool) -> None:
        _library().tp_musa_set_math_sdp_enabled(1 if enabled else 0)


musa_backend = _MusaBackendNamespace()

# If ``tensorplay_musa.load()`` ran via autoload while this module was mid-import,
# finish mounting ``tp.backends.musa`` now that ``musa_backend`` is defined.
from . import is_loaded as _is_musa_loaded  # noqa: E402

if _is_musa_loaded() and hasattr(tp, "backends") and not hasattr(tp.backends, "musa"):
    tp.backends.musa = musa_backend
