"""Moore Threads MUSA device backend for TensorPlay."""

from __future__ import annotations

import atexit
import ctypes
import os
import threading

from . import _build, utils
from .utils import load_custom_ops, resolve_symbol

__all__ = [
    "available",
    "is_loaded",
    "library",
    "load",
    "load_custom_ops",
    "musa_home",
    "ops",
    "resolve_symbol",
    "transfer_to_musa",
    "utils",
]
__version__ = "0.2.0"

_LOCK = threading.Lock()
_LIB: ctypes.CDLL | None = None


def musa_home() -> str:
    """Root of the MUSA SDK the backend builds against."""
    return _build.musa_home()


def available() -> bool:
    """Whether the MUSA SDK is installed in this environment."""
    return _build.available()


def is_loaded() -> bool:
    return _LIB is not None


def _library() -> ctypes.CDLL:
    if _LIB is None:
        raise RuntimeError("the MUSA backend is not loaded; call tensorplay_musa.load()")
    return _LIB


def _configure_c_api(lib: ctypes.CDLL) -> None:
    c_void_p = ctypes.c_void_p
    c_int = ctypes.c_int
    c_int64 = ctypes.c_int64
    c_uint64 = ctypes.c_uint64
    c_size_t = ctypes.c_size_t
    c_double = ctypes.c_double
    c_float = ctypes.c_float
    c_char_p = ctypes.c_char_p

    lib.tp_musa_init.restype = c_int
    lib.tp_musa_device_count.restype = c_int
    lib.tp_musa_last_error.restype = c_char_p

    # Device properties & peer access & TF32
    lib.tp_musa_device_properties.argtypes = [c_int, c_char_p, c_int, ctypes.POINTER(c_int64)]
    lib.tp_musa_device_properties.restype = c_int
    lib.tp_musa_can_device_access_peer.argtypes = [c_int, c_int]
    lib.tp_musa_can_device_access_peer.restype = c_int
    lib.tp_musa_enable_peer_access.argtypes = [c_int, c_int]
    lib.tp_musa_enable_peer_access.restype = c_int
    lib.tp_musa_allow_tf32_blas.restype = c_int
    lib.tp_musa_set_allow_tf32_blas.argtypes = [c_int]
    lib.tp_musa_allow_tf32_dnn.restype = c_int
    lib.tp_musa_set_allow_tf32_dnn.argtypes = [c_int]

    # Streams & Events
    lib.tp_musa_default_stream.argtypes = [c_int]
    lib.tp_musa_default_stream.restype = c_void_p
    lib.tp_musa_current_stream.argtypes = [c_int]
    lib.tp_musa_current_stream.restype = c_void_p
    lib.tp_musa_set_current_stream.argtypes = [c_int, c_void_p]
    lib.tp_musa_set_current_stream.restype = c_void_p
    lib.tp_musa_stream_create.argtypes = [c_int, c_int]
    lib.tp_musa_stream_create.restype = c_void_p
    lib.tp_musa_stream_destroy.argtypes = [c_void_p, c_int]
    lib.tp_musa_stream_query.argtypes = [c_void_p]
    lib.tp_musa_stream_query.restype = c_int
    lib.tp_musa_stream_synchronize.argtypes = [c_void_p, c_int]
    lib.tp_musa_stream_synchronize.restype = c_int
    lib.tp_musa_stream_wait_event.argtypes = [c_void_p, c_void_p, c_int]
    lib.tp_musa_stream_wait_event.restype = c_int

    lib.tp_musa_event_create.argtypes = [c_int, c_int, c_int, c_int]
    lib.tp_musa_event_create.restype = c_void_p
    lib.tp_musa_event_destroy.argtypes = [c_void_p]
    lib.tp_musa_event_record.argtypes = [c_void_p, c_void_p, c_int]
    lib.tp_musa_event_record.restype = c_int
    lib.tp_musa_event_synchronize.argtypes = [c_void_p]
    lib.tp_musa_event_synchronize.restype = c_int
    lib.tp_musa_event_query.argtypes = [c_void_p]
    lib.tp_musa_event_query.restype = c_int
    lib.tp_musa_event_elapsed.argtypes = [c_void_p, c_void_p]
    lib.tp_musa_event_elapsed.restype = c_float

    # Memory & Allocator
    lib.tp_musa_memory_stats.argtypes = [c_int, ctypes.POINTER(c_int64)]
    lib.tp_musa_memory_stats_ext.argtypes = [c_int, ctypes.POINTER(c_int64)]
    lib.tp_musa_reset_peak_memory_stats.argtypes = [c_int]
    lib.tp_musa_empty_cache.argtypes = []
    lib.tp_musa_empty_host_cache.argtypes = []
    lib.tp_musa_set_memory_fraction.argtypes = [c_int, c_double]
    lib.tp_musa_set_memory_fraction.restype = c_int
    lib.tp_musa_get_memory_fraction.argtypes = [c_int]
    lib.tp_musa_get_memory_fraction.restype = c_double
    lib.tp_musa_memory_snapshot.argtypes = [c_int]
    lib.tp_musa_memory_snapshot.restype = c_char_p
    lib.tp_musa_record_stream.argtypes = [c_size_t, c_void_p]
    lib.tp_musa_is_pinned_ptr.argtypes = [c_size_t]
    lib.tp_musa_is_pinned_ptr.restype = c_int
    lib.tp_musa_set_expandable_segments.argtypes = [c_int]
    lib.tp_musa_get_expandable_segments.restype = c_int
    lib.tp_musa_is_vmm_supported.argtypes = [c_int]
    lib.tp_musa_is_vmm_supported.restype = c_int

    # Varlen FlashAttention & muSPARSE CSR SpMM
    lib.tp_musa_flash_attn_varlen_fwd.argtypes = [
        c_int, c_int, c_int64, c_int64, c_int64, c_int64, c_int64, c_int64, c_int64,
        c_double, c_int, c_int, c_size_t, c_size_t, c_size_t, c_size_t, c_size_t,
        c_size_t, c_size_t,
    ]
    lib.tp_musa_flash_attn_varlen_fwd.restype = c_int
    lib.tp_musa_flash_attn_varlen_bwd.argtypes = [
        c_int, c_int, c_int64, c_int64, c_int64, c_int64, c_int64, c_int64, c_int64,
        c_double, c_int, c_size_t, c_size_t, c_size_t, c_size_t, c_size_t, c_size_t,
        c_size_t, c_size_t, c_size_t, c_size_t, c_size_t,
    ]
    lib.tp_musa_flash_attn_varlen_bwd.restype = c_int
    lib.tp_musa_csr_spmm.argtypes = [
        c_int, c_int64, c_int64, c_int64, c_int64, c_int, c_int,
        c_size_t, c_size_t, c_size_t, c_size_t, c_size_t,
    ]
    lib.tp_musa_csr_spmm.restype = c_int
    lib.tp_musa_conv2d_fused_algo.argtypes = [
        c_int, c_int, c_int, c_int, c_int, c_double,
        c_int64, c_int64, c_int64, c_int64, c_int64, c_int64, c_int64, c_int64, c_int64,
        c_int, c_int, c_int, c_int, c_int, c_int, c_int,
        c_size_t, c_size_t, c_size_t, c_size_t, c_size_t,
    ]
    lib.tp_musa_conv2d_fused_algo.restype = c_int

    # Graphs (multi-instance + legacy)
    lib.tp_musa_capture_last_error.restype = c_char_p
    lib.tp_musa_capture_ready.restype = c_int
    lib.tp_musa_capture_stats.argtypes = [ctypes.POINTER(c_int64)]
    for _fn in (lib.tp_musa_capture_begin, lib.tp_musa_capture_end, lib.tp_musa_capture_invoke):
        _fn.argtypes = [c_int]
        _fn.restype = c_int
    lib.tp_musa_capture_reset.argtypes = []
    lib.tp_musa_capture_reset.restype = c_int

    lib.tp_musa_graph_pool_handle.argtypes = []
    lib.tp_musa_graph_pool_handle.restype = c_uint64
    lib.tp_musa_graph_create.argtypes = []
    lib.tp_musa_graph_create.restype = c_void_p
    lib.tp_musa_graph_destroy.argtypes = [c_void_p]
    lib.tp_musa_graph_ready.argtypes = [c_void_p]
    lib.tp_musa_graph_ready.restype = c_int
    lib.tp_musa_graph_pool.argtypes = [c_void_p]
    lib.tp_musa_graph_pool.restype = c_uint64
    lib.tp_musa_graph_stats.argtypes = [c_void_p, ctypes.POINTER(c_int64)]
    lib.tp_musa_graph_capture_begin.argtypes = [c_void_p, c_int, c_void_p, c_uint64, c_int]
    lib.tp_musa_graph_capture_begin.restype = c_int
    lib.tp_musa_graph_capture_end.argtypes = [c_void_p]
    lib.tp_musa_graph_capture_end.restype = c_int
    lib.tp_musa_graph_replay.argtypes = [c_void_p, c_void_p]
    lib.tp_musa_graph_replay.restype = c_int
    lib.tp_musa_graph_reset.argtypes = [c_void_p]
    lib.tp_musa_graph_reset.restype = c_int

    # RNG
    lib.tp_musa_manual_seed.argtypes = [c_int, c_uint64]
    lib.tp_musa_manual_seed_all.argtypes = [c_uint64]
    lib.tp_musa_initial_seed.argtypes = [c_int]
    lib.tp_musa_initial_seed.restype = c_uint64
    lib.tp_musa_get_rng_state.argtypes = [c_int, ctypes.POINTER(c_uint64)]
    lib.tp_musa_set_rng_state.argtypes = [c_int, c_uint64, c_uint64]

    # Shutdown
    lib.tp_musa_shutdown.argtypes = []
    lib.tp_musa_shutdown.restype = None


def load(verbose: bool = False) -> None:
    """Build (once) and load the native backend, then name the device."""
    global _LIB
    with _LOCK:
        if _LIB is not None:
            return
        import tensorplay as tp

        lib = _build.build(verbose=verbose)
        _configure_c_api(lib)
        if lib.tp_musa_init() != 0:
            raise RuntimeError("registering the MUSA host fallbacks failed")
        _LIB = lib
        atexit.register(lib.tp_musa_shutdown)

        tp.utils.rename_privateuse1_backend("musa")
        tp.utils.generate_methods_for_privateuse1_backend()
        from . import runtime

        tp._register_device_module("musa", runtime)
        if hasattr(tp, "backends"):
            tp.backends.musa = runtime.musa_backend

        from . import distributed as _distributed

        _distributed.register()

        from . import compile as _compile

        _compile.register()

        custom = os.environ.get("TP_MUSA_CUSTOM_OPS")
        if custom:
            load_custom_ops(
                *(path for path in custom.split(":") if path), verbose=verbose
            )


def transfer_to_musa() -> None:
    """Redirect CUDA device calls in ``tensorplay`` to the MUSA backend."""
    from .migrate import transfer_to_musa as _transfer

    _transfer()


def _autoload() -> None:
    """``tensorplay.backends`` entry point: load when the SDK is present."""
    if available():
        load()


from . import ops as ops


def __getattr__(name: str):
    # Keep ``import tensorplay_musa`` cheap: the custom-op helpers import
    # ``tensorplay.library`` only when the caller reaches for them.
    if name == "library":
        import importlib

        module = importlib.import_module(f"{__name__}.library")
        globals()["library"] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
