"""Moore Threads MUSA device backend for TensorPlay (MTT S4000 mp_22 / S5000 mp_31+).

Fills TensorPlay's out-of-tree ``PrivateUse1`` device slot via StableABI v1.0
with zero core patches and zero eager ``torch`` / ``triton`` imports on
startup.
"""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import json
import os
import threading
from typing import Any, Iterator

from . import _build, utils
from .utils import load_custom_ops, resolve_symbol

__all__ = [
    "available",
    "compiler",
    "count_host_fallbacks",
    "distributed",
    "forbid_host_fallbacks",
    "get_forbid_host_fallback",
    "get_host_fallback_count",
    "get_host_fallback_report",
    "is_loaded",
    "library",
    "load",
    "load_custom_ops",
    "mega_ops",
    "musa_home",
    "ops",
    "reset_host_fallback_count",
    "resolve_symbol",
    "set_forbid_host_fallback",
    "set_host_fallback_counting",
    "utils",
]
__version__ = "0.3.0"

_LOCK = threading.RLock()
_LIB: ctypes.CDLL | None = None


def musa_home() -> str:
    """Root of the MUSA SDK the backend builds against."""
    return _build.musa_home()


def available() -> bool:
    """Whether the MUSA SDK is installed in this environment."""
    return _build.available()


def is_loaded() -> bool:
    """Whether the native MUSA backend shared library is loaded."""
    return _LIB is not None


def _library() -> ctypes.CDLL:
    if _LIB is None:
        raise RuntimeError(
            "the MUSA backend is not loaded; call tensorplay_musa.load()"
        )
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

    # Init / Device / Arch Caps / P2P
    lib.tp_musa_init.argtypes = []
    lib.tp_musa_init.restype = c_int
    lib.tp_musa_shutdown.argtypes = []
    lib.tp_musa_shutdown.restype = None
    lib.tp_musa_device_count.argtypes = []
    lib.tp_musa_device_count.restype = c_int
    lib.tp_musa_last_error.argtypes = []
    lib.tp_musa_last_error.restype = c_char_p

    lib.tp_musa_device_properties.argtypes = [
        c_int,
        c_char_p,
        c_int,
        ctypes.POINTER(c_int64),
    ]
    lib.tp_musa_device_properties.restype = c_int
    lib.tp_musa_arch_caps.argtypes = [c_int, ctypes.POINTER(c_int64)]
    lib.tp_musa_arch_caps.restype = c_int
    lib.tp_musa_can_device_access_peer.argtypes = [c_int, c_int]
    lib.tp_musa_can_device_access_peer.restype = c_int
    lib.tp_musa_enable_peer_access.argtypes = [c_int, c_int]
    lib.tp_musa_enable_peer_access.restype = c_int

    # Precision & SDP Controls
    lib.tp_musa_allow_tf32_blas.argtypes = []
    lib.tp_musa_allow_tf32_blas.restype = c_int
    lib.tp_musa_set_allow_tf32_blas.argtypes = [c_int]
    lib.tp_musa_set_allow_tf32_blas.restype = None
    lib.tp_musa_allow_tf32_dnn.argtypes = []
    lib.tp_musa_allow_tf32_dnn.restype = c_int
    lib.tp_musa_set_allow_tf32_dnn.argtypes = [c_int]
    lib.tp_musa_set_allow_tf32_dnn.restype = None
    lib.tp_musa_flash_sdp_enabled.argtypes = []
    lib.tp_musa_flash_sdp_enabled.restype = c_int
    lib.tp_musa_set_flash_sdp_enabled.argtypes = [c_int]
    lib.tp_musa_set_flash_sdp_enabled.restype = None
    lib.tp_musa_mem_efficient_sdp_enabled.argtypes = []
    lib.tp_musa_mem_efficient_sdp_enabled.restype = c_int
    lib.tp_musa_set_mem_efficient_sdp_enabled.argtypes = [c_int]
    lib.tp_musa_set_mem_efficient_sdp_enabled.restype = None
    lib.tp_musa_math_sdp_enabled.argtypes = []
    lib.tp_musa_math_sdp_enabled.restype = c_int
    lib.tp_musa_set_math_sdp_enabled.argtypes = [c_int]
    lib.tp_musa_set_math_sdp_enabled.restype = None

    # Host-Fallback Auditor
    lib.tp_musa_set_host_fallback_counting.argtypes = [c_int]
    lib.tp_musa_set_host_fallback_counting.restype = None
    lib.tp_musa_get_host_fallback_count.argtypes = []
    lib.tp_musa_get_host_fallback_count.restype = c_int64
    lib.tp_musa_reset_host_fallback_count.argtypes = []
    lib.tp_musa_reset_host_fallback_count.restype = None
    lib.tp_musa_get_host_fallback_report_json.argtypes = []
    lib.tp_musa_get_host_fallback_report_json.restype = c_char_p
    lib.tp_musa_set_forbid_host_fallback.argtypes = [c_int]
    lib.tp_musa_set_forbid_host_fallback.restype = None
    lib.tp_musa_get_forbid_host_fallback.argtypes = []
    lib.tp_musa_get_forbid_host_fallback.restype = c_int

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
    lib.tp_musa_stream_destroy.restype = None
    lib.tp_musa_stream_query.argtypes = [c_void_p]
    lib.tp_musa_stream_query.restype = c_int
    lib.tp_musa_stream_synchronize.argtypes = [c_void_p, c_int]
    lib.tp_musa_stream_synchronize.restype = c_int
    lib.tp_musa_stream_wait_event.argtypes = [c_void_p, c_void_p, c_int]
    lib.tp_musa_stream_wait_event.restype = c_int

    lib.tp_musa_event_create.argtypes = [c_int, c_int, c_int, c_int]
    lib.tp_musa_event_create.restype = c_void_p
    lib.tp_musa_event_destroy.argtypes = [c_void_p]
    lib.tp_musa_event_destroy.restype = None
    lib.tp_musa_event_record.argtypes = [c_void_p, c_void_p, c_int]
    lib.tp_musa_event_record.restype = c_int
    lib.tp_musa_event_synchronize.argtypes = [c_void_p]
    lib.tp_musa_event_synchronize.restype = c_int
    lib.tp_musa_event_query.argtypes = [c_void_p]
    lib.tp_musa_event_query.restype = c_int
    lib.tp_musa_event_elapsed.argtypes = [c_void_p, c_void_p]
    lib.tp_musa_event_elapsed.restype = c_float

    # Memory / VMM / Raw RTLD_GLOBAL Allocator
    lib.tp_musa_memory_stats_ext.argtypes = [c_int, ctypes.POINTER(c_int64)]
    lib.tp_musa_memory_stats_ext.restype = None
    lib.tp_musa_reset_peak_memory_stats.argtypes = [c_int]
    lib.tp_musa_reset_peak_memory_stats.restype = None
    lib.tp_musa_empty_cache.argtypes = []
    lib.tp_musa_empty_cache.restype = None
    lib.tp_musa_empty_host_cache.argtypes = []
    lib.tp_musa_empty_host_cache.restype = None
    lib.tp_musa_set_memory_fraction.argtypes = [c_int, c_double]
    lib.tp_musa_set_memory_fraction.restype = c_int
    lib.tp_musa_get_memory_fraction.argtypes = [c_int]
    lib.tp_musa_get_memory_fraction.restype = c_double
    lib.tp_musa_memory_snapshot.argtypes = [c_int]
    lib.tp_musa_memory_snapshot.restype = c_char_p
    lib.tp_musa_record_stream.argtypes = [c_size_t, c_void_p]
    lib.tp_musa_record_stream.restype = None
    lib.tp_musa_is_pinned_ptr.argtypes = [c_size_t]
    lib.tp_musa_is_pinned_ptr.restype = c_int
    lib.tp_musa_set_expandable_segments.argtypes = [c_int]
    lib.tp_musa_set_expandable_segments.restype = None
    lib.tp_musa_get_expandable_segments.argtypes = []
    lib.tp_musa_get_expandable_segments.restype = c_int
    lib.tp_musa_is_vmm_supported.argtypes = [c_int]
    lib.tp_musa_is_vmm_supported.restype = c_int

    lib.tp_musa_raw_alloc.argtypes = [c_size_t, c_int]
    lib.tp_musa_raw_alloc.restype = c_void_p
    lib.tp_musa_raw_delete.argtypes = [c_void_p]
    lib.tp_musa_raw_delete.restype = None
    lib.tp_musa_flush_launches.argtypes = [c_int]
    lib.tp_musa_flush_launches.restype = None

    # Direct C Ops (Varlen FlashAttention, muSPARSE CSR SpMM, Fused Conv)
    lib.tp_musa_flash_attn_varlen_fwd.argtypes = [
        c_int,
        c_int,
        c_int64,
        c_int64,
        c_int64,
        c_int64,
        c_int64,
        c_int64,
        c_int64,
        c_double,
        c_int,
        c_int,
        c_size_t,
        c_size_t,
        c_size_t,
        c_size_t,
        c_size_t,
        c_size_t,
        c_size_t,
    ]
    lib.tp_musa_flash_attn_varlen_fwd.restype = c_int
    lib.tp_musa_flash_attn_varlen_bwd.argtypes = [
        c_int,
        c_int,
        c_int64,
        c_int64,
        c_int64,
        c_int64,
        c_int64,
        c_int64,
        c_int64,
        c_double,
        c_int,
        c_size_t,
        c_size_t,
        c_size_t,
        c_size_t,
        c_size_t,
        c_size_t,
        c_size_t,
        c_size_t,
        c_size_t,
        c_size_t,
        c_size_t,
    ]
    lib.tp_musa_flash_attn_varlen_bwd.restype = c_int
    lib.tp_musa_csr_spmm.argtypes = [
        c_int,
        c_int64,
        c_int64,
        c_int64,
        c_int64,
        c_int,
        c_int,
        c_size_t,
        c_size_t,
        c_size_t,
        c_size_t,
        c_size_t,
    ]
    lib.tp_musa_csr_spmm.restype = c_int
    lib.tp_musa_conv2d_fused_algo.argtypes = [
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_double,
        c_int64,
        c_int64,
        c_int64,
        c_int64,
        c_int64,
        c_int64,
        c_int64,
        c_int64,
        c_int64,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_size_t,
        c_size_t,
        c_size_t,
        c_size_t,
        c_size_t,
    ]
    lib.tp_musa_conv2d_fused_algo.restype = c_int

    # MUSA Graphs & MemPool (multi-instance only)
    lib.tp_musa_capture_last_error.argtypes = []
    lib.tp_musa_capture_last_error.restype = c_char_p
    lib.tp_musa_graph_pool_handle.argtypes = []
    lib.tp_musa_graph_pool_handle.restype = c_uint64
    lib.tp_musa_graph_pool_use_count.argtypes = [c_int, c_uint64]
    lib.tp_musa_graph_pool_use_count.restype = c_int64
    lib.tp_musa_graph_create.argtypes = []
    lib.tp_musa_graph_create.restype = c_void_p
    lib.tp_musa_graph_destroy.argtypes = [c_void_p]
    lib.tp_musa_graph_destroy.restype = None
    lib.tp_musa_graph_ready.argtypes = [c_void_p]
    lib.tp_musa_graph_ready.restype = c_int
    lib.tp_musa_graph_pool.argtypes = [c_void_p]
    lib.tp_musa_graph_pool.restype = c_uint64
    lib.tp_musa_graph_stats.argtypes = [c_void_p, ctypes.POINTER(c_int64)]
    lib.tp_musa_graph_stats.restype = None
    lib.tp_musa_graph_capture_begin.argtypes = [
        c_void_p,
        c_int,
        c_void_p,
        c_uint64,
        c_int,
    ]
    lib.tp_musa_graph_capture_begin.restype = c_int
    lib.tp_musa_graph_capture_end.argtypes = [c_void_p]
    lib.tp_musa_graph_capture_end.restype = c_int
    lib.tp_musa_graph_replay.argtypes = [c_void_p, c_void_p]
    lib.tp_musa_graph_replay.restype = c_int
    lib.tp_musa_graph_reset.argtypes = [c_void_p]
    lib.tp_musa_graph_reset.restype = c_int

    # RNG
    lib.tp_musa_manual_seed.argtypes = [c_int, c_uint64]
    lib.tp_musa_manual_seed.restype = None
    lib.tp_musa_manual_seed_all.argtypes = [c_uint64]
    lib.tp_musa_manual_seed_all.restype = None
    lib.tp_musa_initial_seed.argtypes = [c_int]
    lib.tp_musa_initial_seed.restype = c_uint64
    lib.tp_musa_get_rng_state.argtypes = [c_int, ctypes.POINTER(c_uint64)]
    lib.tp_musa_get_rng_state.restype = None
    lib.tp_musa_set_rng_state.argtypes = [c_int, c_uint64, c_uint64]
    lib.tp_musa_set_rng_state.restype = None


def _tensor_record_stream(self, stream) -> None:
    """Marks the tensor's storage as in use on ``stream``."""
    from . import runtime

    runtime.record_stream(self, stream)


def _patch_optim_for_musa() -> None:
    """Register ``musa`` in TensorPlay's foreach/fused/capturable and fused-norm allowlists."""
    try:
        from tensorplay.nn import functional as _nn_functional

        fused_rms_devs = getattr(_nn_functional, "_FUSED_RMS_NORM_DEVICES", None)
        if isinstance(fused_rms_devs, frozenset) and "musa" not in fused_rms_devs:
            _nn_functional._FUSED_RMS_NORM_DEVICES = fused_rms_devs | frozenset(
                ("musa", "privateuse1")
            )
    except Exception:
        pass

    try:
        from tensorplay.optim import adam as _adam_mod
        from tensorplay.optim import optimizer as _opt_mod
        from tensorplay.utils import _foreach_utils
    except Exception:
        return

    if getattr(_foreach_utils, "_musa_patched", False):
        return
    _foreach_utils._musa_patched = True

    orig_foreach = _foreach_utils._get_foreach_kernels_supported_devices
    orig_fused = _foreach_utils._get_fused_kernels_supported_devices
    orig_capturable = _opt_mod._get_capturable_supported_devices

    def _foreach_devices() -> list[str]:
        devs = list(orig_foreach())
        if "musa" not in devs:
            devs.append("musa")
        return devs

    def _fused_devices() -> list[str]:
        devs = list(orig_fused())
        if "musa" not in devs:
            devs.append("musa")
        return devs

    def _capturable_devices(supports_xla: bool = True) -> list[str]:
        devs = list(orig_capturable(supports_xla))
        if "musa" not in devs:
            devs.append("musa")
        return devs

    _foreach_utils._get_foreach_kernels_supported_devices = _foreach_devices
    _foreach_utils._get_fused_kernels_supported_devices = _fused_devices
    _opt_mod._get_foreach_kernels_supported_devices = _foreach_devices
    _opt_mod._get_fused_kernels_supported_devices = _fused_devices
    _opt_mod._get_capturable_supported_devices = _capturable_devices
    _adam_mod._get_capturable_supported_devices = _capturable_devices

    try:
        from tensorplay.optim import swa_utils as _swa_mod

        _swa_mod._get_foreach_kernels_supported_devices = _foreach_devices
    except Exception:
        pass


def load(verbose: bool = False) -> None:
    """Load (or build once) the native MUSA backend and register ``musa``."""
    global _LIB
    with _LOCK:
        if _LIB is not None:
            return
        import tensorplay as tp

        lib = _build.build(verbose=verbose)
        _configure_c_api(lib)
        if lib.tp_musa_init() != 0:
            err = lib.tp_musa_last_error()
            detail = err.decode("utf-8", "replace") if err else "unknown error"
            raise RuntimeError(f"initializing the MUSA backend failed: {detail}")
        _LIB = lib
        atexit.register(lib.tp_musa_shutdown)

        tp.utils.rename_privateuse1_backend("musa")
        try:
            tp.utils.generate_methods_for_privateuse1_backend()
        except RuntimeError:
            pass

        from . import runtime

        if not hasattr(tp, "musa"):
            tp._register_device_module("musa", runtime)
        if not hasattr(tp.Tensor, "record_stream"):
            tp.Tensor.record_stream = _tensor_record_stream
        backend_ns = getattr(runtime, "musa_backend", None)
        if hasattr(tp, "backends") and backend_ns is not None:
            tp.backends.musa = backend_ns

        from . import distributed as _distributed

        reg_dist = getattr(_distributed, "register", None)
        if callable(reg_dist):
            reg_dist()

        from .compiler.backend import register as _register_compiler_backend
        from .compiler.stax_musa import (
            register_stax_musa_backend as _register_stax_musa_backend,
        )

        _register_compiler_backend()
        _register_stax_musa_backend(eager=False)
        _patch_optim_for_musa()

        from . import mega_ops as _mega_ops

        reg_mega = getattr(_mega_ops, "register_mega_backend", None)
        if callable(reg_mega):
            reg_mega()

        custom = os.environ.get("TP_MUSA_CUSTOM_OPS")
        if custom:
            load_custom_ops(
                *(path for path in custom.split(":") if path), verbose=verbose
            )


def set_host_fallback_counting(enabled: bool = True) -> None:
    """Enable or disable per-operator counting of MUSA host fallbacks."""
    _library().tp_musa_set_host_fallback_counting(1 if enabled else 0)


def reset_host_fallback_count() -> None:
    """Reset the MUSA host-fallback counters."""
    _library().tp_musa_reset_host_fallback_count()


def get_host_fallback_count() -> int:
    """Return total host-fallback invocations recorded since last reset."""
    return int(_library().tp_musa_get_host_fallback_count())


def get_host_fallback_report() -> dict[str, Any]:
    """Return ``{'total': int, 'ops': {op_name: count}}`` from the C++ auditor."""
    raw = _library().tp_musa_get_host_fallback_report_json()
    if not raw:
        return {"total": 0, "ops": {}}
    return json.loads(raw.decode("utf-8", "replace"))


def set_forbid_host_fallback(forbid: bool = True) -> None:
    """When enabled, any MUSA host fallback raises immediately."""
    _library().tp_musa_set_forbid_host_fallback(1 if forbid else 0)


def get_forbid_host_fallback() -> bool:
    """Return True if host fallbacks are currently forbidden."""
    return bool(_library().tp_musa_get_forbid_host_fallback())


@contextlib.contextmanager
def count_host_fallbacks() -> Iterator[dict[str, int]]:
    """Context manager yielding a dict mapping fallback op names to counts."""
    import tensorplay as tp

    counts: dict[str, int] = {}
    reset_host_fallback_count()
    set_host_fallback_counting(True)
    tp_counter = getattr(tp.utils, "count_host_fallbacks", None)
    if callable(tp_counter):
        with tp_counter() as core_counts:
            try:
                yield counts
            finally:
                set_host_fallback_counting(False)
                report = get_host_fallback_report()
                merged = dict(report.get("ops", {}))
                for k, v in core_counts.items():
                    merged[k] = merged.get(k, 0) + int(v)
                counts.update(merged)
    else:
        try:
            yield counts
        finally:
            set_host_fallback_counting(False)
            counts.update(get_host_fallback_report().get("ops", {}))


@contextlib.contextmanager
def forbid_host_fallbacks(enabled: bool = True) -> Iterator[None]:
    """Context manager enforcing zero MUSA host fallbacks within the block."""
    prev = get_forbid_host_fallback()
    set_forbid_host_fallback(enabled)
    try:
        yield
    finally:
        set_forbid_host_fallback(prev)


def _autoload() -> None:
    """``tensorplay.backends`` entry point: load when the MUSA SDK is present."""
    if available():
        load()


def __getattr__(name: str):
    if name in ("compiler", "distributed", "library", "mega_ops", "ops", "runtime"):
        import importlib

        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
