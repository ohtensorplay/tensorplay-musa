"""Moore Threads MUSA device backend for TensorPlay.

The backend fills TensorPlay's out-of-tree device slot: memory comes from the
MUSA runtime through a caching allocator, matrix products run on muBLAS,
neural-network layers run on muDNN, and every operator without a native
kernel runs on the host through the generic fallback.  The device is named
``"musa"``::

    import tensorplay as tp
    import tensorplay_musa

    x = tp.randn(64, 64, device="musa")
    y = (x @ x).relu().sum()

The native part compiles against the installed MUSA SDK the first time it is
loaded (``$MUSA_HOME``, default ``/usr/local/musa``) and is cached under
``~/.cache/tensorplay_extensions``.
"""

from __future__ import annotations

import ctypes
import os
import threading

from . import _build

__all__ = ["is_loaded", "load", "musa_home", "available"]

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


def load(verbose: bool = False) -> None:
    """Build (once) and load the native backend, then name the device."""
    global _LIB
    with _LOCK:
        if _LIB is not None:
            return
        import tensorplay as tp

        lib = _build.build(verbose=verbose)
        lib.tp_musa_init.restype = ctypes.c_int
        if lib.tp_musa_init() != 0:
            raise RuntimeError("registering the MUSA host fallbacks failed")
        lib.tp_musa_device_count.restype = ctypes.c_int
        lib.tp_musa_memory_stats.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
        lib.tp_musa_reset_peak_memory_stats.argtypes = [ctypes.c_int]
        lib.tp_musa_empty_cache.argtypes = []
        lib.tp_musa_last_error.restype = ctypes.c_char_p
        lib.tp_musa_capture_last_error.restype = ctypes.c_char_p
        lib.tp_musa_capture_ready.restype = ctypes.c_int
        lib.tp_musa_capture_stats.argtypes = [ctypes.POINTER(ctypes.c_int64)]
        for _capture_fn in (
            lib.tp_musa_capture_begin,
            lib.tp_musa_capture_end,
            lib.tp_musa_capture_invoke,
        ):
            _capture_fn.argtypes = [ctypes.c_int]
            _capture_fn.restype = ctypes.c_int
        lib.tp_musa_capture_reset.argtypes = []
        lib.tp_musa_capture_reset.restype = ctypes.c_int
        _LIB = lib

        tp.utils.rename_privateuse1_backend("musa")
        tp.utils.generate_methods_for_privateuse1_backend()
        from . import runtime

        tp._register_device_module("musa", runtime)

        from . import distributed as _distributed

        _distributed.register()


def _autoload() -> None:
    """``tensorplay.backends`` entry point: load when the SDK is present."""
    if available():
        load()