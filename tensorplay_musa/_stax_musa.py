"""Official Out-of-Tree MUSA Backend Registration for Upstream TensorPlay STAX.

Mirrors `torch_musa._inductor` by plugging MUSA (`mtgpu` / `triton_musa`) cleanly
into upstream `tensorplay.compiler.backends.stax` WITHOUT modifying `tensorplay-main`:
- Registers `MusaInterface` in `stax.runtime.device_interface.INTERFACES["musa"]`.
- Registers `MUSADeviceOpOverrides` via `register_device_op_overrides("musa", ...)`.
- Registers `MUSATritonScheduling` & `MUSATritonWrapperCodegen` via
  `register_backend_for_device("musa", ...)`.
- Extends `GPU_TYPES`, `GPU_BENCHMARK_DEVICE_TYPES`, `is_gpu`, `is_big_gpu`,
  `GPU_KERNEL_BIN_EXTS["musa"] = ".mubin"`, and `triton_helpers._is_backend_active`.
"""

from __future__ import annotations

import threading
from typing import Any

import tensorplay as tp

from . import _triton_bridge

_INIT_LOCK = threading.Lock()
_STAX_MUSA_REGISTERED = False


def get_raw_stream(device_idx: int = 0) -> int:
    """Fast raw `musaStream_t` pointer getter called by STAX-generated wrappers."""
    return int(tp.musa.current_stream(device_idx).musa_stream)


class _MusaDeviceGuard:
    """Lightweight MUSA device guard context manager emitted by STAX wrappers."""

    __slots__ = ("_idx", "_prev")

    def __init__(self, device_idx: int) -> None:
        self._idx = int(device_idx)
        self._prev: int | None = None

    def __enter__(self) -> "_MusaDeviceGuard":
        if self._idx >= 0 and tp.musa.is_available():
            cur = int(tp.musa.current_device())
            if cur != self._idx:
                self._prev = cur
                tp.musa.set_device(self._idx)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._prev is not None:
            tp.musa.set_device(self._prev)
            self._prev = None


def register_stax_musa_backend() -> bool:
    """Register MUSA + Triton-MUSA (`mtgpu`) into upstream STAX.

    Returns True if Triton-MUSA (native or bridge) is active and registered.
    """
    global _STAX_MUSA_REGISTERED
    with _INIT_LOCK:
        if _STAX_MUSA_REGISTERED:
            return _triton_bridge.is_triton_musa_available()

        mode = _triton_bridge.ensure_triton_musa_installed()
        if mode == "unavailable":
            return False

        # Reset device_compiler probe cache in case it ran before the bridge installed
        try:
            from tensorplay.compiler.backends.stax.runtime import device_compiler

            device_compiler._probed = False
            device_compiler._compiler_module = None
        except Exception:
            pass

        # 1. Config: single compile thread (matches torch_musa._inductor)
        from tensorplay.compiler.backends.stax import config as stax_config

        if hasattr(stax_config, "compile_threads"):
            stax_config.compile_threads = 1

        # 2. Register MusaInterface in device_interface
        from tensorplay.compiler.backends.stax.runtime import device_interface as di_mod

        class _MusaWorker:
            @staticmethod
            def get_device_properties(device: Any = None) -> Any:
                return tp.musa.get_device_properties(device)

        class MusaInterface(di_mod.DeviceInterface):
            Worker = _MusaWorker

            def __init__(self, module: Any) -> None:
                self._module = module

            def __getattr__(self, name: str) -> Any:
                return getattr(self._module, name)

            @staticmethod
            def is_available() -> bool:
                return bool(tp.musa.is_available())

            @staticmethod
            def current_device() -> int:
                return int(tp.musa.current_device())

            @staticmethod
            def get_raw_stream(device_idx: Any) -> int:
                return get_raw_stream(int(device_idx) if device_idx is not None else 0)

            @staticmethod
            def exchange_device(device_idx: int) -> int:
                prev = int(tp.musa.current_device())
                if device_idx >= 0 and device_idx != prev:
                    tp.musa.set_device(device_idx)
                return prev

            @staticmethod
            def maybe_exchange_device(device_idx: int) -> int:
                if device_idx < 0:
                    return -1
                return MusaInterface.exchange_device(device_idx)

            @staticmethod
            def get_compute_capability(device: Any = None) -> int:
                props = tp.musa.get_device_properties(device)
                return int(props.major) * 10 + int(props.minor)

            @staticmethod
            def synchronize(device: Any = None) -> None:
                tp.musa.synchronize(device)

            @classmethod
            def get_device_properties(cls, device: Any = None) -> Any:
                return tp.musa.get_device_properties(device)

            @staticmethod
            def raise_if_triton_unavailable(device: Any = None) -> None:
                if not _triton_bridge.is_triton_musa_available():
                    raise RuntimeError("Triton-MUSA is not available on this host")

        di_mod.INTERFACES["musa"] = MusaInterface

        # 3. Extend benchmarking & utils GPU type registries
        from tensorplay.compiler.backends.stax.runtime import benchmarking as bench_mod
        from tensorplay.compiler.backends.stax import utils as stax_utils

        if "musa" not in bench_mod.GPU_BENCHMARK_DEVICE_TYPES:
            bench_mod.GPU_BENCHMARK_DEVICE_TYPES = (
                *bench_mod.GPU_BENCHMARK_DEVICE_TYPES,
                "musa",
            )

        if isinstance(stax_utils.GPU_TYPES, list) and "musa" not in stax_utils.GPU_TYPES:
            stax_utils.GPU_TYPES.append("musa")

        # Ensure `stax.ir.is_gpu` also recognizes "musa"
        try:
            from tensorplay.compiler.backends.stax import ir as stax_ir

            _orig_ir_is_gpu = stax_ir.is_gpu

            def _musa_aware_ir_is_gpu(device: Any) -> bool:
                if isinstance(device, str):
                    if device == "musa":
                        return True
                elif hasattr(device, "type") and device.type == "musa":
                    return True
                return _orig_ir_is_gpu(device)

            stax_ir.is_gpu = _musa_aware_ir_is_gpu
        except Exception:
            pass

        # 4. Patch triton_helpers & triton_heuristics for mtgpu/musa
        from tensorplay.compiler.backends.stax.runtime import triton_helpers, triton_heuristics

        _orig_is_backend_active = getattr(triton_helpers, "_is_backend_active", None)
        if callable(_orig_is_backend_active):

            def _musa_is_backend_active(name: str, backend: Any) -> bool:
                if name in ("mtgpu", "musa"):
                    return bool(tp.musa.is_available())
                return bool(_orig_is_backend_active(name, backend))

            triton_helpers._is_backend_active = _musa_is_backend_active

        if hasattr(triton_heuristics, "GPU_KERNEL_BIN_EXTS") and isinstance(
            triton_heuristics.GPU_KERNEL_BIN_EXTS, dict
        ):
            triton_heuristics.GPU_KERNEL_BIN_EXTS["musa"] = ".mubin"

        # 5. Register MUSADeviceOpOverrides
        from tensorplay.compiler.backends.stax.codegen.common import (
            DeviceOpOverrides,
            get_device_op_overrides,
            init_backend_registration,
            register_backend_for_device,
            register_device_op_overrides,
        )

        class MUSADeviceOpOverrides(DeviceOpOverrides):
            def import_get_raw_stream_as(self, name: str) -> str:
                return f"from tensorplay_musa._stax_musa import get_raw_stream as {name}"

            def set_device(self, device_idx: Any) -> str:
                return f"tp.musa.set_device({device_idx})"

            def synchronize(self) -> str:
                return "tp.musa.synchronize()"

            def device_guard(self, device_idx: Any) -> str:
                return f"tp.musa.device({device_idx})"

            def current_device_idx_expr(self) -> str:
                return "tp.musa.current_device()"

            def current_stream(self) -> str:
                return "tp.musa.current_stream()"

            def kernel_header(self) -> str:
                return "import triton"

            def kernel_driver(self) -> str:
                return "import triton"

        # Initialize built-ins first so registering "musa" isn't overwritten
        get_device_op_overrides("cpu")
        register_device_op_overrides("musa", MUSADeviceOpOverrides())

        # 6. Register MUSATritonScheduling & MUSATritonWrapperCodegen
        from tensorplay.compiler.backends.stax.codegen.triton import TritonScheduling
        from tensorplay.compiler.backends.stax.codegen.wrapper import PythonWrapperCodegen

        class MUSATritonScheduling(TritonScheduling):
            pass

        class MUSATritonWrapperCodegen(PythonWrapperCodegen):
            def write_header(self) -> None:
                super().write_header()
                self.imports.writeline("import tensorplay_musa")
                self.header.splice(
                    """
                    def empty_strided_musa(size, stride, dtype, **kwargs):
                        return tp.empty_strided(size, stride, dtype=dtype, device="musa", **kwargs)
                    """,
                    strip=True,
                )

        init_backend_registration()
        register_backend_for_device(
            "musa",
            lambda scheduling: MUSATritonScheduling(scheduling),
            MUSATritonWrapperCodegen,
        )

        _STAX_MUSA_REGISTERED = True
        return True
