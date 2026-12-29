"""Lazy Stax Gen-3 + FlagTree/Triton-MUSA (``mtgpu``) + TileLang-MUSA registration.

Zero eager ``triton`` or ``torch`` imports on ``import tensorplay`` /
``import tensorplay_musa``:

* Probes Triton-MUSA via ``importlib.util.find_spec("triton")`` and filesystem
  layout (``backends/mtgpu`` or ``backends/mthreads``) without importing
  ``triton``.
* Installs a lightweight ``sys.meta_path`` hook (:class:`_StaxLazyRegisterFinder`)
  plus a ``stax.backend._lower_stax_region`` hook so full Stax registration
  runs only on the first actual compiler invocation.
* Registers accurate live ``TargetSpec`` entries distinguishing MTT S4000
  (``mp_22``, ``warp_size=128``, no TME/SQMMA) vs MTT S5000/PH1 (``mp_31`` /
  ``mp_32``, ``warp_size=32``, TME + SQMMA + native FP8), working around
  ``tensorplay-main``'s static ``mthreads-s4000 -> mp_31`` default.
* Registers :class:`MusaInterface`, :class:`MUSADeviceOpOverrides`, and
  :class:`MUSATritonScheduling` / :class:`MUSATritonWrapperCodegen` into Stax
  Gen-3 without subprocess hacks or monkey-patching ``torch.cuda``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import importlib
import importlib.util
import os
import sys
import threading
from typing import Any

__all__ = [
    "MusaTargetProfile",
    "get_raw_stream",
    "is_tilelang_musa_available",
    "is_triton_musa_available",
    "register_stax_musa_backend",
    "resolve_live_target_spec",
]


@dataclass(frozen=True)
class MusaTargetProfile:
    """Portable MUSA target topology/capability profile (independent of Stax version)."""

    profile_id: str
    target_name: str
    arch: str
    warp_size: int
    sm_count: int
    l2_cache_bytes: int
    shared_memory_per_sm_bytes: int
    max_warps_per_sm: int
    max_threads_per_sm: int
    max_blocks_per_sm: int
    dram_bandwidth_gbps: float
    clock_mhz: float
    inter_chip_bandwidth_gbps: float
    has_fp8: bool
    has_tme: bool
    has_sqmma: bool
    notes: str = ""

    @property
    def name(self) -> str:
        return self.target_name

    @property
    def topology(self) -> "MusaTargetProfile":
        return self

_INIT_LOCK = threading.RLock()
_REGISTERED = False
_REGISTERING = False
_LAZY_HOOK_INSTALLED = False

_LAZY_TRIGGER_MODULES = frozenset(
    {
        "triton.backends.mtgpu",
        "triton.backends.mthreads",
        "triton.runtime.driver",
        "tensorplay.compiler.backends.stax.graph_lowering",
        "tensorplay.compiler.backends.stax.runtime.device_interface",
        "tensorplay.compiler.backends.stax.runtime.benchmarking",
        "tensorplay.compiler.backends.stax.codegen.triton",
    }
)


def _has_musa_triton_package() -> bool:
    """Detect Triton-MUSA (``mtgpu`` / FlagTree ``mthreads``) without importing ``triton``."""
    if (
        "triton.backends.mtgpu" in sys.modules
        or "triton.backends.mthreads" in sys.modules
    ):
        return True
    try:
        spec = importlib.util.find_spec("triton")
    except Exception:
        return False
    if spec is None:
        return False
    roots: list[str] = []
    if spec.submodule_search_locations:
        roots.extend(str(p) for p in spec.submodule_search_locations)
    elif spec.origin:
        roots.append(os.path.dirname(os.path.abspath(spec.origin)))
    for root in roots:
        for sub in ("mtgpu", "mthreads", "musa"):
            if os.path.isdir(os.path.join(root, "backends", sub)):
                return True
    return False


def is_triton_musa_available() -> bool:
    """Return True when a Triton-MUSA (``mtgpu``/``mthreads``) backend is present."""
    if os.environ.get("TP_MUSA_DISABLE_TRITON", "").strip().lower() in (
        "1",
        "true",
        "yes",
    ):
        return False
    return _has_musa_triton_package()


def is_tilelang_musa_available() -> bool:
    """Return True when TileLang with MUSA support is importable (spec-only probe)."""
    try:
        return importlib.util.find_spec("tilelang") is not None
    except Exception:
        return False


def get_raw_stream(device_idx: Any = 0) -> int:
    """Fast raw ``musaStream_t`` handle getter called by Stax wrappers."""
    import tensorplay as tp

    idx = 0 if device_idx is None else int(device_idx)
    return int(tp.musa.current_stream(idx).musa_stream)


class _MusaDeviceGuard:
    """Lightweight MUSA device guard context manager emitted by Stax wrappers."""

    __slots__ = ("_idx", "_prev")

    def __init__(self, device_idx: int) -> None:
        self._idx = int(device_idx)
        self._prev: int | None = None

    def __enter__(self) -> "_MusaDeviceGuard":
        import tensorplay as tp

        if self._idx >= 0 and tp.musa.is_available():
            cur = int(tp.musa.current_device())
            if cur != self._idx:
                self._prev = cur
                tp.musa.set_device(self._idx)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._prev is not None:
            import tensorplay as tp

            tp.musa.set_device(self._prev)
            self._prev = None


def _configure_triton_musa_env() -> None:
    """Set safe defaults for FlagTree / Triton-MUSA regalloc recovery & disk cache."""
    os.environ.setdefault("MTHREADS_REGISTER_FAILURE_RECOVERY_VERSION", "1")
    cache_dir = os.environ.get("TRITON_CACHE_DIR")
    if not cache_dir:
        xdg = os.environ.get("XDG_CACHE_HOME") or os.path.join(
            os.path.expanduser("~"), ".cache"
        )
        os.environ["TRITON_CACHE_DIR"] = os.path.join(xdg, "tensorplay_musa", "triton")


def _builtin_musa_profiles() -> dict[str, MusaTargetProfile]:
    """Built-in accurate Moore Threads S4000 (mp_22) and S5000 (mp_31/mp_32) profiles."""
    return {
        "mthreads-mp22": MusaTargetProfile(
            profile_id="mthreads-s4000",
            target_name="mthreads-mp22",
            arch="mp_22",
            warp_size=128,
            sm_count=128,
            l2_cache_bytes=32 * 1024 * 1024,
            shared_memory_per_sm_bytes=96 * 1024,
            max_warps_per_sm=16,
            max_threads_per_sm=2048,
            max_blocks_per_sm=16,
            dram_bandwidth_gbps=768.0,
            clock_mhz=1800.0,
            inter_chip_bandwidth_gbps=240.0,
            has_fp8=False,
            has_tme=False,
            has_sqmma=False,
            notes="MTT S4000 (mp_22): warpSize=128, BF16/FP16/INT8 tensor cores.",
        ),
        "mthreads-mp31": MusaTargetProfile(
            profile_id="mthreads-s5000",
            target_name="mthreads-mp31",
            arch="mp_31",
            warp_size=32,
            sm_count=128,
            l2_cache_bytes=64 * 1024 * 1024,
            shared_memory_per_sm_bytes=228 * 1024,
            max_warps_per_sm=48,
            max_threads_per_sm=1536,
            max_blocks_per_sm=24,
            dram_bandwidth_gbps=1600.0,
            clock_mhz=1900.0,
            inter_chip_bandwidth_gbps=400.0,
            has_fp8=True,
            has_tme=True,
            has_sqmma=True,
            notes="MTT S5000 / PH1 (mp_31): warpSize=32, TME, SQMMA, native FP8.",
        ),
        "mthreads-mp32": MusaTargetProfile(
            profile_id="mthreads-ph1s",
            target_name="mthreads-mp32",
            arch="mp_32",
            warp_size=32,
            sm_count=128,
            l2_cache_bytes=64 * 1024 * 1024,
            shared_memory_per_sm_bytes=228 * 1024,
            max_warps_per_sm=48,
            max_threads_per_sm=1536,
            max_blocks_per_sm=24,
            dram_bandwidth_gbps=1800.0,
            clock_mhz=2000.0,
            inter_chip_bandwidth_gbps=400.0,
            has_fp8=True,
            has_tme=True,
            has_sqmma=True,
            notes="MTT PH1S (mp_32): warpSize=32, TME, SQMMA, native FP8.",
        ),
    }


def _to_stax_target_spec(profile: MusaTargetProfile) -> Any:
    from tensorplay.compiler.backends.stax.target_registry import (
        BackendCapabilitySpec,
        DeviceTopology,
        TargetSpec,
    )

    return TargetSpec(
        topology=DeviceTopology(
            profile_id=profile.profile_id,
            target_name=profile.target_name,
            vendor="mthreads",
            backend_kind="musa",
            arch=profile.arch,
            warp_size=profile.warp_size,
            binary_ext="mubin",
            sm_count=profile.sm_count,
            l2_cache_bytes=profile.l2_cache_bytes,
            shared_memory_per_sm_bytes=profile.shared_memory_per_sm_bytes,
            max_warps_per_sm=profile.max_warps_per_sm,
            max_threads_per_sm=profile.max_threads_per_sm,
            max_blocks_per_sm=profile.max_blocks_per_sm,
            dram_bandwidth_gbps=profile.dram_bandwidth_gbps,
            clock_mhz=profile.clock_mhz,
            tensor_core_mac_per_sm_cycle=1024 if profile.has_sqmma else 512,
            inter_chip_bandwidth_gbps=profile.inter_chip_bandwidth_gbps,
        ),
        capabilities=BackendCapabilitySpec(
            smem_alloc=True,
            smem_local_ptr=True,
            async_pipe=True,
            warp_specialize=profile.has_sqmma,
            async_mma=profile.has_sqmma,
            tma_descriptor=profile.has_tme,
            cooperative_grid=True,
            device_remote_comm=True,
        ),
        sdk_env_vars=("MUSA_HOME",),
        driver_libs=("libmusa.so", "libmusart.so"),
        notes=profile.notes,
    )


def resolve_live_target_spec(device: Any = None) -> Any:
    """Resolve the active MUSA target profile/spec from live device properties.

    When running against ``tensorplay-main`` with ``stax.target_registry``,
    registers accurate ``mthreads-mp22`` / ``mthreads-mp31`` / ``mthreads-mp32``
    and live ``"musa"`` ``TargetSpec`` entries.  On older ``tensorplay`` wheels
    without ``target_registry``, returns the portable :class:`MusaTargetProfile`.
    """
    profiles = _builtin_musa_profiles()

    import tensorplay as tp

    musa_mod = getattr(tp, "musa", None)
    if musa_mod is not None and musa_mod.is_available():
        props = musa_mod.get_device_properties(device)
        arch_code = int(props.major) * 10 + int(props.minor)
        if arch_code >= 32:
            base = profiles["mthreads-mp32"]
        elif arch_code >= 31:
            base = profiles["mthreads-mp31"]
        else:
            base = profiles["mthreads-mp22"]

        sm_count = int(getattr(props, "multi_processor_count", 0) or 0)
        warp_sz = int(getattr(props, "warp_size", 0) or 0)
        l2_bytes = int(getattr(props, "l2_cache_size", 0) or 0)
        smem_bytes = int(getattr(props, "shared_mem_per_block", 0) or 0)
        max_threads = int(getattr(props, "max_threads_per_multi_processor", 0) or 0)
        clock_khz = int(getattr(props, "clock_rate", 0) or 0)

        live_profile = replace(
            base,
            profile_id=f"live-{base.target_name}-{sm_count or base.sm_count}mp",
            sm_count=sm_count if sm_count > 0 else base.sm_count,
            warp_size=warp_sz if warp_sz > 0 else base.warp_size,
            l2_cache_bytes=l2_bytes if l2_bytes > 0 else base.l2_cache_bytes,
            shared_memory_per_sm_bytes=(
                smem_bytes if smem_bytes > 0 else base.shared_memory_per_sm_bytes
            ),
            max_threads_per_sm=(
                max_threads if max_threads > 0 else base.max_threads_per_sm
            ),
            clock_mhz=(clock_khz / 1000.0) if clock_khz > 0 else base.clock_mhz,
        )
    else:
        live_profile = profiles["mthreads-mp31"]

    try:
        from tensorplay.compiler.backends.stax.target_registry import (
            get_target_spec,
            register_target_spec,
        )
    except ImportError:
        return live_profile

    for prof in profiles.values():
        register_target_spec(_to_stax_target_spec(prof))
    musa_alias = replace(live_profile, target_name="musa")
    register_target_spec(_to_stax_target_spec(musa_alias))
    return get_target_spec("musa")


def _register_device_interface() -> None:
    import tensorplay as tp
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
            return get_raw_stream(device_idx)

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
            if not is_triton_musa_available():
                raise RuntimeError("Triton-MUSA is not available on this host")

    reg_fn = getattr(di_mod, "register_device_interface", None)
    if callable(reg_fn):
        reg_fn("musa", MusaInterface)
    else:
        di_mod.INTERFACES["musa"] = MusaInterface


def _register_stax_musa_impl() -> bool:
    global _REGISTERED, _REGISTERING
    with _INIT_LOCK:
        if _REGISTERED:
            return True
        if _REGISTERING:
            return False
        _REGISTERING = True
        try:
            _configure_triton_musa_env()
            resolve_live_target_spec()
            _register_device_interface()

            from tensorplay.compiler.backends.stax import utils as stax_utils
            from tensorplay.compiler.backends.stax.codegen.common import (
                DeviceOpOverrides,
                get_device_op_overrides,
                init_backend_registration,
                register_backend_for_device,
                register_device_op_overrides,
            )
            from tensorplay.compiler.backends.stax.runtime import (
                benchmarking as bench_mod,
            )
            from tensorplay.compiler.backends.stax.runtime import triton_heuristics

            if "musa" not in bench_mod.GPU_BENCHMARK_DEVICE_TYPES:
                bench_mod.GPU_BENCHMARK_DEVICE_TYPES = (
                    *bench_mod.GPU_BENCHMARK_DEVICE_TYPES,
                    "musa",
                )
            if (
                isinstance(stax_utils.GPU_TYPES, list)
                and "musa" not in stax_utils.GPU_TYPES
            ):
                stax_utils.GPU_TYPES.append("musa")

            if hasattr(triton_heuristics, "GPU_KERNEL_BIN_EXTS") and isinstance(
                triton_heuristics.GPU_KERNEL_BIN_EXTS, dict
            ):
                triton_heuristics.GPU_KERNEL_BIN_EXTS["musa"] = ".mubin"

            class MUSADeviceOpOverrides(DeviceOpOverrides):
                def import_get_raw_stream_as(self, name: str) -> str:
                    return (
                        f"from tensorplay_musa.compiler.stax_musa import "
                        f"get_raw_stream as {name}"
                    )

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

            get_device_op_overrides("cpu")
            register_device_op_overrides("musa", MUSADeviceOpOverrides())

            if is_triton_musa_available():
                from tensorplay.compiler.backends.stax.codegen.triton import (
                    TritonScheduling,
                )
                from tensorplay.compiler.backends.stax.codegen.wrapper import (
                    PythonWrapperCodegen,
                )

                class MUSATritonScheduling(TritonScheduling):
                    pass

                class MUSATritonWrapperCodegen(PythonWrapperCodegen):
                    def write_header(self) -> None:
                        super().write_header()
                        self.imports.writeline("import tensorplay_musa")
                        self.header.splice(
                            """
                            def empty_strided_musa(size, stride, dtype, **kwargs):
                                return tp.empty_strided(
                                    size, stride, dtype=dtype, device="musa", **kwargs
                                )
                            """,
                            strip=True,
                        )

                init_backend_registration()
                register_backend_for_device(
                    "musa",
                    lambda scheduling: MUSATritonScheduling(scheduling),
                    MUSATritonWrapperCodegen,
                )

            _REGISTERED = True
            return True
        finally:
            _REGISTERING = False


class _StaxLazyRegisterFinder:
    """``sys.meta_path`` hook that triggers MUSA Stax registration on first compiler import."""

    def find_spec(
        self,
        fullname: str,
        path: Any = None,
        target: Any = None,
    ) -> Any:
        del path, target
        if not _REGISTERED and not _REGISTERING and fullname in _LAZY_TRIGGER_MODULES:
            try:
                _register_stax_musa_impl()
            except Exception:
                pass
        return None


def _install_stax_entry_hook() -> None:
    """Wrap ``stax.backend._lower_stax_region`` lazily without importing Triton."""
    try:
        stax_backend_mod = sys.modules.get(
            "tensorplay.compiler.backends.stax.backend"
        )
        if stax_backend_mod is None:
            return
        orig = getattr(stax_backend_mod, "_lower_stax_region", None)
        if orig is None or getattr(orig, "_tp_musa_wrapped", False):
            return

        def _wrapped_lower(gm: Any, example_inputs: Any, *args: Any, **kwargs: Any):
            if not _REGISTERED:
                has_musa = any(
                    getattr(getattr(x, "device", None), "type", None) == "musa"
                    for x in (example_inputs or ())
                )
                if has_musa:
                    _register_stax_musa_impl()
            return orig(gm, example_inputs, *args, **kwargs)

        _wrapped_lower._tp_musa_wrapped = True  # type: ignore[attr-defined]
        stax_backend_mod._lower_stax_region = _wrapped_lower
    except Exception:
        pass


def register_stax_musa_backend(*, eager: bool = False) -> bool:
    """Install lazy Stax Gen-3 hooks, or register eagerly when ``eager=True``.

    When ``eager=False`` (the default called during ``tensorplay_musa.load()``),
    this installs only the zero-cost lazy trigger hooks so ``import tensorplay``
    never imports ``triton`` or ``torch``.
    """
    global _LAZY_HOOK_INSTALLED
    if eager:
        return _register_stax_musa_impl()

    with _INIT_LOCK:
        if _REGISTERED:
            return True
        if not _LAZY_HOOK_INSTALLED:
            finder = _StaxLazyRegisterFinder()
            sys.meta_path.insert(0, finder)
            _LAZY_HOOK_INSTALLED = True
        _install_stax_entry_hook()
    return False
