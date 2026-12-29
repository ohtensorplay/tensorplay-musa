"""Lazy Stax Gen-3 + Tile Provider + Triton-MUSA (``mtgpu``) registration.

Zero eager ``triton`` or external-framework imports on ``import tensorplay`` /
``import tensorplay_musa``:

* Probes Triton-MUSA via ``importlib.util.find_spec("triton")`` and filesystem
  layout (``backends/mtgpu`` or ``backends/mthreads``) without importing
  ``triton``.
* Installs a post-exec ``sys.meta_path`` hook (:class:`_StaxLazyRegisterFinder`)
  plus a ``stax.backend._lower_stax_region`` hook so full Stax and
  ``TileProvider`` registration runs only on the first actual compiler import.
* Registers accurate live ``TargetSpec`` entries distinguishing MTT S4000
  (``mp_22``, ``warp_size=128``, 96 KiB SMEM, no TME/SQMMA) vs MTT S5000/PH1
  (``mp_31`` / ``mp_32``, ``warp_size=32``, 228 KiB SMEM, TME + SQMMA + FP8).
* Registers :class:`MusaTileProvider` and :func:`select_musa_analytical_tile_config`
  into Stax's pluggable tile-provider registry.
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
    "MusaTileConfig",
    "MusaTileProvider",
    "get_raw_stream",
    "is_tilelang_musa_available",
    "is_triton_musa_available",
    "register_musa_tile_provider",
    "register_stax_musa_backend",
    "resolve_live_target_spec",
    "select_musa_analytical_tile_config",
    "unregister_musa_tile_provider",
]

_INIT_LOCK = threading.RLock()
_REGISTERED = False
_TILE_PROVIDER_REGISTERED = False
_REGISTERING = False
_LAZY_HOOK_INSTALLED = False

_LAZY_TRIGGER_MODULES = frozenset(
    {
        "triton.backends.mtgpu",
        "triton.backends.mthreads",
        "triton.runtime.driver",
        "tensorplay.compiler.backends.stax.graph_lowering",
        "tensorplay.compiler.backends.stax.kernel_providers",
        "tensorplay.compiler.backends.stax.kernel_providers.dsl_kernels",
        "tensorplay.compiler.backends.stax.runtime.device_interface",
        "tensorplay.compiler.backends.stax.runtime.benchmarking",
        "tensorplay.compiler.backends.stax.codegen.triton",
    }
)


@dataclass(frozen=True)
class MusaTargetProfile:
    """Portable MUSA target topology/capability profile."""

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


@dataclass(frozen=True)
class MusaTileConfig:
    """Portable analytical tile schedule matching Stax's ``TileConfig`` fields."""

    block_m: int
    block_n: int
    block_k: int
    group_m: int = 8
    num_warps: int = 4
    num_stages: int = 2
    source: str = "musa_analytical"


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

    When running against ``tensorplay`` builds with ``stax.target_registry``,
    registers accurate ``mthreads-mp22`` / ``mthreads-mp31`` / ``mthreads-mp32``
    and live ``"musa"`` ``TargetSpec`` entries.  Otherwise returns the portable
    :class:`MusaTargetProfile`.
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


def _dtype_elem_bytes(dtype: Any) -> int:
    text = str(dtype).lower()
    if "float32" in text or "int32" in text:
        return 4
    if "float64" in text or "int64" in text:
        return 8
    if "float8" in text or "int8" in text or "uint8" in text:
        return 1
    return 2


def select_musa_analytical_tile_config(spec: Any) -> Any:
    """Select an arch-aware analytical tile config for MTT S4000 (mp_22) / S5000 (mp_31+).

    Respects the distinct warp geometry and shared-memory budgets of:
    * ``mp_22`` (S4000): ``warp_size=128``, 96 KiB SMEM/SM, 16 warps/SM
      -> caps ``num_warps`` at 2-4 (256-512 threads/CTA) and ``num_stages`` <= 3.
    * ``mp_31`` / ``mp_32`` (S5000 / PH1): ``warp_size=32``, 228 KiB SMEM/SM,
      TME + SQMMA + native FP8 -> supports wider 64x128x64 tiles and 8 warps on
      large compute-bound prefill shapes, and 32x64x32 on low-M batched decode.
    """
    target = getattr(spec, "target", None)
    if target is None:
        target = resolve_live_target_spec()
    topo = getattr(target, "topology", target)
    arch = str(getattr(topo, "arch", "mp_31")).lower()
    warp_size = int(getattr(topo, "warp_size", 128 if "22" in arch else 32) or 32)
    smem_cap = max(
        32768,
        int(getattr(topo, "shared_memory_per_sm_bytes", 96 * 1024) or (96 * 1024)),
    )

    op_name = str(getattr(spec, "op_name", "bf16_gemm")).lower()
    m = max(1, int(getattr(spec, "m", 64)))
    n = max(1, int(getattr(spec, "n", 64)))
    k = max(1, int(getattr(spec, "k", 64)))
    elem_bytes = _dtype_elem_bytes(getattr(spec, "dtype", "bfloat16"))

    if warp_size >= 128 or "22" in arch:
        # MTT S4000 (mp_22): 128-lane warps (4 warps = 512 threads) and 96 KiB SMEM.
        if m <= 64:
            bm, bn, bk, nw, ns = 32, 64, 32, 2, 2
        elif m <= 512 or n <= 2048:
            bm, bn, bk, nw, ns = 64, 64, 32, 4, 2
        else:
            bm, bn, bk, nw, ns = 64, 128, 32, 4, 2
    else:
        # MTT S5000 / PH1 (mp_31 / mp_32): 32-lane warps, 228 KiB SMEM, TME+SQMMA.
        if m <= 64:
            bm, bn, bk, nw, ns = 32, 64, 32, 4, 3
        elif smem_cap >= 200 * 1024 and m >= 512 and k >= 2048:
            bm, bn, bk, nw, ns = 64, 128, 64, 8, 3
        elif m <= 512 or k <= 1536:
            bm, bn, bk, nw, ns = 64, 64, 32, 4, 4
        else:
            bm, bn, bk, nw, ns = 64, 128, 32, 4, 3

    weight_tiles = 2 if "swiglu" in op_name else 1
    while ns > 1:
        est_smem = (bm * bk + weight_tiles * bn * bk) * elem_bytes * ns
        if est_smem <= int(smem_cap * 0.85):
            break
        ns -= 1
    if (bm * bk + weight_tiles * bn * bk) * elem_bytes * ns > int(smem_cap * 0.85):
        bk = 32
        bn = min(bn, 64)

    # Return Stax's native TileConfig when dsl_kernels is already loaded so
    # isinstance(cfg, TileConfig) holds without triggering eager triton imports.
    dsl_mod = sys.modules.get(
        "tensorplay.compiler.backends.stax.kernel_providers.dsl_kernels"
    )
    tile_cfg_cls = getattr(dsl_mod, "TileConfig", None) if dsl_mod is not None else None
    cls = tile_cfg_cls if tile_cfg_cls is not None else MusaTileConfig
    return cls(
        block_m=bm,
        block_n=bn,
        block_k=bk,
        group_m=8,
        num_warps=nw,
        num_stages=ns,
        source="musa_analytical",
    )


class MusaTileProvider:
    """Pluggable Stax ``TileProvider`` for Moore Threads MUSA (mp_22 & mp_31+).

    Negotiates ahead of the generic portable provider on ``device_type="musa"``,
    exposes arch-aware ``mp_22`` / ``mp_31`` analytical tile configs, and
    dispatches through Layer 0 MUSA native ops (``muBLASLt``, ``silu_and_mul``,
    ``fused_swiglu``, ``_scaled_mm``) with zero host fallbacks.
    """

    name = "musa"
    priority = 55
    supported_ops = ("swiglu_gemm", "bf16_gemm", "silu_and_mul", "fp8_gemm")

    def is_available(self, spec: Any) -> bool:
        dev_type = str(getattr(spec, "device_type", "")).lower()
        op_name = str(getattr(spec, "op_name", "")).lower()
        if dev_type != "musa" or op_name not in self.supported_ops:
            return False
        if op_name == "fp8_gemm":
            target = getattr(spec, "target", None)
            topo = getattr(target, "topology", target) if target is not None else None
            arch = str(getattr(topo, "arch", "")).lower() if topo is not None else ""
            if arch == "mp_22":
                return False
        return True

    def select_config(self, spec: Any) -> Any:
        return select_musa_analytical_tile_config(spec)

    def execute(self, spec: Any, *args: Any, **kwargs: Any) -> Any:
        import tensorplay as tp
        import tensorplay.nn.functional as F

        op_name = str(getattr(spec, "op_name", "")).lower()
        out = kwargs.get("out")
        if op_name == "swiglu_gemm":
            x, w_gu = args[0], args[1]
            bias = kwargs.get("bias")
            gu = F.linear(x, w_gu, bias)
            res = tp.ops.mega.swiglu(gu)
            if out is not None:
                out.copy_(res)
                return out
            return res
        if op_name == "bf16_gemm":
            res = F.linear(args[0], args[1], kwargs.get("bias"))
            if out is not None:
                out.copy_(res)
                return out
            return res
        if op_name == "silu_and_mul":
            res = tp.ops.mega.swiglu(args[0], args[1])
            if out is not None:
                out.copy_(res)
                return out
            return res
        if op_name == "fp8_gemm":
            res = tp.ops.mega.fp8_mm(
                args[0],
                args[1],
                args[2],
                args[3],
                bias=kwargs.get("bias"),
                out_dtype=kwargs.get("out_dtype"),
                use_fast_accum=bool(kwargs.get("use_fast_accum", False)),
            )
            if out is not None:
                out.copy_(res)
                return out
            return res
        raise NotImplementedError(f"MusaTileProvider does not implement {op_name!r}")


def register_musa_tile_provider() -> bool:
    """Register :class:`MusaTileProvider` in Stax's pluggable tile-provider registry."""
    global _TILE_PROVIDER_REGISTERED
    try:
        from tensorplay.compiler.backends.stax.kernel_providers.dsl_kernels import (
            register_tile_provider,
        )
    except Exception:
        return False
    register_tile_provider(MusaTileProvider())
    _TILE_PROVIDER_REGISTERED = True
    return True


def unregister_musa_tile_provider() -> bool:
    """Unregister :class:`MusaTileProvider` from Stax's tile-provider registry."""
    global _TILE_PROVIDER_REGISTERED
    dsl_mod = sys.modules.get(
        "tensorplay.compiler.backends.stax.kernel_providers.dsl_kernels"
    )
    if dsl_mod is None:
        _TILE_PROVIDER_REGISTERED = False
        return False
    unreg = getattr(dsl_mod, "unregister_tile_provider", None)
    _TILE_PROVIDER_REGISTERED = False
    return bool(unreg("musa")) if callable(unreg) else False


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
            if not _TILE_PROVIDER_REGISTERED:
                register_musa_tile_provider()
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

            register_musa_tile_provider()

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


class _PostExecLoader:
    """Wrap an import loader to run a callback immediately after ``exec_module``."""

    def __init__(self, wrapped: Any, callback: Any) -> None:
        self._wrapped = wrapped
        self._callback = callback

    def create_module(self, spec: Any) -> Any:
        fn = getattr(self._wrapped, "create_module", None)
        return fn(spec) if callable(fn) else None

    def exec_module(self, module: Any) -> None:
        self._wrapped.exec_module(module)
        try:
            self._callback()
        except Exception:
            pass

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


class _StaxLazyRegisterFinder:
    """``sys.meta_path`` hook that triggers MUSA Stax registration after compiler import."""

    def __init__(self) -> None:
        self._in_find = False

    def find_spec(
        self,
        fullname: str,
        path: Any = None,
        target: Any = None,
    ) -> Any:
        if (
            self._in_find
            or _REGISTERED
            or _REGISTERING
            or fullname not in _LAZY_TRIGGER_MODULES
        ):
            return None
        self._in_find = True
        try:
            for finder in list(sys.meta_path):
                if finder is self:
                    continue
                find_fn = getattr(finder, "find_spec", None)
                if not callable(find_fn):
                    continue
                spec = find_fn(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = _PostExecLoader(spec.loader, _register_stax_musa_impl)
                    return spec
        finally:
            self._in_find = False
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
    never imports ``triton`` or external frameworks.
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
