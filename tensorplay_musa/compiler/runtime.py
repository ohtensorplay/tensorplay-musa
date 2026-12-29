"""Multi-shape MUSAGraph capture, caching, and replay engine.

Drives ``tp.musa.MUSAGraph`` + shared private ``MemPool`` with CUDAGraph-Trees
and ``tensorplay-npu`` v0.2.0 ergonomics:

* **Multi-shape LRU graph cache**: each distinct ``(shape, stride, dtype,
  device)`` + scalar signature is captured once into its own ``MUSAGraph``
  sharing a single private ``MemPool``, bounded by ``max_graph_entries``.
* **Zero-copy static binding + automatic drift promotion**: static inputs
  (model weights, persistent buffers) stay zero-copy; inputs whose device
  address changes across steps are promoted to graph-owned static staging
  buffers on first drift.
* **Liveness-guarded zero-copy outputs**: outputs not held across replays avoid
  extra clones via ``detach()`` + ``sys.getrefcount`` checks, automatically
  promoting to cloned outputs if a caller retains an output across replays.
* **Safe fallback & clean teardown**: unsafe/host-sync ops, dynamic shapes, or
  capture errors fall back cleanly to the lowered callable; one shared
  long-lived capture stream per device avoids stream-destruction races.
"""

from __future__ import annotations

import atexit
import collections
import logging
import sys
import threading
import weakref
from collections.abc import Callable, Sequence
from typing import Any

from .settings import CompilationSettings

__all__ = [
    "MUSAGraphError",
    "MUSAGraphInputDrift",
    "MUSAGraphManager",
    "MUSAGraphRunner",
    "clear_musagraph_cache",
    "musagraph_skip_reason",
]

log = logging.getLogger(__name__)

_UNSAFE_OPS = frozenset(
    {
        "item",
        "tolist",
        "numpy",
        "nonzero",
        "argwhere",
        "unique",
        "unique_consecutive",
        "masked_select",
        "_local_scalar_dense",
        "eigh",
        "_assert_scalar",
        "_assert_async",
    }
)

_OUT_OF_PLACE_EXCEPTIONS = frozenset({"requires_grad_", "retain_grad_"})
_PROMOTION_LIMIT = 3

_LIVE_MANAGERS: weakref.WeakSet["MUSAGraphManager"] = weakref.WeakSet()
_LIVE_MANAGERS_LOCK = threading.Lock()
_CAPTURE_STREAMS: dict[int, Any] = {}
_CAPTURE_STREAMS_LOCK = threading.Lock()


def _shared_capture_stream(device_index: int) -> Any:
    idx = int(device_index)
    with _CAPTURE_STREAMS_LOCK:
        stream = _CAPTURE_STREAMS.get(idx)
        if stream is None:
            stream = _tp().musa.Stream(device=idx)
            _CAPTURE_STREAMS[idx] = stream
        return stream


class MUSAGraphError(RuntimeError):
    """Raised on MUSAGraph capture or replay contract violations."""


class MUSAGraphInputDrift(MUSAGraphError):
    """Raised when replay tensor inputs moved away from captured addresses."""

    def __init__(self, message: str, positions: Sequence[int] = ()) -> None:
        super().__init__(message)
        self.positions: tuple[int, ...] = tuple(int(p) for p in positions)


class _MUSAGraphOutputAliased(Exception):
    """Internal signal that a zero-copy output is still live in the caller."""

    def __init__(self, positions: Sequence[int]) -> None:
        self.positions: tuple[int, ...] = tuple(int(p) for p in positions)


_TP_MOD: Any = None
_TP_TENSOR: Any = None


def _tp() -> Any:
    global _TP_MOD, _TP_TENSOR
    if _TP_MOD is None:
        import tensorplay as tp

        _TP_MOD = tp
        _TP_TENSOR = tp.Tensor
    return _TP_MOD


def _is_tensor(value: Any) -> bool:
    tensor_cls = _TP_TENSOR
    if tensor_cls is None:
        tensor_cls = _tp().Tensor
    return isinstance(value, tensor_cls)


def _musa_graph_available() -> bool:
    try:
        tp = _tp()
        musa_mod = getattr(tp, "musa", None)
        if musa_mod is None or not musa_mod.is_available():
            return False
        return hasattr(musa_mod, "MUSAGraph") or hasattr(musa_mod, "Graph")
    except Exception:
        return False


def _new_musa_graph() -> Any:
    tp = _tp()
    cls = getattr(tp.musa, "MUSAGraph", None) or getattr(tp.musa, "Graph", None)
    if cls is None:
        raise MUSAGraphError("tp.musa.MUSAGraph is unavailable on this runtime")
    return cls()


def _target_name(node: Any) -> str:
    if node.op == "call_method":
        return str(node.target)
    return str(getattr(node.target, "__name__", node.target))


def _mutated_argument(node: Any) -> Any:
    if node.op not in ("call_function", "call_method"):
        return None
    schema = getattr(node.target, "_schema", None)
    if schema is not None and not isinstance(schema, str):
        written = []
        for idx, arg in enumerate(schema.arguments):
            if arg.alias_info is None or not arg.alias_info.is_write:
                continue
            if arg.name in node.kwargs:
                written.append(node.kwargs[arg.name])
            elif idx < len(node.args) and not arg.kwarg_only:
                written.append(node.args[idx])
        return tuple(written) if written else None
    out = node.kwargs.get("out")
    if out is not None:
        return out
    name = _target_name(node)
    if (
        name.endswith("_")
        and not name.startswith("__")
        and name not in _OUT_OF_PLACE_EXCEPTIONS
        and node.args
    ):
        return node.args[0]
    return None


def _region_writes_inputs(gm: Any) -> bool:
    if gm is None or not hasattr(gm, "graph"):
        return False
    if gm.meta.get("input_update_placeholders"):
        return True
    for node in gm.graph.nodes:
        if node.op not in ("call_function", "call_method"):
            continue
        tags = getattr(node.target, "tags", None)
        if tags and "maybe_aliasing_or_mutating" in tags:
            return True
        if _mutated_argument(node) is not None:
            return True
    return False


def musagraph_skip_reason(
    gm: Any,
    example_inputs: Sequence[Any],
    *,
    dynamic: bool | None = None,
) -> str | None:
    """Return a human-readable skip reason if ``gm`` should not be MUSAGraphed."""
    if dynamic is True:
        return "dynamic shapes requested"
    if not _musa_graph_available():
        return "MUSAGraph runtime unavailable"

    musa_devices: set[int] = set()
    has_cpu = False
    for value in example_inputs:
        if _is_tensor(value):
            dev = value.device
            if dev.type == "musa":
                idx = dev.index
                musa_devices.add(0 if idx is None or idx < 0 else int(idx))
            elif dev.type != "meta":
                has_cpu = True

    if has_cpu:
        return "region contains non-MUSA input tensors"
    if not musa_devices:
        return "region has no MUSA tensor inputs"
    if len(musa_devices) > 1:
        return f"region spans multiple MUSA devices: {sorted(musa_devices)}"

    if gm is not None and hasattr(gm, "graph"):
        for node in gm.graph.nodes:
            if node.op not in ("call_function", "call_method"):
                continue
            name = _target_name(node)
            if name in _UNSAFE_OPS:
                return f"incompatible op '{name}'"
            tags = getattr(node.target, "tags", None)
            if tags and (
                "cudagraph_unsafe" in tags or "data_dependent_output" in tags
            ):
                return f"incompatible tagged op '{name}'"
            val = node.meta.get("val")
            if _is_tensor(val):
                dev = val.device
                if dev.type == "cpu":
                    return f"graph produces CPU tensor at node '{node.name}'"
                if dev.type == "musa":
                    idx = dev.index
                    musa_devices.add(0 if idx is None or idx < 0 else int(idx))
                    if len(musa_devices) > 1:
                        return (
                            f"graph spans multiple MUSA devices: {sorted(musa_devices)}"
                        )

    return None


def _layout_signature(args: Sequence[Any]) -> tuple[Any, ...]:
    sig: list[Any] = []
    append = sig.append
    for arg in args:
        if _is_tensor(arg):
            append((tuple(arg.shape), tuple(arg.stride()), arg.dtype, arg.device))
        else:
            append(("scalar", type(arg).__name__, arg))
    return tuple(sig)


def _stage_tensor(value: Any) -> Any:
    cloned = value.clone()
    if tuple(cloned.stride()) == tuple(value.stride()):
        return cloned
    try:
        staged = value.new_empty_strided(tuple(value.shape), tuple(value.stride()))
        staged.copy_(value)
        return staged
    except Exception:
        return None


def _materialize_outputs(
    entry: "_GraphEntry", *, clone_outputs: bool
) -> list[Any]:
    static_outputs = entry.static_outputs
    if not clone_outputs:
        return list(static_outputs)

    clone_pos = entry.clone_positions
    out: list[Any] = []
    aliases: list[Any] = [None] * len(static_outputs)
    for idx, val in enumerate(static_outputs):
        if not _is_tensor(val):
            out.append(val)
        elif idx in clone_pos or getattr(val, "requires_grad", False):
            out.append(val.clone())
        else:
            alias = val.detach()
            aliases[idx] = alias
            out.append(alias)
    entry.last_aliases = aliases
    return out


def _pin_triton_stream(stream_handle: int) -> Callable[[], None]:
    """Ensure Triton's active driver reports ``stream_handle`` during capture."""
    if "triton" not in sys.modules:
        return lambda: None
    try:
        from triton.runtime import driver as triton_driver

        active = getattr(triton_driver, "_active", None)
        if active is None:
            return lambda: None
        original = active.get_current_stream
        was_instance = "get_current_stream" in vars(active)
    except Exception:
        return lambda: None

    def _pinned(device: Any = None) -> int:
        return stream_handle

    active.get_current_stream = _pinned

    def _restore() -> None:
        if was_instance:
            active.get_current_stream = original
        else:
            try:
                del active.get_current_stream
            except AttributeError:
                pass

    return _restore


class _GraphEntry:
    __slots__ = (
        "signature",
        "graph",
        "static_inputs",
        "static_outputs",
        "tensor_positions",
        "input_ptrs",
        "staged_positions",
        "unstaged_checks",
        "staged_pairs",
        "clone_positions",
        "last_aliases",
        "single_output",
        "output_type",
        "replays",
    )

    def __init__(
        self,
        signature: tuple[Any, ...],
        graph: Any,
        static_inputs: list[Any],
        static_outputs: list[Any],
        tensor_positions: tuple[int, ...],
        input_ptrs: tuple[int, ...],
        staged_positions: frozenset[int],
        single_output: bool,
        output_type: type,
        clone_positions: set[int] | None = None,
    ) -> None:
        self.signature = signature
        self.graph = graph
        self.static_inputs = static_inputs
        self.static_outputs = static_outputs
        self.tensor_positions = tensor_positions
        self.input_ptrs = input_ptrs
        self.staged_positions = staged_positions
        self.unstaged_checks = tuple(
            (pos, ptr)
            for pos, ptr in zip(tensor_positions, input_ptrs)
            if pos not in staged_positions
        )
        self.staged_pairs = tuple(
            (pos, static_inputs[pos]) for pos in sorted(staged_positions)
        )
        self.clone_positions: set[int] = (
            set(clone_positions) if clone_positions is not None else set()
        )
        self.last_aliases: list[Any] = [None] * len(static_outputs)
        self.single_output = single_output
        self.output_type = output_type
        self.replays = 0

    def reset(self) -> None:
        self.last_aliases = []
        self.static_inputs = []
        self.static_outputs = []
        reset_fn = getattr(self.graph, "reset", None)
        if callable(reset_fn):
            try:
                reset_fn()
            except Exception:
                pass


class MUSAGraphManager:
    """Multi-shape LRU cache of captured ``MUSAGraph`` instances sharing one MemPool."""

    def __init__(
        self,
        *,
        device_index: int = 0,
        max_entries: int = 16,
        warmup_iters: int = 2,
        capture_error_mode: str = "thread_local",
    ) -> None:
        self._device_index = int(device_index)
        self._max_entries = int(max_entries)
        self._warmup_iters = int(warmup_iters)
        self._capture_error_mode = capture_error_mode
        self._entries: collections.OrderedDict[tuple[Any, ...], _GraphEntry] = (
            collections.OrderedDict()
        )
        self._lock = threading.RLock()
        self._capture_stream: Any = None
        self._pool_handle: Any = None
        self.captures = 0
        self.replays = 0

        with _LIVE_MANAGERS_LOCK:
            _LIVE_MANAGERS.add(self)

    def _ensure_capture_resources(self) -> tuple[Any, Any]:
        tp = _tp()
        if self._capture_stream is None:
            self._capture_stream = _shared_capture_stream(self._device_index)
        if self._pool_handle is None:
            pool_fn = getattr(tp.musa, "graph_pool_handle", None)
            if callable(pool_fn):
                self._pool_handle = pool_fn()
        return self._capture_stream, self._pool_handle

    def get(self, signature: tuple[Any, ...]) -> _GraphEntry | None:
        entry = self._entries.get(signature)
        if entry is not None:
            self._entries.move_to_end(signature)
        return entry

    def capture(
        self,
        signature: tuple[Any, ...],
        fn: Callable[..., Any],
        args: Sequence[Any],
        *,
        staged_positions: frozenset[int] = frozenset(),
        warmup_on_copies: bool = False,
        clone_positions: set[int] | None = None,
    ) -> _GraphEntry:
        tp = _tp()
        with self._lock:
            existing = self._entries.pop(signature, None)
            if existing is not None:
                if clone_positions is None:
                    clone_positions = set(existing.clone_positions)
                else:
                    clone_positions = set(clone_positions) | existing.clone_positions
                existing.reset()

            while len(self._entries) >= self._max_entries:
                _, evicted = self._entries.popitem(last=False)
                evicted.reset()

            tensor_positions = tuple(
                idx for idx, arg in enumerate(args) if _is_tensor(arg)
            )
            static_inputs: list[Any] = []
            actual_staged: set[int] = set()
            for idx, arg in enumerate(args):
                if idx in staged_positions and _is_tensor(arg):
                    buf = _stage_tensor(arg)
                    if buf is not None:
                        static_inputs.append(buf)
                        actual_staged.add(idx)
                        continue
                static_inputs.append(arg)
            staged_frozen = frozenset(actual_staged)

            capture_stream, pool_handle = self._ensure_capture_resources()
            caller_stream = tp.musa.current_stream(self._device_index)
            capture_stream.wait_stream(caller_stream)

            graph = _new_musa_graph()
            with tp.musa.device(self._device_index):
                with tp.musa.stream(capture_stream):
                    restore_triton = _pin_triton_stream(capture_stream.musa_stream)
                    try:
                        for _ in range(self._warmup_iters):
                            warmup_args = (
                                [
                                    a.clone() if _is_tensor(a) else a
                                    for a in static_inputs
                                ]
                                if warmup_on_copies
                                else static_inputs
                            )
                            _ = fn(*warmup_args)
                        capture_stream.synchronize()

                        graph.capture_begin(
                            pool=pool_handle,
                            capture_error_mode=self._capture_error_mode,
                            stream=capture_stream,
                        )
                        try:
                            raw_outputs = fn(*static_inputs)
                        except BaseException:
                            try:
                                graph.capture_end()
                            except Exception:
                                pass
                            try:
                                graph.reset()
                            except Exception:
                                pass
                            raise
                        graph.capture_end()
                    finally:
                        restore_triton()

            caller_stream.wait_stream(capture_stream)
            # Replay once so static_outputs hold freshly computed values for the
            # first call (capture only records work without executing it).
            graph.replay()

            if isinstance(raw_outputs, (list, tuple)):
                single_output = False
                output_type = type(raw_outputs)
                out_list = list(raw_outputs)
            else:
                single_output = True
                output_type = type(raw_outputs)
                out_list = [raw_outputs]

            input_ptrs = tuple(
                int(static_inputs[pos].data_ptr()) for pos in tensor_positions
            )
            kept_inputs = [
                (buf if idx in staged_frozen else None)
                for idx, buf in enumerate(static_inputs)
            ]
            entry = _GraphEntry(
                signature=signature,
                graph=graph,
                static_inputs=kept_inputs,
                static_outputs=out_list,
                tensor_positions=tensor_positions,
                input_ptrs=input_ptrs,
                staged_positions=staged_frozen,
                single_output=single_output,
                output_type=output_type,
                clone_positions=clone_positions,
            )
            self._entries[signature] = entry
            self.captures += 1
            return entry

    def replay(
        self,
        entry: _GraphEntry,
        args: Sequence[Any],
        *,
        clone_outputs: bool = True,
    ) -> Any:
        moved: list[int] = []
        for pos, recorded_ptr in entry.unstaged_checks:
            if int(args[pos].data_ptr()) != recorded_ptr:
                moved.append(pos)
        if moved:
            raise MUSAGraphInputDrift(
                f"input tensor(s) moved at position(s) {moved}", moved
            )

        if clone_outputs and entry.last_aliases:
            aliases = entry.last_aliases
            live: list[int] = []
            for idx in range(len(aliases)):
                if aliases[idx] is not None and sys.getrefcount(aliases[idx]) > 2:
                    live.append(idx)
            entry.last_aliases = [None] * len(aliases)
            if live:
                entry.clone_positions.update(live)
                raise _MUSAGraphOutputAliased(live)

        for pos, static_buf in entry.staged_pairs:
            static_buf.copy_(args[pos])

        entry.graph.replay()
        entry.replays += 1
        self.replays += 1

        out = _materialize_outputs(entry, clone_outputs=clone_outputs)
        if entry.single_output:
            return out[0]
        return entry.output_type(out)

    def clear(self) -> None:
        with self._lock:
            for entry in self._entries.values():
                entry.reset()
            self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


class MUSAGraphRunner:
    """Callable wrapping a lowered MUSA region in adaptive multi-shape MUSAGraphs."""

    def __init__(
        self,
        fn: Callable[..., Any],
        gm: Any,
        example_inputs: Sequence[Any],
        settings: CompilationSettings,
        *,
        codegen_tag: str = "musa-eager+musagraph",
    ) -> None:
        self._fn = fn
        self._gm = gm
        self._settings = settings
        self._codegen_tag = codegen_tag
        self._writes_inputs = _region_writes_inputs(gm)
        self._device_index = self._infer_device(example_inputs)
        self._manager = MUSAGraphManager(
            device_index=self._device_index,
            max_entries=settings.max_graph_entries,
            warmup_iters=settings.warmup_iters,
            capture_error_mode=settings.capture_error_mode,
        )
        self._staged_by_sig: dict[tuple[Any, ...], frozenset[int]] = {}
        self._promotions_by_sig: dict[tuple[Any, ...], int] = {}
        self._disabled_sigs: set[tuple[Any, ...]] = set()
        self._disabled_all = False
        self._last_entry: _GraphEntry | None = None
        self._clone_outputs = bool(settings.clone_outputs)
        from ..graph import _CAPTURE_TLS

        self._capture_tls = _CAPTURE_TLS

    @staticmethod
    def _infer_device(example_inputs: Sequence[Any]) -> int:
        for val in example_inputs:
            if _is_tensor(val) and val.device.type == "musa":
                idx = val.device.index
                return 0 if idx is None or idx < 0 else int(idx)
        return 0

    @property
    def manager(self) -> MUSAGraphManager:
        return self._manager

    def clear_cache(self) -> None:
        self._last_entry = None
        self._manager.clear()
        self._staged_by_sig.clear()
        self._promotions_by_sig.clear()
        self._disabled_sigs.clear()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if kwargs or self._disabled_all:
            return self._fn(*args, **kwargs)

        counts = getattr(self._capture_tls, "counts", None)
        if counts and counts.get(self._device_index, 0) > 0:
            return self._fn(*args)

        # Zero-overhead steady-state fast path: when all inputs are unchanged
        # unstaged tensors at their exact captured addresses (common in decode
        # & benchmark loops), replay immediately without rebuilding layout tuples.
        last = self._last_entry
        if last is not None and not last.staged_pairs and len(last.unstaged_checks) == len(args):
            ptr_match = True
            for pos, recorded_ptr in last.unstaged_checks:
                arg = args[pos]
                if not _is_tensor(arg) or int(arg.data_ptr()) != recorded_ptr:
                    ptr_match = False
                    break
            if ptr_match:
                try:
                    return self._manager.replay(
                        last, args, clone_outputs=self._clone_outputs
                    )
                except _MUSAGraphOutputAliased:
                    return self._manager.replay(
                        last, args, clone_outputs=self._clone_outputs
                    )

        sig = _layout_signature(args)
        if sig in self._disabled_sigs:
            return self._fn(*args)

        entry = self._manager.get(sig)
        if entry is not None:
            self._last_entry = entry
            try:
                return self._manager.replay(
                    entry, args, clone_outputs=self._clone_outputs
                )
            except _MUSAGraphOutputAliased:
                return self._manager.replay(
                    entry, args, clone_outputs=self._clone_outputs
                )
            except MUSAGraphInputDrift as drift:
                self._last_entry = None
                count = self._promotions_by_sig.get(sig, 0) + 1
                if count > _PROMOTION_LIMIT:
                    self._disabled_sigs.add(sig)
                    return self._fn(*args)
                self._promotions_by_sig[sig] = count
                prev_staged = self._staged_by_sig.get(sig, frozenset())
                self._staged_by_sig[sig] = prev_staged | frozenset(drift.positions)

        staged = self._staged_by_sig.get(sig, frozenset())
        try:
            entry = self._manager.capture(
                sig,
                self._fn,
                args,
                staged_positions=staged,
                warmup_on_copies=self._writes_inputs,
            )
            self._last_entry = entry
            out = _materialize_outputs(
                entry, clone_outputs=self._clone_outputs
            )
            if entry.single_output:
                return out[0]
            return entry.output_type(out)
        except Exception:
            if self._settings.pass_through_build_failures:
                raise
            log.warning(
                "MUSAGraph capture failed; falling back to %s",
                self._codegen_tag,
                exc_info=True,
            )
            self._disabled_sigs.add(sig)
            return self._fn(*args)


def clear_musagraph_cache() -> None:
    """Release all cached MUSAGraph instances across active compiled regions."""
    with _LIVE_MANAGERS_LOCK:
        managers = list(_LIVE_MANAGERS)
    for mgr in managers:
        mgr.clear()


def _atexit_cleanup() -> None:
    try:
        clear_musagraph_cache()
    except Exception:
        pass
    with _CAPTURE_STREAMS_LOCK:
        _CAPTURE_STREAMS.clear()


atexit.register(_atexit_cleanup)
