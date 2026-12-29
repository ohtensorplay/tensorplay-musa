"""Multi-instance MUSA Graph capture and replay with private memory pools."""

from __future__ import annotations

import contextlib
import ctypes
import sys
import threading

import tensorplay as tp

from . import _library
from .streams import Stream, current_stream, stream as stream_context

__all__ = [
    "Graph",
    "MUSAGraph",
    "MemPool",
    "graph",
    "graph_pool_handle",
    "is_current_stream_capturing",
    "make_graphed_callables",
]

_CAPTURE_TLS = threading.local()


def _capture_counts() -> dict[int, int]:
    counts = getattr(_CAPTURE_TLS, "counts", None)
    if counts is None:
        counts = {}
        _CAPTURE_TLS.counts = counts
    return counts


def is_current_stream_capturing(device=None) -> bool:
    """Return True if a MUSA graph capture is currently active on this thread."""
    idx = _resolve_device_index(device)
    return _capture_counts().get(idx, 0) > 0

_CAPTURE_MODES = {
    "global": 0,
    "thread_local": 1,
    "relaxed": 2,
}


def _check(status: int) -> None:
    if status == 0:
        return
    message = _library().tp_musa_capture_last_error()
    text = message.decode("utf-8", "replace") if message else ""
    raise RuntimeError(text or "MUSA graph operation failed")


def _resolve_device_index(device=None) -> int:
    if device is None:
        return int(tp._C._privateuse1_current_device())
    if isinstance(device, int):
        return device
    idx = tp.device(device).index
    return (
        int(tp._C._privateuse1_current_device())
        if idx is None or idx < 0
        else int(idx)
    )


def graph_pool_handle() -> tuple[int, int]:
    """Return an opaque ``(0, pool_id)`` handle for a shareable private graph pool."""
    pool_id = int(_library().tp_musa_graph_pool_handle())
    return (0, pool_id)


def _pool_id(pool) -> int:
    if pool is None:
        return 0
    if isinstance(pool, MemPool):
        return int(pool.id[1])
    if isinstance(pool, MUSAGraph):
        return int(pool.pool()[1])
    if isinstance(pool, tuple):
        return int(pool[1])
    pool_fn = getattr(pool, "pool", None)
    if callable(pool_fn):
        return _pool_id(pool_fn())
    return int(pool)


class MemPool:
    """Private memory pool isolated from the default MUSA caching allocator pool."""

    def __init__(
        self,
        allocator=None,
        use_on_oom: bool = False,
        no_split: bool = False,
        device=None,
    ) -> None:
        self._allocator = allocator
        self._use_on_oom = bool(use_on_oom)
        self._no_split = bool(no_split)
        self._device = _resolve_device_index(device)
        self._pool_id = int(_library().tp_musa_graph_pool_handle())

    @property
    def id(self) -> tuple[int, int]:
        return (0, self._pool_id)

    @property
    def allocator(self):
        return self._allocator

    def use_count(self) -> int:
        return int(
            _library().tp_musa_graph_pool_use_count(self._device, self._pool_id)
        )

    def __repr__(self) -> str:
        return f"<tensorplay.musa.MemPool id={self._pool_id} device=musa:{self._device}>"


class MUSAGraph:
    """An independent captured sequence of MUSA work that replays in one launch.

    Compatible with both ``tp.musa.MUSAGraph`` and ``tp.accelerator.Graph``.
    """

    def __init__(self) -> None:
        lib = _library()
        handle = lib.tp_musa_graph_create()
        if not handle:
            raise RuntimeError("could not allocate MUSA graph handle")
        self._handle = int(handle)
        self._handle_ptr = ctypes.c_void_p(self._handle)
        self._raw_replay = lib.tp_musa_graph_replay
        self._raw_cur_stream = lib.tp_musa_current_stream
        self._outputs = None
        self._capture_stream: Stream | None = None
        self._capture_device: int = 0
        self._capturing_device: int | None = None
        self._ready_cached: bool = False

    @property
    def ready(self) -> bool:
        return bool(_library().tp_musa_graph_ready(ctypes.c_void_p(self._handle)))

    def pool(self) -> tuple[int, int]:
        """Pool handle backing allocations recorded in this graph."""
        pid = int(_library().tp_musa_graph_pool(ctypes.c_void_p(self._handle)))
        return (0, pid)

    def capture_begin(
        self,
        pool=None,
        capture_error_mode: str = "thread_local",
        stream: Stream | None = None,
        *,
        capture_stream: Stream | None = None,
    ) -> None:
        if capture_error_mode not in _CAPTURE_MODES:
            raise ValueError(
                f"invalid capture_error_mode {capture_error_mode!r}; "
                f"expected one of {sorted(_CAPTURE_MODES)}"
            )
        mode = _CAPTURE_MODES[capture_error_mode]
        target_stream = stream if stream is not None else capture_stream
        s = target_stream if target_stream is not None else current_stream()
        self._capture_stream = s
        self._capture_device = s.device_index
        self._ready_cached = False
        _check(
            _library().tp_musa_graph_capture_begin(
                ctypes.c_void_p(self._handle),
                s.device_index,
                ctypes.c_void_p(s.musa_stream),
                ctypes.c_uint64(_pool_id(pool)),
                int(mode),
            )
        )
        self._capturing_device = s.device_index
        counts = _capture_counts()
        counts[s.device_index] = counts.get(s.device_index, 0) + 1

    def _clear_capturing_flag(self) -> None:
        dev = getattr(self, "_capturing_device", None)
        if dev is not None:
            self._capturing_device = None
            counts = _capture_counts()
            cur = counts.get(dev, 0)
            if cur <= 1:
                counts.pop(dev, None)
            else:
                counts[dev] = cur - 1

    def capture_end(self) -> None:
        try:
            _check(_library().tp_musa_graph_capture_end(self._handle_ptr))
            self._ready_cached = True
        finally:
            self._clear_capturing_flag()

    def instantiate(self) -> None:
        """Verify the captured executable is ready (eagerly instantiated at ``capture_end``)."""
        if not self.ready:
            raise RuntimeError("MUSAGraph.instantiate() called before capture_end()")

    def capture(self, body, pool=None, capture_stream: Stream | None = None):
        """Record one execution of ``body`` and return its outputs."""
        s = capture_stream if capture_stream is not None else current_stream()
        s.synchronize()
        self.capture_begin(pool=pool, stream=s)
        try:
            with stream_context(s):
                outputs = body()
        except BaseException:
            self._abandon()
            raise
        try:
            self.capture_end()
        except BaseException:
            self._abandon()
            raise
        self._outputs = outputs
        return outputs

    def replay(
        self,
        stream: Stream | None = None,
        *,
        replay_stream: Stream | None = None,
    ) -> None:
        if not (self._ready_cached or self.ready):
            raise RuntimeError("nothing has been recorded yet")
        target = stream if stream is not None else replay_stream
        if target is None:
            raw_s = self._raw_cur_stream(self._capture_device)
            rc = self._raw_replay(self._handle_ptr, raw_s)
        else:
            rc = self._raw_replay(self._handle_ptr, ctypes.c_void_p(target.musa_stream))
        if rc != 0:
            _check(rc)

    def reset(self) -> None:
        self._clear_capturing_flag()
        self._ready_cached = False
        _check(_library().tp_musa_graph_reset(self._handle_ptr))
        self._outputs = None
        self._capture_stream = None

    def stats(self) -> tuple[int, int]:
        """(allocations made during capture, blocks currently in the graph pool)."""
        out = (ctypes.c_int64 * 2)()
        _library().tp_musa_graph_stats(ctypes.c_void_p(self._handle), out)
        return int(out[0]), int(out[1])

    def _abandon(self) -> None:
        self._clear_capturing_flag()
        self._ready_cached = False
        try:
            _library().tp_musa_graph_reset(self._handle_ptr)
        except Exception:
            pass
        self._outputs = None
        self._capture_stream = None

    def __del__(self) -> None:
        handle = getattr(self, "_handle", 0)
        if not handle:
            return
        self._handle = 0
        if sys is None or sys.is_finalizing():
            return
        try:
            _library().tp_musa_graph_destroy(ctypes.c_void_p(handle))
        except Exception:
            pass


# Alias required so ``tp.accelerator.Graph()`` resolves automatically on MUSA.
Graph = MUSAGraph


@contextlib.contextmanager
def graph(
    musa_graph: MUSAGraph,
    pool=None,
    stream: Stream | None = None,
    capture_error_mode: str = "thread_local",
):
    """Context manager capturing MUSA work into ``musa_graph``."""
    capture_stream = stream if stream is not None else Stream()
    caller_stream = current_stream(capture_stream.device_index)
    capture_stream.wait_stream(caller_stream)
    with stream_context(capture_stream):
        musa_graph.capture_begin(
            pool=pool,
            capture_error_mode=capture_error_mode,
            stream=capture_stream,
        )
        try:
            yield
        except BaseException:
            musa_graph._abandon()
            raise
        musa_graph.capture_end()
    caller_stream.wait_stream(capture_stream)


def make_graphed_callables(
    callables,
    sample_args,
    num_warmup_iters: int = 3,
    pool=None,
):
    """Capture one or a tuple of forward callables into MUSA graphs."""
    just_one = not isinstance(callables, tuple)
    funcs = (callables,) if just_one else callables
    args_list = (sample_args,) if just_one else sample_args
    shared_pool = pool if pool is not None else graph_pool_handle()

    wrapped = []
    for fn, args in zip(funcs, args_list):
        static_args = tuple(
            a.detach().clone() if isinstance(a, tp.Tensor) else a for a in args
        )
        s = Stream()
        s.wait_stream(current_stream())
        with stream_context(s):
            for _ in range(max(1, num_warmup_iters)):
                _ = fn(*static_args)
        current_stream().wait_stream(s)

        g = MUSAGraph()
        with graph(g, pool=shared_pool, stream=s):
            static_out = fn(*static_args)

        def _make_runner(_g, _static_args, _static_out):
            def _run(*new_args):
                for dst, src in zip(_static_args, new_args):
                    if isinstance(dst, tp.Tensor) and isinstance(src, tp.Tensor):
                        dst.copy_(src)
                _g.replay()
                return _static_out

            _run._musa_graph = _g
            return _run

        wrapped.append(_make_runner(g, static_args, static_out))

    return wrapped[0] if just_one else tuple(wrapped)
