"""Multi-instance MUSA Graph capture and replay with private memory pools."""

from __future__ import annotations

import contextlib
import ctypes
import sys

import tensorplay as tp

from . import _library
from .streams import Stream, current_stream, stream as stream_context

__all__ = [
    "Graph",
    "MUSAGraph",
    "graph",
    "graph_pool_handle",
    "make_graphed_callables",
]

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


def graph_pool_handle() -> tuple[int, int]:
    """Return an opaque handle identifying a shareable private graph memory pool."""
    pool_id = int(_library().tp_musa_graph_pool_handle())
    return (0, pool_id)


def _pool_id(pool) -> int:
    if pool is None:
        return 0
    if isinstance(pool, tuple):
        return int(pool[1])
    return int(pool)


class MUSAGraph:
    """An independent captured sequence of MUSA work that replays in one launch."""

    def __init__(self) -> None:
        handle = _library().tp_musa_graph_create()
        if not handle:
            raise RuntimeError("could not allocate MUSA graph handle")
        self._handle = int(handle)
        self._outputs = None
        self._capture_stream: Stream | None = None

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
        capture_error_mode: str = "relaxed",
        capture_stream: Stream | None = None,
    ) -> None:
        mode = _CAPTURE_MODES.get(capture_error_mode, 2)
        s = capture_stream if capture_stream is not None else current_stream()
        self._capture_stream = s
        _check(
            _library().tp_musa_graph_capture_begin(
                ctypes.c_void_p(self._handle),
                s.device_index,
                ctypes.c_void_p(s.musa_stream),
                ctypes.c_uint64(_pool_id(pool)),
                int(mode),
            )
        )

    def capture_end(self) -> None:
        _check(_library().tp_musa_graph_capture_end(ctypes.c_void_p(self._handle)))

    def capture(self, body, pool=None, capture_stream: Stream | None = None):
        """Record one execution of ``body`` and return its outputs."""
        s = capture_stream if capture_stream is not None else current_stream()
        s.synchronize()
        self.capture_begin(pool=pool, capture_stream=s)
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

    def replay(self, replay_stream: Stream | None = None) -> None:
        if not self.ready:
            raise RuntimeError("nothing has been recorded yet")
        s = replay_stream if replay_stream is not None else current_stream()
        _check(
            _library().tp_musa_graph_replay(
                ctypes.c_void_p(self._handle),
                ctypes.c_void_p(s.musa_stream),
            )
        )

    def reset(self) -> None:
        _check(_library().tp_musa_graph_reset(ctypes.c_void_p(self._handle)))
        self._outputs = None
        self._capture_stream = None

    def stats(self) -> tuple[int, int]:
        """(allocations made during capture, blocks currently in the graph pool)."""
        out = (ctypes.c_int64 * 2)()
        _library().tp_musa_graph_stats(ctypes.c_void_p(self._handle), out)
        return int(out[0]), int(out[1])

    def _abandon(self) -> None:
        try:
            _library().tp_musa_graph_reset(ctypes.c_void_p(self._handle))
        except Exception:
            pass
        self._outputs = None
        self._capture_stream = None

    def __del__(self) -> None:
        if sys is None or sys.is_finalizing():
            return
        handle = getattr(self, "_handle", 0)
        if handle:
            try:
                _library().tp_musa_graph_destroy(ctypes.c_void_p(handle))
            except Exception:
                pass
            self._handle = 0


# Backward-compatible alias.
Graph = MUSAGraph


@contextlib.contextmanager
def graph(
    musa_graph: MUSAGraph,
    pool=None,
    stream: Stream | None = None,
    capture_error_mode: str = "relaxed",
):
    """Context manager capturing MUSA work into ``musa_graph``."""
    capture_stream = stream if stream is not None else Stream()
    caller_stream = current_stream(capture_stream.device_index)
    capture_stream.wait_stream(caller_stream)
    with stream_context(capture_stream):
        musa_graph.capture_begin(
            pool=pool,
            capture_error_mode=capture_error_mode,
            capture_stream=capture_stream,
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
    """Capture one or a tuple of forward callables into MUSA graphs.

    Returns graphed wrapper(s) that copy new inputs into static buffers,
    replay the captured graph, and return the static output buffer(s).
    """
    just_one = not isinstance(callables, tuple)
    funcs = (callables,) if just_one else callables
    args_list = (sample_args,) if just_one else sample_args
    shared_pool = pool if pool is not None else graph_pool_handle()

    wrapped = []
    for fn, args in zip(funcs, args_list):
        static_args = tuple(a.detach().clone() if isinstance(a, tp.Tensor) else a for a in args)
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
