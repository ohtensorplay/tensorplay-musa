"""Streams, events, and stream contexts for MUSA devices."""

from __future__ import annotations

import ctypes
import sys

import tensorplay as tp

from . import _library

__all__ = [
    "Event",
    "Stream",
    "StreamContext",
    "current_stream",
    "default_stream",
    "set_stream",
    "stream",
]


def _resolve_device(device=None) -> int:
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


def _check_rc(rc: int, context: str) -> None:
    if rc == 0:
        return
    msg = _library().tp_musa_last_error()
    text = msg.decode("utf-8", "replace") if msg else ""
    raise RuntimeError(f"{context}: {text}" if text else context)


class Event:
    """Synchronization and timing marker recorded on a MUSA stream."""

    __slots__ = ("_device", "_handle")

    def __init__(
        self,
        enable_timing: bool = False,
        blocking: bool = False,
        interprocess: bool = False,
        device=None,
    ) -> None:
        self._device = _resolve_device(device)
        handle = _library().tp_musa_event_create(
            self._device, int(enable_timing), int(blocking), int(interprocess)
        )
        if not handle:
            _check_rc(-1, "creating MUSA event failed")
        self._handle = int(handle)

    @property
    def musa_event(self) -> int:
        return self._handle

    @property
    def device(self) -> tp.device:
        return tp.device(f"musa:{self._device}")

    def record(self, stream: "Stream | None" = None) -> None:
        if stream is None:
            stream = current_stream(self._device)
        _check_rc(
            _library().tp_musa_event_record(
                ctypes.c_void_p(self._handle),
                ctypes.c_void_p(stream.musa_stream),
                stream.device_index,
            ),
            "recording MUSA event failed",
        )

    def wait(self, stream: "Stream | None" = None) -> None:
        if stream is None:
            stream = current_stream(self._device)
        stream.wait_event(self)

    def query(self) -> bool:
        return bool(_library().tp_musa_event_query(ctypes.c_void_p(self._handle)))

    def synchronize(self) -> None:
        _check_rc(
            _library().tp_musa_event_synchronize(ctypes.c_void_p(self._handle)),
            "synchronizing MUSA event failed",
        )

    def elapsed_time(self, end_event: "Event") -> float:
        ms = float(
            _library().tp_musa_event_elapsed(
                ctypes.c_void_p(self._handle),
                ctypes.c_void_p(end_event._handle),
            )
        )
        if ms < 0.0:
            _check_rc(-1, "computing elapsed time between MUSA events failed")
        return ms

    def __del__(self) -> None:
        handle = getattr(self, "_handle", 0)
        if not handle:
            return
        self._handle = 0
        if sys is None or sys.is_finalizing():
            return
        try:
            _library().tp_musa_event_destroy(ctypes.c_void_p(handle))
        except Exception:
            pass


class Stream:
    """Asynchronous command queue on a MUSA device."""

    __slots__ = ("_device", "_handle", "_owns")

    def __init__(
        self,
        device=None,
        priority: int = 0,
        _handle: int | None = None,
        _owns: bool = True,
    ) -> None:
        self._device = _resolve_device(device)
        self._owns = _owns
        if _handle is not None:
            self._handle = int(_handle)
        else:
            handle = _library().tp_musa_stream_create(self._device, int(priority))
            if not handle:
                _check_rc(-1, "creating MUSA stream failed")
            self._handle = int(handle)

    @property
    def musa_stream(self) -> int:
        """Raw ``musaStream_t`` handle."""
        return self._handle

    @property
    def raw_stream(self) -> int:
        """Device-agnostic raw stream handle (used by Stax GenericAcceleratorInterface)."""
        return self._handle

    @property
    def cuda_stream(self) -> int:
        """Accelerator-interop raw stream alias."""
        return self._handle

    @property
    def stream_id(self) -> int:
        return self._handle

    @property
    def handle(self) -> int:
        return self._handle

    @property
    def device_index(self) -> int:
        return self._device

    @property
    def device(self) -> tp.device:
        return tp.device(f"musa:{self._device}")

    def query(self) -> bool:
        return bool(_library().tp_musa_stream_query(ctypes.c_void_p(self._handle)))

    def synchronize(self) -> None:
        _check_rc(
            _library().tp_musa_stream_synchronize(
                ctypes.c_void_p(self._handle), self._device
            ),
            "synchronizing MUSA stream failed",
        )

    def wait_event(self, event: Event) -> None:
        _check_rc(
            _library().tp_musa_stream_wait_event(
                ctypes.c_void_p(self._handle),
                ctypes.c_void_p(event.musa_event),
                self._device,
            ),
            "waiting on MUSA event failed",
        )

    def wait_stream(self, other: "Stream") -> None:
        ev = Event(enable_timing=False, device=other.device_index)
        ev.record(other)
        self.wait_event(ev)

    def record_event(self, event: Event | None = None) -> Event:
        if event is None:
            event = Event(enable_timing=False, device=self._device)
        event.record(self)
        return event

    def __int__(self) -> int:
        return self._handle

    def __index__(self) -> int:
        return self._handle

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Stream)
            and self._handle == other._handle
            and self._device == other._device
        )

    def __hash__(self) -> int:
        return hash((self._handle, self._device))

    def __repr__(self) -> str:
        return (
            f"<tensorplay.musa.Stream device=musa:{self._device} "
            f"musa_stream={self._handle:#x}>"
        )

    def __del__(self) -> None:
        owns = getattr(self, "_owns", False)
        handle = getattr(self, "_handle", 0)
        if not owns or not handle:
            return
        self._owns = False
        self._handle = 0
        if sys is None or sys.is_finalizing():
            return
        try:
            _library().tp_musa_stream_destroy(ctypes.c_void_p(handle), self._device)
        except Exception:
            pass


def default_stream(device=None) -> Stream:
    idx = _resolve_device(device)
    handle = _library().tp_musa_default_stream(idx)
    return Stream(device=idx, _handle=int(handle or 0), _owns=False)


def current_stream(device=None) -> Stream:
    idx = _resolve_device(device)
    handle = _library().tp_musa_current_stream(idx)
    return Stream(device=idx, _handle=int(handle or 0), _owns=False)


def set_stream(s: Stream) -> None:
    _library().tp_musa_set_current_stream(
        s.device_index, ctypes.c_void_p(s.musa_stream)
    )


class StreamContext:
    """Context manager selecting a MUSA stream (and its device) for the block."""

    def __init__(self, s: Stream | None) -> None:
        self._stream = s
        self._prev_stream_handle: int | None = None
        self._prev_device: int | None = None

    def __enter__(self):
        if self._stream is None:
            return None
        cur_dev = int(tp._C._privateuse1_current_device())
        self._prev_device = cur_dev
        if self._stream.device_index != cur_dev:
            tp._C._privateuse1_set_device(self._stream.device_index)
        prev = _library().tp_musa_set_current_stream(
            self._stream.device_index, ctypes.c_void_p(self._stream.musa_stream)
        )
        self._prev_stream_handle = int(prev) if prev else 0
        return self._stream

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._stream is None:
            return
        if self._prev_stream_handle is not None:
            _library().tp_musa_set_current_stream(
                self._stream.device_index, ctypes.c_void_p(self._prev_stream_handle)
            )
        if (
            self._prev_device is not None
            and self._prev_device != self._stream.device_index
        ):
            tp._C._privateuse1_set_device(self._prev_device)


def stream(s: Stream | None) -> StreamContext:
    """Activate ``s`` on its device for the duration of a ``with`` block."""
    return StreamContext(s)
