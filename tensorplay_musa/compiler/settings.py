"""Compilation settings for the next-gen ``musa`` hybrid compiler backend.

The ``musa`` backend pairs Stax Gen-3 kernel fusion (Triton-MUSA / optional
TileLang-MUSA) with native multi-shape ``MUSAGraph`` capture/replay.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

__all__ = ["CompilationSettings", "MODES", "Settings", "list_mode_options"]

#: Supported optimization presets for ``tp.compile(..., backend="musa", mode=...)``.
_MODE_PRESETS: dict[str, dict[str, Any]] = {
    "default": {
        "use_stax": True,
        "use_musagraph": True,
        "max_autotune": False,
        "coordinate_descent_tuning": False,
        "fusion": True,
    },
    "reduce-overhead": {
        "use_stax": True,
        "use_musagraph": True,
        "max_autotune": False,
        "coordinate_descent_tuning": False,
        "fusion": True,
        "warmup_iters": 2,
    },
    "max-autotune": {
        "use_stax": True,
        "use_musagraph": True,
        "max_autotune": True,
        "coordinate_descent_tuning": True,
        "fusion": True,
    },
    "max-autotune-no-musagraph": {
        "use_stax": True,
        "use_musagraph": False,
        "max_autotune": True,
        "coordinate_descent_tuning": True,
        "fusion": True,
    },
    "max-autotune-no-cudagraphs": {
        "use_stax": True,
        "use_musagraph": False,
        "max_autotune": True,
        "coordinate_descent_tuning": True,
        "fusion": True,
    },
    "eager-graph": {
        "use_stax": False,
        "use_musagraph": True,
        "max_autotune": False,
        "coordinate_descent_tuning": False,
        "fusion": False,
    },
}

MODES: tuple[str, ...] = tuple(_MODE_PRESETS.keys())

_CAPTURE_ERROR_MODES = frozenset({"global", "thread_local", "relaxed"})

_OPTION_KEYS = frozenset(
    {
        "mode",
        "use_stax",
        "use_musagraph",
        "max_autotune",
        "coordinate_descent_tuning",
        "freezing",
        "fusion",
        "max_graph_entries",
        "warmup_iters",
        "clone_outputs",
        "capture_error_mode",
        "pass_through_build_failures",
    }
)

_FRONTEND_KEYS = frozenset({"options", "name", "dynamic", "strict_native"})


def list_mode_options(mode: str | None = None) -> dict[str, Any]:
    """Return the option preset for ``mode``, or all mode presets when ``None``."""
    if mode is None:
        return {name: dict(preset) for name, preset in _MODE_PRESETS.items()}
    if mode not in _MODE_PRESETS:
        raise ValueError(
            f"unsupported musa compiler mode {mode!r}; expected one of {MODES}"
        )
    return dict(_MODE_PRESETS[mode])


@dataclass(frozen=True)
class CompilationSettings:
    """Immutable configuration for one ``backend="musa"`` compiled region."""

    mode: str = "default"
    use_stax: bool = True
    use_musagraph: bool = True
    max_autotune: bool = False
    coordinate_descent_tuning: bool = False
    freezing: bool = False
    fusion: bool = True
    max_graph_entries: int = 16
    warmup_iters: int = 2
    clone_outputs: bool = True
    capture_error_mode: str = "thread_local"
    pass_through_build_failures: bool = False

    def __post_init__(self) -> None:
        if self.mode not in _MODE_PRESETS:
            raise ValueError(
                f"unsupported musa compiler mode {self.mode!r}; expected one of {MODES}"
            )
        if not isinstance(self.max_graph_entries, int) or self.max_graph_entries < 1:
            raise ValueError(
                f"max_graph_entries must be a positive int, got {self.max_graph_entries!r}"
            )
        if not isinstance(self.warmup_iters, int) or self.warmup_iters < 1:
            raise ValueError(
                f"warmup_iters must be a positive int, got {self.warmup_iters!r}"
            )
        if self.capture_error_mode not in _CAPTURE_ERROR_MODES:
            raise ValueError(
                f"unsupported capture_error_mode {self.capture_error_mode!r}; "
                f"expected one of {sorted(_CAPTURE_ERROR_MODES)}"
            )

    @classmethod
    def from_kwargs(cls, kwargs: Mapping[str, Any]) -> "CompilationSettings":
        """Build settings from ``tp.compile(..., backend="musa", mode=..., options=...)``."""
        raw_options = kwargs.get("options")
        if raw_options is not None and not isinstance(raw_options, Mapping):
            raise TypeError(
                f"musa backend options must be a mapping, got {type(raw_options).__name__}"
            )
        options = dict(raw_options or {})

        normalized_options: dict[str, Any] = {}
        for key, value in options.items():
            if key.startswith("musa."):
                key = key[5:]
            elif key in ("stax.cudagraphs", "cudagraphs", "musagraphs"):
                key = "use_musagraph"
            elif key == "stax.max_autotune":
                key = "max_autotune"
            elif key == "stax.coordinate_descent_tuning":
                key = "coordinate_descent_tuning"
            elif key == "stax.freezing":
                key = "freezing"
            elif key == "stax.fusion":
                key = "fusion"
            normalized_options[key] = value

        unknown_kw = set(kwargs) - _OPTION_KEYS - _FRONTEND_KEYS
        unknown_opt = set(normalized_options) - _OPTION_KEYS
        unknown = unknown_kw | unknown_opt
        if unknown:
            raise TypeError(
                f"musa backend received unsupported option(s): {sorted(unknown)}"
            )

        mode = kwargs.get("mode")
        if "mode" in normalized_options:
            if mode is not None:
                raise TypeError("musa backend option 'mode' given twice")
            mode = normalized_options.pop("mode")
        resolved_mode = "default" if mode is None else str(mode)
        if resolved_mode not in _MODE_PRESETS:
            raise ValueError(
                f"unsupported musa compiler mode {resolved_mode!r}; expected one of {MODES}"
            )

        payload: dict[str, Any] = {"mode": resolved_mode}
        payload.update(_MODE_PRESETS[resolved_mode])

        if (
            kwargs.get("strict_native")
            and "pass_through_build_failures" not in normalized_options
        ):
            payload["pass_through_build_failures"] = True

        for key in _OPTION_KEYS - {"mode"}:
            in_opt = key in normalized_options
            in_kw = key in kwargs
            if in_opt and in_kw:
                raise TypeError(f"musa backend option {key!r} given twice")
            if in_opt:
                payload[key] = normalized_options[key]
            elif in_kw:
                payload[key] = kwargs[key]

        return cls(**payload)


Settings = CompilationSettings
