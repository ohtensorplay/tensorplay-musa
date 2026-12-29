"""Next-gen ``musa`` hybrid compiler backend for ``tensorplay.compile``.

Combines Stax Gen-3 fusion (with lazy FlagTree/Triton-MUSA ``mtgpu`` and
optional TileLang-MUSA lowering) with native multi-shape ``MUSAGraph``
capture/replay and shared private ``MemPool`` isolation — zero legacy
subprocess bridges, zero eager ``torch``/``triton`` imports on startup.
"""

from __future__ import annotations

from .backend import backend, register
from .runtime import (
    MUSAGraphError,
    MUSAGraphInputDrift,
    MUSAGraphManager,
    MUSAGraphRunner,
    clear_musagraph_cache,
    musagraph_skip_reason,
)
from .settings import MODES, CompilationSettings, Settings, list_mode_options
from .stax_musa import (
    is_tilelang_musa_available,
    is_triton_musa_available,
    register_stax_musa_backend,
    resolve_live_target_spec,
)

__all__ = [
    "CompilationSettings",
    "MODES",
    "MUSAGraphError",
    "MUSAGraphInputDrift",
    "MUSAGraphManager",
    "MUSAGraphRunner",
    "Settings",
    "backend",
    "clear_musagraph_cache",
    "is_tilelang_musa_available",
    "is_triton_musa_available",
    "list_mode_options",
    "musagraph_skip_reason",
    "register",
    "register_stax_musa_backend",
    "resolve_live_target_spec",
]
