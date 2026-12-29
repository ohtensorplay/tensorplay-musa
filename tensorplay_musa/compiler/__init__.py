"""Next-gen ``musa`` hybrid compiler backend for ``tensorplay.compile``.

Combines Stax Gen-3 fusion (with pluggable ``MusaTileProvider``, analytical
``mp_22``/``mp_31`` tile config selection, lazy Triton-MUSA ``mtgpu``, and
optional TileLang-MUSA lowering) with native multi-shape ``MUSAGraph``
capture/replay and shared private ``MemPool`` isolation — zero eager
``triton`` imports on startup.
"""

from __future__ import annotations

from .backend import backend, register
from .pointwise_fusion import (
    emit_pointwise_musa_source,
    fuse_gemm_residual,
    fuse_musa_graph_module,
    fuse_pointwise_musa,
)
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
    MusaTargetProfile,
    MusaTileConfig,
    MusaTileProvider,
    is_tilelang_musa_available,
    is_triton_musa_available,
    register_musa_tile_provider,
    register_stax_musa_backend,
    resolve_live_target_spec,
    select_musa_analytical_tile_config,
    unregister_musa_tile_provider,
)

__all__ = [
    "CompilationSettings",
    "MODES",
    "MUSAGraphError",
    "MUSAGraphInputDrift",
    "MUSAGraphManager",
    "MUSAGraphRunner",
    "MusaTargetProfile",
    "MusaTileConfig",
    "MusaTileProvider",
    "Settings",
    "backend",
    "clear_musagraph_cache",
    "emit_pointwise_musa_source",
    "fuse_gemm_residual",
    "fuse_musa_graph_module",
    "fuse_pointwise_musa",
    "is_tilelang_musa_available",
    "is_triton_musa_available",
    "list_mode_options",
    "musagraph_skip_reason",
    "register",
    "register_musa_tile_provider",
    "register_stax_musa_backend",
    "resolve_live_target_spec",
    "select_musa_analytical_tile_config",
    "unregister_musa_tile_provider",
]
