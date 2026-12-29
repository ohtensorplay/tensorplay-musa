"""Next-gen ``musa`` compiler backend for ``tensorplay.compile(backend="musa")``.

Two-stage hybrid pipeline modeled on ``tensorplay-npu`` v0.2.0:
1. **Stage 1 — Stax Gen-3 Fusion**: lowers pointwise, reduction, norm, and
   backward graphs through TensorPlay's Stax Gen-3 + lazy Triton-MUSA
   (``mtgpu``/FlagTree) or optional TileLang-MUSA (with ``stax.cudagraphs=False``).
2. **Stage 2 — Native Multi-Shape MUSAGraph Capture/Replay**: captures static
   MUSA regions into an LRU cache of ``tp.musa.MUSAGraph`` instances sharing a
   private ``MemPool`` with zero-copy static weight binding and adaptive drift
   promotion.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from typing import Any

from .pointwise_fusion import fuse_musa_graph_module
from .runtime import MUSAGraphRunner, musagraph_skip_reason
from .settings import CompilationSettings

__all__ = ["backend", "register"]

log = logging.getLogger(__name__)


def _ensure_musa_ready() -> None:
    import tensorplay_musa

    if not tensorplay_musa.is_loaded():
        tensorplay_musa.load()


def _lower_with_stax(
    graph_module: Any,
    example_inputs: list[Any],
    settings: CompilationSettings,
    *,
    dynamic: bool | None,
) -> tuple[Callable[..., Any], bool]:
    """Run Stax Gen-3 lowering without CUDA-only cudagraph wrapping."""
    from . import stax_musa

    if not stax_musa.is_triton_musa_available():
        return graph_module, False
    stax_musa.register_stax_musa_backend(eager=True)

    from tensorplay.compiler.backends.stax.backend import stax as stax_backend

    stax_options: dict[str, bool] = {
        "stax.fusion": bool(settings.fusion),
        "stax.cudagraphs": False,
        "stax.max_autotune": bool(settings.max_autotune),
        "stax.coordinate_descent_tuning": bool(settings.coordinate_descent_tuning),
        "stax.freezing": bool(settings.freezing),
    }
    try:
        compiled = stax_backend(
            graph_module,
            example_inputs,
            mode="default",
            options=stax_options,
            dynamic=dynamic,
            strict_native=bool(settings.pass_through_build_failures),
        )
    except Exception:
        if settings.pass_through_build_failures:
            raise
        log.warning(
            "Stax lowering failed for musa region; falling back to native MUSA eager/graph",
            exc_info=True,
        )
        return graph_module, False

    return compiled, (compiled is not graph_module)


def _publish_tag(callable_obj: Any, tag: str, *, is_backward: bool) -> None:
    try:
        callable_obj._tensorplay_codegen = tag
        callable_obj._tensorplay_backward_codegen = tag if is_backward else None
    except AttributeError:
        pass


def _backend(
    graph_module: Any,
    example_inputs: list[Any],
    **kwargs: Any,
) -> Callable[..., Any]:
    _ensure_musa_ready()
    settings = CompilationSettings.from_kwargs(kwargs)
    dynamic = kwargs.get("dynamic")
    is_backward = bool(getattr(graph_module, "meta", {}).get("aot_backward", False))

    used_stax = False
    used_native_fusion = False
    compiled: Callable[..., Any] = graph_module
    if settings.use_stax:
        compiled, used_stax = _lower_with_stax(
            graph_module, example_inputs, settings, dynamic=dynamic
        )
    if not used_stax and settings.fusion:
        compiled, used_native_fusion = fuse_musa_graph_module(
            compiled,
            example_inputs,
            pass_through_build_failures=bool(settings.pass_through_build_failures),
        )

    if used_stax:
        stage1_tag = "musa-stax"
    elif used_native_fusion:
        stage1_tag = "musa-fused"
    else:
        stage1_tag = "musa-eager"

    if settings.use_musagraph:
        skip = musagraph_skip_reason(graph_module, example_inputs, dynamic=dynamic)
        if skip is None:
            tag = f"{stage1_tag}+musagraph"
            runner = MUSAGraphRunner(
                compiled,
                graph_module,
                example_inputs,
                settings,
                codegen_tag=tag,
            )
            _publish_tag(runner, tag, is_backward=is_backward)
            return runner
        log.debug("skipping MUSAGraph wrap on musa region: %s", skip)
        try:
            graph_module._musa_graph_skip_reason = skip
        except AttributeError:
            pass

    _publish_tag(compiled, stage1_tag, is_backward=is_backward)
    return compiled


_backend.lowers_operator_graphs = True  # type: ignore[attr-defined]
_backend.supports_symbolic_shapes = True  # type: ignore[attr-defined]


def _trace_decompositions() -> Any:
    from tensorplay.compiler.backends.stax.op_lowerings import trace_decompositions

    return trace_decompositions()


def _partition_fn(*args: Any, **kwargs: Any) -> Any:
    from tensorplay.compiler.backends.stax.backend import stax as stax_backend

    return stax_backend.partition_fn(*args, **kwargs)


def _pre_grad_fn(graph_module: Any) -> Any:
    from tensorplay.compiler.backends.stax.backend import stax as stax_backend

    fn = getattr(stax_backend, "pre_grad_fn", None)
    return fn(graph_module) if callable(fn) else graph_module


_backend.trace_decompositions = _trace_decompositions  # type: ignore[attr-defined]
_backend.partition_fn = _partition_fn  # type: ignore[attr-defined]
_backend.pre_grad_fn = _pre_grad_fn  # type: ignore[attr-defined]

def _decorate_capabilities(fn: Any) -> Any:
    if "tensorplay.compiler" not in sys.modules:
        return fn
    try:
        from tensorplay.compiler import BackendCapabilities, declares_capabilities

        return declares_capabilities(BackendCapabilities(optional_deps=()))(fn)
    except Exception:
        return fn


backend = _decorate_capabilities(_backend)


def register() -> None:
    """Register ``musa`` (plus ``stax_musa`` and ``musa_inductor`` aliases) with ``tensorplay.compiler``."""
    global backend
    try:
        import tensorplay as tp

        backend = _decorate_capabilities(_backend)
        reg = tp.compiler.register_backend
        listed = set(tp.compiler.list_backends())
    except Exception:
        return
    for name in ("musa", "stax_musa", "musa_inductor"):
        if name not in listed:
            try:
                reg(backend, name=name)
            except Exception:
                pass
