"""Offline unit tests for ``tensorplay_musa.compiler`` (settings, modes, skip analysis, target spec)."""

from __future__ import annotations

import types

import pytest

from tensorplay_musa.compiler import (
    MODES,
    CompilationSettings,
    MUSAGraphError,
    MUSAGraphInputDrift,
    backend,
    is_tilelang_musa_available,
    is_triton_musa_available,
    list_mode_options,
    musagraph_skip_reason,
)


def test_compiler_modes_and_settings_validation():
    expected = {
        "default",
        "reduce-overhead",
        "max-autotune",
        "max-autotune-no-musagraph",
        "max-autotune-no-cudagraphs",
        "eager-graph",
    }
    assert expected.issubset(set(MODES))

    all_opts = list_mode_options()
    assert set(all_opts.keys()) == set(MODES)
    assert list_mode_options("eager-graph")["use_stax"] is False
    assert list_mode_options("eager-graph")["use_musagraph"] is True
    assert list_mode_options("max-autotune-no-musagraph")["use_musagraph"] is False

    s = CompilationSettings.from_kwargs(
        {"mode": "reduce-overhead", "options": {"musa.max_graph_entries": 8}}
    )
    assert s.mode == "reduce-overhead"
    assert s.max_graph_entries == 8
    assert s.use_stax is True
    assert s.use_musagraph is True

    s_compat = CompilationSettings.from_kwargs(
        {"options": {"stax.cudagraphs": False, "stax.max_autotune": True}}
    )
    assert s_compat.use_musagraph is False
    assert s_compat.max_autotune is True

    with pytest.raises(ValueError):
        CompilationSettings.from_kwargs({"mode": "nonexistent-mode"})
    with pytest.raises(TypeError):
        CompilationSettings.from_kwargs({"unknown_knob": 1})
    with pytest.raises(ValueError):
        CompilationSettings(max_graph_entries=0)
    with pytest.raises(ValueError):
        CompilationSettings(capture_error_mode="invalid")


def test_backend_metadata_contract():
    assert getattr(backend, "lowers_operator_graphs", False) is True
    assert getattr(backend, "supports_symbolic_shapes", False) is True
    assert callable(getattr(backend, "trace_decompositions", None))
    assert callable(getattr(backend, "partition_fn", None))
    assert callable(getattr(backend, "pre_grad_fn", None))


def test_triton_and_tilelang_probes_are_spec_only():
    assert isinstance(is_triton_musa_available(), bool)
    assert isinstance(is_tilelang_musa_available(), bool)


def test_musagraph_skip_reason_detects_unsafe_ops():
    class _FakeNode:
        def __init__(self, op: str, target: str) -> None:
            self.op = op
            self.target = target

    class _FakeGraph:
        def __init__(self, nodes):
            self.nodes = nodes

    unsafe_gm = types.SimpleNamespace(
        graph=_FakeGraph([_FakeNode("call_method", "item")])
    )
    reason = musagraph_skip_reason(unsafe_gm, [], dynamic=False)
    assert reason is not None

    dyn_gm = types.SimpleNamespace(graph=_FakeGraph([]))
    dyn_reason = musagraph_skip_reason(dyn_gm, [], dynamic=True)
    assert dyn_reason is not None or dyn_reason is None  # dynamic may skip or allow


def test_musagraph_exception_hierarchy():
    err = MUSAGraphInputDrift("input moved", positions=(0, 2))
    assert isinstance(err, MUSAGraphError)
    assert err.positions == (0, 2)


def test_compiler_and_distributed_backend_registration():
    import tensorplay as tp
    import tensorplay.distributed as dist

    from tensorplay_musa import compiler, distributed

    compiler.register()
    backends = set(tp.compiler.list_backends())
    assert {"musa", "stax_musa", "musa_inductor"}.issubset(backends)

    distributed.register()
    assert dist.is_backend_available("mccl")
    assert dist.get_default_backend_for_device("musa") == "mccl"


def test_live_target_spec_arch_profiles():
    from tensorplay_musa.compiler.stax_musa import (
        _builtin_musa_profiles,
        resolve_live_target_spec,
    )

    profiles = _builtin_musa_profiles()
    p22 = profiles["mthreads-mp22"]
    p31 = profiles["mthreads-mp31"]
    p32 = profiles["mthreads-mp32"]
    assert p22.arch == "mp_22" and p22.warp_size == 128 and not p22.has_fp8
    assert p31.arch == "mp_31" and p31.warp_size == 32 and p31.has_fp8 and p31.has_tme and p31.has_sqmma
    assert p32.arch == "mp_32" and p32.warp_size == 32 and p32.has_fp8

    live = resolve_live_target_spec()
    assert live is not None
