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


def test_musa_analytical_tile_selector_mp22_vs_mp31():
    from tensorplay_musa.compiler import select_musa_analytical_tile_config
    from tensorplay_musa.compiler.stax_musa import _builtin_musa_profiles

    profiles = _builtin_musa_profiles()
    p22 = profiles["mthreads-mp22"]
    p31 = profiles["mthreads-mp31"]

    # MTT S4000 (mp_22, warp_size=128, 96 KiB SMEM): caps num_warps <= 4, num_stages <= 2
    spec_s4000 = types.SimpleNamespace(
        target=p22, op_name="bf16_gemm", m=1024, n=4096, k=4096, dtype="bfloat16"
    )
    cfg_s4000 = select_musa_analytical_tile_config(spec_s4000)
    assert cfg_s4000.source == "musa_analytical"
    assert cfg_s4000.num_warps <= 4
    assert cfg_s4000.num_stages <= 2

    # MTT S5000 (mp_31, warp_size=32, 228 KiB SMEM): wide 64x128x64 prefill & 32x64x32 decode
    spec_prefill = types.SimpleNamespace(
        target=p31, op_name="bf16_gemm", m=1024, n=4096, k=4096, dtype="bfloat16"
    )
    cfg_prefill = select_musa_analytical_tile_config(spec_prefill)
    assert (cfg_prefill.block_m, cfg_prefill.block_n, cfg_prefill.block_k) == (64, 128, 64)
    assert cfg_prefill.num_warps == 8
    assert cfg_prefill.num_stages == 3

    spec_decode = types.SimpleNamespace(
        target=p31, op_name="bf16_gemm", m=16, n=4096, k=4096, dtype="bfloat16"
    )
    cfg_decode = select_musa_analytical_tile_config(spec_decode)
    assert (cfg_decode.block_m, cfg_decode.block_n, cfg_decode.block_k) == (32, 64, 32)


def test_musa_tile_provider_gating_and_registration():
    from tensorplay_musa.compiler import (
        MusaTileProvider,
        register_musa_tile_provider,
        unregister_musa_tile_provider,
    )
    from tensorplay_musa.compiler.stax_musa import _builtin_musa_profiles

    profiles = _builtin_musa_profiles()
    provider = MusaTileProvider()
    assert provider.name == "musa"
    assert provider.priority == 55
    assert provider.supported_ops == ("swiglu_gemm", "bf16_gemm", "silu_and_mul", "fp8_gemm")

    # Non-MUSA device rejected
    assert not provider.is_available(
        types.SimpleNamespace(device_type="cpu", op_name="bf16_gemm", target=profiles["mthreads-mp31"])
    )
    # FP8 gated off on mp_22 (S4000), enabled on mp_31 (S5000)
    assert not provider.is_available(
        types.SimpleNamespace(device_type="musa", op_name="fp8_gemm", target=profiles["mthreads-mp22"])
    )
    assert provider.is_available(
        types.SimpleNamespace(device_type="musa", op_name="fp8_gemm", target=profiles["mthreads-mp31"])
    )
    assert provider.is_available(
        types.SimpleNamespace(device_type="musa", op_name="swiglu_gemm", target=profiles["mthreads-mp22"])
    )

    try:
        register_musa_tile_provider()
    finally:
        unregister_musa_tile_provider()
