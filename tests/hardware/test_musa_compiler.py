"""Hardware tests for next-gen ``backend="musa"`` (Stax Gen-3 + MUSAGraph)."""

from __future__ import annotations

import pytest

from tests.conftest import has_real_musa_sdk

if not has_real_musa_sdk():
    pytest.skip("Real MUSA SDK and MTT GPU required (hardware tier)", allow_module_level=True)

tp = pytest.importorskip("tensorplay")
tensorplay_musa = pytest.importorskip("tensorplay_musa")

tensorplay_musa.load()
if not tp.musa.is_available():
    pytest.skip("MUSA device not available", allow_module_level=True)


def _max_diff(a: tp.Tensor, b: tp.Tensor) -> float:
    return float((a.cpu().float() - b.cpu().float()).abs().max().item())


@pytest.mark.parametrize("mode", ["default", "reduce-overhead", "eager-graph"])
def test_backend_musa_modes_forward_accuracy(mode: str):
    def block(x, w1, w2):
        return (tp.nn.functional.silu(x @ w1) @ w2) + x

    compiled = tp.compile(block, backend="musa", mode=mode)
    x = tp.randn(32, 64, device="musa", dtype=tp.bfloat16)
    w1 = tp.randn(64, 128, device="musa", dtype=tp.bfloat16)
    w2 = tp.randn(128, 64, device="musa", dtype=tp.bfloat16)

    ref = block(x, w1, w2)
    out1 = compiled(x, w1, w2)
    out2 = compiled(x * 0.5, w1, w2)
    assert _max_diff(out1, ref) < 1e-1
    assert _max_diff(out2, block(x * 0.5, w1, w2)) < 1e-1


def test_backend_musa_multishape_graph_cache():
    def fn(x):
        return (x * 1.5 + 0.25).relu()

    compiled = tp.compile(fn, backend="musa", mode="reduce-overhead")
    for shape in ((8, 32), (16, 32), (8, 32)):
        x = tp.randn(*shape, device="musa", dtype=tp.float32)
        assert _max_diff(compiled(x), fn(x)) < 1e-5


def test_backend_musa_zero_host_fallbacks():
    def fn(x, w):
        return (x @ w).relu().sum()

    compiled = tp.compile(fn, backend="musa", mode="reduce-overhead")
    x = tp.randn(32, 64, device="musa", dtype=tp.bfloat16)
    w = tp.randn(64, 64, device="musa", dtype=tp.bfloat16)
    _ = compiled(x, w)
    with tensorplay_musa.count_host_fallbacks() as fb:
        _ = compiled(x, w)
    assert sum(fb.values()) == 0
