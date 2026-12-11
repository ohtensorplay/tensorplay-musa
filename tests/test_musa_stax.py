import pytest
import tensorplay as tp
import tensorplay_musa

if not tensorplay_musa.available():
    pytest.skip("MUSA SDK not installed", allow_module_level=True)

tensorplay_musa.load()
if not tp.musa.is_available():
    pytest.skip("MUSA device not available", allow_module_level=True)

import tensorplay_musa.compile as musa_compile  # noqa: E402
from tensorplay_musa import _stax_autotune  # noqa: E402


def _max_diff(a: tp.Tensor, b: tp.Tensor) -> float:
    return float((a.cpu().float() - b.cpu().float()).abs().max().item())


def test_stax_and_triton_musa_availability():
    assert musa_compile.stax_musa_available() is True
    assert isinstance(musa_compile.triton_musa_available(), bool)


def test_backend_stax_dispatch_musa_and_cpu():
    def fn(x, y):
        return (x * 2.0 + y).relu().sigmoid()

    compiled = tp.compile(fn, backend="stax")

    # MUSA path
    xm = tp.randn(8, 32, device="musa", dtype=tp.float32)
    ym = tp.randn(8, 32, device="musa", dtype=tp.float32)
    assert _max_diff(compiled(xm, ym), fn(xm, ym)) < 1e-5

    # CPU path (same backend="stax" name must still work on CPU)
    xc = tp.randn(8, 32, device="cpu", dtype=tp.float32)
    yc = tp.randn(8, 32, device="cpu", dtype=tp.float32)
    assert _max_diff(compiled(xc, yc), fn(xc, yc)) < 1e-5


def test_pointwise_strided_broadcast_mixed_dtype_and_multi_output():
    reports = []

    def tracking(gm, example_inputs):
        r = musa_compile.musa_stax_backend(gm, example_inputs)
        reports.append(getattr(r, "_musa_fusion_stats", {}))
        return r

    def fn(x, bias, scale):
        # x: non-contiguous transpose, bias: broadcast (1, C), scale: 0-D scalar
        h = (x * scale + bias).silu()
        out1 = h.half()
        out2 = (h > 0.0).float()
        return out1, out2

    compiled = tp.compile(fn, backend=tracking)
    x_base = tp.randn(32, 16, device="musa", dtype=tp.float32)
    x = x_base.t()  # non-contiguous (16, 32)
    bias = tp.randn(1, 32, device="musa", dtype=tp.float32)
    scale = tp.tensor(1.5, device="musa", dtype=tp.float32)

    ref1, ref2 = fn(x, bias, scale)
    o1, o2 = compiled(x, bias, scale)
    assert o1.dtype == tp.float16
    assert o2.dtype == tp.float32
    assert _max_diff(o1, ref1) < 1e-2
    assert _max_diff(o2, ref2) < 1e-5
    assert reports and reports[0]["fused_groups"] >= 1


def test_reduction_fusion_with_prologue_and_epilogue():
    reports = []

    def tracking(gm, example_inputs):
        r = musa_compile.musa_stax_backend(gm, example_inputs)
        reports.append(getattr(r, "_musa_fusion_stats", {}))
        return r

    def fn_sum_mean(x, bias):
        h = (x * 1.25 + bias).relu()
        s = h.sum(dim=-1, keepdim=True)
        return (s + 1.0).sqrt()

    def fn_max(x):
        return (x.abs() + 0.5).amax(dim=1) * 2.0

    c1 = tp.compile(fn_sum_mean, backend=tracking)
    c2 = tp.compile(fn_max, backend=tracking)

    x = tp.randn(16, 128, device="musa", dtype=tp.float32)
    b = tp.randn(1, 128, device="musa", dtype=tp.float32)
    assert _max_diff(c1(x, b), fn_sum_mean(x, b)) < 1e-4
    assert _max_diff(c2(x), fn_max(x)) < 1e-5
    assert any(r.get("reduction_fusions", 0) >= 1 for r in reports)


def test_norm_and_softmax_fusion():
    reports = []

    def tracking(gm, example_inputs):
        r = musa_compile.musa_stax_backend(gm, example_inputs)
        reports.append(getattr(r, "_musa_fusion_stats", {}))
        return r

    def fn_softmax(x, mask):
        p = tp.softmax(x + mask, dim=-1)
        return p * 2.0

    def fn_ln(x, w, b):
        y = tp.nn.functional.layer_norm(x * 1.1, (64,), w, b, 1e-5)
        return y.silu()

    def fn_rms(x, w):
        y = tp.nn.functional.rms_norm(x + 0.25, (64,), w, 1e-6)
        return y.relu()

    x = tp.randn(12, 64, device="musa", dtype=tp.float32)
    mask = tp.randn(1, 64, device="musa", dtype=tp.float32)
    w = tp.randn(64, device="musa", dtype=tp.float32)
    b = tp.randn(64, device="musa", dtype=tp.float32)

    for fn, args, tol in [
        (fn_softmax, (x, mask), 1e-4),
        (fn_ln, (x, w, b), 1e-4),
        (fn_rms, (x, w), 1e-4),
    ]:
        c = tp.compile(fn, backend=tracking)
        assert _max_diff(c(*args), fn(*args)) < tol

    assert len([r for r in reports if r.get("norm_softmax_fusions", 0) >= 1]) >= 3


def test_dynamic_shapes_symint():
    compile_count = 0

    def counting_stax(gm, example_inputs, **kwargs):
        nonlocal compile_count
        compile_count += 1
        return musa_compile.musa_stax_backend(gm, example_inputs, **kwargs)

    counting_stax.lowers_operator_graphs = True
    counting_stax.supports_symbolic_shapes = True

    def fn(x, y):
        return (x * 2.0 + y).silu().sum(dim=-1)

    compiled = tp.compile(fn, backend=counting_stax, dynamic=True)

    for rows, cols in [(8, 64), (24, 128), (15, 96)]:
        x = tp.randn(rows, cols, device="musa", dtype=tp.float32)
        y = tp.randn(1, cols, device="musa", dtype=tp.float32)
        assert _max_diff(compiled(x, y), fn(x, y)) < 1e-4

    assert compile_count == 1


def test_gemm_and_conv2d_max_autotune_and_cache():
    def gemm_fn(x, w, b, res):
        return tp.nn.functional.linear(x, w, b).silu() + res

    c_gemm = tp.compile(gemm_fn, backend="stax", mode="max-autotune")
    x = tp.randn(32, 64, device="musa", dtype=tp.float32)
    w = tp.randn(48, 64, device="musa", dtype=tp.float32)
    b = tp.randn(48, device="musa", dtype=tp.float32)
    res = tp.randn(32, 48, device="musa", dtype=tp.float32)
    assert _max_diff(c_gemm(x, w, b, res), gemm_fn(x, w, b, res)) < 2e-2

    def conv_fn(img, weight, bias):
        return tp.nn.functional.conv2d(img, weight, bias, stride=1, padding=1).relu()

    c_conv = tp.compile(conv_fn, backend="stax", mode="max-autotune")
    img = tp.randn(2, 8, 16, 16, device="musa", dtype=tp.float32)
    cw = tp.randn(16, 8, 3, 3, device="musa", dtype=tp.float32)
    cb = tp.randn(16, device="musa", dtype=tp.float32)
    assert _max_diff(c_conv(img, cw, cb), conv_fn(img, cw, cb)) < 2e-2

    # Verify autotune cache recorded decisions
    assert len(_stax_autotune._MEMORY_DECISIONS) >= 2


def test_backward_fusion_autograd():
    def model_fn(x, w, b):
        h = tp.nn.functional.linear(x, w, b)
        h = tp.nn.functional.layer_norm(h, (32,))
        p = tp.softmax(h.silu(), dim=-1)
        return (p * p).sum()

    compiled = tp.compile(model_fn, backend="stax")
    compiled_g = tp.compile(model_fn, backend="musa_stax_graphs")

    x_ref = tp.randn(16, 48, device="musa", dtype=tp.float32, requires_grad=True)
    w_ref = tp.randn(32, 48, device="musa", dtype=tp.float32, requires_grad=True)
    b_ref = tp.randn(32, device="musa", dtype=tp.float32, requires_grad=True)

    loss_ref = model_fn(x_ref, w_ref, b_ref)
    loss_ref.backward()

    for c_fn in (compiled, compiled_g):
        x = x_ref.detach().clone().requires_grad_(True)
        w = w_ref.detach().clone().requires_grad_(True)
        b = b_ref.detach().clone().requires_grad_(True)
        loss = c_fn(x, w, b)
        loss.backward()
        assert _max_diff(loss, loss_ref) < 1e-3
        assert _max_diff(x.grad, x_ref.grad) < 1e-3
        assert _max_diff(w.grad, w_ref.grad) < 1e-3
        assert _max_diff(b.grad, b_ref.grad) < 1e-3
