"""The MUSA backend against the host, kernel by kernel and end to end.

Needs a Moore Threads GPU and the MUSA SDK; skipped otherwise.  Every check
compares the device result with the same computation on the host.
"""

import os

import pytest

tp = pytest.importorskip("tensorplay")
tensorplay_musa = pytest.importorskip("tensorplay_musa")

if not tensorplay_musa.available():
    pytest.skip("MUSA SDK not installed", allow_module_level=True)

tensorplay_musa.load()
if not tp.musa.is_available():
    pytest.skip("no MUSA device", allow_module_level=True)

DTYPES = [tp.float32, tp.float16, tp.bfloat16]
TOL = {tp.float32: 1e-5, tp.float16: 2e-3, tp.bfloat16: 2e-2}


def close(actual, expected, dtype=tp.float32, scale=1.0):
    assert actual.device.type == "musa", actual.device
    got = actual.cpu().to(tp.float64)
    want = expected.to(tp.float64)
    assert tuple(got.shape) == tuple(want.shape), (tuple(got.shape), tuple(want.shape))
    if got.numel() == 0:
        return
    err = (got - want).abs().max().item()
    ref = max(want.abs().max().item(), 1.0) * scale
    assert err <= TOL[dtype] * ref * 10, f"max error {err} (tolerance {TOL[dtype] * ref * 10})"


def rand(*shape, dtype=tp.float32, seed=0):
    tp.manual_seed(seed)
    return tp.randn(*shape).to(dtype)


# -- placement, copies, casts ------------------------------------------------

def test_device_is_named_and_counted():
    assert tp.device("musa:0").type == "musa"
    assert tp.musa.device_count() >= 1
    assert tp.accelerator.current_accelerator().type == "musa"


@pytest.mark.parametrize("dtype", DTYPES + [tp.float64, tp.int64, tp.int32, tp.bool])
def test_round_trip(dtype):
    x = (rand(5, 7) * 10).to(dtype)
    y = x.to("musa")
    assert y.device.type == "musa" and y.dtype == dtype
    assert tp.equal(y.cpu(), x)


def test_strided_copies_both_ways():
    x = rand(6, 8)
    assert tp.equal(x.t().to("musa").cpu(), x.t())
    d = x.to("musa")
    assert tp.equal(d.t().cpu(), x.t())
    assert tp.equal(d[:, 1::3].cpu(), x[:, 1::3])
    out = tp.zeros(8, 6, device="musa")
    out.copy_(d.t())
    assert tp.equal(out.cpu(), x.t())


def test_broadcasting_copy_on_device():
    x = rand(3, 1)
    out = tp.zeros(3, 5, device="musa")
    out.copy_(x.to("musa"))
    assert tp.equal(out.cpu(), x.expand(3, 5))


@pytest.mark.parametrize("src", DTYPES + [tp.float64, tp.int64, tp.int32, tp.bool])
@pytest.mark.parametrize("dst", DTYPES + [tp.float64, tp.int64, tp.int32, tp.bool])
def test_casts_on_device(src, dst):
    x = (rand(4, 6) * 4).to(src)
    assert tp.equal(x.to("musa").to(dst).cpu(), x.to(dst))


@pytest.mark.parametrize("dtype", DTYPES + [tp.int64, tp.int32, tp.bool])
def test_fill_and_factories(dtype):
    x = tp.zeros(4, 5, device="musa", dtype=dtype)
    x.fill_(3)
    assert tp.equal(x.cpu(), tp.full((4, 5), 3).to(dtype))
    assert tp.equal(tp.ones_like(x).cpu(), tp.ones(4, 5).to(dtype))
    assert tp.equal(tp.full_like(x, 7).cpu(), tp.full((4, 5), 7).to(dtype))


# -- elementwise -------------------------------------------------------------

@pytest.mark.parametrize("dtype", DTYPES)
def test_binary_with_broadcasting(dtype):
    a = rand(6, 1, 5, dtype=dtype)
    b = rand(1, 4, 5, dtype=dtype)
    da, db = a.to("musa"), b.to("musa")
    for op in (tp.add, tp.sub, tp.mul, tp.maximum, tp.minimum):
        close(op(da, db), op(a, b), dtype)
    close(da / db, a / b, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_scalar_forms_and_host_scalars(dtype):
    a = rand(5, 7, dtype=dtype)
    da = a.to("musa")
    close(da + 2.5, a + 2.5, dtype)
    close(da - 1.5, a - 1.5, dtype)
    close(2.5 - da, 2.5 - a, dtype)
    close(da * 3.0, a * 3.0, dtype)
    close(da / 4.0, a / 4.0, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_in_place(dtype):
    a = rand(5, 7, dtype=dtype)
    b = rand(5, 7, dtype=dtype)
    da = a.to("musa")
    da.add_(b.to("musa"))
    close(da, a + b, dtype)
    da.mul_(2.0)
    close(da, (a + b) * 2.0, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", ["exp", "log", "sqrt", "rsqrt", "tanh", "sigmoid"])
def test_unary(dtype, name):
    a = rand(5, 7, dtype=dtype).abs() + 0.1
    da = a.to("musa")
    close(getattr(da, name)(), getattr(a, name)(), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_activations(dtype):
    a = rand(5, 7, dtype=dtype)
    da = a.to("musa")
    close(da.relu(), a.relu(), dtype)
    close(da.silu(), a.silu(), dtype)
    close(da.gelu(approximate="tanh"), a.gelu(approximate="tanh"), dtype, scale=4.0)


# -- matrix products ---------------------------------------------------------

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("ta", [False, True])
@pytest.mark.parametrize("tb", [False, True])
def test_mm_transposes(dtype, ta, tb):
    m, k, n = 7, 5, 6
    a = rand(m, k, dtype=dtype)
    b = rand(k, n, dtype=dtype)
    left = a.t() if ta else a
    right = b.t() if tb else b
    close(left.to("musa") @ right.to("musa"), left @ right, dtype, scale=8.0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_mm_shapes(dtype):
    for m, k, n in [(1, 1, 1), (1, 7, 1), (128, 64, 256)]:
        close(rand(m, k, dtype=dtype).to("musa") @ rand(k, n, dtype=dtype).to("musa"),
              rand(m, k, dtype=dtype) @ rand(k, n, dtype=dtype), dtype, scale=8.0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_bmm_and_matmul_and_linear(dtype):
    a = rand(4, 5, 6, dtype=dtype)
    b = rand(4, 6, 7, dtype=dtype)
    close(tp.bmm(a.to("musa"), b.to("musa")), tp.bmm(a, b), dtype, scale=8.0)
    close(tp.matmul(a.to("musa"), b.to("musa")), tp.matmul(a, b), dtype, scale=8.0)

    x = rand(3, 5, dtype=dtype)
    w = rand(7, 5, dtype=dtype)
    bias = rand(7, dtype=dtype)
    close(tp.nn.functional.linear(x.to("musa"), w.to("musa"), bias.to("musa")),
          tp.nn.functional.linear(x, w, bias), dtype, scale=8.0)


# -- reductions and softmax --------------------------------------------------

@pytest.mark.parametrize("dtype", DTYPES)
def test_reductions(dtype):
    a = rand(4, 6, dtype=dtype)
    da = a.to("musa")
    close(da.sum(), a.sum(), dtype)
    close(da.sum(dim=1), a.sum(dim=1), dtype)
    close(da.sum(dim=[0, 1]), a.sum(dim=[0, 1]), dtype)
    close(da.mean(dim=0), a.mean(dim=0), dtype)
    close(da.amax(dim=1), a.amax(dim=1), dtype)
    close(da.amin(dim=1), a.amin(dim=1), dtype)
    close(da.sum(dim=1, keepdim=True), a.sum(dim=1, keepdim=True), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_long_reductions(dtype):
    a = rand(257, dtype=dtype)
    close(a.to("musa").sum(), a.sum(), dtype)
    a2 = rand(64, 1023, dtype=dtype)
    close(a2.to("musa").sum(dim=1), a2.sum(dim=1), dtype, scale=4.0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dim", [-1, 0])
def test_softmax_and_log_softmax(dtype, dim):
    a = rand(9, 11, dtype=dtype)
    da = a.to("musa")
    close(tp.softmax(da, dim=dim), tp.softmax(a, dim=dim), dtype, scale=4.0)
    close(tp.log_softmax(da, dim=dim), tp.log_softmax(a, dim=dim), dtype, scale=8.0)


# -- autograd and end to end -------------------------------------------------

@pytest.mark.parametrize("dtype", DTYPES)
def test_squared_error_backward(dtype):
    x = rand(8, 5, dtype=dtype)
    target = rand(8, 5, dtype=dtype)
    dx = x.to("musa").requires_grad_()
    loss = ((dx - target.to("musa")) ** 2).mean()
    loss.backward()
    assert dx.grad is not None and dx.grad.device.type == "musa"
    close(dx.grad, 2 * (x - target) / x.numel(), dtype, scale=8.0)


def test_training_step_matches_host():
    import tensorplay.nn as nn

    tp.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 1))
    x = rand(32, 16)
    y = rand(32, 1)

    def step(tensors, lr):
        params = [t for t in tensors]
        opt = tp.optim.SGD(params, lr=lr)
        out = model(x)
        loss = ((out - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        return loss.item()

    # Same initial weights on both devices.
    host_state = [p.detach().clone() for p in model.parameters()]

    model.to("cpu")
    host_loss = step([p for p in model.parameters()], 0.05)

    model.to("musa")
    with tp.no_grad():
        for p, h in zip(model.parameters(), host_state):
            p.copy_(h.to("musa"))
    device_loss = step([p for p in model.parameters()], 0.05)

    assert abs(host_loss - device_loss) <= 1e-4 * max(abs(host_loss), 1.0)


def test_operator_without_musa_kernel_runs_on_host():
    a = rand(4, 6).to("musa")
    # Sort has no device kernel yet; the fallback must return a MUSA tensor.
    out = a.sort(dim=-1)
    assert out.values.device.type == "musa"
    tp.manual_seed(0)
    ref = tp.randn(4, 6).sort(dim=-1)
    assert tp.equal(out.values.cpu(), ref.values)


# -- memory ------------------------------------------------------------------

def test_memory_statistics():
    tp.musa.empty_cache()
    tp.musa.reset_peak_memory_stats()
    before = tp.musa.memory_allocated()
    x = tp.zeros(1024, 1024, device="musa")
    after = tp.musa.memory_allocated()
    assert after > before
    assert tp.musa.max_memory_allocated() >= after
    assert tp.musa.memory_reserved() >= after
    del x
    assert tp.musa.memory_allocated() == before
    tp.musa.empty_cache()
    assert tp.musa.memory_reserved() >= tp.musa.memory_allocated()