"""The MUSA backend against the host, kernel by kernel and end to end.

Needs a Moore Threads GPU and the MUSA SDK; skipped otherwise.  Every check
compares the device result with the same computation on the host.
"""

import os

import pytest

from tests.conftest import has_real_musa_sdk

if not has_real_musa_sdk():
    pytest.skip("Real MUSA SDK and MTT GPU required (hardware tier)", allow_module_level=True)

tp = pytest.importorskip("tensorplay")
tensorplay_musa = pytest.importorskip("tensorplay_musa")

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


@pytest.mark.parametrize("dtype", [tp.int64, tp.int32])
def test_integer_scalar_arithmetic(dtype):
    a = tp.arange(12, dtype=dtype).reshape(3, 4)
    da = a.to("musa")
    assert tp.equal((da + 5).cpu(), a + 5)
    assert tp.equal((da - 3).cpu(), a - 3)
    assert tp.equal((6 - da).cpu(), 6 - a)
    assert tp.equal((da * 2).cpu(), a * 2)
    da2 = a.to("musa")
    da2.add_(1)
    assert tp.equal(da2.cpu(), a + 1)
    da2.mul_(3)
    assert tp.equal(da2.cpu(), (a + 1) * 3)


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
    a = rand(k, m, dtype=dtype) if ta else rand(m, k, dtype=dtype)
    b = rand(n, k, dtype=dtype) if tb else rand(k, n, dtype=dtype)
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
@pytest.mark.parametrize("dims", [[0, 2], [0, 2, 3], [1, 3], [0, 1, 3]])
@pytest.mark.parametrize("keepdim", [True, False])
def test_reductions_over_separated_axes(dtype, dims, keepdim):
    a = rand(3, 4, 5, 7, dtype=dtype)
    da = a.to("musa")
    close(da.sum(dim=dims, keepdim=keepdim), a.sum(dim=dims, keepdim=keepdim), dtype, scale=4.0)
    close(da.mean(dim=dims, keepdim=keepdim), a.mean(dim=dims, keepdim=keepdim), dtype, scale=4.0)
    close(da.amax(dim=dims, keepdim=keepdim), a.amax(dim=dims, keepdim=keepdim), dtype)
    close(da.amin(dim=dims, keepdim=keepdim), a.amin(dim=dims, keepdim=keepdim), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dim", [-1, 0])
def test_softmax_and_log_softmax(dtype, dim):
    a = rand(9, 11, dtype=dtype)
    da = a.to("musa")
    close(tp.softmax(da, dim=dim), tp.softmax(a, dim=dim), dtype, scale=4.0)
    close(tp.log_softmax(da, dim=dim), tp.log_softmax(a, dim=dim), dtype, scale=8.0)


# -- comparisons and logical operators ---------------------------------------

CMP_OPS = [tp.eq, tp.ne, tp.lt, tp.le, tp.gt, tp.ge]


@pytest.mark.parametrize("dtype", DTYPES)
def test_comparisons_with_broadcasting(dtype):
    a = (rand(6, 1, 5, dtype=dtype) * 2).to(dtype)
    b = (rand(1, 4, 5, dtype=dtype) * 2).to(dtype)
    da, db = a.to("musa"), b.to("musa")
    for op in CMP_OPS:
        got, want = op(da, db), op(a, b)
        assert got.dtype == tp.bool
        assert tuple(got.shape) == tuple(want.shape)
        assert tp.equal(got.cpu(), want)


@pytest.mark.parametrize("dtype", DTYPES + [tp.int64, tp.int32])
def test_comparisons_with_scalars(dtype):
    if dtype in (tp.int64, tp.int32):
        a = tp.arange(21, dtype=dtype) - 10
    else:
        a = (rand(21, dtype=dtype) * 4 - 2).to(dtype)
    da = a.to("musa")
    for scalar in (0.5, 3, -2.5):
        for op in CMP_OPS:
            got, want = op(da, scalar), op(a, scalar)
            assert got.dtype == tp.bool
            assert tp.equal(got.cpu(), want), (op, scalar, dtype)


def test_comparison_keeps_int64_precision():
    a = tp.tensor([2**40 + 1, 2**40 + 2, -(2**40) - 3], dtype=tp.int64)
    da = a.to("musa")
    assert tp.equal((da == 2**40 + 1).cpu(), a == 2**40 + 1)
    assert tp.equal((da < 2**40 + 2).cpu(), a < 2**40 + 2)
    assert tp.equal((da >= -(2**40) - 2).cpu(), a >= -(2**40) - 2)


@pytest.mark.parametrize("dtype", DTYPES + [tp.bool])
def test_logical_ops(dtype):
    if dtype == tp.bool:
        a = tp.tensor([[True, False, True], [False, False, True]])
        b = tp.tensor([[True, True, False], [False, True, True]])
    else:
        a = (rand(3, 1, 4, dtype=dtype) > 0).to(dtype)
        b = (rand(1, 5, 4, dtype=dtype) > 0).to(dtype)
    da, db = a.to("musa"), b.to("musa")
    for op in (tp.logical_and, tp.logical_or, tp.logical_xor):
        assert tp.equal(op(da, db).cpu(), op(a, b))
    assert tp.equal(tp.logical_not(da).cpu(), tp.logical_not(a))


# -- indexing and selection --------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES + [tp.int64, tp.bool])
def test_index_select_all_dims(dtype):
    if dtype == tp.int64:
        a = tp.arange(60, dtype=tp.int64).reshape(3, 4, 5) - 7
    elif dtype == tp.bool:
        a = tp.arange(60).reshape(3, 4, 5) % 2 == 0
    else:
        a = rand(3, 4, 5, dtype=dtype)
    da = a.to("musa")
    for dim, count in ((0, 3), (1, 4), (2, 5), (-1, 5), (-3, 3)):
        index = tp.tensor([count - 1, 0, count // 2], dtype=tp.int64)
        got = tp.index_select(da, dim, index.to("musa"))
        want = tp.index_select(a, dim, index)
        assert got.dtype == a.dtype
        assert tuple(got.shape) == tuple(want.shape)
        assert tp.equal(got.cpu(), want)


def test_index_select_noncontiguous():
    a = rand(5, 4).t()
    da = a.to("musa")
    index = tp.tensor([1, 0, 2], dtype=tp.int64)
    assert tp.equal(tp.index_select(da, 0, index.to("musa")).cpu(),
                    tp.index_select(a, 0, index))
    strided = tp.tensor([3, 4, 1, 2, 0], dtype=tp.int64)[::2]
    assert not strided.is_contiguous()
    assert tp.equal(tp.index_select(da, 1, strided.to("musa")).cpu(),
                    tp.index_select(a, 1, strided))


def test_index_select_int32_index():
    a = rand(4, 6)
    index = tp.tensor([3, 1, 0], dtype=tp.int32)
    assert tp.equal(tp.index_select(a.to("musa"), 1, index.to("musa")).cpu(),
                    tp.index_select(a, 1, index))


@pytest.mark.parametrize("dtype", DTYPES + [tp.int64, tp.bool])
def test_gather(dtype):
    if dtype == tp.bool:
        a = rand(4, 5) > 0
        index = tp.tensor([[0, 1, 2, 3, 0], [2, 2, 2, 2, 2], [3, 0, 3, 0, 3]],
                          dtype=tp.int64)
    elif dtype == tp.int64:
        a = tp.arange(20, dtype=tp.int64).reshape(4, 5) - 3
        index = tp.tensor([[0, 1, 2, 3, 0], [2, 2, 2, 2, 2], [3, 0, 3, 0, 3]],
                          dtype=tp.int64)
    else:
        a = rand(4, 5, dtype=dtype)
        index = tp.tensor([[0, 1, 2, 3, 0], [2, 2, 2, 2, 2], [3, 0, 3, 0, 3]],
                          dtype=tp.int64)
    got = tp.gather(a.to("musa"), 0, index.to("musa"))
    want = tp.gather(a, 0, index)
    assert got.dtype == a.dtype
    assert tp.equal(got.cpu(), want)

    a3 = rand(2, 4, 3, dtype=dtype if dtype != tp.bool else tp.float32)
    if dtype == tp.bool:
        a3 = a3 > 0
    index3 = tp.zeros(2, 4, 5, dtype=tp.int64) + tp.arange(5, dtype=tp.int64).reshape(1, 1, 5) % 3
    assert tp.equal(tp.gather(a3.to("musa"), 2, index3.to("musa")).cpu(),
                    tp.gather(a3, 2, index3))


def test_embedding_forward_backward():
    ref = tp.nn.Embedding(10, 6)
    got = tp.nn.Embedding(10, 6)
    got.load_state_dict(ref.state_dict())
    got.to("musa")
    ids = tp.tensor([[1, 2, 3], [4, 5, 1]], dtype=tp.int64)
    y_ref = ref(ids)
    y_got = got(ids.to("musa"))
    close(y_got, y_ref)
    y_ref.square().mean().backward()
    y_got.square().mean().backward()
    close(got.weight.grad, ref.weight.grad, scale=10.0)


@pytest.mark.parametrize("dtype", DTYPES + [tp.int64, tp.int32, tp.bool])
def test_masked_select(dtype):
    if dtype == tp.int64:
        a = tp.arange(24, dtype=tp.int64).reshape(2, 3, 4) - 5
    elif dtype == tp.int32:
        a = tp.arange(24, dtype=tp.int32).reshape(2, 3, 4) - 5
    elif dtype == tp.bool:
        a = tp.arange(24).reshape(2, 3, 4) % 3 == 0
    else:
        a = rand(2, 3, 4, dtype=dtype)
    mask = ~a if dtype == tp.bool else a.to(tp.float32) > 0
    got = tp.masked_select(a.to("musa"), mask.to("musa"))
    want = tp.masked_select(a, mask)
    assert got.dtype == a.dtype
    assert tuple(got.shape) == tuple(want.shape)
    assert tp.equal(got.cpu(), want)


def test_masked_select_broadcast_and_layouts():
    a = rand(4, 6).t()
    mask = tp.tensor([True, False, True, True, False, True]).reshape(6, 1)
    assert tp.equal(tp.masked_select(a.to("musa"), mask.to("musa")).cpu(),
                    tp.masked_select(a, mask))
    byte_mask = (rand(5, 3) > 0).to(tp.uint8)
    b = rand(5, 3)
    assert tp.equal(tp.masked_select(b.to("musa"), byte_mask.to("musa")).cpu(),
                    tp.masked_select(b, byte_mask))


def test_masked_select_empty_and_scalar():
    a = rand(3, 2)
    empty = tp.zeros(3, 2, dtype=tp.bool)
    got = tp.masked_select(a.to("musa"), empty.to("musa"))
    assert tuple(got.shape) == (0,)
    assert tuple(tp.masked_select(a, empty).shape) == (0,)
    scalar = tp.tensor(2.5)
    assert tp.equal(tp.masked_select(scalar.to("musa"), tp.tensor(True).to("musa")).cpu(),
                    tp.masked_select(scalar, tp.tensor(True)))


def test_masked_select_multiple_blocks():
    a = rand(5000)
    mask = (tp.arange(5000) % 7) < 3
    assert tp.equal(tp.masked_select(a.to("musa"), mask.to("musa")).cpu(),
                    tp.masked_select(a, mask))


@pytest.mark.parametrize("dtype", DTYPES + [tp.int64])
def test_masked_scatter(dtype):
    if dtype == tp.int64:
        base = tp.arange(12, dtype=tp.int64).reshape(3, 4)
        source = tp.tensor([100, 200, 300, 400, 500, 600], dtype=tp.int64)
    else:
        base = rand(3, 4, dtype=dtype)
        source = rand(6, dtype=dtype)
    mask = tp.tensor([[True, False, True, False], [False, True, False, True],
                      [True, False, True, False]])
    got = tp.masked_scatter(base.to("musa"), mask.to("musa"), source.to("musa"))
    want = tp.masked_scatter(base, mask, source)
    assert got.dtype == base.dtype
    assert tp.equal(got.cpu(), want)

    broadcast = tp.tensor([True, False, True, False])
    assert tp.equal(
        tp.masked_scatter(base.to("musa"), broadcast.to("musa"), source.to("musa")).cpu(),
        tp.masked_scatter(base, broadcast, source))


def test_masked_select_gradient():
    x = rand(3, 4).requires_grad_()
    weight = rand(3, 4)
    mask = rand(3, 4) > 0
    selected = tp.masked_select(x, mask)
    (selected * weight[mask]).sum().backward()

    mx = x.detach().to("musa").requires_grad_()
    mweight = weight.to("musa")
    mmask = mask.to("musa")
    mselected = tp.masked_select(mx, mmask)
    (mselected * mweight[mmask]).sum().backward()
    close(mx.grad, x.grad, scale=10.0)


@pytest.mark.parametrize("dtype", DTYPES + [tp.int64, tp.int32])
def test_scatter_assign(dtype):
    if dtype == tp.int64:
        base = tp.arange(60, dtype=tp.int64).reshape(3, 5, 4)
    elif dtype == tp.int32:
        base = tp.arange(60, dtype=tp.int32).reshape(3, 5, 4)
    else:
        base = rand(3, 5, 4, dtype=dtype)
    src = (tp.arange(60).reshape(3, 5, 4) + 100).to(dtype)
    index = (tp.arange(60).reshape(3, 5, 4) % 5).to(tp.int64)
    for dim, size in ((1, 5), (-2, 5)):
        got = tp.scatter(base.to("musa"), dim, index.to("musa"), src.to("musa"))
        want = tp.scatter(base, dim, index, src)
        assert got.dtype == base.dtype
        assert tp.equal(got.cpu(), want)

    flat = tp.scatter(base.to("musa"), 0, (tp.arange(60).reshape(3, 5, 4) % 3).to(tp.int64)
                      .to("musa"), src.to("musa"))
    assert tp.equal(flat.cpu(), tp.scatter(base, 0,
                                           (tp.arange(60).reshape(3, 5, 4) % 3).to(tp.int64),
                                           src))

    scalar = tp.scatter(base.to("musa"), 0,
                        (tp.arange(60).reshape(3, 5, 4) % 3).to(tp.int64).to("musa"), 7.5)
    assert tp.equal(scalar.cpu(), tp.scatter(base, 0,
                                             (tp.arange(60).reshape(3, 5, 4) % 3).to(tp.int64),
                                             7.5))


@pytest.mark.parametrize("dtype", DTYPES + [tp.int64])
def test_scatter_add(dtype):
    if dtype == tp.int64:
        base = tp.arange(24, dtype=tp.int64).reshape(4, 6)
    else:
        base = rand(4, 6, dtype=dtype)
    index = tp.tensor([[0, 3, 1, 5], [2, 0, 4, 1], [3, 5, 0, 2], [1, 2, 3, 4]],
                      dtype=tp.int64)
    src = tp.arange(16).reshape(4, 4).to(dtype)
    close(tp.scatter_add(base.to("musa"), 1, index.to("musa"), src.to("musa")),
          tp.scatter_add(base, 1, index, src), scale=10.0)

    repeated = tp.tensor([[0, 0, 0], [1, 1, 1]], dtype=tp.int64)
    loose = tp.arange(6).reshape(2, 3).to(dtype)
    base2 = tp.zeros(2, 3).to(dtype)
    close(tp.scatter_add(base2.to("musa"), 1, repeated.to("musa"), loose.to("musa")),
          tp.scatter_add(base2, 1, repeated, loose), scale=10.0)


def test_scatter_inplace_and_reduce():
    base = rand(3, 4)
    index = (tp.arange(12).reshape(3, 4) % 4).to(tp.int64)
    src = rand(3, 4)
    host = base.clone()
    host.scatter_(1, index, src)
    device = base.to("musa")
    device.scatter_(1, index.to("musa"), src.to("musa"))
    assert tp.equal(device.cpu(), host)

    reduce_index = tp.tensor([[0, 1, 2, 3, 4], [4, 3, 2, 1, 0], [1, 1, 1, 1, 1]],
                             dtype=tp.int64)
    b = rand(3, 5)
    s = rand(3, 5)
    close(tp.scatter_reduce(b.to("musa"), 1, reduce_index.to("musa"), s.to("musa"), "sum",
                            include_self=True),
          tp.scatter_reduce(b, 1, reduce_index, s, "sum", include_self=True), scale=10.0)


# -- dimension-indexed copy / accumulate / fill ------------------------------


@pytest.mark.parametrize("dtype", DTYPES + [tp.int64])
def test_index_add(dtype):
    if dtype == tp.int64:
        base = tp.arange(24, dtype=tp.int64).reshape(4, 6)
        src = tp.arange(12, dtype=tp.int64).reshape(4, 3)
    else:
        base = rand(4, 6, dtype=dtype)
        src = rand(4, 3, dtype=dtype)
    index = tp.tensor([0, 5, 2], dtype=tp.int64)
    close(tp.index_add(base.to("musa"), 1, index.to("musa"), src.to("musa")),
          tp.index_add(base, 1, index, src), scale=10.0)

    base2 = tp.zeros(3, 4).to(dtype)
    repeated = tp.tensor([1, 1], dtype=tp.int64)
    loose = tp.arange(6).reshape(3, 2).to(dtype)
    close(tp.index_add(base2.to("musa"), 1, repeated.to("musa"), loose.to("musa")),
          tp.index_add(base2, 1, repeated, loose), scale=10.0)

    scalar = tp.tensor(2.5).to(dtype)
    close(tp.index_add(base.to("musa"), 0, tp.tensor([0, 2], dtype=tp.int64).to("musa"),
                       scalar.to("musa")),
          tp.index_add(base, 0, tp.tensor([0, 2], dtype=tp.int64), scalar), scale=10.0)


@pytest.mark.parametrize("dtype", DTYPES + [tp.int64])
def test_index_copy(dtype):
    if dtype == tp.int64:
        base = tp.arange(24, dtype=tp.int64).reshape(4, 6)
        src = tp.arange(12, dtype=tp.int64).reshape(4, 3)
    else:
        base = rand(4, 6, dtype=dtype)
        src = rand(4, 3, dtype=dtype)
    picks = tp.tensor([0, 5, 2], dtype=tp.int64)
    got = tp.index_copy(base.to("musa"), 1, picks.to("musa"), src.to("musa"))
    want = tp.index_copy(base, 1, picks, src)
    assert got.dtype == base.dtype
    assert tp.equal(got.cpu(), want)

    row_src = rand(2, 6, dtype=dtype) if dtype != tp.int64 else tp.arange(
        12, dtype=tp.int64).reshape(2, 6)
    row_picks = tp.tensor([3, 1], dtype=tp.int64)
    assert tp.equal(
        tp.index_copy(base.to("musa"), 0, row_picks.to("musa"), row_src.to("musa")).cpu(),
        tp.index_copy(base, 0, row_picks, row_src))


@pytest.mark.parametrize("dtype", DTYPES + [tp.int64])
def test_index_fill(dtype):
    base = rand(4, 6, dtype=dtype) if dtype != tp.int64 else tp.arange(
        24, dtype=tp.int64).reshape(4, 6)
    index = tp.tensor([0, -1, 2], dtype=tp.int64)
    value = -3 if dtype == tp.int64 else -3.0
    got = tp.index_fill(base.to("musa"), 1, index.to("musa"), value)
    want = tp.index_fill(base, 1, index, value)
    assert got.dtype == base.dtype
    assert tp.equal(got.cpu(), want)

    tensor_value = tp.tensor(9.0).to(dtype)
    assert tp.equal(
        tp.index_fill(base.to("musa"), 0, tp.tensor([1], dtype=tp.int64).to("musa"),
                      tensor_value.to("musa")).cpu(),
        tp.index_fill(base, 0, tp.tensor([1], dtype=tp.int64), tensor_value))


def test_take():
    for dtype in DTYPES + [tp.int64]:
        if dtype == tp.int64:
            base = tp.arange(24, dtype=tp.int64).reshape(4, 6)
        else:
            base = rand(4, 6, dtype=dtype)
        index = tp.tensor([0, -1, 5, 2], dtype=tp.int64)
        got = tp.take(base.to("musa"), index.to("musa"))
        want = tp.take(base, index)
        assert got.dtype == base.dtype
        assert tuple(got.shape) == tuple(want.shape)
        assert tp.equal(got.cpu(), want)

    base = rand(3, 4)
    index = tp.tensor([[0, 1], [2, 3]], dtype=tp.int64)
    assert tp.equal(tp.take(base.to("musa"), index.to("musa")).cpu(), tp.take(base, index))


def test_index_backward_composites():
    grad = rand(3, 6)
    index = tp.tensor([0, 2, 4], dtype=tp.int64)
    assert tp.equal(
        tp.index_select_backward(grad.to("musa"), (5, 6), 0, index.to("musa")).cpu(),
        tp.index_select_backward(grad, (5, 6), 0, index))

    mask = tp.tensor([[True, False, True], [False, True, False]])
    go = rand(2, 3)
    assert tp.equal(
        tp.masked_scatter_backward(go.to("musa"), mask.to("musa"), (2, 3)).cpu(),
        tp.masked_scatter_backward(go, mask, (2, 3)))

    base = rand(4, 5)
    gather_index = tp.tensor([[0, 1, 2], [3, 4, 0], [1, 2, 3], [4, 0, 1]], dtype=tp.int64)
    gg = rand(4, 3)
    assert tp.equal(
        tp.gather_backward(gg.to("musa"), base.to("musa"), 1, gather_index.to("musa"),
                           False).cpu(),
        tp.gather_backward(gg, base, 1, gather_index, False))


def test_index_put_and_embedding():
    base = rand(12)
    index = tp.tensor([2, 5, 11, 0], dtype=tp.int64)
    src = rand(4)
    assert tp.equal(tp.put(base.to("musa"), index.to("musa"), src.to("musa"), False).cpu(),
                    tp.put(base, index, src, False))
    close(tp.put(base.to("musa"), index.to("musa"), src.to("musa"), True),
          tp.put(base, index, src, True), scale=10.0)

    a = rand(3, 4)
    values = rand(2, 4)
    row = tp.tensor([0, 2], dtype=tp.int64)
    assert tp.equal(
        tp.index_put(a.to("musa"), (row.to("musa"),), values.to("musa"), False).cpu(),
        tp.index_put(a, (row,), values, False))

    emb = tp.nn.Embedding(10, 6)
    device_emb = tp.nn.Embedding(10, 6)
    device_emb.load_state_dict(emb.state_dict())
    device_emb.to("musa")
    ids = tp.tensor([[1, 2, 3], [4, 5, 1]], dtype=tp.int64)
    emb(ids).square().mean().backward()
    device_emb(ids.to("musa")).square().mean().backward()
    close(device_emb.weight.grad, emb.weight.grad, scale=10.0)


# -- activations -------------------------------------------------------------


@pytest.mark.parametrize("name", ["relu6", "hardswish", "hardsigmoid", "selu", "mish"])
def test_activation(name):
    x = rand(2, 8)
    close(getattr(tp, name)(x.to("musa")), getattr(tp, name)(x), scale=10.0)


def test_activation_params():
    x = rand(2, 8)
    close(tp.leaky_relu(x.to("musa"), 0.1), tp.leaky_relu(x, 0.1), scale=10.0)
    close(tp.hardtanh(x.to("musa"), -0.5, 0.5), tp.hardtanh(x, -0.5, 0.5), scale=10.0)
    close(tp.elu(x.to("musa"), 1.0, 1.0, 1.0), tp.elu(x, 1.0, 1.0, 1.0), scale=10.0)
    close(tp.softplus(x.to("musa"), 1.0, 20.0), tp.softplus(x, 1.0, 20.0), scale=10.0)


# -- graph capture -----------------------------------------------------------


def test_graph_capture_replay():
    from tensorplay_musa.graph import Graph

    tp.manual_seed(0)
    w = rand(8, 4).to("musa")
    b = rand(4).to("musa")
    x = rand(2, 8).to("musa")
    graph = Graph()
    out = graph.capture(lambda: x @ w + b)
    assert graph.ready

    x2 = rand(2, 8).to("musa")
    x.copy_(x2)
    graph.replay()
    tensorplay_musa.runtime.synchronize()
    close(out, (x2 @ w + b).cpu(), scale=10.0)

    allocations, blocks = graph.stats()
    assert blocks >= 1
    graph.reset()
    assert not graph.ready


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
    tp.manual_seed(0)
    model = tp.nn.Sequential(tp.nn.Linear(12, 32), tp.nn.GELU(), tp.nn.Linear(32, 3))
    x, target = tp.randn(16, 12), tp.randint(0, 3, (16,))
    grads = {}
    for device in ("cpu", "musa"):
        m = model.to(device)
        m.zero_grad()
        loss = tp.nn.functional.cross_entropy(m(x.to(device)), target.to(device))
        loss.backward()
        grads[device] = (loss.detach().cpu(), [p.grad.cpu() for p in m.parameters()])
    ref_loss, ref_grads = grads["cpu"]
    loss, got = grads["musa"]
    assert abs(loss.item() - ref_loss.item()) < 1e-4
    for g, r in zip(got, ref_grads):
        assert (g - r).abs().max().item() < 1e-4


def test_operator_without_musa_kernel_runs_on_host():
    a = rand(4, 6).to("musa")
    # Sort has no device kernel yet; the fallback must return MUSA tensors.
    values, indices = a.sort(dim=-1)
    assert values.device.type == "musa"
    assert indices.device.type == "musa"
    ref_values, ref_indices = a.cpu().sort(dim=-1)
    assert tp.equal(values.cpu(), ref_values)
    assert tp.equal(indices.cpu(), ref_indices)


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

# -- profiler ----------------------------------------------------------------

def test_profiler_reports_device_time():
    from tensorplay.profiler import ProfilerActivity, profile, supported_activities

    assert ProfilerActivity.PrivateUse1 in supported_activities()
    a = rand(512, 512).to("musa")
    tp.mm(a, a)
    # Kernel-level records (when the activity library loads) and event pairs.
    for options in ({}, {"gpu_timing": True, "gpu_trace": False}):
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1],
                     **options) as prof:
            for _ in range(3):
                tp.mm(a, a).relu()
        rows = {row.key: row for row in prof.key_averages()}
        assert rows["mm"].count == 3 and rows["mm"].device_time_total > 0, options
        assert rows["relu"].device_time_total > 0, options
        assert "MUSA" in prof.key_averages().table(sort_by="device_time_total", row_limit=5)
        if prof.device_trace:
            # Each kernel joined to the operation that launched it.
            kernels = [r for r in prof.kineto_results() if r.activity_type() == "gpu_kernel"]
            assert kernels and all(r.op_slot() is not None for r in kernels)


# -- convolution -------------------------------------------------------------

CONV_CASES = [
    # dims, input shape, weight shape, bias shape, stride, padding, dilation, groups
    (2, (2, 4, 9, 8), (6, 4, 3, 3), (6,), 1, 1, 1, 1),
    (2, (2, 4, 9, 8), (6, 2, 3, 3), (6,), 2, 1, 2, 2),
    (2, (1, 8, 7, 7), (8, 4, 3, 3), None, 1, 0, 1, 2),
    (1, (2, 4, 11), (6, 4, 3), (6,), 2, 1, 1, 1),
    (3, (1, 4, 5, 6, 7), (3, 4, 3, 2, 2), None, 1, 1, 1, 1),
]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dims,shape,wshape,bshape,stride,pad,dil,groups", CONV_CASES)
def test_conv(dtype, dims, shape, wshape, bshape, stride, pad, dil, groups):
    x = rand(*shape, dtype=dtype)
    w = rand(*wshape, dtype=dtype)
    b = rand(*bshape, dtype=dtype) if bshape else None
    fn = getattr(tp.nn.functional, f"conv{dims}d")
    want = fn(x.float(), w.float(), None if b is None else b.float(), stride, pad, dil, groups)
    got = fn(x.to("musa"), w.to("musa"), None if b is None else b.to("musa"),
             stride, pad, dil, groups)
    close(got, want, dtype, scale=wshape[1] * 8.0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "dims,shape,wshape,bshape,stride,pad,groups,dil",
    [
        (2, (2, 4, 5, 5), (4, 2, 3, 3), (4,), 2, 1, 2, 1),
        (1, (2, 3, 7), (3, 2, 3), (2,), 2, 1, 1, 1),
    ],
)
def test_conv_transpose(dtype, dims, shape, wshape, bshape, stride, pad, groups, dil):
    x = rand(*shape, dtype=dtype)
    w = rand(*wshape, dtype=dtype)
    b = rand(*bshape, dtype=dtype)
    fn = getattr(tp.nn.functional, f"conv_transpose{dims}d")
    want = fn(x.float(), w.float(), b.float(), stride, pad, 0, groups, dil)
    got = fn(x.to("musa"), w.to("musa"), b.to("musa"), stride, pad, 0, groups, dil)
    close(got, want, dtype, scale=wshape[1] * 8.0)


@pytest.mark.parametrize("dtype", [tp.float32, tp.float16])
def test_conv_training_matches_host(dtype):
    tp.manual_seed(0)
    model = tp.nn.Sequential(
        tp.nn.Conv2d(3, 5, 3, padding=1),
        tp.nn.ReLU(),
        tp.nn.Conv2d(5, 2, 3, stride=2, padding=1),
    )
    x = tp.randn(2, 3, 8, 8).to(dtype)
    grads = {}
    for device in ("cpu", "musa"):
        model.to(device)
        model.zero_grad()
        loss = model(x.to(device)).square().mean()
        loss.backward()
        grads[device] = (loss.detach().cpu(), [p.grad.cpu() for p in model.parameters()])
    ref_loss, ref_grads = grads["cpu"]
    loss, got = grads["musa"]
    assert abs(loss.item() - ref_loss.item()) <= 1e-3 * max(abs(ref_loss.item()), 1.0)
    tol = 1e-4 if dtype == tp.float32 else 1e-2
    for g, r in zip(got, ref_grads):
        assert (g - r).abs().max().item() <= tol * max(r.abs().max().item(), 1.0)


# -- pooling -----------------------------------------------------------------

POOL_CASES = [
    # dims, input shape, kernel, stride, padding, dilation
    (2, (2, 3, 7, 8), (2, 2), (2, 2), (0, 0), (1, 1)),
    (2, (2, 3, 7, 8), (3, 3), (2, 2), (1, 1), (1, 1)),
    (2, (2, 3, 7, 8), (2, 2), (1, 1), (0, 0), (2, 2)),
    (1, (2, 3, 11), (3,), (2,), (1,), (1,)),
    (3, (1, 2, 5, 6, 7), (2, 2, 2), (2, 2, 2), (0, 0, 0), (1, 1, 1)),
]


def same_indices(actual, expected):
    assert tuple(actual.shape) == tuple(expected.shape)
    assert actual.dtype == tp.int64
    assert tp.equal(actual.cpu(), expected), (actual.cpu(), expected)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dims,shape,k,s,p,d", POOL_CASES)
def test_max_pool_matches_host(dtype, dims, shape, k, s, p, d):
    x = rand(*shape, dtype=dtype)
    fn = getattr(tp.nn.functional, f"max_pool{dims}d")
    want = fn(x.float(), k, s, p, d)
    got = fn(x.to("musa"), k, s, p, d)
    close(got, want, dtype)
    # The 1-D positions-reporting form is a host op that carries half
    # operands through its CPU implementation, which supports float32 only.
    if dims == 1 and dtype != tp.float32:
        return
    want_v, want_i = fn(x.float(), k, s, p, d, return_indices=True)
    got_v, got_i = fn(x.to("musa"), k, s, p, d, return_indices=True)
    close(got_v, want_v, dtype)
    same_indices(got_i, want_i)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "dims,shape,k,s,p",
    [
        (2, (2, 3, 7, 8), (2, 2), (2, 2), (0, 0)),
        (2, (2, 3, 7, 8), (3, 3), (2, 2), (1, 1)),
        (1, (2, 3, 11), (3,), (2,), (1,)),
        (3, (1, 2, 5, 6, 7), (2, 2, 2), (2, 2, 2), (0, 0, 0)),
    ],
)
@pytest.mark.parametrize("count_include_pad", [True, False])
def test_avg_pool_matches_host(dtype, dims, shape, k, s, p, count_include_pad):
    x = rand(*shape, dtype=dtype)
    fn = getattr(tp.nn.functional, f"avg_pool{dims}d")
    want = fn(x.float(), k, s, p, False, count_include_pad)
    got = fn(x.to("musa"), k, s, p, False, count_include_pad)
    close(got, want, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_avg_pool_ceil_and_divisor(dtype):
    x = rand(2, 3, 7, 8, dtype=dtype)
    fn = tp.nn.functional.avg_pool2d
    for kwargs in (
        dict(kernel_size=3, stride=2, padding=1, ceil_mode=True),
        dict(kernel_size=3, stride=2, padding=1, divisor_override=5),
    ):
        close(fn(x.to("musa"), **kwargs), fn(x.float(), **kwargs), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "dims,shape,out",
    [
        (2, (2, 3, 7, 8), (3, 4)),
        (2, (2, 3, 7, 8), (1, 1)),
        (2, (2, 3, 4, 5), (7, 9)),
        (1, (2, 3, 11), (5,)),
        (3, (1, 2, 5, 6, 7), (2, 3, 4)),
    ],
)
def test_adaptive_avg_pool_matches_host(dtype, dims, shape, out):
    x = rand(*shape, dtype=dtype)
    fn = getattr(tp.nn.functional, f"adaptive_avg_pool{dims}d")
    close(fn(x.to("musa"), out), fn(x.float(), out), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "dims,shape,out",
    [
        (2, (2, 3, 7, 8), (3, 4)),
        (2, (2, 3, 4, 5), (7, 9)),
        (1, (2, 3, 11), (5,)),
        (3, (1, 2, 5, 6, 7), (2, 3, 4)),
    ],
)
def test_adaptive_max_pool_matches_host(dtype, dims, shape, out):
    x = rand(*shape, dtype=dtype)
    fn = getattr(tp.nn.functional, f"adaptive_max_pool{dims}d")
    want_v, want_i = fn(x.float(), out, return_indices=True)
    got_v, got_i = fn(x.to("musa"), out, return_indices=True)
    close(got_v, want_v, dtype)
    same_indices(got_i, want_i)


def test_pool_matches_host_on_strided_input():
    tp.manual_seed(0)
    x = tp.randn(2, 8, 7, 9)[:, ::2]
    assert not x.is_contiguous()
    close(tp.nn.functional.max_pool2d(x.to("musa"), 2, 2),
          tp.nn.functional.max_pool2d(x, 2, 2))
    close(tp.nn.functional.avg_pool2d(x.to("musa"), 3, 2, 1),
          tp.nn.functional.avg_pool2d(x, 3, 2, 1))
    close(tp.nn.functional.adaptive_avg_pool2d(x.to("musa"), (2, 3)),
          tp.nn.functional.adaptive_avg_pool2d(x, (2, 3)))


def test_pooling_training_matches_host():
    tp.manual_seed(0)
    model = tp.nn.Sequential(
        tp.nn.Conv2d(3, 4, 3, padding=1),
        tp.nn.MaxPool2d(2, 2),
        tp.nn.ReLU(),
        tp.nn.AvgPool2d(2, 2),
        tp.nn.AdaptiveAvgPool2d(1),
    )
    x = tp.randn(2, 3, 8, 8)
    grads = {}
    for device in ("cpu", "musa"):
        model.to(device)
        model.zero_grad()
        loss = model(x.to(device)).square().mean()
        loss.backward()
        grads[device] = (loss.detach().cpu(), [p.grad.cpu() for p in model.parameters()])
    ref_loss, ref_grads = grads["cpu"]
    loss, got = grads["musa"]
    assert abs(loss.item() - ref_loss.item()) <= 1e-3 * max(abs(ref_loss.item()), 1.0)
    for g, r in zip(got, ref_grads):
        assert (g - r).abs().max().item() <= 1e-4 * max(r.abs().max().item(), 1.0)


# -- batch normalization -----------------------------------------------------

BN_CASES = [
    ("1d", (2, 4, 9), 4),
    ("2d", (2, 4, 7, 9), 4),
    ("3d", (2, 4, 3, 5, 6), 4),
]


def batch_norm_pair(kind, channels, dtype, affine):
    cls = {"1d": tp.nn.BatchNorm1d, "2d": tp.nn.BatchNorm2d,
           "3d": tp.nn.BatchNorm3d}[kind]
    ref = cls(channels, affine=affine)
    got = cls(channels, affine=affine)
    ref.load_state_dict(got.state_dict())
    got.to("musa")
    if dtype != tp.float32:
        ref.to(dtype)
        got.to(dtype)
    return ref, got


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("affine", [True, False])
@pytest.mark.parametrize("kind,shape,channels", BN_CASES)
def test_batch_norm_matches_host(dtype, affine, kind, shape, channels):
    ref, got = batch_norm_pair(kind, channels, dtype, affine)
    x = rand(*shape, dtype=tp.float32)
    ref.train(True)
    got.train(True)
    close(got(x.to("musa").to(dtype)), ref(x.to(dtype)), dtype, scale=4.0)
    # The running statistics are updated in place in training mode.
    for dst, src in ((got.running_mean, ref.running_mean),
                     (got.running_var, ref.running_var)):
        assert dst.dtype == src.dtype
        assert (dst.float().cpu() - src.float().cpu()).abs().max().item() <= 1e-4

    ref.train(False)
    got.train(False)
    close(got(x.to("musa").to(dtype)), ref(x.to(dtype)), dtype, scale=4.0)


@pytest.mark.parametrize("dtype", [tp.float32, tp.float16])
@pytest.mark.parametrize("kind,shape,channels", BN_CASES)
def test_batch_norm_training_matches_host(dtype, kind, shape, channels):
    ref, got = batch_norm_pair(kind, channels, dtype, True)
    x = rand(*shape, dtype=dtype)
    ref.train(True)
    got.train(True)
    xc = x.clone().requires_grad_(True)
    xm = x.to("musa").requires_grad_(True)
    ref.zero_grad()
    got.zero_grad()
    want = ref(xc).square().mean()
    have = got(xm).square().mean()
    want.backward()
    have.backward()
    tol = 1e-4 if dtype == tp.float32 else 1e-2
    assert abs(want.item() - have.item()) <= tol
    for g, r in ((xm.grad, xc.grad),
                 *zip([p.grad for p in got.parameters()],
                      [p.grad for p in ref.parameters()])):
        assert (g.float().cpu() - r.float().cpu()).abs().max().item() <= tol



# -- layer, group and instance normalization ---------------------------------

LN_CASES = [
    ((2, 5, 7), [7]),
    ((2, 5, 7), [5, 7]),
    ((2, 3, 4, 6), [4, 6]),
    ((2, 3, 4, 6), [6]),
]

GN_CASES = [
    ((2, 6, 5, 7), 3),
    ((2, 6, 5, 7), 2),
    ((2, 6, 5, 7), 6),
    ((2, 6, 11), 2),
]


def norm_pair(cls, args, dtype, affine):
    ref = cls(*args, elementwise_affine=affine) if cls is tp.nn.LayerNorm \
        else cls(*args, affine=affine)
    got = cls(*args, elementwise_affine=affine) if cls is tp.nn.LayerNorm \
        else cls(*args, affine=affine)
    ref.load_state_dict(got.state_dict())
    got.to("musa")
    if dtype != tp.float32:
        got.to(dtype)
    return ref, got


def norm_backward(ref, got, x, dtype, affine):
    # The host reference runs the same operand width as the device module.
    if dtype != tp.float32:
        ref = ref.to(dtype)
    xc = x.clone().requires_grad_(True)
    xm = x.to("musa").requires_grad_(True)
    ref.zero_grad()
    got.zero_grad()
    want = ref(xc).square().mean()
    have = got(xm).square().mean()
    want.backward()
    have.backward()
    tol = TOL[dtype] * 10
    assert abs(want.item() - have.item()) <= tol
    assert (xm.grad.float().cpu() - xc.grad.float().cpu()).abs().max().item() <= tol
    if affine:
        for a, b in zip([p.grad for p in got.parameters()],
                        [p.grad for p in ref.parameters()]):
            assert (a.float().cpu() - b.float().cpu()).abs().max().item() <= tol


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("affine", [True, False])
@pytest.mark.parametrize("shape,norm_shape", LN_CASES)
def test_layer_norm_matches_host(dtype, affine, shape, norm_shape):
    ref, got = norm_pair(tp.nn.LayerNorm, (norm_shape,), dtype, affine)
    x = rand(*shape, dtype=dtype)
    if dtype == tp.float32:
        close(got(x.to("musa")), ref(x), dtype, scale=4.0)
    else:
        # The float32 host reference reads the same values in its own width.
        close(got(x.to("musa")), ref(x.float()), dtype, scale=4.0)
    norm_backward(ref, got, x, dtype, affine)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("affine", [True, False])
@pytest.mark.parametrize("shape,groups", GN_CASES)
def test_group_norm_matches_host(dtype, affine, shape, groups):
    ref, got = norm_pair(tp.nn.GroupNorm, (groups, shape[1]), dtype, affine)
    x = rand(*shape, dtype=dtype)
    if dtype == tp.float32:
        close(got(x.to("musa")), ref(x), dtype, scale=4.0)
        norm_backward(ref, got, x, dtype, affine)
    else:
        # The host has no reduced-precision group norm; compare with a float32
        # reference over the same values, which bounds the rounding error.
        ref32 = tp.nn.GroupNorm(groups, shape[1], affine=affine)
        ref32.load_state_dict(ref.state_dict())
        close(got(x.to("musa")).float(), ref32(x.float()), dtype, scale=4.0)


def instance_args(x, params, use_input_stats, device):
    w, b, rm, rv = params
    return dict(
        input=x.to(device),
        running_mean=rm.to(device),
        running_var=rv.to(device),
        weight=None if w is None else w.to(device),
        bias=None if b is None else b.to(device),
        use_input_stats=use_input_stats,
        momentum=0.1,
        eps=1e-5,
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("affine", [True, False])
@pytest.mark.parametrize("use_input_stats", [True, False])
def test_instance_norm_matches_host(dtype, affine, use_input_stats):
    x = rand(3, 4, 5, 6, dtype=dtype)
    tp.manual_seed(7)
    c = x.size(1)
    w = tp.randn(c).to(dtype) if affine else None
    b = tp.randn(c).to(dtype) if affine else None
    rm = tp.randn(c).to(dtype) * 0.1
    rv = tp.rand(c).to(dtype) + 0.5
    params = (w, b, rm, rv)
    want = tp.nn.functional.instance_norm(
        **instance_args(x, params, use_input_stats, "cpu"))
    have = tp.nn.functional.instance_norm(
        **instance_args(x, params, use_input_stats, "musa"))
    close(have, want, dtype, scale=4.0)

    if dtype != tp.float32 or not use_input_stats:
        return
    xc = x.clone().requires_grad_(True)
    xm = x.to("musa").requires_grad_(True)
    want = tp.nn.functional.instance_norm(
        **instance_args(xc, params, use_input_stats, "cpu"))
    have = tp.nn.functional.instance_norm(
        **instance_args(xm, params, use_input_stats, "musa"))
    want.square().mean().backward()
    have.square().mean().backward()
    tol = TOL[dtype] * 10
    assert (xm.grad.float().cpu() - xc.grad.float().cpu()).abs().max().item() <= tol
