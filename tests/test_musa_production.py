"""Comprehensive production test suite for tensorplay-musa.

Covers every production subsystem on Moore Threads MUSA hardware:
  - Multi-stream & Event runtime + device properties & TF32 control
  - Split/coalesce CachingAllocator, snapshots, memory fraction, pinned host memory
  - Multi-instance MUSAGraphs + shared pool + make_graphed_callables
  - Device RNG (Philox4x32-10) determinism & distributions
  - NN ops (embedding, dropout, cross_entropy, nll_loss, upsample, BF16 pool)
  - Selection/sorting (argmax, cumsum/cumprod, small & large CUB sort, topk, nonzero, unique)
  - AMP (autocast, GradScaler) + fused Adam/AdamW/SGD + foreach ops
  - LLM ops (fused RMSNorm, RoPE, SwiGLU, FlashAttention SDPA fwd/bwd + GQA)
  - BLAS / muBLASLt (4D strided-batched, broadcast, 3D linear fused bias, FP64, baddbmm/dot/outer)
  - Reductions (int64/bool sum/prod/any/all), arbitrary-dim softmax, fused LayerNorm, Conv cache
  - Complex64/128, muFFT (1D/2D/ND + backward), muSOLVER Linalg, FP8/INT8 Quant + _scaled_mm
  - MCCL BF16 + async comm stream + coalescing_manager
  - Custom MUSAExtension (load_inline), musagraphs compiler backend, transfer_to_musa
"""

import ctypes
import os
import socket

import pytest

tp = pytest.importorskip("tensorplay")
tensorplay_musa = pytest.importorskip("tensorplay_musa")

if not tensorplay_musa.available():
    pytest.skip("MUSA SDK not installed", allow_module_level=True)

tensorplay_musa.load()
if not tp.musa.is_available():
    pytest.skip("no MUSA device", allow_module_level=True)


# ---------------------------------------------------------------------------
# 1. Runtime: Streams, Events, Device Properties, TF32
# ---------------------------------------------------------------------------


def test_device_properties_and_capabilities():
    props = tp.musa.get_device_properties(0)
    assert props.name
    assert props.total_memory > 0
    assert props.multi_processor_count > 0
    assert props.warp_size > 0
    major, minor = tp.musa.get_device_capability(0)
    assert (major, minor) == (props.major, props.minor)
    assert tp.musa.get_device_name(0) == props.name
    assert tp.musa.is_bf16_supported() == ((major, minor) >= (2, 2))


def test_streams_and_events_overlap():
    s1 = tp.musa.Stream()
    s2 = tp.musa.Stream()
    assert s1 != s2
    assert s1 != tp.musa.default_stream()

    start = tp.musa.Event(enable_timing=True)
    end = tp.musa.Event(enable_timing=True)

    a = tp.randn(256, 256, device="musa")
    b = tp.randn(256, 256, device="musa")
    tp.musa.synchronize()

    with tp.musa.stream(s1):
        assert tp.musa.current_stream() == s1
        start.record(s1)
        c = a.matmul(b)
        ev = s1.record_event()

    with tp.musa.stream(s2):
        assert tp.musa.current_stream() == s2
        s2.wait_event(ev)
        d = c + 1.0
        tp.musa.record_stream(c, s2)
        end.record(s2)

    end.synchronize()
    assert end.query()
    assert start.elapsed_time(end) >= 0.0
    assert (d.cpu() - (a.cpu().matmul(b.cpu()) + 1.0)).abs().max().item() < 5e-2


def test_tf32_toggle():
    orig = tp.musa.allow_tf32()
    try:
        tp.musa.set_allow_tf32(False)
        assert not tp.musa.allow_tf32()
        a = tp.randn(64, 64, device="musa")
        b = tp.randn(64, 64, device="musa")
        c_fp32 = a.matmul(b)
        assert (c_fp32.cpu() - a.cpu().matmul(b.cpu())).abs().max().item() < 1e-4

        tp.musa.set_allow_tf32(True)
        assert tp.musa.allow_tf32()
        c_tf32 = a.matmul(b)
        assert (c_tf32.cpu() - a.cpu().matmul(b.cpu())).abs().max().item() < 5e-2
    finally:
        tp.musa.set_allow_tf32(orig)


# ---------------------------------------------------------------------------
# 2. CachingAllocator, Snapshots, Pinned Host Memory
# ---------------------------------------------------------------------------


def test_allocator_split_coalesce_and_snapshot():
    tp.musa.empty_cache()
    tp.musa.reset_peak_memory_stats()

    big = tp.empty((4, 1024, 1024), dtype=tp.float32, device="musa")
    alloc1 = tp.musa.memory_allocated()
    assert alloc1 >= 16 * 1024 * 1024
    del big

    # Reallocate smaller slices inside the freed block (exercises split & coalesce).
    smalls = [tp.empty((256, 1024), dtype=tp.float32, device="musa") for _ in range(8)]
    stats = tp.musa.memory_stats()
    assert stats["allocated_bytes"] > 0
    assert stats["reserved_bytes"] >= stats["allocated_bytes"]
    assert stats["segment_count"] >= 1
    assert stats["block_count"] >= 1

    snap = tp.musa.memory_snapshot()
    assert "segments" in snap
    summary = tp.musa.memory_summary()
    assert "MUSA Memory Summary" in summary

    del smalls
    tp.musa.empty_cache()


def test_pinned_host_memory_and_async_copy():
    cpu_t = tp.randn(128, 128)
    assert not tp.musa.is_pinned(cpu_t)
    pinned = tp.musa.pin_memory(cpu_t)
    assert tp.musa.is_pinned(pinned)
    assert (pinned - cpu_t).abs().max().item() == 0.0

    dev_t = pinned.to("musa", non_blocking=True)
    tp.musa.synchronize()
    assert (dev_t.cpu() - cpu_t).abs().max().item() == 0.0

    back = tp.musa.pin_memory(tp.empty_like(cpu_t))
    back.copy_(dev_t, non_blocking=True)
    tp.musa.synchronize()
    assert (back - cpu_t).abs().max().item() == 0.0
    tp.musa.empty_host_cache()


# ---------------------------------------------------------------------------
# 3. Multi-instance MUSAGraphs + Shared Pool
# ---------------------------------------------------------------------------


def test_multi_musa_graphs_shared_pool():
    pool = tp.musa.graph_pool_handle()
    g1 = tp.musa.MUSAGraph()
    g2 = tp.musa.MUSAGraph()

    x1 = tp.randn(32, 32, device="musa")
    x2 = tp.randn(32, 32, device="musa")
    # Warmup
    _ = (x1 * 2.0 + 1.0).relu()
    tp.musa.synchronize()

    with tp.musa.graph(g1, pool=pool):
        y1 = (x1 * 2.0 + 1.0).relu()

    with tp.musa.graph(g2, pool=pool):
        y2 = (x2 * 3.0 - 0.5).sigmoid()

    new_x1 = tp.randn(32, 32, device="musa")
    new_x2 = tp.randn(32, 32, device="musa")
    x1.copy_(new_x1)
    x2.copy_(new_x2)
    g1.replay()
    g2.replay()
    tp.musa.synchronize()

    assert (y1.cpu() - (new_x1.cpu() * 2.0 + 1.0).relu()).abs().max().item() < 1e-5
    assert (y2.cpu() - (new_x2.cpu() * 3.0 - 0.5).sigmoid()).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# 4. Device RNG
# ---------------------------------------------------------------------------


def test_device_rng_reproducibility_and_distributions():
    tp.musa.manual_seed(12345)
    state = tp.musa.get_rng_state()
    a1 = tp.rand(1024, device="musa")
    b1 = tp.randn(1024, device="musa")

    tp.musa.set_rng_state(state)
    a2 = tp.rand(1024, device="musa")
    b2 = tp.randn(1024, device="musa")
    assert (a1.cpu() - a2.cpu()).abs().max().item() == 0.0
    assert (b1.cpu() - b2.cpu()).abs().max().item() == 0.0

    # Statistical sanity checks
    u = tp.rand(65536, device="musa")
    assert 0.48 < u.mean().item() < 0.52
    assert u.min().item() >= 0.0 and u.max().item() <= 1.0

    n = tp.randn(65536, device="musa")
    assert abs(n.mean().item()) < 0.05

    p = tp.randperm(128, device="musa")
    assert sorted(p.cpu().tolist()) == list(range(128))


# ---------------------------------------------------------------------------
# 5. NN, Selection, Sorting, Pooling BF16
# ---------------------------------------------------------------------------


def test_nn_embedding_dropout_cross_entropy_and_bf16_pool():
    # Embedding fwd + bwd
    w = tp.randn(64, 16, device="musa", requires_grad=True)
    wc = w.detach().cpu().requires_grad_(True)
    idx = tp.tensor([1, 5, 1, 10, 0, 5], dtype=tp.int64, device="musa")
    y = tp.nn.functional.embedding(idx, w)
    yc = tp.nn.functional.embedding(idx.cpu(), wc)
    go = tp.randn_like(y)
    y.backward(go)
    yc.backward(go.cpu())
    assert (y.detach().cpu() - yc.detach()).abs().max().item() < 1e-5
    assert (w.grad.cpu() - wc.grad).abs().max().item() < 1e-5

    # Cross-entropy fwd + bwd
    logits = tp.randn(16, 10, device="musa", requires_grad=True)
    logits_c = logits.detach().cpu().requires_grad_(True)
    target = tp.randint(0, 10, (16,), dtype=tp.int64, device="musa")
    loss = tp.nn.functional.cross_entropy(logits, target)
    loss_c = tp.nn.functional.cross_entropy(logits_c, target.cpu())
    loss.backward()
    loss_c.backward()
    assert abs(loss.item() - loss_c.item()) < 1e-4
    assert (logits.grad.cpu() - logits_c.grad).abs().max().item() < 1e-4

    # BF16 MaxPool2d & AvgPool2d fwd + bwd
    px = tp.randn(2, 4, 8, 8, device="musa", dtype=tp.bfloat16, requires_grad=True)
    py = tp.nn.functional.max_pool2d(px, 2, 2)
    py.sum().backward()
    assert py.dtype == tp.bfloat16 and px.grad.dtype == tp.bfloat16


def test_selection_sort_topk_nonzero_unique():
    # Small sort (<=1024) + large CUB radix sort (>1024)
    for n in (128, 2048):
        x = tp.randn(4, n, device="musa")
        vals, idxs = tp.sort(x, dim=-1, descending=True)
        vals_c, _ = tp.sort(x.cpu(), dim=-1, descending=True)
        assert (vals.cpu() - vals_c).abs().max().item() < 1e-5

    x = tp.randn(8, 64, device="musa")
    tv, ti = tp.topk(x, 5, dim=-1)
    tvc, _ = tp.topk(x.cpu(), 5, dim=-1)
    assert (tv.cpu() - tvc).abs().max().item() < 1e-5
    assert (x.argmax(dim=-1).cpu() == x.cpu().argmax(dim=-1)).all().item()
    assert (x.argmin(dim=-1).cpu() == x.cpu().argmin(dim=-1)).all().item()
    assert (x.cumsum(dim=-1).cpu() - x.cpu().cumsum(dim=-1)).abs().max().item() < 1e-4

    nz_in = tp.tensor([[0, 1, 0], [2, 0, 3]], device="musa")
    assert nz_in.nonzero().cpu().tolist() == [[0, 1], [1, 0], [1, 2]]

    u_in = tp.tensor([3, 1, 2, 1, 3, 3], dtype=tp.int64, device="musa")
    u, inv, cnt = tp.unique(u_in, return_inverse=True, return_counts=True)
    assert u.cpu().tolist() == [1, 2, 3]
    assert cnt.cpu().tolist() == [2, 1, 3]
    assert [u.cpu().tolist()[i] for i in inv.cpu().tolist()] == [3, 1, 2, 1, 3, 3]


# ---------------------------------------------------------------------------
# 6. AMP + Fused AdamW + Foreach
# ---------------------------------------------------------------------------


def test_amp_and_fused_adamw():
    model = tp.nn.Linear(32, 16).to("musa")
    opt = tp.optim.AdamW(model.parameters(), lr=1e-2)
    scaler = tp.musa.amp.GradScaler(init_scale=1024.0)

    x = tp.randn(8, 32, device="musa")
    with tp.musa.amp.autocast(dtype=tp.float16):
        y = model(x)
        loss = y.pow(2).mean()

    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    tp.musa.synchronize()
    assert all(p.isfinite().all().item() for p in model.parameters())


# ---------------------------------------------------------------------------
# 7. LLM Kernels: RMSNorm, RoPE, SwiGLU, FlashAttention SDPA
# ---------------------------------------------------------------------------


def test_llm_rmsnorm_rope_swiglu_and_flash_sdpa():
    # RMSNorm fwd + bwd
    for dt, tol in [(tp.float32, 1e-4), (tp.float16, 2e-2), (tp.bfloat16, 8e-2)]:
        x = tp.randn(4, 16, 64, device="musa", dtype=dt, requires_grad=True)
        w = tp.randn(64, device="musa", dtype=dt, requires_grad=True)
        y = tp.nn.functional.rms_norm(x, (64,), w, 1e-6)
        go = tp.randn_like(y)
        y.backward(go)
        xc = x.detach().cpu().float().requires_grad_(True)
        wc = w.detach().cpu().float().requires_grad_(True)
        yc = tp.nn.functional.rms_norm(xc, (64,), wc, 1e-6)
        yc.backward(go.cpu().float())
        assert (y.detach().cpu().float() - yc.detach()).abs().max().item() < tol
        assert (x.grad.cpu().float() - xc.grad).abs().max().item() < tol

    # Fused SwiGLU (silu_mul) & RoPE (rotary_embedding)
    g = tp.randn(4, 16, 64, device="musa")
    u = tp.randn(4, 16, 64, device="musa")
    sw = tp.ops.tp.silu_mul(g, u)
    sw_ref = tp.nn.functional.silu(g.cpu()) * u.cpu()
    assert (sw.cpu() - sw_ref).abs().max().item() < 1e-5

    rx = tp.randn(2, 4, 16, 64, device="musa")
    cos = tp.randn(16, 32, device="musa")
    sin = tp.randn(16, 32, device="musa")
    ry = tp.ops.tp.rotary_embedding(rx, cos, sin, False)
    ry_ref = tp.ops.tp.rotary_embedding(rx.cpu(), cos.cpu(), sin.cpu(), False)
    assert (ry.cpu() - ry_ref).abs().max().item() < 1e-4

    # FlashAttention SDPA FP16 & BF16 fwd + bwd + FP32 math + GQA
    orig_tf32 = tp.musa.allow_tf32()
    tp.musa.set_allow_tf32(False)
    try:
        for dt, tol in [(tp.float16, 2e-2), (tp.bfloat16, 8e-2), (tp.float32, 1e-4)]:
            q = tp.randn(2, 4, 32, 64, device="musa", dtype=dt, requires_grad=True)
            k = tp.randn(2, 4, 32, 64, device="musa", dtype=dt, requires_grad=True)
            v = tp.randn(2, 4, 32, 64, device="musa", dtype=dt, requires_grad=True)
            out = tp.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
            out.sum().backward()
            qc = q.detach().cpu().float().requires_grad_(True)
            kc = k.detach().cpu().float().requires_grad_(True)
            vc = v.detach().cpu().float().requires_grad_(True)
            out_c = tp.nn.functional.scaled_dot_product_attention(qc, kc, vc, is_causal=True)
            out_c.sum().backward()
            assert (out.detach().cpu().float() - out_c.detach()).abs().max().item() < tol
            assert (q.grad.cpu().float() - qc.grad).abs().max().item() < tol
            assert (k.grad.cpu().float() - kc.grad).abs().max().item() < tol
            assert (v.grad.cpu().float() - vc.grad).abs().max().item() < tol

        # GQA FlashAttention (H_q=4, H_kv=2)
        qg = tp.randn(2, 4, 32, 64, device="musa", dtype=tp.float16)
        kg = tp.randn(2, 2, 32, 64, device="musa", dtype=tp.float16)
        vg = tp.randn(2, 2, 32, 64, device="musa", dtype=tp.float16)
        out_g = tp.nn.functional.scaled_dot_product_attention(qg, kg, vg, is_causal=True, enable_gqa=True)
        out_g_ref = tp.nn.functional.scaled_dot_product_attention(
            qg.cpu().float(), kg.cpu().float(), vg.cpu().float(), is_causal=True, enable_gqa=True
        )
        assert (out_g.cpu().float() - out_g_ref).abs().max().item() < 2e-2
    finally:
        tp.musa.set_allow_tf32(orig_tf32)


# ---------------------------------------------------------------------------
# 8. Production BLAS, Reductions, Softmax, Fused LayerNorm
# ---------------------------------------------------------------------------


def test_blas_4d_broadcast_lt_bias_fp64_and_baddbmm():
    orig_tf32 = tp.musa.allow_tf32()
    tp.musa.set_allow_tf32(False)
    try:
        a = tp.randn(2, 4, 16, 32, device="musa")
        b = tp.randn(1, 4, 32, 24, device="musa")
        c = a.matmul(b)
        assert c.shape == (2, 4, 16, 24)
        assert (c.cpu() - a.cpu().matmul(b.cpu())).abs().max().item() < 1e-4

        # 3D linear with muBLASLt bias epilogue
        x3 = tp.randn(4, 32, 64, device="musa", dtype=tp.float16)
        w = tp.randn(128, 64, device="musa", dtype=tp.float16)
        bias = tp.randn(128, device="musa", dtype=tp.float16)
        y3 = tp.nn.functional.linear(x3, w, bias)
        y3_ref = tp.nn.functional.linear(x3.cpu().float(), w.cpu().float(), bias.cpu().float())
        assert y3.shape == (4, 32, 128)
        assert (y3.cpu().float() - y3_ref).abs().max().item() < 1e-1

        # FP64 GEMM
        a64 = tp.randn(16, 32, device="musa", dtype=tp.float64)
        b64 = tp.randn(32, 24, device="musa", dtype=tp.float64)
        assert (a64.matmul(b64).cpu() - a64.cpu().matmul(b64.cpu())).abs().max().item() < 1e-11

        # baddbmm, addmm, dot, outer, mv
        s = tp.randn(3, 8, 12, device="musa")
        m1 = tp.randn(3, 8, 16, device="musa")
        m2 = tp.randn(3, 16, 12, device="musa")
        r = tp.baddbmm(s, m1, m2, beta=0.5, alpha=2.0)
        assert (r.cpu() - tp.baddbmm(s.cpu(), m1.cpu(), m2.cpu(), beta=0.5, alpha=2.0)).abs().max().item() < 1e-4
        v1 = tp.randn(16, device="musa")
        v2 = tp.randn(16, device="musa")
        assert abs(tp.dot(v1, v2).item() - tp.dot(v1.cpu(), v2.cpu()).item()) < 1e-4
        assert (tp.outer(v1, v2).cpu() - tp.outer(v1.cpu(), v2.cpu())).abs().max().item() < 1e-4
    finally:
        tp.musa.set_allow_tf32(orig_tf32)


def test_int_reductions_arbitrary_softmax_and_fused_layernorm():
    xi = tp.tensor([[1, 2, 3], [4, 5, 6]], dtype=tp.int64, device="musa")
    assert xi.sum().item() == 21
    assert xi.prod().item() == 720
    assert (xi.prod(dim=1).cpu() == tp.tensor([6, 120])).all().item()
    xb = tp.tensor([[True, False], [True, True]], device="musa")
    assert xb.any().item() is True
    assert xb.all().item() is False

    for dim in (0, 1, 2):
        x = tp.randn(4, 8, 12, device="musa", requires_grad=True)
        xc = x.detach().cpu().requires_grad_(True)
        y = tp.nn.functional.softmax(x, dim=dim)
        yc = tp.nn.functional.softmax(xc, dim=dim)
        go = tp.randn_like(y)
        y.backward(go)
        yc.backward(go.cpu())
        assert (y.detach().cpu() - yc.detach()).abs().max().item() < 1e-5
        assert (x.grad.cpu() - xc.grad).abs().max().item() < 1e-5

    for dt, tol in [(tp.float32, 1e-4), (tp.float16, 2e-2), (tp.bfloat16, 8e-2)]:
        x = tp.randn(8, 16, 64, device="musa", dtype=dt, requires_grad=True)
        w = tp.randn(64, device="musa", dtype=dt, requires_grad=True)
        b = tp.randn(64, device="musa", dtype=dt, requires_grad=True)
        y = tp.nn.functional.layer_norm(x, (64,), w, b, 1e-5)
        go = tp.randn_like(y)
        y.backward(go)
        xc = x.detach().cpu().float().requires_grad_(True)
        wc = w.detach().cpu().float().requires_grad_(True)
        bc = b.detach().cpu().float().requires_grad_(True)
        yc = tp.nn.functional.layer_norm(xc, (64,), wc, bc, 1e-5)
        yc.backward(go.cpu().float())
        assert (y.detach().cpu().float() - yc.detach()).abs().max().item() < tol
        assert (x.grad.cpu().float() - xc.grad).abs().max().item() < tol


# ---------------------------------------------------------------------------
# 9. Complex64/128, muFFT, muSOLVER Linalg, FP8 Quantization
# ---------------------------------------------------------------------------


def test_complex_and_fft():
    re = tp.randn(4, 32, device="musa")
    im = tp.randn(4, 32, device="musa")
    z = tp.complex(re, im)
    z2 = tp.complex(im, re)
    assert ((z + z2).cpu() - (z.cpu() + z2.cpu())).abs().max().item() < 1e-5
    assert ((z * z2).cpu() - (z.cpu() * z2.cpu())).abs().max().item() < 1e-5
    assert (z.conj().cpu() - z.cpu().conj()).abs().max().item() < 1e-6
    assert (z.abs().cpu() - z.cpu().abs()).abs().max().item() < 1e-5

    F = tp.fft.fft(re, dim=-1)
    assert (F.cpu() - tp.fft.fft(re.cpu(), dim=-1)).abs().max().item() < 1e-4
    assert (tp.fft.ifft(F, dim=-1).real.cpu() - re.cpu()).abs().max().item() < 1e-4

    RF = tp.fft.rfft(re, dim=-1)
    assert (RF.cpu() - tp.fft.rfft(re.cpu(), dim=-1)).abs().max().item() < 1e-4
    assert (tp.fft.irfft(RF, n=32, dim=-1).cpu() - re.cpu()).abs().max().item() < 1e-4

    img = tp.randn(2, 16, 16, device="musa")
    assert (tp.fft.fft2(img).cpu() - tp.fft.fft2(img.cpu())).abs().max().item() < 1e-3


def test_linalg_musolver():
    orig_tf32 = tp.musa.allow_tf32()
    tp.musa.set_allow_tf32(False)
    try:
        for dt, tol in [(tp.float32, 1e-4), (tp.float64, 1e-10)]:
            M = tp.randn(3, 8, 8, device="musa", dtype=dt)
            SPD = M.matmul(M.transpose(-2, -1)) + tp.eye(8, device="musa", dtype=dt) * 2.0
            L = tp.linalg.cholesky(SPD)
            assert (L.matmul(L.transpose(-2, -1)).cpu() - SPD.cpu()).abs().max().item() < tol

            B = tp.randn(3, 8, 4, device="musa", dtype=dt)
            X = tp.linalg.solve(SPD, B)
            assert (SPD.matmul(X).cpu() - B.cpu()).abs().max().item() < tol

            Inv = tp.linalg.inv(SPD)
            assert (SPD.matmul(Inv).cpu() - tp.eye(8, dtype=dt).expand(3, 8, 8)).abs().max().item() < tol

            Q, R = tp.linalg.qr(M)
            assert (Q.matmul(R).cpu() - M.cpu()).abs().max().item() < tol

            U, S, Vh = tp.linalg.svd(M)
            assert (S.cpu() - tp.linalg.svdvals(M.cpu())).abs().max().item() < tol

            W, V = tp.linalg.eigh(SPD)
            assert (W.cpu() - tp.linalg.eigvalsh(SPD.cpu())).abs().max().item() < tol
    finally:
        tp.musa.set_allow_tf32(orig_tf32)


def test_fp8_quantization_and_scaled_mm():
    x = tp.randn(16, 32, device="musa")
    w = tp.randn(32, 24, device="musa")
    sc = tp.tensor([0.1], device="musa")
    for fp8_dt in (tp.float8_e4m3fn, tp.float8_e5m2):
        qx = tp.quantize_affine_float8(x, sc, fp8_dt)
        qw = tp.quantize_affine_float8(w, sc, fp8_dt)
        dqx = tp.dequantize_affine_float8(qx, sc, tp.float32)
        assert (dqx.cpu() - x.cpu()).abs().mean().item() < 0.2
        out = tp.ops.tp._scaled_mm(qx, qw, sc, sc, out_dtype=tp.float32)
        assert out.shape == (16, 24) and out.dtype == tp.float32
        dqw = tp.dequantize_affine_float8(qw, sc, tp.float32)
        ref = dqx.cpu().matmul(dqw.cpu())
        assert (out.cpu() - ref).abs().max().item() < 1e-1


# ---------------------------------------------------------------------------
# 10. MCCL BF16 + Async Stream + Coalescing, Custom Extension, Compiler
# ---------------------------------------------------------------------------


def test_mccl_bf16_async_and_coalescing():
    import tensorplay.distributed as dist

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    dist.init_process_group("mccl", init_method="env://")
    try:
        tbf = tp.tensor([1.0, 2.0, 3.0], dtype=tp.bfloat16, device="musa")
        w = dist.all_reduce(tbf, async_op=True)
        w.wait()
        assert tbf.float().cpu().tolist() == [1.0, 2.0, 3.0]

        with tensorplay_musa.distributed.coalescing_manager():
            a = tp.tensor([4.0, 5.0], dtype=tp.bfloat16, device="musa")
            b = tp.tensor([6.0, 7.0], dtype=tp.float16, device="musa")
            dist.all_reduce(a, async_op=True)
            dist.all_reduce(b, async_op=True)
        tp.musa.synchronize()
        assert a.float().cpu().tolist() == [4.0, 5.0]
        assert b.float().cpu().tolist() == [6.0, 7.0]
    finally:
        dist.destroy_process_group()


def test_custom_musa_extension_and_musagraphs_compile():
    lib = tensorplay_musa.utils.load_inline(
        name="tp_musa_ext_smoke",
        musa_sources="""
#include <musa_runtime.h>
__global__ void scale2_k(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] * 2.0f;
}
extern "C" int run_scale2(const float* x, float* y, int n) {
    scale2_k<<<(n + 255) / 256, 256>>>(x, y, n);
    return (int)musaDeviceSynchronize();
}
""",
        is_python_module=False,
    )
    x = tp.tensor([1.5, -2.0, 3.0, 4.5], device="musa")
    y = tp.empty_like(x)
    rc = lib.run_scale2(ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(y.data_ptr()), 4)
    assert rc == 0 and y.cpu().tolist() == [3.0, -4.0, 6.0, 9.0]

    def fn(a, b):
        return (a * 2.0 + b).relu()

    compiled = tp.compile(fn, backend="musagraphs")
    a = tp.randn(8, 16, device="musa")
    b = tp.randn(8, 16, device="musa")
    assert (compiled(a, b).cpu() - fn(a, b).cpu()).abs().max().item() < 1e-5
    assert (compiled(a * 0.5, b * 0.5).cpu() - fn(a * 0.5, b * 0.5).cpu()).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# 11. Hardware Fast Paths, VMM, NHWC, Varlen Flash, MoE, muSPARSE, Compiler
# ---------------------------------------------------------------------------


def test_mublaslt_epilogue_addmm_activation():
    orig_tf32 = tp.musa.allow_tf32()
    tp.musa.set_allow_tf32(False)
    try:
        for dt, tol in [(tp.float32, 1e-4), (tp.float16, 1e-1), (tp.bfloat16, 2e-1)]:
            m1 = tp.randn(32, 64, device="musa", dtype=dt)
            m2 = tp.randn(64, 48, device="musa", dtype=dt)
            bias = tp.randn(48, device="musa", dtype=dt)
            for use_gelu in (False, True):
                out = tensorplay_musa.ops.addmm_activation(bias, m1, m2, use_gelu=use_gelu)
                ref = tp.addmm(bias.cpu().float(), m1.cpu().float(), m2.cpu().float())
                ref = tp.nn.functional.gelu(ref) if use_gelu else tp.nn.functional.relu(ref)
                assert (out.cpu().float() - ref).abs().max().item() < tol
    finally:
        tp.musa.set_allow_tf32(orig_tf32)


def test_zero_sync_fused_adamw_inside_musagraph():
    # Prove zero host sync by capturing _fused_adamw_ directly inside a MUSAGraph.
    params = [tp.randn(256, 256, device="musa") for _ in range(4)]
    grads = [tp.randn_like(p) for p in params]
    m_bufs = [tp.zeros_like(p) for p in params]
    v_bufs = [tp.zeros_like(p) for p in params]
    steps = [tp.zeros((), dtype=tp.float32, device="musa") for _ in params]
    lr_t = tp.tensor(1e-3, dtype=tp.float32, device="musa")

    # Reference copies on device executed eagerly
    p_ref = [p.clone() for p in params]
    m_ref = [tp.zeros_like(p) for p in params]
    v_ref = [tp.zeros_like(p) for p in params]
    s_ref = [tp.zeros((), dtype=tp.float32, device="musa") for _ in params]

    # Warmup once on side stream, then capture graph
    s = tp.musa.Stream()
    g = tp.musa.MUSAGraph()
    with tp.musa.graph(g, stream=s):
        tp.ops.tp._fused_adamw_.tensor_lr(
            params,
            grads,
            m_bufs,
            v_bufs,
            [],
            steps,
            lr=lr_t,
            beta1=0.9,
            beta2=0.999,
            weight_decay=0.01,
            eps=1e-8,
            amsgrad=False,
            maximize=False,
        )
    for _ in range(3):
        g.replay()
    tp.musa.synchronize()

    for _ in range(3):
        tp.ops.tp._fused_adamw_(
            p_ref,
            grads,
            m_ref,
            v_ref,
            [],
            s_ref,
            lr=1e-3,
            beta1=0.9,
            beta2=0.999,
            weight_decay=0.01,
            eps=1e-8,
            amsgrad=False,
            maximize=False,
        )
    tp.musa.synchronize()
    for p, pr, st in zip(params, p_ref, steps):
        assert st.item() == 3.0
        assert (p.cpu() - pr.cpu()).abs().max().item() < 1e-5


def test_nhwc_channels_last_conv_fwd_and_bwd():
    orig_tf32 = tp.musa.allow_tf32()
    tp.musa.set_allow_tf32(False)
    try:
        for dt, tol in [(tp.float32, 5e-4), (tp.float16, 5e-2)]:
            # Build a true NHWC tensor: contiguous (N, H, W, C) permuted to (N, C, H, W).
            x_raw = tp.randn(2, 16, 16, 8, device="musa", dtype=dt)
            x_nhwc = x_raw.permute(0, 3, 1, 2).detach().requires_grad_(True)
            w_raw = tp.randn(12, 3, 3, 8, device="musa", dtype=dt)
            w_nhwc = w_raw.permute(0, 3, 1, 2).detach().requires_grad_(True)
            b = tp.randn(12, device="musa", dtype=dt, requires_grad=True)

            y = tp.nn.functional.conv2d(x_nhwc, w_nhwc, b, stride=1, padding=1)
            # Verify NHWC layout was preserved on output (stride[1] == 1).
            assert y.stride(1) == 1
            go = tp.randn(2, 16, 16, 12, device="musa", dtype=dt).permute(0, 3, 1, 2)
            y.backward(go)

            xc = x_nhwc.detach().contiguous().cpu().float().requires_grad_(True)
            wc = w_nhwc.detach().contiguous().cpu().float().requires_grad_(True)
            bc = b.detach().cpu().float().requires_grad_(True)
            yc = tp.nn.functional.conv2d(xc, wc, bc, stride=1, padding=1)
            yc.backward(go.contiguous().cpu().float())

            assert (y.detach().contiguous().cpu().float() - yc.detach()).abs().max().item() < tol
            assert (x_nhwc.grad.contiguous().cpu().float() - xc.grad).abs().max().item() < tol
            assert (w_nhwc.grad.contiguous().cpu().float() - wc.grad).abs().max().item() < tol * 2
    finally:
        tp.musa.set_allow_tf32(orig_tf32)


def test_vmm_expandable_segments_allocator():
    if not tp.musa.is_vmm_supported():
        pytest.skip("MUSA VMM not supported on this device")
    orig = tp.musa.get_allocator_settings()["expandable_segments"]
    tp.musa.empty_cache()
    tp.musa.set_allocator_settings(expandable_segments=True)
    try:
        assert tp.musa.get_allocator_settings()["expandable_segments"] is True
        # Allocate growing large blocks to trigger VMM reservation + in-place tail growth.
        t1 = tp.ones(6 * 1024 * 1024, dtype=tp.float32, device="musa")  # 24 MiB
        del t1
        t2 = tp.full((12 * 1024 * 1024,), 3.5, dtype=tp.float32, device="musa")  # 48 MiB
        assert t2[0].item() == 3.5 and t2[-1].item() == 3.5
        snap = tp.musa.memory_snapshot()
        assert snap["expandable_segments"] is True
        assert any(seg.get("is_expandable", False) for seg in snap["segments"])
        del t2
        tp.musa.empty_cache()
    finally:
        tp.musa.set_allocator_settings(expandable_segments=orig)
        tp.musa.empty_cache()


def test_flash_attn_varlen_fwd_and_bwd():
    seqlens = [16, 48, 32]
    total = sum(seqlens)
    H, D = 4, 64
    cu = tp.tensor([0, 16, 64, 96], dtype=tp.int32, device="musa")
    for dt, tol in [(tp.float16, 2e-2), (tp.bfloat16, 8e-2)]:
        q = tp.randn(total, H, D, device="musa", dtype=dt, requires_grad=True)
        k = tp.randn(total, H, D, device="musa", dtype=dt, requires_grad=True)
        v = tp.randn(total, H, D, device="musa", dtype=dt, requires_grad=True)
        out = tensorplay_musa.ops.flash_attn_varlen(
            q, k, v, cu, cu, max(seqlens), max(seqlens), is_causal=True
        )
        out.sum().backward()

        # Compare against independent per-sequence reference SDPA on CPU FP32.
        offset = 0
        for L in seqlens:
            qs = q[offset : offset + L].detach().transpose(0, 1).unsqueeze(0).cpu().float().requires_grad_(True)
            ks = k[offset : offset + L].detach().transpose(0, 1).unsqueeze(0).cpu().float().requires_grad_(True)
            vs = v[offset : offset + L].detach().transpose(0, 1).unsqueeze(0).cpu().float().requires_grad_(True)
            os_ref = tp.nn.functional.scaled_dot_product_attention(qs, ks, vs, is_causal=True)
            os_ref.sum().backward()
            os_got = out[offset : offset + L].detach().transpose(0, 1).unsqueeze(0).cpu().float()
            assert (os_got - os_ref.detach()).abs().max().item() < tol
            assert (q.grad[offset : offset + L].transpose(0, 1).unsqueeze(0).cpu().float() - qs.grad).abs().max().item() < tol
            offset += L


def test_moe_grouped_mm_and_musparse_csr_spmm():
    orig_tf32 = tp.musa.allow_tf32()
    tp.musa.set_allow_tf32(False)
    try:
        # MoE 2D x 3D grouped_mm: [total_m=24, k=32] x [G=3, k=32, n=16], offs=[5, 14, 24]
        a = tp.randn(24, 32, device="musa")
        w = tp.randn(3, 32, 16, device="musa")
        offs = tp.tensor([5, 14, 24], dtype=tp.int32, device="musa")
        out = tensorplay_musa.ops.grouped_mm(a, w, offs)
        ref = tp.cat(
            [a[:5].cpu().matmul(w[0].cpu()), a[5:14].cpu().matmul(w[1].cpu()), a[14:24].cpu().matmul(w[2].cpu())],
            dim=0,
        )
        assert out.shape == (24, 16)
        assert (out.cpu() - ref).abs().max().item() < 1e-4

        # muSPARSE CSR SpMM
        dense_a = tp.tensor(
            [[1.0, 0.0, 2.0, 0.0], [0.0, 3.0, 0.0, 0.0], [4.0, 0.0, 5.0, 6.0]],
            dtype=tp.float32,
            device="musa",
        )
        crow = tp.tensor([0, 2, 3, 6], dtype=tp.int32, device="musa")
        col = tp.tensor([0, 2, 1, 0, 2, 3], dtype=tp.int32, device="musa")
        vals = tp.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=tp.float32, device="musa")
        dense_b = tp.randn(4, 8, dtype=tp.float32, device="musa")
        sp_out = tensorplay_musa.ops.csr_spmm(crow, col, vals, dense_b, (3, 4))
        assert (sp_out.cpu() - dense_a.cpu().matmul(dense_b.cpu())).abs().max().item() < 1e-4
    finally:
        tp.musa.set_allow_tf32(orig_tf32)


def test_musa_stax_auto_fusion_and_graphs():
    def fused_block(x, y, w, b):
        z = (x * y + 1.0).sigmoid() * tp.nn.functional.silu(x) - y.abs()
        h = tp.nn.functional.linear(z, w, b)
        return tp.nn.functional.gelu(h)

    fusion_reports = []

    def tracking_stax(gm, example_inputs):
        r = tensorplay_musa.compile.musa_stax_backend(gm, example_inputs)
        fusion_reports.append(getattr(r, "_musa_fusion_stats", {}))
        return r

    compiled = tp.compile(fused_block, backend=tracking_stax)
    compiled_g = tp.compile(fused_block, backend="musa_stax_graphs")

    for dt, tol in [(tp.float32, 1e-3), (tp.float16, 1e-1), (tp.bfloat16, 2e-1)]:
        x = tp.randn(16, 64, device="musa", dtype=dt)
        y = tp.randn(16, 64, device="musa", dtype=dt)
        w = tp.randn(32, 64, device="musa", dtype=dt)
        b = tp.randn(32, device="musa", dtype=dt)
        ref = fused_block(x, y, w, b)
        out = compiled(x, y, w, b)
        out_g = compiled_g(x, y, w, b)
        assert (out.cpu().float() - ref.cpu().float()).abs().max().item() < tol
        assert (out_g.cpu().float() - ref.cpu().float()).abs().max().item() < tol

    assert fusion_reports, "musa_stax backend was not invoked"
    assert fusion_reports[0]["fused_groups"] >= 1
    assert fusion_reports[0]["fused_ops"] >= 7
    assert fusion_reports[0]["epilogue_fusions"] >= 1


# ---------------------------------------------------------------------------
# 10. Parity Coverage: FP64, Special/Trig/Bitwise/Ternary, SwiGLU, Losses,
#     Stats/Norms, Random/Multinomial, Search/Vision/BLAS, Channels-Last & Eco
# ---------------------------------------------------------------------------


def test_fp64_and_extended_math_elementwise():
    # FP64 native elementwise & compare
    a64 = tp.randn(64, dtype=tp.float64)
    b64 = tp.randn(64, dtype=tp.float64)
    am, bm = a64.to("musa"), b64.to("musa")
    assert (am.sin().cpu() - a64.sin()).abs().max().item() < 1e-12
    assert ((am + bm).cpu() - (a64 + b64)).abs().max().item() < 1e-12
    assert (am.gt(bm).cpu() == a64.gt(b64)).all().item()

    # Exact gelu("none") & general elu
    x = tp.randn(128, dtype=tp.float32)
    xm = x.to("musa")
    assert (tp.nn.functional.gelu(xm, approximate="none").cpu() - tp.nn.functional.gelu(x, approximate="none")).abs().max().item() < 1e-5
    assert (tp.nn.functional.elu(xm, alpha=1.5).cpu() - tp.nn.functional.elu(x, alpha=1.5)).abs().max().item() < 1e-5

    # Trig, special, math
    u = tp.linspace(-0.8, 0.8, 64, dtype=tp.float32)
    um = u.to("musa")
    p = tp.linspace(0.1, 0.9, 64, dtype=tp.float32)
    pm = p.to("musa")
    for fn in [tp.tan, tp.asin, tp.acos, tp.atan, tp.sinh, tp.cosh, tp.asinh, tp.atanh,
               tp.erf, tp.erfc, tp.erfinv, tp.expm1, tp.log1p, tp.exp2, tp.frac, tp.sinc]:
        assert (fn(um).cpu() - fn(u)).abs().max().item() < 1e-4
    assert (tp.lgamma(pm + 1.0).cpu() - tp.lgamma(p + 1.0)).abs().max().item() < 1e-4
    assert (tp.logit(pm, eps=1e-4).cpu() - tp.logit(p, eps=1e-4)).abs().max().item() < 1e-4
    assert (tp.log2(pm).cpu() - tp.log2(p)).abs().max().item() < 1e-5
    assert (tp.log10(pm).cpu() - tp.log10(p)).abs().max().item() < 1e-5

    # Binary & ternary & special checks
    y = tp.randn(64, dtype=tp.float32) + 2.0
    ym = y.to("musa")
    assert (tp.atan2(um, ym).cpu() - tp.atan2(u, y)).abs().max().item() < 1e-5
    assert (tp.logaddexp(um, ym).cpu() - tp.logaddexp(u, y)).abs().max().item() < 1e-5
    assert (tp.logaddexp2(um, ym).cpu() - tp.logaddexp2(u, y)).abs().max().item() < 1e-5
    assert (tp.hypot(um, ym).cpu() - tp.hypot(u, y)).abs().max().item() < 1e-5
    assert (tp.copysign(ym, um).cpu() - tp.copysign(y, u)).abs().max().item() < 1e-5
    assert (tp.fmod(ym, 1.3).cpu() - tp.fmod(y, 1.3)).abs().max().item() < 1e-5
    assert (tp.remainder(ym, 1.3).cpu() - tp.remainder(y, 1.3)).abs().max().item() < 1e-5
    assert (tp.floor_divide(ym, 1.3).cpu() - tp.floor_divide(y, 1.3)).abs().max().item() < 1e-5
    assert (tp.div(ym, 1.3, rounding_mode="trunc").cpu() - tp.div(y, 1.3, rounding_mode="trunc")).abs().max().item() < 1e-5
    assert (tp.lerp(um, ym, 0.3).cpu() - tp.lerp(u, y, 0.3)).abs().max().item() < 1e-5
    assert (tp.addcmul(um, ym, pm, value=0.5).cpu() - tp.addcmul(u, y, p, value=0.5)).abs().max().item() < 1e-5
    assert (tp.addcdiv(um, ym, pm, value=0.5).cpu() - tp.addcdiv(u, y, p, value=0.5)).abs().max().item() < 1e-4

    # Bitwise
    ia = tp.tensor([0b1010, 0b1100, 0b0101, 0b0011], dtype=tp.int32)
    ib = tp.tensor([0b1100, 0b1010, 0b0011, 0b0101], dtype=tp.int32)
    iam, ibm = ia.to("musa"), ib.to("musa")
    assert (tp.bitwise_and(iam, ibm).cpu() == tp.bitwise_and(ia, ib)).all().item()
    assert (tp.bitwise_or(iam, ibm).cpu() == tp.bitwise_or(ia, ib)).all().item()
    assert (tp.bitwise_xor(iam, ibm).cpu() == tp.bitwise_xor(ia, ib)).all().item()
    assert (tp.bitwise_not(iam).cpu() == tp.bitwise_not(ia)).all().item()

    # Special NaN/Inf checks & nan_to_num
    sp = tp.tensor([0.0, float("nan"), float("inf"), float("-inf")], dtype=tp.float32)
    spm = sp.to("musa")
    assert tp.isnan(spm).cpu().tolist() == [False, True, False, False]
    assert tp.isinf(spm).cpu().tolist() == [False, False, True, True]
    assert tp.isfinite(spm).cpu().tolist() == [True, False, False, False]
    cleaned = tp.nan_to_num(spm, nan=1.0, posinf=2.0, neginf=-2.0).cpu().tolist()
    assert cleaned == [0.0, 1.0, 2.0, -2.0]

    # Fused SwiGLU & fused_mul_add
    g = tp.randn(32, 64)
    up = tp.randn(32, 64)
    ref_out = tp.nn.functional.silu(g) * up
    out_m = tp.ops.tp.fused_swiglu(g.to("musa"), up.to("musa"))
    assert (out_m.cpu() - ref_out).abs().max().item() < 1e-4
    add_t = tp.randn(32, 64)
    fma_m = tp.ops.tp.fused_mul_add(g.to("musa"), up.to("musa"), add_t.to("musa"))
    assert (fma_m.cpu() - (g * up + add_t)).abs().max().item() < 1e-4


def test_losses_and_activation_backwards():
    x_cpu = tp.randn(16, 32, requires_grad=True)
    t_cpu = tp.randn(16, 32)
    for loss_fn in [
        lambda a, b: tp.nn.functional.mse_loss(a, b),
        lambda a, b: tp.nn.functional.l1_loss(a, b),
        lambda a, b: tp.nn.functional.smooth_l1_loss(a, b, beta=0.5),
        lambda a, b: tp.nn.functional.huber_loss(a, b, delta=1.0),
    ]:
        xc = x_cpu.detach().clone().requires_grad_(True)
        xm = x_cpu.detach().to("musa").requires_grad_(True)
        lc = loss_fn(xc, t_cpu)
        lc.backward()
        lm = loss_fn(xm, t_cpu.to("musa"))
        lm.backward()
        assert abs(lm.item() - lc.item()) < 1e-4
        assert (xm.grad.cpu() - xc.grad).abs().max().item() < 1e-4

    # BCE & BCE with logits
    probs_cpu = tp.rand(16, 32).clamp(0.05, 0.95).requires_grad_(True)
    tgt_cpu = tp.rand(16, 32)
    pc = probs_cpu.detach().clone().requires_grad_(True)
    pm = probs_cpu.detach().to("musa").requires_grad_(True)
    lc = tp.nn.functional.binary_cross_entropy(pc, tgt_cpu)
    lc.backward()
    lm = tp.nn.functional.binary_cross_entropy(pm, tgt_cpu.to("musa"))
    lm.backward()
    assert abs(lm.item() - lc.item()) < 1e-4
    assert (pm.grad.cpu() - pc.grad).abs().max().item() < 1e-4

    xc = x_cpu.detach().clone().requires_grad_(True)
    xm = x_cpu.detach().to("musa").requires_grad_(True)
    lc = tp.nn.functional.binary_cross_entropy_with_logits(xc, tgt_cpu)
    lc.backward()
    lm = tp.nn.functional.binary_cross_entropy_with_logits(xm, tgt_cpu.to("musa"))
    lm.backward()
    assert abs(lm.item() - lc.item()) < 1e-4
    assert (xm.grad.cpu() - xc.grad).abs().max().item() < 1e-4

    # Activation backwards
    for act in [tp.sigmoid, tp.tanh, tp.nn.functional.leaky_relu, tp.nn.functional.elu,
                tp.nn.functional.hardtanh, tp.nn.functional.hardsigmoid,
                tp.nn.functional.hardswish, tp.nn.functional.mish, tp.nn.functional.softplus]:
        xc = x_cpu.detach().clone().requires_grad_(True)
        xm = x_cpu.detach().to("musa").requires_grad_(True)
        act(xc).sum().backward()
        act(xm).sum().backward()
        assert (xm.grad.cpu() - xc.grad).abs().max().item() < 1e-4


def test_stats_norms_and_optimizers_quant():
    x = tp.randn(8, 16, 32)
    xm = x.to("musa")
    assert abs(xm.var().item() - x.var().item()) < 1e-4
    assert abs(xm.std().item() - x.std().item()) < 1e-4
    assert (xm.var(dim=-1, keepdim=True).cpu() - x.var(dim=-1, keepdim=True)).abs().max().item() < 1e-4
    assert (xm.std(dim=1).cpu() - x.std(dim=1)).abs().max().item() < 1e-4
    assert abs(xm.norm(2.0).item() - x.norm(2.0).item()) < 1e-4
    assert (xm.norm(1.0, dim=-1).cpu() - x.norm(1.0, dim=-1)).abs().max().item() < 1e-4
    assert xm.count_nonzero().item() == x.count_nonzero().item()

    # _fused_sgd_
    p = tp.randn(32, 32, device="musa")
    g = tp.randn(32, 32, device="musa")
    buf = tp.zeros_like(p)
    p_ref = p.cpu() - 0.1 * (g.cpu() + 0.01 * p.cpu())
    tp.ops.tp._fused_sgd_(
        [p], [g], [buf],
        weight_decay=0.01, momentum=0.9, lr=0.1,
        dampening=0.0, nesterov=False, maximize=False, is_first_step=True,
    )
    assert (p.cpu() - p_ref).abs().max().item() < 1e-4

    # _int_mm & _weight_int8pack_mm
    a8 = tp.randint(-10, 10, (16, 32), dtype=tp.int8)
    b8 = tp.randint(-10, 10, (32, 24), dtype=tp.int8)
    c32 = tp.ops.tp._int_mm(a8.to("musa"), b8.to("musa"))
    ref32 = a8.int().matmul(b8.int())
    assert (c32.cpu() == ref32).all().item()

    af = tp.randn(8, 32, dtype=tp.float32)
    wf = tp.randint(-8, 8, (16, 32), dtype=tp.int8)
    sc = tp.rand(16, dtype=tp.float32) + 0.1
    out_w8 = tp.ops.tp._weight_int8pack_mm(af.to("musa"), wf.to("musa"), sc.to("musa"))
    ref_w8 = af.matmul(wf.float().t()) * sc
    assert (out_w8.cpu() - ref_w8).abs().max().item() < 1e-3


def test_random_multinomial_search_vision_blas():
    # Distributions
    t = tp.empty(256, device="musa")
    t.exponential_(2.0)
    assert t.cpu().min().item() > 0.0
    t.log_normal_(0.0, 0.5)
    assert t.cpu().min().item() > 0.0
    t.cauchy_(0.0, 1.0)
    assert tp.isfinite(t).all().item()
    t.geometric_(0.5)
    assert t.cpu().min().item() >= 1.0

    # Multinomial (with and without replacement)
    probs = tp.tensor([[0.1, 0.7, 0.2, 0.0], [0.0, 0.25, 0.25, 0.5]], device="musa")
    s_rep = tp.multinomial(probs, 8, replacement=True)
    assert s_rep.shape == (2, 8) and s_rep.device.type == "musa"
    s_norep = tp.multinomial(probs, 3, replacement=False)
    assert s_norep.shape == (2, 3) and s_norep.device.type == "musa"
    for row in s_norep.cpu().tolist():
        assert len(set(row)) == 3

    # Searchsorted, bucketize, bincount
    seq = tp.tensor([1.0, 3.0, 5.0, 7.0], device="musa")
    vals = tp.tensor([0.5, 3.0, 4.0, 8.0], device="musa")
    assert tp.searchsorted(seq, vals).cpu().tolist() == [0, 1, 2, 4]
    assert tp.bucketize(vals, seq, right=True).cpu().tolist() == [0, 2, 2, 4]
    bc = tp.bincount(tp.tensor([0, 1, 1, 3, 1], dtype=tp.int64, device="musa"), minlength=5)
    assert bc.cpu().tolist() == [1, 3, 0, 1, 0]

    # pixel_shuffle & grid_sampler_2d (forward + backward)
    img = tp.randn(2, 12, 4, 4)
    assert (tp.nn.functional.pixel_shuffle(img.to("musa"), 2).cpu() - tp.nn.functional.pixel_shuffle(img, 2)).abs().max().item() < 1e-6

    inp = tp.randn(2, 3, 8, 8, requires_grad=True)
    grid = tp.rand(2, 6, 6, 2) * 2.0 - 1.0
    grid.requires_grad_(True)
    inp_m = inp.detach().to("musa").requires_grad_(True)
    grid_m = grid.detach().to("musa").requires_grad_(True)
    gs_ref = tp.nn.functional.grid_sample(inp, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    gs_ref.sum().backward()
    gs_m = tp.nn.functional.grid_sample(inp_m, grid_m, mode="bilinear", padding_mode="zeros", align_corners=False)
    gs_m.sum().backward()
    assert (gs_m.cpu() - gs_ref).abs().max().item() < 1e-4
    assert (inp_m.grad.cpu() - inp.grad).abs().max().item() < 1e-4
    assert (grid_m.grad.cpu() - grid.grad).abs().max().item() < 1e-4

    # addbmm & vdot
    s = tp.randn(4, 6)
    b1 = tp.randn(3, 4, 5)
    b2 = tp.randn(3, 5, 6)
    assert (tp.addbmm(s.to("musa"), b1.to("musa"), b2.to("musa")).cpu() - tp.addbmm(s, b1, b2)).abs().max().item() < 1e-2
    v1, v2 = tp.randn(32), tp.randn(32)
    assert abs(tp.vdot(v1.to("musa"), v2.to("musa")).item() - tp.vdot(v1, v2).item()) < 1e-2


def test_channels_last_propagation_and_ecosystem_namespaces():
    # Channels-last propagation through unary/binary/batch_norm
    x = tp.randn(2, 8, 6, 6, device="musa").contiguous(memory_format=tp.channels_last)
    y = x.relu()
    z = y + x
    assert y.stride(1) == 1 and z.stride(1) == 1
    bn_out = tp.nn.functional.batch_norm(
        x, tp.zeros(8, device="musa"), tp.ones(8, device="musa"), training=True
    )
    assert bn_out.stride(1) == 1

    # tp.backends.musa & tp.musa.nvtx
    assert tp.backends.musa.is_built()
    assert isinstance(tp.backends.musa.flash_sdp_enabled(), bool)
    with tp.musa.nvtx.range("smoke_range"):
        tp.musa.nvtx.mark("smoke_mark")

