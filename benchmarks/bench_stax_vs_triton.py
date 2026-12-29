"""Benchmark TensorPlay MUSA STAX vs reference torch_musa + Inductor/triton_musa on MTT S4000.

Run with:
  # TensorPlay (Eager / STAX / STAX+MUSAGraphs):
  TP_MUSA_ARCH=mp_22 PYTHONPATH=. /workspace/tpenv/bin/python benchmarks/bench_stax_vs_triton.py --framework tensorplay
  # Reference torch_musa (Eager / torch.compile Inductor+triton_musa):
  python3 benchmarks/bench_stax_vs_triton.py --framework torch
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Callable


def bench_gpu_ms(
    fn: Callable[[], Any],
    *,
    event_cls: Any,
    sync_fn: Callable[[], None],
    warmup: int = 10,
    iters: int = 50,
) -> float:
    for _ in range(warmup):
        fn()
    sync_fn()

    times: list[float] = []
    for _ in range(iters):
        start = event_cls(enable_timing=True)
        end = event_cls(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(float(start.elapsed_time(end)))
    times.sort()
    return times[len(times) // 2]


def run_tensorplay() -> dict[str, dict[str, float]]:
    import tensorplay as tp
    import tensorplay_musa

    tensorplay_musa.load()
    F = tp.nn.functional

    def _bench(fn: Callable[[], Any]) -> float:
        return bench_gpu_ms(
            fn,
            event_cls=tp.musa.Event,
            sync_fn=tp.musa.synchronize,
        )

    results: dict[str, dict[str, float]] = {}

    def record(name: str, eager_fn: Callable, compiled_fn: Callable, graphs_fn: Callable | None = None) -> None:
        t_eager = _bench(eager_fn)
        t_stax = _bench(compiled_fn)
        entry = {
            "eager_ms": round(t_eager, 4),
            "compiled_ms": round(t_stax, 4),
            "speedup": round(t_eager / t_stax, 2) if t_stax > 0 else 0.0,
        }
        if graphs_fn is not None:
            t_g = _bench(graphs_fn)
            entry["graphs_ms"] = round(t_g, 4)
            entry["graphs_speedup"] = round(t_eager / t_g, 2) if t_g > 0 else 0.0
        results[name] = entry
        print(f"[TP] {name:32s} | eager={entry['eager_ms']:7.3f}ms | stax={entry['compiled_ms']:7.3f}ms ({entry['speedup']:5.2f}x)" + (f" | graphs={entry['graphs_ms']:7.3f}ms ({entry['graphs_speedup']:5.2f}x)" if graphs_fn else ""), flush=True)

    # 1. Pointwise FP32 (4096x1024)
    x = tp.randn(4096, 1024, device="musa", dtype=tp.float32)
    y = tp.randn(4096, 1024, device="musa", dtype=tp.float32)
    def pw_fn(a, b):
        return (a * b + 1.0).sigmoid() * F.silu(a) - b.abs()
    c_pw = tp.compile(pw_fn, backend="stax")
    cg_pw = tp.compile(pw_fn, backend="musa", mode="reduce-overhead")
    record("pointwise_fp32_4M", lambda: pw_fn(x, y), lambda: c_pw(x, y), lambda: cg_pw(x, y))

    # 2. Pointwise FP16 (4096x1024)
    xh = x.half()
    yh = y.half()
    c_pwh = tp.compile(pw_fn, backend="stax")
    cg_pwh = tp.compile(pw_fn, backend="musa", mode="reduce-overhead")
    record("pointwise_fp16_4M", lambda: pw_fn(xh, yh), lambda: c_pwh(xh, yh), lambda: cg_pwh(xh, yh))

    # 3. Strided + Broadcast Pointwise (2048x2048 transposed)
    xs = tp.randn(2048, 2048, device="musa", dtype=tp.float32).t()
    bias = tp.randn(1, 2048, device="musa", dtype=tp.float32)
    res = tp.randn(2048, 2048, device="musa", dtype=tp.float32)
    scale = tp.tensor(1.5, device="musa", dtype=tp.float32)
    def strided_fn(a, b, r, s):
        return (a * s + b).silu() + r
    c_str = tp.compile(strided_fn, backend="stax")
    record("strided_bcast_fp32_4M", lambda: strided_fn(xs, bias, res, scale), lambda: c_str(xs, bias, res, scale))

    # 4. Reduction + Prologue/Epilogue (4096x1024)
    rb = tp.randn(1, 1024, device="musa", dtype=tp.float32)
    def red_fn(a, b):
        return ((a * 1.25 + b).relu().sum(dim=-1, keepdim=True) + 1.0).sqrt()
    c_red = tp.compile(red_fn, backend="stax")
    record("reduction_fused_fp32_4096x1024", lambda: red_fn(x, rb), lambda: c_red(x, rb))

    # 5. Softmax + Prologue/Epilogue (4096x1024)
    def sm_fn(a, b):
        return tp.softmax(a + b, dim=-1) * 2.0
    c_sm = tp.compile(sm_fn, backend="stax")
    record("softmax_fused_fp32_4096x1024", lambda: sm_fn(x, rb), lambda: c_sm(x, rb))

    # 6. LayerNorm + Prologue/Epilogue (4096x1024)
    w_ln = tp.randn(1024, device="musa", dtype=tp.float32)
    b_ln = tp.randn(1024, device="musa", dtype=tp.float32)
    def ln_fn(a, w, b):
        return F.layer_norm(a * 1.1, (1024,), w, b, 1e-5).silu()
    c_ln = tp.compile(ln_fn, backend="stax")
    record("layernorm_fused_fp32_4096x1024", lambda: ln_fn(x, w_ln, b_ln), lambda: c_ln(x, w_ln, b_ln))

    # 7. RMSNorm + Prologue/Epilogue (4096x1024)
    def rms_fn(a, w):
        return F.rms_norm(a + 0.25, (1024,), w, 1e-6).relu()
    c_rms = tp.compile(rms_fn, backend="stax")
    record("rmsnorm_fused_fp32_4096x1024", lambda: rms_fn(x, w_ln), lambda: c_rms(x, w_ln))

    # 8. GEMM + Bias + SiLU + Residual (1024x1024x1024 FP16 & FP32)
    gx = tp.randn(1024, 1024, device="musa", dtype=tp.float32)
    gw = tp.randn(1024, 1024, device="musa", dtype=tp.float32)
    gb = tp.randn(1024, device="musa", dtype=tp.float32)
    gr = tp.randn(1024, 1024, device="musa", dtype=tp.float32)
    def gemm_fn(a, w, b, r):
        return F.linear(a, w, b).silu() + r
    c_gemm = tp.compile(gemm_fn, backend="stax", mode="max-autotune")
    record("gemm_epi_fp32_1024", lambda: gemm_fn(gx, gw, gb, gr), lambda: c_gemm(gx, gw, gb, gr))

    gxh, gwh, gbh, grh = gx.half(), gw.half(), gb.half(), gr.half()
    c_gemmh = tp.compile(gemm_fn, backend="stax", mode="max-autotune")
    record("gemm_epi_fp16_1024", lambda: gemm_fn(gxh, gwh, gbh, grh), lambda: c_gemmh(gxh, gwh, gbh, grh))

    # 9. Conv2d + Bias + ReLU (32, 64, 56, 56 -> 64, 3x3)
    img = tp.randn(32, 64, 56, 56, device="musa", dtype=tp.float32)
    cw = tp.randn(64, 64, 3, 3, device="musa", dtype=tp.float32)
    cb = tp.randn(64, device="musa", dtype=tp.float32)
    def conv_fn(a, w, b):
        return F.conv2d(a, w, b, stride=1, padding=1).relu()
    c_conv = tp.compile(conv_fn, backend="stax", mode="max-autotune")
    record("conv2d_relu_fp32_32x64x56", lambda: conv_fn(img, cw, cb), lambda: c_conv(img, cw, cb))

    # 10. Forward + Backward (512x1024)
    bx = tp.randn(512, 1024, device="musa", dtype=tp.float32, requires_grad=True)
    bw = tp.randn(1024, 1024, device="musa", dtype=tp.float32, requires_grad=True)
    bb = tp.randn(1024, device="musa", dtype=tp.float32, requires_grad=True)
    def train_fn(a, w, b):
        h = F.linear(a, w, b)
        h = F.layer_norm(h, (1024,))
        p = tp.softmax(h.silu(), dim=-1)
        return (p * p).sum()
    c_train = tp.compile(train_fn, backend="stax")
    def _eager_step():
        bx.grad = bw.grad = bb.grad = None
        train_fn(bx, bw, bb).backward()
    def _comp_step():
        bx.grad = bw.grad = bb.grad = None
        c_train(bx, bw, bb).backward()
    record("fwd_bwd_block_fp32_512x1024", _eager_step, _comp_step)

    return results


def run_torch() -> dict[str, dict[str, float]]:
    import torch
    import torch_musa  # noqa: F401
    import torch.nn.functional as F

    def _bench(fn: Callable[[], Any]) -> float:
        return bench_gpu_ms(
            fn,
            event_cls=torch.musa.Event,
            sync_fn=torch.musa.synchronize,
        )

    results: dict[str, dict[str, float]] = {}

    def record(name: str, eager_fn: Callable, compiled_fn: Callable) -> None:
        t_eager = _bench(eager_fn)
        try:
            t_comp = _bench(compiled_fn)
            sp = round(t_eager / t_comp, 2) if t_comp > 0 else 0.0
            entry = {"eager_ms": round(t_eager, 4), "compiled_ms": round(t_comp, 4), "speedup": sp}
            print(f"[PT] {name:32s} | eager={entry['eager_ms']:7.3f}ms | inductor={entry['compiled_ms']:7.3f}ms ({entry['speedup']:5.2f}x)", flush=True)
        except Exception as e:
            entry = {"eager_ms": round(t_eager, 4), "error": str(e)[:120]}
            print(f"[PT] {name:32s} | eager={entry['eager_ms']:7.3f}ms | inductor=ERR: {e}", flush=True)
        results[name] = entry

    x = torch.randn(4096, 1024, device="musa", dtype=torch.float32)
    y = torch.randn(4096, 1024, device="musa", dtype=torch.float32)
    def pw_fn(a, b):
        return (a * b + 1.0).sigmoid() * F.silu(a) - b.abs()
    c_pw = torch.compile(pw_fn, backend="inductor")
    record("pointwise_fp32_4M", lambda: pw_fn(x, y), lambda: c_pw(x, y))

    xh, yh = x.half(), y.half()
    c_pwh = torch.compile(pw_fn, backend="inductor")
    record("pointwise_fp16_4M", lambda: pw_fn(xh, yh), lambda: c_pwh(xh, yh))

    xs = torch.randn(2048, 2048, device="musa", dtype=torch.float32).t()
    bias = torch.randn(1, 2048, device="musa", dtype=torch.float32)
    res = torch.randn(2048, 2048, device="musa", dtype=torch.float32)
    scale = torch.tensor(1.5, device="musa", dtype=torch.float32)
    def strided_fn(a, b, r, s):
        return F.silu(a * s + b) + r
    c_str = torch.compile(strided_fn, backend="inductor")
    record("strided_bcast_fp32_4M", lambda: strided_fn(xs, bias, res, scale), lambda: c_str(xs, bias, res, scale))

    rb = torch.randn(1, 1024, device="musa", dtype=torch.float32)
    def red_fn(a, b):
        return ((a * 1.25 + b).relu().sum(dim=-1, keepdim=True) + 1.0).sqrt()
    c_red = torch.compile(red_fn, backend="inductor")
    record("reduction_fused_fp32_4096x1024", lambda: red_fn(x, rb), lambda: c_red(x, rb))

    def sm_fn(a, b):
        return torch.softmax(a + b, dim=-1) * 2.0
    c_sm = torch.compile(sm_fn, backend="inductor")
    record("softmax_fused_fp32_4096x1024", lambda: sm_fn(x, rb), lambda: c_sm(x, rb))

    w_ln = torch.randn(1024, device="musa", dtype=torch.float32)
    b_ln = torch.randn(1024, device="musa", dtype=torch.float32)
    def ln_fn(a, w, b):
        return F.silu(F.layer_norm(a * 1.1, (1024,), w, b, 1e-5))
    c_ln = torch.compile(ln_fn, backend="inductor")
    record("layernorm_fused_fp32_4096x1024", lambda: ln_fn(x, w_ln, b_ln), lambda: c_ln(x, w_ln, b_ln))

    def rms_fn(a, w):
        return F.relu(F.rms_norm(a + 0.25, (1024,), w, 1e-6))
    c_rms = torch.compile(rms_fn, backend="inductor")
    record("rmsnorm_fused_fp32_4096x1024", lambda: rms_fn(x, w_ln), lambda: c_rms(x, w_ln))

    gx = torch.randn(1024, 1024, device="musa", dtype=torch.float32)
    gw = torch.randn(1024, 1024, device="musa", dtype=torch.float32)
    gb = torch.randn(1024, device="musa", dtype=torch.float32)
    gr = torch.randn(1024, 1024, device="musa", dtype=torch.float32)
    def gemm_fn(a, w, b, r):
        return F.silu(F.linear(a, w, b)) + r
    c_gemm = torch.compile(gemm_fn, backend="inductor")
    record("gemm_epi_fp32_1024", lambda: gemm_fn(gx, gw, gb, gr), lambda: c_gemm(gx, gw, gb, gr))

    gxh, gwh, gbh, grh = gx.half(), gw.half(), gb.half(), gr.half()
    c_gemmh = torch.compile(gemm_fn, backend="inductor")
    record("gemm_epi_fp16_1024", lambda: gemm_fn(gxh, gwh, gbh, grh), lambda: c_gemmh(gxh, gwh, gbh, grh))

    img = torch.randn(32, 64, 56, 56, device="musa", dtype=torch.float32)
    cw = torch.randn(64, 64, 3, 3, device="musa", dtype=torch.float32)
    cb = torch.randn(64, device="musa", dtype=torch.float32)
    def conv_fn(a, w, b):
        return F.relu(F.conv2d(a, w, b, stride=1, padding=1))
    c_conv = torch.compile(conv_fn, backend="inductor")
    record("conv2d_relu_fp32_32x64x56", lambda: conv_fn(img, cw, cb), lambda: c_conv(img, cw, cb))

    bx = torch.randn(512, 1024, device="musa", dtype=torch.float32, requires_grad=True)
    bw = torch.randn(1024, 1024, device="musa", dtype=torch.float32, requires_grad=True)
    bb = torch.randn(1024, device="musa", dtype=torch.float32, requires_grad=True)
    def train_fn(a, w, b):
        h = F.linear(a, w, b)
        h = F.layer_norm(h, (1024,))
        p = torch.softmax(F.silu(h), dim=-1)
        return (p * p).sum()
    c_train = torch.compile(train_fn, backend="inductor")
    def _eager_step():
        bx.grad = bw.grad = bb.grad = None
        train_fn(bx, bw, bb).backward()
    def _comp_step():
        bx.grad = bw.grad = bb.grad = None
        c_train(bx, bw, bb).backward()
    record("fwd_bwd_block_fp32_512x1024", _eager_step, _comp_step)

    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework", choices=("tensorplay", "torch"), required=True)
    args = ap.parse_args()
    res = run_tensorplay() if args.framework == "tensorplay" else run_torch()
    print("JSON_RESULT:" + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
