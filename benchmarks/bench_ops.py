"""Production throughput benchmark over the major native MUSA compute paths.

Reports absolute device throughput on Moore Threads MUSA GPUs (GFLOP/s / TFLOP/s
for compute-bound paths and effective GB/s for memory-bound paths).  Each case
warms up, enqueues a batch, and drains the stream once so the numbers reflect
real device execution time::

    PYTHONPATH=. python benchmarks/bench_ops.py
"""

import math
import time

import tensorplay as tp
import tensorplay_musa as m

m.load()

WARMUP = 5
ITERS = 20


def sync():
    m.runtime.synchronize()


def ms_per_iter(fn, iters=ITERS):
    """Wall time per iteration: warm up, enqueue a batch, then drain once."""
    keep = [fn() for _ in range(WARMUP)]
    sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        keep.append(fn())
    sync()
    return (time.perf_counter() - t0) / iters * 1e3


def ms_per_iter_inplace(fn, iters=ITERS):
    for _ in range(WARMUP):
        fn()
    sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    sync()
    return (time.perf_counter() - t0) / iters * 1e3


def report_flops(name, fn, flops, iters=ITERS):
    ms = ms_per_iter(fn, iters=iters)
    tflops = flops / ms / 1e9
    print(f"{name:>32}  {ms:8.3f} ms  {tflops:8.2f} TFLOP/s")


def report_bw(name, fn, traffic, iters=ITERS, inplace=False):
    ms = ms_per_iter_inplace(fn, iters=iters) if inplace else ms_per_iter(fn, iters=iters)
    gbs = traffic / ms / 1e6
    print(f"{name:>32}  {ms:8.3f} ms  {gbs:8.1f} GB/s")


def bench_matmul():
    orig_tf32 = tp.musa.allow_tf32()
    try:
        for n in (2048, 4096):
            flops = 2.0 * n**3
            a32 = tp.rand(n, n, dtype=tp.float32, device="musa")
            b32 = tp.rand(n, n, dtype=tp.float32, device="musa")

            tp.musa.set_allow_tf32(False)
            report_flops(f"matmul {n}^3 fp32 (strict)", lambda: tp.mm(a32, b32), flops)

            tp.musa.set_allow_tf32(True)
            report_flops(f"matmul {n}^3 fp32 (tf32)", lambda: tp.mm(a32, b32), flops)

            a16 = a32.to(tp.float16)
            b16 = b32.to(tp.float16)
            report_flops(f"matmul {n}^3 fp16", lambda: tp.mm(a16, b16), flops)

            abf = a32.to(tp.bfloat16)
            bbf = b32.to(tp.bfloat16)
            report_flops(f"matmul {n}^3 bf16", lambda: tp.mm(abf, bbf), flops)

        # 3D Linear with muBLASLt fused bias epilogue
        x = tp.rand(8, 512, 4096, dtype=tp.float16, device="musa")
        w = tp.rand(4096, 4096, dtype=tp.float16, device="musa")
        bias = tp.rand(4096, dtype=tp.float16, device="musa")
        flops_lin = 2.0 * 8 * 512 * 4096 * 4096
        report_flops(
            "linear 8x512x4096 fp16+bias",
            lambda: tp.nn.functional.linear(x, w, bias),
            flops_lin,
        )
        # Fused muBLASLt GELU + bias epilogue
        x2 = x.reshape(4096, 4096)
        w2 = w.transpose(0, 1).contiguous()
        report_flops(
            "addmm+gelu 4096^3 fp16",
            lambda: m.ops.addmm_activation(bias, x2, w2, use_gelu=True),
            flops_lin,
        )
    finally:
        tp.musa.set_allow_tf32(orig_tf32)


def bench_fusion_compiler():
    n = 1 << 22  # 4M fp32 elements
    x = tp.randn(n, dtype=tp.float32, device="musa")
    y = tp.randn(n, dtype=tp.float32, device="musa")

    def chain(a, b):
        return (a * b + 1.0).sigmoid() * tp.nn.functional.silu(a) - b.abs()

    compiled = tp.compile(chain, backend="musa_stax")
    traffic = 3 * 4 * n  # 2 reads + 1 write
    report_bw("pointwise 7-op eager 4M f32", lambda: chain(x, y), traffic)
    report_bw("pointwise 7-op fused 4M f32", lambda: compiled(x, y), traffic)


def bench_flash_sdpa():
    B, H, L, D = 4, 16, 1024, 64
    # Causal attention FLOPs: 2 * B * H * L^2 * D (Q@K^T + P@V, halved for causal)
    flops = 2.0 * B * H * L * L * D
    for name, dt in (("fp16", tp.float16), ("bf16", tp.bfloat16)):
        q = tp.randn(B, H, L, D, dtype=dt, device="musa")
        k = tp.randn(B, H, L, D, dtype=dt, device="musa")
        v = tp.randn(B, H, L, D, dtype=dt, device="musa")
        report_flops(
            f"flash_sdpa {B}x{H}x{L}x{D} {name}",
            lambda: tp.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True),
            flops,
        )


def bench_conv():
    fn = tp.nn.functional.conv2d
    flops = 2 * 8 * 64 * 56 * 56 * 64 * 3 * 3
    for name, dt in (("fp32", tp.float32), ("fp16", tp.float16)):
        x = tp.rand(8, 64, 56, 56, dtype=dt, device="musa")
        w = tp.rand(64, 64, 3, 3, dtype=dt, device="musa")
        report_flops(f"conv2d 8x64x56^2 {name}", lambda: fn(x, w, None, 1, 1, 1, 1), flops)


def bench_memory_ops():
    n = 1 << 24
    x = tp.rand(n, dtype=tp.float32, device="musa") + 0.5
    report_bw("sum 16M fp32", lambda: x.sum(), 4 * n)

    rows, cols = 1 << 14, 1024
    xs = tp.rand(rows, cols, dtype=tp.float32, device="musa")
    report_bw("softmax 16M fp32", lambda: tp.softmax(xs, dim=-1), 2 * 4 * rows * cols)

    # Fused LayerNorm & RMSNorm
    xn = tp.randn(4096, 4096, dtype=tp.float16, device="musa")
    wn = tp.ones(4096, dtype=tp.float16, device="musa")
    bn = tp.zeros(4096, dtype=tp.float16, device="musa")
    report_bw(
        "layer_norm 4096x4096 fp16",
        lambda: tp.nn.functional.layer_norm(xn, (4096,), wn, bn, 1e-5),
        2 * 2 * 4096 * 4096,
    )
    report_bw(
        "rms_norm 4096x4096 fp16",
        lambda: tp.nn.functional.rms_norm(xn, (4096,), wn, 1e-6),
        2 * 2 * 4096 * 4096,
    )

    # Tiled 2D transpose
    xt = tp.randn(4096, 4096, dtype=tp.float32, device="musa")
    report_bw("transpose 4096x4096 fp32", lambda: xt.t().contiguous(), 2 * 4 * 4096 * 4096)

    # muFFT 1D R2C
    xf = tp.randn(1024, 4096, dtype=tp.float32, device="musa")
    # Effective traffic: read 4096 f32 + write 2049 complex64 (8 bytes each)
    fft_bytes = 1024 * (4096 * 4 + 2049 * 8)
    report_bw("rfft 1024x4096 fp32", lambda: tp.fft.rfft(xf, dim=-1), fft_bytes)

    # Fused AdamW over 4M fp32 parameters (reads p, g, m, v; writes p, m, v = 7 * 4B)
    p = tp.randn(4 * 1024 * 1024, dtype=tp.float32, device="musa")
    g = tp.randn_like(p)
    exp_avg = tp.zeros_like(p)
    exp_avg_sq = tp.zeros_like(p)
    step = tp.tensor(1.0, device="musa")
    report_bw(
        "fused_adamw 4M fp32",
        lambda: tp.ops.tp._fused_adamw_(
            [p],
            [g],
            [exp_avg],
            [exp_avg_sq],
            [],
            [step],
            lr=1e-3,
            beta1=0.9,
            beta2=0.999,
            weight_decay=1e-2,
            eps=1e-8,
            amsgrad=False,
            maximize=False,
        ),
        7 * 4 * p.numel(),
        inplace=True,
    )


if __name__ == "__main__":
    props = tp.musa.get_device_properties(0)
    print(f"Device: {props.name} (arch {props.major}.{props.minor}, {props.multi_processor_count} MPs), iters={ITERS}")
    bench_matmul()
    bench_flash_sdpa()
    bench_conv()
    bench_memory_ops()
    bench_fusion_compiler()
