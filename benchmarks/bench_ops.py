"""Throughput benchmark over the major native compute paths.

A head-to-head against another MUSA framework needs that framework installed;
this instead reports the absolute throughput the backend reaches on an MTT
S4000:
matmul and convolution in GFLOP/s, and the memory-bound reduction / softmax in
effective GB/s.  Each case enqueues a batch and drains the stream once, so the
numbers are real device time regardless of the backend's lazy execution and
allocator recycling::

    PYTHONPATH=. python benchmarks/bench_ops.py
"""

import time

import tensorplay as tp
import tensorplay_musa as m

m.load()

WARMUP = 5
ITERS = 20


def sync():
    m.runtime.synchronize()


def ms_per_iter(fn):
    """Wall time per iteration: enqueue a batch, then drain the stream once.

    The backend executes lazily, so a single trailing synchronize is what
    makes the batch actually run; dividing the drained batch by its length
    gives per-operation time for both eager and deferred ops.
    """
    keep = [fn() for _ in range(WARMUP)]  # retain outputs from allocator recycling
    sync()
    t0 = time.perf_counter()
    for _ in range(ITERS):
        keep.append(fn())
    sync()
    return (time.perf_counter() - t0) / ITERS * 1e3


def gflops(name, fn, flops):
    ms = ms_per_iter(fn)
    print(f"{name:>22}  {ms:8.3f} ms  {flops / ms / 1e6:9.1f} GFLOP/s")


def gbytes(name, fn, traffic):
    ms = ms_per_iter(fn)
    print(f"{name:>22}  {ms:8.3f} ms  {traffic / ms / 1e6:9.1f} GB/s")


def matmul():
    for n in (1024, 2048):
        a = tp.rand(n, n, dtype=tp.float32, device="musa")
        b = tp.rand(n, n, dtype=tp.float32, device="musa")
        gflops(f"matmul {n}^3", lambda: tp.mm(a, b), 2.0 * n ** 3)


def reduction():
    n = 1 << 24
    x = tp.rand(n, dtype=tp.float32, device="musa") + 0.5
    gbytes("sum 16M f32", lambda: x.sum(), 4 * n)


def softmax():
    rows, cols = 1 << 14, 1024
    x = tp.rand(rows, cols, dtype=tp.float32, device="musa")
    gbytes("softmax 16M f32", lambda: tp.softmax(x, dim=-1), 2 * 4 * rows * cols)


def conv():
    x = tp.rand(8, 64, 56, 56, dtype=tp.float32, device="musa")
    w = tp.rand(64, 64, 3, 3, dtype=tp.float32, device="musa")
    fn = tp.nn.functional.conv2d
    flops = 2 * 8 * 64 * 56 * 56 * 64 * 3 * 3
    gflops("conv2d 8x64x56^2", lambda: fn(x, w, None, 1, 1, 1, 1), flops)


if __name__ == "__main__":
    print(f"iters={ITERS}")
    matmul()
    reduction()
    softmax()
    conv()