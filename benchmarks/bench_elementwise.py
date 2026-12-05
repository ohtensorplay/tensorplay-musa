"""Effective-bandwidth micro-benchmark for the contiguous elementwise kernels.

Reports median iteration time and effective DRAM traffic (read + write) for the
unary map (``exp``) and the scalar affine (``mul_`` by a constant) at a size
large enough to be bandwidth bound.  Run against a build with the vectorized
elementwise path and against a scalar rebuild to see the wide-access gain::

    PYTHONPATH=. python benchmarks/bench_elementwise.py

The half-precision ``exp`` is compute bound (one ``expf`` per lane), so it
shows a smaller gain than the pure-memory affine path.
"""

import time

import tensorplay as tp
import tensorplay_musa as m

m.load()

N = 1 << 24  # elements
WARMUP = 5
ITERS = 30


def sync():
    m.runtime.synchronize()


def bench(fn, traffic_bytes):
    for _ in range(WARMUP):
        fn()
    sync()
    times = []
    for _ in range(ITERS):
        t0 = time.perf_counter()
        fn()
        sync()
        times.append(time.perf_counter() - t0)
    times.sort()
    med = times[len(times) // 2]
    return med * 1e3, traffic_bytes / med / 1e9


def run(name, dtype, elem):
    x = tp.rand(N, dtype=dtype, device="musa") + 0.5
    traffic = 2 * N * elem
    exp_ms, exp_bw = bench(lambda: x.exp(), traffic)
    aff_ms, aff_bw = bench(lambda: x.mul_(1.5), traffic)
    print(f"{name:>8}  exp   {exp_ms:8.3f} ms  {exp_bw:7.1f} GB/s")
    print(f"{name:>8}  mul_  {aff_ms:8.3f} ms  {aff_bw:7.1f} GB/s")


if __name__ == "__main__":
    print(f"N={N}  iters={ITERS}")
    run("float32", tp.float32, 4)
    run("float16", tp.float16, 2)