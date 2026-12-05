<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lexing-2026/TensorPlay/main/docs/images/tensorplay-lockup-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/lexing-2026/TensorPlay/main/docs/images/tensorplay-lockup.png">
    <img src="https://raw.githubusercontent.com/lexing-2026/TensorPlay/main/docs/images/tensorplay-lockup.png" alt="TensorPlay" width="420">
  </picture>
</h1>

<p align="center">
  Moore Threads <b>MUSA</b> device backend for <a href="https://github.com/lexing-2026/TensorPlay">TensorPlay</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python"></a>
</p>

<p align="center"><a href="./README.md"><strong>English</strong></a> · <a href="./README.zh.md">中文</a></p>

---

An out-of-tree backend that runs TensorPlay on Moore Threads MUSA GPUs (MTT
S80/S4000 and later) through the MUSA SDK: muBLAS for matrix products, muDNN for
neural-network layers and MCCL for distributed collectives.  It fills
TensorPlay's `PrivateUse1` slot and names the device `"musa"`; the backend
contract is documented in [Adding a device backend].

```python
import tensorplay as tp
import tensorplay_musa

x = tp.randn(64, 64, device="musa")
y = (x @ x.t()).relu().sum()
print(y.item())
```

## Install

Needs TensorPlay, the MUSA SDK (>= 5.2, under `MUSA_HOME`, default
`/usr/local/musa`), a host C++ compiler and `mcc`.

```bash
pip install tensorplay
pip install .
```

The native sources compile against the installed SDK on first import and are
cached under `~/.cache/tensorplay_extensions`.  `TP_MUSA_ARCH`, `MAX_JOBS` and
`TP_MUSA_MCC` tune the build.

## Supported operations

Native: allocation and memory, copies/casts/fills, unary/binary/scalar
elementwise, reductions and softmax, matrix products over muBLAS, convolutions
over muDNN, pooling, normalization, comparisons, indexing, and the `mccl`
collectives.  Everything else, and any dtype the kernels do not cover, runs
through TensorPlay's host fallback.

## Distributed

`dist.init_process_group("mccl")` runs the collectives (`all_reduce`,
`broadcast`, `reduce`, `all_gather`, `reduce_scatter`, `all_to_all`,
`send`/`recv`, `barrier`) over MCCL on MUSA tensors.  Launch one process per
card with the usual `RANK` / `WORLD_SIZE` / `MASTER_ADDR` / `MASTER_PORT`
variables.

## Performance

Measured on an MTT S4000 with the scripts in `benchmarks/` (one batch of
operations drained per case, so the numbers are real device time):

| Case | Throughput |
| --- | ---: |
| matmul 2048³ fp32 | 13.7 TFLOP/s |
| conv2d 8×64×56² fp32 | 9.5 TFLOP/s |
| sum 16M fp32 | 334 GB/s |
| softmax 16M fp32 | 249 GB/s |

The contiguous unary and scalar-affine kernels are vectorized (128-bit float32,
32-bit float16 accesses); an A/B against a scalar build moves the affine path
from 280 to 428 GB/s (float32) and 138 to 330 GB/s (float16).

## Profiling

`tensorplay.profiler` reports per-operation device time and joins kernel
records to the operation that launched them.

## Development

```bash
pip install pytest
pytest tests
```

## License

[Apache License 2.0](LICENSE).  Moore Threads and MUSA are trademarks of Moore
Threads Technology Co., Ltd.; this project is not affiliated with or endorsed
by Moore Threads.

[Adding a device backend]: https://github.com/lexing-2026/TensorPlay/blob/main/docs/source/notes/backends.md
