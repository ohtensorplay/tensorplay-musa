<p align="center">
  <img src="docs/musa.png" alt="MUSA" width="120">
</p>

<h1 align="center">tensorplay-musa</h1>

<p align="center">
  Moore Threads <b>MUSA</b> native backend for <a href="https://github.com/bluemoon-o2/TensorPlay">TensorPlay</a> — part of the <a href="https://www.tensorplay.cn/">TensorPlay Mega</a> ecosystem.<br>
  <sub>Travel light. Reach the frontier.</sub>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python"></a>
  <a href="https://github.com/ohtensorplay/tensorplay-musa/actions/workflows/build_and_test.yml"><img src="https://img.shields.io/github/actions/workflow/status/ohtensorplay/tensorplay-musa/build_and_test.yml?style=flat-square&label=build%20%26%20test" alt="build and test"></a>
  <a href="https://github.com/ohtensorplay/tensorplay-musa/actions/workflows/lint.yml"><img src="https://img.shields.io/github/actions/workflow/status/ohtensorplay/tensorplay-musa/lint.yml?style=flat-square&label=lint" alt="lint"></a>
</p>

<p align="center">
  <a href="./README.md"><strong>English</strong></a> ·
  <a href="./README.zh.md">中文</a> ·
  <a href="https://www.tensorplay.cn/docs/backends/musa/">Backend Manual</a> ·
  <a href="https://www.tensorplay.cn/">Website</a> ·
  <a href="https://mega.tensorplay.cn/">MegaHub</a>
</p>

---

A production out-of-tree backend that runs TensorPlay on Moore Threads MUSA GPUs
(MTT S80/S4000 and later) through the full MUSA SDK stack: **muBLAS / muBLASLt**
for dense, FP8, and fused-epilogue matrix products, **muDNN** for NCHW/NHWC
convolutions and FlashAttention (including variable-length sequences), **muFFT**
for spectral transforms, **muSOLVER** for dense linear algebra, **muSPARSE** for
sparse matrix multiplication, and **MCCL** for distributed collectives.  It fills
TensorPlay's `PrivateUse1` slot and registers the `"musa"` device; the backend
contract is documented in [Adding a device backend].

```python
import tensorplay as tp
import tensorplay_musa

x = tp.randn(64, 64, device="musa", dtype=tp.bfloat16)
y = (x @ x.t()).relu().sum()
print(y.item())
```

## Install

Requires TensorPlay, the MUSA SDK (`>= 5.2`, under `MUSA_HOME`, default
`/usr/local/musa`), a host C++ compiler, and `mcc`.

```bash
pip install tensorplay
pip install .
```

Native C++ and `.mu` device kernels compile against the installed SDK on first
import and are cached under `~/.cache/tensorplay_extensions`.
`TP_MUSA_ARCH_LIST` (e.g. `22` for MTT S4000, `22;31` for two cards),
`MAX_JOBS`, and `TP_MUSA_MCC` tune the build.

## Capabilities

- **Runtime, Streams & Events**: full device properties & compute capability
  queries (`get_device_properties`, `get_device_capability`, `is_bf16_supported`),
  multi-stream & event API (`Stream`, `Event`, `stream()`, `wait_event`,
  `wait_stream`, `elapsed_time`, `record_stream`), P2P copies, and TF32 control
  (`allow_tf32` / `set_allow_tf32`).
- **Memory, VMM & Graphs**: split/coalesce `CachingAllocator` with
  **MUSA VMM `expandable_segments`** (`TP_MUSA_ALLOC_CONF=expandable_segments:True`
  or `set_allocator_settings(expandable_segments=True)`), `memory_stats`,
  `memory_snapshot`, `memory_summary`, `set_per_process_memory_fraction`,
  page-locked host memory (`pin_memory`, `is_pinned`, async H2D/D2H transfers),
  and multi-instance `MUSAGraph` with shared memory pools (`graph()`,
  `graph_pool_handle()`, `make_graphed_callables`).
- **STAX Auto-Fusion Compiler (`tensorplay.compile`)**:
  - `backend="musa_stax"` (alias `"musa"`): FX-graph GEMM+activation epilogue
    fusion (`linear/addmm + gelu/relu` → single-kernel muBLASLt) and maximal
    pointwise DAG auto-fusion JIT-compiled via `mcc` into 128-bit `float4`
    vectorized `.mu` kernels (disk & memory cached).
  - `backend="musa_stax_graphs"` & `backend="musagraphs"`: combines auto-fusion
    with shape-keyed `MUSAGraph` capture & replay.
- **Compute, LLM & Sparse Kernels**:
  - **BLAS / muBLASLt**: FP16, BF16, TF32, FP32, FP64, Complex64/128 GEMM;
    single-launch N-D strided-batched & broadcast `matmul`; 3D/N-D `linear`
    with fused muBLASLt `BIAS` / `RELU_BIAS` / `GELU_BIAS` epilogues
    (`_addmm_activation`); native muBLASLt FP8 scaled GEMM (`_scaled_mm`);
    MoE `grouped_mm` / `_grouped_mm` / `_scaled_grouped_mm`; `addmm`, `baddbmm`,
    `mv`, `dot`, `outer`.
  - **LLM & Attention**: muDNN FlashAttention `scaled_dot_product_attention`
    forward & backward (FP16/BF16 + GQA), **variable-length FlashAttention**
    (`tensorplay_musa.ops.flash_attn_varlen` fwd/bwd), fused `rms_norm` fwd/bwd,
    `rotary_embedding` (RoPE), and fused SwiGLU (`silu_mul`, `silu_and_mul`).
  - **NN, NHWC Conv, Normalization & Selection**: muDNN convolutions with
    heuristic algorithm cache and **native `NHWC` / `NDHWC` channels-last**
    forward & backward, fused single-pass `layer_norm` fwd/bwd, BF16/FP16/FP32
    pooling, `embedding`, `dropout`, `cross_entropy`/`nll_loss`, `upsample`,
    CUB radix `sort`/`argsort`, `topk`, `cumsum`/`cumprod`, `nonzero`, `unique`,
    32×33 tiled 2D transpose, exact `int64`/bool reductions, arbitrary-dim
    `softmax`/`log_softmax`, and Philox4x32-10 device RNG.
  - **Spectral, Linalg, Sparse & Quantization**: Complex64/128 ops, cached
    `muFFT` 1D/2D/ND C2C/R2C/C2R + backward, `muSOLVER` `cholesky`, `lu_factor`,
    `lu_solve`, `solve`, `solve_triangular`, `inv`, `det`/`slogdet`, `qr`,
    `svd`, `eigh`, `muSPARSE` CSR SpMM (`tensorplay_musa.ops.csr_spmm`), plus
    FP8 (`float8_e4m3fn` / `float8_e5m2`) & INT8 quantization.
- **Training & AMP**: `tensorplay_musa.amp` (`autocast`, `GradScaler`),
  zero-sync 128-bit `float4` vectorized multi-tensor `_fused_adam_` /
  `_fused_adamw_` (100% `MUSAGraph`-capturable, including `tensor_lr`) and
  `_foreach_*` optimizers.
- **Distributed (`mccl`)**: `dist.init_process_group("mccl")` with a dedicated
  high-priority communication stream, event handoff, BF16/FP16/FP32/FP64/Int8/Int64
  collectives (`all_reduce`, `broadcast`, `reduce`, `all_gather`,
  `reduce_scatter`, `all_to_all`, `send`/`recv`, `barrier`), `async_op=True`,
  and `coalescing_manager()`.
- **Extensions & Migration**: `tensorplay_musa.utils.cpp_extension`
  (`MUSAExtension` + `BuildExtension` for `setup.py`, `load` / `load_inline`
  for JIT of `.mu` / `.cpp` sources, `load_custom_ops` for pre-built
  libraries, `resolve_symbol` for global lookup), plus
  `tensorplay_musa.migrate.transfer_to_musa`.

Any op or dtype not covered natively falls back automatically to TensorPlay's
host implementation.

## Custom operators

`tensorplay_musa.library` is the Python declaration layer: it wraps
`tensorplay.library` (`custom_op`, `register_kernel`, `register_fake`,
`register_autograd`, `register_vmap`, `register_autocast`) and canonicalises
`"musa"`, `"privateuseone"` and `"PrivateUse1"` to one slot. A portable body
and a MUSA kernel can coexist on the same operator:

```python
import tensorplay as tp
from tensorplay_musa import library

@library.custom_op("acme::scaled_relu", mutates_args=())
def scaled_relu(x: tp.Tensor, scale: float) -> tp.Tensor:
    return (x * scale).relu()

@library.register_kernel("acme::scaled_relu")   # defaults to the MUSA slot
def _scaled_relu_musa(x, scale):
    return (x * scale).relu()

@library.register_fake("acme::scaled_relu")
def _scaled_relu_meta(x, scale):
    return x.new_empty(x.shape)
```

**JIT**: `load_inline` imports the result as a Python module by default; pass
`is_python_module=False` for a plain ctypes handle. Objects are cached per
source text and rebuilt only when the source, a header named by its depfile,
the flags, the compiler or `libp10` changed.

**AOT**: `MUSAExtension` + `BuildExtension` drive `setup.py`. `.mu` / `.cu`
sources go through `mcc`, `.cpp` through the host compiler; adding the literal
`"force_mcc"` to the `cxx` flags moves a `.cpp` that mentions `half` to
`mcc -x musa`. `dlink=True` runs `mcc -dlink` for cross-translation-unit device
symbols.

**Pre-built libraries**: `tensorplay_musa.load_custom_ops(path)` opens a
shared library with `RTLD_GLOBAL`, so its static `TENSORPLAY_LIBRARY_IMPL`
registrations take effect; `tensorplay_musa.resolve_symbol` resolves entry
points through the global scope. `TP_MUSA_CUSTOM_OPS` (colon-separated) is
loaded with the backend.

## Performance

Measured on an **MTT S4000** (`arch 2.2`, 56 MPs) with `benchmarks/bench_ops.py`
(warmed up and drained per batch so numbers reflect real device execution time):

| Case | Latency | Throughput |
| --- | ---: | ---: |
| `matmul` 4096³ bf16 | 1.783 ms | **77.07 TFLOP/s** |
| `matmul` 4096³ fp16 | 1.799 ms | **76.38 TFLOP/s** |
| `linear` 8×512×4096 fp16 + bias (muBLASLt) | 2.631 ms | **52.23 TFLOP/s** |
| `addmm + gelu` 4096³ fp16 (muBLASLt epilogue) | 2.637 ms | **52.12 TFLOP/s** |
| `matmul` 4096³ fp32 (TF32) | 4.143 ms | **33.17 TFLOP/s** |
| `matmul` 4096³ fp32 (strict) | 9.173 ms | **14.98 TFLOP/s** |
| FlashAttention SDPA 4×16×1024×64 fp16 | 0.359 ms | **23.91 TFLOP/s** |
| FlashAttention SDPA 4×16×1024×64 bf16 | 0.363 ms | **23.67 TFLOP/s** |
| `conv2d` 8×64×56² fp16 | 0.158 ms | **11.72 TFLOP/s** |
| `conv2d` 8×64×56² fp32 | 0.181 ms | **10.25 TFLOP/s** |
| 7-op pointwise DAG (`musa_stax` fused, 4M fp32) | 0.100 ms | **505.1 GB/s** (**22.1×** vs eager) |
| `transpose` 4096×4096 fp32 (32×33 tiled) | 0.324 ms | **413.8 GB/s** |
| `sum` 16M fp32 | 0.199 ms | **336.6 GB/s** |
| `rfft` 1024×4096 fp32 (muFFT) | 0.112 ms | **300.5 GB/s** |
| `fused_adamw` 4M fp32 (zero-sync `float4`) | 0.407 ms | **288.7 GB/s** |
| `softmax` 16M fp32 | 0.528 ms | **254.1 GB/s** |
| `rms_norm` 4096×4096 fp16 (fused) | 0.288 ms | **232.7 GB/s** |
| `layer_norm` 4096×4096 fp16 (fused) | 0.433 ms | **155.1 GB/s** |

Contiguous unary and scalar-affine kernels use 128-bit (`float32`) and 32-bit
(`float16`) vectorized loads/stores (reaching 428 GB/s in `float32` and 330 GB/s
in `float16`).

## Profiling

`tensorplay.profiler` reports per-operation device time via MUSA events and
joins kernel records to the operator that launched them.

## Development

```bash
pip install pytest
TP_MUSA_ARCH_LIST=22 pytest tests
```

All 445 tests (`test_musa.py`, `test_musa_distributed.py`, and
`test_musa_production.py`) pass on MTT S4000 hardware.

## License

[Apache License 2.0](LICENSE).  Moore Threads and MUSA are trademarks of Moore
Threads Technology Co., Ltd.; this project is not affiliated with or endorsed
by Moore Threads.

[Adding a device backend]: https://github.com/bluemoon-o2/TensorPlay/blob/main/docs/source/notes/backends.md
