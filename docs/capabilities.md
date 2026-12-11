# Capabilities

What is native on the card, grouped by area. Anything not listed falls back to
TensorPlay's host implementation automatically, so a model still runs.

## Runtime, streams and events

Device property and compute-capability queries (`get_device_properties`,
`get_device_capability`, `is_bf16_supported`), multi-stream and event API
(`Stream`, `Event`, `stream()`, `wait_event`, `wait_stream`, `elapsed_time`,
`record_stream`), peer-to-peer copies, and TF32 control (`allow_tf32` /
`set_allow_tf32`).

## Memory, VMM and graphs

A split/coalesce `CachingAllocator` with MUSA VMM `expandable_segments`,
`memory_stats`, `memory_snapshot`, `memory_summary`,
`set_per_process_memory_fraction`, page-locked host memory (`pin_memory`,
`is_pinned`, asynchronous H2D/D2H), and multi-instance `MUSAGraph` with shared
memory pools (`graph()`, `graph_pool_handle()`, `make_graphed_callables`).

## Compilation

- `backend="musa_stax"` (alias `"musa"`): GEMM+activation epilogue fusion
  (`linear`/`addmm` + `gelu`/`relu` into one muBLASLt kernel) and maximal
  pointwise DAG fusion JIT-compiled through `mcc` into 128-bit `float4`
  vectorized `.mu` kernels, cached on disk and in memory.
- `backend="musa_stax_graphs"` and `backend="musagraphs"`: auto-fusion plus
  shape-keyed `MUSAGraph` capture and replay.

## Compute, LLM and sparse kernels

- **BLAS / muBLASLt**: FP16, BF16, TF32, FP32, FP64 and complex64/128 GEMM;
  single-launch N-D strided-batched and broadcast `matmul`; N-D `linear` with
  fused `BIAS` / `RELU_BIAS` / `GELU_BIAS` epilogues (`_addmm_activation`);
  native FP8 scaled GEMM (`_scaled_mm`); MoE `grouped_mm`, `_grouped_mm`,
  `_scaled_grouped_mm`; `addmm`, `baddbmm`, `mv`, `dot`, `outer`.
- **LLM and attention**: muDNN FlashAttention forward and backward (FP16/BF16,
  grouped query heads), variable-length FlashAttention
  (`tensorplay_musa.ops.flash_attn_varlen`), fused `rms_norm` forward and
  backward, `rotary_embedding`, fused SwiGLU (`silu_mul`, `silu_and_mul`).
- **NN, channels-last convolution, normalization, selection**: muDNN
  convolutions with a heuristic algorithm cache and native `NHWC`/`NDHWC`
  forward and backward, fused single-pass `layer_norm`, BF16/FP16/FP32 pooling,
  `embedding`, `dropout`, `cross_entropy`/`nll_loss`, `upsample`, radix
  `sort`/`argsort`, `topk`, `cumsum`/`cumprod`, `nonzero`, `unique`, tiled 2D
  transpose, exact int64/bool reductions, arbitrary-dimension
  `softmax`/`log_softmax`, and a Philox4x32-10 device RNG.
- **Spectral, linalg, sparse, quantization**: complex64/128 ops, cached muFFT
  1D/2D/ND transforms with backward, muSOLVER `cholesky`, `lu_factor`,
  `lu_solve`, `solve`, `solve_triangular`, `inv`, `det`/`slogdet`, `qr`, `svd`,
  `eigh`, muSPARSE CSR SpMM (`tensorplay_musa.ops.csr_spmm`), and FP8
  (`float8_e4m3fn`, `float8_e5m2`) plus INT8 quantization.

## Training and AMP

`tensorplay_musa.amp` (`autocast`, `GradScaler`), zero-sync 128-bit vectorized
multi-tensor `_fused_adam_` / `_fused_adamw_` that are fully graph-capturable
(including `tensor_lr`), and the `_foreach_*` optimizer families.

## Distributed (mccl)

`dist.init_process_group("mccl")` with a dedicated high-priority communication
stream, event handoff, BF16/FP16/FP32/FP64/Int8/Int64 collectives
(`all_reduce`, `broadcast`, `reduce`, `all_gather`, `reduce_scatter`,
`all_to_all`, `send`/`recv`, `barrier`), `async_op=True`, and
`coalescing_manager()`.

## Extensions and migration

`tensorplay_musa.utils.cpp_extension` (`MUSAExtension` + `BuildExtension` for
`setup.py`, `load`/`load_inline` for JIT of `.mu`/`.cpp` sources,
`load_custom_ops` for pre-built libraries, `resolve_symbol` for global lookup),
plus `tensorplay_musa.migrate.transfer_to_musa`.
