# Capabilities

## Runtime, Arch Traits, Streams & Events

- **Device & Arch Queries**: `get_device_properties`, `get_device_capability`,
  `get_arch_capabilities` (`arch_code`, `warp_size`, `has_bf16`, `has_tf32`, `has_fp8`,
  `has_tme`, `has_sqmma`, `has_vmm`), `is_bf16_supported`, `get_device_name`.
- **Streams & Events**: `Stream` (exposing `raw_stream`/`cuda_stream` for
  `tp.accelerator` and Stax), `Event`, `stream()`, `wait_event`, `wait_stream`,
  `elapsed_time`, `record_stream`, GC/shutdown-safe teardown (`sys.is_finalizing()`
  guards and `on_stream_destroyed`).
- **P2P & Precision**: direct MTLink peer-to-peer DMA (`can_device_access_peer`,
  `enable_peer_access`) and C++-wired `tp.backends.musa.{matmul,mudnn}.allow_tf32`
  plus `enable_{flash,mem_efficient,math}_sdp`.
- **Host-Fallback Auditor**: `count_host_fallbacks()`, `forbid_host_fallbacks()`,
  and `TP_MUSA_FORBID_HOST_FALLBACK=1` guarantee zero silent CPU fallbacks.

## Memory, VMM, MemPool & MUSAGraph

- Split/coalesce `CachingAllocator` with **MUSA VMM `expandable_segments`**
  (`TP_MUSA_ALLOC_CONF=expandable_segments:True` or `set_allocator_settings`),
  `memory_stats`, `memory_snapshot`, `memory_summary`,
  `set_per_process_memory_fraction`, and pinned host staging (`pin_memory`,
  `is_pinned`).
- `RTLD_GLOBAL` raw C allocator (`tp_musa_raw_alloc`, `tp_musa_raw_delete`,
  `tp_musa_flush_launches`) so Triton-MUSA and custom kernels share TensorPlay's
  caching allocator and graph `MemPool` with zero external framework dependency.
- Multi-instance `MUSAGraph` (aliased as `tp.musa.Graph` and registered into
  `tp.accelerator.Graph()`), refcounted private `MemPool`, `graph()`,
  `graph_pool_handle()`, and `make_graphed_callables()`.

## Layer 0 Mega Ops, VMM & `GraphRuntime` Registration (`tensorplay_musa.mega_ops`)

- Registers all **13 canonical `tensorplay.ops.mega` primitives**
  (`paged_attention`, `varlen_flash_attn`, `rms_norm`, `fused_rope`, `swiglu`,
  `grouped_mm`, `w4a16_mm`, `fp8_mm`, `fused_ce`, `fused_adamw`,
  `deform_conv2d`, `pinned_host_alloc`, `dequantize_nf4`) backed by `muDNN`,
  `muBLASLt`, and native `.mu` kernels.
- Registers `MUSAGraph` into `tensorplay.accelerator`, the MUSA VMM capability
  probe into `tensorplay.nn.cache`, lazy `MusaTileProvider` registration into
  Stax (`register_tile_backend`), and `"musa"` into `tensorplay.serve`
  (`GraphRuntime`, `GraphEnsemble`, and `GpuVisionPreprocessor`).

## Next-Gen Hybrid Compiler (`backend="musa"`)

Registered via `tensorplay_compiler_backends` (with `"stax_musa"` and
`"musa_inductor"` aliases):

- **Stage 1 — Native `.mu` FX Fusion & Stax Gen-3 (`MusaTileProvider`)**:
  native `.mu` pointwise chain fusion (`compiler/pointwise_fusion.py`: compiles
  128-bit vectorized `Vec4`/`Vec8` `.mu` kernels via `mcc -O3` with SHA-256 disk
  caching and direct `MUSAGraph` capture compatibility), GEMM-residual `addmm`
  epilogue fusion (`fuse_gemm_residual`), pluggable `MusaTileProvider`
  (`swiglu_gemm`, `bf16_gemm`, `silu_and_mul`, `fp8_gemm` gated to `mp_31`+),
  arch-aware analytical tile selector (`select_musa_analytical_tile_config`,
  honoring `mp_22` 128-lane/96 KiB SMEM vs `mp_31` 32-lane/228 KiB SMEM prefill
  and batched-decode geometries), plus lazy FlagTree/Triton-MUSA (`mtgpu`) and
  optional TileLang-MUSA lowering with zero eager `triton` imports at startup.
- **Stage 2 — Native Multi-Shape `MUSAGraph` Cache**: `MUSAGraphManager` /
  `MUSAGraphRunner` with shared `MemPool`, zero-copy static weight binding,
  automatic drift promotion, and unsafe-op skip analysis.
- Supported modes: `"default"`, `"reduce-overhead"`, `"max-autotune"`,
  `"max-autotune-no-musagraph"`, `"max-autotune-no-cudagraphs"`, and
  `"eager-graph"`.

## Compute, LLM, NN & Sparse Kernels

- **BLAS / `muBLASLt`**: FP16, BF16, TF32, FP32, FP64, Complex64/128 GEMM;
  N-D strided-batched/broadcast `matmul`; fused `BIAS`/`RELU_BIAS`/`GELU_BIAS`
  epilogues (`_addmm_activation`); native FP8 `_scaled_mm` (`mp_31`+); MoE
  `grouped_mm` / `_grouped_mm` / `_scaled_grouped_mm`.
- **LLM & Attention**: `muDNN` FlashAttention `scaled_dot_product_attention`
  fwd/bwd (FP16/BF16 + GQA + logit softcap + cached `(out, lse)` backward fast
  path), Split-KV GQA-grouped FlashDecoding (`tp_musa_gqa_decode_attn`),
  variable-length FlashAttention (`tensorplay_musa.ops.flash_attn_varlen` with
  on-GPU per-sequence fallback when `muDNN` rejects `RunFlashVarlen`),
  single-pack 128-bit fused `rms_norm` fwd/bwd, native 128-bit `fused_rope` /
  `rotary_embedding` / `_fused_rope_neox` fwd/bwd, and 2D-grid 128-bit fused
  SwiGLU (`silu_mul`/`silu_mul_backward`, `silu_and_mul`/`silu_and_mul_backward`).
- **Elementwise, Copy & Indexing (526 registered ops / 116 `.mu` kernels)**:
  zero-spill 128-bit `Pack<T, 4/8>` contiguous binary, row/col broadcast, and
  dedicated hot unary kernels (`relu`, `gelu`, `silu`, etc.); zero-division 4D
  & N-D inner-contiguous 128-bit `copy_strided` (attention `[B,H,S,D] <-> [B,S,H,D]`);
  native GPU `zeros`, `ones`, `arange`, and `index.Tensor`.
- **NN, Conv, Norm, Selection**: heuristic-cached `muDNN` NCHW & native
  `NHWC`/`NDHWC` convolutions, single-pass `layer_norm`, pooling, `embedding`,
  `dropout`, losses (`l1_loss`, `kl_div`, `cross_entropy`, `nll_loss`),
  CUB radix `sort`/`argsort`, `topk`, `cumsum`/`cumprod`, `nonzero`, `unique`,
  tiled 2D transpose, exact `int64`/bool reductions, arbitrary-dim `softmax`,
  and Philox4x32-10 RNG.
- **Spectral, Linalg, Sparse & Quant**: `muFFT` 1D/2D/ND + backward, `muSOLVER`
  factorizations/solvers, `muSPARSE` CSR SpMM, FP8 (`e4m3fn`/`e5m2`) & INT8.

## Training, Distributed (`mccl`) & Custom Extensions

- `tensorplay_musa.amp` (`autocast`, `GradScaler`), graph-capturable 128-bit
  vectorized `_fused_adam_`/`_fused_adamw_`/`_fused_sgd_` and `_foreach_*`.
- `dist.init_process_group("mccl")` registered via
  `tensorplay.distributed.backends`, using a dedicated high-priority comm stream
  and pooled events (`stream_wait_event`, zero device-wide syncs) with
  unconditional `mcclBfloat16` support on `mp_22`+.
- `tensorplay_musa.library` (`@custom_op`, `@register_kernel`, `@musa_op`),
  `tensorplay_musa.utils.cpp_extension` (`MUSAExtension`, `BuildExtension`,
  `load`, `load_inline`), and `load_custom_ops()` (for dynamic `MATE`/`MUTLASS`
  or user op plugins).
