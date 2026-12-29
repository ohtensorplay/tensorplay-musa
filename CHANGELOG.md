# Changelog

All notable changes to `tensorplay-musa` are documented in this file.

## Unreleased (Next-Gen Zero-Baggage Overhaul)

### Architecture & Runtime (Pure StableABI v1.0)
- Migrated fully to TensorPlay **StableABI v1.0**: removed dead pre-StableABI
  `#else PrivateUse1HooksInterface` / `CpuFallback.h` branches, wired
  `pinned_allocator` and `record_stream` in `MusaHooks.cpp`, and migrated
  `MusaProfiler.cpp` to `tp_stable_register_privateuse1_timer_hooks`.
- Exported `RTLD_GLOBAL` raw allocator C ABI (`tp_musa_raw_alloc`,
  `tp_musa_raw_delete`, `tp_musa_flush_launches`) for zero-`torch` Triton/custom
  kernel workspace allocation inside TensorPlay's caching allocator and graph
  `MemPool`.
- Fixed `tensorplay 1.5.0a0` `KernelSignatures.h` drift (`l1_loss_backward`,
  `kl_div`, `kl_div_backward`), `strided_copy` arbitrary-rank stack OOB,
  `native_float()` index/`float64` handling, async P2P copies without forced
  host sync/bounce, and wired `tp.backends.musa.{matmul,mudnn}.allow_tf32` and
  SDP toggles directly into C++ `MusaBlas`/`Mudnn`/`LlmKernels`.
- Added built-in **host-fallback auditor** (`count_host_fallbacks`,
  `forbid_host_fallbacks`, `TP_MUSA_FORBID_HOST_FALLBACK=1`).
- Added first-class runtime & compile-time arch capability traits
  (`tp.musa.get_arch_capabilities`) distinguishing **MTT S4000 (`mp_22`, `warp_size=128`)**
  from **MTT S5000 / PH1 (`mp_31`/`mp_32`, `warp_size=32`, TME, SQMMA, native FP8)**
  and retired legacy `mp_10` / desktop S80 workarounds.

### Compiler & Graphs (`tensorplay_musa.compiler`)
- Replaced legacy bespoke compiler/subprocess shims with a clean two-stage
  **`backend="musa"`** hybrid compiler:
  - Stage 1: native `.mu` 128-bit pointwise chain fusion (`compiler/pointwise_fusion.py`),
    GEMM-residual `addmm` epilogue fusion (`fuse_gemm_residual`), and Stax Gen-3
    with lazy Triton-MUSA (`mtgpu`) / optional TileLang-MUSA lowering (**zero
    eager `triton` imports**).
  - Stage 2: zero-allocation multi-shape `MUSAGraph` capture/replay with shared
    private `MemPool`, zero-copy static weight binding, and drift promotion.
- Registered live `TargetSpec`, `MusaInterface` (`raw_stream`/`cuda_stream`),
  pluggable `MusaTileProvider` (with `mp_22` vs `mp_31` FP8 gating and
  analytical prefill/batched-decode tile selection via
  `select_musa_analytical_tile_config`), and exposed `tp.musa.Graph = MUSAGraph`
  for `tp.accelerator.Graph()` integration.

### Native MUSA Kernels & Physical MTT S4000 Performance (526 Ops, 116 `.mu` Kernels)
- Added 128-bit `Pack<T, 4/8>` vectorized contiguous binary, row/col broadcast,
  dedicated zero-spill unary (`relu`/`gelu`/`silu`), 2D-grid SwiGLU (`2.63×`),
  zero-division 2D-grid RoPE (`4.95×`), single-pack `rms_norm`/`layer_norm`,
  Split-KV GQA-grouped FlashDecoding (`tp_musa_gqa_decode_attn`), GQA `muDNN`
  FlashAttention + `(out, lse)` backward cache, zero-division 4D/N-D
  inner-contiguous `copy_strided`, thread-local `DeviceGuard` device cache +
  stream-bound BLAS/muDNN handles (`1.41×` eager dispatch), and native GPU
  `zeros`, `ones`, `arange`, `index.Tensor`, `fused_rope`, `_fused_rope_neox`
  (fwd/bwd), `silu_mul_backward`, and `silu_and_mul_backward`.
- Wired all 13 `tensorplay.ops.mega` primitives, `MUSAGraph`, VMM probe,
  `MusaTileProvider`, and `tensorplay.serve` (`GraphRuntime`, `GraphEnsemble`,
  `GpuVisionPreprocessor`) via `tensorplay_musa.mega_ops`.
- Verified on physical **MTT S4000 (`mp_22`, MUSA SDK 5.2.0, `musa-perf-mp22`)**:
  **462/462 `tests/hardware/` PASS**, **`0` host fallbacks** with sealed
  `evidence.lock.json` (`f174e08bd430c711574e3927030817dfcf020cdddd245c63bf83dfc1c6481c43`),
  and **`1.015×` overall geomean speedup** across 35 paired workloads vs
  `torch_musa 2.11.0.post1+b431668` (`rope 4.95×`, `compile chain50 4.13×`,
  `swiglu 2.63×`, `compile mlp 1.91×`, `eager dispatch 1.41×`).

### Build Acceleration ("磨刀") & Testing
- Replaced global-hash full-rebuild `_build.py` with **CMake + Ninja +
  `scikit-build-core`**, `CMakePresets.json` (`musa-perf-mp31`, `musa-perf-mp22`,
  `musa-dev-mp31`, `musa-dev-mp31-clang`, `musa-dev-mp22`, `musa-release`),
  `ccache` (host) + `musa_obj_cache.sh` (`mcc`), fast linkers (`mold` > `lld` >
  `gold`), Clang lazy PCH, memory-aware Ninja `JOB_POOLS`, split straggler
  C++/`.mu` TUs, and `--offload-compress` — measured **`0.294s`** warm no-op,
  **`6.99s`** 3-`.cpp` incremental, and **`4.386s` (`135.7×`)** warm-cache clean
  rebuild with **`0 frozen`** depfiles across 46 objects.
- Added deterministic content-hash incremental CUDA-to-MUSA stager
  (`tools/musify/` + `cmake/MusifyStage.cmake`), `tools/check_depfiles.py`,
  `tools/check_symbol_contract.py`, and `tools/bench_build.py`.
- Reorganized tests into `tests/offline/` (21 fast static/contract/musify/
  Layer 0 tests) and `tests/hardware/` (462 `@pytest.mark.musa_hw` tests), plus
  `benchmarks/bench_mega_ops_bringup.py` and `benchmarks/bench_musa_vs_torch_musa.py`.

## v0.2.0

- Initial out-of-tree MUSA backend with `CachingAllocator`, VMM
  `expandable_segments`, `MUSAGraph`, `muBLASLt`/`muDNN`/`muFFT`/`muSOLVER`/
  `muSPARSE`/`MCCL` kernels, and `tensorplay_musa.library`.
