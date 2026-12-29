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
- Replaced 7,119 LOC of legacy bespoke compiler/subprocess hacks
  (`compile.py`, `_stax_codegen.py`, `_stax_autotune.py`, `_triton_bridge.py`,
  `_stax_musa.py`) and `migrate.py` with a clean two-stage **`backend="musa"`**
  hybrid compiler:
  - Stage 1: Stax Gen-3 fusion with lazy FlagTree/Triton-MUSA (`mtgpu`) and
    optional TileLang-MUSA lowering (**zero eager `torch`/`triton` imports**).
  - Stage 2: Multi-shape `MUSAGraph` capture/replay with shared private
    `MemPool`, zero-copy static weight binding, and drift promotion.
- Registered live `TargetSpec` and `MusaInterface` (`raw_stream`/`cuda_stream`)
  and exposed `tp.musa.Graph = MUSAGraph` for `tp.accelerator.Graph()` parity.

### Build Acceleration ("磨刀") & Testing
- Replaced broken global-hash full-rebuild `_build.py` with **CMake + Ninja +
  `scikit-build-core`**, `CMakePresets.json` (`musa-dev-mp31`, `musa-dev-mp22`,
  `musa-release`), `ccache` (host & `mcc`), fast linkers (`mold` > `lld` >
  `gold`), Clang lazy PCH, memory-aware Ninja `JOB_POOLS`, split straggler
  C++/`.mu` TUs, and `--offload-compress`.
- Added deterministic content-hash incremental CUDA-to-MUSA stager
  (`tools/musify/` + `cmake/MusifyStage.cmake`), `tools/check_depfiles.py`,
  `tools/check_symbol_contract.py`, and `tools/bench_build.py`.
- Reorganized tests into `tests/offline/` (fast static/contract/musify/compiler
  hygiene) and `tests/hardware/` (`@pytest.mark.musa_hw`).
- Added head-to-head paired benchmark `benchmarks/bench_musa_vs_torch_musa.py`.

## v0.2.0

- Initial out-of-tree MUSA backend with `CachingAllocator`, VMM
  `expandable_segments`, `MUSAGraph`, `muBLASLt`/`muDNN`/`muFFT`/`muSOLVER`/
  `muSPARSE`/`MCCL` kernels, and `tensorplay_musa.library`.
