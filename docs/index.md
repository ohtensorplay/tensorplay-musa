# tensorplay-musa

Next-generation Moore Threads **MUSA** backend for TensorPlay — a pure
`PrivateUse1` / **StableABI v1.0** out-of-tree accelerator plugin engineered
for **MTT S4000 (`mp_22`)** and **MTT S5000 / PH1 (`mp_31`+)** with zero
legacy baggage.

This manual is also published at <https://www.tensorplay.cn/docs/backends/musa/>.

```python
import tensorplay as tp
import tensorplay_musa

x = tp.randn(64, 64, device="musa", dtype=tp.bfloat16)
y = (x @ x.t()).relu().sum()
print(y.item())
```

## Key Pillars

- **Pure StableABI v1.0 runtime**: zero core patches, zero runtime
  monkey-patching, wired `pinned_allocator` & `record_stream`, `RTLD_GLOBAL`
  raw allocator ABI, and built-in **zero-host-fallback auditing**
  (`count_host_fallbacks`, `forbid_host_fallbacks`).
- **Layer 0 ecosystem registration (`tensorplay_musa.mega_ops`)**: binds all
  13 canonical `tensorplay.ops.mega` primitives (backed by 526 registered ops /
  116 `.mu` kernels across `muDNN`, `muBLASLt`, and native MUSA C++),
  `MUSAGraph` (`tp.accelerator.Graph`), MUSA VMM probe (`tensorplay.nn.cache`),
  lazy `MusaTileProvider`, and `tensorplay.serve` (`GraphRuntime`,
  `GraphEnsemble`, `GpuVisionPreprocessor`) `"musa"` auto-backend.
- **Arch-aware datacenter kernels**: explicit `mp_22` (`warp_size=128`) vs
  `mp_31`/`mp_32` (`warp_size=32`, TME, SQMMA, native FP8) dispatch across
  `muBLASLt`, `muDNN`, `muFFT`, `muSOLVER`, `muSPARSE`, and native `.mu` kernels.
- **Two-stage hybrid compiler (`backend="musa"`)**: Stage-1 native `.mu`
  pointwise fusion (`compiler/pointwise_fusion.py`) + GEMM-residual `addmm`
  fusion + Stax Gen-3 (`MusaTileProvider` + lazy Triton-MUSA/TileLang-MUSA, zero
  eager `triton` imports) paired with a multi-shape `MUSAGraph` cache sharing a
  private `MemPool`.
- **CMake + Ninja + `ccache` + `mcc_obj` Build Acceleration ("磨刀")**: fast
  split-TU incremental builds (`musa-perf-mp22`/`mp31`, `musa-dev-mp22`/`mp31`,
  `musa-release` — measured `0.294s` warm no-op and `4.386s` / `135.7×`
  warm-cache rebuild on MTT S4000), deterministic content-hash `musify` staging,
  zero-frozen-depfile auditing, and fast static/contract CI checks.

## Where to Go Next

- [Installation & Build](installation.md) — CMake presets, build acceleration,
  and MUSA SDK setup
- [Capabilities](capabilities.md) — runtime, memory/VMM, compiler, kernels,
  distributed MCCL, and custom extensions
- [Architecture & Benchmarks](architecture.md) — structural design,
  verification tiers, and hardware acceptance gate

Source, issues, and releases live at
[ohtensorplay/tensorplay-musa](https://github.com/ohtensorplay/tensorplay-musa).
