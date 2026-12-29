# Architecture, Benchmarks & Hardware Gate

## Structural Design

`tensorplay-musa` is designed as a clean out-of-tree StableABI v1.0 plugin:

1. **Zero Core Patching**: `tensorplay-musa` targets TensorPlay's
   **StableABI v1.0** (`tensorplay/stable/c_api.h`) directly without patching
   core sources or lock-step monolithic wheel builds.
2. **Deterministic `musify` Staging**: `tools/musify/` performs token-aware,
   content-hash-staged CUDA-to-MUSA translation with native-first overrides in
   `tensorplay_musa/kernels/` so unchanged mtimes never invalidate `ccache`.
3. **Zero Silent Fallbacks**: Every unexpected CPU bounce is surfaced via
   `count_host_fallbacks()` / `forbid_host_fallbacks()`, and 64-bit indexing
   guards eliminate `muDNN`/32-bit launch limits (`>2^31` elements).
4. **Unified Hybrid Compiler & Layer 0 Registration**: Pairs Stage-1 native
   `.mu` pointwise fusion (`compiler/pointwise_fusion.py`) + GEMM-residual
   `addmm` fusion + Stax Gen-3 (pluggable `MusaTileProvider` + arch-aware
   `mp_22`/`mp_31` analytical tile selector for prefill & batched decode) +
   Stage-2 multi-shape `MUSAGraph` runtime (`backend="musa"`, zero eager
   `triton` imports on startup) with `tensorplay_musa.mega_ops` registering all
   13 `tensorplay.ops.mega` primitives (526 registered ops / 116 `.mu` kernels),
   `MUSAGraph` (`tp.accelerator.Graph`), MUSA VMM probe (`tensorplay.nn.cache`),
   and `tensorplay.serve` (`GraphRuntime`, `GraphEnsemble`,
   `GpuVisionPreprocessor`) `"musa"` auto-backend.
5. **Build Velocity ("磨刀")**: Split C++/`.mu` translation units, Ninja +
   `ccache` (host) + content-hash `musa_obj_cache.sh` (`mcc`), `mold`/`lld`/
   `gold` fast linkers, Clang lazy PCH, single-arch presets (`musa-perf-mp22`/
   `mp31`, `musa-dev-mp22`/`mp31`), `--offload-compress`, and automated
   depfile/symbol-contract audits (verified `0.294s` warm no-op, `4.386s` /
   `135.7×` warm-cache clean rebuild, `6.99s` 3-`.cpp` incremental, `0 frozen`
   depfiles).

## Benchmark Suite

Run the isolated-subprocess benchmark suite on MTT S4000 (`mp_22`) or MTT S5000
(`mp_31`):

```bash
# List all workloads (works offline)
python benchmarks/bench_musa_vs_torch_musa.py --list

# Run full benchmark and emit Markdown + JSON reports
python benchmarks/bench_musa_vs_torch_musa.py --iters 30 \
    --md bench_results.md --json bench_results.json

# Filter to specific categories
python benchmarks/bench_musa_vs_torch_musa.py -k "FlashAttention" --iters 20
```

Workloads covered: Eager dispatch latency (1000× `16×16` add), 4096² elementwise,
GEMM/BMM/3D linear/FP8 `_scaled_mm`, RMSNorm/LayerNorm/RoPE/SwiGLU, FlashAttention
(fwd, fwd+bwd, GQA, decode), `_fused_adamw_`, MegaTrain transformer step,
MegaInfer decode step, `MUSAGraph` replay, `backend="musa"` compilation
(steady-state + cold compile wall time), H2D/D2D/P2P, 2-GPU MCCL AllReduce, and
per-workload host fallback counts.

Latest sealed physical **MTT S4000 (`mp_22`, MUSA SDK 5.2.0, `musa-perf-mp22`)**
results: **462/462 `tests/hardware/` PASS**, Layer 0 bring-up **9/9 PASS** with
**`0` host fallbacks** (`geo_mean_ms = 0.319 ms`, sealed `evidence.lock.json`
verified), and **`1.015×` geomean speedup** across 35 paired workloads vs
`torch_musa 2.11.0.post1+b431668` (highlights: `rope` **4.95×**, `compile chain50`
**4.13×**, `swiglu` **2.63×**, `compile mlp` **1.91×**, `eager dispatch` **1.41×**).

## Verification & Hardware Gate

| Gate | Environment | What It Proves |
| :--- | :--- | :--- |
| **Static & Contract** | Any CPU host (`<2s`) | `ruff`, `check_symbol_contract.py` (103 C exports / 88 Python refs / 116 `.mu` device kernels), `musify` determinism & token safety, Layer 0 `mega_ops` / `MusaTileProvider` / `MUSAGraph` / VMM / `GraphRuntime` registrations, entry points, compiler settings/registration, zero eager `triton` imports |
| **Hardware Acceptance** | Real MUSA SDK + MTT S4000 / S5000 | `mcc` ISA lowering (`mp_22` warp=128 & `mp_31` warp=32/TME/SQMMA), `mcc -dlink`, `--offload-compress`, 0 frozen depfiles, `bench_build.py`, vendor lib ABI & FP64 ULP accuracy (`pytest -m musa_hw`), real async streams/VMM/`MUSAGraph`/MTLink P2P/multi-rank MCCL, and benchmark verification |
