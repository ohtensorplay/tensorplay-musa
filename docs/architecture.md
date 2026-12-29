# Architecture, Benchmarks & Hardware Gate

## Surpassing `torch_musa`: Structural Design

`tensorplay-musa` eliminates the structural bottlenecks inherent in PyTorch's
out-of-tree `torch_musa` stack:

1. **Zero Core Patching**: `torch_musa` carries `torch_patches/` against
   upstream PyTorch sources and requires lock-step wheel builds. `tensorplay-musa`
   targets TensorPlay's **StableABI v1.0** (`tensorplay/stable/c_api.h`) directly.
2. **Deterministic `musify` vs Regex Porting**: Instead of rewriting ATen CUDA
   trees with brittle regex maps (`cuda_porting.py`), `tools/musify/` performs
   token-aware, content-hash-staged translation with native-first overrides in
   `tensorplay_musa/kernels/` so unchanged mtimes never invalidate `ccache`.
3. **Zero Silent Fallbacks**: Every unexpected CPU bounce is surfaced via
   `count_host_fallbacks()` / `forbid_host_fallbacks()`, and 64-bit indexing
   guards eliminate `muDNN`/32-bit launch limits (`>2^31` elements).
4. **Unified Hybrid Compiler**: Replaces 7k+ LOC of legacy bespoke codegen and
   subprocess Triton bridges with TensorPlay's Stax Gen-3 + multi-shape
   `MUSAGraph` runtime (`backend="musa"`), with zero eager `torch`/`triton`
   imports on startup.
5. **Build Velocity ("磨刀")**: Split C++/`.mu` translation units, Ninja +
   `ccache` (host & `mcc`), fast linkers, Clang lazy PCH, single-arch dev
   presets, `--offload-compress`, and automated depfile/symbol-contract audits.

## Head-to-Head Benchmark Suite

Run the isolated-subprocess comparison against `torch_musa` on MTT S4000
(`mp_22`) or MTT S5000 (`mp_31`):

```bash
# List all workloads (works offline)
python benchmarks/bench_musa_vs_torch_musa.py --list

# Run full paired benchmark and emit Markdown + JSON reports
python benchmarks/bench_musa_vs_torch_musa.py --iters 30 \
    --md bench_results.md --json bench_results.json

# Filter to specific categories
python benchmarks/bench_musa_vs_torch_musa.py -k "FlashAttention" --iters 20
```

Workloads covered: Eager dispatch latency (1000× `16×16` add), 4096² elementwise,
GEMM/BMM/3D linear/FP8 `_scaled_mm`, RMSNorm/LayerNorm/RoPE/SwiGLU, FlashAttention
(fwd, fwd+bwd, GQA, decode), `_fused_adamw_`, MegaTrain transformer step,
MegaInfer decode step, `MUSAGraph` replay, `backend="musa"` vs `torch.compile`
(steady-state + cold compile wall time), H2D/D2D/P2P, 2-GPU MCCL AllReduce, and
per-workload host fallback counts.

## Verification & Hardware Gate

| Gate | Environment | What It Proves |
| :--- | :--- | :--- |
| **Static & Contract** | Any CPU host (`<2s`) | `ruff`, `check_symbol_contract.py` (C ↔ Python ↔ `.mu` parity), `musify` determinism & token safety, entry points, compiler settings/registration, zero eager `torch`/`triton` imports |
| **Hardware Acceptance** | Real MUSA SDK + MTT S4000 / S5000 | `mcc` ISA lowering (`mp_22` warp=128 & `mp_31` warp=32/TME/SQMMA), `mcc -dlink`, `--offload-compress`, 0 frozen depfiles, `bench_build.py`, vendor lib ABI & FP64 ULP accuracy (`pytest -m musa_hw`), real async streams/VMM/`MUSAGraph`/MTLink P2P/multi-rank MCCL, and `bench_musa_vs_torch_musa.py` |
