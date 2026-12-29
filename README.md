<p align="center">
  <img src="docs/musa.png" alt="MUSA" width="120">
</p>

<h1 align="center">tensorplay-musa</h1>

<p align="center">
  Next-generation Moore Threads <b>MUSA</b> backend for
  <a href="https://github.com/bluemoon-o2/TensorPlay">TensorPlay</a> — pure
  <code>PrivateUse1</code> / StableABI v1.0 accelerator support for
  <b>MTT S4000 (<code>mp_22</code>)</b> and <b>MTT S5000 / PH1 (<code>mp_31</code>+)</b>
  in the <a href="https://www.tensorplay.cn/">TensorPlay Mega</a> ecosystem.<br>
  <sub>Travel light. Reach the frontier.</sub>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python"></a>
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

```python
import tensorplay as tp
import tensorplay_musa

x = tp.randn(64, 64, device="musa", dtype=tp.bfloat16)
y = (x @ x.t()).relu().sum()
print(y.item())
```

## Architecture Highlights

`tensorplay-musa` is engineered from scratch around TensorPlay's **StableABI v1.0**
with zero core patches, deterministic token-aware staging, and zero runtime
monkey-patching:

| Dimension | Next-Gen `tensorplay-musa` Design |
| :--- | :--- |
| **Runtime & Dispatch** | Thin StableABI v1.0 C++ plugin (zero core patches), wired `pinned_allocator`/`record_stream`, `RTLD_GLOBAL` raw allocator ABI (`tp_musa_raw_alloc`/`delete`), and built-in **host-fallback auditor** (`count_host_fallbacks`, `forbid_host_fallbacks`) |
| **Build & Dev Velocity ("磨刀")** | CMake + Ninja + `ccache` (host & `mcc` with content-hash fallback) + fast linker (`mold`/`lld`/`gold`) + Clang lazy PCH + split TUs + arch pruning (`TP_MUSA_ARCH_LIST`) + `--offload-compress` + deterministic content-hash `musify` + zero-frozen-depfile auditing |
| **Arch-Aware Kernels (`mp_22` vs `mp_31`)** | First-class runtime & compile-time arch traits: `mp_22` (S4000, `warp_size=128`) vs `mp_31`/`mp_32` (S5000/PH1, `warp_size=32`, TME, SQMMA, native FP8) + 64-bit indexing guards (`>2^31` safe) + dynamic `load_custom_ops` plugin path |
| **Compiler & Graphs** | Unified two-stage `backend="musa"`: Stage-1 native `.mu` pointwise chain fusion (`pointwise_fusion.py`) + GEMM-residual `addmm` fusion + **Stax Gen-3** (`MusaTileProvider`, arch-aware `mp_22`/`mp_31` analytical tile selector, lazy Triton-MUSA/TileLang-MUSA, zero eager `triton` imports) + Stage-2 **multi-shape `MUSAGraph` cache** with shared private `MemPool` (`tp.accelerator.Graph()`) |
| **Layer 0 Mega & Serve (`mega_ops.py`)** | Automatically registers all **13 canonical `tensorplay.ops.mega` primitives** (`paged_attention`, `varlen_flash_attn`, `rms_norm`, `fused_rope`, `swiglu`, `grouped_mm`, `w4a16_mm`, `fp8_mm`, `fused_ce`, `fused_adamw`, `deform_conv2d`, `pinned_host_alloc`, `dequantize_nf4` — backed by **526 native ops / 116 `.mu` kernels**), `MUSAGraph` into `tp.accelerator.Graph()`, MUSA VMM probe into `tensorplay.nn.cache`, `MusaTileProvider` lazily into Stax, and `"musa"` into `tensorplay.serve` (`GraphRuntime`, `GraphEnsemble`, `GpuVisionPreprocessor`) |
| **Memory & Distributed** | CachingAllocator + MUSA VMM `expandable_segments` + refcounted graph `MemPool` + direct MTLink P2P + dedicated high-priority stream & pooled-event async `MCCL` |
| **Mega Ecosystem** | Seamless `tp.ops.mega` / `tp.accelerator` / `tp.serve` integration across `MegaInfer`, `megaTrain`, and `megaRL` with zero vendor branches in Layer 1 |

## Supported Hardware Architectures

Legacy `mp_10` / desktop S80 workarounds have been intentionally retired so the
runtime and kernels optimize cleanly for datacenter MUSA architectures:

| GPU Family | Arch Code | `warp_size` | BF16 / TF32 | Native FP8 (`e4m3`/`e5m2`) | TME / SQMMA | VMM `expandable_segments` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MTT S4000** | `mp_22` (`22`) | `128` | Yes | Software / emulated | No | Yes |
| **MTT S5000 (PH1)** | `mp_31` (`31`) | `32` | Yes | **Native** (fp32 acc) | **Yes** | Yes |
| **MTT PH1S** | `mp_32` (`32`) | `32` | Yes | **Native** (fp32 acc) | **Yes** | Yes |

Query live hardware capabilities at runtime via `tp.musa.get_arch_capabilities(0)` or
`tp.musa.get_device_capability(0)`.

## Build Acceleration ("磨刀") & Installation

### Requirements

- TensorPlay (`>= 1.5.0a0`), MUSA SDK (`>= 5.2`, under `MUSA_HOME`, default
  `/usr/local/musa`), `mcc`, CMake `>= 3.23`, Ninja, and a C++20 compiler
  (`g++` or `clang++`).
- Optional build accelerators: `ccache` and a fast linker (`mold` > `lld` >
  `gold`).

### Fast CMake Presets

```bash
# 1. Peak-performance single-arch builds (-O3 -DNDEBUG on both host C++ and .mu, auto-loaded first)
cmake --preset musa-perf-mp31 && cmake --build --preset musa-perf-mp31   # MTT S5000 (mp_31)
cmake --preset musa-perf-mp22 && cmake --build --preset musa-perf-mp22   # MTT S4000 (mp_22)

# 2. Fast dev incremental builds (host -O1, device .mu -O3, ccache + mcc_obj + mold)
cmake --preset musa-dev-mp31 && cmake --build --preset musa-dev-mp31     # MTT S5000
cmake --preset musa-dev-mp22 && cmake --build --preset musa-dev-mp22     # MTT S4000

# 3. Multi-arch release fatbin (mp_22;mp_31 + --offload-compress when supported)
cmake --preset musa-release && cmake --build --preset musa-release
```

Measured build acceleration on MUSA SDK 5.2.0 (`ccache` 32/32 + `mcc_obj` 14/14 + `mold`):
warm no-op **`0.294s`**, 3-`.cpp` incremental **`6.99s`**, warm-cache clean rebuild **`4.386s`** (**`135.7×`** vs cold), **`0 frozen`** depfiles across 46 objects.

### Python Editable / Wheel Install

```bash
# Editable install (fast scikit-build-core redirect; honors MAX_JOBS)
pip install --no-build-isolation -e .

# Build wheel
pip wheel --no-build-isolation --no-deps .
```

### Build & Porting Tooling (`tools/`)

- `tools/musify/musify.py` + `cmake/MusifyStage.cmake`: deterministic, token-aware
  CUDA-to-MUSA incremental stager (`--incremental`, `--check-determinism`) that
  preserves mtimes of unchanged files so Ninja/`ccache` stay 100% hot, with
  native-first override in `tensorplay_musa/kernels/`.
- `tools/check_depfiles.py`: audits Ninja depfiles to ensure **0 frozen objects**.
- `tools/check_symbol_contract.py`: verifies every C `extern "C"` export in
  `csrc/` matches Python `ctypes` bindings and `MusaKernels.h` `.mu` launchers.
- `tools/bench_build.py`: 6-point build timer (cold, warm no-op, 1-file edit,
  ccache hit rate).
- `tools/musa_env.sh` & `tools/musa_sync.sh`: standardized `CCACHE_*`/`MAX_JOBS`
  environment and mtime-preserving SSH rsync for remote MTT servers.

## Quick Start: Compiler, Graphs, Auditing & Distributed

### Two-Stage Hybrid Compiler (`backend="musa"`)

`tp.compile(fn, backend="musa")` pairs **Stage 1: Stax Gen-3** (lazy
FlagTree/Triton-MUSA `mtgpu` + optional TileLang-MUSA, zero eager `triton`
imports) with **Stage 2: Multi-Shape `MUSAGraph` Cache** sharing a
private `MemPool`:

```python
def block(x, w1, w2):
    return (tp.nn.functional.silu(x @ w1) @ w2) + x

compiled = tp.compile(block, backend="musa", mode="reduce-overhead")
out = compiled(x, w1, w2)
```

| Mode | Stage 1 (Stax Gen-3) | Stage 2 (`MUSAGraph`) | Use Case |
| :--- | :---: | :---: | :--- |
| `"default"` | On | On | Balanced fusion + multi-shape graph capture |
| `"reduce-overhead"` | On | On | Lowest steady-state replay latency |
| `"max-autotune"` | On + autotune | On | Peak kernel throughput |
| `"max-autotune-no-musagraph"` | On + autotune | Off | Dynamic control flow without graph capture |
| `"eager-graph"` | Off (native MUSA ops) | On | Zero-Triton fast path with graph replay |

### Native `MUSAGraph` & `tp.accelerator.Graph`

```python
g = tp.musa.MUSAGraph()          # also exposed as tp.musa.Graph / tp.accelerator.Graph()
s = tp.musa.Stream()
with tp.musa.graph(g, stream=s):
    static_y = (static_x @ w).silu()

static_x.copy_(new_x)
g.replay()
tp.musa.synchronize()
```

### Zero-Host-Fallback Auditing & Precision Controls

```python
# Audit or strictly forbid unexpected CPU fallbacks
with tensorplay_musa.count_host_fallbacks() as fb:
    y = model(x)
assert sum(fb.values()) == 0

with tensorplay_musa.forbid_host_fallbacks():  # or TP_MUSA_FORBID_HOST_FALLBACK=1
    y = model(x)

# Precision & SDPA backend toggles (wired directly to C++ muBLAS / muDNN)
tp.backends.musa.matmul.allow_tf32 = True
tp.backends.musa.mudnn.allow_tf32 = True
tp.backends.musa.enable_flash_sdp(True)
```

### Async Distributed (`mccl`)

```python
import tensorplay.distributed as dist

dist.init_process_group("mccl")
work = dist.all_reduce(grad, async_op=True)
# ... overlapped compute on default stream ...
work.wait()  # stream_wait_event only — zero device-wide sync
```

## Verification & Hardware Acceptance

1. **Static & Contract Gate (no GPU required, `<2s`)**:
   ```bash
   ruff check .
   python tools/check_symbol_contract.py
   pytest tests/offline
   ```
   Verifies lint, C `extern "C"` ↔ Python `ctypes` ↔ `.mu` kernel contract
   consistency, `musify` determinism & token safety, Layer 0 `mega_ops` /
   `MUSAGraph` / VMM / `GraphRuntime` registrations, packaging/entry points,
   compiler settings/skip analysis, and zero eager `triton` imports.
2. **Hardware Build & Acceptance Gate (MUSA SDK + MTT S4000 / S5000)**:
   - Real `mcc` compilation (`cmake --preset musa-dev-mp31` / `musa-dev-mp22` /
     `musa-release`, `mcc -dlink`, `--offload-compress`,
     `python tools/check_depfiles.py build/<preset>` = 0 frozen objects,
     `python tools/bench_build.py`).
   - Full numerical & runtime suite: `pytest -m musa_hw tests/hardware`.
   - Real multi-stream overlap, VMM physical page granularity, `MUSAGraph`
     capture/replay, MTLink P2P, and multi-rank `MCCL` collectives.
   - Head-to-head benchmark vs `torch_musa`:
     ```bash
     python benchmarks/bench_musa_vs_torch_musa.py --iters 30 --md results.md --json results.json
     ```

## Measured Silicon Performance (MTT S4000 `mp_22`, MUSA SDK 5.2.0)

Verified on physical **Moore Threads MTT S4000 (`mp_22`, 48 GiB VRAM, MUSA SDK 5.2.0, `musa-perf-mp22` `-O3 -DNDEBUG`)**:
- **Hardware suite (`tests/hardware/`)**: **462/462 passed** (0 failures, 0 skipped).
- **Layer 0 `bench_mega_ops_bringup.py --device musa --dtype bf16 --seal-lock`**: **9/9 passed**, **`0` host fallbacks**, `geo_mean_ms = 0.319 ms`, sealed `evidence.lock.json` verified (`digest = f174e08bd430c711574e3927030817dfcf020cdddd245c63bf83dfc1c6481c43`).
- **Head-to-head `bench_musa_vs_torch_musa.py` vs `torch_musa 2.11.0.post1+b431668`**: **35/35 paired workloads, 0 errors, `0` host fallbacks, `1.015×` geomean speedup**:

| Category | Workload | `torch_musa` (ms) | `tensorplay-musa` (ms) | Speedup |
| :--- | :--- | ---: | ---: | ---: |
| Eager Dispatch | `1000x add 16x16 fp32 (ms/1000)` | 9.6921 | **6.8795** | **1.41×** |
| LLM Kernels | `rope B2 H32 S2048 D128 bf16` | 0.6045 | **0.1222** | **4.95×** |
| LLM Kernels | `swiglu 4096x11008 bf16` | 1.0542 | **0.4004** | **2.63×** |
| Compiler | `compile chain50 256x256 bf16` | 0.1442 | **0.0349** | **4.13×** |
| Compiler | `compile mlp block 256x1024 bf16` | 0.2282 | **0.1193** | **1.91×** |
| Elementwise | `add` / `relu` / `gelu` `4096^2 bf16` | 0.1536 / 0.1068 / 0.1203 | **0.1550 / 0.1082 / 0.1211** | **0.99×** |
| FlashAttention | `sdpa gqa fwd B4 Hq32 Hkv8 S1024 bf16` | 0.9972 | **0.9931** | **1.00×** |
| FlashAttention | `sdpa fwd+bwd B4 H32 S1024 D128 bf16` | 4.1642 | **4.1656** | **1.00×** |
| Matmul | `mm 4096x4096 bf16` / `fp32 (strict)` | 1.8687 / 9.1505 | **1.8851 / 9.1490** | **0.99× / 1.00×** |
| Memory | `h2d pinned 64MiB` | 1.2246 | **1.2238** | **1.00×** |

## Known Upstream `tensorplay-main` Integration Notes

The following minor items live in `tensorplay-main` (tracked separately from this
out-of-tree backend) and are handled cleanly by `tensorplay-musa` today:

1. **Optimizer foreach/capturable allowlist**: `tensorplay-main` currently
   hardcodes `["cuda"]` in `tensorplay/utils/_foreach_utils.py` and
   `tensorplay/optim/optimizer.py`; `tensorplay-musa` applies a lightweight
   opt-in registration patch on load until upstream exposes a generic hook.
2. **Stax static `mthreads-s4000` target entry**: `tensorplay-main`'s static
   `target_registry.py` maps S4000 to `mp_31`; `tensorplay_musa.compiler.stax_musa`
   overrides it with live `TargetSpec` resolution (`mp_22` `warp_size=128` vs
   `mp_31`/`mp_32` `warp_size=32` + TME/SQMMA).
3. **Activation checkpointing autocast**: `tensorplay/utils/checkpoint.py`
   currently checks `"privateuse1"` instead of the renamed `"musa"` device name.
4. **MUPTI activity hooks**: `TP_DeviceTimerVTable` is StableABI v1.0, while
   kernel-level `DeviceActivityHooks` still uses the C++ `p10/include/Profiler.h`
   hook until promoted to StableABI.

## License

[Apache License 2.0](LICENSE). Moore Threads and MUSA are trademarks of Moore
Threads Technology Co., Ltd.; this project is neither affiliated with nor
endorsed by Moore Threads.
