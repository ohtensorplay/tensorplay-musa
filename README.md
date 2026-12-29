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

## Why Next-Gen `tensorplay-musa` (Surpassing `torch_musa`)

`tensorplay-musa` is engineered from scratch around TensorPlay's **StableABI v1.0**
without PyTorch core patches (`torch_patches/`), without destructive regex ATen
porting (`cuda_porting.py`), and without `torchada`-style runtime monkey-patching:

| Dimension | `torch_musa` Bottleneck | Next-Gen `tensorplay-musa` Advantage |
| :--- | :--- | :--- |
| **Runtime & Dispatch** | Heavy PyTorch `PrivateUse1` + `torch_patches` + `torchada` glue; silent CPU fallbacks | Thin StableABI v1.0 C++ plugin (zero core patches), wired `pinned_allocator`/`record_stream`, `RTLD_GLOBAL` raw allocator ABI (`tp_musa_raw_alloc`/`delete`), and built-in **host-fallback auditor** (`count_host_fallbacks`, `forbid_host_fallbacks`) |
| **Build & Dev Velocity ("磨刀")** | Monolithic PyTorch + ATen + `mutlass` rebuilds; fragile regex porting | CMake + Ninja + `ccache` (host & `mcc` with content-hash fallback) + fast linker (`mold`/`lld`/`gold`) + Clang lazy PCH + split TUs + arch pruning (`TP_MUSA_ARCH_LIST`) + `--offload-compress` + deterministic content-hash `musify` + zero-frozen-depfile auditing |
| **Arch-Aware Kernels (`mp_22` vs `mp_31`)** | Fragmented across `torch_musa` + `mate` + `mutlass`; `warpSize` & FP8 fallback pitfalls | First-class runtime & compile-time arch traits: `mp_22` (S4000, `warp_size=128`) vs `mp_31`/`mp_32` (S5000/PH1, `warp_size=32`, TME, SQMMA, native FP8) + 64-bit indexing guards (`>2^31` safe) + dynamic `load_custom_ops` plugin path |
| **Compiler & Graphs** | Slow TorchDynamo/Inductor cold starts, regalloc crashes, graph-tree reset leaks | Unified two-stage `backend="musa"`: **Stax Gen-3** (lazy FlagTree/Triton-MUSA `mtgpu` + optional TileLang-MUSA, zero eager `torch`/`triton` imports) + **multi-shape `MUSAGraph` cache** with shared private `MemPool` (`tp.accelerator.Graph()`) |
| **Memory & Distributed** | Dynamic-shape fragmentation, VMM/IPC quirks, blocking comm syncs | CachingAllocator + MUSA VMM `expandable_segments` + refcounted graph `MemPool` + direct MTLink P2P + dedicated high-priority stream & pooled-event async `MCCL` |
| **Mega Ecosystem** | Requires `torchada` shims and forked `MT-MegatronLM`/`vllm_musa` | Native `MUSAProvider` (`megaInfer`) and unified `tp.accelerator` / `tp.musa` parity for `megaTrain`, `megaInfer`, and `megaRL` |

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
# 1. Real MUSA hardware fast incremental dev builds (single arch, -O1, ccache + fast linker)
cmake --preset musa-dev-mp31 && cmake --build --preset musa-dev-mp31   # MTT S5000 (mp_31)
cmake --preset musa-dev-mp22 && cmake --build --preset musa-dev-mp22   # MTT S4000 (mp_22)

# 2. Multi-arch compressed release fatbin (mp_22;mp_31 + --offload-compress + unity build)
cmake --preset musa-release && cmake --build --preset musa-release
```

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
FlagTree/Triton-MUSA `mtgpu` + optional TileLang-MUSA, zero eager `torch`/
`triton` imports) with **Stage 2: Multi-Shape `MUSAGraph` Cache** sharing a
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
   parity, `musify` determinism & token safety, packaging/entry points, compiler
   settings/skip analysis, and zero eager `torch`/`triton` imports.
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
