# Installation & Build Acceleration

## Requirements

- TensorPlay (`>= 1.5.0a0`), MUSA SDK (`>= 5.2`, under `MUSA_HOME`, default
  `/usr/local/musa`), `mcc`, CMake `>= 3.23`, Ninja, and a C++20 compiler
  (`g++` or `clang++`).
- Recommended build accelerators: `ccache` and a fast linker (`mold` > `lld` >
  `gold`).

## CMake Presets

`CMakePresets.json` configures Ninja, `ccache`, fast linkers (`mold` > `lld` >
`gold`), and target architecture pruning out of the box:

| Preset | Purpose | Archs | Key Flags |
| :--- | :--- | :--- | :--- |
| `musa-perf-mp31` | Peak-perf MTT S5000 build | `mp_31` | Single arch, `-O3 -DNDEBUG` (host + `.mu`), `ccache`/`mcc_obj` |
| `musa-perf-mp22` | Peak-perf MTT S4000 build | `mp_22` | Single arch, `-O3 -DNDEBUG` (host + `.mu`), `ccache`/`mcc_obj` |
| `musa-dev-mp31` | Fast MTT S5000 dev loop | `mp_31` | Single arch, host `-O1` / `.mu` `-O3`, `ccache`/`mcc_obj` |
| `musa-dev-mp31-clang` | Fast MTT S5000 Clang + PCH loop | `mp_31` | `clang++`, lazy PCH, host `-O1` / `.mu` `-O3` |
| `musa-dev-mp22` | Fast MTT S4000 dev loop | `mp_22` | Single arch, host `-O1` / `.mu` `-O3`, `ccache`/`mcc_obj` |
| `musa-release` | Production multi-arch fatbin | `mp_22;mp_31` | `-O3 -DNDEBUG`, `--offload-compress` when supported |

```bash
# Peak-performance single-arch build (auto-loaded ahead of musa-dev-*)
cmake --preset musa-perf-mp22 && cmake --build --preset musa-perf-mp22   # MTT S4000
cmake --preset musa-perf-mp31 && cmake --build --preset musa-perf-mp31   # MTT S5000

# Production multi-arch release build
cmake --preset musa-release && cmake --build --preset musa-release
```

Measured on MUSA SDK 5.2.0 (`mcc 5.2.0` + `g++ 11.4.0` + `mold 1.0.3` + `ccache` + `musa_obj_cache.sh`):
- Warm no-op rebuild: **`0.294s`**
- Warm-cache clean rebuild (`ccache` 32/32 + `mcc_obj` 14/14): **`4.386s`** (**`135.7×`** faster than cold)
- 3-`.cpp` incremental + `mold` relink: **`6.99s`**
- `tools/check_depfiles.py`: **`0 frozen (0-dep), 46 learned, 0 stale`**

## Python Installation

```bash
pip install tensorplay
pip install --no-build-isolation -e .
```

Build a wheel with `scikit-build-core`:

```bash
pip wheel --no-build-isolation --no-deps .
```

## Key Environment Variables

| Variable | Meaning |
| :--- | :--- |
| `MUSA_HOME` | MUSA SDK prefix (default `/usr/local/musa`) |
| `TP_MUSA_ARCH_LIST` | Semicolon-separated target archs (`22` for S4000, `31` for S5000, `22;31` for both) |
| `TP_MUSA_ALLOC_CONF` | Allocator config, e.g. `expandable_segments:True` for MUSA VMM segments |
| `TP_MUSA_FORBID_HOST_FALLBACK` | Set `1` to raise immediately on any host fallback |
| `TP_MUSA_CUSTOM_OPS` | Colon-separated list of prebuilt `.so` custom op libraries (`RTLD_GLOBAL`) |
| `MAX_JOBS` | Parallel build jobs (forwarded to `CMAKE_BUILD_PARALLEL_LEVEL`) |

## Build Engineering Tools (`tools/`)

- `python tools/musify/musify.py --input-root <src> --output-dir <dst> --incremental`: content-hash
  incremental CUDA-to-MUSA source staging (`--check-determinism` verifies byte-identical output) that never dirties unchanged mtimes.
- `python3 tools/check_depfiles.py --build-dir build/<preset>`: verifies 0 frozen Ninja objects.
- `python tools/check_symbol_contract.py`: verifies C ABI exports against Python
  `ctypes` bindings and `MusaKernels.h`.
- `python tools/bench_build.py`: measures cold, warm no-op, 1-file edit, and
  `ccache` hit timings.
- `source tools/musa_env.sh`: exports recommended `CCACHE_*` and parallel job
  settings.
