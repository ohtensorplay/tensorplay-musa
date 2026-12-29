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
| `musa-dev-mp31` | Fast MTT S5000 dev loop | `mp_31` | Single arch, `-O1`, `ccache` |
| `musa-dev-mp22` | Fast MTT S4000 dev loop | `mp_22` | Single arch, `-O1`, `ccache` |
| `musa-release` | Production multi-arch fatbin | `mp_22;mp_31` | `-O3`, `--offload-compress`, Unity |

```bash
# Real MUSA hardware dev build (MTT S5000)
cmake --preset musa-dev-mp31
cmake --build --preset musa-dev-mp31

# Production multi-arch release build
cmake --preset musa-release
cmake --build --preset musa-release
```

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
- `python tools/check_depfiles.py build/<preset>`: verifies 0 frozen Ninja objects.
- `python tools/check_symbol_contract.py`: verifies C ABI exports against Python
  `ctypes` bindings and `MusaKernels.h`.
- `python tools/bench_build.py`: measures cold, warm no-op, 1-file edit, and
  `ccache` hit timings.
- `source tools/musa_env.sh`: exports recommended `CCACHE_*` and parallel job
  settings.
