# Contributing to tensorplay-musa

Thanks for helping! This backend fills TensorPlay's out-of-tree `PrivateUse1` /
StableABI v1.0 device slot for Moore Threads MUSA datacenter GPUs
(`mp_22` S4000 and `mp_31`/`mp_32` S5000+).

## Development Setup

### Offline Static & Contract Checks (No GPU Required)

```bash
pip install -e ".[dev]"
ruff check .
python3 tools/check_symbol_contract.py
pytest -v tests/offline
```

### Physical MUSA Hardware Builds (`CMakePresets.json`)

Requires TensorPlay (`>= 1.5.0a0`), MUSA SDK (`>= 5.2` under `MUSA_HOME`,
default `/usr/local/musa`), `mcc`, CMake (`>= 3.23`), Ninja, and a C++20
compiler (`g++` or `clang++`). Recommended accelerators: `ccache` and `mold`
(or `lld`/`gold`).

```bash
source tools/musa_env.sh
cmake --preset musa-perf-mp22 && cmake --build --preset musa-perf-mp22   # MTT S4000 (-O3 -DNDEBUG)
# or: cmake --preset musa-perf-mp31 && cmake --build --preset musa-perf-mp31   # MTT S5000 (-O3 -DNDEBUG)
# fast host-O1 dev loop: cmake --preset musa-dev-mp22 / musa-dev-mp31

python3 tools/check_depfiles.py --build-dir build/musa-perf-mp22
pytest -q tests/hardware/
```

## Adding or Changing a Kernel

- Host wiring lives in `tensorplay_musa/csrc/*.cpp` (32 split translation units:
  `CopyKernels`, `ElementwiseUnaryKernels`, `ElementwiseBinaryKernels`,
  `ReduceKernels`, `BlasKernels`, `ConvKernels`, `ConvBackwardKernels`,
  `PoolKernels`, `NormKernels`, `IndexKernels`, `LlmKernels`,
  `NnActivationKernels`, `NnLossKernels`, `OptimizerKernels`, etc.).
- Device code lives in `tensorplay_musa/kernels/*.mu` (14 `.mu` files +
  `device.h`), with every `extern "C" tp_musa_*` launcher declared in
  `tensorplay_musa/csrc/MusaKernels.h`.
- Cast every registered kernel to its exact signature from
  `tensorplay/ops/KernelSignatures.h` (`sig::add__Tensor`, ...) so a signature
  mismatch fails at compile time.
- Keep `python3 tools/check_symbol_contract.py` green whenever adding or
  changing C exports or `.mu` launchers, and verify zero host fallbacks with
  `tensorplay_musa.forbid_host_fallbacks()`.
- Add hardware correctness tests under `tests/hardware/` and pure-Python
  contract/unit tests under `tests/offline/`.
- Keep code, docstrings, and comments focused cleanly on TensorPlay and MUSA
  semantics.

## Commit Messages

Use [Conventional Commits](https://www.conventionalcommits.org/):
`type(scope): subject` (scopes: `kernels`, `compiler`, `runtime`, `build`,
`distributed`, `test`, `benchmarks`, `docs`), keeping subjects under 100
characters.

## Reporting Issues

Include:

- the MUSA card model and SDK version (`mthreads-gmi` and `/usr/local/musa/version.txt`);
- the TensorPlay and `tensorplay-musa` versions;
- a minimal reproducer;
- `tp.musa.memory_stats()` output for memory issues or
  `tensorplay_musa.get_host_fallback_report()` for fallback issues.
