# Releasing

A release is a tag push. `publish.yml` builds the sdist and wheel via
`scikit-build-core` + CMake + Ninja, checks metadata with `twine`, verifies
installation in a fresh environment, creates the GitHub release, and uploads via
PyPI trusted publishing.

## 1. Pre-Release Verification Gates

Before tagging a release, verify both static and hardware gates:

1. **Static & Contract Gate (no GPU required)**:
   ```bash
   ruff check .
   python tools/check_symbol_contract.py
   pytest tests/offline
   ```
2. **Hardware Gate (on MTT S4000 `mp_22` / S5000 `mp_31`)**:
   ```bash
   cmake --preset musa-perf-mp22 && cmake --build --preset musa-perf-mp22
   python3 tools/check_depfiles.py --build-dir build/musa-perf-mp22
   cmake --preset musa-release && cmake --build --preset musa-release
   python3 tools/check_depfiles.py --build-dir build/musa-release
   pytest -m musa_hw tests/hardware
   python3 benchmarks/bench_mega_ops_bringup.py --device musa --dtype bf16 --warmup 10 --iters 50 --output-dir runs/bringup --seal-lock
   python3 benchmarks/bench_musa_vs_torch_musa.py --iters 30 --md results.md
   ```

## 2. Decide & Update the Version

Check the last tag:

```bash
git describe --tags --abbrev=0
```

Update `version` in `pyproject.toml` and record release highlights in
`CHANGELOG.md`.

## 3. Tag and Push

```bash
git tag -a vX.Y.Z -m "tensorplay-musa X.Y.Z"
git push origin vX.Y.Z
```

The tag name is the version prefixed with `v`. PyPI trusted publishing must be
configured once for owner `ohtensorplay`, repo `tensorplay-musa`, workflow
`publish.yml`, environment `pypi`.
