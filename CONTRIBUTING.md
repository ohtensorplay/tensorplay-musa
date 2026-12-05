# Contributing to tensorplay-musa

Thanks for helping!  This backend is small and deliberately follows the patterns
of the TensorPlay out-of-tree device slot.  Please keep changes in the same
style so the whole file stays readable in one pass.

## Development setup

You need a machine with:

- a Moore Threads MUSA card and the **MUSA SDK** (`/usr/local/musa`);
- TensorPlay installed (`pip install tensorplay`) or a checkout on `PYTHONPATH`;
- Python 3.11+ and `pytest`.

```bash
pip install -e .
pytest tests
```

The tests compare every kernel against the same computation on the host and
skip cleanly when the SDK or device is absent.

## Adding or changing a kernel

- Host wiring lives in `tensorplay_musa/csrc/*.cpp`, grouped by area
  (`CopyKernels`, `ElementwiseKernels`, `ReduceKernels`, `BlasKernels`,
  `ConvKernels`, `PoolKernels`, `NormKernels`, `IndexKernels`); device code
  lives in `tensorplay_musa/kernels/*.mu`.
- Cast a kernel to its exact signature from
  `tensorplay/ops/KernelSignatures.h` (`sig::add__Tensor`, ...) so a mismatch is
  a compile error, not undefined behaviour.
- Follow the host kernels' conventions exactly (statistics shapes and dtypes,
  mask dtypes, which total a reduction reports) so a forward on the device pairs
  with a backward on either side.
- If the device kernel does not cover an input (shape, dtype, stride), fall back
  to the host path instead of guessing.
- Add a case to `tests/test_musa.py` that checks the device result against the
  host.
- Keep comments neutral: describe this project's semantics, not the reference
  implementation.

## Commit messages

Use [Conventional Commits](https://www.conventionalcommits.org/): `type: subject`
with `fix(scope)` / `feat(scope)` carrying a scope (`kernels`, `autograd`,
`compiler`, `cuda`, `build`, `docs`, `frontend`, `distributed`).  Keep the
subject under 100 characters.

## Reporting issues

Include:

- the MUSA card and SDK version (`/usr/local/musa/version.txt`);
- the TensorPlay and `tensorplay-musa` versions;
- a minimal reproducer;
- the output of `tp.musa.memory_stats()` if the problem is memory related.
