# Security policy

## Supported versions

Only the latest release receives fixes. The backend tracks TensorPlay and the
MUSA SDK independently, so a fix is published as a new version rather than
backported.

| Version | Supported |
| --- | --- |
| 0.2.x | yes |

## Reporting a vulnerability

Use GitHub's private advisory channel:
<https://github.com/ohtensorplay/tensorplay-musa/security/advisories/new>.
Please do not open a public issue first — a memory-safety report is a working
exploit until it is fixed.

Include the version, the card and SDK version (`musa-smi`, and the version file
under `MUSA_HOME`), and the smallest reproduction you have. Reports are
acknowledged within a week; the fix and an advisory follow, and you are
credited unless you ask otherwise.

## What is in scope

- the native half under `tensorplay_musa/csrc/` and the device kernels under
  `tensorplay_musa/kernels/`: bounds, device-memory lifetime, stream ordering,
  and the caching allocator;
- the `dlopen` path for custom operator libraries (`load_custom_ops`), which
  deliberately loads caller-supplied shared objects.

## What is not in scope

- the MUSA SDK, the driver, and muBLAS/muDNN/MCCL themselves — report those to
  Moore Threads;
- vulnerabilities in TensorPlay itself — report them to that project;
- a wrong result that only appears with inputs outside the dtypes and layouts
  the README lists as supported (that is a bug, not a vulnerability; open an
  issue).
