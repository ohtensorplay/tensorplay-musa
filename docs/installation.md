# Installation

## Requirements

- TensorPlay (`pip install tensorplay`);
- the **MUSA SDK**, version 5.2 or newer, under `MUSA_HOME` (default
  `/usr/local/musa`);
- a host C++ compiler and `mcc`.

## Install

```bash
pip install tensorplay
pip install .
```

Native C++ and `.mu` device kernels compile against the installed SDK on first
import and are cached under `~/.cache/tensorplay_extensions`.

## Build knobs

| Variable | Meaning |
| --- | --- |
| `TP_MUSA_ARCH_LIST` | architectures to build for, for example `22` for MTT S4000, `22;31` for two different cards |
| `MAX_JOBS` | parallel compile jobs |
| `TP_MUSA_MCC` | path to the `mcc` compiler when it is not on `PATH` |

## Verify

```python
import tensorplay as tp
import tensorplay_musa

tensorplay_musa.load()
print(tp.musa.get_device_properties(0))
a = tp.randn(2, 3, device="musa")
print(a.abs().sum().cpu().item())
```

`tp.musa.is_bf16_supported()` reports whether the card computes bfloat16
natively; `tp.musa.get_device_capability()` returns the compute capability the
build targeted.

## Allocator

`TP_MUSA_ALLOC_CONF=expandable_segments:True` switches the caching allocator to
MUSA VMM segments, which grow instead of being reallocated when a workload's
peak moves. The same switch is available at run time through
`set_allocator_settings(expandable_segments=True)`.
