# tensorplay-musa

TensorPlay's Moore Threads MUSA backend: a native, out-of-tree device backend
that fills TensorPlay's `PrivateUse1` slot for MTT GPUs through the MUSA SDK.

This manual is also published at <https://www.tensorplay.cn/docs/backends/musa/>,
beside the core reference.

```python
import tensorplay as tp
import tensorplay_musa            # compiles the native part on first load

x = tp.randn(64, 64, device="musa", dtype=tp.bfloat16)
y = (x @ x).relu().sum()
print(y.item())
```

## What it provides

- memory from a split/coalesce **caching allocator**, with MUSA VMM
  `expandable_segments` and page-locked host memory for asynchronous copies;
- kernels on muBLASLt, muDNN, muFFT, muSOLVER and muSPARSE, written as native
  `.mu` device code;
- a **Stax auto-fusion compiler** (`backend="musa_stax"`) and MUSA graph
  capture on top of it;
- every operator without a native kernel on the **host** through the generic
  fallback, so a model runs end to end from the first day;
- the device spelled `"musa"` (`tp.ones(3, device="musa")`).

Native C++ sources and `.mu` device kernels compile against the installed SDK
on first import and are cached under `~/.cache/tensorplay_extensions`.

## Quick start

```python
import tensorplay as tp
import tensorplay_musa

tensorplay_musa.load()
tp.manual_seed(0)

x = tp.randn(512, 512, device="musa", dtype=tp.float16)
w = tp.randn(512, 512, device="musa", dtype=tp.float16)

y = x @ w
z = y.relu().softmax(-1)
loss = z.sum()
loss.backward()

print(z.cpu().shape, float(loss.cpu()))
```

## Where to go next

- [Installation](installation.md) — MUSA SDK, build knobs, verification
- [Capabilities](capabilities.md) — what is native, what is fused, what falls
  back

Source, issues and releases live at
[ohtensorplay/tensorplay-musa](https://github.com/ohtensorplay/tensorplay-musa).
