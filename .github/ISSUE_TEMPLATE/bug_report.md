---
name: Bug report
about: Something does not work as expected on the MUSA backend
title: ""
labels: bug
assignees: ""
---

## Environment

- MUSA card / product name (`musa-smi` output, first lines)
- MUSA SDK version (version file under `MUSA_HOME`)
- TensorPlay version (`python -c "import tensorplay; print(tensorplay.__version__)"`)
- `tensorplay-musa` version or commit
- OS / Python version

## Reproducer

```python
import tensorplay as tp
import tensorplay_musa
tensorplay_musa.load()
# ... minimal code ...
```

## Expected behavior

## Actual behavior

## Notes
