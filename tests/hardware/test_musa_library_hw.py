"""Hardware tests for ``tensorplay_musa.library`` custom_op MUSA dispatch."""

from __future__ import annotations

import pytest

from tests.conftest import has_real_musa_sdk

if not has_real_musa_sdk():
    pytest.skip("Real MUSA SDK and MTT GPU required (hardware tier)", allow_module_level=True)

tp = pytest.importorskip("tensorplay")
tensorplay_musa = pytest.importorskip("tensorplay_musa")
from tensorplay_musa import library

tensorplay_musa.load()
if not tp.musa.is_available():
    pytest.skip("MUSA device not available", allow_module_level=True)


def test_kernel_defaults_to_the_musa_slot():
    @library.custom_op("tpmusa_hw_test::plus_one", mutates_args=())
    def plus_one(x: tp.Tensor) -> tp.Tensor:
        return x + 1

    seen: list[str] = []

    @library.register_kernel(plus_one)
    def _musa(x):
        seen.append(x.device.type)
        return x + 10

    assert float(plus_one(tp.ones(1, device="musa")).sum().item()) == 11.0
    assert seen == ["musa"]


def test_musa_op_is_device_only():
    @library.musa_op("tpmusa_hw_test::musa_only", mutates_args=())
    def musa_only(x: tp.Tensor) -> tp.Tensor:
        return x + 1

    assert float(musa_only(tp.ones(2, device="musa")).sum().item()) == 4.0
    with pytest.raises(NotImplementedError):
        musa_only(tp.ones(2))
