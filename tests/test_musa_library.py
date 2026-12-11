"""Python-level custom operators for the MUSA backend."""

from __future__ import annotations

import pytest

try:
    import tensorplay as tp
except Exception:  # noqa: BLE001 - a checkout without the runtime built
    pytest.skip("tensorplay runtime not importable", allow_module_level=True)

import tensorplay_musa
from tensorplay_musa import library

_SDK_PRESENT = tensorplay_musa.available()
_DEVICE_PRESENT = False
if _SDK_PRESENT:
    if not tensorplay_musa.is_loaded():
        tensorplay_musa.load()
    _DEVICE_PRESENT = tp.musa.is_available()


def test_device_spellings_and_normalisation():
    assert library.is_musa_device("musa")
    assert library.is_musa_device("musa:1")
    assert library.is_musa_device("PrivateUse1")
    assert not library.is_musa_device("cpu")
    assert library.normalize_device_types("musa") == "PrivateUse1"
    assert library.normalize_device_types("privateuseone") == "PrivateUse1"
    assert library.normalize_device_types("cpu") == "cpu"
    assert library.normalize_device_types(["musa", "cpu"]) == ["PrivateUse1", "cpu"]


@pytest.mark.skipif(not _DEVICE_PRESENT, reason="MUSA device not available")
def test_kernel_defaults_to_the_musa_slot():
    @library.custom_op("tpmusa_test::plus_one", mutates_args=())
    def plus_one(x: tp.Tensor) -> tp.Tensor:
        return x + 1

    seen = []

    @library.register_kernel(plus_one)
    def _musa(x):
        seen.append(x.device.type)
        return x + 10

    assert float(plus_one(tp.ones(1, device="musa")).sum().item()) == 11.0
    assert seen == ["musa"]


@pytest.mark.skipif(not _DEVICE_PRESENT, reason="MUSA device not available")
def test_musa_op_is_device_only():
    @library.musa_op("tpmusa_test::musa_only", mutates_args=())
    def musa_only(x: tp.Tensor) -> tp.Tensor:
        return x + 1

    assert float(musa_only(tp.ones(2, device="musa")).sum().item()) == 4.0
    with pytest.raises(NotImplementedError):
        musa_only(tp.ones(2))
