"""Offline tests for ``tensorplay_musa.library`` device-slot normalization."""

from __future__ import annotations

from tensorplay_musa import library


def test_device_spellings_and_normalization():
    assert library.is_musa_device("musa")
    assert library.is_musa_device("musa:0")
    assert library.is_musa_device("musa:1")
    assert library.is_musa_device("PrivateUse1")
    assert library.is_musa_device("privateuseone")
    assert not library.is_musa_device("cpu")
    assert not library.is_musa_device("cuda")

    assert library.normalize_device_types("musa") == "PrivateUse1"
    assert library.normalize_device_types("privateuseone") == "PrivateUse1"
    assert library.normalize_device_types("PrivateUse1") == "PrivateUse1"
    assert library.normalize_device_types("cpu") == "cpu"
    assert library.normalize_device_types(["musa", "cpu"]) == ["PrivateUse1", "cpu"]
