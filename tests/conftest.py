"""Shared pytest configuration, markers, and helpers for tensorplay-musa.

Test tiers:
  - ``tests/offline/`` (``@pytest.mark.offline``): fast pure-Python checks that
    run anywhere without MUSA hardware (packaging/entry points, zero-eager-import
    hygiene, ``check_symbol_contract.py``, ``musify`` determinism & token safety,
    compiler settings/skip analysis, library normalization, benchmark CLI).
  - ``tests/hardware/`` (``@pytest.mark.musa_hw``): real MUSA SDK + MTT S4000
    (``mp_22``) / MTT S5000 (``mp_31``+) GPU tests.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "offline: fast pure-Python static, contract, musify, and compiler unit tests",
    )
    config.addinivalue_line(
        "markers",
        "musa_hw: tests requiring real MUSA SDK and MTT S4000/S5000 GPU hardware",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    for item in items:
        rel = Path(str(item.fspath)).resolve()
        try:
            parts = rel.relative_to(REPO_ROOT / "tests").parts
        except ValueError:
            continue
        if parts and parts[0] == "offline":
            item.add_marker(pytest.mark.offline)
        elif parts and parts[0] == "hardware":
            item.add_marker(pytest.mark.musa_hw)


def has_real_musa_sdk() -> bool:
    musa_home = os.environ.get("MUSA_HOME", "/usr/local/musa")
    return Path(musa_home, "include", "musa_runtime.h").is_file()


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT
