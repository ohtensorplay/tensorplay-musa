"""Fast pure-Python static, packaging, entry-point, contract, and musify tests."""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_legacy_and_mock_baggage_removed():
    """Verify deleted legacy compiler/shim files and mock_sdk do not exist."""
    pkg = REPO_ROOT / "tensorplay_musa"
    forbidden = [
        REPO_ROOT / "mock_sdk",
        pkg / "compile.py",
        pkg / "_stax_codegen.py",
        pkg / "_stax_autotune.py",
        pkg / "_triton_bridge.py",
        pkg / "_stax_musa.py",
        pkg / "migrate.py",
    ]
    present = [str(p.relative_to(REPO_ROOT)) for p in forbidden if p.exists()]
    assert not present, f"Legacy/mock baggage still exists: {present}"


def test_pyproject_metadata_and_entry_points():
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    proj = data["project"]
    assert proj["name"] == "tensorplay-musa"
    assert proj["requires-python"] == ">=3.11"

    classifiers = set(proj["classifiers"])
    assert "Programming Language :: Python :: 3.11" in classifiers
    assert "Programming Language :: Python :: 3.12" in classifiers
    assert "Programming Language :: Python :: 3.13" in classifiers
    assert "Programming Language :: Python :: 3.10" not in classifiers

    eps = proj["entry-points"]
    assert eps["tensorplay.backends"]["musa"] == "tensorplay_musa:_autoload"
    assert (
        eps["tensorplay_compiler_backends"]["musa"]
        == "tensorplay_musa.compiler.backend:backend"
    )
    assert (
        eps["tensorplay.distributed.backends"]["mccl"]
        == "tensorplay_musa.distributed:register"
    )


def test_cmake_presets_valid():
    presets_path = REPO_ROOT / "CMakePresets.json"
    assert presets_path.is_file()
    data = json.loads(presets_path.read_text(encoding="utf-8"))
    names = {p["name"] for p in data["configurePresets"]}
    for required in ("musa-dev-mp31", "musa-dev-mp22", "musa-release"):
        assert required in names, f"Missing CMake preset {required!r}"
    assert not any("mock" in n for n in names), f"Unexpected mock preset in {names}"


def test_zero_eager_torch_or_triton_import():
    """Importing ``tensorplay_musa`` must never eagerly import ``torch`` or ``triton``."""
    code = (
        "import json, sys\n"
        "import tensorplay_musa\n"
        "leaked = [m for m in ('torch', 'triton') if m in sys.modules]\n"
        "print(json.dumps({'leaked': leaked}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["leaked"] == [], f"Eager import leak detected: {payload['leaked']}"


def test_check_symbol_contract_script():
    """Run ``tools/check_symbol_contract.py`` to verify C <-> Python <-> .mu consistency."""
    script = REPO_ROOT / "tools" / "check_symbol_contract.py"
    if not script.is_file():
        pytest.skip("tools/check_symbol_contract.py not present")
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        f"check_symbol_contract.py failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def test_musify_determinism_and_token_safety(tmp_path: Path):
    """Verify ``tools/musify/musify.py`` preserves comments/strings & mtimes."""
    script = REPO_ROOT / "tools" / "musify" / "musify.py"
    if not script.is_file():
        pytest.skip("tools/musify/musify.py not present")

    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()
    sample = src_dir / "sample_cuda.cu"
    sample.write_text(
        '#include <cuda_runtime.h>\n'
        '// keep comment cudaMalloc untouched\n'
        'const char* msg = "cudaFree literal";\n'
        'cudaError_t launch(void** p, size_t n) { return cudaMalloc(p, n); }\n',
        encoding="utf-8",
    )

    base_cmd = [
        sys.executable,
        str(script),
        "--input-root",
        str(src_dir),
        "--output-dir",
        str(out_dir),
    ]
    det = subprocess.run(
        [*base_cmd, "--check-determinism"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert det.returncode == 0, (
        f"musify --check-determinism failed (rc={det.returncode}):\n"
        f"STDOUT:\n{det.stdout}\nSTDERR:\n{det.stderr}"
    )

    first = subprocess.run(
        [*base_cmd, "--incremental"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert first.returncode == 0, (
        f"musify --incremental failed (rc={first.returncode}):\n"
        f"STDOUT:\n{first.stdout}\nSTDERR:\n{first.stderr}"
    )

    staged_files = list(out_dir.rglob("*.mu"))
    assert staged_files, f"Expected staged .mu file under {out_dir}"
    out_file = staged_files[0]
    text = out_file.read_text(encoding="utf-8")
    assert "#include <musa_runtime.h>" in text
    assert "musaMalloc" in text
    assert "musaError_t" in text
    assert "// keep comment cudaMalloc untouched" in text
    assert '"cudaFree literal"' in text

    mtime_before = out_file.stat().st_mtime_ns
    second = subprocess.run(
        [*base_cmd, "--incremental"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert second.returncode == 0, second.stderr
    assert out_file.stat().st_mtime_ns == mtime_before, (
        "Incremental musify must not dirty mtimes of unchanged files"
    )
