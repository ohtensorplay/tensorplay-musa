"""Offline CLI smoke checks for head-to-head benchmark scripts."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_bench_musa_vs_torch_musa_list_cli():
    script = REPO_ROOT / "benchmarks" / "bench_musa_vs_torch_musa.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--list"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    out = proc.stdout
    for expected in (
        "[Eager Dispatch]",
        "[Matmul]",
        "fp8 _scaled_mm",
        "[FlashAttention]",
        "[LLM Kernels]",
        "[Optimizer]",
        "[MegaTrain Step]",
        "[MegaInfer Decode]",
        "[MUSAGraph]",
        "[Compiler]",
        "[MCCL 2-GPU]",
    ):
        assert expected in out, f"Missing expected benchmark entry {expected!r}"
