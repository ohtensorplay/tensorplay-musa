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


def test_bench_mega_ops_bringup_dry_run_and_evidence_lock(tmp_path):
    import json
    from tp_observability.evidence import OptimizationEvidenceLock

    script = REPO_ROOT / "benchmarks" / "bench_mega_ops_bringup.py"
    list_proc = subprocess.run(
        [sys.executable, str(script), "--list"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "varlen_flash_attn" in list_proc.stdout
    assert "graph_runtime_conv" in list_proc.stdout

    out_dir = tmp_path / "musa_bringup"
    run_proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--warmup",
            "1",
            "--iters",
            "2",
            "--output-dir",
            str(out_dir),
            "--seal-lock",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(run_proc.stdout)
    assert payload["backend"] == "musa"
    assert len(payload["results"]) == 9
    lock = OptimizationEvidenceLock.load(out_dir / "evidence.lock.json", verify=True)
    assert len(lock.entries) == 1
