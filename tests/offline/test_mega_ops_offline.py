# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Offline CPU-mockable tests for MUSA Layer 0 mega-op, graph, and VMM registration."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import tensorplay as tp
from tensorplay.accelerator import graphs as accel_graphs
from tensorplay.nn import cache as cache_mod
from tensorplay.ops import mega as mega_ops

import tensorplay_musa
from tensorplay_musa import graph as musa_graph
from tensorplay_musa import mega_ops as musa_mega

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_musa_registers_all_canonical_mega_ops_and_unregisters_cleanly() -> None:
    try:
        summary = musa_mega.register_mega_backend()
        assert summary["backend"] == "musa"
        assert summary["graph_registered"] is True
        assert summary["vmm_registered"] is True
        assert summary["serve_registered"] is True
        assert summary["tile_provider_registered"] is True
        assert "musa" in tp.serve.list_serve_backends()

        for op_name in mega_ops.CANONICAL_MEGA_OPS:
            assert mega_ops.has_mega_op(op_name, "musa"), f"missing MUSA op: {op_name}"
            fn = mega_ops.resolve_mega_op(op_name, backend="musa")
            assert callable(fn)

        # Verify CPU-mocked execution through explicit backend="musa" override
        x = tp.randn(2, 8)
        w = tp.ones(8)
        y = mega_ops.rms_norm(x, weight=w, eps=1e-5, backend="musa")
        assert y.shape == x.shape

        g_in = tp.randn(2, 16)
        s_out = mega_ops.swiglu(g_in, backend="musa")
        assert s_out.shape == (2, 8)
        s2_out = mega_ops.swiglu(tp.randn(2, 8), tp.randn(2, 8), backend="musa")
        assert s2_out.shape == (2, 8)

        q = tp.randn(1, 2, 4, 8)
        k = tp.randn(1, 2, 4, 8)
        cos = tp.ones(4, 4)
        sin = tp.zeros(4, 4)
        rq, rk = mega_ops.fused_rope(q, k, cos, sin, backend="musa")
        assert rq.shape == q.shape and rk.shape == k.shape

        # Verify fp8_mm and pinned_host_alloc clean fallback on host
        a = tp.randn(2, 4)
        b = tp.randn(4, 3)
        out = mega_ops.fp8_mm(
            a,
            b,
            tp.tensor(1.0),
            tp.tensor(1.0),
            out_dtype=tp.float32,
            backend="musa",
        )
        assert out.shape == (2, 3)

        buf = mega_ops.pinned_host_alloc((16,), dtype=tp.float32, backend="musa")
        assert buf.shape == (16,)

        # Verify VMM probe returns bool (and fails soft when MUSA library is not loaded)
        vmm_ok = cache_mod.is_vmm_available("musa")
        assert isinstance(vmm_ok, bool)
        if not tensorplay_musa.is_loaded():
            assert vmm_ok is False

        # Verify MUSAGraph backend is registered under "musa"
        assert tp.accelerator.is_graph_supported("musa") is True
        assert accel_graphs._GRAPH_BACKENDS["musa"].graph_cls is musa_graph.MUSAGraph
    finally:
        musa_mega.unregister_mega_backend()

    for op_name in mega_ops.CANONICAL_MEGA_OPS:
        assert not mega_ops.has_mega_op(op_name, "musa")
    assert "musa" not in accel_graphs._GRAPH_BACKENDS
    assert "musa" not in tp.serve.list_serve_backends()


def test_register_mega_backend_does_not_eagerly_import_triton() -> None:
    """Layer 0 registration (including tile_provider_registered) must leak zero triton/torch."""
    code = (
        "import json, sys\n"
        "from tensorplay_musa import mega_ops\n"
        "summary = mega_ops.register_mega_backend()\n"
        "leaked = [m for m in ('torch', 'triton') if m in sys.modules]\n"
        "mega_ops.unregister_mega_backend()\n"
        "print(json.dumps({'tile': summary.get('tile_provider_registered'), 'leaked': leaked}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["tile"] is True
    assert payload["leaked"] == [], f"Eager import leak during register_mega_backend: {payload['leaked']}"
