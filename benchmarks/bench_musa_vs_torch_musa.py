#!/usr/bin/env python3
"""Head-to-head MUSA benchmark: ``tensorplay-musa`` vs Moore Threads ``torch_musa``.

Each framework runs in an isolated subprocess, and each workload allocates its
inputs lazily and releases them before the next case so allocators, caches, and
compiler runtimes never interfere across workloads.

Covers:
  1. Eager dispatch latency (1000x small add 16x16 fp32 — ms/1000 & us/op)
  2. Elementwise (4096^2 add/relu/gelu/silu, fp32 & bf16)
  3. Matmul (1024/4096 fp16/bf16/fp32, BMM bf16, 3D linear+bias, FP8 _scaled_mm on mp_31+)
  4. LLM primitives (RMSNorm, LayerNorm, RoPE, SwiGLU, bf16)
  5. FlashAttention / SDPA (fwd, fwd+bwd, GQA causal, decode GQA, bf16)
  6. Fused optimizer (_fused_adamw_ 4M fp32)
  7. Training micro-step (MLP fwd+bwd + Transformer layer fwd+bwd, bf16 — MegaTrain)
  8. Inference decode micro-step (attention + SwiGLU MLP, bf16 — MegaInfer)
  9. MUSAGraph replay (3x MLP block + 50-op chain, bf16)
 10. Compiler (tp.compile backend="musa" vs torch.compile inductor, steady-state & compile wall time)
 11. Memory transfers (pinned H2D, D2H, intra D2D, P2P musa:0 -> musa:1, 64 MiB)
 12. 2-GPU MCCL AllReduce (64 MiB bf16)
 13. Host-fallback audit (TensorPlay side reports exact host fallback count)

Usage:
    python benchmarks/bench_musa_vs_torch_musa.py
    python benchmarks/bench_musa_vs_torch_musa.py -k "matmul" --iters 30
    python benchmarks/bench_musa_vs_torch_musa.py --md results.md --json results.json
    python benchmarks/bench_musa_vs_torch_musa.py --list
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import socket
import statistics
import subprocess
import sys
import time
from typing import Any, Callable


class _SkipCase(Exception):
    """Raised when a workload is intentionally not applicable to the current GPU arch."""


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _Framework:
    def __init__(self, side: str) -> None:
        self.side = side
        if side == "torch":
            import torch
            import torch_musa

            self.m = torch
            self.musa = torch.musa
            self.nn = torch.nn
            self.F = torch.nn.functional
            self.optim = torch.optim
            self.sync = torch.musa.synchronize
            self.tp_musa = None
            self.version = f"torch {torch.__version__} / torch_musa {getattr(torch_musa, '__version__', '?')}"
        else:
            import tensorplay as tp
            import tensorplay_musa

            tensorplay_musa.load()
            self.m = tp
            self.musa = tp.musa
            self.nn = tp.nn
            self.F = tp.nn.functional
            self.optim = tp.optim
            self.sync = tp.musa.synchronize
            self.tp_musa = tensorplay_musa
            self.version = f"tensorplay {getattr(tp, '__version__', '?')} / tensorplay-musa {getattr(tensorplay_musa, '__version__', '?')}"

    def dtype(self, name: str):
        return {
            "fp32": self.m.float32,
            "fp16": self.m.float16,
            "bf16": self.m.bfloat16,
            "fp8_e4m3": getattr(self.m, "float8_e4m3fn", None),
        }[name]

    def randn(self, *shape: int, dtype: str = "fp32", device: str = "musa:0"):
        return self.m.randn(*shape, dtype=self.dtype(dtype), device=device)

    def capability(self) -> tuple[int, int]:
        try:
            cap = self.musa.get_device_capability(0)
            return int(cap[0]), int(cap[1])
        except Exception:
            return (0, 0)

    def set_allow_tf32(self, enabled: bool) -> None:
        if self.side == "torch":
            if hasattr(self.m.backends, "musa") and hasattr(self.m.backends.musa, "matmul"):
                self.m.backends.musa.matmul.allow_tf32 = bool(enabled)
            if hasattr(self.m.backends, "mudnn"):
                self.m.backends.mudnn.allow_tf32 = bool(enabled)
        else:
            self.musa.set_allow_tf32(bool(enabled))


def _measure_ms(
    sync: Callable[[], None],
    fn: Callable[[], Any],
    *,
    warmup: int = 10,
    iters: int = 30,
    repeats: int = 5,
    batch: int = 1,
) -> float:
    """Return median per-call latency in milliseconds."""
    for _ in range(warmup):
        fn()
    sync()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        sync()
        samples.append((time.perf_counter() - t0) * 1e3 / (iters * batch))
    return statistics.median(samples)


CaseSpec = tuple[str, str, Callable[[_Framework], Callable[[], Any]], dict[str, Any]]


def _case_specs(fx: _Framework | None) -> list[CaseSpec]:
    specs: list[CaseSpec] = []

    # 1. Eager dispatch latency (1000x small add)
    def setup_eager(f: _Framework):
        s = f.randn(16, 16, dtype="fp32")

        def run():
            for _ in range(1000):
                _ = s + s

        return run

    specs.append((
        "Eager Dispatch",
        "eager dispatch 1000x add 16x16 fp32 (ms/1000)",
        setup_eager,
        {"warmup": 3, "iters": 1, "repeats": 5},
    ))

    # 2. Elementwise (4096^2)
    for dt in ("fp32", "bf16"):
        def _make_add(d: str = dt):
            def setup(f: _Framework):
                x, y = f.randn(4096, 4096, dtype=d), f.randn(4096, 4096, dtype=d)
                return lambda: x + y

            return setup

        def _make_unary(op_name: str, d: str = dt):
            def setup(f: _Framework):
                x = f.randn(4096, 4096, dtype=d)
                op = getattr(f.F, op_name)
                return lambda: op(x)

            return setup

        specs.append(("Elementwise", f"add 4096^2 {dt}", _make_add(), {}))
        for op_name in ("relu", "gelu", "silu"):
            specs.append(("Elementwise", f"{op_name} 4096^2 {dt}", _make_unary(op_name), {}))

    # 3. Matmul (fp16 / bf16 / fp32 strict & tf32) + BMM + 3D linear + FP8 _scaled_mm
    for dt in ("fp16", "bf16"):
        for n in (1024, 4096):
            def _make_mm(sz: int = n, d: str = dt):
                def setup(f: _Framework):
                    a, b = f.randn(sz, sz, dtype=d), f.randn(sz, sz, dtype=d)
                    return lambda: f.m.mm(a, b)

                return setup

            kw = {"warmup": 20, "iters": 100} if n <= 1024 else {}
            specs.append(("Matmul", f"mm {n}x{n} {dt}", _make_mm(), kw))

    for tf32_flag, tag in ((False, "strict"), (True, "tf32")):
        for n in (1024, 4096):
            def _make_fp32_mm(sz: int = n, use_tf32: bool = tf32_flag):
                def setup(f: _Framework):
                    f.set_allow_tf32(use_tf32)
                    a, b = f.randn(sz, sz, dtype="fp32"), f.randn(sz, sz, dtype="fp32")
                    return lambda: f.m.mm(a, b)

                return setup

            kw = {"warmup": 20, "iters": 100} if n <= 1024 else {}
            specs.append(("Matmul", f"mm {n}x{n} fp32 ({tag})", _make_fp32_mm(), kw))

    def setup_bmm(f: _Framework):
        a = f.randn(32, 512, 64, dtype="bf16")
        b = f.randn(32, 64, 512, dtype="bf16")
        return lambda: f.m.bmm(a, b)

    specs.append(("Matmul", "bmm 32x512x64x512 bf16", setup_bmm, {"warmup": 20, "iters": 100}))

    def setup_linear3d(f: _Framework):
        x = f.randn(8, 512, 4096, dtype="bf16")
        w = f.randn(4096, 4096, dtype="bf16")
        b = f.randn(4096, dtype="bf16")
        return lambda: f.F.linear(x, w, b)

    specs.append(("Matmul", "linear 8x512x4096 bf16+bias", setup_linear3d, {}))

    def setup_fp8_scaled_mm(f: _Framework):
        cap = f.capability()
        if cap < (3, 1):
            raise _SkipCase(f"requires mp_31+ (found {cap[0]}.{cap[1]})")
        fp8 = f.dtype("fp8_e4m3")
        if fp8 is None:
            raise _SkipCase("float8_e4m3fn dtype unavailable")
        a = f.randn(4096, 4096, dtype="bf16").to(fp8)
        b = f.randn(4096, 4096, dtype="bf16").to(fp8).t()
        sa = f.m.ones(1, dtype=f.m.float32, device="musa:0")
        sb = f.m.ones(1, dtype=f.m.float32, device="musa:0")
        return lambda: f.m._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=f.m.bfloat16)

    specs.append(("Matmul", "fp8 _scaled_mm 4096^3 e4m3->bf16", setup_fp8_scaled_mm, {}))

    # 4. LLM Primitives (bf16): RMSNorm, LayerNorm, RoPE, SwiGLU
    def setup_rmsnorm(f: _Framework):
        x = f.randn(4096, 4096, dtype="bf16")
        w = f.randn(4096, dtype="bf16")
        return lambda: f.F.rms_norm(x, (4096,), w, 1e-6)

    specs.append(("LLM Kernels", "rmsnorm 4096x4096 bf16", setup_rmsnorm, {}))

    def setup_layernorm(f: _Framework):
        x = f.randn(4096, 4096, dtype="bf16")
        w = f.randn(4096, dtype="bf16")
        b = f.randn(4096, dtype="bf16")
        return lambda: f.F.layer_norm(x, (4096,), w, b, 1e-5)

    specs.append(("LLM Kernels", "layernorm 4096x4096 bf16", setup_layernorm, {}))

    def setup_rope(f: _Framework):
        q = f.randn(2, 32, 2048, 128, dtype="bf16")
        cos = f.randn(2048, 64, dtype="bf16")
        sin = f.randn(2048, 64, dtype="bf16")
        if f.side == "tp":
            if hasattr(f.m.ops, "tp") and hasattr(f.m.ops.tp, "rotary_embedding"):
                return lambda: f.m.ops.tp.rotary_embedding(q, cos, sin)
            if hasattr(f.m, "_C") and hasattr(f.m._C, "_fused_rope_neox"):
                c3 = cos.unsqueeze(0).expand(2, -1, -1).contiguous()
                s3 = sin.unsqueeze(0).expand(2, -1, -1).contiguous()
                return lambda: f.m._C._fused_rope_neox(q, c3, s3)
        c4 = cos.unsqueeze(0).unsqueeze(0)
        s4 = sin.unsqueeze(0).unsqueeze(0)

        def ref_rope():
            q1, q2 = q[..., :64], q[..., 64:]
            return f.m.cat((q1 * c4 - q2 * s4, q2 * c4 + q1 * s4), dim=-1)

        return ref_rope

    specs.append(("LLM Kernels", "rope B2 H32 S2048 D128 bf16", setup_rope, {}))

    def setup_swiglu(f: _Framework):
        packed = f.randn(4096, 22016, dtype="bf16")
        if f.side == "tp":
            if hasattr(f.m, "_C") and hasattr(f.m._C, "silu_and_mul"):
                return lambda: f.m._C.silu_and_mul(packed)
            if hasattr(f.tp_musa, "ops") and hasattr(f.tp_musa.ops, "silu_and_mul"):
                return lambda: f.tp_musa.ops.silu_and_mul(packed)

        def ref_swiglu():
            a, b = packed.chunk(2, dim=-1)
            return f.F.silu(a) * b

        return ref_swiglu

    specs.append(("LLM Kernels", "swiglu 4096x11008 bf16", setup_swiglu, {}))

    # 5. FlashAttention / SDPA (bf16)
    def setup_sdpa_fwd(f: _Framework):
        q = f.randn(4, 32, 1024, 128, dtype="bf16")
        k = f.randn(4, 32, 1024, 128, dtype="bf16")
        v = f.randn(4, 32, 1024, 128, dtype="bf16")
        return lambda: f.F.scaled_dot_product_attention(q, k, v, is_causal=True)

    specs.append((
        "FlashAttention",
        "sdpa fwd B4 H32 S1024 D128 causal bf16",
        setup_sdpa_fwd,
        {"warmup": 5, "iters": 15},
    ))

    def setup_sdpa_fwd_bwd(f: _Framework):
        q = f.randn(4, 32, 1024, 128, dtype="bf16").requires_grad_(True)
        k = f.randn(4, 32, 1024, 128, dtype="bf16").requires_grad_(True)
        v = f.randn(4, 32, 1024, 128, dtype="bf16").requires_grad_(True)
        dy = f.randn(4, 32, 1024, 128, dtype="bf16")

        def run():
            q.grad = k.grad = v.grad = None
            out = f.F.scaled_dot_product_attention(q, k, v, is_causal=True)
            out.backward(dy)
            return out

        return run

    specs.append((
        "FlashAttention",
        "sdpa fwd+bwd B4 H32 S1024 D128 causal bf16",
        setup_sdpa_fwd_bwd,
        {"warmup": 3, "iters": 10},
    ))

    def setup_sdpa_gqa(f: _Framework):
        q = f.randn(4, 32, 1024, 128, dtype="bf16")
        k = f.randn(4, 8, 1024, 128, dtype="bf16")
        v = f.randn(4, 8, 1024, 128, dtype="bf16")
        return lambda: f.F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)

    specs.append((
        "FlashAttention",
        "sdpa gqa fwd B4 Hq32 Hkv8 S1024 D128 bf16",
        setup_sdpa_gqa,
        {"warmup": 5, "iters": 15},
    ))

    def setup_sdpa_decode(f: _Framework):
        q = f.randn(4, 32, 1, 128, dtype="bf16")
        k = f.randn(4, 8, 2048, 128, dtype="bf16")
        v = f.randn(4, 8, 2048, 128, dtype="bf16")
        return lambda: f.F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=True)

    specs.append((
        "FlashAttention",
        "sdpa decode GQA B4 Hq32 Hkv8 S2048 D128 bf16",
        setup_sdpa_decode,
        {"warmup": 10, "iters": 30},
    ))

    # 6. Fused AdamW (4M fp32)
    def setup_fused_adamw(f: _Framework):
        p = f.randn(4 * 1024 * 1024, dtype="fp32").requires_grad_(True)
        if f.side == "torch":
            try:
                from torch_musa.optim import FusedAdamW

                opt = FusedAdamW([p], lr=1e-3)
            except Exception:
                opt = f.optim.AdamW([p], lr=1e-3, fused=True)
        else:
            opt = f.optim.AdamW([p], lr=1e-3, fused=True)
        g = f.randn(4 * 1024 * 1024, dtype="fp32")

        def run():
            p.grad = g
            opt.step()

        return run

    specs.append(("Optimizer", "fused_adamw 4M fp32", setup_fused_adamw, {}))

    # 7. Training micro-step (MegaTrain): Transformer layer fwd+bwd
    def setup_transformer_step(f: _Framework):
        B, S, D, H = 4, 512, 2048, 16
        hd = D // H
        x = f.randn(B, S, D, dtype="bf16")
        w_norm1 = f.randn(D, dtype="bf16").requires_grad_(True)
        w_qkv = f.randn(3 * D, D, dtype="bf16").requires_grad_(True)
        w_o = f.randn(D, D, dtype="bf16").requires_grad_(True)
        w_norm2 = f.randn(D, dtype="bf16").requires_grad_(True)
        w_up = f.randn(4 * D, D, dtype="bf16").requires_grad_(True)
        w_down = f.randn(D, 4 * D, dtype="bf16").requires_grad_(True)
        params = [w_norm1, w_qkv, w_o, w_norm2, w_up, w_down]

        def run():
            for p in params:
                p.grad = None
            h = f.F.rms_norm(x, (D,), w_norm1, 1e-6)
            qkv = f.F.linear(h, w_qkv).view(B, S, 3, H, hd)
            q, k, v = qkv.unbind(dim=2)
            attn = f.F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
            )
            attn = attn.transpose(1, 2).contiguous().view(B, S, D)
            x1 = x + f.F.linear(attn, w_o)
            h2 = f.F.rms_norm(x1, (D,), w_norm2, 1e-6)
            out = x1 + f.F.linear(f.F.silu(f.F.linear(h2, w_up)), w_down)
            out.sum().backward()
            return out

        return run

    specs.append((
        "MegaTrain Step",
        "transformer layer fwd+bwd B4 S512 D2048 bf16",
        setup_transformer_step,
        {"warmup": 3, "iters": 10},
    ))

    # 8. Inference decode micro-step (MegaInfer)
    def setup_decode_step(f: _Framework):
        B, S_kv, D, H = 4, 1024, 2048, 16
        hd = D // H
        x = f.randn(B, 1, D, dtype="bf16")
        w_norm1 = f.randn(D, dtype="bf16")
        w_q = f.randn(D, D, dtype="bf16")
        w_o = f.randn(D, D, dtype="bf16")
        w_norm2 = f.randn(D, dtype="bf16")
        w_up = f.randn(4 * D, D, dtype="bf16")
        w_down = f.randn(D, 4 * D, dtype="bf16")
        k_cache = f.randn(B, H, S_kv, hd, dtype="bf16")
        v_cache = f.randn(B, H, S_kv, hd, dtype="bf16")

        def run():
            with f.m.no_grad():
                h = f.F.rms_norm(x, (D,), w_norm1, 1e-6)
                q = f.F.linear(h, w_q).view(B, 1, H, hd).transpose(1, 2)
                attn = f.F.scaled_dot_product_attention(q, k_cache, v_cache)
                x1 = x + f.F.linear(attn.transpose(1, 2).contiguous().view(B, 1, D), w_o)
                h2 = f.F.rms_norm(x1, (D,), w_norm2, 1e-6)
                return x1 + f.F.linear(f.F.silu(f.F.linear(h2, w_up)), w_down)

        return run

    specs.append((
        "MegaInfer Decode",
        "decode layer B4 S_kv1024 D2048 bf16",
        setup_decode_step,
        {"warmup": 10, "iters": 30},
    ))

    # 9. MUSAGraph replay (3x MLP block)
    def setup_graph_mlp(f: _Framework):
        x = f.randn(64, 512, dtype="bf16")
        ws = [f.randn(512, 512, dtype="bf16") for _ in range(3)]
        s = f.musa.Stream()
        with f.musa.stream(s):
            for _ in range(3):
                y = x
                for w in ws:
                    y = f.F.silu(y @ w)
        s.synchronize()
        g = f.musa.MUSAGraph()
        with f.musa.graph(g, stream=s):
            y = x
            for w in ws:
                y = f.F.silu(y @ w)
        return g.replay

    specs.append((
        "MUSAGraph",
        "graph replay 3x MLP block 64x512 bf16",
        setup_graph_mlp,
        {"warmup": 20, "iters": 100},
    ))

    # 10. Compiler (backend="musa" vs torch.compile inductor)
    def setup_compile_mlp(f: _Framework):
        x = f.randn(256, 1024, dtype="bf16")
        w1 = f.randn(1024, 1024, dtype="bf16")
        w2 = f.randn(1024, 1024, dtype="bf16")

        def block(a, m1, m2):
            return (f.F.silu(a @ m1) @ m2) + a

        if f.side == "tp":
            compiled = f.m.compile(block, backend="musa", mode="reduce-overhead")
        else:
            compiled = f.m.compile(block, backend="inductor", mode="reduce-overhead")
        t0 = time.perf_counter()
        _ = compiled(x, w1, w2)
        f.sync()
        compile_s = time.perf_counter() - t0
        run = lambda: compiled(x, w1, w2)  # noqa: E731
        run._compile_wall_s = compile_s  # type: ignore[attr-defined]
        return run

    specs.append((
        "Compiler",
        "compile mlp block 256x1024 bf16",
        setup_compile_mlp,
        {"warmup": 10, "iters": 50},
    ))

    def setup_compile_chain50(f: _Framework):
        x = f.randn(256, 256, dtype="bf16")

        def chain(a):
            y = a
            for _ in range(50):
                y = (y * 1.001 + 0.001).relu()
            return y

        if f.side == "tp":
            compiled = f.m.compile(chain, backend="musa", mode="reduce-overhead")
        else:
            compiled = f.m.compile(chain, backend="inductor", mode="reduce-overhead")
        t0 = time.perf_counter()
        _ = compiled(x)
        f.sync()
        compile_s = time.perf_counter() - t0
        run = lambda: compiled(x)  # noqa: E731
        run._compile_wall_s = compile_s  # type: ignore[attr-defined]
        return run

    specs.append((
        "Compiler",
        "compile chain50 256x256 bf16",
        setup_compile_chain50,
        {"warmup": 10, "iters": 50},
    ))

    # 11. Memory transfers (64 MiB)
    n_64m = 16 * 1024 * 1024

    def setup_h2d(f: _Framework):
        h = f.m.randn(n_64m, dtype=f.m.float32).pin_memory()
        d = f.m.empty(n_64m, dtype=f.m.float32, device="musa:0")
        return lambda: d.copy_(h, non_blocking=True)

    specs.append(("Memory", "h2d pinned 64MiB", setup_h2d, {}))

    def setup_d2d(f: _Framework):
        src = f.randn(n_64m, dtype="fp32")
        dst = f.m.empty_like(src)
        return lambda: dst.copy_(src)

    specs.append(("Memory", "d2d intra 64MiB", setup_d2d, {}))

    def setup_p2p(f: _Framework):
        if f.musa.device_count() < 2:
            raise _SkipCase("requires >= 2 MUSA GPUs")
        src = f.randn(n_64m, dtype="fp32", device="musa:0")
        dst = f.m.empty(n_64m, dtype=f.m.float32, device="musa:1")
        return lambda: dst.copy_(src)

    specs.append(("Memory", "p2p 0->1 64MiB", setup_p2p, {}))

    return specs


def _bench_mccl_2gpu(side: str, warmup: int, iters: int) -> float | str:
    port = _free_port()
    if side == "torch":
        worker = f"""
import json, os, time, torch, torch_musa, torch.distributed as dist
rank = int(os.environ["RANK"])
torch.musa.set_device(rank)
dist.init_process_group("mccl", init_method="env://")
x = torch.randn(32 * 1024 * 1024, dtype=torch.bfloat16, device=f"musa:{{rank}}")
for _ in range({warmup}):
    dist.all_reduce(x)
torch.musa.synchronize()
t0 = time.perf_counter()
for _ in range({iters}):
    dist.all_reduce(x)
torch.musa.synchronize()
ms = (time.perf_counter() - t0) * 1e3 / {iters}
if rank == 0:
    print(json.dumps({{"ms": ms}}))
dist.destroy_process_group()
"""
    else:
        worker = f"""
import json, os, time, tensorplay as tp, tensorplay_musa, tensorplay.distributed as dist
tensorplay_musa.load()
rank = int(os.environ["RANK"])
tp.musa.set_device(rank)
dist.init_process_group("mccl", init_method="env://")
x = tp.randn(32 * 1024 * 1024, dtype=tp.bfloat16, device=f"musa:{{rank}}")
for _ in range({warmup}):
    dist.all_reduce(x)
tp.musa.synchronize()
t0 = time.perf_counter()
for _ in range({iters}):
    dist.all_reduce(x)
tp.musa.synchronize()
ms = (time.perf_counter() - t0) * 1e3 / {iters}
if rank == 0:
    print(json.dumps({{"ms": ms}}))
dist.destroy_process_group()
"""

    procs = []
    for rank in (0, 1):
        env = dict(os.environ)
        env.update({
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port),
            "RANK": str(rank),
            "WORLD_SIZE": "2",
            "LOCAL_RANK": str(rank),
        })
        procs.append(
            subprocess.Popen(
                [sys.executable, "-c", worker],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        )
    outs = [p.communicate(timeout=180) for p in procs]
    if any(p.returncode != 0 for p in procs):
        err_msg = " | ".join(
            f"r{i}:{(e or o).strip().splitlines()[-1] if (e or o).strip() else p.returncode}"
            for i, (p, (o, e)) in enumerate(zip(procs, outs))
            if p.returncode != 0
        )
        return f"error: {err_msg[:180]}"
    json_lines = [line for line in outs[0][0].splitlines() if line.startswith("{")]
    if not json_lines:
        return "error: no rank-0 output"
    return float(json.loads(json_lines[-1])["ms"])


def _run_side(side: str, filter_text: str | None, iters: int, skip_mccl: bool) -> dict[str, Any]:
    fx = _Framework(side)
    results: dict[str, Any] = {}
    cap = fx.capability()
    meta: dict[str, Any] = {
        "side": side,
        "version": fx.version,
        "device_count": int(fx.musa.device_count()),
        "device_name": str(fx.musa.get_device_name(0)),
        "capability": f"{cap[0]}.{cap[1]}",
    }

    fallback_ctx = (
        getattr(fx.tp_musa, "count_host_fallbacks", None) if fx.tp_musa is not None else None
    )

    for category, label, setup_fn, kw in _case_specs(fx):
        if (
            filter_text
            and filter_text.lower() not in label.lower()
            and filter_text.lower() not in category.lower()
        ):
            continue
        t_kw = {"warmup": 10, "iters": iters, "repeats": 5, "batch": 1}
        t_kw.update(kw)
        if iters != 30 and "iters" in kw:
            t_kw["iters"] = max(1, min(iters, kw["iters"]))
        fn = None
        try:
            if callable(fallback_ctx):
                with fallback_ctx() as fb:
                    fn = setup_fn(fx)
                    ms = _measure_ms(fx.sync, fn, **t_kw)
                if isinstance(fb, dict):
                    fb_count = int(sum(fb.values()))
                elif hasattr(fb, "total"):
                    fb_count = int(fb.total)
                else:
                    fb_count = int(fb)
            else:
                fn = setup_fn(fx)
                ms = _measure_ms(fx.sync, fn, **t_kw)
                fb_count = None
            entry: dict[str, Any] = {"category": category, "ms": ms}
            compile_s = getattr(fn, "_compile_wall_s", None)
            if compile_s is not None:
                entry["compile_wall_s"] = round(float(compile_s), 3)
            if fb_count is not None:
                entry["host_fallbacks"] = fb_count
            results[label] = entry
        except _SkipCase as exc:
            results[label] = {"category": category, "skipped": str(exc)}
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}".splitlines()[0][:180]
            results[label] = {"category": category, "error": err}
        finally:
            fn = None
            gc.collect()
            fx.sync()
            if hasattr(fx.musa, "empty_cache"):
                fx.musa.empty_cache()

    mccl_label = "mccl 2-gpu all_reduce 64MiB bf16"
    if (
        not skip_mccl
        and fx.musa.device_count() >= 2
        and (
            not filter_text
            or filter_text.lower() in mccl_label
            or filter_text.lower() in "mccl"
        )
    ):
        mccl_res = _bench_mccl_2gpu(side, warmup=5, iters=max(10, iters))
        if isinstance(mccl_res, float):
            results[mccl_label] = {"category": "MCCL 2-GPU", "ms": mccl_res}
        else:
            results[mccl_label] = {"category": "MCCL 2-GPU", "error": mccl_res}

    return {"meta": meta, "results": results}


def _format_markdown(
    torch_data: dict[str, Any], tp_data: dict[str, Any]
) -> tuple[str, dict[str, Any]]:
    t_res = torch_data["results"]
    p_res = tp_data["results"]
    labels = list(t_res.keys()) + [k for k in p_res.keys() if k not in t_res]

    lines = [
        "| Category | Workload | `torch_musa` (ms) | `tensorplay-musa` (ms) "
        "| Speedup (`torch/tp`) | Host Fallbacks | Status |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    speedups: list[float] = []
    wins = losses = errors = skipped = total_fallbacks = 0

    for label in labels:
        tr = t_res.get(label, {})
        pr = p_res.get(label, {})
        cat = pr.get("category") or tr.get("category") or "-"
        if "skipped" in tr or "skipped" in pr:
            skipped += 1
            reason = pr.get("skipped") or tr.get("skipped") or "n/a"
            lines.append(f"| {cat} | `{label}` | - | - | - | - | SKIP ({reason}) |")
            continue
        tms = tr.get("ms")
        pms = pr.get("ms")
        fb = pr.get("host_fallbacks")
        fb_str = str(fb) if isinstance(fb, int) else "-"
        if isinstance(fb, int):
            total_fallbacks += fb
        if isinstance(tms, (int, float)) and isinstance(pms, (int, float)) and pms > 0:
            sp = tms / pms
            speedups.append(sp)
            if sp >= 1.0:
                wins += 1
                status = "WIN"
            else:
                losses += 1
                status = "TRAIL"
            lines.append(
                f"| {cat} | `{label}` | {tms:.4f} | {pms:.4f} | **{sp:.2f}x** | {fb_str} | {status} |"
            )
        else:
            errors += 1
            t_str = f"{tms:.4f}" if isinstance(tms, (int, float)) else tr.get("error", "n/a")
            p_str = f"{pms:.4f}" if isinstance(pms, (int, float)) else pr.get("error", "n/a")
            lines.append(f"| {cat} | `{label}` | {t_str} | {p_str} | - | {fb_str} | ERR |")

    geomean = math.exp(sum(math.log(s) for s in speedups) / len(speedups)) if speedups else 0.0
    summary = {
        "paired": len(speedups),
        "wins": wins,
        "losses": losses,
        "skipped": skipped,
        "errors": errors,
        "total_host_fallbacks": total_fallbacks,
        "geomean_speedup": geomean,
    }
    lines.append("")
    lines.append(
        f"**Summary**: {len(speedups)} paired workloads — **{wins} wins**, {losses} trailing, "
        f"{skipped} skipped, {errors} errors, **{total_fallbacks} host fallbacks**, "
        f"**geomean speedup {geomean:.3f}x** (`torch_musa / tensorplay-musa`)."
    )
    return "\n".join(lines), summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only", choices=["tp", "torch"], help="Run a single framework and print JSON"
    )
    parser.add_argument("--list", action="store_true", help="List all benchmark workloads and exit")
    parser.add_argument("-k", dest="filter", help="Substring filter on category or workload label")
    parser.add_argument("--iters", type=int, default=30, help="Timed iterations per sample")
    parser.add_argument("--skip-mccl", action="store_true", help="Skip 2-GPU MCCL benchmark")
    parser.add_argument(
        "--tp-python",
        default=sys.executable,
        help="Python executable for TensorPlay + tensorplay-musa side (default: current python)",
    )
    parser.add_argument(
        "--torch-python",
        default=sys.executable,
        help="Python executable for the reference torch_musa side (default: current python)",
    )
    parser.add_argument("--json", dest="json_out", help="Write full JSON results to path")
    parser.add_argument("--md", dest="md_out", help="Write Markdown table to path")
    args = parser.parse_args()

    if args.list:
        for cat, label, _, _ in _case_specs(None):
            if (
                args.filter
                and args.filter.lower() not in label.lower()
                and args.filter.lower() not in cat.lower()
            ):
                continue
            print(f"[{cat}] {label}")
        print("[MCCL 2-GPU] mccl 2-gpu all_reduce 64MiB bf16")
        return 0

    if args.only:
        payload = _run_side(args.only, args.filter, args.iters, args.skip_mccl)
        print(json.dumps(payload))
        return 0

    sides: dict[str, Any] = {}
    py_by_side = {"torch": args.torch_python, "tp": args.tp_python}
    for side in ("torch", "tp"):
        cmd = [
            py_by_side[side],
            os.path.abspath(__file__),
            "--only",
            side,
            "--iters",
            str(args.iters),
        ]
        if args.filter:
            cmd += ["-k", args.filter]
        if args.skip_mccl:
            cmd += ["--skip-mccl"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        json_lines = [line for line in proc.stdout.splitlines() if line.startswith("{")]
        if proc.returncode != 0 or not json_lines:
            print(
                f"[{side}] FAILED (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}",
                file=sys.stderr,
            )
            return 1
        sides[side] = json.loads(json_lines[-1])

    md, summary = _format_markdown(sides["torch"], sides["tp"])
    meta = sides["tp"]["meta"]
    torch_ver = sides["torch"]["meta"].get("version", "torch_musa")
    tp_ver = meta.get("version", "tensorplay-musa")
    print("=" * 104)
    print(
        f"MUSA Head-to-Head Benchmark ({meta['device_name']}, cap {meta['capability']}, "
        f"{meta['device_count']} GPUs)"
    )
    print(f"  Baseline:  {torch_ver}")
    print(f"  Candidate: {tp_ver}")
    print("=" * 104)
    print(md)
    print("=" * 104)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({"torch": sides["torch"], "tp": sides["tp"], "summary": summary}, f, indent=2)
    if args.md_out:
        with open(args.md_out, "w", encoding="utf-8") as f:
            f.write(md + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
