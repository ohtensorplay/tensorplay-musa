"""MUSA STAX Compiler Backend, Auto-Fusion Passes, Autotuning & MUSA Graphs.

Provides:
- `triton_musa_available()` / `stax_musa_available()`: real runtime availability checks.
- `musa_stax_backend`: FX graph compiler backend for MUSA (`lowers_operator_graphs = True`,
  `supports_symbolic_shapes = True`) supporting:
  1. GEMM & Conv2d (+ bias + arbitrary pointwise epilogue) fusion & hardware autotuning.
  2. Row Norm / Softmax (`softmax`, `log_softmax`, `_softmax_backward_data`,
     `_log_softmax_backward_data`, `layer_norm`, `native_layer_norm`, `rms_norm`)
     fusion with prologue & epilogue ops.
  3. General Reduction (`sum`, `mean`, `amax`, `amin`, `prod`) fusion with prologue
     & epilogue ops.
  4. Maximal Pointwise DAG fusion with 128-bit vectorized fast paths, zero-copy
     strided & broadcast indexing, mixed dtypes, multi-output fusion, dynamic
     `SymInt` scalar args, and autograd backward ops.
- `musagraphs_backend` / `musa_stax_graphs_backend`: MUSA Graph capture & replay.
- `register()`: wires `"stax"` (MUSA-aware dispatch preserving CPU `stax`),
  `"musa_stax"`, `"musagraphs"`, and `"musa_stax_graphs"`.
"""

from __future__ import annotations

import ctypes
import importlib.util
import operator
import os
import sys
import types
from typing import Any, Callable

import tensorplay as tp
from tensorplay.graph import GraphModule
from tensorplay.graph.node import Node

fx = types.SimpleNamespace(Node=Node, GraphModule=GraphModule)

from . import _stax_autotune as _at
from . import _stax_codegen as _cg
from . import _stax_musa
from . import _triton_bridge

# ---------------------------------------------------------------------------
# 1. Availability & Registry Dispatch
# ---------------------------------------------------------------------------


def triton_musa_available() -> bool:
    """Return True if Triton-MUSA (`mtgpu`) is available natively or via the
    cross-Python compiler bridge (with native CPython `.mubin` launch).
    """
    return _triton_bridge.is_triton_musa_available()


def triton_musa_mode() -> str:
    """Return `"native"`, `"bridge"`, or `"unavailable"` for Triton-MUSA."""
    return _triton_bridge.triton_musa_mode()


def stax_musa_available() -> bool:
    """Return True if MUSA STAX compilation (Triton-MUSA or experimental `.mu` JIT) is available."""
    try:
        return bool(tp.musa.is_available())
    except Exception:
        return False


def _ensure_stax_cpu_importable() -> None:
    """Guard against upstream `triton_helpers.py` crashing at import time when
    `triton_compat.triton` / `tl` are None (e.g. ABI-mismatched system Triton).
    Restores `triton_compat.triton` and `triton_compat.tl` after import.
    """
    if "tensorplay.compiler.backends.stax.runtime.triton_helpers" in sys.modules:
        return
    try:
        from tensorplay.compiler.backends.stax.runtime import triton_compat
    except Exception:
        return

    if getattr(triton_compat, "KernelInterface", None) is None:
        triton_compat.KernelInterface = object

    if getattr(triton_compat, "triton", None) is not None:
        return

    class _DummyTriton:
        @staticmethod
        def jit(fn=None, **kwargs):
            if fn is None:
                return lambda f: f
            return fn

    class _DummyTL:
        @staticmethod
        def constexpr(val):
            return val

        def __getattr__(self, name):
            return lambda *a, **kw: None

    saved_triton = triton_compat.triton
    saved_tl = triton_compat.tl
    saved_ki = getattr(triton_compat, "KernelInterface", None)
    triton_compat.triton = _DummyTriton()
    triton_compat.tl = _DummyTL()
    if saved_ki is None:
        triton_compat.KernelInterface = object
    try:
        import tensorplay.compiler.backends.stax.runtime.triton_helpers  # noqa: F401
        import tensorplay.compiler.backends.stax.runtime.triton_heuristics  # noqa: F401
        import tensorplay.compiler.backends.stax.graph_lowering  # noqa: F401
        import tensorplay.compiler.backends.stax.backend  # noqa: F401
    except Exception:
        pass
    finally:
        triton_compat.triton = saved_triton
        triton_compat.tl = saved_tl
        if saved_ki is None:
            triton_compat.KernelInterface = saved_ki


def _has_musa_inputs(gm: Any, example_inputs: Any) -> bool:
    def _check(obj: Any) -> bool:
        if isinstance(obj, tp.Tensor):
            return getattr(obj.device, "type", "") == "musa"
        if isinstance(obj, (tuple, list)):
            return any(_check(x) for x in obj)
        if isinstance(obj, dict):
            return any(_check(v) for v in obj.values())
        return False

    if _check(example_inputs):
        return True
    graph = getattr(gm, "graph", None)
    if graph is not None:
        for n in graph.nodes:
            val = n.meta.get("val") if hasattr(n, "meta") else None
            if hasattr(val, "device") and getattr(val.device, "type", "") == "musa":
                return True
    return False


# ---------------------------------------------------------------------------
# 2. FX Node Metadata & Geometry Helpers
# ---------------------------------------------------------------------------


def _node_val(node: fx.Node) -> Any:
    return node.meta.get("val") if hasattr(node, "meta") else None


def _is_musa_tensor_val(val: Any) -> bool:
    if val is None:
        return False
    dev = getattr(val, "device", None)
    dt = getattr(val, "dtype", None)
    return (
        dev is not None
        and getattr(dev, "type", "") in ("musa", "meta")
        and dt in _cg.DTYPE_TO_CODE
    )


def _node_is_musa_tensor(node: fx.Node) -> bool:
    return _is_musa_tensor_val(_node_val(node))


def _node_dcode(node: fx.Node) -> int | None:
    val = _node_val(node)
    dt = getattr(val, "dtype", None)
    return _cg.DTYPE_TO_CODE.get(dt)


def _node_ndim(node: fx.Node) -> int | None:
    val = _node_val(node)
    sh = getattr(val, "shape", None)
    return len(sh) if sh is not None else None


def _is_scalar_const(x: Any) -> bool:
    return isinstance(x, (bool, int, float))


def _is_symint_node(x: Any) -> bool:
    """Return True if FX Node `x` represents a scalar int/float (e.g. sym_size.int)."""
    if not isinstance(x, fx.Node):
        return False
    val = _node_val(x)
    if val is None:
        return _cg.op_base_name(x.target) == "sym_size"
    return not hasattr(val, "shape")


def _to_float_scalar(v: Any) -> float:
    return float(v)


def _broadcast_runtime_shapes(tensors: list[tp.Tensor]) -> tuple[int, ...]:
    shapes = [tuple(int(d) for d in t.shape) for t in tensors]
    out = _cg.broadcast_shapes(shapes)
    if out is None:
        raise ValueError(f"Cannot broadcast MUSA tensor shapes: {shapes}")
    return out


def _pad_and_coalesce(
    tensors: list[tp.Tensor], out_shape: tuple[int, ...]
) -> tuple[bool, int, list[int], list[list[int]]]:
    """Check if all tensors are same-shape contiguous, else coalesce N-D strides."""
    all_contig = all(
        tuple(int(d) for d in t.shape) == out_shape and t.is_contiguous()
        for t in tensors
    )
    if all_contig:
        return True, 1, [int(tp.Size(out_shape).numel()) if out_shape else 1], []
    stride_lists = [
        _cg.aligned_strides(
            tuple(int(d) for d in t.shape),
            tuple(int(s) for s in t.stride()),
            out_shape,
        )
        for t in tensors
    ]
    c_sizes, c_strides = _cg.coalesce_dims(list(out_shape), stride_lists)
    if not c_sizes:
        c_sizes = [1]
        c_strides = [[0] for _ in tensors]
    return False, len(c_sizes), c_sizes, c_strides


def _norm_dim(dim: int, ndim: int) -> int:
    return dim + ndim if dim < 0 else dim


# ---------------------------------------------------------------------------
# 3. Pointwise DAG Extraction & Runtime Launcher
# ---------------------------------------------------------------------------


def _build_pointwise_ir_for_subgraph(
    nodes: list[fx.Node],
    external_inputs: list[fx.Node],
    external_scalars: list[fx.Node],
    output_nodes: list[fx.Node],
) -> tuple[
    tuple[int, ...],
    tuple[int, ...],
    int,
    list[tuple[str, list[tuple[str, Any]], dict[str, Any]]],
    tuple[int, ...],
]:
    """Compile a list of topologically ordered pointwise FX nodes into `_stax_codegen` IR."""
    in_map: dict[fx.Node, int] = {n: i for i, n in enumerate(external_inputs)}
    sc_map: dict[fx.Node, int] = {n: i for i, n in enumerate(external_scalars)}
    tmp_map: dict[fx.Node, int] = {}
    ops_ir: list[tuple[str, list[tuple[str, Any]], dict[str, Any]]] = []

    for node in nodes:
        parsed = _cg.canonical_pointwise_op(node)
        if parsed is None:
            raise ValueError(f"Non-pointwise node in subgraph: {node}")
        op_name, meta = parsed
        arg_refs: list[tuple[str, Any]] = []
        for a in node.args:
            if isinstance(a, fx.Node):
                if a in tmp_map:
                    arg_refs.append(("tmp", tmp_map[a]))
                elif a in in_map:
                    arg_refs.append(("in", in_map[a]))
                elif a in sc_map:
                    arg_refs.append(("scalar", sc_map[a]))
                else:
                    raise ValueError(f"Unmapped FX arg {a} in pointwise subgraph")
            elif _is_scalar_const(a):
                arg_refs.append(("const", float(a)))
            else:
                # e.g. dtype arg in `to.dtype(x, dtype)` — skip if handled in meta
                if op_name == "to_dtype" and len(arg_refs) == 1:
                    continue
                raise ValueError(f"Unsupported arg {a!r} in {op_name}")
        tmp_idx = len(ops_ir)
        ops_ir.append((op_name, arg_refs, meta))
        tmp_map[node] = tmp_idx

    in_dcodes = tuple(_node_dcode(n) or 0 for n in external_inputs)
    out_dcodes = tuple(_node_dcode(n) or 0 for n in output_nodes)
    out_tmp_indices = tuple(tmp_map[n] for n in output_nodes)
    return in_dcodes, out_dcodes, len(external_scalars), ops_ir, out_tmp_indices


def _make_pointwise_runner(
    fn: Any,
    out_dtypes: tuple[Any, ...],
    num_inputs: int,
    num_scalars: int,
) -> Callable[..., Any]:
    """Return a runtime launcher callable(*inputs_and_scalars)."""
    num_outputs = len(out_dtypes)

    def _run(*args: Any) -> Any:
        tensors: list[tp.Tensor] = list(args[:num_inputs])
        scalars: list[float] = [_to_float_scalar(s) for s in args[num_inputs : num_inputs + num_scalars]]
        out_shape = _broadcast_runtime_shapes(tensors)
        n = 1
        for d in out_shape:
            n *= d
        dev = tensors[0].device
        dev_idx = dev.index or 0
        outs = [tp.empty(out_shape, dtype=dt, device=dev) for dt in out_dtypes]

        if n == 0:
            return outs[0] if num_outputs == 1 else tuple(outs)

        is_contig, ndim, c_sizes, c_strides = _pad_and_coalesce(tensors, out_shape)
        if ndim > _cg.MAX_DIMS:
            # Materialize contiguous inputs if rank > MAX_DIMS after coalescing
            tensors = [t.expand(out_shape).contiguous() for t in tensors]
            is_contig, ndim, c_sizes, c_strides = True, 1, [n], []

        sizes_arr = (ctypes.c_int64 * ndim)(*c_sizes)
        if is_contig:
            strides_arr = (ctypes.c_int64 * 1)(0)
        else:
            flat_strides: list[int] = []
            for s_list in c_strides:
                flat_strides.extend(s_list)
            strides_arr = (ctypes.c_int64 * len(flat_strides))(*flat_strides)

        sc_arr = (ctypes.c_double * max(1, num_scalars))(*(scalars or [0.0]))
        out_ptrs = (ctypes.c_size_t * num_outputs)(*(int(o.data_ptr()) for o in outs))
        in_ptrs = (ctypes.c_size_t * num_inputs)(*(int(t.data_ptr()) for t in tensors))
        stream = ctypes.c_void_p(int(tp.musa.current_stream(dev_idx).musa_stream))

        rc = fn(
            n,
            1 if is_contig else 0,
            ndim,
            sizes_arr,
            strides_arr,
            sc_arr,
            out_ptrs,
            in_ptrs,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"MUSA fused pointwise kernel failed with error {rc}")
        return outs[0] if num_outputs == 1 else tuple(outs)

    return _run


def _can_fuse_pointwise_node(node: fx.Node) -> bool:
    if node.op not in ("call_function", "call_method"):
        return False
    if _cg.canonical_pointwise_op(node) is None:
        return False
    if not _node_is_musa_tensor(node):
        return False
    for a in node.args:
        if isinstance(a, fx.Node):
            if not (_node_is_musa_tensor(a) or _is_symint_node(a)):
                return False
        elif _is_scalar_const(a):
            continue
        elif _cg.op_base_name(node.target) in ("to", "_to_copy"):
            continue
        else:
            return False
    return True


def _fuse_pointwise_subgraphs(
    gm: fx.GraphModule, stats: dict[str, int]
) -> None:
    """Partition maximal connected pointwise DAGs (including multi-output, strided,
    broadcast, mixed-dtype, and dynamic SymInt scalars) into fused `.mu` kernels.
    """
    graph = gm.graph
    nodes = list(graph.nodes)
    visited: set[fx.Node] = set()

    for start_node in nodes:
        if start_node in visited or not _can_fuse_pointwise_node(start_node):
            continue

        # Grow a connected convex pointwise cluster forward along users
        cluster: list[fx.Node] = [start_node]
        cluster_set: set[fx.Node] = {start_node}
        visited.add(start_node)

        changed = True
        while changed:
            changed = False
            for cand in list(graph.nodes):
                if cand in cluster_set or cand in visited:
                    continue
                if not _can_fuse_pointwise_node(cand):
                    continue
                # Must depend on at least one node in cluster, and have no cycle
                # (all node args of cand that are in cluster are already before cand;
                # we also ensure no external path from cluster -> non-cluster -> cand)
                tensor_args = [a for a in cand.args if isinstance(a, fx.Node) and _node_is_musa_tensor(a)]
                if not any(a in cluster_set for a in tensor_args):
                    continue
                # Check broadcast rank/shape compatibility isn't violated by scalar-like tensors
                cluster.append(cand)
                cluster_set.add(cand)
                visited.add(cand)
                changed = True

        # Topologically order cluster according to graph order
        order_idx = {n: i for i, n in enumerate(graph.nodes)}
        cluster.sort(key=lambda n: order_idx[n])

        # Verify convexity: no node outside cluster lies on a path between two cluster nodes
        # Simple check: for every node in cluster, any dependency that is also a descendant of
        # another cluster node must be in cluster. Since we greedily added forward, check if
        # any cluster node's arg is not in cluster_set and is reachable from cluster_set.
        # Safe pruning: if a cluster node has an arg produced AFTER the first cluster node that
        # isn't in cluster_set, only include it if it doesn't depend on earlier cluster nodes.
        # Even simpler: check reachability from cluster_set via non-cluster nodes.
        non_cluster_reachable: set[fx.Node] = set()
        queue = [
            u
            for cn in cluster
            for u in cn.users
            if u not in cluster_set
        ]
        while queue:
            cur = queue.pop()
            if cur in non_cluster_reachable:
                continue
            non_cluster_reachable.add(cur)
            for u in cur.users:
                if u not in non_cluster_reachable:
                    queue.append(u)

        # Drop any node from cluster that depends on a non_cluster_reachable node
        valid_cluster: list[fx.Node] = []
        valid_set: set[fx.Node] = set()
        for cn in cluster:
            if any(isinstance(a, fx.Node) and a in non_cluster_reachable for a in cn.args):
                visited.discard(cn)
                continue
            # Also drop if any tensor arg was dropped from cluster and is reachable
            if any(isinstance(a, fx.Node) and a in cluster_set and a not in valid_set for a in cn.args):
                visited.discard(cn)
                continue
            valid_cluster.append(cn)
            valid_set.add(cn)

        if len(valid_cluster) < 2:
            # Single node — only fuse if it's non-contiguous/broadcast or keep as single op
            continue

        # Collect external tensor inputs, external scalar inputs, and outputs
        ext_tensors: list[fx.Node] = []
        ext_tensor_set: set[fx.Node] = set()
        ext_scalars: list[fx.Node] = []
        ext_scalar_set: set[fx.Node] = set()

        for cn in valid_cluster:
            for a in cn.args:
                if isinstance(a, fx.Node) and a not in valid_set:
                    if _node_is_musa_tensor(a):
                        if a not in ext_tensor_set:
                            ext_tensor_set.add(a)
                            ext_tensors.append(a)
                    elif _is_symint_node(a):
                        if a not in ext_scalar_set:
                            ext_scalar_set.add(a)
                            ext_scalars.append(a)

        outputs = [
            cn
            for cn in valid_cluster
            if any(u not in valid_set for u in cn.users)
        ]
        if not outputs or not ext_tensors:
            continue

        try:
            in_dcodes, out_dcodes, num_sc, ops_ir, out_tmp_indices = _build_pointwise_ir_for_subgraph(
                valid_cluster, ext_tensors, ext_scalars, outputs
            )
            fn = _cg.compile_pointwise_kernel(
                in_dcodes, out_dcodes, num_sc, ops_ir, out_tmp_indices
            )
        except Exception:
            continue

        out_dtypes = tuple(getattr(_node_val(o), "dtype") for o in outputs)
        runner = _make_pointwise_runner(fn, out_dtypes, len(ext_tensors), num_sc)

        last_node = valid_cluster[-1]
        with graph.inserting_after(last_node):
            fused_call = graph.call_function(
                runner, args=tuple(ext_tensors + ext_scalars)
            )
            fused_call.meta["val"] = (
                _node_val(outputs[0])
                if len(outputs) == 1
                else tuple(_node_val(o) for o in outputs)
            )

        if len(outputs) == 1:
            outputs[0].replace_all_uses_with(fused_call)
        else:
            for idx, out_n in enumerate(outputs):
                with graph.inserting_after(fused_call):
                    gi = graph.call_function(operator.getitem, args=(fused_call, idx))
                    gi.meta["val"] = _node_val(out_n)
                out_n.replace_all_uses_with(gi)

        for cn in reversed(valid_cluster):
            if not cn.users:
                graph.erase_node(cn)

        stats["fused_groups"] += 1
        stats["fused_ops"] += len(valid_cluster)


# ---------------------------------------------------------------------------
# 4. General Reduction + Prologue + Epilogue Fusion Pass
# ---------------------------------------------------------------------------

_REDUCTION_NAMES = {"sum", "mean", "amax", "amin", "prod"}


def _parse_reduction_node(node: fx.Node) -> tuple[str, fx.Node, list[int] | None, bool] | None:
    """Return `(red_op, input_node, dims_or_none, keepdim)` or None."""
    if node.op not in ("call_function", "call_method"):
        return None
    name = str(node.target) if node.op == "call_method" else _cg.op_base_name(node.target)
    if name not in _REDUCTION_NAMES:
        return None
    if not _node_is_musa_tensor(node):
        return None
    if not node.args or not isinstance(node.args[0], fx.Node):
        return None
    inp = node.args[0]
    if not _node_is_musa_tensor(inp):
        return None
    kw = dict(node.kwargs or {})
    if kw.get("dtype") is not None:
        return None
    in_dt = getattr(_node_val(inp), "dtype", None)
    out_dt = getattr(_node_val(node), "dtype", None)
    if in_dt not in _cg.DTYPE_TO_CODE or out_dt not in _cg.DTYPE_TO_CODE:
        return None

    dims_raw = kw.get("dim", node.args[1] if len(node.args) >= 2 else None)
    keepdim = bool(kw.get("keepdim", node.args[2] if len(node.args) >= 3 else False))
    if dims_raw is None:
        dims = None
    elif isinstance(dims_raw, int):
        dims = [dims_raw]
    elif isinstance(dims_raw, (list, tuple)) and all(isinstance(d, int) for d in dims_raw):
        dims = list(dims_raw)
    else:
        return None
    return name, inp, dims, keepdim


def _collect_single_use_prologue(
    root_arg: fx.Node,
    max_nodes: int = 8,
) -> list[fx.Node]:
    """Walk backwards from `root_arg` collecting single-user pointwise nodes."""
    pro: list[fx.Node] = []
    cur = root_arg
    while len(pro) < max_nodes:
        if not isinstance(cur, fx.Node) or not _can_fuse_pointwise_node(cur):
            break
        if len(cur.users) != 1:
            break
        pro.append(cur)
        tensor_args = [a for a in cur.args if isinstance(a, fx.Node) and _node_is_musa_tensor(a)]
        if len(tensor_args) != 1:
            # Multi-input pointwise ops can still be in prologue if we stop walking further
            break
        cur = tensor_args[0]
    pro.reverse()
    return pro


def _collect_single_chain_epilogue(
    anchor: fx.Node,
    max_nodes: int = 8,
) -> list[fx.Node]:
    """Walk forward from `anchor` collecting a single-consumer pointwise epilogue chain."""
    epi: list[fx.Node] = []
    cur = anchor
    while len(epi) < max_nodes:
        if len(cur.users) != 1:
            break
        usr = next(iter(cur.users))
        if not _can_fuse_pointwise_node(usr):
            break
        # Reject epilogue ops that would broadcast to a higher rank than anchor
        a_ndim = _node_ndim(cur)
        u_ndim = _node_ndim(usr)
        if a_ndim is None or u_ndim is None or u_ndim > a_ndim:
            break
        epi.append(usr)
        cur = usr
    return epi


def _make_reduction_runner(
    fn: Any,
    dims: list[int] | None,
    keepdim: bool,
    out_dtype: Any,
    num_pro_in: int,
    num_epi_in: int,
    num_scalars: int,
) -> Callable[..., tp.Tensor]:
    def _run(*args: Any) -> tp.Tensor:
        pro_tensors: list[tp.Tensor] = list(args[:num_pro_in])
        epi_tensors: list[tp.Tensor] = list(args[num_pro_in : num_pro_in + num_epi_in])
        scalars: list[float] = [
            _to_float_scalar(s)
            for s in args[num_pro_in + num_epi_in : num_pro_in + num_epi_in + num_scalars]
        ]

        in_shape = _broadcast_runtime_shapes(pro_tensors)
        ndim = len(in_shape)
        if ndim == 0:
            in_shape = (1,)
            ndim = 1
        if dims is None:
            r_axes = list(range(ndim))
        else:
            r_axes = sorted({_norm_dim(d, ndim) for d in dims})
        k_axes = [i for i in range(ndim) if i not in r_axes]

        k_sizes = [in_shape[i] for i in k_axes]
        r_sizes = [in_shape[i] for i in r_axes]
        M = 1
        for d in k_sizes:
            M *= d
        R = 1
        for d in r_sizes:
            R *= d

        if keepdim:
            out_shape = tuple(1 if i in r_axes else in_shape[i] for i in range(ndim))
        else:
            out_shape = tuple(k_sizes)

        dev = pro_tensors[0].device
        dev_idx = dev.index or 0
        out = tp.empty(out_shape, dtype=out_dtype, device=dev)
        if M == 0 or R == 0:
            if out.numel() > 0:
                out.zero_()
            return out

        # Align prologue tensors to in_shape, split into kept vs reduced strides
        p_k_strides: list[list[int]] = []
        p_r_strides: list[list[int]] = []
        for t in pro_tensors:
            st = _cg.aligned_strides(
                tuple(int(d) for d in t.shape),
                tuple(int(s) for s in t.stride()),
                in_shape,
            )
            p_k_strides.append([st[i] for i in k_axes])
            p_r_strides.append([st[i] for i in r_axes])

        # Align epilogue tensors to out_shape (and extract kept strides)
        e_k_strides: list[list[int]] = []
        k_shape = tuple(k_sizes)
        for t in epi_tensors:
            # If keepdim, strip size-1 reduced axes from t if matching out_shape
            t_shape = tuple(int(d) for d in t.shape)
            t_stride = tuple(int(s) for s in t.stride())
            if keepdim and len(t_shape) == ndim:
                st = _cg.aligned_strides(t_shape, t_stride, out_shape)
                e_k_strides.append([st[i] for i in k_axes])
            else:
                st = _cg.aligned_strides(t_shape, t_stride, k_shape)
                e_k_strides.append(st)

        # Coalesce kept dims and reduced dims separately
        c_k_sizes, c_k_all = _cg.coalesce_dims(k_sizes, p_k_strides + e_k_strides)
        c_r_sizes, c_r_all = _cg.coalesce_dims(r_sizes, p_r_strides)
        if not c_r_sizes:
            c_r_sizes = [1]
            c_r_all = [[0] for _ in range(num_pro_in)]

        k_ndim = len(c_k_sizes)
        r_ndim = len(c_r_sizes)

        k_sizes_arr = (ctypes.c_int64 * max(1, k_ndim))(*(c_k_sizes or [1]))
        r_sizes_arr = (ctypes.c_int64 * r_ndim)(*c_r_sizes)

        pk_flat = [s for lst in c_k_all[:num_pro_in] for s in lst]
        pr_flat = [s for lst in c_r_all for s in lst]
        ek_flat = [s for lst in c_k_all[num_pro_in:] for s in lst]

        pk_arr = (ctypes.c_int64 * max(1, len(pk_flat)))(*(pk_flat or [0]))
        pr_arr = (ctypes.c_int64 * max(1, len(pr_flat)))(*(pr_flat or [0]))
        ek_arr = (ctypes.c_int64 * max(1, len(ek_flat)))(*(ek_flat or [0]))
        sc_arr = (ctypes.c_double * max(1, num_scalars))(*(scalars or [0.0]))

        pro_ptrs = (ctypes.c_size_t * num_pro_in)(*(int(t.data_ptr()) for t in pro_tensors))
        epi_ptrs = (ctypes.c_size_t * max(1, num_epi_in))(
            *(int(t.data_ptr()) for t in epi_tensors) if epi_tensors else [0]
        )

        max_parts = 256
        partials = (
            tp.empty((max_parts,), dtype=tp.float32, device=dev)
            if (M == 1 and R >= 8192)
            else None
        )
        part_addr = int(partials.data_ptr()) if partials is not None else 0
        stream = ctypes.c_void_p(int(tp.musa.current_stream(dev_idx).musa_stream))

        rc = fn(
            M,
            R,
            k_ndim,
            r_ndim,
            k_sizes_arr,
            r_sizes_arr,
            pk_arr,
            pr_arr,
            ek_arr,
            sc_arr,
            int(out.data_ptr()),
            part_addr,
            max_parts if partials is not None else 0,
            pro_ptrs,
            epi_ptrs,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"MUSA fused reduction kernel failed with error {rc}")
        return out

    return _run


def _fuse_reductions(gm: fx.GraphModule, stats: dict[str, int]) -> None:
    """Fuse general reductions (`sum`, `mean`, `amax`, `amin`, `prod`) with prologue & epilogue."""
    graph = gm.graph
    for node in list(graph.nodes):
        if node.op not in ("call_function", "call_method") or node not in graph.nodes:
            continue
        parsed = _parse_reduction_node(node)
        if parsed is None:
            continue
        red_op, inp_node, dims, keepdim = parsed

        pro_nodes = _collect_single_use_prologue(inp_node)
        epi_nodes = _collect_single_chain_epilogue(node)

        pro_set = set(pro_nodes)
        epi_set = set(epi_nodes)

        # Build prologue IR
        pro_inputs: list[fx.Node] = []
        pro_in_set: set[fx.Node] = set()
        scalars: list[fx.Node] = []
        sc_map: dict[fx.Node, int] = {}

        if not pro_nodes:
            pro_inputs.append(inp_node)
            pro_in_set.add(inp_node)
        else:
            for pn in pro_nodes:
                for a in pn.args:
                    if isinstance(a, fx.Node) and a not in pro_set:
                        if _node_is_musa_tensor(a) and a not in pro_in_set:
                            pro_in_set.add(a)
                            pro_inputs.append(a)
                        elif _is_symint_node(a) and a not in sc_map:
                            sc_map[a] = len(scalars)
                            scalars.append(a)

        pro_ops_ir: list[tuple[str, list[tuple[str, Any]], dict[str, Any]]] = []
        pro_tmp: dict[fx.Node, int] = {}
        pro_in_map = {n: i for i, n in enumerate(pro_inputs)}
        for pn in pro_nodes:
            op_name, meta = _cg.canonical_pointwise_op(pn)  # type: ignore[misc]
            arg_refs: list[tuple[str, Any]] = []
            for a in pn.args:
                if isinstance(a, fx.Node):
                    if a in pro_tmp:
                        arg_refs.append(("tmp", pro_tmp[a]))
                    elif a in pro_in_map:
                        arg_refs.append(("in", pro_in_map[a]))
                    elif a in sc_map:
                        arg_refs.append(("scalar", sc_map[a]))
                elif _is_scalar_const(a):
                    arg_refs.append(("const", float(a)))
            pro_tmp[pn] = len(pro_ops_ir)
            pro_ops_ir.append((op_name, arg_refs, meta))

        # Build epilogue IR: `node` result is `in_0`, extra external tensors start at `in_1`
        epi_inputs: list[fx.Node] = []
        epi_in_set: set[fx.Node] = set()
        for en in epi_nodes:
            for a in en.args:
                if isinstance(a, fx.Node) and a is not node and a not in epi_set:
                    if _node_is_musa_tensor(a) and a not in epi_in_set:
                        epi_in_set.add(a)
                        epi_inputs.append(a)
                    elif _is_symint_node(a) and a not in sc_map:
                        sc_map[a] = len(scalars)
                        scalars.append(a)

        epi_ops_ir: list[tuple[str, list[tuple[str, Any]], dict[str, Any]]] = []
        epi_tmp: dict[fx.Node, int] = {}
        epi_in_map = {n: i + 1 for i, n in enumerate(epi_inputs)}
        for en in epi_nodes:
            op_name, meta = _cg.canonical_pointwise_op(en)  # type: ignore[misc]
            arg_refs = []
            for a in en.args:
                if isinstance(a, fx.Node):
                    if a is node:
                        arg_refs.append(("in", 0))
                    elif a in epi_tmp:
                        arg_refs.append(("tmp", epi_tmp[a]))
                    elif a in epi_in_map:
                        arg_refs.append(("in", epi_in_map[a]))
                    elif a in sc_map:
                        arg_refs.append(("scalar", sc_map[a]))
                elif _is_scalar_const(a):
                    arg_refs.append(("const", float(a)))
            epi_tmp[en] = len(epi_ops_ir)
            epi_ops_ir.append((op_name, arg_refs, meta))

        out_anchor = epi_nodes[-1] if epi_nodes else node
        out_dcode = _node_dcode(out_anchor)
        if out_dcode is None:
            continue
        pro_in_dcodes = tuple(_node_dcode(n) or 0 for n in pro_inputs)
        epi_in_dcodes = tuple(_node_dcode(n) or 0 for n in epi_inputs)

        try:
            fn = _cg.compile_reduction_kernel(
                red_op,
                pro_in_dcodes,
                pro_ops_ir,
                epi_in_dcodes,
                epi_ops_ir,
                out_dcode,
                len(scalars),
            )
        except Exception:
            continue

        out_dtype = getattr(_node_val(out_anchor), "dtype")
        runner = _make_reduction_runner(
            fn, dims, keepdim, out_dtype, len(pro_inputs), len(epi_inputs), len(scalars)
        )
        with graph.inserting_after(out_anchor):
            fused_call = graph.call_function(
                runner, args=tuple(pro_inputs + epi_inputs + scalars)
            )
            fused_call.meta["val"] = _node_val(out_anchor)
        out_anchor.replace_all_uses_with(fused_call)

        for n in reversed(epi_nodes):
            if not n.users:
                graph.erase_node(n)
        if not node.users:
            graph.erase_node(node)
        for n in reversed(pro_nodes):
            if not n.users:
                graph.erase_node(n)

        stats["fused_groups"] += 1
        stats["fused_ops"] += 1 + len(pro_nodes) + len(epi_nodes)
        stats["reduction_fusions"] = stats.get("reduction_fusions", 0) + 1


# ---------------------------------------------------------------------------
# 5. Row Norm / Softmax + Prologue + Epilogue Fusion Pass
# ---------------------------------------------------------------------------


def _parse_row_norm_softmax_node(
    node: fx.Node,
) -> dict[str, Any] | None:
    """Detect `softmax`, `log_softmax`, `_softmax_backward_data`,
    `_log_softmax_backward_data`, `native_layer_norm`, `layer_norm`, `rms_norm`.
    """
    if node.op not in ("call_function", "call_method"):
        return None
    name = str(node.target) if node.op == "call_method" else _cg.op_base_name(node.target)
    kw = dict(node.kwargs or {})

    if name in ("softmax", "_softmax", "log_softmax", "_log_softmax"):
        if not node.args or not isinstance(node.args[0], fx.Node) or not _node_is_musa_tensor(node.args[0]):
            return None
        inp = node.args[0]
        dim = kw.get("dim", node.args[1] if len(node.args) >= 2 else -1)
        if not isinstance(dim, int):
            return None
        kind = "log_softmax" if "log_softmax" in name else "softmax"
        return {
            "kind": kind,
            "mode": "dim",
            "dim": dim,
            "inputs": [inp],
            "weight": None,
            "bias": None,
            "eps": 0.0,
            "norm_ndim": 1,
            "out_node": node,
            "stat_nodes": [],
        }

    if name in ("_softmax_backward_data", "_log_softmax_backward_data"):
        # (grad_output, output, dim, input_dtype)
        if len(node.args) < 3:
            return None
        grad_out, out_t, dim = node.args[0], node.args[1], node.args[2]
        if not (isinstance(grad_out, fx.Node) and isinstance(out_t, fx.Node)):
            return None
        if not (_node_is_musa_tensor(grad_out) and _node_is_musa_tensor(out_t)):
            return None
        if not isinstance(dim, int):
            return None
        kind = "log_softmax_bwd" if "log_softmax" in name else "softmax_bwd"
        return {
            "kind": kind,
            "mode": "dim",
            "dim": dim,
            "inputs": [grad_out, out_t],
            "weight": None,
            "bias": None,
            "eps": 0.0,
            "norm_ndim": 1,
            "out_node": node,
            "stat_nodes": [],
        }

    if name in ("native_layer_norm", "layer_norm"):
        if not node.args or not isinstance(node.args[0], fx.Node) or not _node_is_musa_tensor(node.args[0]):
            return None
        inp = node.args[0]
        norm_shape = kw.get("normalized_shape", node.args[1] if len(node.args) >= 2 else None)
        if not isinstance(norm_shape, (list, tuple)) or not norm_shape:
            return None
        weight = kw.get("weight", node.args[2] if len(node.args) >= 3 else None)
        bias = kw.get("bias", node.args[3] if len(node.args) >= 4 else None)
        eps = float(kw.get("eps", node.args[4] if len(node.args) >= 5 else 1e-5))
        if weight is not None and not (isinstance(weight, fx.Node) and _node_is_musa_tensor(weight)):
            return None
        if bias is not None and not (isinstance(bias, fx.Node) and _node_is_musa_tensor(bias)):
            return None

        if name == "native_layer_norm":
            # Users are getitem(0)=out, getitem(1)=mean, getitem(2)=rstd
            gi_out = None
            gi_mean = None
            gi_rstd = None
            for u in node.users:
                if u.op == "call_function" and u.target is operator.getitem and len(u.args) == 2:
                    idx = u.args[1]
                    if idx == 0:
                        gi_out = u
                    elif idx == 1:
                        gi_mean = u
                    elif idx == 2:
                        gi_rstd = u
                    else:
                        return None
                else:
                    return None
            if gi_out is None:
                return None
            return {
                "kind": "layer_norm",
                "mode": "norm",
                "dim": -1,
                "inputs": [inp],
                "weight": weight,
                "bias": bias,
                "eps": eps,
                "norm_ndim": len(norm_shape),
                "out_node": gi_out,
                "stat_nodes": [gi_mean, gi_rstd],
                "root_node": node,
            }
        return {
            "kind": "layer_norm",
            "mode": "norm",
            "dim": -1,
            "inputs": [inp],
            "weight": weight,
            "bias": bias,
            "eps": eps,
            "norm_ndim": len(norm_shape),
            "out_node": node,
            "stat_nodes": [],
        }

    if name in ("rms_norm",):
        if not node.args or not isinstance(node.args[0], fx.Node) or not _node_is_musa_tensor(node.args[0]):
            return None
        inp = node.args[0]
        norm_shape = kw.get("normalized_shape", node.args[1] if len(node.args) >= 2 else None)
        if not isinstance(norm_shape, (list, tuple)) or not norm_shape:
            return None
        weight = kw.get("weight", node.args[2] if len(node.args) >= 3 else None)
        eps_arg = kw.get("eps", node.args[3] if len(node.args) >= 4 else 1e-6)
        eps = float(eps_arg) if eps_arg is not None else 1e-6
        if weight is not None and not (isinstance(weight, fx.Node) and _node_is_musa_tensor(weight)):
            return None
        return {
            "kind": "rms_norm",
            "mode": "norm",
            "dim": -1,
            "inputs": [inp],
            "weight": weight,
            "bias": None,
            "eps": eps,
            "norm_ndim": len(norm_shape),
            "out_node": node,
            "stat_nodes": [],
        }

    return None


def _make_row_norm_softmax_runner(
    fn: Any,
    kind: str,
    mode: str,
    dim: int,
    norm_ndim: int,
    eps: float,
    out_dtype: Any,
    has_weight: bool,
    has_bias: bool,
    save_stats: bool,
    num_pro_in: int,
    num_epi_in: int,
    num_scalars: int,
) -> Callable[..., Any]:
    def _run(*args: Any) -> Any:
        idx = 0
        pro_tensors: list[tp.Tensor] = list(args[idx : idx + num_pro_in])
        idx += num_pro_in
        weight = args[idx] if has_weight else None
        if has_weight:
            idx += 1
        bias = args[idx] if has_bias else None
        if has_bias:
            idx += 1
        epi_tensors: list[tp.Tensor] = list(args[idx : idx + num_epi_in])
        idx += num_epi_in
        scalars: list[float] = [_to_float_scalar(s) for s in args[idx : idx + num_scalars]]

        in_shape = _broadcast_runtime_shapes(pro_tensors)
        ndim = len(in_shape)
        if ndim == 0:
            in_shape = (1,)
            ndim = 1

        if mode == "dim":
            d_norm = _norm_dim(dim, ndim)
            r_axes = [d_norm]
            k_axes = [i for i in range(ndim) if i != d_norm]
        else:
            r_axes = list(range(ndim - norm_ndim, ndim))
            k_axes = list(range(0, ndim - norm_ndim))

        k_sizes = [in_shape[i] for i in k_axes]
        r_sizes = [in_shape[i] for i in r_axes]
        M = 1
        for d in k_sizes:
            M *= d
        R = 1
        for d in r_sizes:
            R *= d

        dev = pro_tensors[0].device
        dev_idx = dev.index or 0

        if mode == "dim" and d_norm != ndim - 1:
            # Allocate contiguous in (k_sizes + r_sizes) then movedim(-1, d_norm)
            out_perm = tp.empty(tuple(k_sizes + r_sizes), dtype=out_dtype, device=dev)
            out = out_perm.movedim(-1, d_norm)
            out_buf = out_perm
            out_k_stride = R
            out_r_stride = 1
        else:
            out = tp.empty(in_shape, dtype=out_dtype, device=dev)
            out_buf = out
            out_k_stride = R
            out_r_stride = 1

        stat_shape = tuple(k_sizes) + (1,) * len(r_sizes)
        stat1 = tp.empty(stat_shape, dtype=tp.float32, device=dev) if save_stats else None
        stat2 = tp.empty(stat_shape, dtype=tp.float32, device=dev) if (save_stats and kind == "layer_norm") else None

        if M == 0 or R == 0:
            if save_stats:
                return (out, stat1, stat2) if stat2 is not None else (out, stat1)
            return out

        p_k_strides: list[list[int]] = []
        p_r_strides: list[list[int]] = []
        for t in pro_tensors:
            st = _cg.aligned_strides(
                tuple(int(d) for d in t.shape),
                tuple(int(s) for s in t.stride()),
                in_shape,
            )
            p_k_strides.append([st[i] for i in k_axes])
            p_r_strides.append([st[i] for i in r_axes])

        e_k_strides: list[list[int]] = []
        e_r_strides: list[list[int]] = []
        for t in epi_tensors:
            st = _cg.aligned_strides(
                tuple(int(d) for d in t.shape),
                tuple(int(s) for s in t.stride()),
                in_shape,
            )
            e_k_strides.append([st[i] for i in k_axes])
            e_r_strides.append([st[i] for i in r_axes])

        c_k_sizes, c_k_all = _cg.coalesce_dims(k_sizes, p_k_strides + e_k_strides)
        c_r_sizes, c_r_all = _cg.coalesce_dims(r_sizes, p_r_strides + e_r_strides)
        if not c_r_sizes:
            c_r_sizes = [1]
            c_r_all = [[0] for _ in range(num_pro_in + num_epi_in)]

        k_ndim = len(c_k_sizes)
        r_ndim = len(c_r_sizes)
        k_sizes_arr = (ctypes.c_int64 * max(1, k_ndim))(*(c_k_sizes or [1]))
        r_sizes_arr = (ctypes.c_int64 * r_ndim)(*c_r_sizes)

        pk_flat = [s for lst in c_k_all[:num_pro_in] for s in lst]
        ek_flat = [s for lst in c_k_all[num_pro_in:] for s in lst]
        pr_flat = [s for lst in c_r_all[:num_pro_in] for s in lst]
        er_flat = [s for lst in c_r_all[num_pro_in:] for s in lst]

        pk_arr = (ctypes.c_int64 * max(1, len(pk_flat)))(*(pk_flat or [0]))
        pr_arr = (ctypes.c_int64 * max(1, len(pr_flat)))(*(pr_flat or [0]))
        ek_arr = (ctypes.c_int64 * max(1, len(ek_flat)))(*(ek_flat or [0]))
        er_arr = (ctypes.c_int64 * max(1, len(er_flat)))(*(er_flat or [0]))
        sc_arr = (ctypes.c_double * max(1, num_scalars))(*(scalars or [0.0]))

        w_c = weight.contiguous() if weight is not None else None
        b_c = bias.contiguous() if bias is not None else None

        pro_ptrs = (ctypes.c_size_t * num_pro_in)(*(int(t.data_ptr()) for t in pro_tensors))
        epi_ptrs = (ctypes.c_size_t * max(1, num_epi_in))(
            *(int(t.data_ptr()) for t in epi_tensors) if epi_tensors else [0]
        )
        stream = ctypes.c_void_p(int(tp.musa.current_stream(dev_idx).musa_stream))

        rc = fn(
            M,
            R,
            float(eps),
            k_ndim,
            r_ndim,
            k_sizes_arr,
            r_sizes_arr,
            pk_arr,
            pr_arr,
            ek_arr,
            er_arr,
            out_k_stride,
            out_r_stride,
            sc_arr,
            int(out_buf.data_ptr()),
            int(stat1.data_ptr()) if stat1 is not None else 0,
            int(stat2.data_ptr()) if stat2 is not None else 0,
            int(w_c.data_ptr()) if w_c is not None else 0,
            int(b_c.data_ptr()) if b_c is not None else 0,
            pro_ptrs,
            epi_ptrs,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"MUSA fused row {kind} kernel failed with error {rc}")

        if save_stats:
            return (out, stat1, stat2) if stat2 is not None else (out, stat1)
        return out

    return _run


def _fuse_row_norm_softmax(gm: fx.GraphModule, stats: dict[str, int]) -> None:
    """Fuse softmax, log_softmax, softmax/log_softmax backward, layer_norm, and rms_norm
    with prologue and epilogue pointwise ops into single `.mu` kernels.
    """
    graph = gm.graph
    for node in list(graph.nodes):
        if node.op not in ("call_function", "call_method") or node not in graph.nodes:
            continue
        info = _parse_row_norm_softmax_node(node)
        if info is None:
            continue

        kind: str = info["kind"]
        inputs: list[fx.Node] = info["inputs"]
        weight: fx.Node | None = info["weight"]
        bias: fx.Node | None = info["bias"]
        out_node: fx.Node = info["out_node"]
        stat_nodes: list[fx.Node | None] = info["stat_nodes"]
        root_node: fx.Node = info.get("root_node", node)

        # Single-input prologue fusion (for softmax / layer_norm / rms_norm)
        pro_nodes: list[fx.Node] = []
        if len(inputs) == 1:
            pro_nodes = _collect_single_use_prologue(inputs[0])
        epi_nodes = _collect_single_chain_epilogue(out_node)

        pro_set = set(pro_nodes)
        epi_set = set(epi_nodes)

        pro_inputs: list[fx.Node] = []
        pro_in_set: set[fx.Node] = set()
        scalars: list[fx.Node] = []
        sc_map: dict[fx.Node, int] = {}

        if not pro_nodes:
            for inp in inputs:
                if inp not in pro_in_set:
                    pro_in_set.add(inp)
                    pro_inputs.append(inp)
        else:
            for pn in pro_nodes:
                for a in pn.args:
                    if isinstance(a, fx.Node) and a not in pro_set:
                        if _node_is_musa_tensor(a) and a not in pro_in_set:
                            pro_in_set.add(a)
                            pro_inputs.append(a)
                        elif _is_symint_node(a) and a not in sc_map:
                            sc_map[a] = len(scalars)
                            scalars.append(a)

        pro_ops_ir: list[tuple[str, list[tuple[str, Any]], dict[str, Any]]] = []
        pro_tmp: dict[fx.Node, int] = {}
        pro_in_map = {n: i for i, n in enumerate(pro_inputs)}
        for pn in pro_nodes:
            op_name, meta = _cg.canonical_pointwise_op(pn)  # type: ignore[misc]
            arg_refs: list[tuple[str, Any]] = []
            for a in pn.args:
                if isinstance(a, fx.Node):
                    if a in pro_tmp:
                        arg_refs.append(("tmp", pro_tmp[a]))
                    elif a in pro_in_map:
                        arg_refs.append(("in", pro_in_map[a]))
                    elif a in sc_map:
                        arg_refs.append(("scalar", sc_map[a]))
                elif _is_scalar_const(a):
                    arg_refs.append(("const", float(a)))
            pro_tmp[pn] = len(pro_ops_ir)
            pro_ops_ir.append((op_name, arg_refs, meta))

        pro_out_idx = pro_tmp[inputs[0]] if pro_nodes else 0
        pro_out2_idx = 1 if len(inputs) >= 2 else 0

        # Epilogue IR
        epi_inputs: list[fx.Node] = []
        epi_in_set: set[fx.Node] = set()
        for en in epi_nodes:
            for a in en.args:
                if isinstance(a, fx.Node) and a is not out_node and a not in epi_set:
                    if _node_is_musa_tensor(a) and a not in epi_in_set:
                        epi_in_set.add(a)
                        epi_inputs.append(a)
                    elif _is_symint_node(a) and a not in sc_map:
                        sc_map[a] = len(scalars)
                        scalars.append(a)

        epi_ops_ir: list[tuple[str, list[tuple[str, Any]], dict[str, Any]]] = []
        epi_tmp: dict[fx.Node, int] = {}
        epi_in_map = {n: i + 1 for i, n in enumerate(epi_inputs)}
        for en in epi_nodes:
            op_name, meta = _cg.canonical_pointwise_op(en)  # type: ignore[misc]
            arg_refs = []
            for a in en.args:
                if isinstance(a, fx.Node):
                    if a is out_node:
                        arg_refs.append(("in", 0))
                    elif a in epi_tmp:
                        arg_refs.append(("tmp", epi_tmp[a]))
                    elif a in epi_in_map:
                        arg_refs.append(("in", epi_in_map[a]))
                    elif a in sc_map:
                        arg_refs.append(("scalar", sc_map[a]))
                elif _is_scalar_const(a):
                    arg_refs.append(("const", float(a)))
            epi_tmp[en] = len(epi_ops_ir)
            epi_ops_ir.append((op_name, arg_refs, meta))

        out_anchor = epi_nodes[-1] if epi_nodes else out_node
        out_dcode = _node_dcode(out_anchor)
        if out_dcode is None:
            continue

        save_stats = any(sn is not None and len(sn.users) > 0 for sn in stat_nodes)
        pro_in_dcodes = tuple(_node_dcode(n) or 0 for n in pro_inputs)
        epi_in_dcodes = tuple(_node_dcode(n) or 0 for n in epi_inputs)
        w_dcode = (_node_dcode(weight) or 0) if weight is not None else 0
        b_dcode = (_node_dcode(bias) or 0) if bias is not None else 0

        try:
            fn = _cg.compile_row_norm_softmax_kernel(
                kind,
                pro_in_dcodes,
                pro_ops_ir,
                pro_out_idx,
                pro_out2_idx,
                weight is not None,
                w_dcode,
                bias is not None,
                b_dcode,
                epi_in_dcodes,
                epi_ops_ir,
                out_dcode,
                save_stats,
                len(scalars),
            )
        except Exception:
            continue

        out_dtype = getattr(_node_val(out_anchor), "dtype")
        runner = _make_row_norm_softmax_runner(
            fn,
            kind,
            info["mode"],
            info["dim"],
            info["norm_ndim"],
            info["eps"],
            out_dtype,
            weight is not None,
            bias is not None,
            save_stats,
            len(pro_inputs),
            len(epi_inputs),
            len(scalars),
        )

        call_args: list[fx.Node] = list(pro_inputs)
        if weight is not None:
            call_args.append(weight)
        if bias is not None:
            call_args.append(bias)
        call_args.extend(epi_inputs)
        call_args.extend(scalars)

        insert_after_node = epi_nodes[-1] if epi_nodes else (out_node if out_node is not root_node else root_node)
        with graph.inserting_after(insert_after_node):
            fused_call = graph.call_function(runner, args=tuple(call_args))
            if save_stats:
                fused_call.meta["val"] = _node_val(root_node)
            else:
                fused_call.meta["val"] = _node_val(out_anchor)

        if save_stats:
            with graph.inserting_after(fused_call):
                gi0 = graph.call_function(operator.getitem, args=(fused_call, 0))
                gi0.meta["val"] = _node_val(out_anchor)
            out_anchor.replace_all_uses_with(gi0)
            for s_idx, sn in enumerate(stat_nodes, start=1):
                if sn is not None and sn.users:
                    with graph.inserting_after(fused_call):
                        gis = graph.call_function(operator.getitem, args=(fused_call, s_idx))
                        gis.meta["val"] = _node_val(sn)
                    sn.replace_all_uses_with(gis)
        else:
            out_anchor.replace_all_uses_with(fused_call)

        for n in reversed(epi_nodes):
            if not n.users:
                graph.erase_node(n)
        for sn in stat_nodes:
            if sn is not None and not sn.users and sn in graph.nodes:
                graph.erase_node(sn)
        if out_node is not root_node and not out_node.users and out_node in graph.nodes:
            graph.erase_node(out_node)
        if not root_node.users and root_node in graph.nodes:
            graph.erase_node(root_node)
        for n in reversed(pro_nodes):
            if not n.users and n in graph.nodes:
                graph.erase_node(n)

        stats["fused_groups"] += 1
        stats["fused_ops"] += 1 + len(pro_nodes) + len(epi_nodes)
        stats["norm_softmax_fusions"] = stats.get("norm_softmax_fusions", 0) + 1


# ---------------------------------------------------------------------------
# 6. GEMM & Conv2d (+ Bias + Arbitrary Epilogue) Fusion & Autotuning Pass
# ---------------------------------------------------------------------------


def _build_epilogue_ir_from_chain(
    anchor: fx.Node,
    epi_nodes: list[fx.Node],
) -> tuple[
    list[fx.Node],
    list[fx.Node],
    list[tuple[str, list[tuple[str, Any]], dict[str, Any]]],
    int,
]:
    """Convert an anchor + single-chain epilogue into `(extra_tensors, scalars, ops_ir, out_tmp_idx)`."""
    epi_set = set(epi_nodes)
    extra_tensors: list[fx.Node] = []
    extra_set: set[fx.Node] = set()
    scalars: list[fx.Node] = []
    sc_map: dict[fx.Node, int] = {}

    for en in epi_nodes:
        for a in en.args:
            if isinstance(a, fx.Node) and a is not anchor and a not in epi_set:
                if _node_is_musa_tensor(a) and a not in extra_set:
                    extra_set.add(a)
                    extra_tensors.append(a)
                elif _is_symint_node(a) and a not in sc_map:
                    sc_map[a] = len(scalars)
                    scalars.append(a)

    ops_ir: list[tuple[str, list[tuple[str, Any]], dict[str, Any]]] = []
    tmp_map: dict[fx.Node, int] = {}
    in_map = {n: i + 1 for i, n in enumerate(extra_tensors)}
    for en in epi_nodes:
        op_name, meta = _cg.canonical_pointwise_op(en)  # type: ignore[misc]
        arg_refs: list[tuple[str, Any]] = []
        for a in en.args:
            if isinstance(a, fx.Node):
                if a is anchor:
                    arg_refs.append(("in", 0))
                elif a in tmp_map:
                    arg_refs.append(("tmp", tmp_map[a]))
                elif a in in_map:
                    arg_refs.append(("in", in_map[a]))
                elif a in sc_map:
                    arg_refs.append(("scalar", sc_map[a]))
            elif _is_scalar_const(a):
                arg_refs.append(("const", float(a)))
        tmp_map[en] = len(ops_ir)
        ops_ir.append((op_name, arg_refs, meta))

    out_tmp_idx = tmp_map[epi_nodes[-1]] if epi_nodes else -1
    return extra_tensors, scalars, ops_ir, out_tmp_idx


def _make_epilogue_fallback(
    ops_ir: list[tuple[str, list[tuple[str, Any]], dict[str, Any]]],
    out_tmp_idx: int,
    extra_dcodes: tuple[int, ...],
    out_dcode: int,
) -> Callable[[tp.Tensor, list[tp.Tensor], list[float]], tp.Tensor] | None:
    """Compile a standalone pointwise kernel for `muBLAS`/`muDNN` fallback epilogues."""
    if not ops_ir:
        return None

    def _run_epi(base: tp.Tensor, extras: list[tp.Tensor], scalars: list[float]) -> tp.Tensor:
        base_dcode = _cg.DTYPE_TO_CODE[base.dtype]
        fn = _cg.compile_pointwise_kernel(
            (base_dcode,) + extra_dcodes,
            (out_dcode,),
            len(scalars),
            ops_ir,
            (out_tmp_idx,),
        )
        out_dt = next(dt for dt, c in _cg.DTYPE_TO_CODE.items() if c == out_dcode)
        runner = _make_pointwise_runner(fn, (out_dt,), 1 + len(extras), len(scalars))
        return runner(base, *extras, *scalars)

    return _run_epi


def _parse_gemm_node(node: fx.Node) -> dict[str, Any] | None:
    if node.op != "call_function":
        return None
    name = _cg.op_base_name(node.target)
    if name not in ("mm", "addmm", "linear") and node.target is not tp.nn.functional.linear:
        return None
    if not _node_is_musa_tensor(node):
        return None

    kw = dict(node.kwargs or {})
    if name == "mm":
        if len(node.args) < 2:
            return None
        a, b = node.args[0], node.args[1]
        bias = None
        trans_b = False
    elif name == "addmm":
        if len(node.args) < 3:
            return None
        bias, a, b = node.args[0], node.args[1], node.args[2]
        trans_b = False
        if float(kw.get("beta", 1.0)) != 1.0 or float(kw.get("alpha", 1.0)) != 1.0:
            return None
    else:
        # linear(x, weight, bias=None)
        if len(node.args) < 2:
            return None
        a = node.args[0]
        b = node.args[1]
        bias = kw.get("bias", node.args[2] if len(node.args) >= 3 else None)
        trans_b = True

    if not (isinstance(a, fx.Node) and isinstance(b, fx.Node)):
        return None
    if not (_node_is_musa_tensor(a) and _node_is_musa_tensor(b)):
        return None
    if bias is not None and not (isinstance(bias, fx.Node) and _node_is_musa_tensor(bias)):
        return None
    if _node_ndim(a) != 2 or _node_ndim(b) != 2:
        return None
    return {"a": a, "b": b, "bias": bias, "trans_a": False, "trans_b": trans_b}


def _fuse_gemm_epilogues(
    gm: fx.GraphModule, stats: dict[str, int], *, autotune: bool
) -> None:
    graph = gm.graph
    for node in list(graph.nodes):
        if node not in graph.nodes:
            continue
        info = _parse_gemm_node(node)
        if info is None:
            continue
        a_node: fx.Node = info["a"]
        b_node: fx.Node = info["b"]
        bias_node: fx.Node | None = info["bias"]
        trans_a: bool = info["trans_a"]
        trans_b: bool = info["trans_b"]

        epi_nodes = _collect_single_chain_epilogue(node)
        if not epi_nodes and not autotune and bias_node is None:
            continue

        # Check simple muBLAS addmm_activation eligibility
        cublas_simple_act: str | None = None
        if bias_node is not None and _node_ndim(bias_node) == 1:
            if not epi_nodes:
                cublas_simple_act = "none"
            elif len(epi_nodes) == 1:
                en = epi_nodes[0]
                parsed_epi = _cg.canonical_pointwise_op(en)
                if parsed_epi is not None:
                    e_name, e_meta = parsed_epi
                    if e_name == "relu":
                        cublas_simple_act = "relu"
                    elif e_name == "gelu" and e_meta.get("approximate", "none") == "none":
                        cublas_simple_act = "gelu"

        extra_tensors, scalars, ops_ir, out_tmp_idx = _build_epilogue_ir_from_chain(
            node, epi_nodes
        )

        # If GEMM has an inline bias (e.g. linear/addmm), fold `bias + gemm` into the
        # epilogue IR for the tiled JIT kernel!
        if bias_node is not None:
            bias_in_idx = 1 + len(extra_tensors)
            extra_tensors.append(bias_node)
            # Shift nothing: existing ops_ir references `("in", 0)` for gemm_out.
            # Prepend `t_bias = add(in_0, in_<bias_in_idx>)`, then remap `("in", 0)` -> `("tmp", 0)`
            # and shift all existing `("tmp", k)` -> `("tmp", k + 1)`.
            shifted_ir: list[tuple[str, list[tuple[str, Any]], dict[str, Any]]] = [
                ("add", [("in", 0), ("in", bias_in_idx)], {})
            ]
            for op_n, args_ref, meta in ops_ir:
                new_refs = []
                for kind, val in args_ref:
                    if kind == "in" and val == 0:
                        new_refs.append(("tmp", 0))
                    elif kind == "tmp":
                        new_refs.append(("tmp", val + 1))
                    else:
                        new_refs.append((kind, val))
                shifted_ir.append((op_n, new_refs, meta))
            ops_ir = shifted_ir
            out_tmp_idx = (out_tmp_idx + 1) if out_tmp_idx >= 0 else 0

        out_anchor = epi_nodes[-1] if epi_nodes else node
        out_val = _node_val(out_anchor)
        out_dtype = getattr(out_val, "dtype")
        out_dcode = _cg.DTYPE_TO_CODE.get(out_dtype)
        if out_dcode is None:
            continue
        extra_dcodes = tuple(_node_dcode(t) or 0 for t in extra_tensors)
        epi_fb = _make_epilogue_fallback(ops_ir, out_tmp_idx, extra_dcodes, out_dcode)

        def _make_gemm_runner(
            _trans_a: bool = trans_a,
            _trans_b: bool = trans_b,
            _out_dtype: Any = out_dtype,
            _ops_ir: Any = ops_ir,
            _out_tmp_idx: int = out_tmp_idx,
            _epi_fb: Any = epi_fb,
            _cublas_act: str | None = cublas_simple_act,
            _has_bias: bool = bias_node is not None,
            _num_extra: int = len(extra_tensors),
            _num_sc: int = len(scalars),
            _autotune: bool = autotune,
        ) -> Callable[..., tp.Tensor]:
            def _run(*args: Any) -> tp.Tensor:
                a_t = args[0]
                b_t = args[1]
                extras = list(args[2 : 2 + _num_extra])
                scs = [_to_float_scalar(s) for s in args[2 + _num_extra : 2 + _num_extra + _num_sc]]
                bias_1d = extras[-1] if (_has_bias and extras and extras[-1].ndim == 1) else None
                return _at.run_autotuned_gemm_epilogue(
                    a_t,
                    b_t,
                    trans_a=_trans_a,
                    trans_b=_trans_b,
                    out_dtype=_out_dtype,
                    extra_tensors=extras,
                    scalars=scs,
                    ops_ir=_ops_ir,
                    out_tmp_idx=_out_tmp_idx,
                    epilogue_fallback_fn=_epi_fb,
                    cublas_simple_act=_cublas_act,
                    bias_1d=bias_1d,
                    autotune=_autotune,
                )

            return _run

        runner = _make_gemm_runner()
        with graph.inserting_after(out_anchor):
            fused_call = graph.call_function(
                runner, args=tuple([a_node, b_node] + extra_tensors + scalars)
            )
            fused_call.meta["val"] = out_val
        out_anchor.replace_all_uses_with(fused_call)

        for n in reversed(epi_nodes):
            if not n.users:
                graph.erase_node(n)
        if not node.users:
            graph.erase_node(node)

        stats["fused_groups"] += 1
        stats["fused_ops"] += 1 + len(epi_nodes)
        if epi_nodes or bias_node is not None:
            stats["epilogue_fusions"] += 1


def _parse_conv2d_node(node: fx.Node) -> dict[str, Any] | None:
    if node.op != "call_function":
        return None
    name = _cg.op_base_name(node.target)
    if name not in ("conv2d", "convolution") and node.target is not tp.nn.functional.conv2d:
        return None
    if not _node_is_musa_tensor(node):
        return None

    kw = dict(node.kwargs or {})
    if name == "convolution":
        # convolution(input, weight, bias, stride, padding, dilation, transposed, output_padding, groups)
        if len(node.args) < 9:
            return None
        x, w, bias, stride, padding, dilation, transposed, _, groups = node.args[:9]
        if transposed:
            return None
    else:
        if len(node.args) < 2:
            return None
        x = node.args[0]
        w = node.args[1]
        bias = kw.get("bias", node.args[2] if len(node.args) >= 3 else None)
        stride = kw.get("stride", node.args[3] if len(node.args) >= 4 else (1, 1))
        padding = kw.get("padding", node.args[4] if len(node.args) >= 5 else (0, 0))
        dilation = kw.get("dilation", node.args[5] if len(node.args) >= 6 else (1, 1))
        groups = kw.get("groups", node.args[6] if len(node.args) >= 7 else 1)

    if not (isinstance(x, fx.Node) and isinstance(w, fx.Node)):
        return None
    if not (_node_is_musa_tensor(x) and _node_is_musa_tensor(w)):
        return None
    if bias is not None and not (isinstance(bias, fx.Node) and _node_is_musa_tensor(bias)):
        return None
    if _node_ndim(x) != 4 or _node_ndim(w) != 4:
        return None

    def _pair(v: Any) -> tuple[int, int] | None:
        if isinstance(v, int):
            return (v, v)
        if isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(i, int) for i in v):
            return (int(v[0]), int(v[1]))
        return None

    st = _pair(stride)
    pd = _pair(padding)
    dl = _pair(dilation)
    if st is None or pd is None or dl is None or not isinstance(groups, int):
        return None
    return {
        "x": x,
        "w": w,
        "bias": bias,
        "stride": st,
        "padding": pd,
        "dilation": dl,
        "groups": groups,
    }


def _fuse_conv2d_epilogues(
    gm: fx.GraphModule, stats: dict[str, int], *, autotune: bool
) -> None:
    graph = gm.graph
    for node in list(graph.nodes):
        if node not in graph.nodes:
            continue
        info = _parse_conv2d_node(node)
        if info is None:
            continue
        x_node: fx.Node = info["x"]
        w_node: fx.Node = info["w"]
        bias_node: fx.Node | None = info["bias"]
        stride: tuple[int, int] = info["stride"]
        padding: tuple[int, int] = info["padding"]
        dilation: tuple[int, int] = info["dilation"]
        groups: int = info["groups"]

        epi_nodes = _collect_single_chain_epilogue(node)
        if not epi_nodes and not autotune:
            continue

        # Check if epilogue is a single activation supported directly by muDNN RunFusion
        mudnn_act_name: str | None = None
        mudnn_act_alpha: float = 0.0
        if not epi_nodes:
            mudnn_act_name = "identity"
        elif len(epi_nodes) == 1:
            parsed_epi = _cg.canonical_pointwise_op(epi_nodes[0])
            if parsed_epi is not None:
                e_name, e_meta = parsed_epi
                if e_name in _at.MUDNN_ACT_MODES:
                    mudnn_act_name = e_name
                    mudnn_act_alpha = float(e_meta.get("negative_slope", e_meta.get("alpha", 0.0)))

        extra_tensors, scalars, ops_ir, out_tmp_idx = _build_epilogue_ir_from_chain(
            node, epi_nodes
        )
        if bias_node is not None:
            bias_in_idx = 1 + len(extra_tensors)
            extra_tensors.append(bias_node)
            shifted_ir: list[tuple[str, list[tuple[str, Any]], dict[str, Any]]] = [
                ("add", [("in", 0), ("in", bias_in_idx)], {})
            ]
            for op_n, args_ref, meta in ops_ir:
                new_refs = []
                for kind, val in args_ref:
                    if kind == "in" and val == 0:
                        new_refs.append(("tmp", 0))
                    elif kind == "tmp":
                        new_refs.append(("tmp", val + 1))
                    else:
                        new_refs.append((kind, val))
                shifted_ir.append((op_n, new_refs, meta))
            ops_ir = shifted_ir
            out_tmp_idx = (out_tmp_idx + 1) if out_tmp_idx >= 0 else 0

        out_anchor = epi_nodes[-1] if epi_nodes else node
        out_val = _node_val(out_anchor)
        out_dtype = getattr(out_val, "dtype")
        out_dcode = _cg.DTYPE_TO_CODE.get(out_dtype)
        if out_dcode is None:
            continue
        extra_dcodes = tuple(_node_dcode(t) or 0 for t in extra_tensors)
        epi_fb = _make_epilogue_fallback(ops_ir, out_tmp_idx, extra_dcodes, out_dcode)

        def _make_conv_runner(
            _stride: tuple[int, int] = stride,
            _padding: tuple[int, int] = padding,
            _dilation: tuple[int, int] = dilation,
            _groups: int = groups,
            _out_dtype: Any = out_dtype,
            _ops_ir: Any = ops_ir,
            _out_tmp_idx: int = out_tmp_idx,
            _epi_fb: Any = epi_fb,
            _act_name: str | None = mudnn_act_name,
            _act_alpha: float = mudnn_act_alpha,
            _has_bias: bool = bias_node is not None,
            _num_extra: int = len(extra_tensors),
            _num_sc: int = len(scalars),
            _autotune: bool = autotune,
        ) -> Callable[..., tp.Tensor]:
            def _run(*args: Any) -> tp.Tensor:
                x_t = args[0]
                w_t = args[1]
                extras = list(args[2 : 2 + _num_extra])
                scs = [_to_float_scalar(s) for s in args[2 + _num_extra : 2 + _num_extra + _num_sc]]
                bias_t = extras[-1] if _has_bias and extras else None
                return _at.run_autotuned_conv2d_epilogue(
                    x_t,
                    w_t,
                    bias_t,
                    _stride,
                    _padding,
                    _dilation,
                    _groups,
                    out_dtype=_out_dtype,
                    extra_tensors=extras,
                    scalars=scs,
                    ops_ir=_ops_ir,
                    out_tmp_idx=_out_tmp_idx,
                    epilogue_fallback_fn=_epi_fb,
                    mudnn_act_name=_act_name,
                    mudnn_act_alpha=_act_alpha,
                    autotune=_autotune,
                )

            return _run

        runner = _make_conv_runner()
        with graph.inserting_after(out_anchor):
            fused_call = graph.call_function(
                runner, args=tuple([x_node, w_node] + extra_tensors + scalars)
            )
            fused_call.meta["val"] = out_val
        out_anchor.replace_all_uses_with(fused_call)

        for n in reversed(epi_nodes):
            if not n.users:
                graph.erase_node(n)
        if not node.users:
            graph.erase_node(node)

        stats["fused_groups"] += 1
        stats["fused_ops"] += 1 + len(epi_nodes)
        if epi_nodes:
            stats["epilogue_fusions"] += 1
        stats["conv_fusions"] = stats.get("conv_fusions", 0) + 1


# ---------------------------------------------------------------------------
# 7. Public Compiler Backends (`musa_stax`, `musagraphs`, `musa_stax_graphs`)
# ---------------------------------------------------------------------------


def _preserve_capture_guard(gm: Any, fn: Any) -> None:
    guard = getattr(gm, "_tensorplay_capture_guard", None)
    if guard is not None:
        fn._tensorplay_capture_guard = guard


def musa_jit_backend(
    gm: fx.GraphModule,
    example_inputs: list[Any],
    *,
    mode: str | None = None,
    options: dict[str, Any] | None = None,
    dynamic: bool | None = None,
    strict_native: bool = False,
    **kwargs: Any,
) -> Callable[..., Any]:
    """Experimental `.mu` (`mcc`) JIT compiler backend for MUSA.

    Fuses GEMM/Conv2d + epilogues (with optional `mode="max-autotune"` hardware
    benchmarking), Row Norm/Softmax + prologue/epilogue, General Reductions +
    prologue/epilogue, and maximal Pointwise DAGs directly into `.mu` JIT kernels
    without requiring Triton. Retained as an experimental backend (`backend="musa_jit"`).
    """
    opts = dict(options or {})
    autotune = bool(
        mode == "max-autotune"
        or opts.get("max_autotune", False)
        or opts.get("triton.autotune_pointwise", False)
    )

    stats: dict[str, int] = {
        "fused_groups": 0,
        "fused_ops": 0,
        "epilogue_fusions": 0,
        "reduction_fusions": 0,
        "norm_softmax_fusions": 0,
        "conv_fusions": 0,
    }

    _fuse_gemm_epilogues(gm, stats, autotune=autotune)
    _fuse_conv2d_epilogues(gm, stats, autotune=autotune)
    _fuse_row_norm_softmax(gm, stats)
    _fuse_reductions(gm, stats)
    _fuse_pointwise_subgraphs(gm, stats)
    gm.recompile()

    _preserve_capture_guard(gm, gm)
    gm._musa_fusion_stats = stats
    return gm


musa_jit_backend.lowers_operator_graphs = True  # type: ignore[attr-defined]
musa_jit_backend.supports_symbolic_shapes = True  # type: ignore[attr-defined]


def _is_lowered_operator_graph(gm: fx.GraphModule) -> bool:
    for n in gm.graph.nodes:
        if n.op == "call_function" and hasattr(n.target, "_opname"):
            return True
    return False


def musa_stax_backend(
    gm: fx.GraphModule,
    example_inputs: list[Any],
    *,
    mode: str | None = None,
    options: dict[str, Any] | None = None,
    dynamic: bool | None = None,
    strict_native: bool = False,
    **kwargs: Any,
) -> Callable[..., Any]:
    """MUSA STAX backend reusing upstream STAX Triton-MUSA (`mtgpu`) codegen.

    Falls back to the experimental `musa_jit_backend` only if Triton-MUSA is
    unavailable on the host, or when invoked directly with an un-lowered high-level
    FX graph (preserving legacy `tracking_stax` compatibility).
    """
    if _stax_musa.register_stax_musa_backend() and _is_lowered_operator_graph(gm):
        from tensorplay.compiler.backends.stax.backend import stax as upstream_stax

        return upstream_stax(
            gm,
            example_inputs,
            mode=mode,
            options=options,
            dynamic=dynamic,
            strict_native=strict_native,
            **kwargs,
        )
    return musa_jit_backend(
        gm,
        example_inputs,
        mode=mode,
        options=options,
        dynamic=dynamic,
        strict_native=strict_native,
        **kwargs,
    )


musa_stax_backend.lowers_operator_graphs = True  # type: ignore[attr-defined]
musa_stax_backend.supports_symbolic_shapes = True  # type: ignore[attr-defined]


def _has_symbolic_inputs(gm: Any, example_inputs: Any) -> bool:
    graph = getattr(gm, "graph", None)
    if graph is not None:
        for n in graph.nodes:
            if n.op == "call_function" and _cg.op_base_name(n.target) == "sym_size":
                return True
    return False


def _wrap_musagraphs(fn: Callable[..., Any], gm: Any, example_inputs: Any) -> Callable[..., Any]:
    """Wrap a compiled callable with MUSA Graph capture & replay when static."""
    if _has_symbolic_inputs(gm, example_inputs):
        # Dynamic shapes cannot be captured in a static CUDA/MUSA graph; run directly.
        _preserve_capture_guard(gm, fn)
        return fn

    state: dict[str, Any] = {
        "graph": None,
        "static_inputs": None,
        "static_outputs": None,
        "is_tuple": False,
        "disabled": False,
    }

    def _clone_out(o: Any) -> Any:
        if isinstance(o, tp.Tensor):
            return o.clone()
        if isinstance(o, tuple):
            return tuple(_clone_out(x) for x in o)
        if isinstance(o, list):
            return [_clone_out(x) for x in o]
        return o

    def _copy_in(dst: Any, src: Any) -> None:
        if isinstance(dst, tp.Tensor) and isinstance(src, tp.Tensor):
            dst.copy_(src)
        elif isinstance(dst, (tuple, list)) and isinstance(src, (tuple, list)):
            for d, s in zip(dst, src):
                _copy_in(d, s)

    def _run(*args: Any) -> Any:
        if state["disabled"]:
            return fn(*args)

        # Check shape match against captured static inputs
        if state["graph"] is not None:
            for si, ai in zip(state["static_inputs"], args):
                if isinstance(si, tp.Tensor) and isinstance(ai, tp.Tensor):
                    if si.shape != ai.shape or si.dtype != ai.dtype or si.device != ai.device:
                        state["disabled"] = True
                        return fn(*args)
            _copy_in(state["static_inputs"], args)
            state["graph"].replay()
            return _clone_out(state["static_outputs"])

        # First-time capture (requires all tensor inputs on MUSA)
        musa_tensors = [a for a in args if isinstance(a, tp.Tensor) and a.device.type == "musa"]
        if not musa_tensors:
            state["disabled"] = True
            return fn(*args)

        try:
            static_in = [
                a.detach().clone() if isinstance(a, tp.Tensor) else a for a in args
            ]
            # Warmup once outside capture
            _ = fn(*static_in)
            tp.musa.synchronize()

            mg = tp.musa.MUSAGraph()
            with tp.musa.graph(mg):
                static_out = fn(*static_in)
            mg.replay()
            tp.musa.synchronize()

            state["graph"] = mg
            state["static_inputs"] = static_in
            state["static_outputs"] = static_out
            return _clone_out(static_out)
        except Exception:
            state["disabled"] = True
            return fn(*args)

    _preserve_capture_guard(gm, _run)
    if hasattr(fn, "_musa_fusion_stats"):
        _run._musa_fusion_stats = fn._musa_fusion_stats  # type: ignore[attr-defined]
    return _run


def musagraphs_backend(
    gm: fx.GraphModule,
    example_inputs: list[Any],
    **kwargs: Any,
) -> Callable[..., Any]:
    return _wrap_musagraphs(gm, gm, example_inputs)


musagraphs_backend.lowers_operator_graphs = True  # type: ignore[attr-defined]


def musa_stax_graphs_backend(
    gm: fx.GraphModule,
    example_inputs: list[Any],
    **kwargs: Any,
) -> Callable[..., Any]:
    compiled = musa_stax_backend(gm, example_inputs, **kwargs)
    return _wrap_musagraphs(compiled, gm, example_inputs)


musa_stax_graphs_backend.lowers_operator_graphs = True  # type: ignore[attr-defined]
musa_stax_graphs_backend.supports_symbolic_shapes = True  # type: ignore[attr-defined]


def musa_jit_graphs_backend(
    gm: fx.GraphModule,
    example_inputs: list[Any],
    **kwargs: Any,
) -> Callable[..., Any]:
    compiled = musa_jit_backend(gm, example_inputs, **kwargs)
    return _wrap_musagraphs(compiled, gm, example_inputs)


musa_jit_graphs_backend.lowers_operator_graphs = True  # type: ignore[attr-defined]
musa_jit_graphs_backend.supports_symbolic_shapes = True  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# 8. Compiler Registry Registration
# ---------------------------------------------------------------------------

_REGISTERED = False


def register() -> None:
    """Register MUSA STAX (Triton-MUSA), experimental `.mu` JIT, and MUSA Graph backends."""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True

    from tensorplay.compiler._core import registry

    # Register Triton-MUSA into upstream STAX before loading built-in STAX backend
    has_triton_musa = _stax_musa.register_stax_musa_backend()
    if not has_triton_musa:
        _ensure_stax_cpu_importable()
    registry._load_builtins()

    upstream_stax = registry._compiler_fns.get("stax")

    def stax_musa_dispatch(
        gm: fx.GraphModule,
        example_inputs: list[Any],
        *,
        mode: str | None = None,
        options: dict[str, Any] | None = None,
        dynamic: bool | None = None,
        strict_native: bool = False,
        **kwargs: Any,
    ) -> Callable[..., Any]:
        # When Triton-MUSA is registered in upstream STAX, use upstream STAX
        # directly for BOTH MUSA (TritonScheduling + mtgpu) and CPU!
        if has_triton_musa and upstream_stax is not None:
            return upstream_stax(
                gm,
                example_inputs,
                mode=mode,
                options=options,
                dynamic=dynamic,
                strict_native=strict_native,
                **kwargs,
            )
        if _has_musa_inputs(gm, example_inputs):
            return musa_jit_backend(
                gm,
                example_inputs,
                mode=mode,
                options=options,
                dynamic=dynamic,
                strict_native=strict_native,
                **kwargs,
            )
        if upstream_stax is not None:
            return upstream_stax(
                gm,
                example_inputs,
                mode=mode,
                options=options,
                dynamic=dynamic,
                strict_native=strict_native,
                **kwargs,
            )
        raise RuntimeError("No STAX backend available")

    stax_musa_dispatch.lowers_operator_graphs = True  # type: ignore[attr-defined]
    stax_musa_dispatch.supports_symbolic_shapes = True  # type: ignore[attr-defined]

    def _reregister(name: str, fn: Any) -> None:
        if name in registry._compiler_fns:
            registry.unregister_backend(name)
        registry.register_backend(fn, name=name)

    _reregister("stax", stax_musa_dispatch)
    _reregister("musa_stax", musa_stax_backend)
    _reregister("musagraphs", musagraphs_backend)
    _reregister("musa_stax_graphs", musa_stax_graphs_backend)
    # Experimental `.mu` JIT backends (zero-Triton fallback)
    _reregister("musa_jit", musa_jit_backend)
    _reregister("musa_jit_graphs", musa_jit_graphs_backend)
