# Roadmap

The backend starts with the pieces every other kernel and the host fallback
need, then widens native coverage. This file tracks that order.

## Done

- Runtime: device enumeration, per-device stream, guards, host/device copies.
- Caching allocator with peak statistics, cache release on pressure and block
  pinning for graph capture.
- Private-use hooks: device count, current device, synchronization, memory
  info, byte copies.
- Copy/cast/fill/factory kernels, including strided and broadcast forms.
- Elementwise unary and binary kernels with broadcasting, plus fused scalar
  affine forms.
- Reductions (`sum`, `mean`, `amax`, `amin`) and softmax.
- muBLAS matrix products (`mm`, `bmm`, `matmul`, `addmm`, `linear`).
- muDNN convolutions: `conv1d/2d/3d`, transposed forms, and all gradients,
  including groups, stride, padding, dilation and output padding.
- Pooling: sliding-window maximum and average, the adaptive forms, their
  gradients, and the maximum's winning positions.
- Normalization: `batch_norm` with running-statistic updates and
  `save_mean`/`save_invstd`, `layer_norm`, `group_norm` and `instance_norm`,
  and their gradients.  Statistics use fused per-channel and per-row kernels
  that subtract the mean before squaring, so no normalization step leaves the
  device and no full-size intermediate is materialized for the moments.
- Comparisons (`eq`, `ne`, `lt`, `le`, `gt`, `ge`) in tensor and scalar forms,
  with broadcasting and weak-scalar promotion, and `logical_and`, `logical_or`,
  `logical_xor`, `logical_not`.
- Host fallback registration for every remaining operator.
- Profiler integration: per-operation device time from stream events, and
  kernel/copy/fill tracing through MUPTI, each kernel joined to the operation
  that launched it.

## Next

1. **Dedicated normalization and activation kernels.** Fold the composed
   normalization chains into fused device kernels where the launch overhead
   dominates.  Activation coverage now spans `relu6`, `hardswish`,
   `hardsigmoid`, `leaky_relu`, `hardtanh`, `elu`, `selu`, `mish` and
   `softplus` alongside the elementwise forms.
2. **muBLASLt for large products.** Heuristic algorithm selection for FP32,
   TF32 and BF16, replacing the fixed muBLAS GEMM for the shapes where the
   fixed algorithm loses.
3. **MCCL collectives.** `broadcast`, `all_reduce`, `reduce`, `all_gather`,
   `reduce_scatter`, `all_to_all`, wired into
   `tensorplay.distributed` as the `mccl` backend.
4. **Graph capture.** Keep the allocator hooks already present and add
   capture begin/end/invoke entry points mirroring the MLU backend.
5. **Indexing and selection kernels.** All of `index_select`, `gather`,
   `masked_select`, `masked_scatter`, `where`, `scatter`, `scatter_add`,
   `scatter_reduce` sums, `index_add`, `index_copy`, `index_fill`, `put`,
   `index_put`, `take` and the index/gather/masked-scatter backwards are done.
6. **Performance work.** Vectorized (`float4`/half2) elementwise kernels,
   multi-block reductions for very large tensors, and a tuned strided copy for
   transposes.