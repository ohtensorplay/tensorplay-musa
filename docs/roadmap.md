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
2. **muBLASLt for large products.** The reference float GEMM path issues
   `mublasGemmEx(..., MUBLAS_GEMM_DEFAULT)`, which the backend already matches;
   muBLASLt heuristic selection is int8-only there, so no float change is
   needed.  Revisit if int8 GEMM is added.
3. **MCCL collectives.** Done: `broadcast`, `all_reduce`, `reduce`,
   `all_gather`, `reduce_scatter`, `all_to_all` (built from send/recv),
   point-to-point and group delimiters, wired into `tensorplay.distributed`
   as the `mccl` backend.
4. **Graph capture.** Done: begin/end/invoke/reset entry points over the MUSA
   graph API plus a `Graph` Python wrapper, using the allocator capture hooks
   already present.
5. **Indexing and selection kernels.** All of `index_select`, `gather`,
   `masked_select`, `masked_scatter`, `where`, `scatter`, `scatter_add`,
   `scatter_reduce` sums, `index_add`, `index_copy`, `index_fill`, `put`,
   `index_put`, `take` and the index/gather/masked-scatter backwards are done.
6. **Performance work.** Vectorized elementwise kernels are done: the
   contiguous unary map and scalar affine walk four float32 per 128-bit access
   and two float16 per 32-bit access, with an alignment guard and a scalar tail.
   Measured against a scalar rebuild of the same backend at 16M elements, the
   affine path improves from 280 to 428 GB/s (float32) and from 138 to 330 GB/s
   (float16); the compute-bound half ``exp`` gains less, as expected.  Still
   open: multi-block reductions for very large tensors and a tuned strided copy
   for transposes.