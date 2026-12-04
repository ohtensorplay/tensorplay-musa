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
- Host fallback registration for every remaining operator.
- Profiler integration: per-operation device time from stream events, and
  kernel/copy/fill tracing through MUPTI, each kernel joined to the operation
  that launched it.

## Next

1. **muDNN convolution and pooling.** Wrap muDNN's C API
   (`mudnnConvolutionForward`, a descriptor cache keyed on
   shape/stride/pad/dilation, `mudnnPoolingForward`,
   `mudnnActivationForward`, `mudnnAddTensor`). Covers `conv1d/2d/3d`,
   transposed convolution, average/max pooling and their backwards.
2. **Normalization and activations.** `native_batch_norm`, `batch_norm`,
   `layer_norm`, `group_norm` on muDNN where the kernel exists, otherwise
   composed from native elementwise and reduction kernels.
3. **muBLASLt for large products.** Heuristic algorithm selection for FP32,
   TF32 and BF16, replacing the fixed muBLAS GEMM for the shapes where the
   fixed algorithm loses.
4. **MCCL collectives.** `broadcast`, `all_reduce`, `reduce`, `all_gather`,
   `reduce_scatter`, `all_to_all`, wired into
   `tensorplay.distributed` as the `mccl` backend.
5. **Graph capture.** Keep the allocator hooks already present and add
   capture begin/end/invoke entry points mirroring the MLU backend.
6. **Indexing and comparison kernels.** `gather`, `scatter`,
   `scatter_reduce`, `index_select`, `masked_select`, `where`, comparisons and
   logical ops, all with broadcasting.
7. **Performance work.** Vectorized (`float4`/half2) elementwise kernels,
   multi-block reductions for very large tensors, and a tuned strided copy for
   transposes.
8. **Profiler integration.** Device activity reporting for
   `tensorplay.profiler` once the MUSA activity API is wrapped.