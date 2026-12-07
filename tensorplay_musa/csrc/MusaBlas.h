#pragma once

// muBLAS and muBLASLt matrix products:
//   - per-thread per-device handles bound to the active stream
//   - TF32 TensorCore control (via allow_tf32_blas)
//   - FP32 / FP16 / BF16 / FP64 / Complex64 / Complex128
//   - single-launch strided batched GEMM (mublasGemmStridedBatchedEx)
//   - muBLASLt fused Bias / ReLU / GELU epilogues + heuristic algorithm cache
//   - muBLASLt native FP8 (E4M3 / E5M2) scaled GEMM

#include <cstdint>

#include <mublas.h>
#include <mublasLt.h>

#include "MusaKernels.h"

namespace tensorplay {
namespace musa {

enum class LtEpilogue : int {
    Default = 0,
    Bias = 1,
    Relu = 2,
    ReluBias = 3,
    Gelu = 4,
    GeluBias = 5,
};

// Return the per-thread, per-device muBLAS handle bound to the current stream.
mublasHandle_t blas_handle(int index);

// C = alpha * op(A) @ op(B) + beta * C (column-major BLAS convention).
bool gemm(DType dtype, bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k, double alpha,
          const void* a, int64_t lda, const void* b, int64_t ldb, double beta, void* c,
          int64_t ldc, int index);

// Batched C[i] = alpha * op(A[i]) @ op(B[i]) + beta * C[i] in one launch.
bool gemm_strided_batched(DType dtype, bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k,
                          double alpha, const void* a, int64_t lda, int64_t stride_a, const void* b,
                          int64_t ldb, int64_t stride_b, double beta, void* c, int64_t ldc,
                          int64_t stride_c, int64_t batch_count, int index);

// Fused D = act(alpha * op(A) @ op(B) + beta * C + bias) (column-major, bias length m)
// via muBLASLt with cached heuristic algorithm selection.
bool gemm_lt_epilogue(DType dtype, bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k,
                      double alpha, const void* a, int64_t lda, const void* b, int64_t ldb,
                      double beta, const void* c, int64_t ldc, void* d, int64_t ldd,
                      const void* bias, LtEpilogue epilogue, int index);

// Fused D = alpha * op(A) @ op(B) + beta * C + bias (convenience wrapper).
bool gemm_lt_bias(DType dtype, bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k,
                  double alpha, const void* a, int64_t lda, const void* b, int64_t ldb, double beta,
                  const void* c, int64_t ldc, void* d, int64_t ldd, const void* bias, int index);

// Native FP8 (Float8_e4m3fn / Float8_e5m2) scaled matmul via muBLASLt.
// Returns false if the device architecture or layout does not support native FP8 execution.
bool gemm_lt_fp8(DType a_dtype, DType b_dtype, DType d_dtype, bool trans_a, bool trans_b,
                 int64_t m, int64_t n, int64_t k, const void* a, int64_t lda, const void* b,
                 int64_t ldb, void* d, int64_t ldd, const float* scale_a, const float* scale_b,
                 const float* scale_d, const void* bias, bool fast_accum, int index);

// Rebind cached muBLAS handle away from ``s`` before ``s`` is destroyed.
void blas_unbind_stream(int index, musaStream_t s);

} // namespace musa
} // namespace tensorplay
