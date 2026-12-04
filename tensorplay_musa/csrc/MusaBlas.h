#pragma once

// muBLAS matrix products, one handle per thread and device bound to the
// device's stream.

#include <cstdint>

#include <mublas.h>

#include "MusaKernels.h"

namespace tensorplay {
namespace musa {

// C = alpha * op(A) @ op(B) + beta * C.
bool gemm(DType dtype, bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k, float alpha,
          const void* a, int64_t lda, const void* b, int64_t ldb, float beta, void* c,
          int64_t ldc, int index);

// Strided batched form: ``batch`` matrices, ``stride_*`` elements apart.
bool gemm_batched(DType dtype, bool trans_a, bool trans_b, int64_t batch, int64_t m,
                  int64_t n, int64_t k, float alpha, const void* a, int64_t lda,
                  int64_t stride_a, const void* b, int64_t ldb, int64_t stride_b, float beta,
                  void* c, int64_t ldc, int64_t stride_c, int index);

} // namespace musa
} // namespace tensorplay