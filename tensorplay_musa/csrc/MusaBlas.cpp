#include "MusaBlas.h"

#include <array>

#include "MusaRuntime.h"

namespace tensorplay {
namespace musa {

namespace {

constexpr int kMaxDevices = 64;

struct Handles {
    std::array<mublasHandle_t, kMaxDevices> handles{};
};

mublasHandle_t handle(int index) {
    // Leaked on purpose: destroying a handle during interpreter teardown can
    // race the runtime's own shutdown.
    thread_local Handles* local = new Handles();
    if (index < 0 || index >= kMaxDevices) return nullptr;
    mublasHandle_t& h = local->handles[index];
    if (h == nullptr) {
        DeviceGuard guard(index);
        if (mublasCreate(&h) != MUBLAS_STATUS_SUCCESS) return nullptr;
    }
    if (mublasSetStream(h, stream(index)) != MUBLAS_STATUS_SUCCESS) return nullptr;
    return h;
}

bool types_of(DType dtype, musaDataType_t* type, mublasComputeType_t* compute) {
    switch (dtype) {
        case DType::Float32:
            *type = MUSA_R_32F;
            *compute = MUBLAS_COMPUTE_32F;
            return true;
        case DType::Float16:
            *type = MUSA_R_16F;
            *compute = MUBLAS_COMPUTE_32F;
            return true;
        case DType::BFloat16:
            *type = MUSA_R_16BF;
            *compute = MUBLAS_COMPUTE_32F;
            return true;
        default:
            return false;
    }
}

} // namespace

bool gemm(DType dtype, bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k, float alpha,
          const void* a, int64_t lda, const void* b, int64_t ldb, float beta, void* c,
          int64_t ldc, int index) {
    if (m == 0 || n == 0) return true;
    mublasHandle_t h = handle(index);
    if (h == nullptr) return false;
    const mublasOperation_t ta = trans_a ? MUBLAS_OP_T : MUBLAS_OP_N;
    const mublasOperation_t tb = trans_b ? MUBLAS_OP_T : MUBLAS_OP_N;
    if (dtype == DType::Float64) {
        const double da = alpha, db = beta;
        return mublasDgemm(h, ta, tb, static_cast<int>(m), static_cast<int>(n),
                           static_cast<int>(k), &da, static_cast<const double*>(a),
                           static_cast<int>(lda), static_cast<const double*>(b),
                           static_cast<int>(ldb), &db, static_cast<double*>(c),
                           static_cast<int>(ldc)) == MUBLAS_STATUS_SUCCESS;
    }
    musaDataType_t type = MUSA_R_32F;
    mublasComputeType_t compute = MUBLAS_COMPUTE_32F;
    if (!types_of(dtype, &type, &compute)) return false;
    return mublasGemmEx(h, ta, tb, static_cast<int>(m), static_cast<int>(n),
                        static_cast<int>(k), &alpha, a, type, static_cast<int>(lda), b, type,
                        static_cast<int>(ldb), &beta, c, type, static_cast<int>(ldc), compute,
                        MUBLAS_GEMM_DEFAULT) == MUBLAS_STATUS_SUCCESS;
}

bool gemm_batched(DType dtype, bool trans_a, bool trans_b, int64_t batch, int64_t m,
                  int64_t n, int64_t k, float alpha, const void* a, int64_t lda,
                  int64_t stride_a, const void* b, int64_t ldb, int64_t stride_b, float beta,
                  void* c, int64_t ldc, int64_t stride_c, int index) {
    if (batch == 0 || m == 0 || n == 0) return true;
    mublasHandle_t h = handle(index);
    if (h == nullptr) return false;
    const mublasOperation_t ta = trans_a ? MUBLAS_OP_T : MUBLAS_OP_N;
    const mublasOperation_t tb = trans_b ? MUBLAS_OP_T : MUBLAS_OP_N;
    musaDataType_t type = MUSA_R_32F;
    mublasComputeType_t compute = MUBLAS_COMPUTE_32F;
    if (dtype == DType::Float64) return false;
    if (!types_of(dtype, &type, &compute)) return false;
    return mublasGemmStridedBatchedEx(
               h, ta, tb, static_cast<int>(m), static_cast<int>(n), static_cast<int>(k),
               &alpha, a, type, static_cast<int>(lda), static_cast<long long>(stride_a), b,
               type, static_cast<int>(ldb), static_cast<long long>(stride_b), &beta, c, type,
               static_cast<int>(ldc), static_cast<long long>(stride_c),
               static_cast<int>(batch), compute, MUBLAS_GEMM_DEFAULT) ==
           MUBLAS_STATUS_SUCCESS;
}

} // namespace musa
} // namespace tensorplay