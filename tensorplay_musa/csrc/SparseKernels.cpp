// Sparse matrix multiplication on MUSA via muSPARSE (CSR SpMM).
// Provides:
//   - C entrypoint ``tp_musa_csr_spmm`` for zero-overhead CSR @ Dense on device
//   - Native ``sparse_mm`` PrivateUse1 dispatch (when sparse tensor lives on MUSA)

#include <array>
#include <cstdint>

#include <musparse.h>

#include "CpuFallback.h"
#include "Dispatcher.h"
#include "MusaAllocator.h"
#include "MusaKernels.h"
#include "MusaRuntime.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace musa {

namespace {

constexpr int kMaxDevices = 64;

musparseHandle_t sparse_handle(int index) {
    struct Handles {
        std::array<musparseHandle_t, kMaxDevices> h{};
    };
    thread_local Handles* local = new Handles();
    if (index < 0 || index >= kMaxDevices) return nullptr;
    musparseHandle_t& h = local->h[index];
    if (h == nullptr) {
        DeviceGuard guard(index);
        if (musparseCreate(&h) != MUSPARSE_STATUS_SUCCESS) return nullptr;
    }
    if (musparseSetStream(h, stream(index)) != MUSPARSE_STATUS_SUCCESS) return nullptr;
    return h;
}

bool to_musa_type(int dtype_code_val, musaDataType* dt, musaDataType* compute) {
    switch (dtype_code_val) {
        case 0: // F32
            *dt = MUSA_R_32F;
            *compute = MUSA_R_32F;
            return true;
        case 1: // F64
            *dt = MUSA_R_64F;
            *compute = MUSA_R_64F;
            return true;
        case 2: // F16
            *dt = MUSA_R_16F;
            *compute = MUSA_R_32F;
            return true;
        case 3: // BF16
            *dt = MUSA_R_16BF;
            *compute = MUSA_R_32F;
            return true;
        default:
            return false;
    }
}

bool csr_spmm_impl(int index, int64_t m, int64_t k, int64_t n, int64_t nnz, int dtype_code_val,
                   int idx_is_i64, const void* crow, const void* col, const void* vals,
                   const void* dense, void* out) {
    if (m == 0 || n == 0 || k == 0) return true;
    musparseHandle_t h = sparse_handle(index);
    if (h == nullptr) return false;
    musaDataType dt = MUSA_R_32F, compute = MUSA_R_32F;
    if (!to_musa_type(dtype_code_val, &dt, &compute)) return false;

    const musparseIndexType_t idx_type = idx_is_i64 ? MUSPARSE_INDEX_64I : MUSPARSE_INDEX_32I;
    musparseSpMatDescr_t matA = nullptr;
    musparseDnMatDescr_t matB = nullptr;
    musparseDnMatDescr_t matC = nullptr;
    auto cleanup = [&]() {
        if (matC) musparseDestroyDnMat(matC);
        if (matB) musparseDestroyDnMat(matB);
        if (matA) musparseDestroySpMat(matA);
    };

    DeviceGuard guard(index);
    if (musparseCreateCsr(&matA, m, k, nnz, const_cast<void*>(crow), const_cast<void*>(col),
                          const_cast<void*>(vals), idx_type, idx_type, MUSPARSE_INDEX_BASE_ZERO,
                          dt) != MUSPARSE_STATUS_SUCCESS) {
        cleanup();
        return false;
    }
    if (musparseCreateDnMat(&matB, k, n, n, const_cast<void*>(dense), dt, MUSPARSE_ORDER_ROW) !=
            MUSPARSE_STATUS_SUCCESS ||
        musparseCreateDnMat(&matC, m, n, n, out, dt, MUSPARSE_ORDER_ROW) !=
            MUSPARSE_STATUS_SUCCESS) {
        cleanup();
        return false;
    }

    const float af = 1.0f, bf = 0.0f;
    const double ad = 1.0, bd = 0.0;
    const void* alpha = (compute == MUSA_R_64F) ? static_cast<const void*>(&ad)
                                                : static_cast<const void*>(&af);
    const void* beta = (compute == MUSA_R_64F) ? static_cast<const void*>(&bd)
                                               : static_cast<const void*>(&bf);

    size_t ws_size = 0;
    if (musparseSpMM_bufferSize(h, MUSPARSE_OPERATION_NON_TRANSPOSE,
                                MUSPARSE_OPERATION_NON_TRANSPOSE, alpha, matA, matB, beta, matC,
                                compute, MUSPARSE_SPMM_ALG_DEFAULT,
                                &ws_size) != MUSPARSE_STATUS_SUCCESS) {
        cleanup();
        return false;
    }
    DataPtr ws;
    if (ws_size > 0) {
        ws = allocator()->allocate(ws_size, Device(DeviceType::PrivateUse1, index));
    }
    const musparseStatus_t st =
        musparseSpMM(h, MUSPARSE_OPERATION_NON_TRANSPOSE, MUSPARSE_OPERATION_NON_TRANSPOSE, alpha,
                     matA, matB, beta, matC, compute, MUSPARSE_SPMM_ALG_DEFAULT, ws.get());
    cleanup();
    return st == MUSPARSE_STATUS_SUCCESS;
}

namespace sig = kernel_signatures;

Tensor sparse_mm_kernel(const Tensor& self, const Tensor& dense) {
    if (self.is_sparse_csr() && self.device().is_privateuse1() &&
        dense.device().is_privateuse1() && self.dim() == 2 && dense.dim() == 2) {
        Tensor vals = self._values();
        Tensor crow = self._crow_indices();
        Tensor col = self._col_indices();
        Tensor d_c = to_dtype(contiguous_on_device(dense), vals.dtype());
        const auto code = dtype_code(vals.dtype());
        if (code && crow.dtype() == DType::Int32 && col.dtype() == DType::Int32) {
            const int index = index_of(self.device());
            Tensor out = empty_on({self.size(0), d_c.size(1)}, vals.dtype(), index);
            if (csr_spmm_impl(index, self.size(0), self.size(1), d_c.size(1), vals.numel(), *code,
                              0, crow.data_ptr(), col.data_ptr(), vals.data_ptr(), d_c.data_ptr(),
                              out.data_ptr())) {
                return out;
            }
        }
    }
    return cpu_fallback::Kernel<"sparse_mm", sig::sparse_mm>::call(self, dense);
}

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, MUSASparseKernels) {
    m.impl("sparse_mm", static_cast<sig::sparse_mm*>(&sparse_mm_kernel));
}

} // namespace
} // namespace musa
} // namespace tensorplay

extern "C" {

int tp_musa_csr_spmm(int device, int64_t m, int64_t k, int64_t n, int64_t nnz, int dtype_code,
                     int idx_is_i64, uintptr_t crow_ptr, uintptr_t col_ptr, uintptr_t vals_ptr,
                     uintptr_t dense_ptr, uintptr_t out_ptr) {
    const bool ok = tensorplay::musa::csr_spmm_impl(
        device, m, k, n, nnz, dtype_code, idx_is_i64, reinterpret_cast<const void*>(crow_ptr),
        reinterpret_cast<const void*>(col_ptr), reinterpret_cast<const void*>(vals_ptr),
        reinterpret_cast<const void*>(dense_ptr), reinterpret_cast<void*>(out_ptr));
    return ok ? 0 : -1;
}

} // extern "C"
