// Scatter along one axis: every index entry names the slice of the output it
// writes, and the source carries one value per index entry.  The assign form
// stores, the accumulate form adds.

#include "device.h"

namespace tpm {

__device__ __forceinline__ void scatter_accumulate(float* p, float v) { atomicAdd(p, v); }
__device__ __forceinline__ void scatter_accumulate(double* p, double v) { atomicAdd(p, v); }
__device__ __forceinline__ void scatter_accumulate(__half* p, __half v) { atomicAdd(p, v); }
__device__ __forceinline__ void scatter_accumulate(int32_t* p, int32_t v) { atomicAdd(p, v); }
__device__ __forceinline__ void scatter_accumulate(int64_t* p, int64_t v) {
    atomicAdd(reinterpret_cast<unsigned long long*>(p), static_cast<unsigned long long>(v));
}

template <typename T, typename I, bool Add>
__global__ void scatter_kernel(T* dst, const T* src, const I* index, Scatter s) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= s.n) return;
    const int64_t t = i % s.inner;
    const int64_t row = i / s.inner;
    const int64_t j = row % s.dim;
    const int64_t o = row / s.dim;
    const int64_t pick = static_cast<int64_t>(index[i]);
    if (pick < 0 || pick >= s.self_dim) return;
    T* slot = dst + (o * s.self_dim + pick) * s.self_inner + t;
    if constexpr (Add) {
        scatter_accumulate(slot, src[i]);
    } else {
        *slot = src[i];
    }
}

#define TP_SCATTER_CASE(name, type, itype, add)                                    \
    case name:                                                                     \
        scatter_kernel<type, itype, add><<<grid, block, 0, s>>>(                   \
            static_cast<type*>(dst), static_cast<const type*>(src),                \
            static_cast<const itype*>(index), sc);                                 \
        break;

} // namespace tpm

using namespace tpm;

extern "C" int tp_musa_scatter(void* dst, const void* src, const void* index, int dtype,
                               int idx_dtype, int add, Scatter sc, musaStream_t s) {
    if (sc.n == 0) return 0;
    const int block = 256;
    const int64_t blocks = (sc.n + block - 1) / block;
    const unsigned int grid = static_cast<unsigned int>(blocks);
    if (idx_dtype == I64) {
        if (add != 0) {
            switch (dtype) {
                TP_SCATTER_CASE(F32, float, int64_t, true)
                TP_SCATTER_CASE(F64, double, int64_t, true)
                TP_SCATTER_CASE(F16, __half, int64_t, true)
                TP_SCATTER_CASE(I32, int32_t, int64_t, true)
                TP_SCATTER_CASE(I64, int64_t, int64_t, true)
                default: return 1;
            }
        } else {
            switch (dtype) {
                TP_SCATTER_CASE(F32, float, int64_t, false)
                TP_SCATTER_CASE(F64, double, int64_t, false)
                TP_SCATTER_CASE(F16, __half, int64_t, false)
                TP_SCATTER_CASE(BF16, __mt_bfloat16, int64_t, false)
                TP_SCATTER_CASE(I32, int32_t, int64_t, false)
                TP_SCATTER_CASE(I64, int64_t, int64_t, false)
                TP_SCATTER_CASE(I16, int16_t, int64_t, false)
                TP_SCATTER_CASE(I8, int8_t, int64_t, false)
                TP_SCATTER_CASE(U8, uint8_t, int64_t, false)
                TP_SCATTER_CASE(BOOL, bool, int64_t, false)
                default: return 1;
            }
        }
    } else if (idx_dtype == I32) {
        if (add != 0) {
            switch (dtype) {
                TP_SCATTER_CASE(F32, float, int32_t, true)
                TP_SCATTER_CASE(F64, double, int32_t, true)
                TP_SCATTER_CASE(F16, __half, int32_t, true)
                TP_SCATTER_CASE(I32, int32_t, int32_t, true)
                TP_SCATTER_CASE(I64, int64_t, int32_t, true)
                default: return 1;
            }
        } else {
            switch (dtype) {
                TP_SCATTER_CASE(F32, float, int32_t, false)
                TP_SCATTER_CASE(F64, double, int32_t, false)
                TP_SCATTER_CASE(F16, __half, int32_t, false)
                TP_SCATTER_CASE(BF16, __mt_bfloat16, int32_t, false)
                TP_SCATTER_CASE(I32, int32_t, int32_t, false)
                TP_SCATTER_CASE(I64, int64_t, int32_t, false)
                TP_SCATTER_CASE(I16, int16_t, int32_t, false)
                TP_SCATTER_CASE(I8, int8_t, int32_t, false)
                TP_SCATTER_CASE(U8, uint8_t, int32_t, false)
                TP_SCATTER_CASE(BOOL, bool, int32_t, false)
                default: return 1;
            }
        }
    } else {
        return 1;
    }
    return static_cast<int>(musaGetLastError());
}