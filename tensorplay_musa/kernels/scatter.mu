// Scatter along one axis and the dimension-indexed copy, accumulate and fill
// family: every index entry names the slice of the output it writes, and the
// source carries one value per index entry.  The assign form stores, the
// accumulate form adds, and the fill form stores one scalar everywhere.

#include <type_traits>

#include "device.h"

namespace tpm {

__device__ __forceinline__ void scatter_accumulate(float* p, float v) { atomicAdd(p, v); }
__device__ __forceinline__ void scatter_accumulate(double* p, double v) { atomicAdd(p, v); }
__device__ __forceinline__ void scatter_accumulate(__half* p, __half v) { atomicAdd(p, v); }
__device__ __forceinline__ void scatter_accumulate(int32_t* p, int32_t v) { atomicAdd(p, v); }
__device__ __forceinline__ void scatter_accumulate(int64_t* p, int64_t v) {
    atomicAdd(reinterpret_cast<unsigned long long*>(p), static_cast<unsigned long long>(v));
}

// A scalar constant keeps the exact integer payload for integral dtypes and
// rounds through float for the reduced-precision floats.
template <typename T>
__device__ __forceinline__ T constant_value(double f, int64_t iv) {
    if constexpr (std::is_same_v<T, double>) return f;
    else if constexpr (std::is_integral_v<T>) return static_cast<T>(iv);
    else return Scalar<T>::from(static_cast<float>(f));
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

// Mode 0 copies, mode 1 accumulates, mode 2 fills.  The index is one value per
// destination slice, laid out as [outer][dim][inner] in the source.
template <typename T, typename I, int Mode>
__global__ void dim_index_kernel(T* dst, const T* src, const I* index, Scatter s, double f,
                                 int64_t iv) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= s.n) return;
    const int64_t t = i % s.inner;
    const int64_t row = i / s.inner;
    const int64_t k = row % s.dim;
    const int64_t o = row / s.dim;
    int64_t pick = static_cast<int64_t>(index[k]);
    if constexpr (Mode == 2) {
        if (pick < 0) pick += s.self_dim;
    }
    if (pick < 0 || pick >= s.self_dim) return;
    T* slot = dst + (o * s.self_dim + pick) * s.self_inner + t;
    if constexpr (Mode == 2) {
        *slot = constant_value<T>(f, iv);
    } else {
        const T v = s.src_scalar ? src[0] : src[i];
        if constexpr (Mode == 1) {
            scatter_accumulate(slot, v);
        } else {
            *slot = v;
        }
    }
}

#define TP_SCATTER_CASE(name, type, itype, add)                                    \
    case name:                                                                     \
        scatter_kernel<type, itype, add><<<grid, block, 0, s>>>(                   \
            static_cast<type*>(dst), static_cast<const type*>(src),                \
            static_cast<const itype*>(index), sc);                                 \
        break;

#define TP_DIM_ASSIGN_CASE(name, type, itype)                                      \
    case name:                                                                     \
        dim_index_kernel<type, itype, 0><<<grid, block, 0, s>>>(                   \
            static_cast<type*>(dst), static_cast<const type*>(src),                \
            static_cast<const itype*>(index), sc, f, iv);                          \
        break;

#define TP_DIM_ADD_CASE(name, type, itype)                                         \
    case name:                                                                     \
        dim_index_kernel<type, itype, 1><<<grid, block, 0, s>>>(                   \
            static_cast<type*>(dst), static_cast<const type*>(src),                \
            static_cast<const itype*>(index), sc, f, iv);                          \
        break;

#define TP_DIM_FILL_CASE(name, type, itype)                                        \
    case name:                                                                     \
        dim_index_kernel<type, itype, 2><<<grid, block, 0, s>>>(                   \
            static_cast<type*>(dst), static_cast<const type*>(src),                \
            static_cast<const itype*>(index), sc, f, iv);                          \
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

extern "C" int tp_musa_index_dim(void* dst, const void* src, const void* index, int dtype,
                                 int idx_dtype, int mode, Scatter sc, double f, int64_t iv,
                                 musaStream_t s) {
    if (sc.n == 0) return 0;
    const int block = 256;
    const int64_t blocks = (sc.n + block - 1) / block;
    const unsigned int grid = static_cast<unsigned int>(blocks);
    const bool one_d = idx_dtype == I64;
    const bool two_d = idx_dtype == I32;
    if (!one_d && !two_d) return 1;
    if (mode == 2) {
        if (one_d) {
            switch (dtype) {
                TP_DIM_FILL_CASE(F32, float, int64_t)
                TP_DIM_FILL_CASE(F64, double, int64_t)
                TP_DIM_FILL_CASE(F16, __half, int64_t)
                TP_DIM_FILL_CASE(BF16, __mt_bfloat16, int64_t)
                TP_DIM_FILL_CASE(I32, int32_t, int64_t)
                TP_DIM_FILL_CASE(I64, int64_t, int64_t)
                TP_DIM_FILL_CASE(I16, int16_t, int64_t)
                TP_DIM_FILL_CASE(I8, int8_t, int64_t)
                TP_DIM_FILL_CASE(U8, uint8_t, int64_t)
                TP_DIM_FILL_CASE(BOOL, bool, int64_t)
                default: return 1;
            }
            return static_cast<int>(musaGetLastError());
        }
        switch (dtype) {
            TP_DIM_FILL_CASE(F32, float, int32_t)
            TP_DIM_FILL_CASE(F64, double, int32_t)
            TP_DIM_FILL_CASE(F16, __half, int32_t)
            TP_DIM_FILL_CASE(BF16, __mt_bfloat16, int32_t)
            TP_DIM_FILL_CASE(I32, int32_t, int32_t)
            TP_DIM_FILL_CASE(I64, int64_t, int32_t)
            TP_DIM_FILL_CASE(I16, int16_t, int32_t)
            TP_DIM_FILL_CASE(I8, int8_t, int32_t)
            TP_DIM_FILL_CASE(U8, uint8_t, int32_t)
            TP_DIM_FILL_CASE(BOOL, bool, int32_t)
            default: return 1;
        }
    } else if (mode == 1) {
        if (one_d) {
            switch (dtype) {
                TP_DIM_ADD_CASE(F32, float, int64_t)
                TP_DIM_ADD_CASE(F64, double, int64_t)
                TP_DIM_ADD_CASE(F16, __half, int64_t)
                TP_DIM_ADD_CASE(I32, int32_t, int64_t)
                TP_DIM_ADD_CASE(I64, int64_t, int64_t)
                default: return 1;
            }
            return static_cast<int>(musaGetLastError());
        }
        switch (dtype) {
            TP_DIM_ADD_CASE(F32, float, int32_t)
            TP_DIM_ADD_CASE(F64, double, int32_t)
            TP_DIM_ADD_CASE(F16, __half, int32_t)
            TP_DIM_ADD_CASE(I32, int32_t, int32_t)
            TP_DIM_ADD_CASE(I64, int64_t, int32_t)
            default: return 1;
        }
    } else {
        if (one_d) {
            switch (dtype) {
                TP_DIM_ASSIGN_CASE(F32, float, int64_t)
                TP_DIM_ASSIGN_CASE(F64, double, int64_t)
                TP_DIM_ASSIGN_CASE(F16, __half, int64_t)
                TP_DIM_ASSIGN_CASE(BF16, __mt_bfloat16, int64_t)
                TP_DIM_ASSIGN_CASE(I32, int32_t, int64_t)
                TP_DIM_ASSIGN_CASE(I64, int64_t, int64_t)
                TP_DIM_ASSIGN_CASE(I16, int16_t, int64_t)
                TP_DIM_ASSIGN_CASE(I8, int8_t, int64_t)
                TP_DIM_ASSIGN_CASE(U8, uint8_t, int64_t)
                TP_DIM_ASSIGN_CASE(BOOL, bool, int64_t)
                default: return 1;
            }
            return static_cast<int>(musaGetLastError());
        }
        switch (dtype) {
            TP_DIM_ASSIGN_CASE(F32, float, int32_t)
            TP_DIM_ASSIGN_CASE(F64, double, int32_t)
            TP_DIM_ASSIGN_CASE(F16, __half, int32_t)
            TP_DIM_ASSIGN_CASE(BF16, __mt_bfloat16, int32_t)
            TP_DIM_ASSIGN_CASE(I32, int32_t, int32_t)
            TP_DIM_ASSIGN_CASE(I64, int64_t, int32_t)
            TP_DIM_ASSIGN_CASE(I16, int16_t, int32_t)
            TP_DIM_ASSIGN_CASE(I8, int8_t, int32_t)
            TP_DIM_ASSIGN_CASE(U8, uint8_t, int32_t)
            TP_DIM_ASSIGN_CASE(BOOL, bool, int32_t)
            default: return 1;
        }
    }
    return static_cast<int>(musaGetLastError());
}