// Elementwise unary math, binary arithmetic and the scalar affine transform.

#include "device.h"

namespace tpm {

template <typename T>
__device__ __forceinline__ T unary_value(int op, T x) {
    return Scalar<T>::from(unary_apply(op, Scalar<T>::to_float(x)));
}

template <>
__device__ __forceinline__ int64_t unary_value<int64_t>(int op, int64_t x) {
    switch (op) {
        case UN_NEG: return -x;
        case UN_ABS: return x < 0 ? -x : x;
        case UN_SIGN: return x > 0 ? 1 : (x < 0 ? -1 : 0);
        case UN_SQUARE: return x * x;
        case UN_FLOOR:
        case UN_CEIL:
        case UN_ROUND:
        case UN_TRUNC: return x;
        default: return x;
    }
}

template <>
__device__ __forceinline__ int32_t unary_value<int32_t>(int op, int32_t x) {
    return static_cast<int32_t>(unary_value<int64_t>(op, x));
}

template <>
__device__ __forceinline__ int16_t unary_value<int16_t>(int op, int16_t x) {
    return static_cast<int16_t>(unary_value<int64_t>(op, x));
}

template <>
__device__ __forceinline__ int8_t unary_value<int8_t>(int op, int8_t x) {
    return static_cast<int8_t>(unary_value<int64_t>(op, x));
}

template <>
__device__ __forceinline__ uint8_t unary_value<uint8_t>(int op, uint8_t x) {
    return static_cast<uint8_t>(unary_value<int64_t>(op, x));
}

template <typename T>
__device__ __forceinline__ T binary_value(int op, T a, T b) {
    return Scalar<T>::from(binary_apply(op, Scalar<T>::to_float(a), Scalar<T>::to_float(b)));
}

template <>
__device__ __forceinline__ int64_t binary_value<int64_t>(int op, int64_t a, int64_t b) {
    switch (op) {
        case BIN_ADD: return a + b;
        case BIN_SUB: return a - b;
        case BIN_MUL: return a * b;
        case BIN_MAX: return a > b ? a : b;
        case BIN_MIN: return a < b ? a : b;
        default: return a;
    }
}

template <>
__device__ __forceinline__ int32_t binary_value<int32_t>(int op, int32_t a, int32_t b) {
    return static_cast<int32_t>(binary_value<int64_t>(op, a, b));
}

template <>
__device__ __forceinline__ int16_t binary_value<int16_t>(int op, int16_t a, int16_t b) {
    return static_cast<int16_t>(binary_value<int64_t>(op, a, b));
}

template <>
__device__ __forceinline__ int8_t binary_value<int8_t>(int op, int8_t a, int8_t b) {
    return static_cast<int8_t>(binary_value<int64_t>(op, a, b));
}

template <>
__device__ __forceinline__ uint8_t binary_value<uint8_t>(int op, uint8_t a, uint8_t b) {
    return static_cast<uint8_t>(binary_value<int64_t>(op, a, b));
}

template <typename T>
__global__ void unary_kernel(void* dst, const void* src, int op, int64_t n) {
    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    const T* in = static_cast<const T*>(src);
    T* out = static_cast<T*>(dst);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += step) {
        out[i] = unary_value<T>(op, in[i]);
    }
}

template <typename T>
__global__ void binary_kernel(Geo g, void* dst, const void* a, const void* b, int op) {
    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    const T* lhs = static_cast<const T*>(a);
    const T* rhs = static_cast<const T*>(b);
    T* out = static_cast<T*>(dst);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < g.n;
         i += step) {
        const int64_t ai = geo_offset(g, i, g.a_stride);
        const int64_t bi = geo_offset(g, i, g.b_stride);
        const int64_t ci = geo_offset(g, i, g.c_stride);
        out[ci] = binary_value<T>(op, lhs[ai], rhs[bi]);
    }
}

template <typename T>
__global__ void affine_kernel(void* dst, const void* src, double alpha, double beta, int64_t n) {
    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    const T* in = static_cast<const T*>(src);
    T* out = static_cast<T*>(dst);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += step) {
        out[i] = Scalar<T>::from(static_cast<float>(alpha * Scalar<T>::to_float(in[i]) + beta));
    }
}

template <>
__global__ void affine_kernel<int64_t>(void* dst, const void* src, double alpha, double beta,
                                       int64_t n) {
    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    const int64_t a = static_cast<int64_t>(alpha);
    const int64_t b = static_cast<int64_t>(beta);
    const int64_t* in = static_cast<const int64_t*>(src);
    int64_t* out = static_cast<int64_t*>(dst);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += step) {
        out[i] = a * in[i] + b;
    }
}

} // namespace tpm

using namespace tpm;

#define TP_UNARY_CASE(name, type)                                             \
    case name:                                                                \
        unary_kernel<type><<<grid, block, 0, s>>>(dst, src, op, n);           \
        break;

extern "C" int tp_musa_unary(void* dst, const void* src, int dtype, int op, int64_t n,
                             musaStream_t s) {
    if (n == 0) return 0;
    const int block = 256;
    const int grid = static_cast<int>((n + block - 1) / block < 4096 ? (n + block - 1) / block
                                                                     : 4096);
    switch (dtype) {
        TP_UNARY_CASE(F32, float)
        TP_UNARY_CASE(F64, double)
        TP_UNARY_CASE(F16, __half)
        TP_UNARY_CASE(BF16, __mt_bfloat16)
        TP_UNARY_CASE(I32, int32_t)
        TP_UNARY_CASE(I64, int64_t)
        TP_UNARY_CASE(I16, int16_t)
        TP_UNARY_CASE(I8, int8_t)
        TP_UNARY_CASE(U8, uint8_t)
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

#define TP_BINARY_CASE(name, type)                                            \
    case name:                                                                \
        binary_kernel<type><<<grid, block, 0, s>>>(g, dst, a, b, op);         \
        break;

extern "C" int tp_musa_binary(void* dst, const void* a, const void* b, int dtype, int op,
                              Geo g, musaStream_t s) {
    if (g.n == 0) return 0;
    const int block = 256;
    const int grid = static_cast<int>((g.n + block - 1) / block < 4096
                                          ? (g.n + block - 1) / block
                                          : 4096);
    switch (dtype) {
        TP_BINARY_CASE(F32, float)
        TP_BINARY_CASE(F64, double)
        TP_BINARY_CASE(F16, __half)
        TP_BINARY_CASE(BF16, __mt_bfloat16)
        TP_BINARY_CASE(I32, int32_t)
        TP_BINARY_CASE(I64, int64_t)
        TP_BINARY_CASE(I16, int16_t)
        TP_BINARY_CASE(I8, int8_t)
        TP_BINARY_CASE(U8, uint8_t)
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

#define TP_AFFINE_CASE(name, type)                                            \
    case name:                                                                \
        affine_kernel<type><<<grid, block, 0, s>>>(dst, src, alpha, beta, n); \
        break;

extern "C" int tp_musa_affine(void* dst, const void* src, int dtype, double alpha, double beta,
                              int64_t n, musaStream_t s) {
    if (n == 0) return 0;
    const int block = 256;
    const int grid = static_cast<int>((n + block - 1) / block < 4096 ? (n + block - 1) / block
                                                                     : 4096);
    switch (dtype) {
        TP_AFFINE_CASE(F32, float)
        TP_AFFINE_CASE(F64, double)
        TP_AFFINE_CASE(F16, __half)
        TP_AFFINE_CASE(BF16, __mt_bfloat16)
        TP_AFFINE_CASE(I32, int32_t)
        TP_AFFINE_CASE(I64, int64_t)
        TP_AFFINE_CASE(I16, int16_t)
        TP_AFFINE_CASE(I8, int8_t)
        TP_AFFINE_CASE(U8, uint8_t)
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}