// Elementwise unary math, binary arithmetic and the scalar affine transform.

#include <type_traits>

#include "device.h"

namespace tpm {

template <typename T>
__device__ __forceinline__ T unary_value(int op, T x, float p0, float p1) {
    return Scalar<T>::from(unary_apply(op, Scalar<T>::to_float(x), p0, p1));
}

template <>
__device__ __forceinline__ int64_t unary_value<int64_t>(int op, int64_t x, float p0, float p1) {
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
__device__ __forceinline__ int32_t unary_value<int32_t>(int op, int32_t x, float p0, float p1) {
    return static_cast<int32_t>(unary_value<int64_t>(op, x, p0, p1));
}

template <>
__device__ __forceinline__ int16_t unary_value<int16_t>(int op, int16_t x, float p0, float p1) {
    return static_cast<int16_t>(unary_value<int64_t>(op, x, p0, p1));
}

template <>
__device__ __forceinline__ int8_t unary_value<int8_t>(int op, int8_t x, float p0, float p1) {
    return static_cast<int8_t>(unary_value<int64_t>(op, x, p0, p1));
}

template <>
__device__ __forceinline__ uint8_t unary_value<uint8_t>(int op, uint8_t x, float p0, float p1) {
    return static_cast<uint8_t>(unary_value<int64_t>(op, x, p0, p1));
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

// 4-wide and 2-wide forms of the unary transform.  The math still runs in
// float per lane; the wide load/store is what the memory path gains.
__device__ __forceinline__ float4 unary_value4(int op, float4 v, float p0, float p1) {
    return make_float4(unary_value<float>(op, v.x, p0, p1),
                       unary_value<float>(op, v.y, p0, p1),
                       unary_value<float>(op, v.z, p0, p1),
                       unary_value<float>(op, v.w, p0, p1));
}

__device__ __forceinline__ __half2 unary_value2(int op, __half2 v, float p0, float p1) {
    const float2 f = __half22float2(v);
    return __floats2half2_rn(unary_value<float>(op, f.x, p0, p1),
                             unary_value<float>(op, f.y, p0, p1));
}

// Contiguous unary map.  float32 walks four elements per 128-bit access and
// float16 walks two per 32-bit access; every other dtype and the ragged tail
// fall through to the scalar body.
template <typename T>
__global__ void unary_kernel(void* dst, const void* src, int op, int64_t n, float p0, float p1) {
    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    const T* in = static_cast<const T*>(src);
    T* out = static_cast<T*>(dst);
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if constexpr (std::is_same_v<T, float>) {
        const auto base_in = reinterpret_cast<uintptr_t>(in);
        const auto base_out = reinterpret_cast<uintptr_t>(out);
        if ((base_in | base_out) % 16 == 0) {
            const int64_t nv = n >> 2;
            for (int64_t v = i; v < nv; v += step) {
                const int64_t base = v << 2;
                *reinterpret_cast<float4*>(out + base) =
                    unary_value4(op, *reinterpret_cast<const float4*>(in + base), p0, p1);
            }
            for (int64_t j = (nv << 2) + i; j < n; j += step)
                out[j] = unary_value<float>(op, in[j], p0, p1);
        } else {
            for (int64_t j = i; j < n; j += step) out[j] = unary_value<float>(op, in[j], p0, p1);
        }
    } else if constexpr (std::is_same_v<T, __half>) {
        const auto base_in = reinterpret_cast<uintptr_t>(in);
        const auto base_out = reinterpret_cast<uintptr_t>(out);
        if ((base_in | base_out) % 4 == 0) {
            const int64_t nv = n >> 1;
            for (int64_t v = i; v < nv; v += step) {
                const int64_t base = v << 1;
                *reinterpret_cast<__half2*>(out + base) =
                    unary_value2(op, *reinterpret_cast<const __half2*>(in + base), p0, p1);
            }
            if ((n & 1) != 0 && i == 0) out[n - 1] = unary_value<__half>(op, in[n - 1], p0, p1);
        } else {
            for (int64_t j = i; j < n; j += step) out[j] = unary_value<__half>(op, in[j], p0, p1);
        }
    } else {
        for (int64_t j = i; j < n; j += step) out[j] = unary_value<T>(op, in[j], p0, p1);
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

// Ordering and equality on the operand's own values: integers compare at
// their width, the floating widths compare in their own precision.  A NaN is
// unequal to everything and ordered against nothing, which the comparisons
// below leave to the hardware's own rules.
template <typename T>
__device__ __forceinline__ bool compare_value(int op, T a, T b) {
    if constexpr (std::is_integral_v<T>) {
        switch (op) {
            case CMP_EQ: return a == b;
            case CMP_NE: return a != b;
            case CMP_LT: return a < b;
            case CMP_LE: return a <= b;
            case CMP_GT: return a > b;
            case CMP_GE: return a >= b;
            default: return false;
        }
    } else {
        const auto fa = Scalar<T>::to_float(a);
        const auto fb = Scalar<T>::to_float(b);
        switch (op) {
            case CMP_EQ: return fa == fb;
            case CMP_NE: return fa != fb;
            case CMP_LT: return fa < fb;
            case CMP_LE: return fa <= fb;
            case CMP_GT: return fa > fb;
            case CMP_GE: return fa >= fb;
            default: return false;
        }
    }
}

// Selects between two operands by a boolean condition, all three broadcast to
// the result shape (the condition's strides ride in ``d_stride``).
template <typename T>
__global__ void where_kernel(void* dst, const void* condition, const void* a, const void* b,
                             Geo g) {
    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    const uint8_t* cond = static_cast<const uint8_t*>(condition);
    const T* lhs = static_cast<const T*>(a);
    const T* rhs = static_cast<const T*>(b);
    T* out = static_cast<T*>(dst);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < g.n;
         i += step) {
        const int64_t ai = geo_offset(g, i, g.a_stride);
        const int64_t bi = geo_offset(g, i, g.b_stride);
        const int64_t di = geo_offset(g, i, g.d_stride);
        const int64_t ci = geo_offset(g, i, g.c_stride);
        out[ci] = cond[di] != 0 ? lhs[ai] : rhs[bi];
    }
}

// Picks one plane of the input for every entry of a 1-D index: the output
// replaces axis ``dim`` with the index length and borrows the output shape's
// other coordinates unchanged.  ``g.a_stride`` carries the input strides.
__device__ __forceinline__ int64_t pick_index(const void* index, int idx_dtype, int64_t at) {
    return idx_dtype == I64 ? static_cast<const int64_t*>(index)[at]
                            : static_cast<const int32_t*>(index)[at];
}

template <typename T>
__global__ void index_select_kernel(void* dst, const void* src, const void* index,
                                    int idx_dtype, int dim, int64_t wrap, Geo g) {
    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    const T* in = static_cast<const T*>(src);
    T* out = static_cast<T*>(dst);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < g.n;
         i += step) {
        int64_t offset = 0;
        int64_t remainder = i;
        for (int d = g.nd - 1; d >= 0; --d) {
            const int64_t size = g.sizes[d];
            int64_t coord = size == 0 ? 0 : remainder % size;
            remainder = size == 0 ? 0 : remainder / size;
            if (d == dim) {
                coord = pick_index(index, idx_dtype, coord);
                if (wrap > 0 && coord < 0) coord += wrap;
            }
            offset += coord * g.a_stride[d];
        }
        out[i] = in[offset];
    }
}

// Gathers by an index of the output's own shape: the coordinate along ``dim``
// comes from the index entry at the same output position, every other
// coordinate follows the output position.
template <typename T>
__global__ void gather_kernel(void* dst, const void* src, const void* index, int idx_dtype,
                              int dim, Geo g) {
    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    const T* in = static_cast<const T*>(src);
    T* out = static_cast<T*>(dst);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < g.n;
         i += step) {
        int64_t offset = 0;
        int64_t remainder = i;
        const int64_t picked = pick_index(index, idx_dtype, i);
        for (int d = g.nd - 1; d >= 0; --d) {
            const int64_t size = g.sizes[d];
            int64_t coord = size == 0 ? 0 : remainder % size;
            remainder = size == 0 ? 0 : remainder / size;
            if (d == dim) coord = picked;
            offset += coord * g.a_stride[d];
        }
        out[i] = in[offset];
    }
}

template <typename T>
__device__ __forceinline__ bool logical_truth(T v) {
    if constexpr (std::is_integral_v<T>) return v != 0;
    else return Scalar<T>::to_float(v) != 0;
}

template <typename T>
__global__ void logical_kernel(void* dst, const void* a, const void* b, int op, Geo g) {
    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    const T* lhs = static_cast<const T*>(a);
    const T* rhs = static_cast<const T*>(b);
    uint8_t* out = static_cast<uint8_t*>(dst);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < g.n;
         i += step) {
        const int64_t ai = geo_offset(g, i, g.a_stride);
        const int64_t bi = geo_offset(g, i, g.b_stride);
        const int64_t ci = geo_offset(g, i, g.c_stride);
        const bool x = logical_truth<T>(lhs[ai]);
        const bool y = logical_truth<T>(rhs[bi]);
        bool r = false;
        switch (op) {
            case LOG_AND: r = x && y; break;
            case LOG_OR: r = x || y; break;
            case LOG_XOR: r = x != y; break;
            default: break;
        }
        out[ci] = r ? 1 : 0;
    }
}

template <typename T>
__device__ __forceinline__ T compare_constant(double value, int64_t ivalue) {
    if constexpr (std::is_same_v<T, double>) return value;
    else if constexpr (std::is_integral_v<T>) return static_cast<T>(ivalue);
    else return Scalar<T>::from(static_cast<float>(value));
}

template <typename T>
__global__ void compare_kernel(void* dst, const void* a, const void* b, int op, Geo g) {
    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    const T* lhs = static_cast<const T*>(a);
    const T* rhs = static_cast<const T*>(b);
    uint8_t* out = static_cast<uint8_t*>(dst);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < g.n;
         i += step) {
        const int64_t ai = geo_offset(g, i, g.a_stride);
        const int64_t bi = geo_offset(g, i, g.b_stride);
        const int64_t ci = geo_offset(g, i, g.c_stride);
        out[ci] = compare_value<T>(op, lhs[ai], rhs[bi]) ? 1 : 0;
    }
}

template <typename T>
__global__ void compare_scalar_kernel(void* dst, const void* src, int op, double value,
                                      int64_t ivalue, int64_t n) {
    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    const T* in = static_cast<const T*>(src);
    uint8_t* out = static_cast<uint8_t*>(dst);
    const T rhs = compare_constant<T>(value, ivalue);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += step) {
        out[i] = compare_value<T>(op, in[i], rhs) ? 1 : 0;
    }
}

__device__ __forceinline__ float4 affine_value4(float4 v, float alpha, float beta) {
    return make_float4(alpha * v.x + beta, alpha * v.y + beta, alpha * v.z + beta,
                       alpha * v.w + beta);
}

__device__ __forceinline__ __half2 affine_value2(__half2 v, float alpha, float beta) {
    const float2 f = __half22float2(v);
    return __floats2half2_rn(alpha * f.x + beta, alpha * f.y + beta);
}

template <typename T>
__global__ void affine_kernel(void* dst, const void* src, double alpha, double beta, int64_t n) {
    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    const T* in = static_cast<const T*>(src);
    T* out = static_cast<T*>(dst);
    const float a = static_cast<float>(alpha);
    const float b = static_cast<float>(beta);
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if constexpr (std::is_same_v<T, float>) {
        const auto base_in = reinterpret_cast<uintptr_t>(in);
        const auto base_out = reinterpret_cast<uintptr_t>(out);
        if ((base_in | base_out) % 16 == 0) {
            const int64_t nv = n >> 2;
            for (int64_t v = i; v < nv; v += step) {
                const int64_t base = v << 2;
                *reinterpret_cast<float4*>(out + base) =
                    affine_value4(*reinterpret_cast<const float4*>(in + base), a, b);
            }
            for (int64_t j = (nv << 2) + i; j < n; j += step)
                out[j] = static_cast<float>(alpha * in[j] + beta);
        } else {
            for (int64_t j = i; j < n; j += step)
                out[j] = static_cast<float>(alpha * in[j] + beta);
        }
    } else if constexpr (std::is_same_v<T, __half>) {
        const auto base_in = reinterpret_cast<uintptr_t>(in);
        const auto base_out = reinterpret_cast<uintptr_t>(out);
        if ((base_in | base_out) % 4 == 0) {
            const int64_t nv = n >> 1;
            for (int64_t v = i; v < nv; v += step) {
                const int64_t base = v << 1;
                *reinterpret_cast<__half2*>(out + base) =
                    affine_value2(*reinterpret_cast<const __half2*>(in + base), a, b);
            }
            if ((n & 1) != 0 && i == 0)
                out[n - 1] = Scalar<__half>::from(static_cast<float>(alpha * Scalar<__half>::to_float(in[n - 1]) + beta));
        } else {
            for (int64_t j = i; j < n; j += step)
                out[j] = Scalar<__half>::from(static_cast<float>(alpha * Scalar<__half>::to_float(in[j]) + beta));
        }
    } else {
        for (int64_t j = i; j < n; j += step)
            out[j] = Scalar<T>::from(static_cast<float>(alpha * Scalar<T>::to_float(in[j]) + beta));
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
        unary_kernel<type><<<grid, block, 0, s>>>(dst, src, op, n, p0, p1);   \
        break;

extern "C" int tp_musa_unary(void* dst, const void* src, int dtype, int op, int64_t n,
                             float p0, float p1, musaStream_t s) {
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

#define TP_COMPARE_CASE(name, type)                                           \
    case name:                                                                 \
        compare_kernel<type><<<grid, block, 0, s>>>(dst, a, b, op, g);        \
        break;

extern "C" int tp_musa_compare(void* dst, const void* a, const void* b, int dtype, int op,
                               Geo g, musaStream_t s) {
    if (g.n == 0) return 0;
    const int block = 256;
    const int grid = static_cast<int>((g.n + block - 1) / block < 4096
                                          ? (g.n + block - 1) / block
                                          : 4096);
    switch (dtype) {
        TP_COMPARE_CASE(F32, float)
        TP_COMPARE_CASE(F64, double)
        TP_COMPARE_CASE(F16, __half)
        TP_COMPARE_CASE(BF16, __mt_bfloat16)
        TP_COMPARE_CASE(I32, int32_t)
        TP_COMPARE_CASE(I64, int64_t)
        TP_COMPARE_CASE(I16, int16_t)
        TP_COMPARE_CASE(I8, int8_t)
        TP_COMPARE_CASE(U8, uint8_t)
        TP_COMPARE_CASE(BOOL, bool)
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

#define TP_INDEX_SELECT_CASE(name, type)                                      \
    case name:                                                                \
        index_select_kernel<type><<<grid, block, 0, s>>>(                     \
            dst, src, index, idx_dtype, dim, wrap, g);                        \
        break;

extern "C" int tp_musa_index_select(void* dst, const void* src, const void* index, int dtype,
                                    int idx_dtype, int dim, int64_t wrap, Geo g, musaStream_t s) {
    if (g.n == 0) return 0;
    const int block = 256;
    const int grid = static_cast<int>((g.n + block - 1) / block < 4096
                                          ? (g.n + block - 1) / block
                                          : 4096);
    if (idx_dtype == I64 || idx_dtype == I32) {
        switch (dtype) {
            TP_INDEX_SELECT_CASE(F32, float)
            TP_INDEX_SELECT_CASE(F16, __half)
            TP_INDEX_SELECT_CASE(BF16, __mt_bfloat16)
            TP_INDEX_SELECT_CASE(I64, int64_t)
            TP_INDEX_SELECT_CASE(I32, int32_t)
            TP_INDEX_SELECT_CASE(I16, int16_t)
            TP_INDEX_SELECT_CASE(I8, int8_t)
            TP_INDEX_SELECT_CASE(U8, uint8_t)
            TP_INDEX_SELECT_CASE(BOOL, bool)
            default: return 1;
        }
    }
    return static_cast<int>(musaGetLastError());
}
#define TP_GATHER_CASE(name, type)                                            \
    case name:                                                                \
        gather_kernel<type><<<grid, block, 0, s>>>(                            \
            dst, src, index, idx_dtype, dim, g);                              \
        break;

extern "C" int tp_musa_gather(void* dst, const void* src, const void* index, int dtype,
                              int idx_dtype, int dim, Geo g, musaStream_t s) {
    if (g.n == 0) return 0;
    const int block = 256;
    const int grid = static_cast<int>((g.n + block - 1) / block < 4096
                                          ? (g.n + block - 1) / block
                                          : 4096);
    if (idx_dtype == I64 || idx_dtype == I32) {
        switch (dtype) {
            TP_GATHER_CASE(F32, float)
            TP_GATHER_CASE(F16, __half)
            TP_GATHER_CASE(BF16, __mt_bfloat16)
            TP_GATHER_CASE(I64, int64_t)
            TP_GATHER_CASE(I32, int32_t)
            TP_GATHER_CASE(I16, int16_t)
            TP_GATHER_CASE(I8, int8_t)
            TP_GATHER_CASE(U8, uint8_t)
            TP_GATHER_CASE(BOOL, bool)
            default: return 1;
        }
    }
    return static_cast<int>(musaGetLastError());
}
// ============================================================ masked selection

// Inclusive Hillis-Steele scan over the block: every thread ends up with the
// number of selected entries at or before it.  ``sh`` must hold blockDim
// entries and is left holding those inclusive counts.
__device__ __forceinline__ int64_t block_inclusive_scan(int64_t hit, int64_t* sh) {
    const int tid = threadIdx.x;
    sh[tid] = hit;
    __syncthreads();
    for (int off = 1; off < static_cast<int>(blockDim.x); off <<= 1) {
        const int64_t v = tid >= off ? sh[tid - off] : 0;
        __syncthreads();
        sh[tid] += v;
        __syncthreads();
    }
    return sh[tid];
}

// One count per block.  Writing per block instead of accumulating a global
// counter keeps the order of the entries independent of scheduling.
__global__ void masked_counts_kernel(const uint8_t* mask, Geo g, int64_t* counts) {
    extern __shared__ int64_t sh[];
    const int tid = threadIdx.x;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
    const int64_t hit = (i < g.n && mask[geo_offset(g, i, g.d_stride)] != 0) ? 1 : 0;
    block_inclusive_scan(hit, sh);
    if (tid == blockDim.x - 1) counts[blockIdx.x] = sh[tid];
}

// Exclusive prefix over the per-block counts in block order, plus the grand
// total.  One block of threads walks the counts in contiguous chunks so the
// scan stays deterministic for any number of blocks.
__global__ void masked_scan_kernel(const int64_t* counts, int64_t block_count, int64_t* offsets,
                                   int64_t* total) {
    extern __shared__ int64_t sh[];
    const int tid = threadIdx.x;
    const int threads = static_cast<int>(blockDim.x);
    const int64_t chunk = (block_count + threads - 1) / threads;
    int64_t sum = 0;
    for (int64_t k = 0; k < chunk; ++k) {
        const int64_t idx = static_cast<int64_t>(tid) * chunk + k;
        if (idx < block_count) sum += counts[idx];
    }
    sh[tid] = sum;
    __syncthreads();
    for (int off = 1; off < threads; off <<= 1) {
        const int64_t v = tid >= off ? sh[tid - off] : 0;
        __syncthreads();
        sh[tid] += v;
        __syncthreads();
    }
    int64_t running = sh[tid] - sum;
    for (int64_t k = 0; k < chunk; ++k) {
        const int64_t idx = static_cast<int64_t>(tid) * chunk + k;
        if (idx < block_count) {
            offsets[idx] = running;
            running += counts[idx];
        }
    }
    if (tid == threads - 1) *total = sh[tid];
}

extern "C" int tp_musa_masked_count(const void* mask, Geo g, void* counts, void* offsets,
                                    void* total, musaStream_t s) {
    if (g.n == 0) return 0;
    const int block = 256;
    const int64_t blocks = (g.n + block - 1) / block;
    masked_counts_kernel<<<static_cast<unsigned int>(blocks), block, block * sizeof(int64_t), s>>>(
        static_cast<const uint8_t*>(mask), g, static_cast<int64_t*>(counts));
    masked_scan_kernel<<<1, 1024, 1024 * sizeof(int64_t), s>>>(
        static_cast<const int64_t*>(counts), blocks, static_cast<int64_t*>(offsets),
        static_cast<int64_t*>(total));
    return static_cast<int>(musaGetLastError());
}

// Streams the selected entries into a compact output in mask order.  Each
// block writes at the offset the scan assigned to its block index, so the
// result order follows the mask and not the scheduler.
template <typename T>
__global__ void masked_select_kernel(T* dst, const T* src, const uint8_t* mask,
                                     const int64_t* offsets, Geo g) {
    extern __shared__ int64_t sh[];
    const int tid = threadIdx.x;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
    const int64_t hit = (i < g.n && mask[geo_offset(g, i, g.d_stride)] != 0) ? 1 : 0;
    block_inclusive_scan(hit, sh);
    const int64_t before = tid > 0 ? sh[tid - 1] : 0;
    if (hit) dst[offsets[blockIdx.x] + before] = src[geo_offset(g, i, g.a_stride)];
}

// Inverse of the selection: consumes the source in mask order and writes it
// at the selected positions of the contiguous output.
template <typename T>
__global__ void masked_scatter_kernel(T* dst, const T* src, const uint8_t* mask,
                                      const int64_t* offsets, Geo g) {
    extern __shared__ int64_t sh[];
    const int tid = threadIdx.x;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
    const int64_t hit = (i < g.n && mask[geo_offset(g, i, g.d_stride)] != 0) ? 1 : 0;
    block_inclusive_scan(hit, sh);
    const int64_t before = tid > 0 ? sh[tid - 1] : 0;
    if (hit) dst[i] = src[offsets[blockIdx.x] + before];
}

#define TP_MASKED_SELECT_CASE(name, type)                                               \
    case name:                                                                          \
        masked_select_kernel<type>                                                      \
            <<<static_cast<unsigned int>(blocks), block, block * sizeof(int64_t), s>>>(  \
                static_cast<type*>(dst), static_cast<const type*>(src),                  \
                static_cast<const uint8_t*>(mask), static_cast<const int64_t*>(offsets), \
                g);                                                                      \
        break;

extern "C" int tp_musa_masked_select(void* dst, const void* src, const void* mask, int dtype,
                                     Geo g, const void* offsets, musaStream_t s) {
    if (g.n == 0) return 0;
    const int block = 256;
    const int64_t blocks = (g.n + block - 1) / block;
    switch (dtype) {
        TP_MASKED_SELECT_CASE(F32, float)
        TP_MASKED_SELECT_CASE(F64, double)
        TP_MASKED_SELECT_CASE(F16, __half)
        TP_MASKED_SELECT_CASE(BF16, __mt_bfloat16)
        TP_MASKED_SELECT_CASE(I32, int32_t)
        TP_MASKED_SELECT_CASE(I64, int64_t)
        TP_MASKED_SELECT_CASE(I16, int16_t)
        TP_MASKED_SELECT_CASE(I8, int8_t)
        TP_MASKED_SELECT_CASE(U8, uint8_t)
        TP_MASKED_SELECT_CASE(BOOL, bool)
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

#define TP_MASKED_SCATTER_CASE(name, type)                                              \
    case name:                                                                          \
        masked_scatter_kernel<type>                                                     \
            <<<static_cast<unsigned int>(blocks), block, block * sizeof(int64_t), s>>>(  \
                static_cast<type*>(dst), static_cast<const type*>(src),                  \
                static_cast<const uint8_t*>(mask), static_cast<const int64_t*>(offsets), \
                g);                                                                      \
        break;

extern "C" int tp_musa_masked_scatter(void* dst, const void* src, const void* mask, int dtype,
                                      Geo g, const void* offsets, musaStream_t s) {
    if (g.n == 0) return 0;
    const int block = 256;
    const int64_t blocks = (g.n + block - 1) / block;
    switch (dtype) {
        TP_MASKED_SCATTER_CASE(F32, float)
        TP_MASKED_SCATTER_CASE(F64, double)
        TP_MASKED_SCATTER_CASE(F16, __half)
        TP_MASKED_SCATTER_CASE(BF16, __mt_bfloat16)
        TP_MASKED_SCATTER_CASE(I32, int32_t)
        TP_MASKED_SCATTER_CASE(I64, int64_t)
        TP_MASKED_SCATTER_CASE(I16, int16_t)
        TP_MASKED_SCATTER_CASE(I8, int8_t)
        TP_MASKED_SCATTER_CASE(U8, uint8_t)
        TP_MASKED_SCATTER_CASE(BOOL, bool)
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

#define TP_WHERE_CASE(name, type)                                             \
    case name:                                                                 \
        where_kernel<type><<<grid, block, 0, s>>>(dst, cond, a, b, g);        \
        break;

extern "C" int tp_musa_where(void* dst, const void* cond, const void* a, const void* b,
                             int dtype, Geo g, musaStream_t s) {
    if (g.n == 0) return 0;
    const int block = 256;
    const int grid = static_cast<int>((g.n + block - 1) / block < 4096
                                          ? (g.n + block - 1) / block
                                          : 4096);
    switch (dtype) {
        TP_WHERE_CASE(F32, float)
        TP_WHERE_CASE(F64, double)
        TP_WHERE_CASE(F16, __half)
        TP_WHERE_CASE(BF16, __mt_bfloat16)
        TP_WHERE_CASE(I32, int32_t)
        TP_WHERE_CASE(I64, int64_t)
        TP_WHERE_CASE(I16, int16_t)
        TP_WHERE_CASE(I8, int8_t)
        TP_WHERE_CASE(U8, uint8_t)
        TP_WHERE_CASE(BOOL, bool)
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

#define TP_LOGICAL_CASE(name, type)                                           \
    case name:                                                                 \
        logical_kernel<type><<<grid, block, 0, s>>>(dst, a, b, op, g);        \
        break;

extern "C" int tp_musa_logical(void* dst, const void* a, const void* b, int dtype, int op,
                               Geo g, musaStream_t s) {
    if (g.n == 0) return 0;
    const int block = 256;
    const int grid = static_cast<int>((g.n + block - 1) / block < 4096
                                          ? (g.n + block - 1) / block
                                          : 4096);
    switch (dtype) {
        TP_LOGICAL_CASE(F32, float)
        TP_LOGICAL_CASE(F64, double)
        TP_LOGICAL_CASE(F16, __half)
        TP_LOGICAL_CASE(BF16, __mt_bfloat16)
        TP_LOGICAL_CASE(I32, int32_t)
        TP_LOGICAL_CASE(I64, int64_t)
        TP_LOGICAL_CASE(I16, int16_t)
        TP_LOGICAL_CASE(I8, int8_t)
        TP_LOGICAL_CASE(U8, uint8_t)
        TP_LOGICAL_CASE(BOOL, bool)
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

#define TP_COMPARE_SCALAR_CASE(name, type)                                    \
    case name:                                                                 \
        compare_scalar_kernel<type><<<grid, block, 0, s>>>(dst, src, op, value, \
                                                          ivalue, n);          \
        break;

extern "C" int tp_musa_compare_scalar(void* dst, const void* src, int dtype, int op,
                                      double value, int64_t ivalue, int64_t n,
                                      musaStream_t s) {
    if (n == 0) return 0;
    const int block = 256;
    const int grid = static_cast<int>((n + block - 1) / block < 4096
                                          ? (n + block - 1) / block
                                          : 4096);
    switch (dtype) {
        TP_COMPARE_SCALAR_CASE(F32, float)
        TP_COMPARE_SCALAR_CASE(F64, double)
        TP_COMPARE_SCALAR_CASE(F16, __half)
        TP_COMPARE_SCALAR_CASE(BF16, __mt_bfloat16)
        TP_COMPARE_SCALAR_CASE(I32, int32_t)
        TP_COMPARE_SCALAR_CASE(I64, int64_t)
        TP_COMPARE_SCALAR_CASE(I16, int16_t)
        TP_COMPARE_SCALAR_CASE(I8, int8_t)
        TP_COMPARE_SCALAR_CASE(U8, uint8_t)
        TP_COMPARE_SCALAR_CASE(BOOL, bool)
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