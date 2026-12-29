// Elementwise binary, comparison, logical, where, ternary, bitwise, and
// indexing/masked MUSA device kernels.

#include <type_traits>

#include "device.h"

namespace tpm {

template <typename T>
__device__ __forceinline__ T binary_value(int op, T a, T b) {
    return Scalar<T>::from(binary_apply(op, Scalar<T>::to_float(a), Scalar<T>::to_float(b)));
}

template <>
__device__ __forceinline__ double binary_value<double>(int op, double a, double b) {
    return binary_apply_f64(op, a, b);
}

template <>
__device__ __forceinline__ int64_t binary_value<int64_t>(int op, int64_t a, int64_t b) {
    switch (op) {
        case BIN_ADD: return a + b;
        case BIN_SUB: return a - b;
        case BIN_MUL: return a * b;
        case BIN_MAX: return a > b ? a : b;
        case BIN_MIN: return a < b ? a : b;
        case BIN_FMOD: return b == 0 ? 0 : (a % b);
        case BIN_REMAINDER: {
            if (b == 0) return 0;
            int64_t r = a % b;
            if (r != 0 && ((r < 0) != (b < 0))) r += b;
            return r;
        }
        case BIN_FLOOR_DIV: {
            if (b == 0) return 0;
            int64_t q = a / b;
            int64_t r = a % b;
            if (r != 0 && ((r < 0) != (b < 0))) --q;
            return q;
        }
        case BIN_TRUNC_DIV: return b == 0 ? 0 : (a / b);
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


template <typename T, int VEC>
__device__ __forceinline__ Pack<T, VEC> binary_pack(int op, const Pack<T, VEC>& pa,
                                                    const Pack<T, VEC>& pb) {
    Pack<T, VEC> po;
    switch (op) {
        case BIN_ADD:
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                if constexpr (std::is_integral_v<T> || std::is_same_v<T, double>) {
                    po.v[k] = static_cast<T>(pa.v[k] + pb.v[k]);
                } else {
                    po.v[k] = Scalar<T>::from(Scalar<T>::to_float(pa.v[k]) +
                                              Scalar<T>::to_float(pb.v[k]));
                }
            }
            return po;
        case BIN_SUB:
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                if constexpr (std::is_integral_v<T> || std::is_same_v<T, double>) {
                    po.v[k] = static_cast<T>(pa.v[k] - pb.v[k]);
                } else {
                    po.v[k] = Scalar<T>::from(Scalar<T>::to_float(pa.v[k]) -
                                              Scalar<T>::to_float(pb.v[k]));
                }
            }
            return po;
        case BIN_MUL:
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                if constexpr (std::is_integral_v<T> || std::is_same_v<T, double>) {
                    po.v[k] = static_cast<T>(pa.v[k] * pb.v[k]);
                } else {
                    po.v[k] = Scalar<T>::from(Scalar<T>::to_float(pa.v[k]) *
                                              Scalar<T>::to_float(pb.v[k]));
                }
            }
            return po;
        case BIN_DIV:
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                if constexpr (std::is_same_v<T, double>) {
                    po.v[k] = pa.v[k] / pb.v[k];
                } else if constexpr (std::is_integral_v<T>) {
                    po.v[k] = binary_value<T>(BIN_DIV, pa.v[k], pb.v[k]);
                } else {
                    po.v[k] = Scalar<T>::from(Scalar<T>::to_float(pa.v[k]) /
                                              Scalar<T>::to_float(pb.v[k]));
                }
            }
            return po;
        default:
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                po.v[k] = binary_value<T>(op, pa.v[k], pb.v[k]);
            }
            return po;
    }
}

// Zero-spill standalone functor kernels for hot contiguous binary ops (add/sub/mul/div):
// eliminates the runtime switch(op) inside the vectorized kernel so mcc fully unrolls
// Pack<T, VEC> with minimal register pressure.
struct BinAddOp {
    template <typename T>
    __device__ __forceinline__ T operator()(T a, T b) const {
        if constexpr (std::is_integral_v<T> || std::is_same_v<T, double>) return static_cast<T>(a + b);
        else return Scalar<T>::from(Scalar<T>::to_float(a) + Scalar<T>::to_float(b));
    }
};
struct BinSubOp {
    template <typename T>
    __device__ __forceinline__ T operator()(T a, T b) const {
        if constexpr (std::is_integral_v<T> || std::is_same_v<T, double>) return static_cast<T>(a - b);
        else return Scalar<T>::from(Scalar<T>::to_float(a) - Scalar<T>::to_float(b));
    }
};
struct BinMulOp {
    template <typename T>
    __device__ __forceinline__ T operator()(T a, T b) const {
        if constexpr (std::is_integral_v<T> || std::is_same_v<T, double>) return static_cast<T>(a * b);
        else return Scalar<T>::from(Scalar<T>::to_float(a) * Scalar<T>::to_float(b));
    }
};
struct BinDivOp {
    template <typename T>
    __device__ __forceinline__ T operator()(T a, T b) const {
        if constexpr (std::is_same_v<T, double>) return a / b;
        else if constexpr (std::is_integral_v<T>) return binary_value<T>(BIN_DIV, a, b);
        else return Scalar<T>::from(Scalar<T>::to_float(a) / Scalar<T>::to_float(b));
    }
};

template <typename T, typename Op>
__global__ void binary_contig_fast_kernel(void* dst, const void* a, const void* b, int64_t n,
                                          Op fn) {
    const int64_t step = global_stride_1d();
    const int64_t tid = global_idx_1d();
    const T* lhs = static_cast<const T*>(a);
    const T* rhs = static_cast<const T*>(b);
    T* out = static_cast<T*>(dst);
    constexpr int VEC = VecWidth128<T>::value;
    if constexpr (VEC > 1) {
        if (is_aligned_16(out) && is_aligned_16(lhs) && is_aligned_16(rhs)) {
            const int64_t nv = n / VEC;
            const auto* lp = reinterpret_cast<const Pack<T, VEC>*>(lhs);
            const auto* rp = reinterpret_cast<const Pack<T, VEC>*>(rhs);
            auto* op_ptr = reinterpret_cast<Pack<T, VEC>*>(out);
            for (int64_t v = tid; v < nv; v += step) {
                const Pack<T, VEC> pa = lp[v];
                const Pack<T, VEC> pb = rp[v];
                Pack<T, VEC> po;
#pragma unroll
                for (int k = 0; k < VEC; ++k) po.v[k] = fn(pa.v[k], pb.v[k]);
                op_ptr[v] = po;
            }
            for (int64_t i = nv * VEC + tid; i < n; i += step) out[i] = fn(lhs[i], rhs[i]);
            return;
        }
    }
    for (int64_t i = tid; i < n; i += step) out[i] = fn(lhs[i], rhs[i]);
}

template <typename T>
__global__ void binary_col_broadcast_kernel(void* dst, const void* a, const void* b, int op,
                                            int64_t rows, int64_t cols) {
    const T* lhs = static_cast<const T*>(a);
    const T* rhs = static_cast<const T*>(b);
    T* out = static_cast<T*>(dst);
    constexpr int VEC = VecWidth128<T>::value;
    const bool vec_ok = (VEC > 1) && ((cols % VEC) == 0) && is_aligned_16(out) &&
                        is_aligned_16(lhs);
    const int64_t c0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t cstep = static_cast<int64_t>(gridDim.x) * blockDim.x;
    if constexpr (VEC > 1) {
        if (vec_ok) {
            const int64_t cvec = cols / VEC;
            for (int64_t r = blockIdx.y; r < rows; r += gridDim.y) {
                const T bv = rhs[r];
                Pack<T, VEC> pb;
#pragma unroll
                for (int k = 0; k < VEC; ++k) pb.v[k] = bv;
                const auto* lp = reinterpret_cast<const Pack<T, VEC>*>(lhs + r * cols);
                auto* op_ptr = reinterpret_cast<Pack<T, VEC>*>(out + r * cols);
                for (int64_t v = c0; v < cvec; v += cstep) {
                    op_ptr[v] = binary_pack<T, VEC>(op, lp[v], pb);
                }
            }
            return;
        }
    }
    for (int64_t r = blockIdx.y; r < rows; r += gridDim.y) {
        const T bv = rhs[r];
        const T* lr = lhs + r * cols;
        T* orow = out + r * cols;
        for (int64_t c = c0; c < cols; c += cstep) orow[c] = binary_value<T>(op, lr[c], bv);
    }
}

template <typename T>
__global__ void binary_contig_kernel(void* dst, const void* a, const void* b, int op, int64_t n) {
    const int64_t step = global_stride_1d();
    const int64_t tid = global_idx_1d();
    const T* lhs = static_cast<const T*>(a);
    const T* rhs = static_cast<const T*>(b);
    T* out = static_cast<T*>(dst);
    constexpr int VEC = VecWidth128<T>::value;
    if constexpr (VEC > 1) {
        if (is_aligned_16(out) && is_aligned_16(lhs) && is_aligned_16(rhs)) {
            const int64_t nv = n / VEC;
            const auto* lp = reinterpret_cast<const Pack<T, VEC>*>(lhs);
            const auto* rp = reinterpret_cast<const Pack<T, VEC>*>(rhs);
            auto* op_ptr = reinterpret_cast<Pack<T, VEC>*>(out);
            for (int64_t v = tid; v < nv; v += step) {
                op_ptr[v] = binary_pack<T, VEC>(op, lp[v], rp[v]);
            }
            const int64_t tail_start = nv * VEC;
            for (int64_t i = tail_start + tid; i < n; i += step) {
                out[i] = binary_value<T>(op, lhs[i], rhs[i]);
            }
            return;
        }
    }
    for (int64_t i = tid; i < n; i += step) {
        out[i] = binary_value<T>(op, lhs[i], rhs[i]);
    }
}

template <typename T>
__global__ void binary_row_broadcast_kernel(void* dst, const void* a, const void* b, int op,
                                            int64_t rows, int64_t cols) {
    const T* lhs = static_cast<const T*>(a);
    const T* rhs = static_cast<const T*>(b);
    T* out = static_cast<T*>(dst);
    constexpr int VEC = VecWidth128<T>::value;
    const bool vec_ok = (VEC > 1) && ((cols % VEC) == 0) && is_aligned_16(out) &&
                        is_aligned_16(lhs) && is_aligned_16(rhs);
    if constexpr (VEC > 1) {
        if (vec_ok) {
            const int64_t cvec = cols / VEC;
            const int64_t cv = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const int64_t cstep = static_cast<int64_t>(gridDim.x) * blockDim.x;
            const auto* rp = reinterpret_cast<const Pack<T, VEC>*>(rhs);
            for (int64_t r = blockIdx.y; r < rows; r += gridDim.y) {
                const auto* lp = reinterpret_cast<const Pack<T, VEC>*>(lhs + r * cols);
                auto* op_ptr = reinterpret_cast<Pack<T, VEC>*>(out + r * cols);
                for (int64_t v = cv; v < cvec; v += cstep) {
                    op_ptr[v] = binary_pack<T, VEC>(op, lp[v], rp[v]);
                }
            }
            return;
        }
    }
    const int64_t c0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t cstep = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t r = blockIdx.y; r < rows; r += gridDim.y) {
        const T* lr = lhs + r * cols;
        T* orow = out + r * cols;
        for (int64_t c = c0; c < cols; c += cstep) {
            orow[c] = binary_value<T>(op, lr[c], rhs[c]);
        }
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
    if constexpr (std::is_integral_v<T> || std::is_same_v<T, double>) {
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
__global__ void index_select_dim0_kernel(void* __restrict__ dst, const void* __restrict__ src,
                                         const void* __restrict__ index, int idx_dtype,
                                         int64_t num_idx, int64_t inner, int64_t wrap) {
    const T* __restrict__ in = static_cast<const T*>(src);
    T* __restrict__ out = static_cast<T*>(dst);
    constexpr int VEC = VecWidth128<T>::value;
    const bool vec_ok = (VEC > 1) && ((inner % VEC) == 0) && is_aligned_16(out) &&
                        is_aligned_16(in);
    for (int64_t r = blockIdx.y; r < num_idx; r += gridDim.y) {
        int64_t coord = pick_index(index, idx_dtype, r);
        if (wrap > 0 && coord < 0) coord += wrap;
        const T* __restrict__ srow = in + coord * inner;
        T* __restrict__ drow = out + r * inner;
        if constexpr (VEC > 1) {
            if (vec_ok) {
                const int64_t ivec = inner / VEC;
                const auto* __restrict__ sp = reinterpret_cast<const Pack<T, VEC>*>(srow);
                auto* __restrict__ dp = reinterpret_cast<Pack<T, VEC>*>(drow);
                const int64_t cstep = static_cast<int64_t>(gridDim.x) * blockDim.x;
                for (int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                     c < ivec; c += cstep) {
                    dp[c] = sp[c];
                }
                continue;
            }
        }
        const int64_t cstep = static_cast<int64_t>(gridDim.x) * blockDim.x;
        for (int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; c < inner;
             c += cstep) {
            drow[c] = srow[c];
        }
    }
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

template <typename T>
__global__ void binary_scalar_kernel(void* dst, const void* a, int op, double sval, int64_t ival,
                                     int64_t n) {
    const int64_t step = global_stride_1d();
    const int64_t tid = global_idx_1d();
    const T* lhs = static_cast<const T*>(a);
    T* out = static_cast<T*>(dst);
    const T rhs = compare_constant<T>(sval, ival);
    constexpr int VEC = VecWidth128<T>::value;
    if constexpr (VEC > 1) {
        if (is_aligned_16(out) && is_aligned_16(lhs)) {
            Pack<T, VEC> pb;
#pragma unroll
            for (int k = 0; k < VEC; ++k) pb.v[k] = rhs;
            const int64_t nv = n / VEC;
            const auto* lp = reinterpret_cast<const Pack<T, VEC>*>(lhs);
            auto* op_ptr = reinterpret_cast<Pack<T, VEC>*>(out);
            for (int64_t v = tid; v < nv; v += step) {
                op_ptr[v] = binary_pack<T, VEC>(op, lp[v], pb);
            }
            for (int64_t i = nv * VEC + tid; i < n; i += step) {
                out[i] = binary_value<T>(op, lhs[i], rhs);
            }
            return;
        }
    }
    for (int64_t i = tid; i < n; i += step) {
        out[i] = binary_value<T>(op, lhs[i], rhs);
    }
}

template <typename T>
__global__ void bitwise_kernel(void* dst, const void* a, const void* b, int op, Geo g) {
    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    const T* lhs = static_cast<const T*>(a);
    const T* rhs = static_cast<const T*>(b);
    T* out = static_cast<T*>(dst);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < g.n;
         i += step) {
        const T av = lhs[geo_offset(g, i, g.a_stride)];
        const T bv = rhs[geo_offset(g, i, g.b_stride)];
        const int64_t ci = geo_offset(g, i, g.c_stride);
        if constexpr (std::is_same_v<T, bool>) {
            if (op == 0) out[ci] = av && bv;
            else if (op == 1) out[ci] = av || bv;
            else if (op == 2) out[ci] = (av != bv);
        } else {
            if (op == 0) out[ci] = static_cast<T>(av & bv);
            else if (op == 1) out[ci] = static_cast<T>(av | bv);
            else if (op == 2) out[ci] = static_cast<T>(av ^ bv);
            else if (op == 3) out[ci] = static_cast<T>(av << bv);
            else if (op == 4) out[ci] = static_cast<T>(av >> bv);
        }
    }
}

template <typename T>
__global__ void bitwise_scalar_kernel(void* dst, const void* a, int op, int64_t sval, int64_t n) {
    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    const T* lhs = static_cast<const T*>(a);
    T* out = static_cast<T*>(dst);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += step) {
        const T av = lhs[i];
        if constexpr (std::is_same_v<T, bool>) {
            const bool bv = (sval != 0);
            if (op == 0) out[i] = av && bv;
            else if (op == 1) out[i] = av || bv;
            else if (op == 2) out[i] = (av != bv);
        } else {
            const T bv = static_cast<T>(sval);
            if (op == 0) out[i] = static_cast<T>(av & bv);
            else if (op == 1) out[i] = static_cast<T>(av | bv);
            else if (op == 2) out[i] = static_cast<T>(av ^ bv);
            else if (op == 3) out[i] = static_cast<T>(av << bv);
            else if (op == 4) out[i] = static_cast<T>(av >> bv);
        }
    }
}


template <typename T>
__global__ void ternary_kernel(void* dst, const void* self_ptr, const void* a_ptr,
                               const void* b_ptr, int op, double val, Geo g) {
    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    const T* s = static_cast<const T*>(self_ptr);
    const T* a = static_cast<const T*>(a_ptr);
    const T* b = static_cast<const T*>(b_ptr);
    T* out = static_cast<T*>(dst);
    using MathT = std::conditional_t<std::is_same_v<T, double>, double, float>;
    const MathT alpha = static_cast<MathT>(val);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < g.n;
         i += step) {
        const MathT sv = static_cast<MathT>(Scalar<T>::to_float(s[geo_offset(g, i, g.a_stride)]));
        const MathT av = static_cast<MathT>(Scalar<T>::to_float(a[geo_offset(g, i, g.b_stride)]));
        const MathT bv = (b != nullptr)
                             ? static_cast<MathT>(Scalar<T>::to_float(b[geo_offset(g, i, g.d_stride)]))
                             : alpha;
        MathT res = sv;
        if (op == 0 || op == 3) {
            // lerp(self, end, weight): self + weight * (end - self)
            res = sv + bv * (av - sv);
        } else if (op == 1) {
            // addcmul: self + value * t1 * t2
            res = sv + alpha * av * bv;
        } else if (op == 2) {
            // addcdiv: self + value * (t1 / t2)
            res = sv + alpha * (av / bv);
        }
        out[geo_offset(g, i, g.c_stride)] = Scalar<T>::from(res);
    }
}


} // namespace tpm

using namespace tpm;

#define TP_BINARY_CONTIG_CASE(name, type)                                               \
    case name: {                                                                        \
        constexpr int VEC = VecWidth128<type>::value;                                   \
        const int64_t work = (n + VEC - 1) / VEC;                                       \
        const unsigned int grid = safe_grid_1d(work, block, 65535);                     \
        switch (op) {                                                                   \
            case BIN_ADD:                                                               \
                binary_contig_fast_kernel<type><<<grid, block, 0, s>>>(                 \
                    dst, a, b, n, BinAddOp{});                                          \
                break;                                                                  \
            case BIN_SUB:                                                               \
                binary_contig_fast_kernel<type><<<grid, block, 0, s>>>(                 \
                    dst, a, b, n, BinSubOp{});                                          \
                break;                                                                  \
            case BIN_MUL:                                                               \
                binary_contig_fast_kernel<type><<<grid, block, 0, s>>>(                 \
                    dst, a, b, n, BinMulOp{});                                          \
                break;                                                                  \
            case BIN_DIV:                                                               \
                binary_contig_fast_kernel<type><<<grid, block, 0, s>>>(                 \
                    dst, a, b, n, BinDivOp{});                                          \
                break;                                                                  \
            default:                                                                    \
                binary_contig_kernel<type><<<grid, block, 0, s>>>(dst, a, b, op, n);    \
                break;                                                                  \
        }                                                                               \
        break;                                                                          \
    }

extern "C" int tp_musa_binary_contig(void* dst, const void* a, const void* b, int dtype, int op,
                                     int64_t n, musaStream_t s) {
    if (n <= 0) return 0;
    const int block = 256;
    switch (dtype) {
        TP_BINARY_CONTIG_CASE(F32, float)
        TP_BINARY_CONTIG_CASE(F64, double)
        TP_BINARY_CONTIG_CASE(F16, __half)
        TP_BINARY_CONTIG_CASE(BF16, __mt_bfloat16)
        TP_BINARY_CONTIG_CASE(I32, int32_t)
        TP_BINARY_CONTIG_CASE(I64, int64_t)
        TP_BINARY_CONTIG_CASE(I16, int16_t)
        TP_BINARY_CONTIG_CASE(I8, int8_t)
        TP_BINARY_CONTIG_CASE(U8, uint8_t)
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

#define TP_BINARY_ROW_BCAST_CASE(name, type)                                            \
    case name: {                                                                        \
        constexpr int VEC = VecWidth128<type>::value;                                   \
        const int64_t cwork = ((cols % VEC) == 0) ? (cols / VEC) : cols;                \
        const unsigned int gx = safe_grid_1d(cwork, block, 65535);                      \
        const unsigned int gy = static_cast<unsigned int>(rows < 65535 ? rows : 65535); \
        dim3 grid(gx, gy, 1);                                                           \
        binary_row_broadcast_kernel<type><<<grid, block, 0, s>>>(dst, a, b, op, rows,   \
                                                                 cols);                 \
        break;                                                                          \
    }

extern "C" int tp_musa_binary_row_broadcast(void* dst, const void* a, const void* b, int dtype,
                                            int op, int64_t rows, int64_t cols, musaStream_t s) {
    if (rows <= 0 || cols <= 0) return 0;
    const int block = 256;
    switch (dtype) {
        TP_BINARY_ROW_BCAST_CASE(F32, float)
        TP_BINARY_ROW_BCAST_CASE(F64, double)
        TP_BINARY_ROW_BCAST_CASE(F16, __half)
        TP_BINARY_ROW_BCAST_CASE(BF16, __mt_bfloat16)
        TP_BINARY_ROW_BCAST_CASE(I32, int32_t)
        TP_BINARY_ROW_BCAST_CASE(I64, int64_t)
        TP_BINARY_ROW_BCAST_CASE(I16, int16_t)
        TP_BINARY_ROW_BCAST_CASE(I8, int8_t)
        TP_BINARY_ROW_BCAST_CASE(U8, uint8_t)
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

#define TP_BINARY_COL_BCAST_CASE(name, type)                                            \
    case name: {                                                                        \
        constexpr int VEC = VecWidth128<type>::value;                                   \
        const int64_t cwork = ((cols % VEC) == 0) ? (cols / VEC) : cols;                \
        const unsigned int gx = safe_grid_1d(cwork, block, 65535);                      \
        const unsigned int gy = static_cast<unsigned int>(rows < 65535 ? rows : 65535); \
        dim3 grid(gx, gy, 1);                                                           \
        binary_col_broadcast_kernel<type><<<grid, block, 0, s>>>(dst, a, b, op, rows,   \
                                                                 cols);                 \
        break;                                                                          \
    }

extern "C" int tp_musa_binary_col_broadcast(void* dst, const void* a, const void* b, int dtype,
                                            int op, int64_t rows, int64_t cols, musaStream_t s) {
    if (rows <= 0 || cols <= 0) return 0;
    const int block = 256;
    switch (dtype) {
        TP_BINARY_COL_BCAST_CASE(F32, float)
        TP_BINARY_COL_BCAST_CASE(F64, double)
        TP_BINARY_COL_BCAST_CASE(F16, __half)
        TP_BINARY_COL_BCAST_CASE(BF16, __mt_bfloat16)
        TP_BINARY_COL_BCAST_CASE(I32, int32_t)
        TP_BINARY_COL_BCAST_CASE(I64, int64_t)
        TP_BINARY_COL_BCAST_CASE(I16, int16_t)
        TP_BINARY_COL_BCAST_CASE(I8, int8_t)
        TP_BINARY_COL_BCAST_CASE(U8, uint8_t)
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
    // Detect contiguous same-shape operands even when called via general Geo path.
    bool all_contig = true;
    int64_t expected = 1;
    for (int d = g.nd - 1; d >= 0; --d) {
        if (g.sizes[d] > 1) {
            if (g.a_stride[d] != expected || g.b_stride[d] != expected ||
                g.c_stride[d] != expected) {
                all_contig = false;
                break;
            }
            expected *= g.sizes[d];
        }
    }
    if (all_contig) {
        return tp_musa_binary_contig(dst, a, b, dtype, op, g.n, s);
    }
    const int block = 256;
    const unsigned int grid = safe_grid_1d(g.n, block, 65535);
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

#define TP_INDEX_SELECT_DIM0_CASE(name, type)                                           \
    case name: {                                                                        \
        constexpr int VEC = VecWidth128<type>::value;                                   \
        const int64_t cwork = ((inner % VEC) == 0) ? (inner / VEC) : inner;             \
        const unsigned int gx = safe_grid_1d(cwork, block, 65535);                      \
        const unsigned int gy =                                                         \
            static_cast<unsigned int>(num_idx < 65535 ? num_idx : 65535);               \
        dim3 grid2d(gx, gy, 1);                                                         \
        index_select_dim0_kernel<type><<<grid2d, block, 0, s>>>(                        \
            dst, src, index, idx_dtype, num_idx, inner, wrap);                          \
        break;                                                                          \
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
    if ((idx_dtype == I64 || idx_dtype == I32) && dim == 0 && g.nd >= 1) {
        int64_t inner = 1;
        bool inner_contig = true;
        for (int d = g.nd - 1; d >= 1; --d) {
            if (g.sizes[d] > 1 && (g.a_stride[d] != inner || g.c_stride[d] != inner)) {
                inner_contig = false;
                break;
            }
            inner *= g.sizes[d];
        }
        if (inner_contig && g.a_stride[0] == inner && g.c_stride[0] == inner && inner > 0) {
            const int64_t num_idx = g.sizes[0];
            switch (dtype) {
                TP_INDEX_SELECT_DIM0_CASE(F32, float)
                TP_INDEX_SELECT_DIM0_CASE(F64, double)
                TP_INDEX_SELECT_DIM0_CASE(F16, __half)
                TP_INDEX_SELECT_DIM0_CASE(BF16, __mt_bfloat16)
                TP_INDEX_SELECT_DIM0_CASE(I64, int64_t)
                TP_INDEX_SELECT_DIM0_CASE(I32, int32_t)
                TP_INDEX_SELECT_DIM0_CASE(I16, int16_t)
                TP_INDEX_SELECT_DIM0_CASE(I8, int8_t)
                TP_INDEX_SELECT_DIM0_CASE(U8, uint8_t)
                TP_INDEX_SELECT_DIM0_CASE(BOOL, bool)
                default: return 1;
            }
            return static_cast<int>(musaGetLastError());
        }
    }
    const unsigned int grid = safe_grid_1d(g.n, block, 65535);
    if (idx_dtype == I64 || idx_dtype == I32) {
        switch (dtype) {
            TP_INDEX_SELECT_CASE(F32, float)
            TP_INDEX_SELECT_CASE(F64, double)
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

#define TP_BINS_CASE(name, type)                                                      \
    case name:                                                                        \
        binary_scalar_kernel<type><<<grid, block, 0, s>>>(dst, a, op, sval, ival, n); \
        break;


extern "C" int tp_musa_binary_scalar(void* dst, const void* a, int dtype, int op, double sval,
                                     int64_t ival, int64_t n, musaStream_t s) {
    if (n == 0) return 0;
    const int block = 256;
    const int grid = static_cast<int>((n + block - 1) / block < 4096 ? (n + block - 1) / block
                                                                     : 4096);
    switch (dtype) {
        TP_BINS_CASE(F32, float)
        TP_BINS_CASE(F64, double)
        TP_BINS_CASE(F16, __half)
        TP_BINS_CASE(BF16, __mt_bfloat16)
        TP_BINS_CASE(I32, int32_t)
        TP_BINS_CASE(I64, int64_t)
        TP_BINS_CASE(I16, int16_t)
        TP_BINS_CASE(I8, int8_t)
        TP_BINS_CASE(U8, uint8_t)
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

#define TP_BIT_CASE(name, type)                                              \
    case name:                                                               \
        bitwise_kernel<type><<<grid, block, 0, s>>>(dst, a, b, op, g);       \
        break;

extern "C" int tp_musa_bitwise(void* dst, const void* a, const void* b, int dtype, int op, Geo g,
                               musaStream_t s) {
    if (g.n == 0) return 0;
    const int block = 256;
    const int grid = static_cast<int>((g.n + block - 1) / block < 4096
                                          ? (g.n + block - 1) / block
                                          : 4096);
    switch (dtype) {
        TP_BIT_CASE(I32, int32_t)
        TP_BIT_CASE(I64, int64_t)
        TP_BIT_CASE(I16, int16_t)
        TP_BIT_CASE(I8, int8_t)
        TP_BIT_CASE(U8, uint8_t)
        TP_BIT_CASE(BOOL, bool)
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

#define TP_BITS_CASE(name, type)                                                 \
    case name:                                                                   \
        bitwise_scalar_kernel<type><<<grid, block, 0, s>>>(dst, a, op, sval, n); \
        break;

extern "C" int tp_musa_bitwise_scalar(void* dst, const void* a, int dtype, int op, int64_t sval,
                                      int64_t n, musaStream_t s) {
    if (n == 0) return 0;
    const int block = 256;
    const int grid = static_cast<int>((n + block - 1) / block < 4096 ? (n + block - 1) / block
                                                                     : 4096);
    switch (dtype) {
        TP_BITS_CASE(I32, int32_t)
        TP_BITS_CASE(I64, int64_t)
        TP_BITS_CASE(I16, int16_t)
        TP_BITS_CASE(I8, int8_t)
        TP_BITS_CASE(U8, uint8_t)
        TP_BITS_CASE(BOOL, bool)
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

#define TP_TERN_CASE(name, type)                                                       \
    case name:                                                                         \
        ternary_kernel<type><<<grid, block, 0, s>>>(dst, self_ptr, a, b, op, val, g);  \
        break;


extern "C" int tp_musa_ternary(void* dst, const void* self_ptr, const void* a, const void* b,
                               int dtype, int op, double val, Geo g, musaStream_t s) {
    if (g.n == 0) return 0;
    const int block = 256;
    const int grid = static_cast<int>((g.n + block - 1) / block < 4096
                                          ? (g.n + block - 1) / block
                                          : 4096);
    switch (dtype) {
        TP_TERN_CASE(F32, float)
        TP_TERN_CASE(F64, double)
        TP_TERN_CASE(F16, __half)
        TP_TERN_CASE(BF16, __mt_bfloat16)
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}



