// Elementwise unary math, binary arithmetic and the scalar affine transform.

#include <type_traits>

#include "device.h"

namespace tpm {

template <typename T>
__device__ __forceinline__ T unary_value(int op, T x, float p0, float p1) {
    return Scalar<T>::from(unary_apply(op, Scalar<T>::to_float(x), p0, p1));
}

template <>
__device__ __forceinline__ double unary_value<double>(int op, double x, float p0, float p1) {
    return unary_apply_f64(op, x, static_cast<double>(p0), static_cast<double>(p1));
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


// Zero-spill standalone functor kernels for hot unary ops: compiling each hot
// op as its own tiny kernel eliminates the 51-case switch(op) register bloat
// so mcc fully unrolls Pack<T, 8> BF16/FP16 loops with zero stack spills.
struct UnReluOp {
    __device__ __forceinline__ float operator()(float x) const { return x > 0.0f ? x : 0.0f; }
};
struct UnSiluOp {
    __device__ __forceinline__ float operator()(float x) const {
        return x / (1.0f + expf(-x));
    }
};
struct UnGeluOp {
    __device__ __forceinline__ float operator()(float x) const {
        const float inner = 0.7978845608f * (x + 0.044715f * x * x * x);
        return 0.5f * x * (1.0f + tanhf(inner));
    }
};
struct UnGeluExactOp {
    __device__ __forceinline__ float operator()(float x) const {
        return 0.5f * x * (1.0f + erff(x * 0.7071067812f));
    }
};
struct UnSigmoidOp {
    __device__ __forceinline__ float operator()(float x) const {
        return 1.0f / (1.0f + expf(-x));
    }
};
struct UnTanhOp {
    __device__ __forceinline__ float operator()(float x) const { return tanhf(x); }
};
struct UnNegOp {
    __device__ __forceinline__ float operator()(float x) const { return -x; }
};
struct UnAbsOp {
    __device__ __forceinline__ float operator()(float x) const { return fabsf(x); }
};
struct UnExpOp {
    __device__ __forceinline__ float operator()(float x) const { return expf(x); }
};
struct UnSqrtOp {
    __device__ __forceinline__ float operator()(float x) const { return sqrtf(x); }
};
struct UnRsqrtOp {
    __device__ __forceinline__ float operator()(float x) const { return rsqrtf(x); }
};

template <typename T, typename Op>
__global__ void unary_fast_kernel(void* dst, const void* src, int64_t n, Op fn) {
    const int64_t step = global_stride_1d();
    const int64_t i = global_idx_1d();
    const T* in = static_cast<const T*>(src);
    T* out = static_cast<T*>(dst);
    constexpr int VEC = VecWidth128<T>::value;
    if constexpr (VEC > 1) {
        if (is_aligned_16(in) && is_aligned_16(out)) {
            const int64_t nv = n / VEC;
            const auto* ip = reinterpret_cast<const Pack<T, VEC>*>(in);
            auto* op_ptr = reinterpret_cast<Pack<T, VEC>*>(out);
            for (int64_t v = i; v < nv; v += step) {
                const Pack<T, VEC> pin = ip[v];
                Pack<T, VEC> po;
#pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    po.v[k] = Scalar<T>::from(fn(Scalar<T>::to_float(pin.v[k])));
                }
                op_ptr[v] = po;
            }
            for (int64_t j = nv * VEC + i; j < n; j += step) {
                out[j] = Scalar<T>::from(fn(Scalar<T>::to_float(in[j])));
            }
            return;
        }
    }
    for (int64_t j = i; j < n; j += step) {
        out[j] = Scalar<T>::from(fn(Scalar<T>::to_float(in[j])));
    }
}

template <typename T>
__global__ void unary_kernel(void* dst, const void* src, int op, int64_t n, float p0, float p1) {
    const int64_t step = global_stride_1d();
    const int64_t i = global_idx_1d();
    const T* in = static_cast<const T*>(src);
    T* out = static_cast<T*>(dst);
    for (int64_t j = i; j < n; j += step) out[j] = unary_value<T>(op, in[j], p0, p1);
}

template <typename T>
__global__ void affine_kernel(void* dst, const void* src, double alpha, double beta, int64_t n) {
    const int64_t step = global_stride_1d();
    const int64_t i = global_idx_1d();
    const T* in = static_cast<const T*>(src);
    T* out = static_cast<T*>(dst);
    const float a = static_cast<float>(alpha);
    const float b = static_cast<float>(beta);
    constexpr int VEC = VecWidth128<T>::value;
    if constexpr (VEC > 1 && !std::is_same_v<T, double>) {
        if (is_aligned_16(in) && is_aligned_16(out)) {
            const int64_t nv = n / VEC;
            const auto* ip = reinterpret_cast<const Pack<T, VEC>*>(in);
            auto* op_ptr = reinterpret_cast<Pack<T, VEC>*>(out);
            for (int64_t v = i; v < nv; v += step) {
                const Pack<T, VEC> pin = ip[v];
                Pack<T, VEC> po;
#pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    po.v[k] = Scalar<T>::from(a * Scalar<T>::to_float(pin.v[k]) + b);
                }
                op_ptr[v] = po;
            }
            for (int64_t j = nv * VEC + i; j < n; j += step) {
                out[j] = Scalar<T>::from(a * Scalar<T>::to_float(in[j]) + b);
            }
            return;
        }
    }
    for (int64_t j = i; j < n; j += step) {
        if constexpr (std::is_same_v<T, double>) {
            out[j] = alpha * in[j] + beta;
        } else {
            out[j] = Scalar<T>::from(a * Scalar<T>::to_float(in[j]) + b);
        }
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


template <typename T>
__global__ void bitwise_not_kernel(void* dst, const void* src, int64_t n) {
    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    const T* in = static_cast<const T*>(src);
    T* out = static_cast<T*>(dst);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += step) {
        if constexpr (std::is_same_v<T, bool>) {
            out[i] = !in[i];
        } else {
            out[i] = static_cast<T>(~in[i]);
        }
    }
}


template <typename T>
__global__ void is_special_kernel(uint8_t* dst, const void* src, int kind, int64_t n) {
    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    const T* in = static_cast<const T*>(src);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += step) {
        bool hit = false;
        if constexpr (std::is_integral_v<T>) {
            hit = (kind == 2); // integers are always finite
        } else if constexpr (std::is_same_v<T, double>) {
            const double v = in[i];
            if (kind == 0) hit = std::isnan(v);
            else if (kind == 1) hit = std::isinf(v);
            else if (kind == 2) hit = std::isfinite(v);
            else if (kind == 3) hit = std::isinf(v) && v > 0.0;
            else if (kind == 4) hit = std::isinf(v) && v < 0.0;
        } else {
            const float v = Scalar<T>::to_float(in[i]);
            if (kind == 0) hit = std::isnan(v);
            else if (kind == 1) hit = std::isinf(v);
            else if (kind == 2) hit = std::isfinite(v);
            else if (kind == 3) hit = std::isinf(v) && v > 0.0f;
            else if (kind == 4) hit = std::isinf(v) && v < 0.0f;
        }
        dst[i] = hit ? 1 : 0;
    }
}

template <typename T>
__global__ void nan_to_num_kernel(void* dst, const void* src, double nan_v, double pos_v,
                                  double neg_v, int64_t n) {
    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    const T* in = static_cast<const T*>(src);
    T* out = static_cast<T*>(dst);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += step) {
        if constexpr (std::is_same_v<T, double>) {
            const double v = in[i];
            out[i] = std::isnan(v) ? nan_v : (std::isinf(v) ? (v > 0.0 ? pos_v : neg_v) : v);
        } else {
            const float v = Scalar<T>::to_float(in[i]);
            const float r = std::isnan(v) ? static_cast<float>(nan_v)
                                          : (std::isinf(v) ? static_cast<float>(v > 0.0f ? pos_v : neg_v) : v);
            out[i] = Scalar<T>::from(r);
        }
    }
}

} // namespace tpm

using namespace tpm;

#define TP_UNARY_FLOAT_CASE(name, type)                                                 \
    case name: {                                                                        \
        constexpr int VEC = VecWidth128<type>::value;                                   \
        const unsigned int vgrid = safe_grid_1d((n + VEC - 1) / VEC, block, 65535);     \
        switch (op) {                                                                   \
            case UN_RELU:                                                               \
                unary_fast_kernel<type><<<vgrid, block, 0, s>>>(dst, src, n, UnReluOp{}); \
                break;                                                                  \
            case UN_SILU:                                                               \
                unary_fast_kernel<type><<<vgrid, block, 0, s>>>(dst, src, n, UnSiluOp{}); \
                break;                                                                  \
            case UN_GELU:                                                               \
                unary_fast_kernel<type><<<vgrid, block, 0, s>>>(dst, src, n, UnGeluOp{}); \
                break;                                                                  \
            case UN_GELU_EXACT:                                                         \
                unary_fast_kernel<type><<<vgrid, block, 0, s>>>(dst, src, n, UnGeluExactOp{}); \
                break;                                                                  \
            case UN_SIGMOID:                                                            \
                unary_fast_kernel<type><<<vgrid, block, 0, s>>>(dst, src, n, UnSigmoidOp{}); \
                break;                                                                  \
            case UN_TANH:                                                               \
                unary_fast_kernel<type><<<vgrid, block, 0, s>>>(dst, src, n, UnTanhOp{}); \
                break;                                                                  \
            case UN_NEG:                                                                \
                unary_fast_kernel<type><<<vgrid, block, 0, s>>>(dst, src, n, UnNegOp{}); \
                break;                                                                  \
            case UN_ABS:                                                                \
                unary_fast_kernel<type><<<vgrid, block, 0, s>>>(dst, src, n, UnAbsOp{}); \
                break;                                                                  \
            case UN_EXP:                                                                \
                unary_fast_kernel<type><<<vgrid, block, 0, s>>>(dst, src, n, UnExpOp{}); \
                break;                                                                  \
            case UN_SQRT:                                                               \
                unary_fast_kernel<type><<<vgrid, block, 0, s>>>(dst, src, n, UnSqrtOp{}); \
                break;                                                                  \
            case UN_RSQRT:                                                              \
                unary_fast_kernel<type><<<vgrid, block, 0, s>>>(dst, src, n, UnRsqrtOp{}); \
                break;                                                                  \
            default: {                                                                  \
                const unsigned int sgrid = safe_grid_1d(n, block, 65535);               \
                unary_kernel<type><<<sgrid, block, 0, s>>>(dst, src, op, n, p0, p1);    \
                break;                                                                  \
            }                                                                           \
        }                                                                               \
        break;                                                                          \
    }

#define TP_UNARY_CASE(name, type)                                             \
    case name: {                                                              \
        const unsigned int grid = safe_grid_1d(n, block, 65535);              \
        unary_kernel<type><<<grid, block, 0, s>>>(dst, src, op, n, p0, p1);   \
        break;                                                                \
    }

extern "C" int tp_musa_unary(void* dst, const void* src, int dtype, int op, int64_t n,
                             float p0, float p1, musaStream_t s) {
    if (n == 0) return 0;
    const int block = 256;
    switch (dtype) {
        TP_UNARY_FLOAT_CASE(F32, float)
        TP_UNARY_CASE(F64, double)
        TP_UNARY_FLOAT_CASE(F16, __half)
        TP_UNARY_FLOAT_CASE(BF16, __mt_bfloat16)
        TP_UNARY_CASE(I32, int32_t)
        TP_UNARY_CASE(I64, int64_t)
        TP_UNARY_CASE(I16, int16_t)
        TP_UNARY_CASE(I8, int8_t)
        TP_UNARY_CASE(U8, uint8_t)
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

#define TP_AFFINE_CASE(name, type)                                            \
    case name: {                                                              \
        constexpr int VEC = VecWidth128<type>::value;                         \
        const unsigned int grid = safe_grid_1d((n + VEC - 1) / VEC, block, 65535); \
        affine_kernel<type><<<grid, block, 0, s>>>(dst, src, alpha, beta, n); \
        break;                                                                \
    }


extern "C" int tp_musa_affine(void* dst, const void* src, int dtype, double alpha, double beta,
                              int64_t n, musaStream_t s) {
    if (n == 0) return 0;
    const int block = 256;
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

#define TP_BITNOT_CASE(name, type)                                       \
    case name:                                                           \
        bitwise_not_kernel<type><<<grid, block, 0, s>>>(dst, src, n);    \
        break;


extern "C" int tp_musa_bitwise_not(void* dst, const void* src, int dtype, int64_t n,
                                   musaStream_t s) {
    if (n == 0) return 0;
    const int block = 256;
    const int grid = static_cast<int>((n + block - 1) / block < 4096 ? (n + block - 1) / block
                                                                     : 4096);
    switch (dtype) {
        TP_BITNOT_CASE(I32, int32_t)
        TP_BITNOT_CASE(I64, int64_t)
        TP_BITNOT_CASE(I16, int16_t)
        TP_BITNOT_CASE(I8, int8_t)
        TP_BITNOT_CASE(U8, uint8_t)
        TP_BITNOT_CASE(BOOL, bool)
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

#define TP_SPEC_CASE(name, type)                                                         \
    case name:                                                                           \
        is_special_kernel<type><<<grid, block, 0, s>>>(static_cast<uint8_t*>(dst), src,  \
                                                       kind, n);                         \
        break;


extern "C" int tp_musa_is_special(void* dst, const void* src, int dtype, int kind, int64_t n,
                                  musaStream_t s) {
    if (n == 0) return 0;
    const int block = 256;
    const int grid = static_cast<int>((n + block - 1) / block < 4096 ? (n + block - 1) / block
                                                                     : 4096);
    switch (dtype) {
        TP_SPEC_CASE(F32, float)
        TP_SPEC_CASE(F64, double)
        TP_SPEC_CASE(F16, __half)
        TP_SPEC_CASE(BF16, __mt_bfloat16)
        TP_SPEC_CASE(I32, int32_t)
        TP_SPEC_CASE(I64, int64_t)
        TP_SPEC_CASE(I16, int16_t)
        TP_SPEC_CASE(I8, int8_t)
        TP_SPEC_CASE(U8, uint8_t)
        TP_SPEC_CASE(BOOL, bool)
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

#define TP_N2N_CASE(name, type)                                                            \
    case name:                                                                             \
        nan_to_num_kernel<type><<<grid, block, 0, s>>>(dst, src, nan_v, pos_v, neg_v, n);  \
        break;

extern "C" int tp_musa_nan_to_num(void* dst, const void* src, int dtype, double nan_v,
                                  double pos_v, double neg_v, int64_t n, musaStream_t s) {
    if (n == 0) return 0;
    const int block = 256;
    const int grid = static_cast<int>((n + block - 1) / block < 4096 ? (n + block - 1) / block
                                                                     : 4096);
    switch (dtype) {
        TP_N2N_CASE(F32, float)
        TP_N2N_CASE(F64, double)
        TP_N2N_CASE(F16, __half)
        TP_N2N_CASE(BF16, __mt_bfloat16)
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

template <typename T>
__global__ void swiglu_fwd_kernel(const T* __restrict__ gate, const T* __restrict__ up,
                                  T* __restrict__ out, int64_t n) {
    const int64_t tid = global_idx_1d();
    const int64_t step = global_stride_1d();
    constexpr int VEC = VecWidth128<T>::value;
    if constexpr (VEC > 1) {
        if (is_aligned_16(gate) && is_aligned_16(up) && is_aligned_16(out)) {
            const int64_t nv = n / VEC;
            const auto* __restrict__ gp = reinterpret_cast<const Pack<T, VEC>*>(gate);
            const auto* __restrict__ up_p = reinterpret_cast<const Pack<T, VEC>*>(up);
            auto* __restrict__ op = reinterpret_cast<Pack<T, VEC>*>(out);
            for (int64_t v = tid; v < nv; v += step) {
                const Pack<T, VEC> pg = gp[v];
                const Pack<T, VEC> pu = up_p[v];
                Pack<T, VEC> po;
#pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    const float g = Scalar<T>::to_float(pg.v[k]);
                    const float u = Scalar<T>::to_float(pu.v[k]);
                    po.v[k] = Scalar<T>::from((g / (1.0f + expf(-g))) * u);
                }
                op[v] = po;
            }
            for (int64_t i = nv * VEC + tid; i < n; i += step) {
                const float g = Scalar<T>::to_float(gate[i]);
                const float u = Scalar<T>::to_float(up[i]);
                out[i] = Scalar<T>::from((g / (1.0f + expf(-g))) * u);
            }
            return;
        }
    }
    for (int64_t idx = tid; idx < n; idx += step) {
        const float g = Scalar<T>::to_float(gate[idx]);
        const float u = Scalar<T>::to_float(up[idx]);
        out[idx] = Scalar<T>::from((g / (1.0f + expf(-g))) * u);
    }
}

template <typename T>
__global__ void swiglu_bwd_kernel(const T* __restrict__ grad, const T* __restrict__ gate,
                                  const T* __restrict__ up, T* __restrict__ dgate,
                                  T* __restrict__ dup, int64_t n) {
    const int64_t tid = global_idx_1d();
    const int64_t step = global_stride_1d();
    constexpr int VEC = VecWidth128<T>::value;
    if constexpr (VEC > 1) {
        if (is_aligned_16(grad) && is_aligned_16(gate) && is_aligned_16(up) &&
            is_aligned_16(dgate) && is_aligned_16(dup)) {
            const int64_t nv = n / VEC;
            const auto* __restrict__ dyp = reinterpret_cast<const Pack<T, VEC>*>(grad);
            const auto* __restrict__ gp = reinterpret_cast<const Pack<T, VEC>*>(gate);
            const auto* __restrict__ up_p = reinterpret_cast<const Pack<T, VEC>*>(up);
            auto* __restrict__ dgp = reinterpret_cast<Pack<T, VEC>*>(dgate);
            auto* __restrict__ dup_p = reinterpret_cast<Pack<T, VEC>*>(dup);
            for (int64_t v = tid; v < nv; v += step) {
                const Pack<T, VEC> pdy = dyp[v];
                const Pack<T, VEC> pg = gp[v];
                const Pack<T, VEC> pu = up_p[v];
                Pack<T, VEC> pdg, pdu;
#pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    const float dy = Scalar<T>::to_float(pdy.v[k]);
                    const float g = Scalar<T>::to_float(pg.v[k]);
                    const float u = Scalar<T>::to_float(pu.v[k]);
                    const float sig = 1.0f / (1.0f + expf(-g));
                    const float silu_g = g * sig;
                    const float dsilu_g = sig * (1.0f + g * (1.0f - sig));
                    pdg.v[k] = Scalar<T>::from(dy * u * dsilu_g);
                    pdu.v[k] = Scalar<T>::from(dy * silu_g);
                }
                dgp[v] = pdg;
                dup_p[v] = pdu;
            }
            for (int64_t i = nv * VEC + tid; i < n; i += step) {
                const float dy = Scalar<T>::to_float(grad[i]);
                const float g = Scalar<T>::to_float(gate[i]);
                const float u = Scalar<T>::to_float(up[i]);
                const float sig = 1.0f / (1.0f + expf(-g));
                const float silu_g = g * sig;
                const float dsilu_g = sig * (1.0f + g * (1.0f - sig));
                dgate[i] = Scalar<T>::from(dy * u * dsilu_g);
                dup[i] = Scalar<T>::from(dy * silu_g);
            }
            return;
        }
    }
    for (int64_t idx = tid; idx < n; idx += step) {
        const float dy = Scalar<T>::to_float(grad[idx]);
        const float g = Scalar<T>::to_float(gate[idx]);
        const float u = Scalar<T>::to_float(up[idx]);
        const float sig = 1.0f / (1.0f + expf(-g));
        const float silu_g = g * sig;
        const float dsilu_g = sig * (1.0f + g * (1.0f - sig));
        dgate[idx] = Scalar<T>::from(dy * u * dsilu_g);
        dup[idx] = Scalar<T>::from(dy * silu_g);
    }
}

template <typename T>
__global__ void logit_bwd_kernel(const T* __restrict__ dy, const T* __restrict__ x,
                                 T* __restrict__ dx, int64_t n, float eps) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float g = Scalar<T>::to_float(dy[idx]);
    float v = Scalar<T>::to_float(x[idx]);
    float out = 0.0f;
    if (eps >= 0.0f) {
        if (v >= eps && v <= 1.0f - eps) out = g / (v * (1.0f - v));
    } else {
        out = (v >= 0.0f && v <= 1.0f) ? (g / (v * (1.0f - v))) : NAN;
    }
    dx[idx] = Scalar<T>::from(out);
}

extern "C" int tp_musa_swiglu_fwd(const void* gate, const void* up, void* out, int dtype,
                                  int64_t n, musaStream_t s) {
    if (n <= 0) return 0;
    const int block = 256;
    switch (dtype) {
        case F32: {
            const unsigned int blocks = safe_grid_1d((n + 3) / 4, block, 65535);
            swiglu_fwd_kernel<float><<<blocks, block, 0, s>>>((const float*)gate, (const float*)up, (float*)out, n);
            break;
        }
        case F16: {
            const unsigned int blocks = safe_grid_1d((n + 7) / 8, block, 65535);
            swiglu_fwd_kernel<__half><<<blocks, block, 0, s>>>((const __half*)gate, (const __half*)up, (__half*)out, n);
            break;
        }
        case BF16: {
            const unsigned int blocks = safe_grid_1d((n + 7) / 8, block, 65535);
            swiglu_fwd_kernel<__mt_bfloat16><<<blocks, block, 0, s>>>((const __mt_bfloat16*)gate, (const __mt_bfloat16*)up, (__mt_bfloat16*)out, n);
            break;
        }
        case F64: {
            const unsigned int blocks = safe_grid_1d((n + 1) / 2, block, 65535);
            swiglu_fwd_kernel<double><<<blocks, block, 0, s>>>((const double*)gate, (const double*)up, (double*)out, n);
            break;
        }
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

extern "C" int tp_musa_swiglu_bwd(const void* grad, const void* gate, const void* up, void* dgate,
                                  void* dup, int dtype, int64_t n, musaStream_t s) {
    if (n <= 0) return 0;
    const int block = 256;
    switch (dtype) {
        case F32: {
            const unsigned int blocks = safe_grid_1d((n + 3) / 4, block, 65535);
            swiglu_bwd_kernel<float><<<blocks, block, 0, s>>>((const float*)grad, (const float*)gate, (const float*)up, (float*)dgate, (float*)dup, n);
            break;
        }
        case F16: {
            const unsigned int blocks = safe_grid_1d((n + 7) / 8, block, 65535);
            swiglu_bwd_kernel<__half><<<blocks, block, 0, s>>>((const __half*)grad, (const __half*)gate, (const __half*)up, (__half*)dgate, (__half*)dup, n);
            break;
        }
        case BF16: {
            const unsigned int blocks = safe_grid_1d((n + 7) / 8, block, 65535);
            swiglu_bwd_kernel<__mt_bfloat16><<<blocks, block, 0, s>>>((const __mt_bfloat16*)grad, (const __mt_bfloat16*)gate, (const __mt_bfloat16*)up, (__mt_bfloat16*)dgate, (__mt_bfloat16*)dup, n);
            break;
        }
        case F64: {
            const unsigned int blocks = safe_grid_1d((n + 1) / 2, block, 65535);
            swiglu_bwd_kernel<double><<<blocks, block, 0, s>>>((const double*)grad, (const double*)gate, (const double*)up, (double*)dgate, (double*)dup, n);
            break;
        }
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

extern "C" int tp_musa_logit_bwd(const void* dy, const void* x, void* dx, int dtype, int64_t n,
                                 float eps, musaStream_t s) {
    if (n == 0) return 0;
    int blocks = static_cast<int>((n + 255) / 256);
    switch (dtype) {
        case F32: logit_bwd_kernel<float><<<blocks, 256, 0, s>>>((const float*)dy, (const float*)x, (float*)dx, n, eps); break;
        case F16: logit_bwd_kernel<__half><<<blocks, 256, 0, s>>>((const __half*)dy, (const __half*)x, (__half*)dx, n, eps); break;
        case BF16: logit_bwd_kernel<__mt_bfloat16><<<blocks, 256, 0, s>>>((const __mt_bfloat16*)dy, (const __mt_bfloat16*)x, (__mt_bfloat16*)dx, n, eps); break;
        case F64: logit_bwd_kernel<double><<<blocks, 256, 0, s>>>((const double*)dy, (const double*)x, (double*)dx, n, eps); break;
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}