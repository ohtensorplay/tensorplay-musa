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

#define TP_BINS_CASE(name, type)                                                      \
    case name:                                                                        \
        binary_scalar_kernel<type><<<grid, block, 0, s>>>(dst, a, op, sval, ival, n); \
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

#define TP_TERN_CASE(name, type)                                                       \
    case name:                                                                         \
        ternary_kernel<type><<<grid, block, 0, s>>>(dst, self_ptr, a, b, op, val, g);  \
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
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float g = Scalar<T>::to_float(gate[idx]);
    float u = Scalar<T>::to_float(up[idx]);
    float sig = 1.0f / (1.0f + expf(-g));
    out[idx] = Scalar<T>::from(g * sig * u);
}

template <typename T>
__global__ void swiglu_bwd_kernel(const T* __restrict__ grad, const T* __restrict__ gate,
                                  const T* __restrict__ up, T* __restrict__ dgate,
                                  T* __restrict__ dup, int64_t n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float dy = Scalar<T>::to_float(grad[idx]);
    float g = Scalar<T>::to_float(gate[idx]);
    float u = Scalar<T>::to_float(up[idx]);
    float sig = 1.0f / (1.0f + expf(-g));
    float silu_g = g * sig;
    float dsilu_g = sig * (1.0f + g * (1.0f - sig));
    dgate[idx] = Scalar<T>::from(dy * u * dsilu_g);
    dup[idx] = Scalar<T>::from(dy * silu_g);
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
    if (n == 0) return 0;
    int blocks = static_cast<int>((n + 255) / 256);
    switch (dtype) {
        case F32: swiglu_fwd_kernel<float><<<blocks, 256, 0, s>>>((const float*)gate, (const float*)up, (float*)out, n); break;
        case F16: swiglu_fwd_kernel<__half><<<blocks, 256, 0, s>>>((const __half*)gate, (const __half*)up, (__half*)out, n); break;
        case BF16: swiglu_fwd_kernel<__mt_bfloat16><<<blocks, 256, 0, s>>>((const __mt_bfloat16*)gate, (const __mt_bfloat16*)up, (__mt_bfloat16*)out, n); break;
        case F64: swiglu_fwd_kernel<double><<<blocks, 256, 0, s>>>((const double*)gate, (const double*)up, (double*)out, n); break;
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

extern "C" int tp_musa_swiglu_bwd(const void* grad, const void* gate, const void* up, void* dgate,
                                  void* dup, int dtype, int64_t n, musaStream_t s) {
    if (n == 0) return 0;
    int blocks = static_cast<int>((n + 255) / 256);
    switch (dtype) {
        case F32: swiglu_bwd_kernel<float><<<blocks, 256, 0, s>>>((const float*)grad, (const float*)gate, (const float*)up, (float*)dgate, (float*)dup, n); break;
        case F16: swiglu_bwd_kernel<__half><<<blocks, 256, 0, s>>>((const __half*)grad, (const __half*)gate, (const __half*)up, (__half*)dgate, (__half*)dup, n); break;
        case BF16: swiglu_bwd_kernel<__mt_bfloat16><<<blocks, 256, 0, s>>>((const __mt_bfloat16*)grad, (const __mt_bfloat16*)gate, (const __mt_bfloat16*)up, (__mt_bfloat16*)dgate, (__mt_bfloat16*)dup, n); break;
        case F64: swiglu_bwd_kernel<double><<<blocks, 256, 0, s>>>((const double*)grad, (const double*)gate, (const double*)up, (double*)dgate, (double*)dup, n); break;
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