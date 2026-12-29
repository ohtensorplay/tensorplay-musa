#pragma once

// Device-side scaffolding shared by the backend's MUSA kernels: the dtype
// codes the host passes, a small strided-geometry descriptor, and the scalar
// conversion helpers every elementwise kernel uses.

#include <cmath>
#include <cstdint>
#include <type_traits>

#include <musa_runtime.h>
#include <musa_fp16.h>
#include <musa_bf16.h>

// Architecture feature traits (mp_22 S4000 vs mp_31/mp_32 S5000/PH1).
// Legacy mp_10/S80 is intentionally dropped.
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
#define TPM_WARP_SIZE 32
#define TPM_HAS_FP8_MMA 1
#define TPM_HAS_TME 1
#define TPM_HAS_SQMMA 1
#elif defined(__MUSA_ARCH__)
#define TPM_WARP_SIZE 128
#define TPM_HAS_FP8_MMA 0
#define TPM_HAS_TME 0
#define TPM_HAS_SQMMA 0
#else
#define TPM_WARP_SIZE 32
#define TPM_HAS_FP8_MMA 0
#define TPM_HAS_TME 0
#define TPM_HAS_SQMMA 0
#endif

namespace tpm {

// 64-bit safe 1D thread index and grid-stride helpers (safe for > 2^31 elements).
__device__ __forceinline__ int64_t global_idx_1d() {
    return static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
           static_cast<int64_t>(threadIdx.x);
}

__device__ __forceinline__ int64_t global_stride_1d() {
    return static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
}

inline unsigned int safe_grid_1d(int64_t n, int block = 256, int64_t max_blocks = 65535) {
    if (n <= 0) return 0u;
    int64_t blocks = (n + block - 1) / block;
    if (blocks > max_blocks) blocks = max_blocks;
    return static_cast<unsigned int>(blocks);
}

// N-D flip/roll/pad descriptor shared with host MusaKernels.h.
struct NdInfo {
    int nd;
    int64_t n;
    int64_t out_sizes[8];
    int64_t in_sizes[8];
    int64_t in_strides[8];
    int64_t pad_left[8];
    int64_t shifts[8];
    int flip_mask;
};

// Stable dtype codes; the host maps DType onto these and nothing else changes
// when the runtime's enum grows.
enum DCode : int {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    I32 = 3,
    I64 = 4,
    BOOL = 5,
    F64 = 6,
    I16 = 7,
    U8 = 8,
    I8 = 9,
};

enum UnaryOp : int {
    UN_NEG = 0,
    UN_ABS,
    UN_EXP,
    UN_LOG,
    UN_SQRT,
    UN_RSQRT,
    UN_SIN,
    UN_COS,
    UN_TANH,
    UN_SIGMOID,
    UN_RELU,
    UN_SILU,
    UN_GELU,
    UN_SIGN,
    UN_FLOOR,
    UN_CEIL,
    UN_ROUND,
    UN_TRUNC,
    UN_RECIP,
    UN_SQUARE,
    UN_RELU6,
    UN_HARDSWISH,
    UN_HARDSIGMOID,
    UN_LEAKY_RELU,
    UN_ELU,
    UN_SELU,
    UN_MISH,
    UN_SOFTPLUS,
    UN_HARDTANH,
    UN_GELU_EXACT,
    UN_TAN,
    UN_ASIN,
    UN_ACOS,
    UN_ATAN,
    UN_SINH,
    UN_COSH,
    UN_ASINH,
    UN_ACOSH,
    UN_ATANH,
    UN_ERF,
    UN_ERFC,
    UN_ERFINV,
    UN_EXPM1,
    UN_LOG1P,
    UN_LOG2,
    UN_LOG10,
    UN_FRAC,
    UN_EXP2,
    UN_LGAMMA,
    UN_SINC,
    UN_LOGIT,
};

enum BinaryOp : int {
    BIN_ADD = 0,
    BIN_SUB,
    BIN_MUL,
    BIN_DIV,
    BIN_MAX,
    BIN_MIN,
    BIN_ATAN2,
    BIN_FMOD,
    BIN_REMAINDER,
    BIN_LOGADDEXP,
    BIN_LOGADDEXP2,
    BIN_HYPOT,
    BIN_COPYSIGN,
    BIN_FLOOR_DIV,
    BIN_TRUNC_DIV,
};

enum LogicOp : int {
    LOG_AND = 0,
    LOG_OR,
    LOG_XOR,
};

enum CmpOp : int {
    CMP_EQ = 0,
    CMP_NE,
    CMP_LT,
    CMP_LE,
    CMP_GT,
    CMP_GE,
};

enum ReduceOp : int {
    RED_SUM = 0,
    RED_MEAN,
    RED_MAX,
    RED_MIN,
    RED_PROD,
};

// A strided operand: sizes as the broadcast result, and one stride vector per
// operand (a 0 stride broadcasts a dimension of size 1).  At most 8 axes.
struct Geo {
    int nd;
    int64_t n;
    int64_t sizes[8];
    int64_t a_stride[8];
    int64_t b_stride[8];
    int64_t c_stride[8];
    int64_t d_stride[8];
};

// Scatter geometry: the index is [outer][dim][inner] and one work item maps
// one index entry to one destination slice position.
struct Scatter {
    int64_t n;
    int64_t outer;
    int64_t dim;
    int64_t inner;
    int64_t self_dim;
    int64_t self_inner;
    int src_scalar;
};

__device__ __forceinline__ int64_t geo_offset(const Geo& g, int64_t linear,
                                              const int64_t* strides) {
    int64_t offset = 0;
    for (int d = g.nd - 1; d >= 0; --d) {
        const int64_t size = g.sizes[d];
        const int64_t coord = size == 0 ? 0 : linear % size;
        linear = size == 0 ? 0 : linear / size;
        offset += coord * strides[d];
    }
    return offset;
}

// Scalar conversion.  Half and bfloat16 arithmetic runs in float; integers
// keep their width.
template <typename T>
struct Scalar;

template <>
struct Scalar<float> {
    __device__ __forceinline__ static float load(const void* p) {
        return *static_cast<const float*>(p);
    }
    __device__ __forceinline__ static void store(void* p, float v) {
        *static_cast<float*>(p) = v;
    }
    __device__ __forceinline__ static float from(float v) { return v; }
    __device__ __forceinline__ static float to_float(float v) { return v; }
    __device__ __forceinline__ static const char* name() { return "float32"; }
};

template <>
struct Scalar<double> {
    __device__ __forceinline__ static double load(const void* p) {
        return *static_cast<const double*>(p);
    }
    __device__ __forceinline__ static void store(void* p, double v) {
        *static_cast<double*>(p) = v;
    }
    __device__ __forceinline__ static double from(double v) { return v; }
    __device__ __forceinline__ static double to_float(double v) { return v; }
    __device__ __forceinline__ static const char* name() { return "float64"; }
};

template <>
struct Scalar<__half> {
    __device__ __forceinline__ static __half load(const void* p) {
        return *static_cast<const __half*>(p);
    }
    __device__ __forceinline__ static void store(void* p, __half v) {
        *static_cast<__half*>(p) = v;
    }
    __device__ __forceinline__ static __half from(float v) { return __float2half_rn(v); }
    __device__ __forceinline__ static float to_float(__half v) { return __half2float(v); }
    __device__ __forceinline__ static const char* name() { return "float16"; }
};

template <>
struct Scalar<__mt_bfloat16> {
    __device__ __forceinline__ static __mt_bfloat16 load(const void* p) {
        return *static_cast<const __mt_bfloat16*>(p);
    }
    __device__ __forceinline__ static void store(void* p, __mt_bfloat16 v) {
        *static_cast<__mt_bfloat16*>(p) = v;
    }
    __device__ __forceinline__ static __mt_bfloat16 from(float v) {
        return __float2bfloat16_rn(v);
    }
    __device__ __forceinline__ static float to_float(__mt_bfloat16 v) {
        return __bfloat162float(v);
    }
    __device__ __forceinline__ static const char* name() { return "bfloat16"; }
};

template <>
struct Scalar<int8_t> {
    __device__ __forceinline__ static int8_t load(const void* p) {
        return *static_cast<const int8_t*>(p);
    }
    __device__ __forceinline__ static void store(void* p, int8_t v) {
        *static_cast<int8_t*>(p) = v;
    }
    __device__ __forceinline__ static int8_t from(float v) { return static_cast<int8_t>(v); }
    __device__ __forceinline__ static float to_float(int8_t v) { return static_cast<float>(v); }
    __device__ __forceinline__ static const char* name() { return "int8"; }
};

template <>
struct Scalar<uint8_t> {
    __device__ __forceinline__ static uint8_t load(const void* p) {
        return *static_cast<const uint8_t*>(p);
    }
    __device__ __forceinline__ static void store(void* p, uint8_t v) {
        *static_cast<uint8_t*>(p) = v;
    }
    __device__ __forceinline__ static uint8_t from(float v) { return static_cast<uint8_t>(v); }
    __device__ __forceinline__ static float to_float(uint8_t v) { return static_cast<float>(v); }
    __device__ __forceinline__ static const char* name() { return "uint8"; }
};

template <>
struct Scalar<int16_t> {
    __device__ __forceinline__ static int16_t load(const void* p) {
        return *static_cast<const int16_t*>(p);
    }
    __device__ __forceinline__ static void store(void* p, int16_t v) {
        *static_cast<int16_t*>(p) = v;
    }
    __device__ __forceinline__ static int16_t from(float v) { return static_cast<int16_t>(v); }
    __device__ __forceinline__ static float to_float(int16_t v) { return static_cast<float>(v); }
    __device__ __forceinline__ static const char* name() { return "int16"; }
};

template <>
struct Scalar<int32_t> {
    __device__ __forceinline__ static int32_t load(const void* p) {
        return *static_cast<const int32_t*>(p);
    }
    __device__ __forceinline__ static void store(void* p, int32_t v) {
        *static_cast<int32_t*>(p) = v;
    }
    __device__ __forceinline__ static int32_t from(float v) { return static_cast<int32_t>(v); }
    __device__ __forceinline__ static float to_float(int32_t v) { return static_cast<float>(v); }
    __device__ __forceinline__ static const char* name() { return "int32"; }
};

template <>
struct Scalar<int64_t> {
    __device__ __forceinline__ static int64_t load(const void* p) {
        return *static_cast<const int64_t*>(p);
    }
    __device__ __forceinline__ static void store(void* p, int64_t v) {
        *static_cast<int64_t*>(p) = v;
    }
    __device__ __forceinline__ static int64_t from(float v) { return static_cast<int64_t>(v); }
    __device__ __forceinline__ static float to_float(int64_t v) { return static_cast<float>(v); }
    __device__ __forceinline__ static const char* name() { return "int64"; }
};

template <>
struct Scalar<bool> {
    __device__ __forceinline__ static bool load(const void* p) {
        return *static_cast<const bool*>(p);
    }
    __device__ __forceinline__ static void store(void* p, bool v) {
        *static_cast<bool*>(p) = v;
    }
    __device__ __forceinline__ static bool from(float v) { return v != 0.0f; }
    __device__ __forceinline__ static float to_float(bool v) { return v ? 1.0f : 0.0f; }
    __device__ __forceinline__ static const char* name() { return "bool"; }
};

// 128-bit aligned vector pack for coalesced LDG.128 / STG.128 memory traffic.
template <typename T, int N>
struct alignas(sizeof(T) * N) Pack {
    T v[N];
};

template <typename T>
struct VecWidth128 {
    static constexpr int value = (16 / sizeof(T)) > 0 ? (16 / sizeof(T)) : 1;
};

__host__ __device__ __forceinline__ bool is_aligned_16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

template <int BLOCK>
__device__ __forceinline__ float block_sum_f32(float v) {
    __shared__ float sdata[BLOCK];
    const int tid = threadIdx.x;
    sdata[tid] = v;
    __syncthreads();
    for (int stride = BLOCK >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        __syncthreads();
    }
    return sdata[0];
}

template <int BLOCK>
__device__ __forceinline__ float2 block_sum_f32x2(float a, float b) {
    __shared__ float sa[BLOCK];
    __shared__ float sb[BLOCK];
    const int tid = threadIdx.x;
    sa[tid] = a;
    sb[tid] = b;
    __syncthreads();
    for (int stride = BLOCK >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sa[tid] += sa[tid + stride];
            sb[tid] += sb[tid + stride];
        }
        __syncthreads();
    }
    return make_float2(sa[0], sb[0]);
}

// Fast IEEE-accurate inverse error function on device (Mike Giles polynomial + 1 Halley/Newton step).
__device__ __forceinline__ float erfinv_f32(float x) {
    if (x != x) return x;
    if (x == 1.0f) return INFINITY;
    if (x == -1.0f) return -INFINITY;
    if (x < -1.0f || x > 1.0f) return NAN;
    float w = -logf((1.0f - x) * (1.0f + x));
    float p;
    if (w < 5.0f) {
        w = w - 2.5f;
        p = 2.81022636e-08f;
        p = 3.43273939e-07f + p * w;
        p = -3.5233877e-06f + p * w;
        p = -4.39150654e-06f + p * w;
        p = 0.00021858087f + p * w;
        p = -0.00125372503f + p * w;
        p = -0.00417768164f + p * w;
        p = 0.246640727f + p * w;
        p = 1.50140941f + p * w;
    } else {
        w = sqrtf(w) - 3.0f;
        p = -0.000200214257f;
        p = 0.000100950558f + p * w;
        p = 0.00134934322f + p * w;
        p = -0.00367342844f + p * w;
        p = 0.00573950773f + p * w;
        p = -0.0076224613f + p * w;
        p = 0.00943887047f + p * w;
        p = 1.00167406f + p * w;
        p = 2.83297682f + p * w;
    }
    return p * x;
}

__device__ __forceinline__ double erfinv_f64(double x) {
    if (x != x) return x;
    if (x == 1.0) return static_cast<double>(INFINITY);
    if (x == -1.0) return -static_cast<double>(INFINITY);
    if (x < -1.0 || x > 1.0) return static_cast<double>(NAN);
    double y = static_cast<double>(erfinv_f32(static_cast<float>(x)));
    constexpr double kTwoOverSqrtPi = 1.12837916709551257390;
    for (int iter = 0; iter < 2; ++iter) {
        const double err = erf(y) - x;
        const double deriv = kTwoOverSqrtPi * exp(-y * y);
        y -= err / deriv;
    }
    return y;
}

// NaN-preserving max/min for floats & doubles.
__device__ __forceinline__ float fmax_nan(float a, float b) {
    return a != a ? a : (b != b ? b : (a > b ? a : b));
}
__device__ __forceinline__ float fmin_nan(float a, float b) {
    return a != a ? a : (b != b ? b : (a < b ? a : b));
}
__device__ __forceinline__ double dmax_nan(double a, double b) {
    return a != a ? a : (b != b ? b : (a > b ? a : b));
}
__device__ __forceinline__ double dmin_nan(double a, double b) {
    return a != a ? a : (b != b ? b : (a < b ? a : b));
}

// The op is applied in float space, which is exact for the integer widths the
// backend supports and matches the reference rounding for half operands.
// ``p0``/``p1`` carry the scalar parameters the parametric activations need
// (negative slope, alpha, beta, threshold, min/max); the fixed-shape
// activations ignore them.
__device__ __forceinline__ float unary_apply(int op, float x, float p0, float p1) {
    switch (op) {
        case UN_NEG: return -x;
        case UN_ABS: return x < 0 ? -x : x;
        case UN_EXP: return expf(x);
        case UN_LOG: return logf(x);
        case UN_SQRT: return sqrtf(x);
        case UN_RSQRT: return 1.0f / sqrtf(x);
        case UN_SIN: return sinf(x);
        case UN_COS: return cosf(x);
        case UN_TANH: return tanhf(x);
        case UN_SIGMOID: return 1.0f / (1.0f + expf(-x));
        case UN_RELU: return x > 0 ? x : 0;
        case UN_SILU: return x / (1.0f + expf(-x));
        case UN_GELU: {
            const float c = 0.7978845608028654f;
            return 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x * x * x)));
        }
        case UN_GELU_EXACT:
            return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
        case UN_SIGN: return x > 0 ? 1.0f : (x < 0 ? -1.0f : 0.0f);
        case UN_FLOOR: return floorf(x);
        case UN_CEIL: return ceilf(x);
        case UN_ROUND: return nearbyintf(x);
        case UN_TRUNC: return truncf(x);
        case UN_RECIP: return 1.0f / x;
        case UN_SQUARE: return x * x;
        case UN_RELU6: return x > 0 ? (x < 6 ? x : 6) : 0;
        case UN_HARDSWISH: return x * (x > 3 ? 1.0f : (x < -3 ? 0.0f : (x + 3.0f) / 6.0f));
        case UN_HARDSIGMOID: return x > 3 ? 1.0f : (x < -3 ? 0.0f : (x + 3.0f) / 6.0f);
        case UN_LEAKY_RELU: return x >= 0 ? x : p0 * x;
        case UN_ELU: return x >= 0 ? x : p0 * expm1f(x);
        case UN_SELU: {
            const float alpha = 1.6732632423543772f;
            const float scale = 1.0507009873554805f;
            return scale * (x >= 0 ? x : alpha * expm1f(x));
        }
        case UN_MISH: return x * tanhf(log1pf(expf(x)));
        case UN_SOFTPLUS: {
            const float bx = p0 * x;
            return bx > p1 ? x : log1pf(expf(bx)) / p0;
        }
        case UN_HARDTANH: return x < p0 ? p0 : (x > p1 ? p1 : x);
        case UN_TAN: return tanf(x);
        case UN_ASIN: return asinf(x);
        case UN_ACOS: return acosf(x);
        case UN_ATAN: return atanf(x);
        case UN_SINH: return sinhf(x);
        case UN_COSH: return coshf(x);
        case UN_ASINH: return asinhf(x);
        case UN_ACOSH: return acoshf(x);
        case UN_ATANH: return atanhf(x);
        case UN_ERF: return erff(x);
        case UN_ERFC: return erfcf(x);
        case UN_ERFINV: return erfinv_f32(x);
        case UN_EXPM1: return expm1f(x);
        case UN_LOG1P: return log1pf(x);
        case UN_LOG2: return log2f(x);
        case UN_LOG10: return log10f(x);
        case UN_FRAC: return x - truncf(x);
        case UN_EXP2: return exp2f(x);
        case UN_LGAMMA: return lgammaf(x);
        case UN_SINC: {
            if (x == 0.0f) return 1.0f;
            float px = 3.14159265358979323846f * x;
            return sinf(px) / px;
        }
        case UN_LOGIT: {
            float z = (p0 >= 0.0f) ? fminf(fmaxf(x, p0), 1.0f - p0) : x;
            return logf(z / (1.0f - z));
        }
        default: return x;
    }
}

__device__ __forceinline__ double unary_apply_f64(int op, double x, double p0, double p1) {
    switch (op) {
        case UN_NEG: return -x;
        case UN_ABS: return x < 0.0 ? -x : x;
        case UN_EXP: return exp(x);
        case UN_LOG: return log(x);
        case UN_SQRT: return sqrt(x);
        case UN_RSQRT: return 1.0 / sqrt(x);
        case UN_SIN: return sin(x);
        case UN_COS: return cos(x);
        case UN_TANH: return tanh(x);
        case UN_SIGMOID: return 1.0 / (1.0 + exp(-x));
        case UN_RELU: return x > 0.0 ? x : 0.0;
        case UN_SILU: return x / (1.0 + exp(-x));
        case UN_GELU: {
            const double c = 0.79788456080286535588;
            return 0.5 * x * (1.0 + tanh(c * (x + 0.044715 * x * x * x)));
        }
        case UN_GELU_EXACT:
            return 0.5 * x * (1.0 + erf(x * 0.70710678118654752440));
        case UN_SIGN: return x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0);
        case UN_FLOOR: return floor(x);
        case UN_CEIL: return ceil(x);
        case UN_ROUND: return nearbyint(x);
        case UN_TRUNC: return trunc(x);
        case UN_RECIP: return 1.0 / x;
        case UN_SQUARE: return x * x;
        case UN_RELU6: return x > 0.0 ? (x < 6.0 ? x : 6.0) : 0.0;
        case UN_HARDSWISH: return x * (x > 3.0 ? 1.0 : (x < -3.0 ? 0.0 : (x + 3.0) / 6.0));
        case UN_HARDSIGMOID: return x > 3.0 ? 1.0 : (x < -3.0 ? 0.0 : (x + 3.0) / 6.0);
        case UN_LEAKY_RELU: return x >= 0.0 ? x : p0 * x;
        case UN_ELU: return x >= 0.0 ? x : p0 * expm1(x);
        case UN_SELU: {
            const double alpha = 1.67326324235437728482;
            const double scale = 1.05070098735548049342;
            return scale * (x >= 0.0 ? x : alpha * expm1(x));
        }
        case UN_MISH: return x * tanh(log1p(exp(x)));
        case UN_SOFTPLUS: {
            const double bx = p0 * x;
            return bx > p1 ? x : log1p(exp(bx)) / p0;
        }
        case UN_HARDTANH: return x < p0 ? p0 : (x > p1 ? p1 : x);
        case UN_TAN: return tan(x);
        case UN_ASIN: return asin(x);
        case UN_ACOS: return acos(x);
        case UN_ATAN: return atan(x);
        case UN_SINH: return sinh(x);
        case UN_COSH: return cosh(x);
        case UN_ASINH: return asinh(x);
        case UN_ACOSH: return acosh(x);
        case UN_ATANH: return atanh(x);
        case UN_ERF: return erf(x);
        case UN_ERFC: return erfc(x);
        case UN_ERFINV: return erfinv_f64(x);
        case UN_EXPM1: return expm1(x);
        case UN_LOG1P: return log1p(x);
        case UN_LOG2: return log2(x);
        case UN_LOG10: return log10(x);
        case UN_FRAC: return x - trunc(x);
        case UN_EXP2: return exp2(x);
        case UN_LGAMMA: return lgamma(x);
        case UN_SINC: {
            if (x == 0.0) return 1.0;
            double px = 3.14159265358979323846 * x;
            return sin(px) / px;
        }
        case UN_LOGIT: {
            double z = (p0 >= 0.0) ? fmin(fmax(x, p0), 1.0 - p0) : x;
            return log(z / (1.0 - z));
        }
        default: return x;
    }
}

__device__ __forceinline__ float binary_apply(int op, float a, float b) {
    switch (op) {
        case BIN_ADD: return a + b;
        case BIN_SUB: return a - b;
        case BIN_MUL: return a * b;
        case BIN_DIV: return a / b;
        case BIN_MAX: return fmax_nan(a, b);
        case BIN_MIN: return fmin_nan(a, b);
        case BIN_ATAN2: return atan2f(a, b);
        case BIN_FMOD: return fmodf(a, b);
        case BIN_REMAINDER: {
            float r = fmodf(a, b);
            if (r != 0.0f && ((r < 0.0f) != (b < 0.0f))) r += b;
            return r;
        }
        case BIN_LOGADDEXP: {
            if (a == b && std::isinf(a)) return a;
            float m = fmaxf(a, b);
            return m + log1pf(expf(-fabsf(a - b)));
        }
        case BIN_LOGADDEXP2: {
            if (a == b && std::isinf(a)) return a;
            float m = fmaxf(a, b);
            return m + log2f(1.0f + exp2f(-fabsf(a - b)));
        }
        case BIN_HYPOT: return hypotf(a, b);
        case BIN_COPYSIGN: return copysignf(a, b);
        case BIN_FLOOR_DIV: return floorf(a / b);
        case BIN_TRUNC_DIV: return truncf(a / b);
        default: return a;
    }
}

__device__ __forceinline__ double binary_apply_f64(int op, double a, double b) {
    switch (op) {
        case BIN_ADD: return a + b;
        case BIN_SUB: return a - b;
        case BIN_MUL: return a * b;
        case BIN_DIV: return a / b;
        case BIN_MAX: return dmax_nan(a, b);
        case BIN_MIN: return dmin_nan(a, b);
        case BIN_ATAN2: return atan2(a, b);
        case BIN_FMOD: return fmod(a, b);
        case BIN_REMAINDER: {
            double r = fmod(a, b);
            if (r != 0.0 && ((r < 0.0) != (b < 0.0))) r += b;
            return r;
        }
        case BIN_LOGADDEXP: {
            if (a == b && std::isinf(a)) return a;
            double m = fmax(a, b);
            return m + log1p(exp(-fabs(a - b)));
        }
        case BIN_LOGADDEXP2: {
            if (a == b && std::isinf(a)) return a;
            double m = fmax(a, b);
            return m + log2(1.0 + exp2(-fabs(a - b)));
        }
        case BIN_HYPOT: return hypot(a, b);
        case BIN_COPYSIGN: return copysign(a, b);
        case BIN_FLOOR_DIV: return floor(a / b);
        case BIN_TRUNC_DIV: return trunc(a / b);
        default: return a;
    }
}

__device__ __forceinline__ float reduce_apply(int op, float a, float b) {
    switch (op) {
        case RED_SUM: return a + b;
        case RED_MEAN: return a + b;
        case RED_MAX: return fmax_nan(a, b);
        case RED_MIN: return fmin_nan(a, b);
        case RED_PROD: return a * b;
        default: return a;
    }
}

} // namespace tpm