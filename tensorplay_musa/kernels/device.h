#pragma once

// Device-side scaffolding shared by the backend's MUSA kernels: the dtype
// codes the host passes, a small strided-geometry descriptor, and the scalar
// conversion helpers every elementwise kernel uses.

#include <cstdint>

#include <musa_runtime.h>
#include <musa_fp16.h>
#include <musa_bf16.h>

namespace tpm {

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
};

enum BinaryOp : int {
    BIN_ADD = 0,
    BIN_SUB,
    BIN_MUL,
    BIN_DIV,
    BIN_MAX,
    BIN_MIN,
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

// NaN-preserving max/min for floats.
__device__ __forceinline__ float fmax_nan(float a, float b) {
    return a != a ? a : (b != b ? b : (a > b ? a : b));
}
__device__ __forceinline__ float fmin_nan(float a, float b) {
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
        case UN_ELU: return x >= 0 ? x : p0 * (expf(x) - 1.0f);
        case UN_SELU: {
            const float alpha = 1.6732632423543772f;
            const float scale = 1.0507009873554805f;
            return scale * (x >= 0 ? x : alpha * (expf(x) - 1.0f));
        }
        case UN_MISH: return x * tanhf(logf(1.0f + expf(x)));
        case UN_SOFTPLUS: {
            const float bx = p0 * x;
            return bx > p1 ? x : logf(1.0f + expf(bx)) / p0;
        }
        case UN_HARDTANH: return x < p0 ? p0 : (x > p1 ? p1 : x);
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