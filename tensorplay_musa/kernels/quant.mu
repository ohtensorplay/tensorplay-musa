// FP8 (E4M3FN / E5M2) and INT8/UINT8 quantization & dequantization device
// kernels on MUSA.

#include <cmath>
#include <cstdint>

#include "device.h"

namespace {

using namespace tpm;

constexpr int kBlock = 256;

// OCP FP8 E4M3FN: 1 sign, 4 exp (bias=7), 3 mantissa; max finite = 448.0, no Inf.
__device__ __forceinline__ uint8_t float_to_fp8_e4m3fn(float v) {
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    const uint32_t sign = (bits >> 31) & 1u;
    const uint32_t abs_bits = bits & 0x7fffffffu;
    if ((abs_bits & 0x7f800000u) == 0x7f800000u && (abs_bits & 0x007fffffu) != 0) {
        return static_cast<uint8_t>((sign << 7) | 0x7fu); // NaN
    }
    const float av = fabsf(v);
    if (av >= 448.0f) return static_cast<uint8_t>((sign << 7) | 0x7eu); // saturate to max finite 448
    if (av == 0.0f) return static_cast<uint8_t>(sign << 7);

    // Subnormal threshold: 2^-6 = 0.015625
    if (av < 0.015625f) {
        // value = m * 2^-9
        const int m = __float2int_rn(av * 512.0f);
        if (m <= 0) return static_cast<uint8_t>(sign << 7);
        if (m >= 8) return static_cast<uint8_t>((sign << 7) | 0x08u);
        return static_cast<uint8_t>((sign << 7) | static_cast<uint32_t>(m));
    }

    int exp_unbiased = static_cast<int>((abs_bits >> 23) & 0xffu) - 127;
    int exp_fp8 = exp_unbiased + 7;
    uint32_t mant = abs_bits & 0x007fffffu;
    // Round-to-nearest-even to 3 mantissa bits (shift right 20).
    uint32_t low = mant & 0x000fffffu;
    uint32_t m3 = mant >> 20;
    if (low > 0x00080000u || (low == 0x00080000u && (m3 & 1u))) {
        m3 += 1;
        if (m3 == 8) {
            m3 = 0;
            exp_fp8 += 1;
        }
    }
    if (exp_fp8 >= 15 && m3 >= 7) return static_cast<uint8_t>((sign << 7) | 0x7eu);
    if (exp_fp8 >= 16) return static_cast<uint8_t>((sign << 7) | 0x7eu);
    return static_cast<uint8_t>((sign << 7) | (static_cast<uint32_t>(exp_fp8) << 3) | m3);
}

__device__ __forceinline__ float fp8_e4m3fn_to_float(uint8_t b) {
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t exp = (b >> 3) & 0xfu;
    const uint32_t mant = b & 0x7u;
    if (exp == 15 && mant == 7) return NAN;
    float val;
    if (exp == 0) {
        val = ldexpf(static_cast<float>(mant), -9);
    } else {
        val = ldexpf(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
    }
    return sign ? -val : val;
}

// IEEE FP8 E5M2: 1 sign, 5 exp (bias=15), 2 mantissa; max finite = 57344.0.
__device__ __forceinline__ uint8_t float_to_fp8_e5m2(float v) {
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    const uint32_t sign = (bits >> 31) & 1u;
    const uint32_t abs_bits = bits & 0x7fffffffu;
    if ((abs_bits & 0x7f800000u) == 0x7f800000u) {
        if ((abs_bits & 0x007fffffu) != 0) return static_cast<uint8_t>((sign << 7) | 0x7fu); // NaN
        return static_cast<uint8_t>((sign << 7) | 0x7cu); // Inf
    }
    const float av = fabsf(v);
    if (av >= 57344.0f) return static_cast<uint8_t>((sign << 7) | 0x7bu); // max finite
    if (av == 0.0f) return static_cast<uint8_t>(sign << 7);

    // Subnormal threshold: 2^-14
    if (av < 6.103515625e-5f) {
        const int m = __float2int_rn(av * 65536.0f); // * 2^16
        if (m <= 0) return static_cast<uint8_t>(sign << 7);
        if (m >= 4) return static_cast<uint8_t>((sign << 7) | 0x04u);
        return static_cast<uint8_t>((sign << 7) | static_cast<uint32_t>(m));
    }

    int exp_unbiased = static_cast<int>((abs_bits >> 23) & 0xffu) - 127;
    int exp_fp8 = exp_unbiased + 15;
    uint32_t mant = abs_bits & 0x007fffffu;
    uint32_t low = mant & 0x001fffffu;
    uint32_t m2 = mant >> 21;
    if (low > 0x00100000u || (low == 0x00100000u && (m2 & 1u))) {
        m2 += 1;
        if (m2 == 4) {
            m2 = 0;
            exp_fp8 += 1;
        }
    }
    if (exp_fp8 >= 31) return static_cast<uint8_t>((sign << 7) | 0x7bu);
    return static_cast<uint8_t>((sign << 7) | (static_cast<uint32_t>(exp_fp8) << 2) | m2);
}

__device__ __forceinline__ float fp8_e5m2_to_float(uint8_t b) {
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t exp = (b >> 2) & 0x1fu;
    const uint32_t mant = b & 0x3u;
    if (exp == 31) {
        if (mant != 0) return NAN;
        return sign ? -INFINITY : INFINITY;
    }
    float val;
    if (exp == 0) {
        val = ldexpf(static_cast<float>(mant), -16);
    } else {
        val = ldexpf(1.0f + static_cast<float>(mant) * 0.25f, static_cast<int>(exp) - 15);
    }
    return sign ? -val : val;
}

template <typename T>
__global__ void quant_fp8_kernel(const T* __restrict__ src, uint8_t* __restrict__ dst,
                                 const float* __restrict__ scale, int64_t n, int is_e5m2) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float sc = scale != nullptr ? *scale : 1.0f;
    const float v = Scalar<T>::to_float(Scalar<T>::load(src + i)) / sc;
    dst[i] = is_e5m2 ? float_to_fp8_e5m2(v) : float_to_fp8_e4m3fn(v);
}

template <typename T>
__global__ void dequant_fp8_kernel(const uint8_t* __restrict__ src, T* __restrict__ dst,
                                   const float* __restrict__ scale, int64_t n, int is_e5m2) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float sc = scale != nullptr ? *scale : 1.0f;
    const float v = (is_e5m2 ? fp8_e5m2_to_float(src[i]) : fp8_e4m3fn_to_float(src[i])) * sc;
    Scalar<T>::store(dst + i, Scalar<T>::from(v));
}

template <typename SrcT, typename DstT>
__global__ void quant_per_tensor_kernel(const SrcT* __restrict__ src, DstT* __restrict__ dst,
                                        float inv_scale, int64_t zp, int64_t qmin, int64_t qmax,
                                        int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = Scalar<SrcT>::to_float(Scalar<SrcT>::load(src + i));
    int64_t q = static_cast<int64_t>(rintf(v * inv_scale)) + zp;
    if (q < qmin) q = qmin;
    if (q > qmax) q = qmax;
    dst[i] = static_cast<DstT>(q);
}

template <typename SrcT, typename DstT>
__global__ void quant_per_channel_kernel(const SrcT* __restrict__ src, DstT* __restrict__ dst,
                                         const float* __restrict__ scales,
                                         const int64_t* __restrict__ zps, int64_t outer,
                                         int64_t ch, int64_t inner, int64_t qmin, int64_t qmax) {
    const int64_t total = outer * ch * inner;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t c = (i / inner) % ch;
    const float v = Scalar<SrcT>::to_float(Scalar<SrcT>::load(src + i));
    int64_t q = static_cast<int64_t>(rintf(v / scales[c])) + zps[c];
    if (q < qmin) q = qmin;
    if (q > qmax) q = qmax;
    dst[i] = static_cast<DstT>(q);
}

} // namespace

extern "C" {

int tp_musa_quant_fp8(const void* src, void* dst, const float* scale, int src_dtype, int is_e5m2,
                      int64_t n, musaStream_t s) {
    if (n <= 0) return 0;
    const int grid = static_cast<int>((n + kBlock - 1) / kBlock);
    switch (src_dtype) {
        case F32:
            quant_fp8_kernel<float><<<grid, kBlock, 0, s>>>(
                static_cast<const float*>(src), static_cast<uint8_t*>(dst), scale, n, is_e5m2);
            break;
        case F16:
            quant_fp8_kernel<__half><<<grid, kBlock, 0, s>>>(
                static_cast<const __half*>(src), static_cast<uint8_t*>(dst), scale, n, is_e5m2);
            break;
        case BF16:
            quant_fp8_kernel<__mt_bfloat16><<<grid, kBlock, 0, s>>>(
                static_cast<const __mt_bfloat16*>(src), static_cast<uint8_t*>(dst), scale, n,
                is_e5m2);
            break;
        case F64:
            quant_fp8_kernel<double><<<grid, kBlock, 0, s>>>(
                static_cast<const double*>(src), static_cast<uint8_t*>(dst), scale, n, is_e5m2);
            break;
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

int tp_musa_dequant_fp8(const void* src, void* dst, const float* scale, int dst_dtype, int is_e5m2,
                        int64_t n, musaStream_t s) {
    if (n <= 0) return 0;
    const int grid = static_cast<int>((n + kBlock - 1) / kBlock);
    switch (dst_dtype) {
        case F32:
            dequant_fp8_kernel<float><<<grid, kBlock, 0, s>>>(
                static_cast<const uint8_t*>(src), static_cast<float*>(dst), scale, n, is_e5m2);
            break;
        case F16:
            dequant_fp8_kernel<__half><<<grid, kBlock, 0, s>>>(
                static_cast<const uint8_t*>(src), static_cast<__half*>(dst), scale, n, is_e5m2);
            break;
        case BF16:
            dequant_fp8_kernel<__mt_bfloat16><<<grid, kBlock, 0, s>>>(
                static_cast<const uint8_t*>(src), static_cast<__mt_bfloat16*>(dst), scale, n,
                is_e5m2);
            break;
        case F64:
            dequant_fp8_kernel<double><<<grid, kBlock, 0, s>>>(
                static_cast<const uint8_t*>(src), static_cast<double*>(dst), scale, n, is_e5m2);
            break;
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

int tp_musa_quant_per_tensor(const void* src, void* dst, int src_dtype, int dst_dtype,
                             float inv_scale, int64_t zp, int64_t qmin, int64_t qmax, int64_t n,
                             musaStream_t s) {
    if (n <= 0) return 0;
    const int grid = static_cast<int>((n + kBlock - 1) / kBlock);
    auto dispatch_dst = [&](auto src_tag) -> int {
        using S = decltype(src_tag);
        switch (dst_dtype) {
            case I8:
                quant_per_tensor_kernel<S, int8_t><<<grid, kBlock, 0, s>>>(
                    static_cast<const S*>(src), static_cast<int8_t*>(dst), inv_scale, zp, qmin,
                    qmax, n);
                return 0;
            case U8:
                quant_per_tensor_kernel<S, uint8_t><<<grid, kBlock, 0, s>>>(
                    static_cast<const S*>(src), static_cast<uint8_t*>(dst), inv_scale, zp, qmin,
                    qmax, n);
                return 0;
            case I32:
                quant_per_tensor_kernel<S, int32_t><<<grid, kBlock, 0, s>>>(
                    static_cast<const S*>(src), static_cast<int32_t*>(dst), inv_scale, zp, qmin,
                    qmax, n);
                return 0;
            default: return 1;
        }
    };
    int rc = 1;
    switch (src_dtype) {
        case F32: rc = dispatch_dst(float{}); break;
        case F16: rc = dispatch_dst(__half{}); break;
        case BF16: rc = dispatch_dst(__mt_bfloat16{}); break;
        default: return 1;
    }
    return rc == 0 ? static_cast<int>(musaGetLastError()) : rc;
}

int tp_musa_quant_per_channel(const void* src, void* dst, const float* scales, const int64_t* zps,
                              int src_dtype, int dst_dtype, int64_t outer, int64_t ch,
                              int64_t inner, int64_t qmin, int64_t qmax, musaStream_t s) {
    const int64_t total = outer * ch * inner;
    if (total <= 0) return 0;
    const int grid = static_cast<int>((total + kBlock - 1) / kBlock);
    auto dispatch_dst = [&](auto src_tag) -> int {
        using S = decltype(src_tag);
        switch (dst_dtype) {
            case I8:
                quant_per_channel_kernel<S, int8_t><<<grid, kBlock, 0, s>>>(
                    static_cast<const S*>(src), static_cast<int8_t*>(dst), scales, zps, outer, ch,
                    inner, qmin, qmax);
                return 0;
            case U8:
                quant_per_channel_kernel<S, uint8_t><<<grid, kBlock, 0, s>>>(
                    static_cast<const S*>(src), static_cast<uint8_t*>(dst), scales, zps, outer, ch,
                    inner, qmin, qmax);
                return 0;
            default: return 1;
        }
    };
    int rc = 1;
    switch (src_dtype) {
        case F32: rc = dispatch_dst(float{}); break;
        case F16: rc = dispatch_dst(__half{}); break;
        case BF16: rc = dispatch_dst(__mt_bfloat16{}); break;
        default: return 1;
    }
    return rc == 0 ? static_cast<int>(musaGetLastError()) : rc;
}

} // extern "C"

__global__ void int8_mm_tiled_kernel(const int8_t* __restrict__ A, const int8_t* __restrict__ B,
                                     int32_t* __restrict__ C, int64_t M, int64_t N, int64_t K) {
    __shared__ int8_t As[16][16];
    __shared__ int8_t Bs[16][16];
    int row = blockIdx.y * 16 + threadIdx.y;
    int col = blockIdx.x * 16 + threadIdx.x;
    int32_t acc = 0;
    for (int64_t t = 0; t < K; t += 16) {
        As[threadIdx.y][threadIdx.x] = (row < M && t + threadIdx.x < K) ? A[row * K + t + threadIdx.x] : 0;
        Bs[threadIdx.y][threadIdx.x] = (t + threadIdx.y < K && col < N) ? B[(t + threadIdx.y) * N + col] : 0;
        __syncthreads();
        for (int k = 0; k < 16; ++k) {
            acc += static_cast<int32_t>(As[threadIdx.y][k]) * static_cast<int32_t>(Bs[k][threadIdx.x]);
        }
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = acc;
}

template <typename T>
__global__ void weight_int8pack_mm_kernel(const T* __restrict__ A, const int8_t* __restrict__ B,
                                          const T* __restrict__ scales, T* __restrict__ C,
                                          int64_t M, int64_t N, int64_t K) {
    // A: [M, K], B: [N, K] (transposed weight), scales: [N], C: [M, N]
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    const T* a_row = A + row * K;
    const int8_t* b_row = B + col * K;
    for (int64_t k = 0; k < K; ++k) {
        acc += Scalar<T>::to_float(a_row[k]) * static_cast<float>(b_row[k]);
    }
    C[row * N + col] = Scalar<T>::from(acc * Scalar<T>::to_float(scales[col]));
}

extern "C" {

int tp_musa_int_mm(const int8_t* A, const int8_t* B, int32_t* C, int64_t M, int64_t N, int64_t K,
                   musaStream_t s) {
    if (M == 0 || N == 0) return 0;
    dim3 block(16, 16);
    dim3 grid(static_cast<unsigned int>((N + 15) / 16), static_cast<unsigned int>((M + 15) / 16));
    int8_mm_tiled_kernel<<<grid, block, 0, s>>>(A, B, C, M, N, K);
    return static_cast<int>(musaGetLastError());
}

int tp_musa_weight_int8pack_mm(const void* A, const int8_t* B, const void* scales, void* C,
                               int dtype, int64_t M, int64_t N, int64_t K, musaStream_t s) {
    if (M == 0 || N == 0) return 0;
    dim3 block(16, 16);
    dim3 grid(static_cast<unsigned int>((N + 15) / 16), static_cast<unsigned int>((M + 15) / 16));
    switch (dtype) {
        case F32: weight_int8pack_mm_kernel<float><<<grid, block, 0, s>>>((const float*)A, B, (const float*)scales, (float*)C, M, N, K); break;
        case F16: weight_int8pack_mm_kernel<__half><<<grid, block, 0, s>>>((const __half*)A, B, (const __half*)scales, (__half*)C, M, N, K); break;
        case BF16: weight_int8pack_mm_kernel<__mt_bfloat16><<<grid, block, 0, s>>>((const __mt_bfloat16*)A, B, (const __mt_bfloat16*)scales, (__mt_bfloat16*)C, M, N, K); break;
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

} // extern "C"
