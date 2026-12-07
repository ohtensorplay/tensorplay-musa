// Device-side Philox4x32-10 PRNG, distribution samplers, fused dropout, and
// GPU radix-sorted randperm.

#include <cmath>
#include <cstdint>

#include <cub/device/device_radix_sort.cuh>

#include "device.h"

namespace {

using namespace tpm;

struct uint4_vals {
    uint32_t x, y, z, w;
};

__device__ __forceinline__ uint4_vals philox4x32_10(uint64_t seed, uint64_t ctr_lo,
                                                    uint64_t ctr_hi) {
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    uint32_t c0 = static_cast<uint32_t>(ctr_lo);
    uint32_t c1 = static_cast<uint32_t>(ctr_lo >> 32);
    uint32_t c2 = static_cast<uint32_t>(ctr_hi);
    uint32_t c3 = static_cast<uint32_t>(ctr_hi >> 32);

    constexpr uint32_t kPhiloxM4x32A = 0xD2511F53u;
    constexpr uint32_t kPhiloxM4x32B = 0xCD9E8D57u;
    constexpr uint32_t kPhiloxW32A = 0x9E3779B9u;
    constexpr uint32_t kPhiloxW32B = 0xBB67AE85u;

#pragma unroll
    for (int round = 0; round < 10; ++round) {
        uint64_t prod0 = static_cast<uint64_t>(kPhiloxM4x32A) * c0;
        uint64_t prod1 = static_cast<uint64_t>(kPhiloxM4x32B) * c2;
        uint32_t hi0 = static_cast<uint32_t>(prod0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(prod0);
        uint32_t hi1 = static_cast<uint32_t>(prod1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(prod1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        if (round < 9) {
            k0 += kPhiloxW32A;
            k1 += kPhiloxW32B;
        }
    }
    return {c0, c1, c2, c3};
}

// Convert uint32 -> uniform float in [0, 1) with 24 bits of mantissa.
__device__ __forceinline__ float u32_to_unit_f32(uint32_t v) {
    return static_cast<float>(v >> 8) * (1.0f / 16777216.0f);
}

// Open-interval (0, 1] for Box-Muller log safety.
__device__ __forceinline__ float u32_to_open_f32(uint32_t v) {
    return (static_cast<float>(v >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ double u64_to_unit_f64(uint32_t a, uint32_t b) {
    uint64_t v = (static_cast<uint64_t>(a) << 21) ^ static_cast<uint64_t>(b >> 11);
    return static_cast<double>(v & ((uint64_t(1) << 53) - 1)) * (1.0 / 9007199254740992.0);
}

template <typename T>
__global__ void uniform_kernel(T* __restrict__ out, int64_t n, double from, double to,
                               uint64_t seed, uint64_t offset) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t base = tid * 4;
    if (base >= n) return;
    const uint4_vals r = philox4x32_10(seed, offset + static_cast<uint64_t>(tid), 0);
    const double span = to - from;
    const uint32_t raw[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (base + i < n) {
            double u = static_cast<double>(u32_to_unit_f32(raw[i]));
            Scalar<T>::store(out + base + i, Scalar<T>::from(static_cast<float>(from + u * span)));
        }
    }
}

__global__ void uniform_f64_kernel(double* __restrict__ out, int64_t n, double from, double to,
                                   uint64_t seed, uint64_t offset) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t base = tid * 2;
    if (base >= n) return;
    const uint4_vals r = philox4x32_10(seed, offset + static_cast<uint64_t>(tid), 0);
    const double span = to - from;
    if (base < n) out[base] = from + u64_to_unit_f64(r.x, r.y) * span;
    if (base + 1 < n) out[base + 1] = from + u64_to_unit_f64(r.z, r.w) * span;
}

template <typename T>
__global__ void normal_kernel(T* __restrict__ out, int64_t n, double mean, double std,
                              uint64_t seed, uint64_t offset) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t base = tid * 4;
    if (base >= n) return;
    const uint4_vals r = philox4x32_10(seed, offset + static_cast<uint64_t>(tid), 0);
    constexpr float kTwoPi = 6.28318530717958647692f;
    float u1 = u32_to_open_f32(r.x);
    float u2 = u32_to_unit_f32(r.y);
    float u3 = u32_to_open_f32(r.z);
    float u4 = u32_to_unit_f32(r.w);

    float rad0 = sqrtf(-2.0f * logf(u1));
    float ang0 = kTwoPi * u2;
    float rad1 = sqrtf(-2.0f * logf(u3));
    float ang1 = kTwoPi * u4;

    float vals[4] = {
        static_cast<float>(mean + std * (rad0 * cosf(ang0))),
        static_cast<float>(mean + std * (rad0 * sinf(ang0))),
        static_cast<float>(mean + std * (rad1 * cosf(ang1))),
        static_cast<float>(mean + std * (rad1 * sinf(ang1))),
    };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (base + i < n) {
            Scalar<T>::store(out + base + i, Scalar<T>::from(vals[i]));
        }
    }
}

__global__ void normal_f64_kernel(double* __restrict__ out, int64_t n, double mean, double std,
                                  uint64_t seed, uint64_t offset) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t base = tid * 2;
    if (base >= n) return;
    const uint4_vals r = philox4x32_10(seed, offset + static_cast<uint64_t>(tid), 0);
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    double u1 = (u64_to_unit_f64(r.x, r.y) * (1.0 - 1e-15)) + 1e-15;
    double u2 = u64_to_unit_f64(r.z, r.w);
    double rad = sqrt(-2.0 * log(u1));
    double ang = kTwoPi * u2;
    if (base < n) out[base] = mean + std * (rad * cos(ang));
    if (base + 1 < n) out[base + 1] = mean + std * (rad * sin(ang));
}

template <typename T>
__global__ void randint_kernel(T* __restrict__ out, int64_t n, int64_t low, uint64_t range,
                               uint64_t seed, uint64_t offset) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t base = tid * 2;
    if (base >= n) return;
    const uint4_vals r = philox4x32_10(seed, offset + static_cast<uint64_t>(tid), 0);
    uint64_t v0 = (static_cast<uint64_t>(r.x) << 32) | r.y;
    uint64_t v1 = (static_cast<uint64_t>(r.z) << 32) | r.w;
    if (base < n) out[base] = static_cast<T>(low + static_cast<int64_t>(v0 % range));
    if (base + 1 < n) out[base + 1] = static_cast<T>(low + static_cast<int64_t>(v1 % range));
}

template <typename T>
__global__ void bernoulli_p_kernel(T* __restrict__ out, int64_t n, float p, uint64_t seed,
                                   uint64_t offset) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t base = tid * 4;
    if (base >= n) return;
    const uint4_vals r = philox4x32_10(seed, offset + static_cast<uint64_t>(tid), 0);
    const uint32_t raw[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (base + i < n) {
            float bit = u32_to_unit_f32(raw[i]) < p ? 1.0f : 0.0f;
            Scalar<T>::store(out + base + i, Scalar<T>::from(bit));
        }
    }
}

template <typename DstT, typename ProbT>
__global__ void bernoulli_tensor_kernel(DstT* __restrict__ out, const ProbT* __restrict__ probs,
                                        int64_t n, uint64_t seed, uint64_t offset) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t base = tid * 4;
    if (base >= n) return;
    const uint4_vals r = philox4x32_10(seed, offset + static_cast<uint64_t>(tid), 0);
    const uint32_t raw[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (base + i < n) {
            float p = Scalar<ProbT>::to_float(Scalar<ProbT>::load(probs + base + i));
            float bit = u32_to_unit_f32(raw[i]) < p ? 1.0f : 0.0f;
            Scalar<DstT>::store(out + base + i, Scalar<DstT>::from(bit));
        }
    }
}

template <typename T>
__global__ void dropout_fwd_kernel(const T* __restrict__ src, T* __restrict__ dst,
                                   uint8_t* __restrict__ mask, int64_t n, float p, float scale,
                                   uint64_t seed, uint64_t offset) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t base = tid * 4;
    if (base >= n) return;
    const uint4_vals r = philox4x32_10(seed, offset + static_cast<uint64_t>(tid), 0);
    const uint32_t raw[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int64_t idx = base + i;
        if (idx < n) {
            const uint8_t keep = u32_to_unit_f32(raw[i]) >= p ? 1 : 0;
            mask[idx] = keep;
            float v = Scalar<T>::to_float(Scalar<T>::load(src + idx));
            Scalar<T>::store(dst + idx, Scalar<T>::from(keep ? v * scale : 0.0f));
        }
    }
}

template <typename T>
__global__ void dropout_bwd_kernel(const T* __restrict__ grad, const uint8_t* __restrict__ mask,
                                   T* __restrict__ out, int64_t n, float scale) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const uint8_t keep = mask[idx];
    float g = Scalar<T>::to_float(Scalar<T>::load(grad + idx));
    Scalar<T>::store(out + idx, Scalar<T>::from(keep ? g * scale : 0.0f));
}

template <typename T>
__global__ void randperm_init_kernel(uint32_t* __restrict__ keys, T* __restrict__ vals,
                                     int64_t n, uint64_t seed, uint64_t offset) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t base = tid * 4;
    if (base >= n) return;
    const uint4_vals r = philox4x32_10(seed, offset + static_cast<uint64_t>(tid), 0);
    const uint32_t raw[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int64_t idx = base + i;
        if (idx < n) {
            keys[idx] = raw[i];
            vals[idx] = static_cast<T>(idx);
        }
    }
}

inline int grid_for(int64_t items, int block = 256) {
    return static_cast<int>((items + block - 1) / block);
}

} // namespace

extern "C" {

int tp_musa_uniform(void* dst, int dtype, double from, double to, int64_t n, uint64_t seed,
                    uint64_t offset, musaStream_t s) {
    if (n <= 0) return 0;
    constexpr int kBlock = 256;
    switch (dtype) {
        case F32:
            uniform_kernel<float><<<grid_for((n + 3) / 4, kBlock), kBlock, 0, s>>>(
                static_cast<float*>(dst), n, from, to, seed, offset);
            break;
        case F16:
            uniform_kernel<__half><<<grid_for((n + 3) / 4, kBlock), kBlock, 0, s>>>(
                static_cast<__half*>(dst), n, from, to, seed, offset);
            break;
        case BF16:
            uniform_kernel<__mt_bfloat16><<<grid_for((n + 3) / 4, kBlock), kBlock, 0, s>>>(
                static_cast<__mt_bfloat16*>(dst), n, from, to, seed, offset);
            break;
        case F64:
            uniform_f64_kernel<<<grid_for((n + 1) / 2, kBlock), kBlock, 0, s>>>(
                static_cast<double*>(dst), n, from, to, seed, offset);
            break;
        default:
            return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_normal(void* dst, int dtype, double mean, double std, int64_t n, uint64_t seed,
                   uint64_t offset, musaStream_t s) {
    if (n <= 0) return 0;
    constexpr int kBlock = 256;
    switch (dtype) {
        case F32:
            normal_kernel<float><<<grid_for((n + 3) / 4, kBlock), kBlock, 0, s>>>(
                static_cast<float*>(dst), n, mean, std, seed, offset);
            break;
        case F16:
            normal_kernel<__half><<<grid_for((n + 3) / 4, kBlock), kBlock, 0, s>>>(
                static_cast<__half*>(dst), n, mean, std, seed, offset);
            break;
        case BF16:
            normal_kernel<__mt_bfloat16><<<grid_for((n + 3) / 4, kBlock), kBlock, 0, s>>>(
                static_cast<__mt_bfloat16*>(dst), n, mean, std, seed, offset);
            break;
        case F64:
            normal_f64_kernel<<<grid_for((n + 1) / 2, kBlock), kBlock, 0, s>>>(
                static_cast<double*>(dst), n, mean, std, seed, offset);
            break;
        default:
            return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_randint(void* dst, int dtype, int64_t low, int64_t high, int64_t n, uint64_t seed,
                    uint64_t offset, musaStream_t s) {
    if (n <= 0) return 0;
    if (high <= low) return -1;
    const uint64_t range = static_cast<uint64_t>(high - low);
    constexpr int kBlock = 256;
    const int blocks = grid_for((n + 1) / 2, kBlock);
    switch (dtype) {
        case I64:
            randint_kernel<int64_t><<<blocks, kBlock, 0, s>>>(
                static_cast<int64_t*>(dst), n, low, range, seed, offset);
            break;
        case I32:
            randint_kernel<int32_t><<<blocks, kBlock, 0, s>>>(
                static_cast<int32_t*>(dst), n, low, range, seed, offset);
            break;
        case I16:
            randint_kernel<int16_t><<<blocks, kBlock, 0, s>>>(
                static_cast<int16_t*>(dst), n, low, range, seed, offset);
            break;
        case I8:
            randint_kernel<int8_t><<<blocks, kBlock, 0, s>>>(
                static_cast<int8_t*>(dst), n, low, range, seed, offset);
            break;
        case U8:
            randint_kernel<uint8_t><<<blocks, kBlock, 0, s>>>(
                static_cast<uint8_t*>(dst), n, low, range, seed, offset);
            break;
        case F32:
            randint_kernel<float><<<blocks, kBlock, 0, s>>>(
                static_cast<float*>(dst), n, low, range, seed, offset);
            break;
        case F64:
            randint_kernel<double><<<blocks, kBlock, 0, s>>>(
                static_cast<double*>(dst), n, low, range, seed, offset);
            break;
        default:
            return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_bernoulli_p(void* dst, int dtype, double p, int64_t n, uint64_t seed,
                        uint64_t offset, musaStream_t s) {
    if (n <= 0) return 0;
    constexpr int kBlock = 256;
    const int blocks = grid_for((n + 3) / 4, kBlock);
    const float pf = static_cast<float>(p);
    switch (dtype) {
        case F32:
            bernoulli_p_kernel<float><<<blocks, kBlock, 0, s>>>(
                static_cast<float*>(dst), n, pf, seed, offset);
            break;
        case F16:
            bernoulli_p_kernel<__half><<<blocks, kBlock, 0, s>>>(
                static_cast<__half*>(dst), n, pf, seed, offset);
            break;
        case BF16:
            bernoulli_p_kernel<__mt_bfloat16><<<blocks, kBlock, 0, s>>>(
                static_cast<__mt_bfloat16*>(dst), n, pf, seed, offset);
            break;
        case F64:
            bernoulli_p_kernel<double><<<blocks, kBlock, 0, s>>>(
                static_cast<double*>(dst), n, pf, seed, offset);
            break;
        case BOOL:
            bernoulli_p_kernel<bool><<<blocks, kBlock, 0, s>>>(
                static_cast<bool*>(dst), n, pf, seed, offset);
            break;
        case U8:
            bernoulli_p_kernel<uint8_t><<<blocks, kBlock, 0, s>>>(
                static_cast<uint8_t*>(dst), n, pf, seed, offset);
            break;
        case I64:
            bernoulli_p_kernel<int64_t><<<blocks, kBlock, 0, s>>>(
                static_cast<int64_t*>(dst), n, pf, seed, offset);
            break;
        default:
            return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_bernoulli_tensor(void* dst, const void* probs, int dtype, int probs_dtype,
                             int64_t n, uint64_t seed, uint64_t offset, musaStream_t s) {
    if (n <= 0) return 0;
    constexpr int kBlock = 256;
    const int blocks = grid_for((n + 3) / 4, kBlock);
    auto dispatch_prob = [&](auto dst_tag) -> int {
        using DstT = decltype(dst_tag);
        switch (probs_dtype) {
            case F32:
                bernoulli_tensor_kernel<DstT, float><<<blocks, kBlock, 0, s>>>(
                    static_cast<DstT*>(dst), static_cast<const float*>(probs), n, seed, offset);
                return 0;
            case F16:
                bernoulli_tensor_kernel<DstT, __half><<<blocks, kBlock, 0, s>>>(
                    static_cast<DstT*>(dst), static_cast<const __half*>(probs), n, seed, offset);
                return 0;
            case BF16:
                bernoulli_tensor_kernel<DstT, __mt_bfloat16><<<blocks, kBlock, 0, s>>>(
                    static_cast<DstT*>(dst), static_cast<const __mt_bfloat16*>(probs), n, seed,
                    offset);
                return 0;
            case F64:
                bernoulli_tensor_kernel<DstT, double><<<blocks, kBlock, 0, s>>>(
                    static_cast<DstT*>(dst), static_cast<const double*>(probs), n, seed, offset);
                return 0;
            default:
                return -1;
        }
    };
    int rc = -1;
    switch (dtype) {
        case F32: rc = dispatch_prob(float{}); break;
        case F16: rc = dispatch_prob(__half{}); break;
        case BF16: rc = dispatch_prob(__mt_bfloat16{}); break;
        case F64: rc = dispatch_prob(double{}); break;
        case BOOL: rc = dispatch_prob(bool{}); break;
        case U8: rc = dispatch_prob(uint8_t{}); break;
        case I64: rc = dispatch_prob(int64_t{}); break;
        default: return -1;
    }
    if (rc != 0) return rc;
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_dropout_fwd(const void* src, void* dst, void* mask, int dtype, double p, int64_t n,
                        uint64_t seed, uint64_t offset, musaStream_t s) {
    if (n <= 0) return 0;
    constexpr int kBlock = 256;
    const int blocks = grid_for((n + 3) / 4, kBlock);
    const float pf = static_cast<float>(p);
    const float scale = pf < 1.0f ? 1.0f / (1.0f - pf) : 0.0f;
    switch (dtype) {
        case F32:
            dropout_fwd_kernel<float><<<blocks, kBlock, 0, s>>>(
                static_cast<const float*>(src), static_cast<float*>(dst),
                static_cast<uint8_t*>(mask), n, pf, scale, seed, offset);
            break;
        case F16:
            dropout_fwd_kernel<__half><<<blocks, kBlock, 0, s>>>(
                static_cast<const __half*>(src), static_cast<__half*>(dst),
                static_cast<uint8_t*>(mask), n, pf, scale, seed, offset);
            break;
        case BF16:
            dropout_fwd_kernel<__mt_bfloat16><<<blocks, kBlock, 0, s>>>(
                static_cast<const __mt_bfloat16*>(src), static_cast<__mt_bfloat16*>(dst),
                static_cast<uint8_t*>(mask), n, pf, scale, seed, offset);
            break;
        case F64:
            dropout_fwd_kernel<double><<<blocks, kBlock, 0, s>>>(
                static_cast<const double*>(src), static_cast<double*>(dst),
                static_cast<uint8_t*>(mask), n, pf, scale, seed, offset);
            break;
        default:
            return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_dropout_bwd(const void* grad, const void* mask, void* out, int dtype, double scale,
                        int64_t n, musaStream_t s) {
    if (n <= 0) return 0;
    constexpr int kBlock = 256;
    const int blocks = grid_for(n, kBlock);
    const float sf = static_cast<float>(scale);
    switch (dtype) {
        case F32:
            dropout_bwd_kernel<float><<<blocks, kBlock, 0, s>>>(
                static_cast<const float*>(grad), static_cast<const uint8_t*>(mask),
                static_cast<float*>(out), n, sf);
            break;
        case F16:
            dropout_bwd_kernel<__half><<<blocks, kBlock, 0, s>>>(
                static_cast<const __half*>(grad), static_cast<const uint8_t*>(mask),
                static_cast<__half*>(out), n, sf);
            break;
        case BF16:
            dropout_bwd_kernel<__mt_bfloat16><<<blocks, kBlock, 0, s>>>(
                static_cast<const __mt_bfloat16*>(grad), static_cast<const uint8_t*>(mask),
                static_cast<__mt_bfloat16*>(out), n, sf);
            break;
        case F64:
            dropout_bwd_kernel<double><<<blocks, kBlock, 0, s>>>(
                static_cast<const double*>(grad), static_cast<const uint8_t*>(mask),
                static_cast<double*>(out), n, sf);
            break;
        default:
            return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_randperm(void* dst, int dtype, int64_t n, uint64_t seed, uint64_t offset,
                     void* scratch, size_t* scratch_bytes, musaStream_t s) {
    if (n <= 0) {
        if (scratch_bytes) *scratch_bytes = 0;
        return 0;
    }
    size_t sort_temp = 0;
    auto query_sort = [&]() -> musaError_t {
        switch (dtype) {
            case I64:
                return cub::DeviceRadixSort::SortPairs(
                    nullptr, sort_temp, static_cast<uint32_t*>(nullptr),
                    static_cast<uint32_t*>(nullptr), static_cast<int64_t*>(nullptr),
                    static_cast<int64_t*>(nullptr), static_cast<int>(n), 0, 32, s);
            case I32:
                return cub::DeviceRadixSort::SortPairs(
                    nullptr, sort_temp, static_cast<uint32_t*>(nullptr),
                    static_cast<uint32_t*>(nullptr), static_cast<int32_t*>(nullptr),
                    static_cast<int32_t*>(nullptr), static_cast<int>(n), 0, 32, s);
            default:
                return musaErrorInvalidValue;
        }
    };
    if (query_sort() != musaSuccess) return -1;
    const size_t align = 256;
    auto aligned = [&](size_t v) { return (v + align - 1) & ~(align - 1); };
    const size_t keys_bytes = aligned(static_cast<size_t>(n) * sizeof(uint32_t));
    const size_t vals_bytes =
        aligned(static_cast<size_t>(n) * (dtype == I64 ? sizeof(int64_t) : sizeof(int32_t)));
    const size_t total = keys_bytes * 2 + vals_bytes + aligned(sort_temp);
    if (scratch == nullptr) {
        *scratch_bytes = total;
        return 0;
    }
    char* base = static_cast<char*>(scratch);
    auto* keys_in = reinterpret_cast<uint32_t*>(base);
    auto* keys_out = reinterpret_cast<uint32_t*>(base + keys_bytes);
    void* vals_in = base + keys_bytes * 2;
    void* temp = base + keys_bytes * 2 + vals_bytes;
    constexpr int kBlock = 256;
    const int blocks = grid_for((n + 3) / 4, kBlock);
    musaError_t st = musaSuccess;
    if (dtype == I64) {
        randperm_init_kernel<int64_t><<<blocks, kBlock, 0, s>>>(
            keys_in, static_cast<int64_t*>(vals_in), n, seed, offset);
        st = cub::DeviceRadixSort::SortPairs(
            temp, sort_temp, keys_in, keys_out, static_cast<int64_t*>(vals_in),
            static_cast<int64_t*>(dst), static_cast<int>(n), 0, 32, s);
    } else if (dtype == I32) {
        randperm_init_kernel<int32_t><<<blocks, kBlock, 0, s>>>(
            keys_in, static_cast<int32_t*>(vals_in), n, seed, offset);
        st = cub::DeviceRadixSort::SortPairs(
            temp, sort_temp, keys_in, keys_out, static_cast<int32_t*>(vals_in),
            static_cast<int32_t*>(dst), static_cast<int>(n), 0, 32, s);
    } else {
        return -1;
    }
    return st == musaSuccess && musaGetLastError() == musaSuccess ? 0 : -1;
}

} // extern "C"
