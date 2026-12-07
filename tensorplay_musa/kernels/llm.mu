// Fused LLM device kernels: RMSNorm (forward + backward) and Rotary Position
// Embedding (RoPE).

#include <cmath>
#include <cstdint>

#include "device.h"

namespace {

using namespace tpm;

constexpr int kBlock = 256;

__device__ __forceinline__ float block_sum(float v) {
    __shared__ float sdata[kBlock];
    sdata[threadIdx.x] = v;
    __syncthreads();
    for (int stride = kBlock / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        __syncthreads();
    }
    return sdata[0];
}

// ---------------------------------------------------------------------------
// Fused RMSNorm Forward: one block per row, single shared reduction
// ---------------------------------------------------------------------------

template <typename T>
__global__ void rms_norm_fwd_kernel(const T* __restrict__ x, const T* __restrict__ w,
                                    T* __restrict__ y, float* __restrict__ rstd, int64_t rows,
                                    int64_t cols, float eps) {
    const int64_t row = blockIdx.x;
    if (row >= rows) return;
    const T* xr = x + row * cols;
    T* yr = y + row * cols;

    float sq = 0.0f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = Scalar<T>::to_float(Scalar<T>::load(xr + c));
        sq += v * v;
    }
    const float inv_rms = rsqrtf(block_sum(sq) / static_cast<float>(cols) + eps);
    if (threadIdx.x == 0 && rstd != nullptr) {
        rstd[row] = inv_rms;
    }
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = Scalar<T>::to_float(Scalar<T>::load(xr + c)) * inv_rms;
        if (w != nullptr) v *= Scalar<T>::to_float(Scalar<T>::load(w + c));
        Scalar<T>::store(yr + c, Scalar<T>::from(v));
    }
}

// ---------------------------------------------------------------------------
// Fused RMSNorm Backward: dx per row + float32 atomic accumulation for dw
// ---------------------------------------------------------------------------

template <typename T>
__global__ void rms_norm_bwd_kernel(const T* __restrict__ dy, const T* __restrict__ x,
                                    const T* __restrict__ w, const float* __restrict__ rstd,
                                    T* __restrict__ dx, float* __restrict__ dw_f32, int64_t rows,
                                    int64_t cols, int need_dx, int need_dw) {
    const int64_t row = blockIdx.x;
    if (row >= rows) return;
    const T* dyr = dy + row * cols;
    const T* xr = x + row * cols;
    const float inv = rstd[row];

    float dot = 0.0f;
    if (need_dx) {
        for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
            float g = Scalar<T>::to_float(Scalar<T>::load(dyr + c));
            if (w != nullptr) g *= Scalar<T>::to_float(Scalar<T>::load(w + c));
            float xv = Scalar<T>::to_float(Scalar<T>::load(xr + c));
            dot += g * xv;
        }
        dot = block_sum(dot);
    }
    const float coeff = (dot * inv * inv) / static_cast<float>(cols);

    T* dxr = need_dx ? (dx + row * cols) : nullptr;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float g_raw = Scalar<T>::to_float(Scalar<T>::load(dyr + c));
        float xv = Scalar<T>::to_float(Scalar<T>::load(xr + c));
        if (need_dx) {
            float g = w != nullptr ? g_raw * Scalar<T>::to_float(Scalar<T>::load(w + c)) : g_raw;
            float res = inv * (g - xv * coeff);
            Scalar<T>::store(dxr + c, Scalar<T>::from(res));
        }
        if (need_dw && dw_f32 != nullptr) {
            atomicAdd(&dw_f32[c], g_raw * xv * inv);
        }
    }
}

// ---------------------------------------------------------------------------
// Fused RoPE (interleaved pair convention matching TensorPlay CPU kernel)
// ---------------------------------------------------------------------------

template <typename T, typename C>
__global__ void rope_kernel(const T* __restrict__ input, const C* __restrict__ cos_t,
                            const C* __restrict__ sin_t, T* __restrict__ output, int64_t pairs,
                            int64_t tokens, int64_t half_dim, int64_t table_rows,
                            int64_t position_offset) {
    const int64_t pair = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pair >= pairs) return;
    const int64_t row = pair / half_dim;
    const int64_t j = pair - row * half_dim;
    const int64_t token = row % tokens;
    const int64_t trow = (table_rows == 1) ? 0 : (position_offset + token);
    const int64_t ioff = row * (2 * half_dim) + 2 * j;
    const int64_t toff = trow * half_dim + j;

    const float x0 = Scalar<T>::to_float(Scalar<T>::load(input + ioff));
    const float x1 = Scalar<T>::to_float(Scalar<T>::load(input + ioff + 1));
    const float c = Scalar<C>::to_float(Scalar<C>::load(cos_t + toff));
    const float s = Scalar<C>::to_float(Scalar<C>::load(sin_t + toff));
    Scalar<T>::store(output + ioff, Scalar<T>::from(x0 * c - x1 * s));
    Scalar<T>::store(output + ioff + 1, Scalar<T>::from(x0 * s + x1 * c));
}

// ---------------------------------------------------------------------------
// Fused SwiGLU: silu(gate) * up and silu_and_mul(input)
// ---------------------------------------------------------------------------

template <typename T>
__global__ void silu_mul_kernel(const T* __restrict__ gate, const T* __restrict__ up,
                                T* __restrict__ out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = Scalar<T>::to_float(Scalar<T>::load(gate + i));
    const float u = Scalar<T>::to_float(Scalar<T>::load(up + i));
    const float sg = g / (1.0f + expf(-g));
    Scalar<T>::store(out + i, Scalar<T>::from(sg * u));
}

template <typename T>
__global__ void silu_and_mul_kernel(const T* __restrict__ input, T* __restrict__ out,
                                    int64_t rows, int64_t d) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = rows * d;
    if (idx >= total) return;
    const int64_t row = idx / d;
    const int64_t col = idx - row * d;
    const T* base = input + row * (2 * d);
    const float g = Scalar<T>::to_float(Scalar<T>::load(base + col));
    const float u = Scalar<T>::to_float(Scalar<T>::load(base + d + col));
    const float sg = g / (1.0f + expf(-g));
    Scalar<T>::store(out + idx, Scalar<T>::from(sg * u));
}

} // namespace

extern "C" {

int tp_musa_rms_norm_fwd(const void* x, const void* w, void* y, float* rstd, int dtype,
                         int64_t rows, int64_t cols, float eps, musaStream_t s) {
    if (rows <= 0 || cols <= 0) return 0;
    const int grid = static_cast<int>(rows);
    switch (dtype) {
        case F32:
            rms_norm_fwd_kernel<float><<<grid, kBlock, 0, s>>>(
                static_cast<const float*>(x), static_cast<const float*>(w),
                static_cast<float*>(y), rstd, rows, cols, eps);
            break;
        case F16:
            rms_norm_fwd_kernel<__half><<<grid, kBlock, 0, s>>>(
                static_cast<const __half*>(x), static_cast<const __half*>(w),
                static_cast<__half*>(y), rstd, rows, cols, eps);
            break;
        case BF16:
            rms_norm_fwd_kernel<__mt_bfloat16><<<grid, kBlock, 0, s>>>(
                static_cast<const __mt_bfloat16*>(x), static_cast<const __mt_bfloat16*>(w),
                static_cast<__mt_bfloat16*>(y), rstd, rows, cols, eps);
            break;
        case F64:
            rms_norm_fwd_kernel<double><<<grid, kBlock, 0, s>>>(
                static_cast<const double*>(x), static_cast<const double*>(w),
                static_cast<double*>(y), rstd, rows, cols, eps);
            break;
        default:
            return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_rms_norm_bwd(const void* dy, const void* x, const void* w, const float* rstd, void* dx,
                         float* dw_f32, int dtype, int64_t rows, int64_t cols, int need_dx,
                         int need_dw, musaStream_t s) {
    if (rows <= 0 || cols <= 0) return 0;
    const int grid = static_cast<int>(rows);
    switch (dtype) {
        case F32:
            rms_norm_bwd_kernel<float><<<grid, kBlock, 0, s>>>(
                static_cast<const float*>(dy), static_cast<const float*>(x),
                static_cast<const float*>(w), rstd, static_cast<float*>(dx), dw_f32, rows, cols,
                need_dx, need_dw);
            break;
        case F16:
            rms_norm_bwd_kernel<__half><<<grid, kBlock, 0, s>>>(
                static_cast<const __half*>(dy), static_cast<const __half*>(x),
                static_cast<const __half*>(w), rstd, static_cast<__half*>(dx), dw_f32, rows, cols,
                need_dx, need_dw);
            break;
        case BF16:
            rms_norm_bwd_kernel<__mt_bfloat16><<<grid, kBlock, 0, s>>>(
                static_cast<const __mt_bfloat16*>(dy), static_cast<const __mt_bfloat16*>(x),
                static_cast<const __mt_bfloat16*>(w), rstd, static_cast<__mt_bfloat16*>(dx),
                dw_f32, rows, cols, need_dx, need_dw);
            break;
        case F64:
            rms_norm_bwd_kernel<double><<<grid, kBlock, 0, s>>>(
                static_cast<const double*>(dy), static_cast<const double*>(x),
                static_cast<const double*>(w), rstd, static_cast<double*>(dx), dw_f32, rows, cols,
                need_dx, need_dw);
            break;
        default:
            return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_rope(const void* input, const void* cos_t, const void* sin_t, void* output,
                 int dtype, int table_dtype, int64_t pairs, int64_t tokens, int64_t half_dim,
                 int64_t table_rows, int64_t position_offset, musaStream_t s) {
    if (pairs <= 0) return 0;
    const int blocks = static_cast<int>((pairs + kBlock - 1) / kBlock);
    auto dispatch_c = [&](auto tag) -> int {
        using T = decltype(tag);
        switch (table_dtype) {
            case F32:
                rope_kernel<T, float><<<blocks, kBlock, 0, s>>>(
                    static_cast<const T*>(input), static_cast<const float*>(cos_t),
                    static_cast<const float*>(sin_t), static_cast<T*>(output), pairs, tokens,
                    half_dim, table_rows, position_offset);
                return 0;
            case F16:
                rope_kernel<T, __half><<<blocks, kBlock, 0, s>>>(
                    static_cast<const T*>(input), static_cast<const __half*>(cos_t),
                    static_cast<const __half*>(sin_t), static_cast<T*>(output), pairs, tokens,
                    half_dim, table_rows, position_offset);
                return 0;
            case BF16:
                rope_kernel<T, __mt_bfloat16><<<blocks, kBlock, 0, s>>>(
                    static_cast<const T*>(input), static_cast<const __mt_bfloat16*>(cos_t),
                    static_cast<const __mt_bfloat16*>(sin_t), static_cast<T*>(output), pairs,
                    tokens, half_dim, table_rows, position_offset);
                return 0;
            case F64:
                rope_kernel<T, double><<<blocks, kBlock, 0, s>>>(
                    static_cast<const T*>(input), static_cast<const double*>(cos_t),
                    static_cast<const double*>(sin_t), static_cast<T*>(output), pairs, tokens,
                    half_dim, table_rows, position_offset);
                return 0;
            default:
                return -1;
        }
    };
    int rc = -1;
    switch (dtype) {
        case F32: rc = dispatch_c(float{}); break;
        case F16: rc = dispatch_c(__half{}); break;
        case BF16: rc = dispatch_c(__mt_bfloat16{}); break;
        case F64: rc = dispatch_c(double{}); break;
        default: return -1;
    }
    return rc == 0 && musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_silu_mul(const void* gate, const void* up, void* out, int dtype, int64_t n,
                     musaStream_t s) {
    if (n <= 0) return 0;
    const int blocks = static_cast<int>((n + kBlock - 1) / kBlock);
    switch (dtype) {
        case F32:
            silu_mul_kernel<float><<<blocks, kBlock, 0, s>>>(
                static_cast<const float*>(gate), static_cast<const float*>(up),
                static_cast<float*>(out), n);
            break;
        case F16:
            silu_mul_kernel<__half><<<blocks, kBlock, 0, s>>>(
                static_cast<const __half*>(gate), static_cast<const __half*>(up),
                static_cast<__half*>(out), n);
            break;
        case BF16:
            silu_mul_kernel<__mt_bfloat16><<<blocks, kBlock, 0, s>>>(
                static_cast<const __mt_bfloat16*>(gate), static_cast<const __mt_bfloat16*>(up),
                static_cast<__mt_bfloat16*>(out), n);
            break;
        case F64:
            silu_mul_kernel<double><<<blocks, kBlock, 0, s>>>(
                static_cast<const double*>(gate), static_cast<const double*>(up),
                static_cast<double*>(out), n);
            break;
        default:
            return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_silu_and_mul(const void* input, void* out, int dtype, int64_t rows, int64_t d,
                         musaStream_t s) {
    const int64_t total = rows * d;
    if (total <= 0) return 0;
    const int blocks = static_cast<int>((total + kBlock - 1) / kBlock);
    switch (dtype) {
        case F32:
            silu_and_mul_kernel<float><<<blocks, kBlock, 0, s>>>(
                static_cast<const float*>(input), static_cast<float*>(out), rows, d);
            break;
        case F16:
            silu_and_mul_kernel<__half><<<blocks, kBlock, 0, s>>>(
                static_cast<const __half*>(input), static_cast<__half*>(out), rows, d);
            break;
        case BF16:
            silu_and_mul_kernel<__mt_bfloat16><<<blocks, kBlock, 0, s>>>(
                static_cast<const __mt_bfloat16*>(input), static_cast<__mt_bfloat16*>(out), rows,
                d);
            break;
        case F64:
            silu_and_mul_kernel<double><<<blocks, kBlock, 0, s>>>(
                static_cast<const double*>(input), static_cast<double*>(out), rows, d);
            break;
        default:
            return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

} // extern "C"
