// Reductions and softmax.

#include "device.h"

namespace tpm {

constexpr int kBlock = 256;

template <typename T>
__device__ __forceinline__ float load_float(const void* p, int64_t i) {
    return Scalar<T>::to_float(Scalar<T>::load(static_cast<const char*>(p) + i * sizeof(T)));
}

template <typename T>
__device__ __forceinline__ void store_float(void* p, int64_t i, float v) {
    Scalar<T>::store(static_cast<char*>(p) + i * sizeof(T), Scalar<T>::from(v));
}

__device__ __forceinline__ float reduce_init(int op) {
    if (op == RED_MAX) return -INFINITY;
    if (op == RED_MIN) return INFINITY;
    if (op == RED_PROD) return 1.0f;
    return 0.0f;
}

__device__ __forceinline__ float reduce_step(int op, float a, float b) {
    return reduce_apply(op, a, b);
}

template <int BLOCK>
__device__ __forceinline__ float block_reduce(float value, int op) {
    __shared__ float shared[BLOCK];
    const int tid = threadIdx.x;
    shared[tid] = value;
    __syncthreads();
    for (int offset = BLOCK / 2; offset > 0; offset >>= 1) {
        if (tid < offset) shared[tid] = reduce_step(op, shared[tid], shared[tid + offset]);
        __syncthreads();
    }
    return shared[0];
}

template <typename T>
__global__ void reduce_rows_kernel(const void* src, void* dst, int64_t outer, int64_t reduce,
                                   int64_t inner, int op) {
    const int64_t rows = outer * inner;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t o = row / inner;
        const int64_t i = row - o * inner;
        const int64_t base = o * reduce * inner + i;
        float value = reduce_init(op);
        for (int64_t k = threadIdx.x; k < reduce; k += blockDim.x) {
            value = reduce_step(op, value, load_float<T>(src, base + k * inner));
        }
        value = block_reduce<kBlock>(value, op);
        if (threadIdx.x == 0) {
            if (op == RED_MEAN) value = value / static_cast<float>(reduce);
            store_float<T>(dst, row, value);
        }
    }
}

// Mean and the inverse standard deviation of one packed row.  The mean is
// computed first and subtracted before squaring, so a row whose values sit far
// from zero does not lose its variance to cancellation.  The optional third
// output carries the biased variance.
template <typename T>
__global__ void row_stats_kernel(const void* src, void* mean, void* invstd, void* var,
                                 int64_t rows, int64_t count, float eps) {
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t base = row * count;
        float sum = 0.0f;
        for (int64_t i = threadIdx.x; i < count; i += blockDim.x) {
            sum += load_float<T>(src, base + i);
        }
        const float m = block_reduce<kBlock>(sum, RED_SUM) / static_cast<float>(count);
        float sq = 0.0f;
        for (int64_t i = threadIdx.x; i < count; i += blockDim.x) {
            const float d = load_float<T>(src, base + i) - m;
            sq += d * d;
        }
        const float v = block_reduce<kBlock>(sq, RED_SUM) / static_cast<float>(count);
        if (threadIdx.x == 0) {
            static_cast<float*>(mean)[row] = m;
            static_cast<float*>(invstd)[row] = rsqrtf(v + eps);
            if (var != nullptr) static_cast<float*>(var)[row] = v;
        }
    }
}

// Per-channel mean, inverse standard deviation and (optionally) variance of a
// batch laid out (n, c, s).  One block owns one channel and walks every batch
// position, so the reads stay coalesced along the spatial axis.  The mean is
// removed before squaring, as in the packed row form.
template <typename T>
__global__ void channel_stats_kernel(const void* src, void* mean, void* invstd, void* var,
                                     int64_t n, int64_t c, int64_t s, float eps) {
    const int64_t total = n * s;
    for (int64_t ch = blockIdx.x; ch < c; ch += gridDim.x) {
        float sum = 0.0f;
        for (int64_t ni = 0; ni < n; ++ni) {
            const int64_t base = (ni * c + ch) * s;
            for (int64_t si = threadIdx.x; si < s; si += blockDim.x) {
                sum += load_float<T>(src, base + si);
            }
        }
        const float m = block_reduce<kBlock>(sum, RED_SUM) / static_cast<float>(total);
        float sq = 0.0f;
        for (int64_t ni = 0; ni < n; ++ni) {
            const int64_t base = (ni * c + ch) * s;
            for (int64_t si = threadIdx.x; si < s; si += blockDim.x) {
                const float d = load_float<T>(src, base + si) - m;
                sq += d * d;
            }
        }
        const float v = block_reduce<kBlock>(sq, RED_SUM) / static_cast<float>(total);
        if (threadIdx.x == 0) {
            static_cast<float*>(mean)[ch] = m;
            static_cast<float*>(invstd)[ch] = rsqrtf(v + eps);
            if (var != nullptr) static_cast<float*>(var)[ch] = v;
        }
    }
}

// Per-channel sums of the output gradient and of the gradient weighted by the
// centered input, in one pass over the batch.
template <typename T>
__global__ void channel_sums_kernel(const void* dy, const void* x, const float* mean,
                                    void* sum_dy, void* sum_dyx, int64_t n, int64_t c,
                                    int64_t s) {
    for (int64_t ch = blockIdx.x; ch < c; ch += gridDim.x) {
        const float m = mean[ch];
        float a = 0.0f;
        float b = 0.0f;
        for (int64_t ni = 0; ni < n; ++ni) {
            const int64_t base = (ni * c + ch) * s;
            for (int64_t si = threadIdx.x; si < s; si += blockDim.x) {
                const float d = load_float<T>(dy, base + si);
                a += d;
                b += d * (load_float<T>(x, base + si) - m);
            }
        }
        a = block_reduce<kBlock>(a, RED_SUM);
        b = block_reduce<kBlock>(b, RED_SUM);
        if (threadIdx.x == 0) {
            static_cast<float*>(sum_dy)[ch] = a;
            static_cast<float*>(sum_dyx)[ch] = b;
        }
    }
}

template <typename T>
__global__ void reduce_partial_kernel(const void* src, float* partial, int64_t n, int op) {
    float value = reduce_init(op);
    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += step) {
        value = reduce_step(op, value, load_float<T>(src, i));
    }
    value = block_reduce<kBlock>(value, op);
    if (threadIdx.x == 0) partial[blockIdx.x] = value;
}

__global__ void reduce_finish_kernel(const float* partial, int count, void* dst, int dtype,
                                     int op, int64_t n) {
    float value = reduce_init(op);
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        value = reduce_step(op, value, partial[i]);
    }
    value = block_reduce<kBlock>(value, op);
    if (threadIdx.x == 0) {
        if (op == RED_MEAN) value = value / static_cast<float>(n);
        switch (dtype) {
            case F32: *static_cast<float*>(dst) = value; break;
            case F64: *static_cast<double*>(dst) = static_cast<double>(value); break;
            case F16: *static_cast<__half*>(dst) = __float2half_rn(value); break;
            case BF16: *static_cast<__mt_bfloat16*>(dst) = __float2bfloat16_rn(value); break;
            case I32: *static_cast<int32_t*>(dst) = static_cast<int32_t>(value); break;
            case I64: *static_cast<int64_t*>(dst) = static_cast<int64_t>(value); break;
            case I16: *static_cast<int16_t*>(dst) = static_cast<int16_t>(value); break;
            case I8: *static_cast<int8_t*>(dst) = static_cast<int8_t>(value); break;
            case U8: *static_cast<uint8_t*>(dst) = static_cast<uint8_t>(value); break;
            case BOOL: *static_cast<bool*>(dst) = value != 0; break;
            default: break;
        }
    }
}

// Softmax over the last axis; ``log`` selects log-softmax.
template <typename T>
__global__ void softmax_kernel(const void* src, void* dst, int64_t rows, int64_t cols,
                               int log_softmax) {
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t base = row * cols;
        float max_value = -INFINITY;
        for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
            const float v = load_float<T>(src, base + c);
            max_value = fmax_nan(max_value, v);
        }
        max_value = block_reduce<kBlock>(max_value, RED_MAX);
        float sum = 0;
        for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
            sum += expf(load_float<T>(src, base + c) - max_value);
        }
        sum = block_reduce<kBlock>(sum, RED_SUM);
        const float log_sum = logf(sum);
        for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
            const float shifted = load_float<T>(src, base + c) - max_value;
            const float out = log_softmax ? (shifted - log_sum) : (expf(shifted) / sum);
            store_float<T>(dst, base + c, out);
        }
    }
}

// ---------------------------------------------------------------------------
// Arbitrary-dim softmax / log_softmax and fused softmax backward
// ---------------------------------------------------------------------------

template <typename T>
__global__ void softmax_dim_kernel(const void* src, void* dst, int64_t outer, int64_t dim_sz,
                                   int64_t inner, int log_softmax) {
    const int64_t total_slices = outer * inner;
    for (int64_t slice = blockIdx.x; slice < total_slices; slice += gridDim.x) {
        const int64_t o = slice / inner;
        const int64_t i = slice - o * inner;
        const int64_t base = o * dim_sz * inner + i;
        float max_v = -INFINITY;
        for (int64_t d = threadIdx.x; d < dim_sz; d += blockDim.x) {
            max_v = fmax_nan(max_v, load_float<T>(src, base + d * inner));
        }
        max_v = block_reduce<kBlock>(max_v, RED_MAX);
        float sum = 0.0f;
        for (int64_t d = threadIdx.x; d < dim_sz; d += blockDim.x) {
            sum += expf(load_float<T>(src, base + d * inner) - max_v);
        }
        sum = block_reduce<kBlock>(sum, RED_SUM);
        const float log_sum = logf(sum);
        for (int64_t d = threadIdx.x; d < dim_sz; d += blockDim.x) {
            const float shifted = load_float<T>(src, base + d * inner) - max_v;
            const float out = log_softmax ? (shifted - log_sum) : (expf(shifted) / sum);
            store_float<T>(dst, base + d * inner, out);
        }
    }
}

template <typename T>
__global__ void softmax_bwd_kernel(const void* grad_out, const void* output, void* grad_in,
                                   int64_t outer, int64_t dim_sz, int64_t inner,
                                   int log_softmax) {
    const int64_t total_slices = outer * inner;
    for (int64_t slice = blockIdx.x; slice < total_slices; slice += gridDim.x) {
        const int64_t o = slice / inner;
        const int64_t i = slice - o * inner;
        const int64_t base = o * dim_sz * inner + i;
        float sum = 0.0f;
        for (int64_t d = threadIdx.x; d < dim_sz; d += blockDim.x) {
            const float go = load_float<T>(grad_out, base + d * inner);
            if (log_softmax) {
                sum += go;
            } else {
                sum += go * load_float<T>(output, base + d * inner);
            }
        }
        sum = block_reduce<kBlock>(sum, RED_SUM);
        for (int64_t d = threadIdx.x; d < dim_sz; d += blockDim.x) {
            const float go = load_float<T>(grad_out, base + d * inner);
            const float y = load_float<T>(output, base + d * inner);
            const float dx = log_softmax ? (go - expf(y) * sum) : (y * (go - sum));
            store_float<T>(grad_in, base + d * inner, dx);
        }
    }
}

// ---------------------------------------------------------------------------
// Exact int64_t integer & boolean reductions (sum, prod, max, min, any, all)
// ---------------------------------------------------------------------------

constexpr int RED_ANY = 5;
constexpr int RED_ALL = 6;

__device__ __forceinline__ int64_t load_any_i64(const void* p, int dtype, int64_t idx) {
    switch (dtype) {
        case I64: return static_cast<const int64_t*>(p)[idx];
        case I32: return static_cast<int64_t>(static_cast<const int32_t*>(p)[idx]);
        case I16: return static_cast<int64_t>(static_cast<const int16_t*>(p)[idx]);
        case I8: return static_cast<int64_t>(static_cast<const int8_t*>(p)[idx]);
        case U8: return static_cast<int64_t>(static_cast<const uint8_t*>(p)[idx]);
        case BOOL: return static_cast<const bool*>(p)[idx] ? 1 : 0;
        case F32: return static_cast<const float*>(p)[idx] != 0.0f ? 1 : 0;
        case F64: return static_cast<const double*>(p)[idx] != 0.0 ? 1 : 0;
        case F16: return __half2float(static_cast<const __half*>(p)[idx]) != 0.0f ? 1 : 0;
        case BF16:
            return __bfloat162float(static_cast<const __mt_bfloat16*>(p)[idx]) != 0.0f ? 1 : 0;
        default: return 0;
    }
}

__device__ __forceinline__ void store_i64(void* p, int dtype, int64_t idx, int64_t v) {
    switch (dtype) {
        case I64: static_cast<int64_t*>(p)[idx] = v; break;
        case I32: static_cast<int32_t*>(p)[idx] = static_cast<int32_t>(v); break;
        case I16: static_cast<int16_t*>(p)[idx] = static_cast<int16_t>(v); break;
        case I8: static_cast<int8_t*>(p)[idx] = static_cast<int8_t>(v); break;
        case U8: static_cast<uint8_t*>(p)[idx] = static_cast<uint8_t>(v); break;
        case BOOL: static_cast<bool*>(p)[idx] = (v != 0); break;
        default: break;
    }
}

__device__ __forceinline__ int64_t int_reduce_init(int op) {
    if (op == RED_MAX) return INT64_MIN;
    if (op == RED_MIN) return INT64_MAX;
    if (op == RED_PROD || op == RED_ALL) return 1;
    return 0;
}

__device__ __forceinline__ int64_t int_reduce_step(int op, int64_t a, int64_t b) {
    switch (op) {
        case RED_SUM: return a + b;
        case RED_PROD: return a * b;
        case RED_MAX: return a > b ? a : b;
        case RED_MIN: return a < b ? a : b;
        case RED_ANY: return (a != 0 || b != 0) ? 1 : 0;
        case RED_ALL: return (a != 0 && b != 0) ? 1 : 0;
        default: return a + b;
    }
}

__device__ __forceinline__ int64_t block_reduce_i64(int64_t val, int op) {
    __shared__ int64_t shared[kBlock];
    const int tid = threadIdx.x;
    shared[tid] = val;
    __syncthreads();
    for (int offset = kBlock / 2; offset > 0; offset >>= 1) {
        if (tid < offset) shared[tid] = int_reduce_step(op, shared[tid], shared[tid + offset]);
        __syncthreads();
    }
    return shared[0];
}

__global__ void reduce_dim_int_kernel(const void* src, void* dst, int src_dtype, int dst_dtype,
                                      int64_t outer, int64_t reduce, int64_t inner, int op) {
    const int64_t rows = outer * inner;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t o = row / inner;
        const int64_t i = row - o * inner;
        const int64_t base = o * reduce * inner + i;
        int64_t acc = int_reduce_init(op);
        for (int64_t k = threadIdx.x; k < reduce; k += blockDim.x) {
            int64_t v = load_any_i64(src, src_dtype, base + k * inner);
            if (op == RED_ANY || op == RED_ALL) v = (v != 0) ? 1 : 0;
            acc = int_reduce_step(op, acc, v);
        }
        acc = block_reduce_i64(acc, op);
        if (threadIdx.x == 0) store_i64(dst, dst_dtype, row, acc);
    }
}

__global__ void reduce_partial_int_kernel(const void* src, int64_t* partial, int src_dtype,
                                          int64_t n, int op) {
    int64_t acc = int_reduce_init(op);
    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += step) {
        int64_t v = load_any_i64(src, src_dtype, i);
        if (op == RED_ANY || op == RED_ALL) v = (v != 0) ? 1 : 0;
        acc = int_reduce_step(op, acc, v);
    }
    acc = block_reduce_i64(acc, op);
    if (threadIdx.x == 0) partial[blockIdx.x] = acc;
}

__global__ void reduce_finish_int_kernel(const int64_t* partial, int count, void* dst,
                                         int dst_dtype, int op) {
    int64_t acc = int_reduce_init(op);
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        acc = int_reduce_step(op, acc, partial[i]);
    }
    acc = block_reduce_i64(acc, op);
    if (threadIdx.x == 0) store_i64(dst, dst_dtype, 0, acc);
}

// ---------------------------------------------------------------------------
// Single-pass Fused LayerNorm Forward + Backward
// ---------------------------------------------------------------------------

// Zero-spill single-pack LayerNorm Forward: each thread holds exactly ONE
// 128-bit Pack<T, VEC> (4 registers, zero local-memory spill) for rows where
// cols/VEC <= BLOCK (e.g. cols=2048 with BLOCK=256, cols=4096 with BLOCK=512).
// Preloads weight/bias packs once per threadblock and computes exact two-pass
// mean & variance directly from registers (single DRAM read of x).
template <typename T, typename P, int BLOCK>
__global__ void layer_norm_fwd_1pack_kernel(const T* __restrict__ x, const P* __restrict__ w,
                                            const P* __restrict__ b, T* __restrict__ y,
                                            float* __restrict__ mean_out,
                                            float* __restrict__ rstd_out, int64_t rows,
                                            int64_t cols, float eps) {
    constexpr int VEC = VecWidth128<T>::value;
    const int64_t nvec = cols / VEC;
    const int tid = threadIdx.x;
    const bool active = (tid < nvec);
    const bool param_vec = (sizeof(P) == sizeof(T)) && (w == nullptr || is_aligned_16(w)) &&
                           (b == nullptr || is_aligned_16(b));
    Pack<P, VEC> pw{}, pb{};
    if (active) {
        if (w != nullptr) {
            if (param_vec) pw = reinterpret_cast<const Pack<P, VEC>*>(w)[tid];
            else {
                const int64_t c0 = static_cast<int64_t>(tid) * VEC;
#pragma unroll
                for (int k = 0; k < VEC; ++k) pw.v[k] = w[c0 + k];
            }
        }
        if (b != nullptr) {
            if (param_vec) pb = reinterpret_cast<const Pack<P, VEC>*>(b)[tid];
            else {
                const int64_t c0 = static_cast<int64_t>(tid) * VEC;
#pragma unroll
                for (int k = 0; k < VEC; ++k) pb.v[k] = b[c0 + k];
            }
        }
    }

    const float inv_cols = 1.0f / static_cast<float>(cols);
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const auto* __restrict__ xp = reinterpret_cast<const Pack<T, VEC>*>(x + row * cols);
        auto* __restrict__ yp = reinterpret_cast<Pack<T, VEC>*>(y + row * cols);
        Pack<T, VEC> px{};
        float sum = 0.0f;
        if (active) {
            px = xp[tid];
#pragma unroll
            for (int k = 0; k < VEC; ++k) sum += Scalar<T>::to_float(px.v[k]);
        }
        const float m = block_sum_f32<BLOCK>(sum) * inv_cols;
        float sq = 0.0f;
        if (active) {
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                const float d = Scalar<T>::to_float(px.v[k]) - m;
                sq += d * d;
            }
        }
        const float inv = rsqrtf(block_sum_f32<BLOCK>(sq) * inv_cols + eps);
        if (tid == 0) {
            if (mean_out != nullptr) mean_out[row] = m;
            if (rstd_out != nullptr) rstd_out[row] = inv;
        }
        if (active) {
            Pack<T, VEC> po;
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                float val = (Scalar<T>::to_float(px.v[k]) - m) * inv;
                if (w != nullptr) val *= Scalar<P>::to_float(pw.v[k]);
                if (b != nullptr) val += Scalar<P>::to_float(pb.v[k]);
                po.v[k] = Scalar<T>::from(val);
            }
            yp[tid] = po;
        }
    }
}

template <typename T, typename P>
__global__ void layer_norm_fwd_kernel(const T* __restrict__ x, const P* __restrict__ w,
                                      const P* __restrict__ b, T* __restrict__ y,
                                      float* __restrict__ mean_out, float* __restrict__ rstd_out,
                                      int64_t rows, int64_t cols, float eps) {
    constexpr int VEC = VecWidth128<T>::value;
    constexpr int kMaxPacks = 4; // up to 8192 cols for BF16/FP16, 4096 for FP32
    const bool vec_ok = (VEC > 1) && ((cols % VEC) == 0) && is_aligned_16(x) && is_aligned_16(y);
    const bool param_vec_ok = vec_ok && (sizeof(P) == sizeof(T)) &&
                              (w == nullptr || is_aligned_16(w)) &&
                              (b == nullptr || is_aligned_16(b));

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const T* __restrict__ xr = x + row * cols;
        T* __restrict__ yr = y + row * cols;

        if constexpr (VEC > 1) {
            if (vec_ok) {
                const int64_t nvec = cols / VEC;
                const auto* __restrict__ xp = reinterpret_cast<const Pack<T, VEC>*>(xr);
                auto* __restrict__ yp = reinterpret_cast<Pack<T, VEC>*>(yr);

                if (nvec <= kBlock * kMaxPacks) {
                    // Single DRAM read of x: cache entire row in thread registers,
                    // then run numerically exact two-pass mean & variance from registers!
                    float reg[kMaxPacks * VEC];
                    float sum = 0.0f;
                    int count = 0;
#pragma unroll
                    for (int p = 0; p < kMaxPacks; ++p) {
                        const int64_t v = static_cast<int64_t>(threadIdx.x) + p * kBlock;
                        if (v < nvec) {
                            const Pack<T, VEC> px = xp[v];
#pragma unroll
                            for (int k = 0; k < VEC; ++k) {
                                const float val = Scalar<T>::to_float(px.v[k]);
                                reg[p * VEC + k] = val;
                                sum += val;
                            }
                            ++count;
                        }
                    }
                    const float m = block_sum_f32<kBlock>(sum) / static_cast<float>(cols);
                    float sq = 0.0f;
#pragma unroll
                    for (int p = 0; p < kMaxPacks; ++p) {
                        if (p < count) {
#pragma unroll
                            for (int k = 0; k < VEC; ++k) {
                                const float d = reg[p * VEC + k] - m;
                                reg[p * VEC + k] = d;
                                sq += d * d;
                            }
                        }
                    }
                    const float inv =
                        rsqrtf(block_sum_f32<kBlock>(sq) / static_cast<float>(cols) + eps);
                    if (threadIdx.x == 0) {
                        if (mean_out != nullptr) mean_out[row] = m;
                        if (rstd_out != nullptr) rstd_out[row] = inv;
                    }
#pragma unroll
                    for (int p = 0; p < kMaxPacks; ++p) {
                        if (p < count) {
                            const int64_t v = static_cast<int64_t>(threadIdx.x) + p * kBlock;
                            Pack<T, VEC> po;
                            if (param_vec_ok) {
                                const Pack<P, VEC> pw =
                                    w != nullptr
                                        ? reinterpret_cast<const Pack<P, VEC>*>(w)[v]
                                        : Pack<P, VEC>{};
                                const Pack<P, VEC> pb =
                                    b != nullptr
                                        ? reinterpret_cast<const Pack<P, VEC>*>(b)[v]
                                        : Pack<P, VEC>{};
#pragma unroll
                                for (int k = 0; k < VEC; ++k) {
                                    float val = reg[p * VEC + k] * inv;
                                    if (w != nullptr) val *= Scalar<P>::to_float(pw.v[k]);
                                    if (b != nullptr) val += Scalar<P>::to_float(pb.v[k]);
                                    po.v[k] = Scalar<T>::from(val);
                                }
                            } else {
                                const int64_t c0 = v * VEC;
#pragma unroll
                                for (int k = 0; k < VEC; ++k) {
                                    float val = reg[p * VEC + k] * inv;
                                    if (w != nullptr) val *= Scalar<P>::to_float(w[c0 + k]);
                                    if (b != nullptr) val += Scalar<P>::to_float(b[c0 + k]);
                                    po.v[k] = Scalar<T>::from(val);
                                }
                            }
                            yp[v] = po;
                        }
                    }
                    continue;
                }

                // Large-cols 128-bit vectorized path.
                float sum = 0.0f;
                for (int64_t v = threadIdx.x; v < nvec; v += kBlock) {
                    const Pack<T, VEC> px = xp[v];
#pragma unroll
                    for (int k = 0; k < VEC; ++k) sum += Scalar<T>::to_float(px.v[k]);
                }
                const float m = block_sum_f32<kBlock>(sum) / static_cast<float>(cols);
                float sq = 0.0f;
                for (int64_t v = threadIdx.x; v < nvec; v += kBlock) {
                    const Pack<T, VEC> px = xp[v];
#pragma unroll
                    for (int k = 0; k < VEC; ++k) {
                        const float d = Scalar<T>::to_float(px.v[k]) - m;
                        sq += d * d;
                    }
                }
                const float inv =
                    rsqrtf(block_sum_f32<kBlock>(sq) / static_cast<float>(cols) + eps);
                if (threadIdx.x == 0) {
                    if (mean_out != nullptr) mean_out[row] = m;
                    if (rstd_out != nullptr) rstd_out[row] = inv;
                }
                for (int64_t v = threadIdx.x; v < nvec; v += kBlock) {
                    const Pack<T, VEC> px = xp[v];
                    Pack<T, VEC> po;
                    const int64_t c0 = v * VEC;
#pragma unroll
                    for (int k = 0; k < VEC; ++k) {
                        float val = (Scalar<T>::to_float(px.v[k]) - m) * inv;
                        if (w != nullptr) val *= Scalar<P>::to_float(w[c0 + k]);
                        if (b != nullptr) val += Scalar<P>::to_float(b[c0 + k]);
                        po.v[k] = Scalar<T>::from(val);
                    }
                    yp[v] = po;
                }
                continue;
            }
        }

        float sum = 0.0f;
        for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
            sum += Scalar<T>::to_float(Scalar<T>::load(xr + c));
        }
        const float m = block_sum_f32<kBlock>(sum) / static_cast<float>(cols);
        float sq = 0.0f;
        for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
            const float d = Scalar<T>::to_float(Scalar<T>::load(xr + c)) - m;
            sq += d * d;
        }
        const float inv = rsqrtf(block_sum_f32<kBlock>(sq) / static_cast<float>(cols) + eps);
        if (threadIdx.x == 0) {
            if (mean_out != nullptr) mean_out[row] = m;
            if (rstd_out != nullptr) rstd_out[row] = inv;
        }
        for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
            float v = (Scalar<T>::to_float(Scalar<T>::load(xr + c)) - m) * inv;
            if (w != nullptr) v *= Scalar<P>::to_float(Scalar<P>::load(w + c));
            if (b != nullptr) v += Scalar<P>::to_float(Scalar<P>::load(b + c));
            Scalar<T>::store(yr + c, Scalar<T>::from(v));
        }
    }
}

template <typename T, typename P>
__global__ void layer_norm_bwd_kernel(const T* __restrict__ dy, const T* __restrict__ x,
                                      const float* __restrict__ mean,
                                      const float* __restrict__ rstd, const P* __restrict__ w,
                                      T* __restrict__ dx, float* __restrict__ dw_f32,
                                      float* __restrict__ db_f32, int64_t rows, int64_t cols,
                                      int need_dx, int need_dw, int need_db) {
    constexpr int VEC = VecWidth128<T>::value;
    const bool vec_ok = (VEC > 1) && ((cols % VEC) == 0) && is_aligned_16(dy) &&
                        is_aligned_16(x) && (!need_dx || is_aligned_16(dx));

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const T* __restrict__ dyr = dy + row * cols;
        const T* __restrict__ xr = x + row * cols;
        const float m = mean[row];
        const float inv = rstd[row];
        const float inv_cols = 1.0f / static_cast<float>(cols);

        if constexpr (VEC > 1) {
            if (vec_ok) {
                const int64_t nvec = cols / VEC;
                const auto* __restrict__ dyp = reinterpret_cast<const Pack<T, VEC>*>(dyr);
                const auto* __restrict__ xp = reinterpret_cast<const Pack<T, VEC>*>(xr);
                auto* __restrict__ dxp =
                    need_dx ? reinterpret_cast<Pack<T, VEC>*>(dx + row * cols) : nullptr;

                float s_dy = 0.0f;
                float s_dy_xhat = 0.0f;
                if (need_dx) {
                    for (int64_t v = threadIdx.x; v < nvec; v += kBlock) {
                        const Pack<T, VEC> pdy = dyp[v];
                        const Pack<T, VEC> px = xp[v];
                        const int64_t c0 = v * VEC;
#pragma unroll
                        for (int k = 0; k < VEC; ++k) {
                            float g = Scalar<T>::to_float(pdy.v[k]);
                            if (w != nullptr) g *= Scalar<P>::to_float(w[c0 + k]);
                            const float xhat = (Scalar<T>::to_float(px.v[k]) - m) * inv;
                            s_dy += g;
                            s_dy_xhat += g * xhat;
                        }
                    }
                    const float2 sums = block_sum_f32x2<kBlock>(s_dy, s_dy_xhat);
                    s_dy = sums.x;
                    s_dy_xhat = sums.y;
                }
                for (int64_t v = threadIdx.x; v < nvec; v += kBlock) {
                    const Pack<T, VEC> pdy = dyp[v];
                    const Pack<T, VEC> px = xp[v];
                    const int64_t c0 = v * VEC;
                    Pack<T, VEC> pdx;
#pragma unroll
                    for (int k = 0; k < VEC; ++k) {
                        const float g_raw = Scalar<T>::to_float(pdy.v[k]);
                        const float xhat = (Scalar<T>::to_float(px.v[k]) - m) * inv;
                        if (need_dx) {
                            const float g =
                                w != nullptr ? g_raw * Scalar<P>::to_float(w[c0 + k]) : g_raw;
                            pdx.v[k] = Scalar<T>::from(
                                inv * (g - (s_dy + xhat * s_dy_xhat) * inv_cols));
                        }
                        if (need_dw && dw_f32 != nullptr) atomicAdd(&dw_f32[c0 + k], g_raw * xhat);
                        if (need_db && db_f32 != nullptr) atomicAdd(&db_f32[c0 + k], g_raw);
                    }
                    if (need_dx) dxp[v] = pdx;
                }
                continue;
            }
        }

        float s_dy = 0.0f;
        float s_dy_xhat = 0.0f;
        if (need_dx) {
            for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
                float g = Scalar<T>::to_float(Scalar<T>::load(dyr + c));
                if (w != nullptr) g *= Scalar<P>::to_float(Scalar<P>::load(w + c));
                const float xhat = (Scalar<T>::to_float(Scalar<T>::load(xr + c)) - m) * inv;
                s_dy += g;
                s_dy_xhat += g * xhat;
            }
            const float2 sums = block_sum_f32x2<kBlock>(s_dy, s_dy_xhat);
            s_dy = sums.x;
            s_dy_xhat = sums.y;
        }
        T* __restrict__ dxr = need_dx ? (dx + row * cols) : nullptr;
        for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
            const float g_raw = Scalar<T>::to_float(Scalar<T>::load(dyr + c));
            const float xhat = (Scalar<T>::to_float(Scalar<T>::load(xr + c)) - m) * inv;
            if (need_dx) {
                const float g =
                    w != nullptr ? g_raw * Scalar<P>::to_float(Scalar<P>::load(w + c)) : g_raw;
                const float res = inv * (g - (s_dy + xhat * s_dy_xhat) * inv_cols);
                Scalar<T>::store(dxr + c, Scalar<T>::from(res));
            }
            if (need_dw && dw_f32 != nullptr) atomicAdd(&dw_f32[c], g_raw * xhat);
            if (need_db && db_f32 != nullptr) atomicAdd(&db_f32[c], g_raw);
        }
    }
}

} // namespace tpm

using namespace tpm;

extern "C" int tp_musa_reduce_dim(const void* src, void* dst, int dtype, int acc, int64_t outer,
                                  int64_t reduce, int64_t inner, int op, musaStream_t s) {
    if (outer * reduce * inner == 0) return 0;
    if (dtype != F32 && dtype != F64 && dtype != F16 && dtype != BF16 && dtype != I32 &&
        dtype != I64 && dtype != I16 && dtype != I8 && dtype != U8)
        return 1;
    const int64_t rows = outer * inner;
    const int grid = static_cast<int>(rows < 4096 ? rows : 4096);
    switch (dtype) {
        case F32:
            reduce_rows_kernel<float><<<grid, kBlock, 0, s>>>(src, dst, outer, reduce, inner, op);
            break;
        case F64:
            reduce_rows_kernel<double><<<grid, kBlock, 0, s>>>(src, dst, outer, reduce, inner, op);
            break;
        case F16:
            reduce_rows_kernel<__half><<<grid, kBlock, 0, s>>>(src, dst, outer, reduce, inner,
                                                               op);
            break;
        case BF16:
            reduce_rows_kernel<__mt_bfloat16><<<grid, kBlock, 0, s>>>(src, dst, outer, reduce,
                                                                      inner, op);
            break;
        case I32:
            reduce_rows_kernel<int32_t><<<grid, kBlock, 0, s>>>(src, dst, outer, reduce, inner,
                                                                op);
            break;
        case I64:
            reduce_rows_kernel<int64_t><<<grid, kBlock, 0, s>>>(src, dst, outer, reduce, inner,
                                                                op);
            break;
        case I16:
            reduce_rows_kernel<int16_t><<<grid, kBlock, 0, s>>>(src, dst, outer, reduce, inner,
                                                                op);
            break;
        case I8:
            reduce_rows_kernel<int8_t><<<grid, kBlock, 0, s>>>(src, dst, outer, reduce, inner,
                                                               op);
            break;
        case U8:
            reduce_rows_kernel<uint8_t><<<grid, kBlock, 0, s>>>(src, dst, outer, reduce, inner,
                                                                op);
            break;
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

extern "C" int tp_musa_row_stats(const void* src, void* mean, void* invstd, void* var,
                                 int dtype, int64_t rows, int64_t count, float eps,
                                 musaStream_t s) {
    if (rows == 0 || count == 0) return 0;
    const int grid = static_cast<int>(rows < 4096 ? rows : 4096);
    switch (dtype) {
        case F32:
            row_stats_kernel<float><<<grid, kBlock, 0, s>>>(src, mean, invstd, var, rows, count,
                                                            eps);
            break;
        case F64:
            row_stats_kernel<double><<<grid, kBlock, 0, s>>>(src, mean, invstd, var, rows, count,
                                                             eps);
            break;
        case F16:
            row_stats_kernel<__half><<<grid, kBlock, 0, s>>>(src, mean, invstd, var, rows, count,
                                                             eps);
            break;
        case BF16:
            row_stats_kernel<__mt_bfloat16><<<grid, kBlock, 0, s>>>(src, mean, invstd, var, rows,
                                                                    count, eps);
            break;
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

extern "C" int tp_musa_channel_stats(const void* src, void* mean, void* invstd, void* var,
                                    int dtype, int64_t n, int64_t c, int64_t spatial, float eps,
                                    musaStream_t st) {
    if (n * c * spatial == 0 || c == 0) return 0;
    const int grid = static_cast<int>(c < 4096 ? c : 4096);
    switch (dtype) {
        case F32:
            channel_stats_kernel<float><<<grid, kBlock, 0, st>>>(src, mean, invstd, var, n, c,
                                                                 spatial, eps);
            break;
        case F64:
            channel_stats_kernel<double><<<grid, kBlock, 0, st>>>(src, mean, invstd, var, n, c,
                                                                  spatial, eps);
            break;
        case F16:
            channel_stats_kernel<__half><<<grid, kBlock, 0, st>>>(src, mean, invstd, var, n, c,
                                                                  spatial, eps);
            break;
        case BF16:
            channel_stats_kernel<__mt_bfloat16><<<grid, kBlock, 0, st>>>(src, mean, invstd, var,
                                                                         n, c, spatial, eps);
            break;
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

extern "C" int tp_musa_channel_sums(const void* dy, const void* x, const float* mean,
                                   void* sum_dy, void* sum_dyx, int dtype, int64_t n,
                                   int64_t c, int64_t s, musaStream_t s_) {
    if (n * c * s == 0 || c == 0) return 0;
    const int grid = static_cast<int>(c < 4096 ? c : 4096);
    switch (dtype) {
        case F32:
            channel_sums_kernel<float><<<grid, kBlock, 0, s_>>>(dy, x, mean, sum_dy, sum_dyx, n,
                                                                c, s);
            break;
        case F64:
            channel_sums_kernel<double><<<grid, kBlock, 0, s_>>>(dy, x, mean, sum_dy, sum_dyx,
                                                                 n, c, s);
            break;
        case F16:
            channel_sums_kernel<__half><<<grid, kBlock, 0, s_>>>(dy, x, mean, sum_dy, sum_dyx,
                                                                 n, c, s);
            break;
        case BF16:
            channel_sums_kernel<__mt_bfloat16><<<grid, kBlock, 0, s_>>>(dy, x, mean, sum_dy,
                                                                        sum_dyx, n, c, s);
            break;
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

extern "C" int tp_musa_reduce_all(const void* src, void* dst, void* workspace, int dtype,
                                  int acc, int64_t n, int op, musaStream_t s) {
    if (n == 0) return 0;
    const int grid = 1024;
    switch (dtype) {
        case F32:
            reduce_partial_kernel<float><<<grid, kBlock, 0, s>>>(
                src, static_cast<float*>(workspace), n, op);
            break;
        case F64:
            reduce_partial_kernel<double><<<grid, kBlock, 0, s>>>(
                src, static_cast<float*>(workspace), n, op);
            break;
        case F16:
            reduce_partial_kernel<__half><<<grid, kBlock, 0, s>>>(
                src, static_cast<float*>(workspace), n, op);
            break;
        case BF16:
            reduce_partial_kernel<__mt_bfloat16><<<grid, kBlock, 0, s>>>(
                src, static_cast<float*>(workspace), n, op);
            break;
        case I32:
            reduce_partial_kernel<int32_t><<<grid, kBlock, 0, s>>>(
                src, static_cast<float*>(workspace), n, op);
            break;
        case I64:
            reduce_partial_kernel<int64_t><<<grid, kBlock, 0, s>>>(
                src, static_cast<float*>(workspace), n, op);
            break;
        case I16:
            reduce_partial_kernel<int16_t><<<grid, kBlock, 0, s>>>(
                src, static_cast<float*>(workspace), n, op);
            break;
        case I8:
            reduce_partial_kernel<int8_t><<<grid, kBlock, 0, s>>>(
                src, static_cast<float*>(workspace), n, op);
            break;
        case U8:
            reduce_partial_kernel<uint8_t><<<grid, kBlock, 0, s>>>(
                src, static_cast<float*>(workspace), n, op);
            break;
        default: return 1;
    }
    reduce_finish_kernel<<<1, kBlock, 0, s>>>(static_cast<const float*>(workspace), grid, dst,
                                              dtype, op, n);
    return static_cast<int>(musaGetLastError());
}

extern "C" int tp_musa_softmax(const void* src, void* dst, int dtype, int64_t rows,
                               int64_t cols, int log_softmax, musaStream_t s) {
    if (rows * cols == 0) return 0;
    const int grid = static_cast<int>(rows < 4096 ? rows : 4096);
    switch (dtype) {
        case F32:
            softmax_kernel<float><<<grid, kBlock, 0, s>>>(src, dst, rows, cols, log_softmax);
            break;
        case F64:
            softmax_kernel<double><<<grid, kBlock, 0, s>>>(src, dst, rows, cols, log_softmax);
            break;
        case F16:
            softmax_kernel<__half><<<grid, kBlock, 0, s>>>(src, dst, rows, cols, log_softmax);
            break;
        case BF16:
            softmax_kernel<__mt_bfloat16><<<grid, kBlock, 0, s>>>(src, dst, rows, cols,
                                                                  log_softmax);
            break;
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

extern "C" int tp_musa_softmax_dim(const void* src, void* dst, int dtype, int64_t outer,
                                   int64_t dim_sz, int64_t inner, int log_softmax,
                                   musaStream_t s) {
    if (outer * dim_sz * inner == 0) return 0;
    const int64_t slices = outer * inner;
    const int grid = static_cast<int>(slices < 4096 ? slices : 4096);
    switch (dtype) {
        case F32:
            softmax_dim_kernel<float><<<grid, kBlock, 0, s>>>(src, dst, outer, dim_sz, inner,
                                                              log_softmax);
            break;
        case F64:
            softmax_dim_kernel<double><<<grid, kBlock, 0, s>>>(src, dst, outer, dim_sz, inner,
                                                               log_softmax);
            break;
        case F16:
            softmax_dim_kernel<__half><<<grid, kBlock, 0, s>>>(src, dst, outer, dim_sz, inner,
                                                               log_softmax);
            break;
        case BF16:
            softmax_dim_kernel<__mt_bfloat16><<<grid, kBlock, 0, s>>>(src, dst, outer, dim_sz,
                                                                      inner, log_softmax);
            break;
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

extern "C" int tp_musa_reduce_dim_int(const void* src, void* dst, int src_dtype, int dst_dtype,
                                      int64_t outer, int64_t reduce, int64_t inner, int op,
                                      musaStream_t s) {
    if (outer * reduce * inner == 0) return 0;
    const int64_t rows = outer * inner;
    const int grid = static_cast<int>(rows < 4096 ? rows : 4096);
    reduce_dim_int_kernel<<<grid, kBlock, 0, s>>>(src, dst, src_dtype, dst_dtype, outer, reduce,
                                                  inner, op);
    return static_cast<int>(musaGetLastError());
}

extern "C" int tp_musa_reduce_all_int(const void* src, void* dst, void* workspace, int src_dtype,
                                      int dst_dtype, int64_t n, int op, musaStream_t s) {
    if (n == 0) return 0;
    const int grid = 1024;
    reduce_partial_int_kernel<<<grid, kBlock, 0, s>>>(src, static_cast<int64_t*>(workspace),
                                                      src_dtype, n, op);
    reduce_finish_int_kernel<<<1, kBlock, 0, s>>>(static_cast<const int64_t*>(workspace), grid,
                                                  dst, dst_dtype, op);
    return static_cast<int>(musaGetLastError());
}

extern "C" int tp_musa_layer_norm_fwd(const void* x, const void* w, const void* b, void* y,
                                      float* mean, float* rstd, int dtype, int param_dtype,
                                      int64_t rows, int64_t cols, float eps, musaStream_t s) {
    if (rows <= 0 || cols <= 0) return 0;
    const unsigned int grid = static_cast<unsigned int>(rows < 65535 ? rows : 65535);
    const bool aligned = is_aligned_16(x) && is_aligned_16(y);
    auto dispatch_p = [&](auto tag) -> int {
        using T = decltype(tag);
        constexpr int VEC = VecWidth128<T>::value;
        auto launch = [&](auto ptag) -> int {
            using P = decltype(ptag);
            if constexpr (VEC > 1) {
                if (aligned && (cols % VEC) == 0) {
                    const int64_t nvec = cols / VEC;
                    if (nvec <= 256) {
                        layer_norm_fwd_1pack_kernel<T, P, 256><<<grid, 256, 0, s>>>(
                            static_cast<const T*>(x), static_cast<const P*>(w),
                            static_cast<const P*>(b), static_cast<T*>(y), mean, rstd, rows, cols,
                            eps);
                        return 0;
                    }
                    if (nvec <= 512) {
                        layer_norm_fwd_1pack_kernel<T, P, 512><<<grid, 512, 0, s>>>(
                            static_cast<const T*>(x), static_cast<const P*>(w),
                            static_cast<const P*>(b), static_cast<T*>(y), mean, rstd, rows, cols,
                            eps);
                        return 0;
                    }
                }
            }
            layer_norm_fwd_kernel<T, P><<<grid, kBlock, 0, s>>>(
                static_cast<const T*>(x), static_cast<const P*>(w), static_cast<const P*>(b),
                static_cast<T*>(y), mean, rstd, rows, cols, eps);
            return 0;
        };
        switch (param_dtype) {
            case F32: return launch(float{});
            case F16: return launch(__half{});
            case BF16: return launch(__mt_bfloat16{});
            default: return 1;
        }
    };
    int rc = 1;
    switch (dtype) {
        case F32: rc = dispatch_p(float{}); break;
        case F16: rc = dispatch_p(__half{}); break;
        case BF16: rc = dispatch_p(__mt_bfloat16{}); break;
        default: return 1;
    }
    return rc == 0 ? static_cast<int>(musaGetLastError()) : rc;
}

extern "C" int tp_musa_layer_norm_bwd(const void* dy, const void* x, const float* mean,
                                      const float* rstd, const void* w, void* dx, float* dw_f32,
                                      float* db_f32, int dtype, int param_dtype, int64_t rows,
                                      int64_t cols, int need_dx, int need_dw, int need_db,
                                      musaStream_t s) {
    if (rows <= 0 || cols <= 0) return 0;
    const unsigned int grid = static_cast<unsigned int>(rows < 65535 ? rows : 65535);
    auto dispatch_p = [&](auto tag) -> int {
        using T = decltype(tag);
        switch (param_dtype) {
            case F32:
                layer_norm_bwd_kernel<T, float><<<grid, kBlock, 0, s>>>(
                    static_cast<const T*>(dy), static_cast<const T*>(x), mean, rstd,
                    static_cast<const float*>(w), static_cast<T*>(dx), dw_f32, db_f32, rows, cols,
                    need_dx, need_dw, need_db);
                return 0;
            case F16:
                layer_norm_bwd_kernel<T, __half><<<grid, kBlock, 0, s>>>(
                    static_cast<const T*>(dy), static_cast<const T*>(x), mean, rstd,
                    static_cast<const __half*>(w), static_cast<T*>(dx), dw_f32, db_f32, rows, cols,
                    need_dx, need_dw, need_db);
                return 0;
            case BF16:
                layer_norm_bwd_kernel<T, __mt_bfloat16><<<grid, kBlock, 0, s>>>(
                    static_cast<const T*>(dy), static_cast<const T*>(x), mean, rstd,
                    static_cast<const __mt_bfloat16*>(w), static_cast<T*>(dx), dw_f32, db_f32,
                    rows, cols, need_dx, need_dw, need_db);
                return 0;
            default: return 1;
        }
    };
    int rc = 1;
    switch (dtype) {
        case F32: rc = dispatch_p(float{}); break;
        case F16: rc = dispatch_p(__half{}); break;
        case BF16: rc = dispatch_p(__mt_bfloat16{}); break;
        default: return 1;
    }
    return rc == 0 ? static_cast<int>(musaGetLastError()) : rc;
}