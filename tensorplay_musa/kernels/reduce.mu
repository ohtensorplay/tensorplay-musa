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