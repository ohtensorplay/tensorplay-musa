// Native MUSA device kernels for argmax/argmin, cumsum/cumprod, sort/argsort,
// topk, nonzero, and unique/unique_consecutive.

#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

#include "device.h"

namespace {

using namespace tpm;

inline int grid_for(int64_t n, int block = 256) {
    return static_cast<int>((n + block - 1) / block);
}

// ---------------------------------------------------------------------------
// Argmax / Argmin (per-row reduction over [outer, dim, inner])
// ---------------------------------------------------------------------------

template <typename T>
__global__ void arg_reduce_kernel(const T* __restrict__ src, int64_t* __restrict__ dst,
                                  int64_t outer, int64_t dim_sz, int64_t inner, int is_min) {
    const int64_t row = blockIdx.x;
    if (row >= outer * inner) return;
    const int64_t o = row / inner;
    const int64_t in = row % inner;
    const int64_t base = o * dim_sz * inner + in;

    __shared__ double s_val[256];
    __shared__ int64_t s_idx[256];

    double best_v = is_min ? DBL_MAX : -DBL_MAX;
    int64_t best_i = dim_sz;
    bool has_val = false;

    for (int64_t d = threadIdx.x; d < dim_sz; d += blockDim.x) {
        double v = static_cast<double>(Scalar<T>::to_float(Scalar<T>::load(src + base + d * inner)));
        bool better = false;
        if (!has_val) {
            better = true;
            has_val = true;
        } else if (std::isnan(v) && !std::isnan(best_v)) {
            better = true;
        } else if (!std::isnan(best_v)) {
            if (is_min ? (v < best_v) : (v > best_v)) better = true;
            else if (v == best_v && d < best_i) better = true;
        }
        if (better) {
            best_v = v;
            best_i = d;
        }
    }
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = has_val ? best_i : -1;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            int64_t i2 = s_idx[threadIdx.x + stride];
            if (i2 >= 0) {
                int64_t i1 = s_idx[threadIdx.x];
                double v1 = s_val[threadIdx.x];
                double v2 = s_val[threadIdx.x + stride];
                bool take2 = false;
                if (i1 < 0) {
                    take2 = true;
                } else if (std::isnan(v2) && !std::isnan(v1)) {
                    take2 = true;
                } else if (!std::isnan(v1)) {
                    if (is_min ? (v2 < v1) : (v2 > v1)) take2 = true;
                    else if (v2 == v1 && i2 < i1) take2 = true;
                }
                if (take2) {
                    s_val[threadIdx.x] = v2;
                    s_idx[threadIdx.x] = i2;
                }
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        dst[row] = s_idx[0] >= 0 ? s_idx[0] : 0;
    }
}

template <typename T>
__global__ void arg_reduce_int_kernel(const T* __restrict__ src, int64_t* __restrict__ dst,
                                      int64_t outer, int64_t dim_sz, int64_t inner, int is_min) {
    const int64_t row = blockIdx.x;
    if (row >= outer * inner) return;
    const int64_t o = row / inner;
    const int64_t in = row % inner;
    const int64_t base = o * dim_sz * inner + in;

    __shared__ int64_t s_val[256];
    __shared__ int64_t s_idx[256];

    int64_t best_v = is_min ? LLONG_MAX : LLONG_MIN;
    int64_t best_i = -1;
    for (int64_t d = threadIdx.x; d < dim_sz; d += blockDim.x) {
        int64_t v = static_cast<int64_t>(src[base + d * inner]);
        if (best_i < 0 || (is_min ? (v < best_v) : (v > best_v)) || (v == best_v && d < best_i)) {
            best_v = v;
            best_i = d;
        }
    }
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            int64_t i2 = s_idx[threadIdx.x + stride];
            if (i2 >= 0) {
                int64_t i1 = s_idx[threadIdx.x];
                int64_t v1 = s_val[threadIdx.x];
                int64_t v2 = s_val[threadIdx.x + stride];
                if (i1 < 0 || (is_min ? (v2 < v1) : (v2 > v1)) || (v2 == v1 && i2 < i1)) {
                    s_val[threadIdx.x] = v2;
                    s_idx[threadIdx.x] = i2;
                }
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        dst[row] = s_idx[0] >= 0 ? s_idx[0] : 0;
    }
}

// ---------------------------------------------------------------------------
// Cumsum / Cumprod along dim: tiled parallel Hillis-Steele scan per row
// ---------------------------------------------------------------------------

template <typename T>
__global__ void cum_float_kernel(const T* __restrict__ src, T* __restrict__ dst, int64_t outer,
                                 int64_t dim_sz, int64_t inner, int is_prod) {
    const int64_t row = blockIdx.x;
    if (row >= outer * inner) return;
    const int64_t o = row / inner;
    const int64_t in = row % inner;
    const int64_t base = o * dim_sz * inner + in;

    __shared__ double sbuf[256];
    double carry = is_prod ? 1.0 : 0.0;
    for (int64_t tile = 0; tile < dim_sz; tile += 256) {
        const int64_t idx = tile + threadIdx.x;
        double v = (idx < dim_sz)
                       ? static_cast<double>(Scalar<T>::to_float(Scalar<T>::load(src + base + idx * inner)))
                       : (is_prod ? 1.0 : 0.0);
        sbuf[threadIdx.x] = v;
        __syncthreads();
        for (int offset = 1; offset < 256; offset <<= 1) {
            double left = (threadIdx.x >= offset) ? sbuf[threadIdx.x - offset]
                                                  : (is_prod ? 1.0 : 0.0);
            __syncthreads();
            if (threadIdx.x >= offset) {
                sbuf[threadIdx.x] = is_prod ? (sbuf[threadIdx.x] * left) : (sbuf[threadIdx.x] + left);
            }
            __syncthreads();
        }
        double val = is_prod ? (carry * sbuf[threadIdx.x]) : (carry + sbuf[threadIdx.x]);
        if (idx < dim_sz) {
            Scalar<T>::store(dst + base + idx * inner, Scalar<T>::from(static_cast<float>(val)));
        }
        carry = is_prod ? (carry * sbuf[255]) : (carry + sbuf[255]);
        __syncthreads();
    }
}

template <typename T>
__global__ void cum_int_kernel(const T* __restrict__ src, T* __restrict__ dst, int64_t outer,
                               int64_t dim_sz, int64_t inner, int is_prod) {
    const int64_t row = blockIdx.x;
    if (row >= outer * inner) return;
    const int64_t o = row / inner;
    const int64_t in = row % inner;
    const int64_t base = o * dim_sz * inner + in;

    __shared__ int64_t sbuf[256];
    int64_t carry = is_prod ? 1 : 0;
    for (int64_t tile = 0; tile < dim_sz; tile += 256) {
        const int64_t idx = tile + threadIdx.x;
        int64_t v = (idx < dim_sz) ? static_cast<int64_t>(src[base + idx * inner])
                                   : (is_prod ? 1 : 0);
        sbuf[threadIdx.x] = v;
        __syncthreads();
        for (int offset = 1; offset < 256; offset <<= 1) {
            int64_t left = (threadIdx.x >= offset) ? sbuf[threadIdx.x - offset]
                                                   : (is_prod ? 1 : 0);
            __syncthreads();
            if (threadIdx.x >= offset) {
                sbuf[threadIdx.x] = is_prod ? (sbuf[threadIdx.x] * left) : (sbuf[threadIdx.x] + left);
            }
            __syncthreads();
        }
        int64_t val = is_prod ? (carry * sbuf[threadIdx.x]) : (carry + sbuf[threadIdx.x]);
        if (idx < dim_sz) {
            dst[base + idx * inner] = static_cast<T>(val);
        }
        carry = is_prod ? (carry * sbuf[255]) : (carry + sbuf[255]);
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Sort (Fast shared-memory bitonic sort for cols <= 1024; CUB radix sort for
// larger rows)
// ---------------------------------------------------------------------------

template <typename KeyT>
__device__ __forceinline__ bool key_less(KeyT a, int64_t ia, KeyT b, int64_t ib, int descending) {
    if (a != b) return descending ? (a > b) : (a < b);
    return ia < ib;
}

template <typename T, int kCap>
__global__ void bitonic_sort_rows_kernel(const T* __restrict__ src, T* __restrict__ dst_val,
                                         int64_t* __restrict__ dst_idx, int64_t rows,
                                         int64_t cols, int descending) {
    const int64_t row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float s_val[kCap];
    __shared__ int64_t s_idx[kCap];

    const T* in_r = src + row * cols;
    const float pad_v = descending ? -FLT_MAX : FLT_MAX;

    for (int i = threadIdx.x; i < kCap; i += blockDim.x) {
        if (i < cols) {
            s_val[i] = Scalar<T>::to_float(Scalar<T>::load(in_r + i));
            s_idx[i] = i;
        } else {
            s_val[i] = pad_v;
            s_idx[i] = INT64_MAX;
        }
    }
    __syncthreads();

    for (int k = 2; k <= kCap; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < kCap; i += blockDim.x) {
                int ixj = i ^ j;
                if (ixj > i) {
                    bool asc_stage = ((i & k) == 0);
                    float vi = s_val[i];
                    float vj = s_val[ixj];
                    int64_t ii = s_idx[i];
                    int64_t ij = s_idx[ixj];
                    // Handle padding sentinels cleanly so real elements always precede pads.
                    bool pi = (ii == INT64_MAX);
                    bool pj = (ij == INT64_MAX);
                    bool i_before_j;
                    if (pi != pj) {
                        i_before_j = !pi;
                    } else if (pi) {
                        i_before_j = true;
                    } else {
                        bool ni = std::isnan(vi);
                        bool nj = std::isnan(vj);
                        if (ni != nj) {
                            // NaNs sort to the end (highest in asc, lowest in desc: NaN orders > all finite values).
                            i_before_j = descending ? ni : !ni;
                        } else if (ni) {
                            i_before_j = ii < ij;
                        } else if (vi != vj) {
                            i_before_j = descending ? (vi > vj) : (vi < vj);
                        } else {
                            i_before_j = ii < ij;
                        }
                    }
                    bool swap_needed = asc_stage ? !i_before_j : i_before_j;
                    if (swap_needed) {
                        s_val[i] = vj;
                        s_val[ixj] = vi;
                        s_idx[i] = ij;
                        s_idx[ixj] = ii;
                    }
                }
            }
            __syncthreads();
        }
    }

    T* out_v = dst_val + row * cols;
    int64_t* out_i = dst_idx + row * cols;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        out_v[i] = in_r[s_idx[i]];
        out_i[i] = s_idx[i];
    }
}

template <typename T, int kCap>
__global__ void bitonic_sort_int_rows_kernel(const T* __restrict__ src, T* __restrict__ dst_val,
                                             int64_t* __restrict__ dst_idx, int64_t rows,
                                             int64_t cols, int descending) {
    const int64_t row = blockIdx.x;
    if (row >= rows) return;
    __shared__ int64_t s_val[kCap];
    __shared__ int64_t s_idx[kCap];

    const T* in_r = src + row * cols;
    for (int i = threadIdx.x; i < kCap; i += blockDim.x) {
        if (i < cols) {
            s_val[i] = static_cast<int64_t>(in_r[i]);
            s_idx[i] = i;
        } else {
            s_val[i] = 0;
            s_idx[i] = INT64_MAX;
        }
    }
    __syncthreads();

    for (int k = 2; k <= kCap; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < kCap; i += blockDim.x) {
                int ixj = i ^ j;
                if (ixj > i) {
                    bool asc_stage = ((i & k) == 0);
                    int64_t vi = s_val[i], vj = s_val[ixj];
                    int64_t ii = s_idx[i], ij = s_idx[ixj];
                    bool pi = (ii == INT64_MAX), pj = (ij == INT64_MAX);
                    bool i_before_j = (pi != pj) ? !pi
                                      : (pi ? true : key_less(vi, ii, vj, ij, descending));
                    if (asc_stage ? !i_before_j : i_before_j) {
                        s_val[i] = vj;
                        s_val[ixj] = vi;
                        s_idx[i] = ij;
                        s_idx[ixj] = ii;
                    }
                }
            }
            __syncthreads();
        }
    }

    T* out_v = dst_val + row * cols;
    int64_t* out_i = dst_idx + row * cols;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        out_v[i] = in_r[s_idx[i]];
        out_i[i] = s_idx[i];
    }
}

__global__ void init_indices_kernel(int64_t* __restrict__ idx, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) idx[i] = i;
}

template <typename T>
__global__ void cast_to_f32_keys_kernel(const T* __restrict__ src, float* __restrict__ dst,
                                        int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = Scalar<T>::to_float(Scalar<T>::load(src + i));
}

template <typename T>
__global__ void gather_by_idx_kernel(const T* __restrict__ src, const int64_t* __restrict__ idx,
                                     T* __restrict__ dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[idx[i]];
}

// ---------------------------------------------------------------------------
// Nonzero (flags -> ExclusiveSum -> scatter ND coordinates)
// ---------------------------------------------------------------------------

template <typename T>
__global__ void nonzero_flags_kernel(const T* __restrict__ src, int64_t* __restrict__ flags,
                                     int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        flags[i] = (Scalar<T>::to_float(Scalar<T>::load(src + i)) != 0.0f) ? 1 : 0;
    }
}

template <typename T>
__global__ void nonzero_flags_int_kernel(const T* __restrict__ src, int64_t* __restrict__ flags,
                                         int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) flags[i] = (src[i] != 0) ? 1 : 0;
}

struct Shape8 {
    int nd;
    int64_t sizes[8];
};

__global__ void nonzero_scatter_kernel(const int64_t* __restrict__ flags,
                                       const int64_t* __restrict__ offsets,
                                       int64_t* __restrict__ out, int64_t n, Shape8 shape) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || flags[i] == 0) return;
    const int64_t pos = offsets[i];
    int64_t rem = i;
    for (int d = shape.nd - 1; d >= 0; --d) {
        out[pos * shape.nd + d] = rem % shape.sizes[d];
        rem /= shape.sizes[d];
    }
}

// ---------------------------------------------------------------------------
// Unique helpers (flags of adjacent changes, scatter uniques, counts, inverse)
// ---------------------------------------------------------------------------

template <typename T>
__global__ void unique_head_flags_kernel(const T* __restrict__ sorted, int64_t* __restrict__ flags,
                                         int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    flags[i] = (i == 0 || sorted[i] != sorted[i - 1]) ? 1 : 0;
}

template <typename T>
__global__ void unique_scatter_kernel(const T* __restrict__ sorted,
                                      const int64_t* __restrict__ orig_idx,
                                      const int64_t* __restrict__ flags,
                                      const int64_t* __restrict__ scan, T* __restrict__ uniques,
                                      int64_t* __restrict__ head_pos,
                                      int64_t* __restrict__ inverse, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t group = scan[i] - (flags[i] ? 0 : 1);
    if (flags[i]) {
        uniques[group] = sorted[i];
        if (head_pos != nullptr) head_pos[group] = i;
    }
    if (inverse != nullptr) {
        const int64_t dst = orig_idx != nullptr ? orig_idx[i] : i;
        inverse[dst] = group;
    }
}

__global__ void unique_counts_kernel(const int64_t* __restrict__ head_pos,
                                     int64_t* __restrict__ counts, int64_t num_unique, int64_t n) {
    const int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= num_unique) return;
    int64_t end = (g + 1 < num_unique) ? head_pos[g + 1] : n;
    counts[g] = end - head_pos[g];
}

} // namespace

extern "C" {

int tp_musa_arg_reduce(const void* src, int64_t* dst, int dtype, int64_t outer, int64_t dim_sz,
                       int64_t inner, int is_min, musaStream_t s) {
    const int64_t rows = outer * inner;
    if (rows <= 0 || dim_sz <= 0) return 0;
    const int grid = static_cast<int>(rows);
    switch (dtype) {
        case F32:
            arg_reduce_kernel<float><<<grid, 256, 0, s>>>(
                static_cast<const float*>(src), dst, outer, dim_sz, inner, is_min);
            break;
        case F16:
            arg_reduce_kernel<__half><<<grid, 256, 0, s>>>(
                static_cast<const __half*>(src), dst, outer, dim_sz, inner, is_min);
            break;
        case BF16:
            arg_reduce_kernel<__mt_bfloat16><<<grid, 256, 0, s>>>(
                static_cast<const __mt_bfloat16*>(src), dst, outer, dim_sz, inner, is_min);
            break;
        case F64:
            arg_reduce_kernel<double><<<grid, 256, 0, s>>>(
                static_cast<const double*>(src), dst, outer, dim_sz, inner, is_min);
            break;
        case I64:
            arg_reduce_int_kernel<int64_t><<<grid, 256, 0, s>>>(
                static_cast<const int64_t*>(src), dst, outer, dim_sz, inner, is_min);
            break;
        case I32:
            arg_reduce_int_kernel<int32_t><<<grid, 256, 0, s>>>(
                static_cast<const int32_t*>(src), dst, outer, dim_sz, inner, is_min);
            break;
        case U8:
            arg_reduce_int_kernel<uint8_t><<<grid, 256, 0, s>>>(
                static_cast<const uint8_t*>(src), dst, outer, dim_sz, inner, is_min);
            break;
        case I8:
            arg_reduce_int_kernel<int8_t><<<grid, 256, 0, s>>>(
                static_cast<const int8_t*>(src), dst, outer, dim_sz, inner, is_min);
            break;
        default:
            return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_cum(const void* src, void* dst, int dtype, int64_t outer, int64_t dim_sz,
                int64_t inner, int is_prod, musaStream_t s) {
    const int64_t rows = outer * inner;
    if (rows <= 0 || dim_sz <= 0) return 0;
    const int grid = static_cast<int>(rows);
    switch (dtype) {
        case F32:
            cum_float_kernel<float><<<grid, 256, 0, s>>>(
                static_cast<const float*>(src), static_cast<float*>(dst), outer, dim_sz, inner,
                is_prod);
            break;
        case F16:
            cum_float_kernel<__half><<<grid, 256, 0, s>>>(
                static_cast<const __half*>(src), static_cast<__half*>(dst), outer, dim_sz, inner,
                is_prod);
            break;
        case BF16:
            cum_float_kernel<__mt_bfloat16><<<grid, 256, 0, s>>>(
                static_cast<const __mt_bfloat16*>(src), static_cast<__mt_bfloat16*>(dst), outer,
                dim_sz, inner, is_prod);
            break;
        case F64:
            cum_float_kernel<double><<<grid, 256, 0, s>>>(
                static_cast<const double*>(src), static_cast<double*>(dst), outer, dim_sz, inner,
                is_prod);
            break;
        case I64:
            cum_int_kernel<int64_t><<<grid, 256, 0, s>>>(
                static_cast<const int64_t*>(src), static_cast<int64_t*>(dst), outer, dim_sz,
                inner, is_prod);
            break;
        case I32:
            cum_int_kernel<int32_t><<<grid, 256, 0, s>>>(
                static_cast<const int32_t*>(src), static_cast<int32_t*>(dst), outer, dim_sz,
                inner, is_prod);
            break;
        default:
            return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_sort_small(const void* src, void* dst_val, int64_t* dst_idx, int dtype, int64_t rows,
                       int64_t cols, int descending, musaStream_t s) {
    if (rows <= 0 || cols <= 0 || cols > 1024) return -1;
    const int grid = static_cast<int>(rows);
    auto launch_float = [&](auto tag) -> int {
        using T = decltype(tag);
        if (cols <= 64) {
            bitonic_sort_rows_kernel<T, 64><<<grid, 64, 0, s>>>(
                static_cast<const T*>(src), static_cast<T*>(dst_val), dst_idx, rows, cols,
                descending);
        } else if (cols <= 256) {
            bitonic_sort_rows_kernel<T, 256><<<grid, 256, 0, s>>>(
                static_cast<const T*>(src), static_cast<T*>(dst_val), dst_idx, rows, cols,
                descending);
        } else {
            bitonic_sort_rows_kernel<T, 1024><<<grid, 256, 0, s>>>(
                static_cast<const T*>(src), static_cast<T*>(dst_val), dst_idx, rows, cols,
                descending);
        }
        return 0;
    };
    auto launch_int = [&](auto tag) -> int {
        using T = decltype(tag);
        if (cols <= 64) {
            bitonic_sort_int_rows_kernel<T, 64><<<grid, 64, 0, s>>>(
                static_cast<const T*>(src), static_cast<T*>(dst_val), dst_idx, rows, cols,
                descending);
        } else if (cols <= 256) {
            bitonic_sort_int_rows_kernel<T, 256><<<grid, 256, 0, s>>>(
                static_cast<const T*>(src), static_cast<T*>(dst_val), dst_idx, rows, cols,
                descending);
        } else {
            bitonic_sort_int_rows_kernel<T, 1024><<<grid, 256, 0, s>>>(
                static_cast<const T*>(src), static_cast<T*>(dst_val), dst_idx, rows, cols,
                descending);
        }
        return 0;
    };
    int rc = -1;
    switch (dtype) {
        case F32: rc = launch_float(float{}); break;
        case F16: rc = launch_float(__half{}); break;
        case BF16: rc = launch_float(__mt_bfloat16{}); break;
        case F64: rc = launch_float(double{}); break;
        case I64: rc = launch_int(int64_t{}); break;
        case I32: rc = launch_int(int32_t{}); break;
        case I16: rc = launch_int(int16_t{}); break;
        case I8: rc = launch_int(int8_t{}); break;
        case U8: rc = launch_int(uint8_t{}); break;
        default: return -1;
    }
    return rc == 0 && musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_sort_row_cub(const void* src, void* dst_val, int64_t* dst_idx, int dtype, int64_t n,
                         int descending, void* scratch, size_t* scratch_bytes, musaStream_t s) {
    if (n <= 0) {
        if (scratch_bytes) *scratch_bytes = 0;
        return 0;
    }
    const bool use_f32_key = (dtype == F32 || dtype == F16 || dtype == BF16);
    const bool use_f64_key = (dtype == F64);
    const bool use_i64_key = (dtype == I64);
    const bool use_i32_key = (dtype == I32);
    if (!use_f32_key && !use_f64_key && !use_i64_key && !use_i32_key) return -1;

    size_t temp_bytes = 0;
    musaError_t st = musaSuccess;
    if (use_f32_key) {
        st = descending
                 ? cub::DeviceRadixSort::SortPairsDescending(
                       nullptr, temp_bytes, static_cast<float*>(nullptr),
                       static_cast<float*>(nullptr), static_cast<int64_t*>(nullptr),
                       static_cast<int64_t*>(nullptr), static_cast<int>(n), 0, 32, s)
                 : cub::DeviceRadixSort::SortPairs(
                       nullptr, temp_bytes, static_cast<float*>(nullptr),
                       static_cast<float*>(nullptr), static_cast<int64_t*>(nullptr),
                       static_cast<int64_t*>(nullptr), static_cast<int>(n), 0, 32, s);
    } else if (use_f64_key) {
        st = descending
                 ? cub::DeviceRadixSort::SortPairsDescending(
                       nullptr, temp_bytes, static_cast<double*>(nullptr),
                       static_cast<double*>(nullptr), static_cast<int64_t*>(nullptr),
                       static_cast<int64_t*>(nullptr), static_cast<int>(n), 0, 64, s)
                 : cub::DeviceRadixSort::SortPairs(
                       nullptr, temp_bytes, static_cast<double*>(nullptr),
                       static_cast<double*>(nullptr), static_cast<int64_t*>(nullptr),
                       static_cast<int64_t*>(nullptr), static_cast<int>(n), 0, 64, s);
    } else if (use_i64_key) {
        st = descending
                 ? cub::DeviceRadixSort::SortPairsDescending(
                       nullptr, temp_bytes, static_cast<int64_t*>(nullptr),
                       static_cast<int64_t*>(nullptr), static_cast<int64_t*>(nullptr),
                       static_cast<int64_t*>(nullptr), static_cast<int>(n), 0, 64, s)
                 : cub::DeviceRadixSort::SortPairs(
                       nullptr, temp_bytes, static_cast<int64_t*>(nullptr),
                       static_cast<int64_t*>(nullptr), static_cast<int64_t*>(nullptr),
                       static_cast<int64_t*>(nullptr), static_cast<int>(n), 0, 64, s);
    } else {
        st = descending
                 ? cub::DeviceRadixSort::SortPairsDescending(
                       nullptr, temp_bytes, static_cast<int32_t*>(nullptr),
                       static_cast<int32_t*>(nullptr), static_cast<int64_t*>(nullptr),
                       static_cast<int64_t*>(nullptr), static_cast<int>(n), 0, 32, s)
                 : cub::DeviceRadixSort::SortPairs(
                       nullptr, temp_bytes, static_cast<int32_t*>(nullptr),
                       static_cast<int32_t*>(nullptr), static_cast<int64_t*>(nullptr),
                       static_cast<int64_t*>(nullptr), static_cast<int>(n), 0, 32, s);
    }
    if (st != musaSuccess) return -1;

    auto aligned = [](size_t v) { return (v + 255) & ~size_t(255); };
    const size_t key_sz = use_f32_key ? 4 : (use_i32_key ? 4 : 8);
    const size_t kb = aligned(static_cast<size_t>(n) * key_sz);
    const size_t ib = aligned(static_cast<size_t>(n) * sizeof(int64_t));
    const size_t total = kb * 2 + ib + aligned(temp_bytes);
    if (scratch == nullptr) {
        *scratch_bytes = total;
        return 0;
    }
    char* base = static_cast<char*>(scratch);
    void* k_in = base;
    void* k_out = base + kb;
    auto* i_in = reinterpret_cast<int64_t*>(base + kb * 2);
    void* tmp = base + kb * 2 + ib;
    init_indices_kernel<<<grid_for(n), 256, 0, s>>>(i_in, n);

    if (use_f32_key) {
        if (dtype == F32) {
            musaMemcpyAsync(k_in, src, static_cast<size_t>(n) * sizeof(float),
                            musaMemcpyDeviceToDevice, s);
        } else if (dtype == F16) {
            cast_to_f32_keys_kernel<__half><<<grid_for(n), 256, 0, s>>>(
                static_cast<const __half*>(src), static_cast<float*>(k_in), n);
        } else {
            cast_to_f32_keys_kernel<__mt_bfloat16><<<grid_for(n), 256, 0, s>>>(
                static_cast<const __mt_bfloat16*>(src), static_cast<float*>(k_in), n);
        }
        st = descending
                 ? cub::DeviceRadixSort::SortPairsDescending(
                       tmp, temp_bytes, static_cast<float*>(k_in), static_cast<float*>(k_out),
                       i_in, dst_idx, static_cast<int>(n), 0, 32, s)
                 : cub::DeviceRadixSort::SortPairs(
                       tmp, temp_bytes, static_cast<float*>(k_in), static_cast<float*>(k_out),
                       i_in, dst_idx, static_cast<int>(n), 0, 32, s);
        if (dtype == F32) {
            musaMemcpyAsync(dst_val, k_out, static_cast<size_t>(n) * sizeof(float),
                            musaMemcpyDeviceToDevice, s);
        } else if (dtype == F16) {
            gather_by_idx_kernel<__half><<<grid_for(n), 256, 0, s>>>(
                static_cast<const __half*>(src), dst_idx, static_cast<__half*>(dst_val), n);
        } else {
            gather_by_idx_kernel<__mt_bfloat16><<<grid_for(n), 256, 0, s>>>(
                static_cast<const __mt_bfloat16*>(src), dst_idx,
                static_cast<__mt_bfloat16*>(dst_val), n);
        }
    } else if (use_f64_key) {
        st = descending
                 ? cub::DeviceRadixSort::SortPairsDescending(
                       tmp, temp_bytes, static_cast<const double*>(src),
                       static_cast<double*>(dst_val), i_in, dst_idx, static_cast<int>(n), 0, 64, s)
                 : cub::DeviceRadixSort::SortPairs(
                       tmp, temp_bytes, static_cast<const double*>(src),
                       static_cast<double*>(dst_val), i_in, dst_idx, static_cast<int>(n), 0, 64, s);
    } else if (use_i64_key) {
        st = descending
                 ? cub::DeviceRadixSort::SortPairsDescending(
                       tmp, temp_bytes, static_cast<const int64_t*>(src),
                       static_cast<int64_t*>(dst_val), i_in, dst_idx, static_cast<int>(n), 0, 64, s)
                 : cub::DeviceRadixSort::SortPairs(
                       tmp, temp_bytes, static_cast<const int64_t*>(src),
                       static_cast<int64_t*>(dst_val), i_in, dst_idx, static_cast<int>(n), 0, 64, s);
    } else {
        st = descending
                 ? cub::DeviceRadixSort::SortPairsDescending(
                       tmp, temp_bytes, static_cast<const int32_t*>(src),
                       static_cast<int32_t*>(dst_val), i_in, dst_idx, static_cast<int>(n), 0, 32, s)
                 : cub::DeviceRadixSort::SortPairs(
                       tmp, temp_bytes, static_cast<const int32_t*>(src),
                       static_cast<int32_t*>(dst_val), i_in, dst_idx, static_cast<int>(n), 0, 32, s);
    }
    return st == musaSuccess && musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_nonzero_scan(const void* src, int dtype, int64_t n, int64_t* flags, int64_t* offsets,
                         void* temp, size_t* temp_bytes, musaStream_t s) {
    if (n <= 0) {
        if (temp_bytes) *temp_bytes = 0;
        return 0;
    }
    if (temp == nullptr) {
        size_t tb = 0;
        if (cub::DeviceScan::ExclusiveSum(nullptr, tb, static_cast<int64_t*>(nullptr),
                                          static_cast<int64_t*>(nullptr), static_cast<int>(n),
                                          s) != musaSuccess) {
            return -1;
        }
        *temp_bytes = tb;
        return 0;
    }
    const int blocks = grid_for(n);
    switch (dtype) {
        case F32:
            nonzero_flags_kernel<float><<<blocks, 256, 0, s>>>(
                static_cast<const float*>(src), flags, n);
            break;
        case F16:
            nonzero_flags_kernel<__half><<<blocks, 256, 0, s>>>(
                static_cast<const __half*>(src), flags, n);
            break;
        case BF16:
            nonzero_flags_kernel<__mt_bfloat16><<<blocks, 256, 0, s>>>(
                static_cast<const __mt_bfloat16*>(src), flags, n);
            break;
        case F64:
            nonzero_flags_kernel<double><<<blocks, 256, 0, s>>>(
                static_cast<const double*>(src), flags, n);
            break;
        case I64:
            nonzero_flags_int_kernel<int64_t><<<blocks, 256, 0, s>>>(
                static_cast<const int64_t*>(src), flags, n);
            break;
        case I32:
            nonzero_flags_int_kernel<int32_t><<<blocks, 256, 0, s>>>(
                static_cast<const int32_t*>(src), flags, n);
            break;
        case BOOL:
        case U8:
        case I8:
            nonzero_flags_int_kernel<uint8_t><<<blocks, 256, 0, s>>>(
                static_cast<const uint8_t*>(src), flags, n);
            break;
        default:
            return -1;
    }
    size_t tb = *temp_bytes;
    musaError_t st = cub::DeviceScan::ExclusiveSum(temp, tb, flags, offsets, static_cast<int>(n), s);
    return st == musaSuccess && musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_nonzero_scatter(const int64_t* flags, const int64_t* offsets, int64_t* out, int64_t n,
                            Shape8 shape, musaStream_t s) {
    if (n <= 0) return 0;
    nonzero_scatter_kernel<<<grid_for(n), 256, 0, s>>>(flags, offsets, out, n, shape);
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_unique_flags_scan(const void* sorted, int dtype, int64_t n, int64_t* flags,
                              int64_t* scan, void* temp, size_t* temp_bytes, musaStream_t s) {
    if (n <= 0) {
        if (temp_bytes) *temp_bytes = 0;
        return 0;
    }
    if (temp == nullptr) {
        size_t tb = 0;
        if (cub::DeviceScan::ExclusiveSum(nullptr, tb, static_cast<int64_t*>(nullptr),
                                          static_cast<int64_t*>(nullptr), static_cast<int>(n),
                                          s) != musaSuccess) {
            return -1;
        }
        *temp_bytes = tb;
        return 0;
    }
    const int blocks = grid_for(n);
    switch (dtype) {
        case F32:
            unique_head_flags_kernel<float><<<blocks, 256, 0, s>>>(
                static_cast<const float*>(sorted), flags, n);
            break;
        case F64:
            unique_head_flags_kernel<double><<<blocks, 256, 0, s>>>(
                static_cast<const double*>(sorted), flags, n);
            break;
        case I64:
            unique_head_flags_kernel<int64_t><<<blocks, 256, 0, s>>>(
                static_cast<const int64_t*>(sorted), flags, n);
            break;
        case I32:
            unique_head_flags_kernel<int32_t><<<blocks, 256, 0, s>>>(
                static_cast<const int32_t*>(sorted), flags, n);
            break;
        default:
            return -1;
    }
    size_t tb = *temp_bytes;
    musaError_t st = cub::DeviceScan::ExclusiveSum(temp, tb, flags, scan, static_cast<int>(n), s);
    return st == musaSuccess && musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_unique_scatter(const void* sorted, const int64_t* orig_idx, const int64_t* flags,
                           const int64_t* scan, void* uniques, int64_t* head_pos,
                           int64_t* inverse, int64_t* counts, int dtype, int64_t n,
                           int64_t num_unique, musaStream_t s) {
    if (n <= 0) return 0;
    const int blocks = grid_for(n);
    switch (dtype) {
        case F32:
            unique_scatter_kernel<float><<<blocks, 256, 0, s>>>(
                static_cast<const float*>(sorted), orig_idx, flags, scan,
                static_cast<float*>(uniques), head_pos, inverse, n);
            break;
        case F64:
            unique_scatter_kernel<double><<<blocks, 256, 0, s>>>(
                static_cast<const double*>(sorted), orig_idx, flags, scan,
                static_cast<double*>(uniques), head_pos, inverse, n);
            break;
        case I64:
            unique_scatter_kernel<int64_t><<<blocks, 256, 0, s>>>(
                static_cast<const int64_t*>(sorted), orig_idx, flags, scan,
                static_cast<int64_t*>(uniques), head_pos, inverse, n);
            break;
        case I32:
            unique_scatter_kernel<int32_t><<<blocks, 256, 0, s>>>(
                static_cast<const int32_t*>(sorted), orig_idx, flags, scan,
                static_cast<int32_t*>(uniques), head_pos, inverse, n);
            break;
        default:
            return -1;
    }
    if (counts != nullptr && head_pos != nullptr && num_unique > 0) {
        unique_counts_kernel<<<grid_for(num_unique), 256, 0, s>>>(head_pos, counts, num_unique, n);
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

} // extern "C"

template <typename T>
__global__ void searchsorted_kernel(const T* __restrict__ seq, const T* __restrict__ vals,
                                    int64_t* __restrict__ out64, int32_t* __restrict__ out32,
                                    int64_t num_rows, int64_t seq_len, int64_t val_len,
                                    int seq_broadcast_1d, int right, int out_int32) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = num_rows * val_len;
    if (idx >= total) return;
    int64_t row = idx / val_len;
    const T* srow = seq_broadcast_1d ? seq : (seq + row * seq_len);
    double v = static_cast<double>(Scalar<T>::to_float(vals[idx]));
    int64_t lo = 0, hi = seq_len;
    while (lo < hi) {
        int64_t mid = lo + ((hi - lo) >> 1);
        double mv = static_cast<double>(Scalar<T>::to_float(srow[mid]));
        if (right ? (mv <= v) : (mv < v)) lo = mid + 1;
        else hi = mid;
    }
    if (out_int32) out32[idx] = static_cast<int32_t>(lo);
    else out64[idx] = lo;
}

template <typename T>
__global__ void bincount_int_kernel(const T* __restrict__ self, int64_t* __restrict__ out,
                                    int64_t n, int64_t bins) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    int64_t v = static_cast<int64_t>(self[idx]);
    if (v >= 0 && v < bins) {
        atomicAdd(reinterpret_cast<unsigned long long*>(out + v), 1ULL);
    }
}

extern "C" {

int tp_musa_searchsorted(const void* seq, const void* vals, void* out, int dtype,
                         int64_t num_rows, int64_t seq_len, int64_t val_len, int seq_broadcast_1d,
                         int right, int out_int32, musaStream_t s) {
    int64_t total = num_rows * val_len;
    if (total == 0) return 0;
    int blocks = static_cast<int>((total + 255) / 256);
    int64_t* o64 = out_int32 ? nullptr : static_cast<int64_t*>(out);
    int32_t* o32 = out_int32 ? static_cast<int32_t*>(out) : nullptr;
    switch (dtype) {
        case F32: searchsorted_kernel<float><<<blocks, 256, 0, s>>>((const float*)seq, (const float*)vals, o64, o32, num_rows, seq_len, val_len, seq_broadcast_1d, right, out_int32); break;
        case F64: searchsorted_kernel<double><<<blocks, 256, 0, s>>>((const double*)seq, (const double*)vals, o64, o32, num_rows, seq_len, val_len, seq_broadcast_1d, right, out_int32); break;
        case F16: searchsorted_kernel<__half><<<blocks, 256, 0, s>>>((const __half*)seq, (const __half*)vals, o64, o32, num_rows, seq_len, val_len, seq_broadcast_1d, right, out_int32); break;
        case BF16: searchsorted_kernel<__mt_bfloat16><<<blocks, 256, 0, s>>>((const __mt_bfloat16*)seq, (const __mt_bfloat16*)vals, o64, o32, num_rows, seq_len, val_len, seq_broadcast_1d, right, out_int32); break;
        case I64: searchsorted_kernel<int64_t><<<blocks, 256, 0, s>>>((const int64_t*)seq, (const int64_t*)vals, o64, o32, num_rows, seq_len, val_len, seq_broadcast_1d, right, out_int32); break;
        case I32: searchsorted_kernel<int32_t><<<blocks, 256, 0, s>>>((const int32_t*)seq, (const int32_t*)vals, o64, o32, num_rows, seq_len, val_len, seq_broadcast_1d, right, out_int32); break;
        default: return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_bincount_int(const void* self, int64_t* out, int dtype, int64_t n, int64_t bins,
                         musaStream_t s) {
    if (n == 0) return 0;
    int blocks = static_cast<int>((n + 255) / 256);
    switch (dtype) {
        case I64: bincount_int_kernel<int64_t><<<blocks, 256, 0, s>>>((const int64_t*)self, out, n, bins); break;
        case I32: bincount_int_kernel<int32_t><<<blocks, 256, 0, s>>>((const int32_t*)self, out, n, bins); break;
        default: return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

} // extern "C"
