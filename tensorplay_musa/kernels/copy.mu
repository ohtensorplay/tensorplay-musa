// Fill, strided copy and dtype conversion: the kernels every other kernel of
// the backend and the host fallback is built on.

#include "device.h"

namespace tpm {

struct FillValue {
    double f;
    int64_t i;
};

template <typename T>
__global__ void fill_kernel(void* __restrict__ dst, FillValue value, int64_t n) {
    const int64_t stride = global_stride_1d();
    const int64_t tid = global_idx_1d();
    T* __restrict__ out = static_cast<T*>(dst);
    const T v = Scalar<T>::from(static_cast<float>(value.f));
    constexpr int VEC = VecWidth128<T>::value;
    if constexpr (VEC > 1) {
        if (is_aligned_16(out)) {
            Pack<T, VEC> pv;
#pragma unroll
            for (int k = 0; k < VEC; ++k) pv.v[k] = v;
            const int64_t nv = n / VEC;
            auto* __restrict__ op = reinterpret_cast<Pack<T, VEC>*>(out);
            for (int64_t idx = tid; idx < nv; idx += stride) op[idx] = pv;
            for (int64_t i = nv * VEC + tid; i < n; i += stride) out[i] = v;
            return;
        }
    }
    for (int64_t i = tid; i < n; i += stride) out[i] = v;
}

template <typename T>
__global__ void arange_kernel(void* __restrict__ dst, double start_f, double step_f,
                              int64_t start_i, int64_t step_i, int64_t n) {
    const int64_t stride = global_stride_1d();
    T* __restrict__ out = static_cast<T*>(dst);
    for (int64_t i = global_idx_1d(); i < n; i += stride) {
        if constexpr (std::is_same_v<T, int64_t> || std::is_same_v<T, int32_t> ||
                      std::is_same_v<T, int16_t> || std::is_same_v<T, int8_t> ||
                      std::is_same_v<T, uint8_t>) {
            out[i] = static_cast<T>(start_i + i * step_i);
        } else if constexpr (std::is_same_v<T, double>) {
            out[i] = start_f + static_cast<double>(i) * step_f;
        } else {
            out[i] = Scalar<T>::from(static_cast<float>(start_f + static_cast<double>(i) * step_f));
        }
    }
}

// Integer dtypes take the exact integer payload.
template <>
__global__ void fill_kernel<int64_t>(void* dst, FillValue value, int64_t n) {
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        Scalar<int64_t>::store(static_cast<char*>(dst) + i * sizeof(int64_t), value.i);
    }
}

template <>
__global__ void fill_kernel<int32_t>(void* dst, FillValue value, int64_t n) {
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        Scalar<int32_t>::store(static_cast<char*>(dst) + i * sizeof(int32_t),
                               static_cast<int32_t>(value.i));
    }
}

template <>
__global__ void fill_kernel<int16_t>(void* dst, FillValue value, int64_t n) {
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        Scalar<int16_t>::store(static_cast<char*>(dst) + i * sizeof(int16_t),
                               static_cast<int16_t>(value.i));
    }
}

template <>
__global__ void fill_kernel<int8_t>(void* dst, FillValue value, int64_t n) {
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        Scalar<int8_t>::store(static_cast<char*>(dst) + i, static_cast<int8_t>(value.i));
    }
}

template <>
__global__ void fill_kernel<uint8_t>(void* dst, FillValue value, int64_t n) {
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        Scalar<uint8_t>::store(static_cast<char*>(dst) + i,
                               static_cast<uint8_t>(value.i));
    }
}

template <>
__global__ void fill_kernel<bool>(void* dst, FillValue value, int64_t n) {
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        *static_cast<bool*>(static_cast<void*>(static_cast<char*>(dst) + i)) = value.i != 0;
    }
}

// Shared-memory 32x32 (+1 bank-conflict-free) tiled transpose for batched 2D
// contiguous-output transposes: src has shape [B, cols, rows] (read coalesced)
// and dst has shape [B, rows, cols] (written coalesced).
template <typename T>
__global__ void transpose_tiled_kernel(const T* __restrict__ src, T* __restrict__ dst,
                                       int64_t batches, int64_t rows, int64_t cols) {
    __shared__ T tile[32][33];
    const int64_t b = blockIdx.z;
    if (b >= batches) return;
    const int64_t bx = static_cast<int64_t>(blockIdx.x) * 32;
    const int64_t by = static_cast<int64_t>(blockIdx.y) * 32;
    const T* s_base = src + b * rows * cols;
    T* d_base = dst + b * rows * cols;

    // Coalesced read from src[by + j, bx + tx] where src has stride (rows, 1) -> [cols, rows]
    const int64_t sx = bx + threadIdx.x;
    for (int j = 0; j < 32; j += 8) {
        const int64_t sy = by + threadIdx.y + j;
        if (sx < rows && sy < cols) {
            tile[threadIdx.y + j][threadIdx.x] = s_base[sy * rows + sx];
        }
    }
    __syncthreads();

    // Coalesced write to dst[bx + j, by + tx] where dst has shape [rows, cols]
    const int64_t dx = by + threadIdx.x;
    for (int j = 0; j < 32; j += 8) {
        const int64_t dy = bx + threadIdx.y + j;
        if (dy < rows && dx < cols) {
            d_base[dy * cols + dx] = tile[threadIdx.x][threadIdx.y + j];
        }
    }
}

inline bool is_batched_transpose_2d(const Geo& g, int64_t* batches, int64_t* rows, int64_t* cols) {
    if (g.nd < 2) return false;
    const int r = g.nd - 2;
    const int c = g.nd - 1;
    const int64_t R = g.sizes[r];
    const int64_t C = g.sizes[c];
    if (R < 32 || C < 32) return false;
    if (g.c_stride[c] != 1 || g.c_stride[r] != C) return false;
    if (g.a_stride[r] != 1 || g.a_stride[c] != R) return false;
    int64_t expected = R * C;
    int64_t b = 1;
    for (int d = r - 1; d >= 0; --d) {
        if (g.c_stride[d] != expected || g.a_stride[d] != expected) return false;
        b *= g.sizes[d];
        expected *= g.sizes[d];
    }
    if (b > 65535) return false;
    *batches = b;
    *rows = R;
    *cols = C;
    return true;
}

// Zero-division 4D inner-contiguous copy (e.g. [B, H, S, D] <-> [B, S, H, D]
// attention transposes and QKV unbind slices): trailing dim is copied via
// 128-bit Pack<T, VEC> loads/stores with zero integer divisions.
template <typename T>
__global__ void copy_inner_contig_4d_kernel(const T* __restrict__ src, T* __restrict__ dst,
                                            int64_t d0, int64_t d1, int64_t d2, int64_t inner,
                                            int64_t sa0, int64_t sa1, int64_t sa2, int64_t sc0,
                                            int64_t sc1, int64_t sc2) {
    constexpr int VEC = VecWidth128<T>::value;
    const int64_t i2_step = static_cast<int64_t>(gridDim.x) * blockDim.y;
    const int64_t i2_0 = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    const int64_t v = threadIdx.x;
    const int64_t inner_vec = inner / VEC;

    for (int64_t i0 = blockIdx.z; i0 < d0; i0 += gridDim.z) {
        const int64_t a0 = i0 * sa0;
        const int64_t c0 = i0 * sc0;
        for (int64_t i1 = blockIdx.y; i1 < d1; i1 += gridDim.y) {
            const int64_t a01 = a0 + i1 * sa1;
            const int64_t c01 = c0 + i1 * sc1;
            for (int64_t i2 = i2_0; i2 < d2; i2 += i2_step) {
                const auto* __restrict__ sp =
                    reinterpret_cast<const Pack<T, VEC>*>(src + a01 + i2 * sa2);
                auto* __restrict__ dp =
                    reinterpret_cast<Pack<T, VEC>*>(dst + c01 + i2 * sc2);
                if (v < inner_vec) {
                    dp[v] = sp[v];
                }
            }
        }
    }
}

// General N-D inner-contiguous copy (nd >= 2, a_stride[nd-1] == 1, c_stride[nd-1] == 1):
// decodes outer coordinates ONCE per row instead of once per element and streams
// the contiguous trailing dimension with 128-bit Pack<T, VEC> loads/stores.
template <typename T>
__global__ void copy_inner_contig_nd_kernel(Geo g, const T* __restrict__ src, T* __restrict__ dst,
                                            int64_t outer_rows, int64_t inner, int vec_ok) {
    constexpr int VEC = VecWidth128<T>::value;
    const int outer_nd = g.nd - 1;
    const int64_t c0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t cstep = static_cast<int64_t>(gridDim.x) * blockDim.x;

    for (int64_t r = blockIdx.y; r < outer_rows; r += gridDim.y) {
        int64_t rem = r;
        int64_t a_off = 0;
        int64_t c_off = 0;
        for (int d = outer_nd - 1; d >= 0; --d) {
            const int64_t sz = g.sizes[d];
            const int64_t coord = rem % sz;
            rem /= sz;
            a_off += coord * g.a_stride[d];
            c_off += coord * g.c_stride[d];
        }
        if constexpr (VEC > 1) {
            if (vec_ok) {
                const int64_t ivec = inner / VEC;
                const auto* __restrict__ sp = reinterpret_cast<const Pack<T, VEC>*>(src + a_off);
                auto* __restrict__ dp = reinterpret_cast<Pack<T, VEC>*>(dst + c_off);
                for (int64_t v = c0; v < ivec; v += cstep) dp[v] = sp[v];
                continue;
            }
        }
        const T* __restrict__ sr = src + a_off;
        T* __restrict__ dr = dst + c_off;
        for (int64_t c = c0; c < inner; c += cstep) dr[c] = sr[c];
    }
}

template <typename T>
__global__ void copy_strided_kernel(Geo g, void* dst, const void* src) {
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < g.n;
         i += stride) {
        const int64_t di = geo_offset(g, i, g.c_stride);
        const int64_t si = geo_offset(g, i, g.a_stride);
        Scalar<T>::store(static_cast<char*>(dst) + di * sizeof(T),
                         Scalar<T>::load(static_cast<const char*>(src) + si * sizeof(T)));
    }
}

// Same-dtype strided copy: the elements are moved as bytes, so a dtype the
// scalar helpers do not name still copies.
__global__ void copy_bytes_kernel(Geo g, char* dst, const char* src, int elem) {
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < g.n;
         i += stride) {
        const int64_t di = geo_offset(g, i, g.c_stride) * elem;
        const int64_t si = geo_offset(g, i, g.a_stride) * elem;
        for (int b = 0; b < elem; ++b) dst[di + b] = src[si + b];
    }
}

template <typename Src, typename Dst>
__global__ void cast_contig_kernel(void* __restrict__ dst, const void* __restrict__ src,
                                   int64_t n) {
    const int64_t stride = global_stride_1d();
    const Src* __restrict__ in = static_cast<const Src*>(src);
    Dst* __restrict__ out = static_cast<Dst*>(dst);
    for (int64_t i = global_idx_1d(); i < n; i += stride) {
        if constexpr (std::is_same_v<Src, double> && std::is_same_v<Dst, double>) {
            out[i] = in[i];
        } else if constexpr (std::is_integral_v<Src> && std::is_integral_v<Dst> &&
                             !std::is_same_v<Dst, bool>) {
            out[i] = static_cast<Dst>(in[i]);
        } else if constexpr (std::is_same_v<Dst, bool>) {
            out[i] = (Scalar<Src>::to_float(in[i]) != 0.0f);
        } else {
            out[i] = Scalar<Dst>::from(Scalar<Src>::to_float(in[i]));
        }
    }
}

template <typename Src, typename Dst>
__global__ void cast_strided_kernel(Geo g, void* dst, const void* src) {
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < g.n;
         i += stride) {
        const int64_t di = geo_offset(g, i, g.c_stride);
        const int64_t si = geo_offset(g, i, g.a_stride);
        const float value =
            Scalar<Src>::to_float(Scalar<Src>::load(static_cast<const char*>(src) + si *
                                                    sizeof(Src)));
        Scalar<Dst>::store(static_cast<char*>(dst) + di * sizeof(Dst), Scalar<Dst>::from(value));
    }
}

} // namespace tpm

using namespace tpm;

#define TP_FILL_CASE(name, type)                                                   \
    case name:                                                                     \
        fill_kernel<type><<<grid, block, 0, s>>>(dst, value, n);                    \
        break;

extern "C" int tp_musa_fill(void* dst, int dtype, double f, int64_t i, int64_t n,
                            musaStream_t s) {
    if (n == 0) return 0;
    const FillValue value{f, i};
    const int block = 256;
    const unsigned int grid = safe_grid_1d(n, block, 65535);
    switch (dtype) {
        TP_FILL_CASE(F32, float)
        TP_FILL_CASE(F64, double)
        TP_FILL_CASE(F16, __half)
        TP_FILL_CASE(BF16, __mt_bfloat16)
        TP_FILL_CASE(I32, int32_t)
        TP_FILL_CASE(I64, int64_t)
        TP_FILL_CASE(I16, int16_t)
        TP_FILL_CASE(I8, int8_t)
        TP_FILL_CASE(U8, uint8_t)
        TP_FILL_CASE(BOOL, bool)
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

#define TP_ARANGE_CASE(name, type)                                                       \
    case name:                                                                           \
        arange_kernel<type><<<grid, block, 0, s>>>(dst, start_f, step_f, start_i,        \
                                                   step_i, n);                           \
        break;

extern "C" int tp_musa_arange(void* dst, int dtype, double start_f, double step_f,
                              int64_t start_i, int64_t step_i, int64_t n, musaStream_t s) {
    if (n <= 0) return 0;
    const int block = 256;
    const unsigned int grid = safe_grid_1d(n, block, 65535);
    switch (dtype) {
        TP_ARANGE_CASE(F32, float)
        TP_ARANGE_CASE(F64, double)
        TP_ARANGE_CASE(F16, __half)
        TP_ARANGE_CASE(BF16, __mt_bfloat16)
        TP_ARANGE_CASE(I64, int64_t)
        TP_ARANGE_CASE(I32, int32_t)
        TP_ARANGE_CASE(I16, int16_t)
        TP_ARANGE_CASE(I8, int8_t)
        TP_ARANGE_CASE(U8, uint8_t)
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

#define TP_COPY_CASE(name, type)                                                   \
    case name:                                                                     \
        copy_strided_kernel<type><<<grid, block, 0, s>>>(g, dst, src);              \
        break;

extern "C" int tp_musa_copy_strided(void* dst, const void* src, int dtype, Geo g,
                                    musaStream_t s) {
    if (g.n == 0) return 0;
    int64_t tb = 0, tr = 0, tc = 0;
    if (is_batched_transpose_2d(g, &tb, &tr, &tc)) {
        dim3 block(32, 8, 1);
        dim3 grid(static_cast<unsigned>((tr + 31) / 32), static_cast<unsigned>((tc + 31) / 32),
                  static_cast<unsigned>(tb));
        switch (dtype) {
            case F32:
            case I32:
                transpose_tiled_kernel<uint32_t><<<grid, block, 0, s>>>(
                    static_cast<const uint32_t*>(src), static_cast<uint32_t*>(dst), tb, tr, tc);
                return static_cast<int>(musaGetLastError());
            case F16:
            case BF16:
            case I16:
                transpose_tiled_kernel<uint16_t><<<grid, block, 0, s>>>(
                    static_cast<const uint16_t*>(src), static_cast<uint16_t*>(dst), tb, tr, tc);
                return static_cast<int>(musaGetLastError());
            case F64:
            case I64:
                transpose_tiled_kernel<uint64_t><<<grid, block, 0, s>>>(
                    static_cast<const uint64_t*>(src), static_cast<uint64_t*>(dst), tb, tr, tc);
                return static_cast<int>(musaGetLastError());
            default:
                break;
        }
    }

    // Fast 128-bit vectorized inner-contiguous copy when trailing axis is contiguous
    // in both src and dst (covers 4D attention [B,H,S,D]<->[B,S,H,D] transposes,
    // QKV unbind slices, and leading-dim broadcasts).
    if (g.nd >= 2 && g.a_stride[g.nd - 1] == 1 && g.c_stride[g.nd - 1] == 1 &&
        g.sizes[g.nd - 1] >= 8) {
        const int64_t inner = g.sizes[g.nd - 1];
        const int64_t outer_rows = g.n / inner;
        auto dispatch_inner = [&](auto tag) -> int {
            using T = decltype(tag);
            constexpr int VEC = VecWidth128<T>::value;
            bool vec_ok = (VEC > 1) && ((inner % VEC) == 0) && is_aligned_16(src) &&
                          is_aligned_16(dst);
            if (vec_ok) {
                for (int d = 0; d < g.nd - 1; ++d) {
                    if ((g.a_stride[d] % VEC) != 0 || (g.c_stride[d] % VEC) != 0) {
                        vec_ok = false;
                        break;
                    }
                }
            }
            // Dedicated zero-division 4D fast path (B, H/S, S/H, D).
            if constexpr (VEC > 1) {
                const int64_t ivec = inner / VEC;
                if (vec_ok && g.nd == 4 && ivec >= 1 && ivec <= 256) {
                    const int v_per_row = static_cast<int>(ivec);
                    const int rows_per_blk = (256 / v_per_row) > 0 ? (256 / v_per_row) : 1;
                    dim3 block(static_cast<unsigned int>(v_per_row),
                               static_cast<unsigned int>(rows_per_blk), 1);
                    const int64_t gx64 = (g.sizes[2] + rows_per_blk - 1) / rows_per_blk;
                    dim3 grid(static_cast<unsigned int>(gx64 < 65535 ? gx64 : 65535),
                              static_cast<unsigned int>(g.sizes[1] < 65535 ? g.sizes[1] : 65535),
                              static_cast<unsigned int>(g.sizes[0] < 65535 ? g.sizes[0] : 65535));
                    copy_inner_contig_4d_kernel<T><<<grid, block, 0, s>>>(
                        static_cast<const T*>(src), static_cast<T*>(dst), g.sizes[0], g.sizes[1],
                        g.sizes[2], inner, g.a_stride[0], g.a_stride[1], g.a_stride[2],
                        g.c_stride[0], g.c_stride[1], g.c_stride[2]);
                    return 0;
                }
            }
            const int64_t cwork = vec_ok ? (inner / VEC) : inner;
            const int blk = static_cast<int>(cwork < 256 ? ((cwork + 31) & ~31LL) : 256);
            const int block_x = blk > 0 ? blk : 32;
            const unsigned int gx = safe_grid_1d(cwork, block_x, 65535);
            const unsigned int gy =
                static_cast<unsigned int>(outer_rows < 65535 ? outer_rows : 65535);
            dim3 grid(gx, gy, 1);
            copy_inner_contig_nd_kernel<T><<<grid, block_x, 0, s>>>(
                g, static_cast<const T*>(src), static_cast<T*>(dst), outer_rows, inner,
                vec_ok ? 1 : 0);
            return 0;
        };
        int rc = 1;
        switch (dtype) {
            case F32:
            case I32: rc = dispatch_inner(uint32_t{}); break;
            case F16:
            case BF16:
            case I16: rc = dispatch_inner(uint16_t{}); break;
            case F64:
            case I64: rc = dispatch_inner(uint64_t{}); break;
            case I8:
            case U8:
            case BOOL: rc = dispatch_inner(uint8_t{}); break;
            default: break;
        }
        if (rc == 0) return static_cast<int>(musaGetLastError());
    }

    const int block = 256;
    const unsigned int grid = safe_grid_1d(g.n, block, 65535);
    switch (dtype) {
        TP_COPY_CASE(F32, float)
        TP_COPY_CASE(F64, double)
        TP_COPY_CASE(F16, __half)
        TP_COPY_CASE(BF16, __mt_bfloat16)
        TP_COPY_CASE(I32, int32_t)
        TP_COPY_CASE(I64, int64_t)
        TP_COPY_CASE(I16, int16_t)
        TP_COPY_CASE(I8, int8_t)
        TP_COPY_CASE(U8, uint8_t)
        TP_COPY_CASE(BOOL, bool)
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}

#define TP_CAST_ROW(src_code, src_type)                                            \
    case src_code: {                                                               \
        switch (dst_dtype) {                                                       \
            case F32: cast_strided_kernel<src_type, float><<<grid, block, 0, s>>>( \
                          g, dst, src);                                                                      \
                break;                                                                                 \
            case F64: cast_strided_kernel<src_type, double><<<grid, block, 0, s>>>(                     \
                          g, dst, src);                                                                      \
                break;                                                                                 \
            case F16: cast_strided_kernel<src_type, __half><<<grid, block, 0, s>>>(                     \
                          g, dst, src);                                                                      \
                break;                                                                                 \
            case BF16: cast_strided_kernel<src_type, __mt_bfloat16><<<grid, block, 0, s>>>(             \
                          g, dst, src);                                                                      \
                break;                                                                                 \
            case I32: cast_strided_kernel<src_type, int32_t><<<grid, block, 0, s>>>(                    \
                          g, dst, src);                                                                      \
                break;                                                                                 \
            case I64: cast_strided_kernel<src_type, int64_t><<<grid, block, 0, s>>>(                    \
                          g, dst, src);                                                                      \
                break;                                                                                 \
            case I16: cast_strided_kernel<src_type, int16_t><<<grid, block, 0, s>>>(                    \
                          g, dst, src);                                                                      \
                break;                                                                                 \
            case I8: cast_strided_kernel<src_type, int8_t><<<grid, block, 0, s>>>(                      \
                          g, dst, src);                                                                      \
                break;                                                                                 \
            case U8: cast_strided_kernel<src_type, uint8_t><<<grid, block, 0, s>>>(                     \
                          g, dst, src);                                                                      \
                break;                                                                                 \
            case BOOL: cast_strided_kernel<src_type, bool><<<grid, block, 0, s>>>(                      \
                          g, dst, src);                                                                      \
                break;                                                                                 \
            default: return 1;                                                                         \
        }                                                                                              \
        break;                                                                                         \
    }

#define TP_CAST_CONTIG_ROW(src_code, src_type)                                      \
    case src_code: {                                                                \
        switch (dst_dtype) {                                                        \
            case F32: cast_contig_kernel<src_type, float><<<grid, block, 0, s>>>(   \
                          dst, src, g.n); break;                                    \
            case F64: cast_contig_kernel<src_type, double><<<grid, block, 0, s>>>(  \
                          dst, src, g.n); break;                                    \
            case F16: cast_contig_kernel<src_type, __half><<<grid, block, 0, s>>>(  \
                          dst, src, g.n); break;                                    \
            case BF16: cast_contig_kernel<src_type, __mt_bfloat16><<<grid, block, 0, s>>>( \
                          dst, src, g.n); break;                                    \
            case I32: cast_contig_kernel<src_type, int32_t><<<grid, block, 0, s>>>( \
                          dst, src, g.n); break;                                    \
            case I64: cast_contig_kernel<src_type, int64_t><<<grid, block, 0, s>>>( \
                          dst, src, g.n); break;                                    \
            case I16: cast_contig_kernel<src_type, int16_t><<<grid, block, 0, s>>>( \
                          dst, src, g.n); break;                                    \
            case I8: cast_contig_kernel<src_type, int8_t><<<grid, block, 0, s>>>(   \
                          dst, src, g.n); break;                                    \
            case U8: cast_contig_kernel<src_type, uint8_t><<<grid, block, 0, s>>>(  \
                          dst, src, g.n); break;                                    \
            case BOOL: cast_contig_kernel<src_type, bool><<<grid, block, 0, s>>>(   \
                          dst, src, g.n); break;                                    \
            default: return 1;                                                      \
        }                                                                           \
        break;                                                                      \
    }

extern "C" int tp_musa_cast(void* dst, int dst_dtype, const void* src, int src_dtype, Geo g,
                            musaStream_t s) {
    if (g.n == 0) return 0;
    const int block = 256;
    const unsigned int grid = safe_grid_1d(g.n, block, 65535);
    bool is_contig = true;
    int64_t expected = 1;
    for (int d = g.nd - 1; d >= 0; --d) {
        if (g.sizes[d] > 1) {
            if (g.a_stride[d] != expected || g.c_stride[d] != expected) {
                is_contig = false;
                break;
            }
            expected *= g.sizes[d];
        }
    }
    if (is_contig) {
        switch (src_dtype) {
            TP_CAST_CONTIG_ROW(F32, float)
            TP_CAST_CONTIG_ROW(F64, double)
            TP_CAST_CONTIG_ROW(F16, __half)
            TP_CAST_CONTIG_ROW(BF16, __mt_bfloat16)
            TP_CAST_CONTIG_ROW(I32, int32_t)
            TP_CAST_CONTIG_ROW(I64, int64_t)
            TP_CAST_CONTIG_ROW(I16, int16_t)
            TP_CAST_CONTIG_ROW(I8, int8_t)
            TP_CAST_CONTIG_ROW(U8, uint8_t)
            TP_CAST_CONTIG_ROW(BOOL, bool)
            default: return 1;
        }
        return static_cast<int>(musaGetLastError());
    }
    switch (src_dtype) {
        TP_CAST_ROW(F32, float)
        TP_CAST_ROW(F64, double)
        TP_CAST_ROW(F16, __half)
        TP_CAST_ROW(BF16, __mt_bfloat16)
        TP_CAST_ROW(I32, int32_t)
        TP_CAST_ROW(I64, int64_t)
        TP_CAST_ROW(I16, int16_t)
        TP_CAST_ROW(I8, int8_t)
        TP_CAST_ROW(U8, uint8_t)
        TP_CAST_ROW(BOOL, bool)
        default: return 1;
    }
    return static_cast<int>(musaGetLastError());
}