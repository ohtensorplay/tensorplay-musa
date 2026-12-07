// Fill, strided copy and dtype conversion: the kernels every other kernel of
// the backend and the host fallback is built on.

#include "device.h"

namespace tpm {

struct FillValue {
    double f;
    int64_t i;
};

template <typename T>
__global__ void fill_kernel(void* dst, FillValue value, int64_t n) {
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        Scalar<T>::store(static_cast<char*>(dst) + i * sizeof(T), Scalar<T>::from(
            static_cast<float>(value.f)));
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
    const int grid = static_cast<int>((n + block - 1) / block < 4096 ? (n + block - 1) / block
                                                                     : 4096);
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
    const int block = 256;
    const int grid = static_cast<int>((g.n + block - 1) / block < 4096
                                          ? (g.n + block - 1) / block
                                          : 4096);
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

extern "C" int tp_musa_cast(void* dst, int dst_dtype, const void* src, int src_dtype, Geo g,
                            musaStream_t s) {
    if (g.n == 0) return 0;
    const int block = 256;
    const int grid = static_cast<int>((g.n + block - 1) / block < 4096
                                          ? (g.n + block - 1) / block
                                          : 4096);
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