// Native MUSA device kernels for NN layers (embedding, NLL loss 1D/2D,
// silu/gelu/softmax backward, upsample nearest/bilinear 2D) and core tensor
// ops (cat, clamp, pow, tril/triu, flip, roll, constant_pad_nd).

#include <cmath>
#include <cstdint>

#include "device.h"

namespace {

using namespace tpm;

inline int grid_for(int64_t n, int block = 256) {
    return static_cast<int>((n + block - 1) / block);
}

// Generic atomicAdd supporting float, double, __half, __mt_bfloat16 via CAS fallback.
__device__ __forceinline__ void atomic_add_f32(float* addr, float val) { atomicAdd(addr, val); }

__device__ __forceinline__ void atomic_add_f64(double* addr, double val) {
    unsigned long long* ull = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *ull, assumed;
    do {
        assumed = old;
        double next = __longlong_as_double(assumed) + val;
        old = atomicCAS(ull, assumed, __double_as_longlong(next));
    } while (assumed != old);
}

template <typename HalfT>
__device__ __forceinline__ void atomic_add_16(HalfT* addr, float val) {
    uintptr_t a = reinterpret_cast<uintptr_t>(addr);
    uint32_t* aligned = reinterpret_cast<uint32_t*>(a & ~uintptr_t(3));
    const bool high = (a & 2) != 0;
    uint32_t old = *aligned, assumed;
    do {
        assumed = old;
        uint16_t raw = high ? static_cast<uint16_t>(assumed >> 16)
                            : static_cast<uint16_t>(assumed & 0xFFFFu);
        HalfT h;
        *reinterpret_cast<uint16_t*>(&h) = raw;
        float cur = Scalar<HalfT>::to_float(h);
        HalfT updated = Scalar<HalfT>::from(cur + val);
        uint16_t new_raw = *reinterpret_cast<const uint16_t*>(&updated);
        uint32_t next = high ? ((assumed & 0x0000FFFFu) | (static_cast<uint32_t>(new_raw) << 16))
                             : ((assumed & 0xFFFF0000u) | static_cast<uint32_t>(new_raw));
        old = atomicCAS(aligned, assumed, next);
    } while (assumed != old);
}

template <typename T>
__device__ __forceinline__ void atomic_add_val(T* addr, float val);
template <>
__device__ __forceinline__ void atomic_add_val<float>(float* addr, float val) {
    atomic_add_f32(addr, val);
}
template <>
__device__ __forceinline__ void atomic_add_val<double>(double* addr, float val) {
    atomic_add_f64(addr, static_cast<double>(val));
}
template <>
__device__ __forceinline__ void atomic_add_val<__half>(__half* addr, float val) {
    atomic_add_16(addr, val);
}
template <>
__device__ __forceinline__ void atomic_add_val<__mt_bfloat16>(__mt_bfloat16* addr, float val) {
    atomic_add_16(addr, val);
}

// ---------------------------------------------------------------------------
// Embedding forward & backward
// ---------------------------------------------------------------------------

template <typename T, typename IdxT>
__global__ void embedding_fwd_kernel(const T* __restrict__ weight, const IdxT* __restrict__ indices,
                                     T* __restrict__ out, int64_t num_indices, int64_t dim,
                                     int64_t num_weights) {
    const int64_t total = num_indices * dim;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    const int64_t row = tid / dim;
    const int64_t col = tid % dim;
    int64_t idx = static_cast<int64_t>(indices[row]);
    if (idx < 0) idx += num_weights;
    if (idx >= 0 && idx < num_weights) {
        out[tid] = weight[idx * dim + col];
    }
}

template <typename IdxT>
__global__ void embedding_freq_kernel(const IdxT* __restrict__ indices, int32_t* __restrict__ freq,
                                      int64_t num_indices, int64_t num_weights,
                                      int64_t padding_idx) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= num_indices) return;
    int64_t idx = static_cast<int64_t>(indices[tid]);
    if (idx < 0) idx += num_weights;
    if (idx >= 0 && idx < num_weights && idx != padding_idx) {
        atomicAdd(&freq[idx], 1);
    }
}

template <typename T, typename IdxT>
__global__ void embedding_bwd_kernel(const T* __restrict__ grad_out,
                                     const IdxT* __restrict__ indices, T* __restrict__ grad_weight,
                                     const int32_t* __restrict__ freq, int64_t num_indices,
                                     int64_t dim, int64_t num_weights, int64_t padding_idx) {
    const int64_t total = num_indices * dim;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    const int64_t row = tid / dim;
    const int64_t col = tid % dim;
    int64_t idx = static_cast<int64_t>(indices[row]);
    if (idx < 0) idx += num_weights;
    if (idx < 0 || idx >= num_weights || idx == padding_idx) return;
    float g = Scalar<T>::to_float(Scalar<T>::load(grad_out + tid));
    if (freq != nullptr) {
        int32_t f = freq[idx];
        if (f > 1) g /= static_cast<float>(f);
    }
    atomic_add_val(grad_weight + idx * dim + col, g);
}

// ---------------------------------------------------------------------------
// NLL Loss (1D/2D & spatial 2D)
// ---------------------------------------------------------------------------

template <typename T>
__global__ void nll_loss_fwd_none_kernel(const T* __restrict__ input,
                                         const int64_t* __restrict__ target,
                                         const T* __restrict__ weight, T* __restrict__ out,
                                         int64_t N, int64_t C, int64_t spatial,
                                         int64_t ignore_index) {
    const int64_t total = N * spatial;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    const int64_t n = tid / spatial;
    const int64_t s = tid % spatial;
    const int64_t t = target[tid];
    if (t == ignore_index || t < 0 || t >= C) {
        Scalar<T>::store(out + tid, Scalar<T>::from(0.0f));
        return;
    }
    float v = Scalar<T>::to_float(Scalar<T>::load(input + (n * C + t) * spatial + s));
    float w = weight != nullptr ? Scalar<T>::to_float(Scalar<T>::load(weight + t)) : 1.0f;
    Scalar<T>::store(out + tid, Scalar<T>::from(-v * w));
}

template <typename T>
__global__ void nll_loss_fwd_reduce_kernel(const T* __restrict__ input,
                                           const int64_t* __restrict__ target,
                                           const T* __restrict__ weight, float* __restrict__ sum_loss,
                                           float* __restrict__ sum_weight, int64_t N, int64_t C,
                                           int64_t spatial, int64_t ignore_index) {
    __shared__ float s_loss[256];
    __shared__ float s_w[256];
    const int64_t total = N * spatial;
    float l = 0.0f;
    float wsum = 0.0f;
    for (int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; tid < total;
         tid += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t n = tid / spatial;
        const int64_t s = tid % spatial;
        const int64_t t = target[tid];
        if (t == ignore_index || t < 0 || t >= C) continue;
        float v = Scalar<T>::to_float(Scalar<T>::load(input + (n * C + t) * spatial + s));
        float w = weight != nullptr ? Scalar<T>::to_float(Scalar<T>::load(weight + t)) : 1.0f;
        l += -v * w;
        wsum += w;
    }
    s_loss[threadIdx.x] = l;
    s_w[threadIdx.x] = wsum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_loss[threadIdx.x] += s_loss[threadIdx.x + stride];
            s_w[threadIdx.x] += s_w[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd(sum_loss, s_loss[0]);
        atomicAdd(sum_weight, s_w[0]);
    }
}

template <typename T>
__global__ void nll_loss_finalize_kernel(const float* __restrict__ sum_loss,
                                         const float* __restrict__ sum_weight,
                                         T* __restrict__ out, T* __restrict__ total_weight,
                                         int reduction) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        float sl = *sum_loss;
        float sw = *sum_weight;
        float res = (reduction == 1) ? (sw != 0.0f ? sl / sw : NAN) : sl;
        Scalar<T>::store(out, Scalar<T>::from(res));
        Scalar<T>::store(total_weight, Scalar<T>::from(sw));
    }
}

template <typename T>
__global__ void nll_loss_bwd_kernel(const T* __restrict__ grad_out,
                                    const int64_t* __restrict__ target,
                                    const T* __restrict__ weight,
                                    const T* __restrict__ total_weight,
                                    T* __restrict__ grad_in, int64_t N, int64_t C, int64_t spatial,
                                    int reduction, int64_t ignore_index) {
    const int64_t total = N * spatial;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    const int64_t n = tid / spatial;
    const int64_t s = tid % spatial;
    const int64_t t = target[tid];
    if (t == ignore_index || t < 0 || t >= C) return;
    float w = weight != nullptr ? Scalar<T>::to_float(Scalar<T>::load(weight + t)) : 1.0f;
    float g;
    if (reduction == 0) {
        g = Scalar<T>::to_float(Scalar<T>::load(grad_out + tid));
    } else if (reduction == 1) {
        float tw = Scalar<T>::to_float(Scalar<T>::load(total_weight));
        g = tw != 0.0f ? Scalar<T>::to_float(Scalar<T>::load(grad_out)) / tw : 0.0f;
    } else {
        g = Scalar<T>::to_float(Scalar<T>::load(grad_out));
    }
    Scalar<T>::store(grad_in + (n * C + t) * spatial + s, Scalar<T>::from(-g * w));
}

// ---------------------------------------------------------------------------

template <typename T>
__global__ void tri_kernel(const T* __restrict__ src, T* __restrict__ dst, int64_t batches,
                           int64_t rows, int64_t cols, int64_t diagonal, int upper) {
    const int64_t total = batches * rows * cols;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    const int64_t col = tid % cols;
    const int64_t row = (tid / cols) % rows;
    const bool keep = upper ? (col - row >= diagonal) : (col - row <= diagonal);
    dst[tid] = keep ? src[tid] : T(0);
}


template <typename T>
__global__ void flip_roll_kernel(const T* __restrict__ src, T* __restrict__ dst, NdInfo info,
                                 int is_roll) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= info.n) return;
    int64_t rem = tid;
    int64_t in_off = 0;
    for (int d = info.nd - 1; d >= 0; --d) {
        const int64_t sz = info.out_sizes[d];
        int64_t c = rem % sz;
        rem /= sz;
        if (is_roll) {
            int64_t s = info.shifts[d] % sz;
            c = (c - s) % sz;
            if (c < 0) c += sz;
        } else if ((info.flip_mask >> d) & 1) {
            c = sz - 1 - c;
        }
        in_off += c * info.in_strides[d];
    }
    dst[tid] = src[in_off];
}

template <typename T>
__global__ void constant_pad_kernel(const T* __restrict__ src, T* __restrict__ dst, NdInfo info,
                                    T pad_val) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= info.n) return;
    int64_t rem = tid;
    int64_t in_off = 0;
    bool in_bounds = true;
    for (int d = info.nd - 1; d >= 0; --d) {
        const int64_t sz = info.out_sizes[d];
        int64_t c = rem % sz;
        rem /= sz;
        int64_t ic = c - info.pad_left[d];
        if (ic < 0 || ic >= info.in_sizes[d]) {
            in_bounds = false;
            break;
        }
        in_off += ic * info.in_strides[d];
    }
    dst[tid] = in_bounds ? src[in_off] : pad_val;
}

// ---------------------------------------------------------------------------
// Upsample Nearest 2D & Bilinear 2D (Forward & Backward)
// ---------------------------------------------------------------------------

template <typename T>
__global__ void upsample_nearest2d_fwd_kernel(const T* __restrict__ src, T* __restrict__ dst,
                                              int64_t nc, int64_t ih, int64_t iw, int64_t oh,
                                              int64_t ow, float scale_h, float scale_w) {
    const int64_t total = nc * oh * ow;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    const int64_t x = tid % ow;
    const int64_t y = (tid / ow) % oh;
    const int64_t c = tid / (oh * ow);
    int64_t iy = static_cast<int64_t>(floorf(static_cast<float>(y) * scale_h));
    int64_t ix = static_cast<int64_t>(floorf(static_cast<float>(x) * scale_w));
    if (iy >= ih) iy = ih - 1;
    if (ix >= iw) ix = iw - 1;
    dst[tid] = src[(c * ih + iy) * iw + ix];
}

template <typename T>
__global__ void upsample_nearest2d_bwd_kernel(const T* __restrict__ dy, T* __restrict__ dx,
                                              int64_t nc, int64_t ih, int64_t iw, int64_t oh,
                                              int64_t ow, float scale_h, float scale_w) {
    const int64_t total = nc * oh * ow;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    const int64_t x = tid % ow;
    const int64_t y = (tid / ow) % oh;
    const int64_t c = tid / (oh * ow);
    int64_t iy = static_cast<int64_t>(floorf(static_cast<float>(y) * scale_h));
    int64_t ix = static_cast<int64_t>(floorf(static_cast<float>(x) * scale_w));
    if (iy >= ih) iy = ih - 1;
    if (ix >= iw) ix = iw - 1;
    float g = Scalar<T>::to_float(Scalar<T>::load(dy + tid));
    atomic_add_val(dx + (c * ih + iy) * iw + ix, g);
}

__device__ __forceinline__ float area_pixel_compute_source_index(float scale, int64_t dst_idx,
                                                                 int align_corners) {
    if (align_corners) return scale * static_cast<float>(dst_idx);
    float src_idx = scale * (static_cast<float>(dst_idx) + 0.5f) - 0.5f;
    return src_idx < 0.0f ? 0.0f : src_idx;
}

template <typename T>
__global__ void upsample_bilinear2d_fwd_kernel(const T* __restrict__ src, T* __restrict__ dst,
                                               int64_t nc, int64_t ih, int64_t iw, int64_t oh,
                                               int64_t ow, float rheight, float rwidth,
                                               int align_corners) {
    const int64_t total = nc * oh * ow;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    const int64_t w2 = tid % ow;
    const int64_t h2 = (tid / ow) % oh;
    const int64_t c = tid / (oh * ow);

    float h1r = area_pixel_compute_source_index(rheight, h2, align_corners);
    int64_t h1 = static_cast<int64_t>(h1r);
    int64_t h1p = (h1 < ih - 1) ? 1 : 0;
    float h1lambda = h1r - static_cast<float>(h1);
    float h0lambda = 1.0f - h1lambda;

    float w1r = area_pixel_compute_source_index(rwidth, w2, align_corners);
    int64_t w1 = static_cast<int64_t>(w1r);
    int64_t w1p = (w1 < iw - 1) ? 1 : 0;
    float w1lambda = w1r - static_cast<float>(w1);
    float w0lambda = 1.0f - w1lambda;

    const T* base = src + c * ih * iw;
    float v00 = Scalar<T>::to_float(Scalar<T>::load(base + h1 * iw + w1));
    float v01 = Scalar<T>::to_float(Scalar<T>::load(base + h1 * iw + w1 + w1p));
    float v10 = Scalar<T>::to_float(Scalar<T>::load(base + (h1 + h1p) * iw + w1));
    float v11 = Scalar<T>::to_float(Scalar<T>::load(base + (h1 + h1p) * iw + w1 + w1p));
    float val = h0lambda * (w0lambda * v00 + w1lambda * v01) +
                h1lambda * (w0lambda * v10 + w1lambda * v11);
    Scalar<T>::store(dst + tid, Scalar<T>::from(val));
}

template <typename T>
__global__ void upsample_bilinear2d_bwd_kernel(const T* __restrict__ dy, T* __restrict__ dx,
                                               int64_t nc, int64_t ih, int64_t iw, int64_t oh,
                                               int64_t ow, float rheight, float rwidth,
                                               int align_corners) {
    const int64_t total = nc * oh * ow;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    const int64_t w2 = tid % ow;
    const int64_t h2 = (tid / ow) % oh;
    const int64_t c = tid / (oh * ow);

    float h1r = area_pixel_compute_source_index(rheight, h2, align_corners);
    int64_t h1 = static_cast<int64_t>(h1r);
    int64_t h1p = (h1 < ih - 1) ? 1 : 0;
    float h1lambda = h1r - static_cast<float>(h1);
    float h0lambda = 1.0f - h1lambda;

    float w1r = area_pixel_compute_source_index(rwidth, w2, align_corners);
    int64_t w1 = static_cast<int64_t>(w1r);
    int64_t w1p = (w1 < iw - 1) ? 1 : 0;
    float w1lambda = w1r - static_cast<float>(w1);
    float w0lambda = 1.0f - w1lambda;

    float g = Scalar<T>::to_float(Scalar<T>::load(dy + tid));
    T* base = dx + c * ih * iw;
    atomic_add_val(base + h1 * iw + w1, h0lambda * w0lambda * g);
    atomic_add_val(base + h1 * iw + w1 + w1p, h0lambda * w1lambda * g);
    atomic_add_val(base + (h1 + h1p) * iw + w1, h1lambda * w0lambda * g);
    atomic_add_val(base + (h1 + h1p) * iw + w1 + w1p, h1lambda * w1lambda * g);
}

// ---------------------------------------------------------------------------
// Cat (single batched copy along concat axis)
// ---------------------------------------------------------------------------

template <typename T>
__global__ void cat_copy_kernel(const T* __restrict__ src, T* __restrict__ dst, int64_t outer,
                                int64_t src_dim, int64_t dst_dim, int64_t dst_off, int64_t inner) {
    const int64_t total = outer * src_dim * inner;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    const int64_t i = tid % inner;
    const int64_t d = (tid / inner) % src_dim;
    const int64_t o = tid / (src_dim * inner);
    dst[((o * dst_dim) + (dst_off + d)) * inner + i] = src[tid];
}


__device__ __forceinline__ float gs_unnormalize(float coord, int64_t size, int align_corners) {
    if (align_corners) return ((coord + 1.0f) * 0.5f) * static_cast<float>(size - 1);
    return ((coord + 1.0f) * static_cast<float>(size) - 1.0f) * 0.5f;
}

__device__ __forceinline__ float gs_unnormalize_grad_mult(int64_t size, int align_corners) {
    if (align_corners) return 0.5f * static_cast<float>(size - 1);
    return 0.5f * static_cast<float>(size);
}

__device__ __forceinline__ float gs_reflect(float x, float lo, float hi) {
    if (lo == hi) return lo;
    float span = hi - lo;
    float extra = 0.0f;
    if (x < lo) {
        extra = lo - x;
        int flips = static_cast<int>(floorf(extra / span));
        float rem = extra - flips * span;
        return (flips & 1) ? (hi - rem) : (lo + rem);
    }
    if (x > hi) {
        extra = x - hi;
        int flips = static_cast<int>(floorf(extra / span));
        float rem = extra - flips * span;
        return (flips & 1) ? (lo + rem) : (hi - rem);
    }
    return x;
}

__device__ __forceinline__ float gs_compute_coord(float coord, int64_t size, int pad_mode,
                                                  int align_corners) {
    coord = gs_unnormalize(coord, size, align_corners);
    if (pad_mode == 1) { // border
        coord = fminf(fmaxf(coord, 0.0f), static_cast<float>(size - 1));
    } else if (pad_mode == 2) { // reflection
        if (align_corners) coord = gs_reflect(coord, 0.0f, static_cast<float>(size - 1));
        else coord = gs_reflect(coord, -0.5f, static_cast<float>(size) - 0.5f);
        coord = fminf(fmaxf(coord, 0.0f), static_cast<float>(size - 1));
    }
    return coord;
}

template <typename T>
__global__ void grid_sampler_2d_fwd_kernel(const T* __restrict__ inp, const T* __restrict__ grid,
                                           T* __restrict__ out, int64_t N, int64_t C, int64_t IH,
                                           int64_t IW, int64_t OH, int64_t OW, int interp_mode,
                                           int pad_mode, int align_corners) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = N * OH * OW;
    if (idx >= total) return;
    int64_t ow = idx % OW;
    int64_t oh = (idx / OW) % OH;
    int64_t n = idx / (OH * OW);

    int64_t g_off = ((n * OH + oh) * OW + ow) * 2;
    float gx = Scalar<T>::to_float(grid[g_off]);
    float gy = Scalar<T>::to_float(grid[g_off + 1]);
    float ix = gs_compute_coord(gx, IW, pad_mode, align_corners);
    float iy = gs_compute_coord(gy, IH, pad_mode, align_corners);

    if (interp_mode == 1) { // nearest
        int64_t ix_n = static_cast<int64_t>(nearbyintf(ix));
        int64_t iy_n = static_cast<int64_t>(nearbyintf(iy));
        bool inb = (ix_n >= 0 && ix_n < IW && iy_n >= 0 && iy_n < IH);
        for (int64_t c = 0; c < C; ++c) {
            float v = inb ? Scalar<T>::to_float(inp[((n * C + c) * IH + iy_n) * IW + ix_n]) : 0.0f;
            out[((n * C + c) * OH + oh) * OW + ow] = Scalar<T>::from(v);
        }
    } else { // bilinear
        int64_t ix_nw = static_cast<int64_t>(floorf(ix));
        int64_t iy_nw = static_cast<int64_t>(floorf(iy));
        int64_t ix_ne = ix_nw + 1, iy_ne = iy_nw;
        int64_t ix_sw = ix_nw, iy_sw = iy_nw + 1;
        int64_t ix_se = ix_nw + 1, iy_se = iy_nw + 1;
        float nw = (ix_se - ix) * (iy_se - iy);
        float ne = (ix - ix_sw) * (iy_sw - iy);
        float sw = (ix_ne - ix) * (iy - iy_ne);
        float se = (ix - ix_nw) * (iy - iy_nw);
        for (int64_t c = 0; c < C; ++c) {
            const T* inp_nc = inp + (n * C + c) * IH * IW;
            float acc = 0.0f;
            if (iy_nw >= 0 && iy_nw < IH && ix_nw >= 0 && ix_nw < IW)
                acc += Scalar<T>::to_float(inp_nc[iy_nw * IW + ix_nw]) * nw;
            if (iy_ne >= 0 && iy_ne < IH && ix_ne >= 0 && ix_ne < IW)
                acc += Scalar<T>::to_float(inp_nc[iy_ne * IW + ix_ne]) * ne;
            if (iy_sw >= 0 && iy_sw < IH && ix_sw >= 0 && ix_sw < IW)
                acc += Scalar<T>::to_float(inp_nc[iy_sw * IW + ix_sw]) * sw;
            if (iy_se >= 0 && iy_se < IH && ix_se >= 0 && ix_se < IW)
                acc += Scalar<T>::to_float(inp_nc[iy_se * IW + ix_se]) * se;
            out[((n * C + c) * OH + oh) * OW + ow] = Scalar<T>::from(acc);
        }
    }
}

__global__ void grid_sampler_2d_bwd_f32_kernel(const float* __restrict__ go,
                                               const float* __restrict__ inp,
                                               const float* __restrict__ grid,
                                               float* __restrict__ gi, float* __restrict__ gg,
                                               int64_t N, int64_t C, int64_t IH, int64_t IW,
                                               int64_t OH, int64_t OW, int interp_mode,
                                               int pad_mode, int align_corners, int want_gi,
                                               int want_gg) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = N * OH * OW;
    if (idx >= total) return;
    int64_t ow = idx % OW;
    int64_t oh = (idx / OW) % OH;
    int64_t n = idx / (OH * OW);

    int64_t g_off = ((n * OH + oh) * OW + ow) * 2;
    float gx = grid[g_off];
    float gy = grid[g_off + 1];
    float ix_raw = gs_unnormalize(gx, IW, align_corners);
    float iy_raw = gs_unnormalize(gy, IH, align_corners);
    float gix_mult = gs_unnormalize_grad_mult(IW, align_corners);
    float giy_mult = gs_unnormalize_grad_mult(IH, align_corners);
    float ix = ix_raw;
    float iy = iy_raw;
    if (pad_mode == 1) {
        if (ix_raw < 0.0f || ix_raw > static_cast<float>(IW - 1)) gix_mult = 0.0f;
        if (iy_raw < 0.0f || iy_raw > static_cast<float>(IH - 1)) giy_mult = 0.0f;
        ix = fminf(fmaxf(ix_raw, 0.0f), static_cast<float>(IW - 1));
        iy = fminf(fmaxf(iy_raw, 0.0f), static_cast<float>(IH - 1));
    } else if (pad_mode == 2) {
        ix = gs_compute_coord(gx, IW, pad_mode, align_corners);
        iy = gs_compute_coord(gy, IH, pad_mode, align_corners);
    }

    if (interp_mode == 1) {
        int64_t ix_n = static_cast<int64_t>(nearbyintf(ix));
        int64_t iy_n = static_cast<int64_t>(nearbyintf(iy));
        if (want_gi && ix_n >= 0 && ix_n < IW && iy_n >= 0 && iy_n < IH) {
            for (int64_t c = 0; c < C; ++c) {
                float dy = go[((n * C + c) * OH + oh) * OW + ow];
                atomicAdd(&gi[((n * C + c) * IH + iy_n) * IW + ix_n], dy);
            }
        }
        if (want_gg) {
            gg[g_off] = 0.0f;
            gg[g_off + 1] = 0.0f;
        }
        return;
    }

    int64_t ix_nw = static_cast<int64_t>(floorf(ix));
    int64_t iy_nw = static_cast<int64_t>(floorf(iy));
    int64_t ix_ne = ix_nw + 1, iy_ne = iy_nw;
    int64_t ix_sw = ix_nw, iy_sw = iy_nw + 1;
    int64_t ix_se = ix_nw + 1, iy_se = iy_nw + 1;
    float nw = (ix_se - ix) * (iy_se - iy);
    float ne = (ix - ix_sw) * (iy_sw - iy);
    float sw = (ix_ne - ix) * (iy - iy_ne);
    float se = (ix - ix_nw) * (iy - iy_nw);

    float gix = 0.0f, giy = 0.0f;
    for (int64_t c = 0; c < C; ++c) {
        float dy = go[((n * C + c) * OH + oh) * OW + ow];
        const float* inp_nc = inp + (n * C + c) * IH * IW;
        float* gi_nc = want_gi ? (gi + (n * C + c) * IH * IW) : nullptr;
        if (iy_nw >= 0 && iy_nw < IH && ix_nw >= 0 && ix_nw < IW) {
            if (want_gi) atomicAdd(&gi_nc[iy_nw * IW + ix_nw], dy * nw);
            float v = inp_nc[iy_nw * IW + ix_nw];
            gix -= v * (iy_se - iy) * dy;
            giy -= v * (ix_se - ix) * dy;
        }
        if (iy_ne >= 0 && iy_ne < IH && ix_ne >= 0 && ix_ne < IW) {
            if (want_gi) atomicAdd(&gi_nc[iy_ne * IW + ix_ne], dy * ne);
            float v = inp_nc[iy_ne * IW + ix_ne];
            gix += v * (iy_sw - iy) * dy;
            giy -= v * (ix - ix_sw) * dy;
        }
        if (iy_sw >= 0 && iy_sw < IH && ix_sw >= 0 && ix_sw < IW) {
            if (want_gi) atomicAdd(&gi_nc[iy_sw * IW + ix_sw], dy * sw);
            float v = inp_nc[iy_sw * IW + ix_sw];
            gix -= v * (iy - iy_ne) * dy;
            giy += v * (ix_ne - ix) * dy;
        }
        if (iy_se >= 0 && iy_se < IH && ix_se >= 0 && ix_se < IW) {
            if (want_gi) atomicAdd(&gi_nc[iy_se * IW + ix_se], dy * se);
            float v = inp_nc[iy_se * IW + ix_se];
            gix += v * (iy - iy_nw) * dy;
            giy += v * (ix - ix_nw) * dy;
        }
    }
    if (want_gg) {
        gg[g_off] = gix * gix_mult;
        gg[g_off + 1] = giy * giy_mult;
    }
}


} // namespace

using namespace tpm;

extern "C" {


int tp_musa_embedding_fwd(const void* weight, const void* indices, void* out, int dtype,
                          int idx_dtype, int64_t num_indices, int64_t dim, int64_t num_weights,
                          musaStream_t s) {
    const int64_t total = num_indices * dim;
    if (total <= 0) return 0;
    const int blocks = grid_for(total);
    auto run = [&](auto tag) -> int {
        using T = decltype(tag);
        if (idx_dtype == I64) {
            embedding_fwd_kernel<T, int64_t><<<blocks, 256, 0, s>>>(
                static_cast<const T*>(weight), static_cast<const int64_t*>(indices),
                static_cast<T*>(out), num_indices, dim, num_weights);
            return 0;
        }
        if (idx_dtype == I32) {
            embedding_fwd_kernel<T, int32_t><<<blocks, 256, 0, s>>>(
                static_cast<const T*>(weight), static_cast<const int32_t*>(indices),
                static_cast<T*>(out), num_indices, dim, num_weights);
            return 0;
        }
        return -1;
    };
    int rc = -1;
    switch (dtype) {
        case F32: rc = run(float{}); break;
        case F16: rc = run(__half{}); break;
        case BF16: rc = run(__mt_bfloat16{}); break;
        case F64: rc = run(double{}); break;
        case I64: rc = run(int64_t{}); break;
        case I32: rc = run(int32_t{}); break;
        default: return -1;
    }
    return rc == 0 && musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_embedding_bwd(const void* grad_out, const void* indices, void* grad_weight,
                          void* freq_buf, int dtype, int idx_dtype, int64_t num_indices,
                          int64_t dim, int64_t num_weights, int64_t padding_idx,
                          int scale_by_freq, musaStream_t s) {
    const int64_t total = num_indices * dim;
    if (total <= 0) return 0;
    int32_t* freq = scale_by_freq ? static_cast<int32_t*>(freq_buf) : nullptr;
    if (freq != nullptr) {
        if (idx_dtype == I64) {
            embedding_freq_kernel<int64_t><<<grid_for(num_indices), 256, 0, s>>>(
                static_cast<const int64_t*>(indices), freq, num_indices, num_weights, padding_idx);
        } else {
            embedding_freq_kernel<int32_t><<<grid_for(num_indices), 256, 0, s>>>(
                static_cast<const int32_t*>(indices), freq, num_indices, num_weights, padding_idx);
        }
    }
    const int blocks = grid_for(total);
    auto run = [&](auto tag) -> int {
        using T = decltype(tag);
        if (idx_dtype == I64) {
            embedding_bwd_kernel<T, int64_t><<<blocks, 256, 0, s>>>(
                static_cast<const T*>(grad_out), static_cast<const int64_t*>(indices),
                static_cast<T*>(grad_weight), freq, num_indices, dim, num_weights, padding_idx);
            return 0;
        }
        if (idx_dtype == I32) {
            embedding_bwd_kernel<T, int32_t><<<blocks, 256, 0, s>>>(
                static_cast<const T*>(grad_out), static_cast<const int32_t*>(indices),
                static_cast<T*>(grad_weight), freq, num_indices, dim, num_weights, padding_idx);
            return 0;
        }
        return -1;
    };
    int rc = -1;
    switch (dtype) {
        case F32: rc = run(float{}); break;
        case F16: rc = run(__half{}); break;
        case BF16: rc = run(__mt_bfloat16{}); break;
        case F64: rc = run(double{}); break;
        default: return -1;
    }
    return rc == 0 && musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_nll_loss_fwd(const void* input, const void* target, const void* weight, void* out,
                         void* total_weight, void* scratch, int dtype, int64_t N, int64_t C,
                         int64_t spatial, int reduction, int64_t ignore_index, musaStream_t s) {
    const int64_t total = N * spatial;
    auto run = [&](auto tag) -> int {
        using T = decltype(tag);
        if (reduction == 0) {
            if (total > 0) {
                nll_loss_fwd_none_kernel<T><<<grid_for(total), 256, 0, s>>>(
                    static_cast<const T*>(input), static_cast<const int64_t*>(target),
                    static_cast<const T*>(weight), static_cast<T*>(out), N, C, spatial,
                    ignore_index);
            }
            return 0;
        }
        float* buf = static_cast<float*>(scratch);
        musaMemsetAsync(buf, 0, 2 * sizeof(float), s);
        if (total > 0) {
            int64_t b = (total + 255) / 256;
            int blocks = static_cast<int>(b < 1024 ? b : 1024);
            nll_loss_fwd_reduce_kernel<T><<<blocks, 256, 0, s>>>(
                static_cast<const T*>(input), static_cast<const int64_t*>(target),
                static_cast<const T*>(weight), buf, buf + 1, N, C, spatial, ignore_index);
        }
        nll_loss_finalize_kernel<T><<<1, 1, 0, s>>>(
            buf, buf + 1, static_cast<T*>(out), static_cast<T*>(total_weight), reduction);
        return 0;
    };
    int rc = -1;
    switch (dtype) {
        case F32: rc = run(float{}); break;
        case F16: rc = run(__half{}); break;
        case BF16: rc = run(__mt_bfloat16{}); break;
        case F64: rc = run(double{}); break;
        default: return -1;
    }
    return rc == 0 && musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_nll_loss_bwd(const void* grad_out, const void* target, const void* weight,
                         const void* total_weight, void* grad_in, int dtype, int64_t N, int64_t C,
                         int64_t spatial, int reduction, int64_t ignore_index, musaStream_t s) {
    const int64_t total = N * spatial;
    if (total <= 0) return 0;
    auto run = [&](auto tag) -> int {
        using T = decltype(tag);
        nll_loss_bwd_kernel<T><<<grid_for(total), 256, 0, s>>>(
            static_cast<const T*>(grad_out), static_cast<const int64_t*>(target),
            static_cast<const T*>(weight), static_cast<const T*>(total_weight),
            static_cast<T*>(grad_in), N, C, spatial, reduction, ignore_index);
        return 0;
    };
    int rc = -1;
    switch (dtype) {
        case F32: rc = run(float{}); break;
        case F16: rc = run(__half{}); break;
        case BF16: rc = run(__mt_bfloat16{}); break;
        case F64: rc = run(double{}); break;
        default: return -1;
    }
    return rc == 0 && musaGetLastError() == musaSuccess ? 0 : -1;
}


int tp_musa_tri(const void* src, void* dst, int dtype, int64_t batches, int64_t rows, int64_t cols,
                int64_t diagonal, int upper, musaStream_t s) {
    const int64_t total = batches * rows * cols;
    if (total <= 0) return 0;
    const int blocks = grid_for(total);
    switch (dtype) {
        case F32:
            tri_kernel<float><<<blocks, 256, 0, s>>>(
                static_cast<const float*>(src), static_cast<float*>(dst), batches, rows, cols,
                diagonal, upper);
            break;
        case F16:
            tri_kernel<uint16_t><<<blocks, 256, 0, s>>>(
                static_cast<const uint16_t*>(src), static_cast<uint16_t*>(dst), batches, rows,
                cols, diagonal, upper);
            break;
        case BF16:
            tri_kernel<uint16_t><<<blocks, 256, 0, s>>>(
                static_cast<const uint16_t*>(src), static_cast<uint16_t*>(dst), batches, rows,
                cols, diagonal, upper);
            break;
        case F64:
            tri_kernel<double><<<blocks, 256, 0, s>>>(
                static_cast<const double*>(src), static_cast<double*>(dst), batches, rows, cols,
                diagonal, upper);
            break;
        case I64:
            tri_kernel<int64_t><<<blocks, 256, 0, s>>>(
                static_cast<const int64_t*>(src), static_cast<int64_t*>(dst), batches, rows, cols,
                diagonal, upper);
            break;
        case I32:
            tri_kernel<int32_t><<<blocks, 256, 0, s>>>(
                static_cast<const int32_t*>(src), static_cast<int32_t*>(dst), batches, rows, cols,
                diagonal, upper);
            break;
        case BOOL:
        case U8:
        case I8:
            tri_kernel<uint8_t><<<blocks, 256, 0, s>>>(
                static_cast<const uint8_t*>(src), static_cast<uint8_t*>(dst), batches, rows, cols,
                diagonal, upper);
            break;
        default:
            return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_flip_roll(const void* src, void* dst, int dtype, NdInfo info, int is_roll,
                      musaStream_t s) {
    if (info.n <= 0) return 0;
    const int blocks = grid_for(info.n);
    switch (dtype) {
        case F32:
        case I32:
            flip_roll_kernel<uint32_t><<<blocks, 256, 0, s>>>(
                static_cast<const uint32_t*>(src), static_cast<uint32_t*>(dst), info, is_roll);
            break;
        case F16:
        case BF16:
        case I16:
            flip_roll_kernel<uint16_t><<<blocks, 256, 0, s>>>(
                static_cast<const uint16_t*>(src), static_cast<uint16_t*>(dst), info, is_roll);
            break;
        case F64:
        case I64:
            flip_roll_kernel<uint64_t><<<blocks, 256, 0, s>>>(
                static_cast<const uint64_t*>(src), static_cast<uint64_t*>(dst), info, is_roll);
            break;
        case BOOL:
        case U8:
        case I8:
            flip_roll_kernel<uint8_t><<<blocks, 256, 0, s>>>(
                static_cast<const uint8_t*>(src), static_cast<uint8_t*>(dst), info, is_roll);
            break;
        default:
            return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_constant_pad(const void* src, void* dst, int dtype, NdInfo info, double val_f,
                         int64_t val_i, musaStream_t s) {
    if (info.n <= 0) return 0;
    const int blocks = grid_for(info.n);
    switch (dtype) {
        case F32:
            constant_pad_kernel<float><<<blocks, 256, 0, s>>>(
                static_cast<const float*>(src), static_cast<float*>(dst), info,
                static_cast<float>(val_f));
            break;
        case F16: {
            __half h = __float2half(static_cast<float>(val_f));
            constant_pad_kernel<__half><<<blocks, 256, 0, s>>>(
                static_cast<const __half*>(src), static_cast<__half*>(dst), info, h);
            break;
        }
        case BF16: {
            __mt_bfloat16 b = __float2bfloat16(static_cast<float>(val_f));
            constant_pad_kernel<__mt_bfloat16><<<blocks, 256, 0, s>>>(
                static_cast<const __mt_bfloat16*>(src), static_cast<__mt_bfloat16*>(dst), info, b);
            break;
        }
        case F64:
            constant_pad_kernel<double><<<blocks, 256, 0, s>>>(
                static_cast<const double*>(src), static_cast<double*>(dst), info, val_f);
            break;
        case I64:
            constant_pad_kernel<int64_t><<<blocks, 256, 0, s>>>(
                static_cast<const int64_t*>(src), static_cast<int64_t*>(dst), info, val_i);
            break;
        case I32:
            constant_pad_kernel<int32_t><<<blocks, 256, 0, s>>>(
                static_cast<const int32_t*>(src), static_cast<int32_t*>(dst), info,
                static_cast<int32_t>(val_i));
            break;
        default:
            return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_cat_slice(const void* src, void* dst, int elem_size, int64_t outer, int64_t src_dim,
                      int64_t dst_dim, int64_t dst_off, int64_t inner, musaStream_t s) {
    const int64_t total = outer * src_dim * inner;
    if (total <= 0) return 0;
    const int blocks = grid_for(total);
    switch (elem_size) {
        case 1:
            cat_copy_kernel<uint8_t><<<blocks, 256, 0, s>>>(
                static_cast<const uint8_t*>(src), static_cast<uint8_t*>(dst), outer, src_dim,
                dst_dim, dst_off, inner);
            break;
        case 2:
            cat_copy_kernel<uint16_t><<<blocks, 256, 0, s>>>(
                static_cast<const uint16_t*>(src), static_cast<uint16_t*>(dst), outer, src_dim,
                dst_dim, dst_off, inner);
            break;
        case 4:
            cat_copy_kernel<uint32_t><<<blocks, 256, 0, s>>>(
                static_cast<const uint32_t*>(src), static_cast<uint32_t*>(dst), outer, src_dim,
                dst_dim, dst_off, inner);
            break;
        case 8:
            cat_copy_kernel<uint64_t><<<blocks, 256, 0, s>>>(
                static_cast<const uint64_t*>(src), static_cast<uint64_t*>(dst), outer, src_dim,
                dst_dim, dst_off, inner);
            break;
        default:
            return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_upsample_nearest2d(const void* src, void* dst, int dtype, int64_t nc, int64_t ih,
                               int64_t iw, int64_t oh, int64_t ow, float scale_h, float scale_w,
                               int backward, musaStream_t s) {
    const int64_t total = nc * oh * ow;
    if (total <= 0) return 0;
    const int blocks = grid_for(total);
    auto run = [&](auto tag) -> int {
        using T = decltype(tag);
        if (backward) {
            upsample_nearest2d_bwd_kernel<T><<<blocks, 256, 0, s>>>(
                static_cast<const T*>(src), static_cast<T*>(dst), nc, ih, iw, oh, ow, scale_h,
                scale_w);
        } else {
            upsample_nearest2d_fwd_kernel<T><<<blocks, 256, 0, s>>>(
                static_cast<const T*>(src), static_cast<T*>(dst), nc, ih, iw, oh, ow, scale_h,
                scale_w);
        }
        return 0;
    };
    int rc = -1;
    switch (dtype) {
        case F32: rc = run(float{}); break;
        case F16: rc = run(__half{}); break;
        case BF16: rc = run(__mt_bfloat16{}); break;
        case F64: rc = run(double{}); break;
        default: return -1;
    }
    return rc == 0 && musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_upsample_bilinear2d(const void* src, void* dst, int dtype, int64_t nc, int64_t ih,
                                int64_t iw, int64_t oh, int64_t ow, float rheight, float rwidth,
                                int align_corners, int backward, musaStream_t s) {
    const int64_t total = nc * oh * ow;
    if (total <= 0) return 0;
    const int blocks = grid_for(total);
    auto run = [&](auto tag) -> int {
        using T = decltype(tag);
        if (backward) {
            upsample_bilinear2d_bwd_kernel<T><<<blocks, 256, 0, s>>>(
                static_cast<const T*>(src), static_cast<T*>(dst), nc, ih, iw, oh, ow, rheight,
                rwidth, align_corners);
        } else {
            upsample_bilinear2d_fwd_kernel<T><<<blocks, 256, 0, s>>>(
                static_cast<const T*>(src), static_cast<T*>(dst), nc, ih, iw, oh, ow, rheight,
                rwidth, align_corners);
        }
        return 0;
    };
    int rc = -1;
    switch (dtype) {
        case F32: rc = run(float{}); break;
        case F16: rc = run(__half{}); break;
        case BF16: rc = run(__mt_bfloat16{}); break;
        case F64: rc = run(double{}); break;
        default: return -1;
    }
    return rc == 0 && musaGetLastError() == musaSuccess ? 0 : -1;
}



int tp_musa_grid_sampler_2d_fwd(const void* inp, const void* grid, void* out, int dtype,
                                int64_t N, int64_t C, int64_t IH, int64_t IW, int64_t OH,
                                int64_t OW, int interp_mode, int pad_mode, int align_corners,
                                musaStream_t s) {
    int64_t total = N * OH * OW;
    if (total == 0) return 0;
    int blocks = static_cast<int>((total + 255) / 256);
    switch (dtype) {
        case F32: grid_sampler_2d_fwd_kernel<float><<<blocks, 256, 0, s>>>((const float*)inp, (const float*)grid, (float*)out, N, C, IH, IW, OH, OW, interp_mode, pad_mode, align_corners); break;
        case F16: grid_sampler_2d_fwd_kernel<__half><<<blocks, 256, 0, s>>>((const __half*)inp, (const __half*)grid, (__half*)out, N, C, IH, IW, OH, OW, interp_mode, pad_mode, align_corners); break;
        case BF16: grid_sampler_2d_fwd_kernel<__mt_bfloat16><<<blocks, 256, 0, s>>>((const __mt_bfloat16*)inp, (const __mt_bfloat16*)grid, (__mt_bfloat16*)out, N, C, IH, IW, OH, OW, interp_mode, pad_mode, align_corners); break;
        case F64: grid_sampler_2d_fwd_kernel<double><<<blocks, 256, 0, s>>>((const double*)inp, (const double*)grid, (double*)out, N, C, IH, IW, OH, OW, interp_mode, pad_mode, align_corners); break;
        default: return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_grid_sampler_2d_bwd_f32(const float* go, const float* inp, const float* grid,
                                    float* gi, float* gg, int64_t N, int64_t C, int64_t IH,
                                    int64_t IW, int64_t OH, int64_t OW, int interp_mode,
                                    int pad_mode, int align_corners, int want_gi, int want_gg,
                                    musaStream_t s) {
    int64_t total = N * OH * OW;
    if (total == 0) return 0;
    int blocks = static_cast<int>((total + 255) / 256);
    grid_sampler_2d_bwd_f32_kernel<<<blocks, 256, 0, s>>>(
        go, inp, grid, gi, gg, N, C, IH, IW, OH, OW, interp_mode, pad_mode, align_corners,
        want_gi, want_gg);
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

} // extern "C"
