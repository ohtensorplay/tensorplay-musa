// Pooling: sliding-window maximum and average, and the adaptive forms, each
// with the backward pass that scatters or spreads an output gradient.
//
// A window is described in one of two ways.  A sliding window has a fixed
// extent, a stride, a symmetric padding and a dilation; an adaptive window
// reads its extent off the input and output sizes, so output coordinate ``c``
// covers the input range ``[floor(c*in/out), ceil((c+1)*in/out))``.  Both are
// walked by the same loops over per-axis origins and extents.
//
// A maximum reports its winning position as the offset inside the input
// plane, so the backward pass can scatter the output gradient straight at it.

#include "device.h"

namespace tpm {

enum PoolMode : int {
    POOL_MAX = 0,
    POOL_AVG = 1,
};

// At most three spatial axes.  Hidden axes carry in=out=k=1, stride 1,
// padding 0 and dilation 1, so the same loops cover a 1-D or 2-D pooling.
struct Pool {
    int sp;
    int64_t n;
    int64_t c;
    int64_t in[3];
    int64_t out[3];
    int k[3];
    int s[3];
    int pad[3];
    int d[3];
    int mode;
    int adaptive;
    int include_pad;
    int64_t divisor;
};

__device__ __forceinline__ int64_t pool_window_origin(const Pool& p, int axis, int64_t o) {
    return p.adaptive ? (o * p.in[axis]) / p.out[axis]
                      : o * p.s[axis] - p.pad[axis];
}

__device__ __forceinline__ int64_t pool_window_extent(const Pool& p, int axis, int64_t o) {
    if (!p.adaptive) return p.k[axis];
    const int64_t start = (o * p.in[axis]) / p.out[axis];
    const int64_t end = 1 + (((o + 1) * p.in[axis]) - 1) / p.out[axis];
    return end - start;
}

__device__ __forceinline__ int64_t pool_window_step(const Pool& p, int axis) {
    return p.adaptive ? 1 : p.d[axis];
}

// The window clipped to the padded region.  A fixed-window average that counts
// padding divides by this, which only differs from the window's own volume
// where a ceil-mode last window runs past the padded region.
__device__ __forceinline__ int64_t pool_clipped_volume(const Pool& p, const int64_t* origin) {
    int64_t volume = 1;
    for (int i = 0; i < 3; ++i) {
        int64_t end = origin[i] + p.k[i];
        const int64_t limit = p.in[i] + p.pad[i];
        if (end > limit) end = limit;
        int64_t span = end - origin[i];
        if (span < 0) span = 0;
        volume *= span;
    }
    return volume;
}

// The divisor an average pools with: the operator's override when given, the
// window's volume when padding counts, otherwise the number of entries that
// landed inside the operand.  An adaptive window has no padding, so its
// volume is the divisor either way.
__device__ __forceinline__ int64_t pool_divisor(const Pool& p, const int64_t* origin,
                                                int64_t inside, int64_t volume) {
    if (p.divisor > 0) return p.divisor;
    if (p.adaptive) return volume;
    if (p.include_pad) return pool_clipped_volume(p, origin);
    return inside;
}

// Decompose a linear output index into (batch, channel, spatial coordinates).
__device__ __forceinline__ void pool_decode(const Pool& p, int64_t linear, int64_t* batch,
                                            int64_t* channel, int64_t* o) {
    o[2] = linear % p.out[2];
    linear /= p.out[2];
    o[1] = linear % p.out[1];
    linear /= p.out[1];
    o[0] = linear % p.out[0];
    linear /= p.out[0];
    *channel = linear % p.c;
    *batch = linear / p.c;
}

template <typename T>
__global__ void pool_forward(const T* src, T* dst, int64_t* idx, Pool p) {
    const int64_t total = p.n * p.c * p.out[0] * p.out[1] * p.out[2];
    const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (linear >= total) return;

    int64_t batch, channel, o[3];
    pool_decode(p, linear, &batch, &channel, o);

    int64_t origin[3], extent[3];
    for (int i = 0; i < 3; ++i) {
        origin[i] = pool_window_origin(p, i, o[i]);
        extent[i] = pool_window_extent(p, i, o[i]);
    }

    const int64_t stride0 = p.in[1] * p.in[2];
    const int64_t plane = p.in[0] * stride0;
    const int64_t base = (batch * p.c + channel) * plane;

    float best = -INFINITY;
    float sum = 0.0f;
    int64_t winner = -1;
    int64_t inside = 0;
    int64_t volume = 0;
    for (int64_t t = 0; t < extent[0]; ++t) {
        const int64_t i0 = origin[0] + t * pool_window_step(p, 0);
        for (int64_t u = 0; u < extent[1]; ++u) {
            const int64_t i1 = origin[1] + u * pool_window_step(p, 1);
            for (int64_t v = 0; v < extent[2]; ++v) {
                const int64_t i2 = origin[2] + v * pool_window_step(p, 2);
                ++volume;
                if (i0 < 0 || i0 >= p.in[0] || i1 < 0 || i1 >= p.in[1] || i2 < 0 ||
                    i2 >= p.in[2]) {
                    continue;
                }
                const int64_t offset = i0 * stride0 + i1 * p.in[2] + i2;
                const float value = Scalar<T>::to_float(Scalar<T>::load(src + base + offset));
                if (p.mode == POOL_MAX) {
                    if (winner < 0 || value > best || value != value) {
                        best = value;
                        winner = offset;
                    }
                } else {
                    sum += value;
                    ++inside;
                }
            }
        }
    }

    if (p.mode == POOL_MAX) {
        Scalar<T>::store(dst + linear, Scalar<T>::from(best));
        if (idx != nullptr) idx[linear] = winner;
    } else {
        const int64_t divisor = pool_divisor(p, origin, inside, volume);
        Scalar<T>::store(dst + linear, Scalar<T>::from(sum / static_cast<float>(divisor)));
    }
}

template <typename T>
__device__ __forceinline__ int64_t pool_argmax(const T* src, const Pool& p, int64_t batch,
                                               int64_t channel, const int64_t* o) {
    int64_t origin[3], extent[3];
    for (int i = 0; i < 3; ++i) {
        origin[i] = pool_window_origin(p, i, o[i]);
        extent[i] = pool_window_extent(p, i, o[i]);
    }
    const int64_t stride0 = p.in[1] * p.in[2];
    const int64_t plane = p.in[0] * stride0;
    const int64_t base = (batch * p.c + channel) * plane;

    float best = -INFINITY;
    int64_t winner = -1;
    for (int64_t t = 0; t < extent[0]; ++t) {
        const int64_t i0 = origin[0] + t * pool_window_step(p, 0);
        for (int64_t u = 0; u < extent[1]; ++u) {
            const int64_t i1 = origin[1] + u * pool_window_step(p, 1);
            for (int64_t v = 0; v < extent[2]; ++v) {
                const int64_t i2 = origin[2] + v * pool_window_step(p, 2);
                if (i0 < 0 || i0 >= p.in[0] || i1 < 0 || i1 >= p.in[1] || i2 < 0 ||
                    i2 >= p.in[2]) {
                    continue;
                }
                const int64_t offset = i0 * stride0 + i1 * p.in[2] + i2;
                const float value = Scalar<T>::to_float(Scalar<T>::load(src + base + offset));
                if (winner < 0 || value > best || value != value) {
                    best = value;
                    winner = offset;
                }
            }
        }
    }
    return winner;
}

template <typename T>
__device__ __forceinline__ void pool_atomic_add(T* addr, float val) {
    atomicAdd(addr, Scalar<T>::from(val));
}

template <>
__device__ __forceinline__ void pool_atomic_add<__mt_bfloat16>(__mt_bfloat16* addr, float val) {
    uintptr_t a = reinterpret_cast<uintptr_t>(addr);
    uint32_t* aligned = reinterpret_cast<uint32_t*>(a & ~uintptr_t(3));
    const bool high = (a & 2) != 0;
    uint32_t old = *aligned, assumed;
    do {
        assumed = old;
        uint16_t raw = high ? static_cast<uint16_t>(assumed >> 16)
                            : static_cast<uint16_t>(assumed & 0xFFFFu);
        __mt_bfloat16 h;
        *reinterpret_cast<uint16_t*>(&h) = raw;
        __mt_bfloat16 updated =
            Scalar<__mt_bfloat16>::from(Scalar<__mt_bfloat16>::to_float(h) + val);
        uint16_t new_raw = *reinterpret_cast<const uint16_t*>(&updated);
        uint32_t next = high ? ((assumed & 0x0000FFFFu) | (static_cast<uint32_t>(new_raw) << 16))
                             : ((assumed & 0xFFFF0000u) | static_cast<uint32_t>(new_raw));
        old = atomicCAS(aligned, assumed, next);
    } while (assumed != old);
}

template <typename T>
__device__ __forceinline__ void pool_scatter_avg(T* grad, const T* grad_out, const Pool& p,
                                                 int64_t batch, int64_t channel,
                                                 const int64_t* o, int64_t linear) {
    int64_t origin[3], extent[3];
    for (int i = 0; i < 3; ++i) {
        origin[i] = pool_window_origin(p, i, o[i]);
        extent[i] = pool_window_extent(p, i, o[i]);
    }
    const int64_t stride0 = p.in[1] * p.in[2];
    const int64_t plane = p.in[0] * stride0;
    const int64_t base = (batch * p.c + channel) * plane;
    const float go = Scalar<T>::to_float(Scalar<T>::load(grad_out + linear));

    int64_t inside = 0;
    int64_t volume = 0;
    for (int64_t t = 0; t < extent[0]; ++t) {
        const int64_t i0 = origin[0] + t * pool_window_step(p, 0);
        for (int64_t u = 0; u < extent[1]; ++u) {
            const int64_t i1 = origin[1] + u * pool_window_step(p, 1);
            for (int64_t v = 0; v < extent[2]; ++v) {
                const int64_t i2 = origin[2] + v * pool_window_step(p, 2);
                ++volume;
                if (i0 < 0 || i0 >= p.in[0] || i1 < 0 || i1 >= p.in[1] || i2 < 0 ||
                    i2 >= p.in[2]) {
                    continue;
                }
                ++inside;
            }
        }
    }
    const int64_t divisor = pool_divisor(p, origin, inside, volume);
    const float share = go / static_cast<float>(divisor);
    for (int64_t t = 0; t < extent[0]; ++t) {
        const int64_t i0 = origin[0] + t * pool_window_step(p, 0);
        for (int64_t u = 0; u < extent[1]; ++u) {
            const int64_t i1 = origin[1] + u * pool_window_step(p, 1);
            for (int64_t v = 0; v < extent[2]; ++v) {
                const int64_t i2 = origin[2] + v * pool_window_step(p, 2);
                if (i0 < 0 || i0 >= p.in[0] || i1 < 0 || i1 >= p.in[1] || i2 < 0 ||
                    i2 >= p.in[2]) {
                    continue;
                }
                const int64_t offset = base + i0 * stride0 + i1 * p.in[2] + i2;
                pool_atomic_add(grad + offset, share);
            }
        }
    }
}

template <typename T>
__global__ void pool_backward(const T* grad_out, const T* src, T* grad_in, Pool p) {
    const int64_t total = p.n * p.c * p.out[0] * p.out[1] * p.out[2];
    const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (linear >= total) return;

    int64_t batch, channel, o[3];
    pool_decode(p, linear, &batch, &channel, o);

    if (p.mode == POOL_MAX) {
        const int64_t winner = pool_argmax(src, p, batch, channel, o);
        if (winner >= 0) {
            const int64_t plane = p.in[0] * p.in[1] * p.in[2];
            const int64_t base = (batch * p.c + channel) * plane;
            const float go = Scalar<T>::to_float(Scalar<T>::load(grad_out + linear));
            pool_atomic_add(grad_in + base + winner, go);
        }
    } else {
        pool_scatter_avg(grad_in, grad_out, p, batch, channel, o, linear);
    }
}

// The output gradient scattered at the winning positions the forward pass
// reported; each position is an offset inside its input plane.
template <typename T>
__global__ void pool_max_backward_indices(const T* grad_out, const int64_t* indices, T* grad_in,
                                          int64_t total, int64_t out_spatial,
                                          int64_t in_plane) {
    const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (linear >= total) return;
    const int64_t winner = indices[linear];
    if (winner < 0 || winner >= in_plane) return;
    const int64_t plane = linear / out_spatial;
    const float go = Scalar<T>::to_float(Scalar<T>::load(grad_out + linear));
    pool_atomic_add(grad_in + plane * in_plane + winner, go);
}

} // namespace tpm

extern "C" {

int tp_musa_pool_forward(const void* src, void* dst, int64_t* idx, int dtype, tpm::Pool p,
                         musaStream_t s) {
    const int64_t total = p.n * p.c * p.out[0] * p.out[1] * p.out[2];
    if (total == 0) return 0;
    const int block = 256;
    const int64_t grid = (total + block - 1) / block;
    switch (dtype) {
        case tpm::F32:
            tpm::pool_forward<float><<<grid, block, 0, s>>>(
                static_cast<const float*>(src), static_cast<float*>(dst), idx, p);
            break;
        case tpm::F16:
            tpm::pool_forward<__half><<<grid, block, 0, s>>>(
                static_cast<const __half*>(src), static_cast<__half*>(dst), idx, p);
            break;
        case tpm::BF16:
            tpm::pool_forward<__mt_bfloat16><<<grid, block, 0, s>>>(
                static_cast<const __mt_bfloat16*>(src), static_cast<__mt_bfloat16*>(dst), idx, p);
            break;
        default:
            return -1;
    }
    return static_cast<int>(musaGetLastError());
}

int tp_musa_pool_backward(const void* grad_out, const void* src, void* grad_in, int dtype,
                          tpm::Pool p, musaStream_t s) {
    const int64_t total = p.n * p.c * p.out[0] * p.out[1] * p.out[2];
    if (total == 0) return 0;
    const int block = 256;
    const int64_t grid = (total + block - 1) / block;
    switch (dtype) {
        case tpm::F32:
            tpm::pool_backward<float><<<grid, block, 0, s>>>(
                static_cast<const float*>(grad_out), static_cast<const float*>(src),
                static_cast<float*>(grad_in), p);
            break;
        case tpm::F16:
            tpm::pool_backward<__half><<<grid, block, 0, s>>>(
                static_cast<const __half*>(grad_out), static_cast<const __half*>(src),
                static_cast<__half*>(grad_in), p);
            break;
        case tpm::BF16:
            tpm::pool_backward<__mt_bfloat16><<<grid, block, 0, s>>>(
                static_cast<const __mt_bfloat16*>(grad_out), static_cast<const __mt_bfloat16*>(src),
                static_cast<__mt_bfloat16*>(grad_in), p);
            break;
        default:
            return -1;
    }
    return static_cast<int>(musaGetLastError());
}

int tp_musa_pool_backward_indices(const void* grad_out, const void* indices, void* grad_in,
                                  int dtype, int64_t total, int64_t out_spatial, int64_t in_plane,
                                  musaStream_t s) {
    if (total == 0 || out_spatial == 0 || in_plane == 0) return 0;
    const int block = 256;
    const int64_t grid = (total + block - 1) / block;
    const int64_t* idx = static_cast<const int64_t*>(indices);
    switch (dtype) {
        case tpm::F32:
            tpm::pool_max_backward_indices<float><<<grid, block, 0, s>>>(
                static_cast<const float*>(grad_out), idx, static_cast<float*>(grad_in), total,
                out_spatial, in_plane);
            break;
        case tpm::F16:
            tpm::pool_max_backward_indices<__half><<<grid, block, 0, s>>>(
                static_cast<const __half*>(grad_out), idx, static_cast<__half*>(grad_in), total,
                out_spatial, in_plane);
            break;
        case tpm::BF16:
            tpm::pool_max_backward_indices<__mt_bfloat16><<<grid, block, 0, s>>>(
                static_cast<const __mt_bfloat16*>(grad_out), idx,
                static_cast<__mt_bfloat16*>(grad_in), total, out_spatial, in_plane);
            break;
        default:
            return -1;
    }
    return static_cast<int>(musaGetLastError());
}

} // extern "C"