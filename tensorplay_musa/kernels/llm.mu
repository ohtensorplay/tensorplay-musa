// High-throughput fused LLM device kernels for MUSA:
//   - Single-read 128-bit vectorized RMSNorm (forward + backward)
//   - Zero-division 2D-grid 128-bit vectorized RoPE (interleaved + NeoX)
//   - 128-bit vectorized SwiGLU (silu_mul, silu_and_mul forward + backward)
//   - 128-bit vectorized repeat_kv
//   - Split-KV GQA-grouped FlashDecoding attention (Lq == 1)

#include <cmath>
#include <cstdint>

#include "device.h"

namespace {

using namespace tpm;

constexpr int kBlock = 256;

// ---------------------------------------------------------------------------
// Fused RMSNorm Forward: single-read register-cached 128-bit vectorized path
// ---------------------------------------------------------------------------

// Zero-spill single-pack RMSNorm Forward: each thread holds exactly ONE
// 128-bit Pack<T, VEC> (4 registers, zero local-memory spill) for rows where
// cols/VEC <= BLOCK (e.g. cols=2048 with BLOCK=256, cols=4096 with BLOCK=512).
template <typename T, int BLOCK>
__global__ void rms_norm_fwd_1pack_kernel(const T* __restrict__ x, const T* __restrict__ w,
                                          T* __restrict__ y, float* __restrict__ rstd,
                                          int64_t rows, int64_t cols, float eps) {
    constexpr int VEC = VecWidth128<T>::value;
    const int64_t nvec = cols / VEC;
    const int tid = threadIdx.x;
    const bool active = (tid < nvec);
    const auto* __restrict__ wp =
        w != nullptr ? reinterpret_cast<const Pack<T, VEC>*>(w) : nullptr;
    Pack<T, VEC> pw{};
    if (wp != nullptr && active) pw = wp[tid];

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const auto* __restrict__ xp = reinterpret_cast<const Pack<T, VEC>*>(x + row * cols);
        auto* __restrict__ yp = reinterpret_cast<Pack<T, VEC>*>(y + row * cols);
        Pack<T, VEC> px{};
        float sq = 0.0f;
        if (active) {
            px = xp[tid];
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                const float val = Scalar<T>::to_float(px.v[k]);
                sq += val * val;
            }
        }
        const float inv_rms = rsqrtf(block_sum_f32<BLOCK>(sq) / static_cast<float>(cols) + eps);
        if (tid == 0 && rstd != nullptr) rstd[row] = inv_rms;
        if (active) {
            Pack<T, VEC> po;
            if (wp != nullptr) {
#pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    po.v[k] = Scalar<T>::from(Scalar<T>::to_float(px.v[k]) * inv_rms *
                                              Scalar<T>::to_float(pw.v[k]));
                }
            } else {
#pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    po.v[k] = Scalar<T>::from(Scalar<T>::to_float(px.v[k]) * inv_rms);
                }
            }
            yp[tid] = po;
        }
    }
}

template <typename T>
__global__ void rms_norm_fwd_kernel(const T* __restrict__ x, const T* __restrict__ w,
                                    T* __restrict__ y, float* __restrict__ rstd, int64_t rows,
                                    int64_t cols, float eps) {
    constexpr int VEC = VecWidth128<T>::value;
    constexpr int kMaxPacks = 4; // up to 8192 cols for BF16/FP16, 4096 for FP32
    const bool vec_ok = (VEC > 1) && ((cols % VEC) == 0) && is_aligned_16(x) && is_aligned_16(y) &&
                        (w == nullptr || is_aligned_16(w));

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const T* __restrict__ xr = x + row * cols;
        T* __restrict__ yr = y + row * cols;

        if constexpr (VEC > 1) {
            if (vec_ok) {
                const int64_t nvec = cols / VEC;
                const auto* __restrict__ xp = reinterpret_cast<const Pack<T, VEC>*>(xr);
                const auto* __restrict__ wp =
                    w != nullptr ? reinterpret_cast<const Pack<T, VEC>*>(w) : nullptr;
                auto* __restrict__ yp = reinterpret_cast<Pack<T, VEC>*>(yr);

                if (nvec <= kBlock * kMaxPacks) {
                    // Single DRAM read of x: cache entire row in thread registers.
                    float reg[kMaxPacks * VEC];
                    float sq = 0.0f;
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
                                sq += val * val;
                            }
                            ++count;
                        }
                    }
                    const float inv_rms =
                        rsqrtf(block_sum_f32<kBlock>(sq) / static_cast<float>(cols) + eps);
                    if (threadIdx.x == 0 && rstd != nullptr) rstd[row] = inv_rms;
#pragma unroll
                    for (int p = 0; p < kMaxPacks; ++p) {
                        if (p < count) {
                            const int64_t v = static_cast<int64_t>(threadIdx.x) + p * kBlock;
                            Pack<T, VEC> po;
                            if (wp != nullptr) {
                                const Pack<T, VEC> pw = wp[v];
#pragma unroll
                                for (int k = 0; k < VEC; ++k) {
                                    po.v[k] = Scalar<T>::from(reg[p * VEC + k] * inv_rms *
                                                              Scalar<T>::to_float(pw.v[k]));
                                }
                            } else {
#pragma unroll
                                for (int k = 0; k < VEC; ++k) {
                                    po.v[k] = Scalar<T>::from(reg[p * VEC + k] * inv_rms);
                                }
                            }
                            yp[v] = po;
                        }
                    }
                    continue;
                }

                // Large-cols 2-pass 128-bit vectorized path.
                float sq = 0.0f;
                for (int64_t v = threadIdx.x; v < nvec; v += kBlock) {
                    const Pack<T, VEC> px = xp[v];
#pragma unroll
                    for (int k = 0; k < VEC; ++k) {
                        const float val = Scalar<T>::to_float(px.v[k]);
                        sq += val * val;
                    }
                }
                const float inv_rms =
                    rsqrtf(block_sum_f32<kBlock>(sq) / static_cast<float>(cols) + eps);
                if (threadIdx.x == 0 && rstd != nullptr) rstd[row] = inv_rms;
                for (int64_t v = threadIdx.x; v < nvec; v += kBlock) {
                    const Pack<T, VEC> px = xp[v];
                    Pack<T, VEC> po;
                    if (wp != nullptr) {
                        const Pack<T, VEC> pw = wp[v];
#pragma unroll
                        for (int k = 0; k < VEC; ++k) {
                            po.v[k] = Scalar<T>::from(Scalar<T>::to_float(px.v[k]) * inv_rms *
                                                      Scalar<T>::to_float(pw.v[k]));
                        }
                    } else {
#pragma unroll
                        for (int k = 0; k < VEC; ++k) {
                            po.v[k] = Scalar<T>::from(Scalar<T>::to_float(px.v[k]) * inv_rms);
                        }
                    }
                    yp[v] = po;
                }
                continue;
            }
        }

        // Scalar fallback for unaligned or non-multiple-of-VEC rows.
        float sq = 0.0f;
        for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
            const float v = Scalar<T>::to_float(Scalar<T>::load(xr + c));
            sq += v * v;
        }
        const float inv_rms =
            rsqrtf(block_sum_f32<kBlock>(sq) / static_cast<float>(cols) + eps);
        if (threadIdx.x == 0 && rstd != nullptr) rstd[row] = inv_rms;
        for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
            float v = Scalar<T>::to_float(Scalar<T>::load(xr + c)) * inv_rms;
            if (w != nullptr) v *= Scalar<T>::to_float(Scalar<T>::load(w + c));
            Scalar<T>::store(yr + c, Scalar<T>::from(v));
        }
    }
}

// ---------------------------------------------------------------------------
// Fused RMSNorm Backward: 128-bit vectorized dx + float32 atomic dw
// ---------------------------------------------------------------------------

template <typename T>
__global__ void rms_norm_bwd_kernel(const T* __restrict__ dy, const T* __restrict__ x,
                                    const T* __restrict__ w, const float* __restrict__ rstd,
                                    T* __restrict__ dx, float* __restrict__ dw_f32, int64_t rows,
                                    int64_t cols, int need_dx, int need_dw) {
    constexpr int VEC = VecWidth128<T>::value;
    const bool vec_ok = (VEC > 1) && ((cols % VEC) == 0) && is_aligned_16(dy) &&
                        is_aligned_16(x) && (w == nullptr || is_aligned_16(w)) &&
                        (!need_dx || is_aligned_16(dx));

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const T* __restrict__ dyr = dy + row * cols;
        const T* __restrict__ xr = x + row * cols;
        const float inv = rstd[row];

        if constexpr (VEC > 1) {
            if (vec_ok) {
                const int64_t nvec = cols / VEC;
                const auto* __restrict__ dyp = reinterpret_cast<const Pack<T, VEC>*>(dyr);
                const auto* __restrict__ xp = reinterpret_cast<const Pack<T, VEC>*>(xr);
                const auto* __restrict__ wp =
                    w != nullptr ? reinterpret_cast<const Pack<T, VEC>*>(w) : nullptr;
                auto* __restrict__ dxp =
                    need_dx ? reinterpret_cast<Pack<T, VEC>*>(dx + row * cols) : nullptr;

                float dot = 0.0f;
                if (need_dx) {
                    for (int64_t v = threadIdx.x; v < nvec; v += kBlock) {
                        const Pack<T, VEC> pdy = dyp[v];
                        const Pack<T, VEC> px = xp[v];
                        if (wp != nullptr) {
                            const Pack<T, VEC> pw = wp[v];
#pragma unroll
                            for (int k = 0; k < VEC; ++k) {
                                dot += Scalar<T>::to_float(pdy.v[k]) *
                                       Scalar<T>::to_float(pw.v[k]) *
                                       Scalar<T>::to_float(px.v[k]);
                            }
                        } else {
#pragma unroll
                            for (int k = 0; k < VEC; ++k) {
                                dot += Scalar<T>::to_float(pdy.v[k]) *
                                       Scalar<T>::to_float(px.v[k]);
                            }
                        }
                    }
                    dot = block_sum_f32<kBlock>(dot);
                }
                const float coeff = (dot * inv * inv) / static_cast<float>(cols);

                for (int64_t v = threadIdx.x; v < nvec; v += kBlock) {
                    const Pack<T, VEC> pdy = dyp[v];
                    const Pack<T, VEC> px = xp[v];
                    if (need_dx) {
                        Pack<T, VEC> pdx;
                        if (wp != nullptr) {
                            const Pack<T, VEC> pw = wp[v];
#pragma unroll
                            for (int k = 0; k < VEC; ++k) {
                                const float g_raw = Scalar<T>::to_float(pdy.v[k]);
                                const float xv = Scalar<T>::to_float(px.v[k]);
                                const float g = g_raw * Scalar<T>::to_float(pw.v[k]);
                                pdx.v[k] = Scalar<T>::from(inv * (g - xv * coeff));
                                if (need_dw && dw_f32 != nullptr) {
                                    atomicAdd(&dw_f32[v * VEC + k], g_raw * xv * inv);
                                }
                            }
                        } else {
#pragma unroll
                            for (int k = 0; k < VEC; ++k) {
                                const float g_raw = Scalar<T>::to_float(pdy.v[k]);
                                const float xv = Scalar<T>::to_float(px.v[k]);
                                pdx.v[k] = Scalar<T>::from(inv * (g_raw - xv * coeff));
                                if (need_dw && dw_f32 != nullptr) {
                                    atomicAdd(&dw_f32[v * VEC + k], g_raw * xv * inv);
                                }
                            }
                        }
                        dxp[v] = pdx;
                    } else if (need_dw && dw_f32 != nullptr) {
#pragma unroll
                        for (int k = 0; k < VEC; ++k) {
                            atomicAdd(&dw_f32[v * VEC + k],
                                      Scalar<T>::to_float(pdy.v[k]) *
                                          Scalar<T>::to_float(px.v[k]) * inv);
                        }
                    }
                }
                continue;
            }
        }

        float dot = 0.0f;
        if (need_dx) {
            for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
                float g = Scalar<T>::to_float(Scalar<T>::load(dyr + c));
                if (w != nullptr) g *= Scalar<T>::to_float(Scalar<T>::load(w + c));
                const float xv = Scalar<T>::to_float(Scalar<T>::load(xr + c));
                dot += g * xv;
            }
            dot = block_sum_f32<kBlock>(dot);
        }
        const float coeff = (dot * inv * inv) / static_cast<float>(cols);

        T* __restrict__ dxr = need_dx ? (dx + row * cols) : nullptr;
        for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
            const float g_raw = Scalar<T>::to_float(Scalar<T>::load(dyr + c));
            const float xv = Scalar<T>::to_float(Scalar<T>::load(xr + c));
            if (need_dx) {
                const float g =
                    w != nullptr ? g_raw * Scalar<T>::to_float(Scalar<T>::load(w + c)) : g_raw;
                Scalar<T>::store(dxr + c, Scalar<T>::from(inv * (g - xv * coeff)));
            }
            if (need_dw && dw_f32 != nullptr) {
                atomicAdd(&dw_f32[c], g_raw * xv * inv);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fused RoPE (interleaved pairs): zero-division 2D-block 128-bit vectorized
// ---------------------------------------------------------------------------

template <typename T, typename C, int PAIRS_PER_THREAD>
__global__ void rope_vec_kernel(const T* __restrict__ input, const C* __restrict__ cos_t,
                                const C* __restrict__ sin_t, T* __restrict__ output,
                                int64_t outer, int64_t tokens, int64_t half_dim,
                                int64_t table_rows, int64_t position_offset) {
    constexpr int ELEMS = PAIRS_PER_THREAD * 2;
    const int64_t vj = threadIdx.x;
    const int64_t j0 = vj * PAIRS_PER_THREAD;
    const int64_t t_step = static_cast<int64_t>(gridDim.x) * blockDim.y;
    const int64_t t0 = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;

    for (int64_t o = blockIdx.y; o < outer; o += gridDim.y) {
        const int64_t o_row_base = o * tokens;
        for (int64_t t = t0; t < tokens; t += t_step) {
            const int64_t row = o_row_base + t;
            const int64_t trow = (table_rows == 1) ? 0 : (position_offset + t);
            const int64_t ioff = row * (2 * half_dim) + j0 * 2;
            const int64_t toff = trow * half_dim + j0;

            const Pack<T, ELEMS> px = *reinterpret_cast<const Pack<T, ELEMS>*>(input + ioff);
            Pack<T, ELEMS> po;
#pragma unroll
            for (int k = 0; k < PAIRS_PER_THREAD; ++k) {
                const float x0 = Scalar<T>::to_float(px.v[2 * k]);
                const float x1 = Scalar<T>::to_float(px.v[2 * k + 1]);
                const float c = Scalar<C>::to_float(cos_t[toff + k]);
                const float s = Scalar<C>::to_float(sin_t[toff + k]);
                po.v[2 * k] = Scalar<T>::from(x0 * c - x1 * s);
                po.v[2 * k + 1] = Scalar<T>::from(x0 * s + x1 * c);
            }
            *reinterpret_cast<Pack<T, ELEMS>*>(output + ioff) = po;
        }
    }
}

template <typename T, typename C>
__global__ void rope_kernel(const T* __restrict__ input, const C* __restrict__ cos_t,
                            const C* __restrict__ sin_t, T* __restrict__ output, int64_t pairs,
                            int64_t tokens, int64_t half_dim, int64_t table_rows,
                            int64_t position_offset) {
    const int64_t stride = global_stride_1d();
    for (int64_t pair = global_idx_1d(); pair < pairs; pair += stride) {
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
}

// ---------------------------------------------------------------------------
// Fused RoPE NeoX (split-half): zero-division 2D-block 128-bit vectorized
// ---------------------------------------------------------------------------

template <typename T, typename C, int VEC>
__global__ void rope_neox_vec_kernel(const T* __restrict__ input, const C* __restrict__ cos_t,
                                     const C* __restrict__ sin_t, T* __restrict__ output,
                                     int64_t batch, int64_t heads, int64_t tokens,
                                     int64_t half_dim, int negate_sin) {
    const int64_t bh_total = batch * heads;
    const int64_t j0 = static_cast<int64_t>(threadIdx.x) * VEC;
    const int64_t t_step = static_cast<int64_t>(gridDim.x) * blockDim.y;
    const int64_t t0 = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;

    for (int64_t bh = blockIdx.y; bh < bh_total; bh += gridDim.y) {
        const int64_t b = bh / heads;
        const int64_t row_base = bh * tokens;
        const int64_t tab_base = b * tokens;
        for (int64_t t = t0; t < tokens; t += t_step) {
            const int64_t ioff = (row_base + t) * (2 * half_dim) + j0;
            const int64_t toff = (tab_base + t) * half_dim + j0;
            const Pack<T, VEC> p0 = *reinterpret_cast<const Pack<T, VEC>*>(input + ioff);
            const Pack<T, VEC> p1 =
                *reinterpret_cast<const Pack<T, VEC>*>(input + ioff + half_dim);
            Pack<T, VEC> o0, o1;
#pragma unroll
            for (int k = 0; k < VEC; ++k) {
                const float x0 = Scalar<T>::to_float(p0.v[k]);
                const float x1 = Scalar<T>::to_float(p1.v[k]);
                const float c = Scalar<C>::to_float(cos_t[toff + k]);
                const float s = Scalar<C>::to_float(sin_t[toff + k]);
                const float sn = negate_sin ? -s : s;
                o0.v[k] = Scalar<T>::from(x0 * c - x1 * sn);
                o1.v[k] = Scalar<T>::from(x1 * c + x0 * sn);
            }
            *reinterpret_cast<Pack<T, VEC>*>(output + ioff) = o0;
            *reinterpret_cast<Pack<T, VEC>*>(output + ioff + half_dim) = o1;
        }
    }
}

template <typename T, typename C>
__global__ void rope_neox_kernel(const T* __restrict__ input, const C* __restrict__ cos_t,
                                 const C* __restrict__ sin_t, T* __restrict__ output,
                                 int64_t pairs, int64_t heads, int64_t tokens, int64_t half_dim,
                                 int negate_sin) {
    const int64_t stride = global_stride_1d();
    for (int64_t pair = global_idx_1d(); pair < pairs; pair += stride) {
        const int64_t row = pair / half_dim;
        const int64_t j = pair - row * half_dim;
        const int64_t token = row % tokens;
        const int64_t outer = row / tokens;
        const int64_t batch = outer / heads;
        const int64_t ioff = row * (2 * half_dim) + j;
        const int64_t toff = (batch * tokens + token) * half_dim + j;

        const float x0 = Scalar<T>::to_float(Scalar<T>::load(input + ioff));
        const float x1 = Scalar<T>::to_float(Scalar<T>::load(input + ioff + half_dim));
        const float c = Scalar<C>::to_float(Scalar<C>::load(cos_t + toff));
        const float s = Scalar<C>::to_float(Scalar<C>::load(sin_t + toff));
        const float sn = negate_sin ? -s : s;
        Scalar<T>::store(output + ioff, Scalar<T>::from(x0 * c - x1 * sn));
        Scalar<T>::store(output + ioff + half_dim, Scalar<T>::from(x1 * c + x0 * sn));
    }
}

// ---------------------------------------------------------------------------
// Fused SwiGLU: 128-bit vectorized silu_mul & 2D-grid silu_and_mul (fwd/bwd)
// ---------------------------------------------------------------------------

template <typename T>
__global__ void silu_mul_kernel(const T* __restrict__ gate, const T* __restrict__ up,
                                T* __restrict__ out, int64_t n) {
    const int64_t tid = global_idx_1d();
    const int64_t step = global_stride_1d();
    constexpr int VEC = VecWidth128<T>::value;
    if constexpr (VEC > 1) {
        if (is_aligned_16(gate) && is_aligned_16(up) && is_aligned_16(out)) {
            const int64_t nv = n / VEC;
            const auto* __restrict__ gp = reinterpret_cast<const Pack<T, VEC>*>(gate);
            const auto* __restrict__ up_p = reinterpret_cast<const Pack<T, VEC>*>(up);
            auto* __restrict__ op = reinterpret_cast<Pack<T, VEC>*>(out);
            for (int64_t v = tid; v < nv; v += step) {
                const Pack<T, VEC> pg = gp[v];
                const Pack<T, VEC> pu = up_p[v];
                Pack<T, VEC> po;
#pragma unroll
                for (int k = 0; k < VEC; ++k) {
                    const float g = Scalar<T>::to_float(pg.v[k]);
                    const float u = Scalar<T>::to_float(pu.v[k]);
                    po.v[k] = Scalar<T>::from((g / (1.0f + expf(-g))) * u);
                }
                op[v] = po;
            }
            for (int64_t i = nv * VEC + tid; i < n; i += step) {
                const float g = Scalar<T>::to_float(gate[i]);
                const float u = Scalar<T>::to_float(up[i]);
                out[i] = Scalar<T>::from((g / (1.0f + expf(-g))) * u);
            }
            return;
        }
    }
    for (int64_t i = tid; i < n; i += step) {
        const float g = Scalar<T>::to_float(Scalar<T>::load(gate + i));
        const float u = Scalar<T>::to_float(Scalar<T>::load(up + i));
        Scalar<T>::store(out + i, Scalar<T>::from((g / (1.0f + expf(-g))) * u));
    }
}

template <typename T>
__global__ void silu_and_mul_2d_kernel(const T* __restrict__ input, T* __restrict__ out,
                                       int64_t rows, int64_t d) {
    constexpr int VEC = VecWidth128<T>::value;
    const bool vec_ok =
        (VEC > 1) && ((d % VEC) == 0) && is_aligned_16(input) && is_aligned_16(out);
    const int64_t c0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t cstep = static_cast<int64_t>(gridDim.x) * blockDim.x;

    if constexpr (VEC > 1) {
        if (vec_ok) {
            const int64_t dvec = d / VEC;
            for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
                const auto* __restrict__ gp =
                    reinterpret_cast<const Pack<T, VEC>*>(input + row * (2 * d));
                const auto* __restrict__ up_p =
                    reinterpret_cast<const Pack<T, VEC>*>(input + row * (2 * d) + d);
                auto* __restrict__ op = reinterpret_cast<Pack<T, VEC>*>(out + row * d);
                for (int64_t v = c0; v < dvec; v += cstep) {
                    const Pack<T, VEC> pg = gp[v];
                    const Pack<T, VEC> pu = up_p[v];
                    Pack<T, VEC> po;
#pragma unroll
                    for (int k = 0; k < VEC; ++k) {
                        const float g = Scalar<T>::to_float(pg.v[k]);
                        const float u = Scalar<T>::to_float(pu.v[k]);
                        po.v[k] = Scalar<T>::from((g / (1.0f + expf(-g))) * u);
                    }
                    op[v] = po;
                }
            }
            return;
        }
    }

    for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
        const T* __restrict__ base = input + row * (2 * d);
        T* __restrict__ orow = out + row * d;
        for (int64_t col = c0; col < d; col += cstep) {
            const float g = Scalar<T>::to_float(base[col]);
            const float u = Scalar<T>::to_float(base[d + col]);
            orow[col] = Scalar<T>::from((g / (1.0f + expf(-g))) * u);
        }
    }
}

template <typename T>
__global__ void silu_and_mul_bwd_2d_kernel(const T* __restrict__ grad, const T* __restrict__ input,
                                           T* __restrict__ grad_in, int64_t rows, int64_t d) {
    constexpr int VEC = VecWidth128<T>::value;
    const bool vec_ok = (VEC > 1) && ((d % VEC) == 0) && is_aligned_16(grad) &&
                        is_aligned_16(input) && is_aligned_16(grad_in);
    const int64_t c0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t cstep = static_cast<int64_t>(gridDim.x) * blockDim.x;

    if constexpr (VEC > 1) {
        if (vec_ok) {
            const int64_t dvec = d / VEC;
            for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
                const auto* __restrict__ dyp =
                    reinterpret_cast<const Pack<T, VEC>*>(grad + row * d);
                const auto* __restrict__ gp =
                    reinterpret_cast<const Pack<T, VEC>*>(input + row * (2 * d));
                const auto* __restrict__ up_p =
                    reinterpret_cast<const Pack<T, VEC>*>(input + row * (2 * d) + d);
                auto* __restrict__ dgp =
                    reinterpret_cast<Pack<T, VEC>*>(grad_in + row * (2 * d));
                auto* __restrict__ dup_p =
                    reinterpret_cast<Pack<T, VEC>*>(grad_in + row * (2 * d) + d);
                for (int64_t v = c0; v < dvec; v += cstep) {
                    const Pack<T, VEC> pdy = dyp[v];
                    const Pack<T, VEC> pg = gp[v];
                    const Pack<T, VEC> pu = up_p[v];
                    Pack<T, VEC> pdg, pdu;
#pragma unroll
                    for (int k = 0; k < VEC; ++k) {
                        const float dy = Scalar<T>::to_float(pdy.v[k]);
                        const float g = Scalar<T>::to_float(pg.v[k]);
                        const float u = Scalar<T>::to_float(pu.v[k]);
                        const float sig = 1.0f / (1.0f + expf(-g));
                        const float silu_g = g * sig;
                        const float dsilu = sig * (1.0f + g * (1.0f - sig));
                        pdg.v[k] = Scalar<T>::from(dy * u * dsilu);
                        pdu.v[k] = Scalar<T>::from(dy * silu_g);
                    }
                    dgp[v] = pdg;
                    dup_p[v] = pdu;
                }
            }
            return;
        }
    }

    for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
        const T* __restrict__ dy_row = grad + row * d;
        const T* __restrict__ in_base = input + row * (2 * d);
        T* __restrict__ gin_base = grad_in + row * (2 * d);
        for (int64_t col = c0; col < d; col += cstep) {
            const float dy = Scalar<T>::to_float(dy_row[col]);
            const float g = Scalar<T>::to_float(in_base[col]);
            const float u = Scalar<T>::to_float(in_base[d + col]);
            const float sig = 1.0f / (1.0f + expf(-g));
            const float silu_g = g * sig;
            const float dsilu = sig * (1.0f + g * (1.0f - sig));
            gin_base[col] = Scalar<T>::from(dy * u * dsilu);
            gin_base[d + col] = Scalar<T>::from(dy * silu_g);
        }
    }
}

// ---------------------------------------------------------------------------
// Fast 128-bit coalesced repeat_kv: [B, H_kv, S, D] -> [B, H_kv * rep, S, D]
// ---------------------------------------------------------------------------

template <typename T>
__global__ void repeat_kv_kernel(const T* __restrict__ src, T* __restrict__ dst, int64_t bh_kv,
                                 int64_t rep, int64_t inner) {
    constexpr int VEC = VecWidth128<T>::value;
    const bool vec_ok =
        (VEC > 1) && ((inner % VEC) == 0) && is_aligned_16(src) && is_aligned_16(dst);
    const int64_t c0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t cstep = static_cast<int64_t>(gridDim.x) * blockDim.x;

    if constexpr (VEC > 1) {
        if (vec_ok) {
            const int64_t ivec = inner / VEC;
            for (int64_t bh = blockIdx.y; bh < bh_kv; bh += gridDim.y) {
                const auto* __restrict__ sp =
                    reinterpret_cast<const Pack<T, VEC>*>(src + bh * inner);
                for (int64_t v = c0; v < ivec; v += cstep) {
                    const Pack<T, VEC> val = sp[v];
                    for (int64_t r = 0; r < rep; ++r) {
                        auto* __restrict__ dp =
                            reinterpret_cast<Pack<T, VEC>*>(dst + (bh * rep + r) * inner);
                        dp[v] = val;
                    }
                }
            }
            return;
        }
    }

    for (int64_t bh = blockIdx.y; bh < bh_kv; bh += gridDim.y) {
        const T* __restrict__ sr = src + bh * inner;
        for (int64_t c = c0; c < inner; c += cstep) {
            const T val = sr[c];
            for (int64_t r = 0; r < rep; ++r) {
                dst[(bh * rep + r) * inner + c] = val;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Split-KV GQA-grouped FlashDecoding Attention (Lq == 1)
//
// Each threadblock owns (batch, h_kv, split_id) and processes up to 4 query
// heads sharing that KV head in a SINGLE read pass of K and V via 128-bit
// vectorized loads, followed by a lightweight log-sum-exp split-combine pass.
// ---------------------------------------------------------------------------

template <typename T>
__device__ __forceinline__ void load_8_f32(const T* ptr, float dst[8]) {
    if constexpr (sizeof(T) == 2) {
        if (is_aligned_16(ptr)) {
            const Pack<T, 8> p = *reinterpret_cast<const Pack<T, 8>*>(ptr);
#pragma unroll
            for (int k = 0; k < 8; ++k) dst[k] = Scalar<T>::to_float(p.v[k]);
            return;
        }
    } else if constexpr (sizeof(T) == 4) {
        if (is_aligned_16(ptr)) {
            const Pack<T, 4> p0 = *reinterpret_cast<const Pack<T, 4>*>(ptr);
            const Pack<T, 4> p1 = *reinterpret_cast<const Pack<T, 4>*>(ptr + 4);
#pragma unroll
            for (int k = 0; k < 4; ++k) dst[k] = Scalar<T>::to_float(p0.v[k]);
#pragma unroll
            for (int k = 0; k < 4; ++k) dst[4 + k] = Scalar<T>::to_float(p1.v[k]);
            return;
        }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) dst[k] = Scalar<T>::to_float(ptr[k]);
}

template <typename T>
__global__ void gqa_decode_split_kernel(const T* __restrict__ q, const T* __restrict__ k_buf,
                                        const T* __restrict__ v_buf, float* __restrict__ partial_o,
                                        float* __restrict__ partial_m,
                                        float* __restrict__ partial_l, int64_t h_q, int64_t h_kv,
                                        int64_t skv, int head_dim, int num_splits, float scale) {
    constexpr int kChunkG = 4;
    const int split_id = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int b = blockIdx.z;
    const int g_total = static_cast<int>(h_q / h_kv);
    const int dim_threads = (head_dim <= 128) ? 16 : 32;
    const int tok_threads = kBlock / dim_threads; // 16 for D<=128, 8 for D<=256
    const int dim_stride = dim_threads * 8;       // 128 for D<=128, 256 for D<=256
    const int d_lane = threadIdx.x & (dim_threads - 1);
    const int t_lane = threadIdx.x / dim_threads;
    const int d_off = d_lane * 8;
    const bool valid_d = (d_off < head_dim);

    const int64_t kv_per_split = (skv + num_splits - 1) / num_splits;
    const int64_t kv_start = static_cast<int64_t>(split_id) * kv_per_split;
    const int64_t kv_end = (kv_start + kv_per_split < skv) ? (kv_start + kv_per_split) : skv;

    const int64_t kv_base_off = (static_cast<int64_t>(b) * h_kv + kv_head) * skv * head_dim;
    const T* __restrict__ k_head = k_buf + kv_base_off;
    const T* __restrict__ v_head = v_buf + kv_base_off;

    __shared__ float s_q[kChunkG][256];
    __shared__ float s_dot[kChunkG][kBlock];
    __shared__ float s_score[16][kChunkG];
    __shared__ float s_o[2048]; // tok_threads * dim_stride == 2048 (8 KB)
    __shared__ float s_m[16];
    __shared__ float s_l[16];

    for (int g0 = 0; g0 < g_total; g0 += kChunkG) {
        const int g_cur = (g_total - g0 < kChunkG) ? (g_total - g0) : kChunkG;

        // If this split has no tokens, write sentinel empty state.
        if (kv_start >= kv_end) {
            for (int gi = 0; gi < g_cur; ++gi) {
                const int h_idx = kv_head * g_total + g0 + gi;
                const int64_t slot =
                    (static_cast<int64_t>(b) * h_q + h_idx) * num_splits + split_id;
                if (threadIdx.x == 0) {
                    partial_m[slot] = -INFINITY;
                    partial_l[slot] = 0.0f;
                }
                if (threadIdx.x < head_dim) {
                    partial_o[slot * head_dim + threadIdx.x] = 0.0f;
                }
            }
            continue;
        }

        // Load scaled Q vectors for this chunk of heads into shared memory.
        for (int gi = 0; gi < g_cur; ++gi) {
            const int h_idx = kv_head * g_total + g0 + gi;
            const T* __restrict__ q_head =
                q + (static_cast<int64_t>(b) * h_q + h_idx) * head_dim;
            if (threadIdx.x < head_dim) {
                s_q[gi][threadIdx.x] = Scalar<T>::to_float(q_head[threadIdx.x]) * scale;
            }
        }
        __syncthreads();

        float m_loc[kChunkG];
        float l_loc[kChunkG];
        float acc_loc[kChunkG][8];
#pragma unroll
        for (int gi = 0; gi < kChunkG; ++gi) {
            m_loc[gi] = -INFINITY;
            l_loc[gi] = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) acc_loc[gi][k] = 0.0f;
        }

        // Iterate over KV tokens in lockstep so every thread hits __syncthreads().
        for (int64_t kv_base = kv_start; kv_base < kv_end; kv_base += tok_threads) {
            const int64_t kv = kv_base + t_lane;
            const bool valid_kv = (kv < kv_end);

            float kv_k[8];
            if (valid_kv && valid_d) {
                load_8_f32<T>(k_head + kv * head_dim + d_off, kv_k);
            } else {
#pragma unroll
                for (int k = 0; k < 8; ++k) kv_k[k] = 0.0f;
            }

            // Compute partial Q.K dots for all heads in this chunk.
            for (int gi = 0; gi < g_cur; ++gi) {
                float dot = 0.0f;
                if (valid_kv && valid_d) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) dot += kv_k[k] * s_q[gi][d_off + k];
                }
                s_dot[gi][threadIdx.x] = dot;
            }
            __syncthreads();

            // Parallel single-barrier reduction: lane gi (0..g_cur-1) sums all
            // dim_threads partial dots for head gi simultaneously, cutting 4
            // tree-reduction barriers down to 1!
            if (d_lane < g_cur) {
                const int gi = d_lane;
                const int base_idx = t_lane * dim_threads;
                float sum = 0.0f;
#pragma unroll
                for (int s = 0; s < 16; ++s) sum += s_dot[gi][base_idx + s];
                if (dim_threads == 32) {
#pragma unroll
                    for (int s = 16; s < 32; ++s) sum += s_dot[gi][base_idx + s];
                }
                s_score[t_lane][gi] = sum;
            }

            // Load V once (overlapped with reduction) and share across all g_cur heads!
            float kv_v[8];
            if (valid_kv && valid_d) {
                load_8_f32<T>(v_head + kv * head_dim + d_off, kv_v);
            } else {
#pragma unroll
                for (int k = 0; k < 8; ++k) kv_v[k] = 0.0f;
            }
            __syncthreads();

            if (valid_kv) {
                for (int gi = 0; gi < g_cur; ++gi) {
                    const float score = s_score[t_lane][gi];
                    const float m_new = fmaxf(m_loc[gi], score);
                    const float alpha = (l_loc[gi] > 0.0f) ? expf(m_loc[gi] - m_new) : 0.0f;
                    const float p = expf(score - m_new);
                    l_loc[gi] = l_loc[gi] * alpha + p;
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        acc_loc[gi][k] = acc_loc[gi][k] * alpha + p * kv_v[k];
                    }
                    m_loc[gi] = m_new;
                }
            }
        }

        // Reduce per-token-lane accumulators across tok_threads into split outputs.
        for (int gi = 0; gi < g_cur; ++gi) {
            if (d_lane == 0) {
                s_m[t_lane] = m_loc[gi];
                s_l[t_lane] = l_loc[gi];
            }
            if (valid_d) {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    s_o[t_lane * dim_stride + d_off + k] = acc_loc[gi][k];
                }
            }
            __syncthreads();

            const int h_idx = kv_head * g_total + g0 + gi;
            const int64_t slot =
                (static_cast<int64_t>(b) * h_q + h_idx) * num_splits + split_id;

            float m_max = -INFINITY;
            for (int t = 0; t < tok_threads; ++t) {
                if (s_l[t] > 0.0f) m_max = fmaxf(m_max, s_m[t]);
            }

            if (threadIdx.x == 0) {
                float l_sum = 0.0f;
                for (int t = 0; t < tok_threads; ++t) {
                    if (s_l[t] > 0.0f) l_sum += s_l[t] * expf(s_m[t] - m_max);
                }
                partial_m[slot] = (l_sum > 0.0f) ? m_max : -INFINITY;
                partial_l[slot] = l_sum;
            }
            if (threadIdx.x < head_dim) {
                float o_sum = 0.0f;
                for (int t = 0; t < tok_threads; ++t) {
                    if (s_l[t] > 0.0f) {
                        o_sum += s_o[t * dim_stride + threadIdx.x] * expf(s_m[t] - m_max);
                    }
                }
                partial_o[slot * head_dim + threadIdx.x] = o_sum;
            }
            __syncthreads();
        }
    }
}

template <typename T>
__global__ void gqa_decode_combine_kernel(const float* __restrict__ partial_o,
                                          const float* __restrict__ partial_m,
                                          const float* __restrict__ partial_l,
                                          T* __restrict__ out, int64_t h_q, int head_dim,
                                          int num_splits) {
    const int h_idx = blockIdx.x;
    const int b = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= head_dim) return;

    const int64_t base_slot = (static_cast<int64_t>(b) * h_q + h_idx) * num_splits;
    float m_max = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        if (partial_l[base_slot + s] > 0.0f) {
            m_max = fmaxf(m_max, partial_m[base_slot + s]);
        }
    }
    float l_sum = 0.0f;
    float o_sum = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float ls = partial_l[base_slot + s];
        if (ls > 0.0f) {
            const float w = expf(partial_m[base_slot + s] - m_max);
            l_sum += ls * w;
            o_sum += partial_o[(base_slot + s) * head_dim + d] * w;
        }
    }
    const float val = (l_sum > 0.0f) ? (o_sum / l_sum) : 0.0f;
    out[(static_cast<int64_t>(b) * h_q + h_idx) * head_dim + d] = Scalar<T>::from(val);
}

} // namespace

extern "C" {

int tp_musa_rms_norm_fwd(const void* x, const void* w, void* y, float* rstd, int dtype,
                         int64_t rows, int64_t cols, float eps, musaStream_t s) {
    if (rows <= 0 || cols <= 0) return 0;
    const unsigned int grid = static_cast<unsigned int>(rows < 65535 ? rows : 65535);
    const bool aligned = is_aligned_16(x) && is_aligned_16(y) && (w == nullptr || is_aligned_16(w));
    auto launch = [&](auto tag) {
        using T = decltype(tag);
        constexpr int VEC = VecWidth128<T>::value;
        if constexpr (VEC > 1) {
            if (aligned && (cols % VEC) == 0) {
                const int64_t nvec = cols / VEC;
                if (nvec <= 256) {
                    rms_norm_fwd_1pack_kernel<T, 256><<<grid, 256, 0, s>>>(
                        static_cast<const T*>(x), static_cast<const T*>(w), static_cast<T*>(y),
                        rstd, rows, cols, eps);
                    return;
                }
                if (nvec <= 512) {
                    rms_norm_fwd_1pack_kernel<T, 512><<<grid, 512, 0, s>>>(
                        static_cast<const T*>(x), static_cast<const T*>(w), static_cast<T*>(y),
                        rstd, rows, cols, eps);
                    return;
                }
            }
        }
        rms_norm_fwd_kernel<T><<<grid, kBlock, 0, s>>>(
            static_cast<const T*>(x), static_cast<const T*>(w), static_cast<T*>(y), rstd, rows,
            cols, eps);
    };
    switch (dtype) {
        case F32: launch(float{}); break;
        case F16: launch(__half{}); break;
        case BF16: launch(__mt_bfloat16{}); break;
        case F64: launch(double{}); break;
        default: return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_rms_norm_bwd(const void* dy, const void* x, const void* w, const float* rstd, void* dx,
                         float* dw_f32, int dtype, int64_t rows, int64_t cols, int need_dx,
                         int need_dw, musaStream_t s) {
    if (rows <= 0 || cols <= 0) return 0;
    const unsigned int grid = static_cast<unsigned int>(rows < 65535 ? rows : 65535);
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
    const int64_t total_rows = (half_dim > 0) ? (pairs / half_dim) : 0;
    const bool can_2d = (tokens > 0 && half_dim > 0 && (pairs % half_dim == 0) &&
                         (total_rows % tokens == 0) && is_aligned_16(input) &&
                         is_aligned_16(output));
    const int64_t outer = can_2d ? (total_rows / tokens) : 0;

    auto dispatch_c = [&](auto tag) -> int {
        using T = decltype(tag);
        constexpr int kPairsVec = (sizeof(T) == 2) ? 4 : ((sizeof(T) == 4) ? 2 : 1);
        const bool use_vec = can_2d && (kPairsVec > 1) && ((half_dim % kPairsVec) == 0) &&
                             ((half_dim / kPairsVec) <= kBlock);
        auto launch_pair = [&](auto ctag) -> int {
            using C = decltype(ctag);
            if constexpr (kPairsVec > 1) {
                if (use_vec) {
                    const int v_per_row = static_cast<int>(half_dim / kPairsVec);
                    const int rows_per_blk = (kBlock / v_per_row) > 0 ? (kBlock / v_per_row) : 1;
                    dim3 block(static_cast<unsigned int>(v_per_row),
                               static_cast<unsigned int>(rows_per_blk), 1);
                    const int64_t gx64 = (tokens + rows_per_blk - 1) / rows_per_blk;
                    dim3 grid(static_cast<unsigned int>(gx64 < 65535 ? gx64 : 65535),
                              static_cast<unsigned int>(outer < 65535 ? outer : 65535), 1);
                    rope_vec_kernel<T, C, kPairsVec><<<grid, block, 0, s>>>(
                        static_cast<const T*>(input), static_cast<const C*>(cos_t),
                        static_cast<const C*>(sin_t), static_cast<T*>(output), outer, tokens,
                        half_dim, table_rows, position_offset);
                    return 0;
                }
            }
            const unsigned int blocks = safe_grid_1d(pairs, kBlock, 65535);
            rope_kernel<T, C><<<blocks, kBlock, 0, s>>>(
                static_cast<const T*>(input), static_cast<const C*>(cos_t),
                static_cast<const C*>(sin_t), static_cast<T*>(output), pairs, tokens, half_dim,
                table_rows, position_offset);
            return 0;
        };
        switch (table_dtype) {
            case F32: return launch_pair(float{});
            case F16: return launch_pair(__half{});
            case BF16: return launch_pair(__mt_bfloat16{});
            case F64: return launch_pair(double{});
            default: return -1;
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
    switch (dtype) {
        case F32: {
            const unsigned int blocks = safe_grid_1d((n + 3) / 4, kBlock, 65535);
            silu_mul_kernel<float><<<blocks, kBlock, 0, s>>>(
                static_cast<const float*>(gate), static_cast<const float*>(up),
                static_cast<float*>(out), n);
            break;
        }
        case F16: {
            const unsigned int blocks = safe_grid_1d((n + 7) / 8, kBlock, 65535);
            silu_mul_kernel<__half><<<blocks, kBlock, 0, s>>>(
                static_cast<const __half*>(gate), static_cast<const __half*>(up),
                static_cast<__half*>(out), n);
            break;
        }
        case BF16: {
            const unsigned int blocks = safe_grid_1d((n + 7) / 8, kBlock, 65535);
            silu_mul_kernel<__mt_bfloat16><<<blocks, kBlock, 0, s>>>(
                static_cast<const __mt_bfloat16*>(gate), static_cast<const __mt_bfloat16*>(up),
                static_cast<__mt_bfloat16*>(out), n);
            break;
        }
        case F64: {
            const unsigned int blocks = safe_grid_1d((n + 1) / 2, kBlock, 65535);
            silu_mul_kernel<double><<<blocks, kBlock, 0, s>>>(
                static_cast<const double*>(gate), static_cast<const double*>(up),
                static_cast<double*>(out), n);
            break;
        }
        default:
            return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_silu_and_mul(const void* input, void* out, int dtype, int64_t rows, int64_t d,
                         musaStream_t s) {
    if (rows <= 0 || d <= 0) return 0;
    const unsigned int gy = static_cast<unsigned int>(rows < 65535 ? rows : 65535);
    switch (dtype) {
        case F32: {
            const int64_t cwork = ((d % 4) == 0) ? (d / 4) : d;
            dim3 grid(safe_grid_1d(cwork, kBlock, 65535), gy, 1);
            silu_and_mul_2d_kernel<float><<<grid, kBlock, 0, s>>>(
                static_cast<const float*>(input), static_cast<float*>(out), rows, d);
            break;
        }
        case F16: {
            const int64_t cwork = ((d % 8) == 0) ? (d / 8) : d;
            dim3 grid(safe_grid_1d(cwork, kBlock, 65535), gy, 1);
            silu_and_mul_2d_kernel<__half><<<grid, kBlock, 0, s>>>(
                static_cast<const __half*>(input), static_cast<__half*>(out), rows, d);
            break;
        }
        case BF16: {
            const int64_t cwork = ((d % 8) == 0) ? (d / 8) : d;
            dim3 grid(safe_grid_1d(cwork, kBlock, 65535), gy, 1);
            silu_and_mul_2d_kernel<__mt_bfloat16><<<grid, kBlock, 0, s>>>(
                static_cast<const __mt_bfloat16*>(input), static_cast<__mt_bfloat16*>(out), rows,
                d);
            break;
        }
        case F64: {
            const int64_t cwork = ((d % 2) == 0) ? (d / 2) : d;
            dim3 grid(safe_grid_1d(cwork, kBlock, 65535), gy, 1);
            silu_and_mul_2d_kernel<double><<<grid, kBlock, 0, s>>>(
                static_cast<const double*>(input), static_cast<double*>(out), rows, d);
            break;
        }
        default:
            return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_rope_neox(const void* input, const void* cos_t, const void* sin_t, void* output,
                      int dtype, int table_dtype, int64_t batch, int64_t heads, int64_t tokens,
                      int64_t half_dim, int negate_sin, musaStream_t s) {
    const int64_t pairs = batch * heads * tokens * half_dim;
    if (pairs <= 0) return 0;
    const bool aligned = is_aligned_16(input) && is_aligned_16(output);
    auto dispatch_c = [&](auto tag) -> int {
        using T = decltype(tag);
        constexpr int VEC = VecWidth128<T>::value;
        const bool use_vec =
            aligned && (VEC > 1) && ((half_dim % VEC) == 0) && ((half_dim / VEC) <= kBlock);
        auto launch_pair = [&](auto ctag) -> int {
            using C = decltype(ctag);
            if constexpr (VEC > 1) {
                if (use_vec) {
                    const int v_per_row = static_cast<int>(half_dim / VEC);
                    const int rows_per_blk = (kBlock / v_per_row) > 0 ? (kBlock / v_per_row) : 1;
                    dim3 block(static_cast<unsigned int>(v_per_row),
                               static_cast<unsigned int>(rows_per_blk), 1);
                    const int64_t gx64 = (tokens + rows_per_blk - 1) / rows_per_blk;
                    const int64_t bh = batch * heads;
                    dim3 grid(static_cast<unsigned int>(gx64 < 65535 ? gx64 : 65535),
                              static_cast<unsigned int>(bh < 65535 ? bh : 65535), 1);
                    rope_neox_vec_kernel<T, C, VEC><<<grid, block, 0, s>>>(
                        static_cast<const T*>(input), static_cast<const C*>(cos_t),
                        static_cast<const C*>(sin_t), static_cast<T*>(output), batch, heads,
                        tokens, half_dim, negate_sin);
                    return 0;
                }
            }
            const unsigned int blocks = safe_grid_1d(pairs, kBlock, 65535);
            rope_neox_kernel<T, C><<<blocks, kBlock, 0, s>>>(
                static_cast<const T*>(input), static_cast<const C*>(cos_t),
                static_cast<const C*>(sin_t), static_cast<T*>(output), pairs, heads, tokens,
                half_dim, negate_sin);
            return 0;
        };
        switch (table_dtype) {
            case F32: return launch_pair(float{});
            case F16: return launch_pair(__half{});
            case BF16: return launch_pair(__mt_bfloat16{});
            case F64: return launch_pair(double{});
            default: return -1;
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

int tp_musa_silu_and_mul_bwd(const void* grad, const void* input, void* grad_in, int dtype,
                             int64_t rows, int64_t d, musaStream_t s) {
    if (rows <= 0 || d <= 0) return 0;
    const unsigned int gy = static_cast<unsigned int>(rows < 65535 ? rows : 65535);
    switch (dtype) {
        case F32: {
            const int64_t cwork = ((d % 4) == 0) ? (d / 4) : d;
            dim3 grid(safe_grid_1d(cwork, kBlock, 65535), gy, 1);
            silu_and_mul_bwd_2d_kernel<float><<<grid, kBlock, 0, s>>>(
                static_cast<const float*>(grad), static_cast<const float*>(input),
                static_cast<float*>(grad_in), rows, d);
            break;
        }
        case F16: {
            const int64_t cwork = ((d % 8) == 0) ? (d / 8) : d;
            dim3 grid(safe_grid_1d(cwork, kBlock, 65535), gy, 1);
            silu_and_mul_bwd_2d_kernel<__half><<<grid, kBlock, 0, s>>>(
                static_cast<const __half*>(grad), static_cast<const __half*>(input),
                static_cast<__half*>(grad_in), rows, d);
            break;
        }
        case BF16: {
            const int64_t cwork = ((d % 8) == 0) ? (d / 8) : d;
            dim3 grid(safe_grid_1d(cwork, kBlock, 65535), gy, 1);
            silu_and_mul_bwd_2d_kernel<__mt_bfloat16><<<grid, kBlock, 0, s>>>(
                static_cast<const __mt_bfloat16*>(grad), static_cast<const __mt_bfloat16*>(input),
                static_cast<__mt_bfloat16*>(grad_in), rows, d);
            break;
        }
        case F64: {
            const int64_t cwork = ((d % 2) == 0) ? (d / 2) : d;
            dim3 grid(safe_grid_1d(cwork, kBlock, 65535), gy, 1);
            silu_and_mul_bwd_2d_kernel<double><<<grid, kBlock, 0, s>>>(
                static_cast<const double*>(grad), static_cast<const double*>(input),
                static_cast<double*>(grad_in), rows, d);
            break;
        }
        default:
            return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_repeat_kv(const void* src, void* dst, int dtype, int64_t b, int64_t h_kv, int64_t rep,
                      int64_t seq_len, int64_t head_dim, musaStream_t s) {
    const int64_t bh_kv = b * h_kv;
    const int64_t inner = seq_len * head_dim;
    if (bh_kv <= 0 || rep <= 0 || inner <= 0) return 0;
    const unsigned int gy = static_cast<unsigned int>(bh_kv < 65535 ? bh_kv : 65535);
    switch (dtype) {
        case F32: {
            const int64_t cwork = ((inner % 4) == 0) ? (inner / 4) : inner;
            dim3 grid(safe_grid_1d(cwork, kBlock, 65535), gy, 1);
            repeat_kv_kernel<float><<<grid, kBlock, 0, s>>>(
                static_cast<const float*>(src), static_cast<float*>(dst), bh_kv, rep, inner);
            break;
        }
        case F16: {
            const int64_t cwork = ((inner % 8) == 0) ? (inner / 8) : inner;
            dim3 grid(safe_grid_1d(cwork, kBlock, 65535), gy, 1);
            repeat_kv_kernel<__half><<<grid, kBlock, 0, s>>>(
                static_cast<const __half*>(src), static_cast<__half*>(dst), bh_kv, rep, inner);
            break;
        }
        case BF16: {
            const int64_t cwork = ((inner % 8) == 0) ? (inner / 8) : inner;
            dim3 grid(safe_grid_1d(cwork, kBlock, 65535), gy, 1);
            repeat_kv_kernel<__mt_bfloat16><<<grid, kBlock, 0, s>>>(
                static_cast<const __mt_bfloat16*>(src), static_cast<__mt_bfloat16*>(dst), bh_kv,
                rep, inner);
            break;
        }
        case F64: {
            const int64_t cwork = ((inner % 2) == 0) ? (inner / 2) : inner;
            dim3 grid(safe_grid_1d(cwork, kBlock, 65535), gy, 1);
            repeat_kv_kernel<double><<<grid, kBlock, 0, s>>>(
                static_cast<const double*>(src), static_cast<double*>(dst), bh_kv, rep, inner);
            break;
        }
        default:
            return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_gqa_decode_attn(const void* q, const void* k, const void* v, void* out, void* partial_o,
                            float* partial_m, float* partial_l, int dtype, int64_t b, int64_t h_q,
                            int64_t h_kv, int64_t skv, int64_t head_dim, int num_splits,
                            float scale, musaStream_t s) {
    if (b <= 0 || h_q <= 0 || h_kv <= 0 || skv <= 0 || head_dim <= 0 || head_dim > 256 ||
        (head_dim % 8) != 0 || (h_q % h_kv) != 0 || num_splits <= 0) {
        return -1;
    }
    const int d = static_cast<int>(head_dim);
    dim3 split_grid(static_cast<unsigned int>(num_splits), static_cast<unsigned int>(h_kv),
                    static_cast<unsigned int>(b));
    dim3 comb_grid(static_cast<unsigned int>(h_q), static_cast<unsigned int>(b), 1);
    const int comb_block = (d <= 128) ? 128 : 256;
    float* po = static_cast<float*>(partial_o);
    switch (dtype) {
        case F32:
            gqa_decode_split_kernel<float><<<split_grid, kBlock, 0, s>>>(
                static_cast<const float*>(q), static_cast<const float*>(k),
                static_cast<const float*>(v), po, partial_m, partial_l, h_q, h_kv, skv, d,
                num_splits, scale);
            gqa_decode_combine_kernel<float><<<comb_grid, comb_block, 0, s>>>(
                po, partial_m, partial_l, static_cast<float*>(out), h_q, d, num_splits);
            break;
        case F16:
            gqa_decode_split_kernel<__half><<<split_grid, kBlock, 0, s>>>(
                static_cast<const __half*>(q), static_cast<const __half*>(k),
                static_cast<const __half*>(v), po, partial_m, partial_l, h_q, h_kv, skv, d,
                num_splits, scale);
            gqa_decode_combine_kernel<__half><<<comb_grid, comb_block, 0, s>>>(
                po, partial_m, partial_l, static_cast<__half*>(out), h_q, d, num_splits);
            break;
        case BF16:
            gqa_decode_split_kernel<__mt_bfloat16><<<split_grid, kBlock, 0, s>>>(
                static_cast<const __mt_bfloat16*>(q), static_cast<const __mt_bfloat16*>(k),
                static_cast<const __mt_bfloat16*>(v), po, partial_m, partial_l, h_q, h_kv, skv, d,
                num_splits, scale);
            gqa_decode_combine_kernel<__mt_bfloat16><<<comb_grid, comb_block, 0, s>>>(
                po, partial_m, partial_l, static_cast<__mt_bfloat16*>(out), h_q, d, num_splits);
            break;
        default:
            return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

} // extern "C"
