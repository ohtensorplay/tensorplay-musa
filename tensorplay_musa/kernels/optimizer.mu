// Zero-sync, MUSAGraph-capturable device kernels for:
//   - AMP GradScaler (unscale + non-finite check, scale update)
//   - Multi-tensor fused Adam / AdamW (128-bit float4 vectorized for FP32)
//   - Multi-tensor fused SGD
//   - Multi-tensor foreach scalar / list arithmetic
//
// All tensor metadata is passed by value in kernel constant memory (batches of
// up to 32 tensors), eliminating host-to-device staging copies and stream syncs.

#include <cmath>
#include <cstdint>

#include "device.h"

namespace {

using namespace tpm;

constexpr int kChunkSize = 8192;
constexpr int kBlockSize = 256;
constexpr int kAdamBatchCap = 32;
constexpr int kForeachBatchCap = 64;

struct StepIncBatch {
    float* ptrs[kForeachBatchCap];
    int count;
};

struct AdamBatch {
    void* p[kAdamBatchCap];
    const void* g[kAdamBatchCap];
    void* m[kAdamBatchCap];
    void* v[kAdamBatchCap];
    void* vmax[kAdamBatchCap];
    const float* step_ptrs[kAdamBatchCap];
    int64_t step_vals[kAdamBatchCap];
    int64_t sizes[kAdamBatchCap];
    int block_offsets[kAdamBatchCap + 1];
    int count;
    int use_step_ptrs;
};

struct SgdBatch {
    void* p[kAdamBatchCap];
    const void* g[kAdamBatchCap];
    void* buf[kAdamBatchCap];
    int64_t sizes[kAdamBatchCap];
    int block_offsets[kAdamBatchCap + 1];
    int count;
};

struct Foreach1Batch {
    void* a[kForeachBatchCap];
    int64_t sizes[kForeachBatchCap];
    int block_offsets[kForeachBatchCap + 1];
    int count;
};

struct Foreach2Batch {
    void* dst[kForeachBatchCap];
    const void* src[kForeachBatchCap];
    int64_t sizes[kForeachBatchCap];
    int block_offsets[kForeachBatchCap + 1];
    int count;
};

__device__ __forceinline__ int find_tensor_idx(const int* block_offsets, int count, int bid) {
    int lo = 0, hi = count - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (block_offsets[mid] <= bid) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

// ---------------------------------------------------------------------------
// AMP GradScaler kernels
// ---------------------------------------------------------------------------

template <typename T>
__global__ void amp_unscale_check_kernel(Foreach1Batch batch, float* __restrict__ found_inf,
                                         const float* __restrict__ inv_scale) {
    const int bid = blockIdx.x;
    const int tidx = find_tensor_idx(batch.block_offsets, batch.count, bid);
    const int64_t off = static_cast<int64_t>(bid - batch.block_offsets[tidx]) * kChunkSize;
    const int64_t n = batch.sizes[tidx];
    const int64_t len = (n - off < kChunkSize) ? (n - off) : kChunkSize;
    T* g = static_cast<T*>(batch.a[tidx]) + off;
    const float inv = *inv_scale;
    bool bad = false;
    for (int64_t i = threadIdx.x; i < len; i += blockDim.x) {
        float v = Scalar<T>::to_float(Scalar<T>::load(g + i));
        if (std::isnan(v) || std::isinf(v)) {
            bad = true;
        } else {
            float scaled = v * inv;
            if (std::isnan(scaled) || std::isinf(scaled)) bad = true;
            Scalar<T>::store(g + i, Scalar<T>::from(scaled));
        }
    }
    if (bad) atomicExch(found_inf, 1.0f);
}

__global__ void amp_update_scale_kernel(float* __restrict__ scale,
                                        int32_t* __restrict__ growth_tracker,
                                        const float* __restrict__ found_inf, float growth_factor,
                                        float backoff_factor, int32_t growth_interval) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (*found_inf > 0.0f) {
            scale[0] = scale[0] * backoff_factor;
            growth_tracker[0] = 0;
        } else {
            int32_t next = growth_tracker[0] + 1;
            if (next >= growth_interval) {
                scale[0] = scale[0] * growth_factor;
                growth_tracker[0] = 0;
            } else {
                growth_tracker[0] = next;
            }
        }
    }
}

__global__ void increment_steps_kernel(StepIncBatch batch, const float* __restrict__ found_inf) {
    if (found_inf != nullptr && *found_inf > 0.0f) return;
    int i = threadIdx.x;
    if (i < batch.count) {
        batch.ptrs[i][0] += 1.0f;
    }
}

// ---------------------------------------------------------------------------
// Fused Multi-Tensor Adam / AdamW (128-bit float4 vectorized for FP32)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void adam_scalar_step(float& pv, float gv, float& mv, float& vv,
                                                 float lr, float beta1, float beta2, float eps,
                                                 float weight_decay, float step_size,
                                                 float inv_sqrt_bc2, int adamw, int maximize) {
    if (maximize) gv = -gv;
    if (weight_decay != 0.0f) {
        if (adamw) pv -= lr * weight_decay * pv;
        else gv += weight_decay * pv;
    }
    mv = beta1 * mv + (1.0f - beta1) * gv;
    vv = beta2 * vv + (1.0f - beta2) * gv * gv;
    const float denom = sqrtf(vv) * inv_sqrt_bc2 + eps;
    pv -= step_size * (mv / denom);
}

__global__ void fused_adam_f32_kernel(AdamBatch batch, float lr_scalar,
                                      const float* __restrict__ lr_ptr, float beta1, float beta2,
                                      float eps, float weight_decay, int adamw, int amsgrad,
                                      int maximize, const float* __restrict__ grad_scale,
                                      const float* __restrict__ found_inf) {
    if (found_inf != nullptr && *found_inf > 0.0f) return;
    const int bid = blockIdx.x;
    const int tidx = find_tensor_idx(batch.block_offsets, batch.count, bid);
    const int64_t off = static_cast<int64_t>(bid - batch.block_offsets[tidx]) * kChunkSize;
    const int64_t n = batch.sizes[tidx];
    const int64_t len = (n - off < kChunkSize) ? (n - off) : kChunkSize;

    const float lr = lr_ptr != nullptr ? *lr_ptr : lr_scalar;
    const float inv_scale = grad_scale != nullptr ? (1.0f / (*grad_scale)) : 1.0f;
    const double step = batch.use_step_ptrs ? static_cast<double>(*batch.step_ptrs[tidx])
                                            : static_cast<double>(batch.step_vals[tidx]);
    const float bc1 = static_cast<float>(1.0 - pow(static_cast<double>(beta1), step));
    const float bc2 = static_cast<float>(1.0 - pow(static_cast<double>(beta2), step));
    const float step_size = lr / bc1;
    const float inv_sqrt_bc2 = 1.0f / sqrtf(bc2);

    float* __restrict__ p = static_cast<float*>(batch.p[tidx]) + off;
    const float* __restrict__ g = static_cast<const float*>(batch.g[tidx]) + off;
    float* __restrict__ m = static_cast<float*>(batch.m[tidx]) + off;
    float* __restrict__ v = static_cast<float*>(batch.v[tidx]) + off;

    // 128-bit float4 vectorized path when 16-byte aligned and non-amsgrad.
    const bool aligned16 =
        !amsgrad && (((reinterpret_cast<uintptr_t>(p) | reinterpret_cast<uintptr_t>(g) |
                       reinterpret_cast<uintptr_t>(m) | reinterpret_cast<uintptr_t>(v)) &
                      15u) == 0);
    if (aligned16) {
        const int64_t n4 = len >> 2;
        auto* p4 = reinterpret_cast<float4*>(p);
        const auto* g4 = reinterpret_cast<const float4*>(g);
        auto* m4 = reinterpret_cast<float4*>(m);
        auto* v4 = reinterpret_cast<float4*>(v);
        for (int64_t i = threadIdx.x; i < n4; i += blockDim.x) {
            float4 pv = p4[i];
            float4 gv = g4[i];
            float4 mv = m4[i];
            float4 vv = v4[i];
            adam_scalar_step(pv.x, gv.x * inv_scale, mv.x, vv.x, lr, beta1, beta2, eps,
                             weight_decay, step_size, inv_sqrt_bc2, adamw, maximize);
            adam_scalar_step(pv.y, gv.y * inv_scale, mv.y, vv.y, lr, beta1, beta2, eps,
                             weight_decay, step_size, inv_sqrt_bc2, adamw, maximize);
            adam_scalar_step(pv.z, gv.z * inv_scale, mv.z, vv.z, lr, beta1, beta2, eps,
                             weight_decay, step_size, inv_sqrt_bc2, adamw, maximize);
            adam_scalar_step(pv.w, gv.w * inv_scale, mv.w, vv.w, lr, beta1, beta2, eps,
                             weight_decay, step_size, inv_sqrt_bc2, adamw, maximize);
            p4[i] = pv;
            m4[i] = mv;
            v4[i] = vv;
        }
        const int64_t tail_start = n4 << 2;
        for (int64_t i = tail_start + threadIdx.x; i < len; i += blockDim.x) {
            float pv = p[i], gv = g[i] * inv_scale, mv = m[i], vv = v[i];
            adam_scalar_step(pv, gv, mv, vv, lr, beta1, beta2, eps, weight_decay, step_size,
                             inv_sqrt_bc2, adamw, maximize);
            p[i] = pv;
            m[i] = mv;
            v[i] = vv;
        }
        return;
    }

    float* __restrict__ vmax = amsgrad ? (static_cast<float*>(batch.vmax[tidx]) + off) : nullptr;
    for (int64_t i = threadIdx.x; i < len; i += blockDim.x) {
        float pv = p[i];
        float gv = g[i] * inv_scale;
        if (maximize) gv = -gv;
        if (weight_decay != 0.0f) {
            if (adamw) pv -= lr * weight_decay * pv;
            else gv += weight_decay * pv;
        }
        float mv = beta1 * m[i] + (1.0f - beta1) * gv;
        float vv = beta2 * v[i] + (1.0f - beta2) * gv * gv;
        m[i] = mv;
        v[i] = vv;
        float denom;
        if (amsgrad) {
            float cur_max = fmaxf(vmax[i], vv);
            vmax[i] = cur_max;
            denom = sqrtf(cur_max) * inv_sqrt_bc2 + eps;
        } else {
            denom = sqrtf(vv) * inv_sqrt_bc2 + eps;
        }
        p[i] = pv - step_size * (mv / denom);
    }
}

template <typename T>
__global__ void fused_adam_generic_kernel(AdamBatch batch, float lr_scalar,
                                          const float* __restrict__ lr_ptr, float beta1,
                                          float beta2, float eps, float weight_decay, int adamw,
                                          int amsgrad, int maximize,
                                          const float* __restrict__ grad_scale,
                                          const float* __restrict__ found_inf) {
    if (found_inf != nullptr && *found_inf > 0.0f) return;
    const int bid = blockIdx.x;
    const int tidx = find_tensor_idx(batch.block_offsets, batch.count, bid);
    const int64_t off = static_cast<int64_t>(bid - batch.block_offsets[tidx]) * kChunkSize;
    const int64_t n = batch.sizes[tidx];
    const int64_t len = (n - off < kChunkSize) ? (n - off) : kChunkSize;

    const float lr = lr_ptr != nullptr ? *lr_ptr : lr_scalar;
    const float inv_scale = grad_scale != nullptr ? (1.0f / (*grad_scale)) : 1.0f;
    const double step = batch.use_step_ptrs ? static_cast<double>(*batch.step_ptrs[tidx])
                                            : static_cast<double>(batch.step_vals[tidx]);
    const float bc1 = static_cast<float>(1.0 - pow(static_cast<double>(beta1), step));
    const float bc2 = static_cast<float>(1.0 - pow(static_cast<double>(beta2), step));
    const float step_size = lr / bc1;
    const float inv_sqrt_bc2 = 1.0f / sqrtf(bc2);

    T* p = static_cast<T*>(batch.p[tidx]) + off;
    const T* g = static_cast<const T*>(batch.g[tidx]) + off;
    T* m = static_cast<T*>(batch.m[tidx]) + off;
    T* v = static_cast<T*>(batch.v[tidx]) + off;
    T* vmax = amsgrad ? (static_cast<T*>(batch.vmax[tidx]) + off) : nullptr;

    for (int64_t i = threadIdx.x; i < len; i += blockDim.x) {
        float pv = Scalar<T>::to_float(Scalar<T>::load(p + i));
        float gv = Scalar<T>::to_float(Scalar<T>::load(g + i)) * inv_scale;
        if (maximize) gv = -gv;
        if (weight_decay != 0.0f) {
            if (adamw) pv -= lr * weight_decay * pv;
            else gv += weight_decay * pv;
        }
        float mv = beta1 * Scalar<T>::to_float(Scalar<T>::load(m + i)) + (1.0f - beta1) * gv;
        float vv = beta2 * Scalar<T>::to_float(Scalar<T>::load(v + i)) + (1.0f - beta2) * gv * gv;
        Scalar<T>::store(m + i, Scalar<T>::from(mv));
        Scalar<T>::store(v + i, Scalar<T>::from(vv));
        float denom;
        if (amsgrad) {
            float prev_max = Scalar<T>::to_float(Scalar<T>::load(vmax + i));
            float cur_max = fmaxf(prev_max, vv);
            Scalar<T>::store(vmax + i, Scalar<T>::from(cur_max));
            denom = sqrtf(cur_max) * inv_sqrt_bc2 + eps;
        } else {
            denom = sqrtf(vv) * inv_sqrt_bc2 + eps;
        }
        pv -= step_size * (mv / denom);
        Scalar<T>::store(p + i, Scalar<T>::from(pv));
    }
}

// ---------------------------------------------------------------------------
// Fused Multi-Tensor SGD
// ---------------------------------------------------------------------------

template <typename T>
__global__ void fused_sgd_kernel(SgdBatch batch, float lr, float momentum, float dampening,
                                 float weight_decay, int nesterov, int first_momentum_step,
                                 int has_momentum_buf) {
    const int bid = blockIdx.x;
    const int tidx = find_tensor_idx(batch.block_offsets, batch.count, bid);
    const int64_t off = static_cast<int64_t>(bid - batch.block_offsets[tidx]) * kChunkSize;
    const int64_t n = batch.sizes[tidx];
    const int64_t len = (n - off < kChunkSize) ? (n - off) : kChunkSize;

    T* p = static_cast<T*>(batch.p[tidx]) + off;
    const T* g = static_cast<const T*>(batch.g[tidx]) + off;
    T* buf = has_momentum_buf ? (static_cast<T*>(batch.buf[tidx]) + off) : nullptr;

    for (int64_t i = threadIdx.x; i < len; i += blockDim.x) {
        float pv = Scalar<T>::to_float(Scalar<T>::load(p + i));
        float dp = Scalar<T>::to_float(Scalar<T>::load(g + i));
        if (weight_decay != 0.0f) dp += weight_decay * pv;
        if (momentum != 0.0f && buf != nullptr) {
            float b = first_momentum_step
                          ? dp
                          : (momentum * Scalar<T>::to_float(Scalar<T>::load(buf + i)) +
                             (1.0f - dampening) * dp);
            Scalar<T>::store(buf + i, Scalar<T>::from(b));
            dp = nesterov ? (dp + momentum * b) : b;
        }
        pv -= lr * dp;
        Scalar<T>::store(p + i, Scalar<T>::from(pv));
    }
}

// ---------------------------------------------------------------------------
// Multi-Tensor Foreach Arithmetic
// ---------------------------------------------------------------------------

template <typename T>
__global__ void foreach_scalar_inplace_kernel(Foreach1Batch batch, int op, float val) {
    const int bid = blockIdx.x;
    const int tidx = find_tensor_idx(batch.block_offsets, batch.count, bid);
    const int64_t off = static_cast<int64_t>(bid - batch.block_offsets[tidx]) * kChunkSize;
    const int64_t n = batch.sizes[tidx];
    const int64_t len = (n - off < kChunkSize) ? (n - off) : kChunkSize;
    T* p = static_cast<T*>(batch.a[tidx]) + off;
    for (int64_t i = threadIdx.x; i < len; i += blockDim.x) {
        float v = Scalar<T>::to_float(Scalar<T>::load(p + i));
        float out = v;
        if (op == 0) out = v + val;
        else if (op == 1) out = v - val;
        else if (op == 2) out = v * val;
        else if (op == 3) out = v / val;
        else if (op == 4) out = 0.0f;
        Scalar<T>::store(p + i, Scalar<T>::from(out));
    }
}

template <typename T>
__global__ void foreach_list_inplace_kernel(Foreach2Batch batch, int op, float alpha) {
    const int bid = blockIdx.x;
    const int tidx = find_tensor_idx(batch.block_offsets, batch.count, bid);
    const int64_t off = static_cast<int64_t>(bid - batch.block_offsets[tidx]) * kChunkSize;
    const int64_t n = batch.sizes[tidx];
    const int64_t len = (n - off < kChunkSize) ? (n - off) : kChunkSize;
    T* d = static_cast<T*>(batch.dst[tidx]) + off;
    const T* s = static_cast<const T*>(batch.src[tidx]) + off;
    for (int64_t i = threadIdx.x; i < len; i += blockDim.x) {
        float a = Scalar<T>::to_float(Scalar<T>::load(d + i));
        float b = Scalar<T>::to_float(Scalar<T>::load(s + i));
        float out = a;
        if (op == 0) out = a + alpha * b;
        else if (op == 1) out = a - alpha * b;
        else if (op == 2) out = a * b;
        else if (op == 3) out = a / b;
        else if (op == 4) out = b;
        Scalar<T>::store(d + i, Scalar<T>::from(out));
    }
}

} // namespace

extern "C" {

int tp_musa_amp_unscale_check_host(void* const* h_grads, const int64_t* h_sizes, int count,
                                   int dtype, float* found_inf, const float* inv_scale,
                                   musaStream_t s) {
    for (int start = 0; start < count; start += kForeachBatchCap) {
        Foreach1Batch b{};
        int total_blocks = 0;
        b.block_offsets[0] = 0;
        for (int i = start; i < count && b.count < kForeachBatchCap; ++i) {
            if (h_sizes[i] <= 0) continue;
            int k = b.count++;
            b.a[k] = h_grads[i];
            b.sizes[k] = h_sizes[i];
            total_blocks += static_cast<int>((h_sizes[i] + kChunkSize - 1) / kChunkSize);
            b.block_offsets[b.count] = total_blocks;
        }
        if (total_blocks == 0) continue;
        switch (dtype) {
            case F32:
                amp_unscale_check_kernel<float><<<total_blocks, kBlockSize, 0, s>>>(
                    b, found_inf, inv_scale);
                break;
            case F16:
                amp_unscale_check_kernel<__half><<<total_blocks, kBlockSize, 0, s>>>(
                    b, found_inf, inv_scale);
                break;
            case BF16:
                amp_unscale_check_kernel<__mt_bfloat16><<<total_blocks, kBlockSize, 0, s>>>(
                    b, found_inf, inv_scale);
                break;
            case F64:
                amp_unscale_check_kernel<double><<<total_blocks, kBlockSize, 0, s>>>(
                    b, found_inf, inv_scale);
                break;
            default:
                return -1;
        }
    }
    return static_cast<int>(musaGetLastError());
}

int tp_musa_amp_update_scale(float* scale, int32_t* growth_tracker, const float* found_inf,
                             float growth_factor, float backoff_factor, int32_t growth_interval,
                             musaStream_t s) {
    amp_update_scale_kernel<<<1, 1, 0, s>>>(scale, growth_tracker, found_inf, growth_factor,
                                            backoff_factor, growth_interval);
    return static_cast<int>(musaGetLastError());
}

int tp_musa_increment_steps_host(float* const* h_step_ptrs, int count, const float* found_inf,
                                 musaStream_t s) {
    for (int start = 0; start < count; start += kForeachBatchCap) {
        StepIncBatch b{};
        b.count = (count - start < kForeachBatchCap) ? (count - start) : kForeachBatchCap;
        for (int i = 0; i < b.count; ++i) b.ptrs[i] = h_step_ptrs[start + i];
        increment_steps_kernel<<<1, kForeachBatchCap, 0, s>>>(b, found_inf);
    }
    return static_cast<int>(musaGetLastError());
}

int tp_musa_fused_adam_host(void* const* h_params, void* const* h_grads, void* const* h_exp_avgs,
                            void* const* h_exp_avg_sqs, void* const* h_max_exp_avg_sqs,
                            const float* const* h_step_ptrs, const int64_t* h_step_vals,
                            const int64_t* h_sizes, int count, int dtype, float lr_scalar,
                            const float* lr_ptr, float beta1, float beta2, float eps,
                            float weight_decay, int adamw, int amsgrad, int maximize,
                            const float* grad_scale, const float* found_inf, musaStream_t s) {
    for (int start = 0; start < count; start += kAdamBatchCap) {
        AdamBatch b{};
        b.use_step_ptrs = (h_step_ptrs != nullptr) ? 1 : 0;
        int total_blocks = 0;
        b.block_offsets[0] = 0;
        for (int i = start; i < count && b.count < kAdamBatchCap; ++i) {
            if (h_sizes[i] <= 0) continue;
            int k = b.count++;
            b.p[k] = h_params[i];
            b.g[k] = h_grads[i];
            b.m[k] = h_exp_avgs[i];
            b.v[k] = h_exp_avg_sqs[i];
            b.vmax[k] = amsgrad ? h_max_exp_avg_sqs[i] : nullptr;
            b.step_ptrs[k] = h_step_ptrs != nullptr ? h_step_ptrs[i] : nullptr;
            b.step_vals[k] = h_step_vals != nullptr ? h_step_vals[i] : 0;
            b.sizes[k] = h_sizes[i];
            total_blocks += static_cast<int>((h_sizes[i] + kChunkSize - 1) / kChunkSize);
            b.block_offsets[b.count] = total_blocks;
        }
        if (total_blocks == 0) continue;
        switch (dtype) {
            case F32:
                fused_adam_f32_kernel<<<total_blocks, kBlockSize, 0, s>>>(
                    b, lr_scalar, lr_ptr, beta1, beta2, eps, weight_decay, adamw, amsgrad,
                    maximize, grad_scale, found_inf);
                break;
            case F16:
                fused_adam_generic_kernel<__half><<<total_blocks, kBlockSize, 0, s>>>(
                    b, lr_scalar, lr_ptr, beta1, beta2, eps, weight_decay, adamw, amsgrad,
                    maximize, grad_scale, found_inf);
                break;
            case BF16:
                fused_adam_generic_kernel<__mt_bfloat16><<<total_blocks, kBlockSize, 0, s>>>(
                    b, lr_scalar, lr_ptr, beta1, beta2, eps, weight_decay, adamw, amsgrad,
                    maximize, grad_scale, found_inf);
                break;
            case F64:
                fused_adam_generic_kernel<double><<<total_blocks, kBlockSize, 0, s>>>(
                    b, lr_scalar, lr_ptr, beta1, beta2, eps, weight_decay, adamw, amsgrad,
                    maximize, grad_scale, found_inf);
                break;
            default:
                return -1;
        }
    }
    return static_cast<int>(musaGetLastError());
}

int tp_musa_fused_sgd_host(void* const* h_params, void* const* h_grads, void* const* h_mom_bufs,
                           const int64_t* h_sizes, int count, int dtype, float lr, float momentum,
                           float dampening, float weight_decay, int nesterov,
                           int first_momentum_step, int has_momentum_buf, musaStream_t s) {
    for (int start = 0; start < count; start += kAdamBatchCap) {
        SgdBatch b{};
        int total_blocks = 0;
        b.block_offsets[0] = 0;
        for (int i = start; i < count && b.count < kAdamBatchCap; ++i) {
            if (h_sizes[i] <= 0) continue;
            int k = b.count++;
            b.p[k] = h_params[i];
            b.g[k] = h_grads[i];
            b.buf[k] = has_momentum_buf ? h_mom_bufs[i] : nullptr;
            b.sizes[k] = h_sizes[i];
            total_blocks += static_cast<int>((h_sizes[i] + kChunkSize - 1) / kChunkSize);
            b.block_offsets[b.count] = total_blocks;
        }
        if (total_blocks == 0) continue;
        switch (dtype) {
            case F32:
                fused_sgd_kernel<float><<<total_blocks, kBlockSize, 0, s>>>(
                    b, lr, momentum, dampening, weight_decay, nesterov, first_momentum_step,
                    has_momentum_buf);
                break;
            case F16:
                fused_sgd_kernel<__half><<<total_blocks, kBlockSize, 0, s>>>(
                    b, lr, momentum, dampening, weight_decay, nesterov, first_momentum_step,
                    has_momentum_buf);
                break;
            case BF16:
                fused_sgd_kernel<__mt_bfloat16><<<total_blocks, kBlockSize, 0, s>>>(
                    b, lr, momentum, dampening, weight_decay, nesterov, first_momentum_step,
                    has_momentum_buf);
                break;
            case F64:
                fused_sgd_kernel<double><<<total_blocks, kBlockSize, 0, s>>>(
                    b, lr, momentum, dampening, weight_decay, nesterov, first_momentum_step,
                    has_momentum_buf);
                break;
            default:
                return -1;
        }
    }
    return static_cast<int>(musaGetLastError());
}

int tp_musa_foreach_scalar_host(void* const* h_tensors, const int64_t* h_sizes, int count,
                                int dtype, int op, float val, musaStream_t s) {
    for (int start = 0; start < count; start += kForeachBatchCap) {
        Foreach1Batch b{};
        int total_blocks = 0;
        b.block_offsets[0] = 0;
        for (int i = start; i < count && b.count < kForeachBatchCap; ++i) {
            if (h_sizes[i] <= 0) continue;
            int k = b.count++;
            b.a[k] = h_tensors[i];
            b.sizes[k] = h_sizes[i];
            total_blocks += static_cast<int>((h_sizes[i] + kChunkSize - 1) / kChunkSize);
            b.block_offsets[b.count] = total_blocks;
        }
        if (total_blocks == 0) continue;
        switch (dtype) {
            case F32:
                foreach_scalar_inplace_kernel<float><<<total_blocks, kBlockSize, 0, s>>>(b, op,
                                                                                         val);
                break;
            case F16:
                foreach_scalar_inplace_kernel<__half><<<total_blocks, kBlockSize, 0, s>>>(b, op,
                                                                                          val);
                break;
            case BF16:
                foreach_scalar_inplace_kernel<__mt_bfloat16><<<total_blocks, kBlockSize, 0, s>>>(
                    b, op, val);
                break;
            case F64:
                foreach_scalar_inplace_kernel<double><<<total_blocks, kBlockSize, 0, s>>>(b, op,
                                                                                          val);
                break;
            default:
                return -1;
        }
    }
    return static_cast<int>(musaGetLastError());
}

int tp_musa_foreach_list_host(void* const* h_dsts, void* const* h_srcs, const int64_t* h_sizes,
                              int count, int dtype, int op, float alpha, musaStream_t s) {
    for (int start = 0; start < count; start += kForeachBatchCap) {
        Foreach2Batch b{};
        int total_blocks = 0;
        b.block_offsets[0] = 0;
        for (int i = start; i < count && b.count < kForeachBatchCap; ++i) {
            if (h_sizes[i] <= 0) continue;
            int k = b.count++;
            b.dst[k] = h_dsts[i];
            b.src[k] = h_srcs[i];
            b.sizes[k] = h_sizes[i];
            total_blocks += static_cast<int>((h_sizes[i] + kChunkSize - 1) / kChunkSize);
            b.block_offsets[b.count] = total_blocks;
        }
        if (total_blocks == 0) continue;
        switch (dtype) {
            case F32:
                foreach_list_inplace_kernel<float><<<total_blocks, kBlockSize, 0, s>>>(b, op,
                                                                                       alpha);
                break;
            case F16:
                foreach_list_inplace_kernel<__half><<<total_blocks, kBlockSize, 0, s>>>(b, op,
                                                                                        alpha);
                break;
            case BF16:
                foreach_list_inplace_kernel<__mt_bfloat16><<<total_blocks, kBlockSize, 0, s>>>(
                    b, op, alpha);
                break;
            case F64:
                foreach_list_inplace_kernel<double><<<total_blocks, kBlockSize, 0, s>>>(b, op,
                                                                                        alpha);
                break;
            default:
                return -1;
        }
    }
    return static_cast<int>(musaGetLastError());
}

} // extern "C"

template <typename T>
__global__ void fused_sgd_tensor_kernel(T* __restrict__ param, const T* __restrict__ grad,
                                        T* __restrict__ buf, int has_buf, int64_t n, float lr,
                                        float momentum, float weight_decay, float dampening,
                                        float grad_scale, int nesterov, int maximize,
                                        int is_first_step) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float p = Scalar<T>::to_float(param[idx]);
    float g = Scalar<T>::to_float(grad[idx]) * grad_scale;
    if (maximize) g = -g;
    if (weight_decay != 0.0f) g += weight_decay * p;
    if (momentum != 0.0f && has_buf) {
        float b = is_first_step ? g : (Scalar<T>::to_float(buf[idx]) * momentum + (1.0f - dampening) * g);
        buf[idx] = Scalar<T>::from(b);
        g = nesterov ? (g + momentum * b) : b;
    }
    param[idx] = Scalar<T>::from(p - lr * g);
}

template <typename T>
__global__ void foreach_unary_tensor_kernel(const T* __restrict__ src, T* __restrict__ dst,
                                            int64_t n, int op) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float x = Scalar<T>::to_float(src[idx]);
    float r = x;
    if (op == 0) r = -x;
    else if (op == 1) r = fabsf(x);
    else if (op == 2) r = sqrtf(x);
    dst[idx] = Scalar<T>::from(r);
}

template <typename T>
__global__ void foreach_ternary_tensor_kernel(const T* __restrict__ self_ptr,
                                              const T* __restrict__ t1, const T* __restrict__ t2,
                                              T* __restrict__ dst, int64_t n, int op, float val) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float s = Scalar<T>::to_float(self_ptr[idx]);
    float a = Scalar<T>::to_float(t1[idx]);
    float b = Scalar<T>::to_float(t2[idx]);
    float r = s;
    if (op == 0) r = s + val * a * b;
    else if (op == 1) r = s + val * (a / b);
    else if (op == 2) r = s + val * (a - s);
    dst[idx] = Scalar<T>::from(r);
}

extern "C" {

int tp_musa_fused_sgd_tensor(void* param, const void* grad, void* buf, int has_buf, int dtype,
                             int64_t n, float lr, float momentum, float weight_decay,
                             float dampening, float grad_scale, int nesterov, int maximize,
                             int is_first_step, musaStream_t s) {
    if (n == 0) return 0;
    int blocks = static_cast<int>((n + 255) / 256);
    switch (dtype) {
        case F32: fused_sgd_tensor_kernel<float><<<blocks, 256, 0, s>>>((float*)param, (const float*)grad, (float*)buf, has_buf, n, lr, momentum, weight_decay, dampening, grad_scale, nesterov, maximize, is_first_step); break;
        case F16: fused_sgd_tensor_kernel<__half><<<blocks, 256, 0, s>>>((__half*)param, (const __half*)grad, (__half*)buf, has_buf, n, lr, momentum, weight_decay, dampening, grad_scale, nesterov, maximize, is_first_step); break;
        case BF16: fused_sgd_tensor_kernel<__mt_bfloat16><<<blocks, 256, 0, s>>>((__mt_bfloat16*)param, (const __mt_bfloat16*)grad, (__mt_bfloat16*)buf, has_buf, n, lr, momentum, weight_decay, dampening, grad_scale, nesterov, maximize, is_first_step); break;
        case F64: fused_sgd_tensor_kernel<double><<<blocks, 256, 0, s>>>((double*)param, (const double*)grad, (double*)buf, has_buf, n, lr, momentum, weight_decay, dampening, grad_scale, nesterov, maximize, is_first_step); break;
        default: return -1;
    }
    return static_cast<int>(musaGetLastError());
}

int tp_musa_foreach_unary_tensor(const void* src, void* dst, int dtype, int64_t n, int op,
                                 musaStream_t s) {
    if (n == 0) return 0;
    int blocks = static_cast<int>((n + 255) / 256);
    switch (dtype) {
        case F32: foreach_unary_tensor_kernel<float><<<blocks, 256, 0, s>>>((const float*)src, (float*)dst, n, op); break;
        case F16: foreach_unary_tensor_kernel<__half><<<blocks, 256, 0, s>>>((const __half*)src, (__half*)dst, n, op); break;
        case BF16: foreach_unary_tensor_kernel<__mt_bfloat16><<<blocks, 256, 0, s>>>((const __mt_bfloat16*)src, (__mt_bfloat16*)dst, n, op); break;
        case F64: foreach_unary_tensor_kernel<double><<<blocks, 256, 0, s>>>((const double*)src, (double*)dst, n, op); break;
        default: return -1;
    }
    return static_cast<int>(musaGetLastError());
}

int tp_musa_foreach_ternary_tensor(const void* self_ptr, const void* t1, const void* t2, void* dst,
                                   int dtype, int64_t n, int op, float val, musaStream_t s) {
    if (n == 0) return 0;
    int blocks = static_cast<int>((n + 255) / 256);
    switch (dtype) {
        case F32: foreach_ternary_tensor_kernel<float><<<blocks, 256, 0, s>>>((const float*)self_ptr, (const float*)t1, (const float*)t2, (float*)dst, n, op, val); break;
        case F16: foreach_ternary_tensor_kernel<__half><<<blocks, 256, 0, s>>>((const __half*)self_ptr, (const __half*)t1, (const __half*)t2, (__half*)dst, n, op, val); break;
        case BF16: foreach_ternary_tensor_kernel<__mt_bfloat16><<<blocks, 256, 0, s>>>((const __mt_bfloat16*)self_ptr, (const __mt_bfloat16*)t1, (const __mt_bfloat16*)t2, (__mt_bfloat16*)dst, n, op, val); break;
        case F64: foreach_ternary_tensor_kernel<double><<<blocks, 256, 0, s>>>((const double*)self_ptr, (const double*)t1, (const double*)t2, (double*)dst, n, op, val); break;
        default: return -1;
    }
    return static_cast<int>(musaGetLastError());
}

} // extern "C"
