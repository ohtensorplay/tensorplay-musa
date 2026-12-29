// Native MUSA device kernels for NN activation backwards, softmax backward,
// clamp, pow, and elementwise losses.

#include <cmath>
#include <cstdint>

#include "device.h"

namespace {

using namespace tpm;

inline int grid_for(int64_t n, int block = 256) {
    return static_cast<int>((n + block - 1) / block);
}

// Activation & Softmax Backwards
// ---------------------------------------------------------------------------

template <typename T>
__global__ void silu_bwd_kernel(const T* __restrict__ dy, const T* __restrict__ x,
                                T* __restrict__ dx, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float xv = Scalar<T>::to_float(Scalar<T>::load(x + i));
    float g = Scalar<T>::to_float(Scalar<T>::load(dy + i));
    float sig = 1.0f / (1.0f + expf(-xv));
    float d = sig * (1.0f + xv * (1.0f - sig));
    Scalar<T>::store(dx + i, Scalar<T>::from(g * d));
}

template <typename T>
__global__ void gelu_bwd_kernel(const T* __restrict__ dy, const T* __restrict__ x,
                                T* __restrict__ dx, int64_t n, int tanh_approx) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float xv = Scalar<T>::to_float(Scalar<T>::load(x + i));
    float g = Scalar<T>::to_float(Scalar<T>::load(dy + i));
    float d;
    if (tanh_approx) {
        constexpr float kBeta = 0.7978845608028654f; // sqrt(2/pi)
        constexpr float kKappa = 0.044715f;
        float x2 = xv * xv;
        float x3 = x2 * xv;
        float inner = kBeta * (xv + kKappa * x3);
        float th = tanhf(inner);
        float sech2 = 1.0f - th * th;
        d = 0.5f * (1.0f + th) + 0.5f * xv * sech2 * kBeta * (1.0f + 3.0f * kKappa * x2);
    } else {
        constexpr float kInvSqrt2 = 0.7071067811865475f;
        constexpr float kInvSqrt2Pi = 0.3989422804014327f;
        float cdf = 0.5f * (1.0f + erff(xv * kInvSqrt2));
        float pdf = kInvSqrt2Pi * expf(-0.5f * xv * xv);
        d = cdf + xv * pdf;
    }
    Scalar<T>::store(dx + i, Scalar<T>::from(g * d));
}

template <typename T>
__global__ void softmax_bwd_kernel(const T* __restrict__ dy, const T* __restrict__ y,
                                   T* __restrict__ dx, int64_t rows, int64_t cols, int is_log) {
    const int64_t row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float sdata[256];
    const T* dy_r = dy + row * cols;
    const T* y_r = y + row * cols;
    T* dx_r = dx + row * cols;

    float acc = 0.0f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float g = Scalar<T>::to_float(Scalar<T>::load(dy_r + c));
        if (is_log) {
            acc += g;
        } else {
            float p = Scalar<T>::to_float(Scalar<T>::load(y_r + c));
            acc += g * p;
        }
    }
    sdata[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        __syncthreads();
    }
    const float sum_val = sdata[0];
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float g = Scalar<T>::to_float(Scalar<T>::load(dy_r + c));
        float p = Scalar<T>::to_float(Scalar<T>::load(y_r + c));
        float res = is_log ? (g - expf(p) * sum_val) : (p * (g - sum_val));
        Scalar<T>::store(dx_r + c, Scalar<T>::from(res));
    }
}

// ---------------------------------------------------------------------------
// Clamp, Pow, Tril/Triu, Flip, Roll, Constant Pad ND
// ---------------------------------------------------------------------------

template <typename T>
__global__ void clamp_kernel(const T* __restrict__ src, T* __restrict__ dst, int64_t n,
                             int has_min, double min_v, int has_max, double max_v) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = Scalar<T>::to_float(Scalar<T>::load(src + i));
    if (has_min && v < static_cast<float>(min_v)) v = static_cast<float>(min_v);
    if (has_max && v > static_cast<float>(max_v)) v = static_cast<float>(max_v);
    Scalar<T>::store(dst + i, Scalar<T>::from(v));
}

template <typename T>
__global__ void clamp_int_kernel(const T* __restrict__ src, T* __restrict__ dst, int64_t n,
                                 int has_min, int64_t min_v, int has_max, int64_t max_v) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int64_t v = static_cast<int64_t>(src[i]);
    if (has_min && v < min_v) v = min_v;
    if (has_max && v > max_v) v = max_v;
    dst[i] = static_cast<T>(v);
}

template <typename T>
__global__ void clamp_bwd_kernel(const T* __restrict__ dy, const T* __restrict__ x,
                                 T* __restrict__ dx, int64_t n, int has_min, double min_v,
                                 int has_max, double max_v) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = Scalar<T>::to_float(Scalar<T>::load(x + i));
    bool keep = true;
    if (has_min && v < static_cast<float>(min_v)) keep = false;
    if (has_max && v > static_cast<float>(max_v)) keep = false;
    float g = keep ? Scalar<T>::to_float(Scalar<T>::load(dy + i)) : 0.0f;
    Scalar<T>::store(dx + i, Scalar<T>::from(g));
}

template <typename T>
__global__ void pow_scalar_kernel(const T* __restrict__ src, T* __restrict__ dst, int64_t n,
                                  float exp_v) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = Scalar<T>::to_float(Scalar<T>::load(src + i));
    float r;
    if (exp_v == 2.0f) r = v * v;
    else if (exp_v == 0.5f) r = sqrtf(v);
    else if (exp_v == -1.0f) r = 1.0f / v;
    else r = powf(v, exp_v);
    Scalar<T>::store(dst + i, Scalar<T>::from(r));
}

template <typename T>
__global__ void pow_tensor_kernel(const T* __restrict__ a, const T* __restrict__ b,
                                  T* __restrict__ dst, Geo g) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= g.n) return;
    float av = Scalar<T>::to_float(Scalar<T>::load(a + geo_offset(g, i, g.a_stride)));
    float bv = Scalar<T>::to_float(Scalar<T>::load(b + geo_offset(g, i, g.b_stride)));
    Scalar<T>::store(dst + geo_offset(g, i, g.c_stride), Scalar<T>::from(powf(av, bv)));
}


template <typename T>
__global__ void act_bwd_kernel(const T* dy, const T* xy, T* dx, int64_t n, int op, float p0,
                               float p1, float p2) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float g = Scalar<T>::to_float(dy[idx]);
    float x = Scalar<T>::to_float(xy[idx]);
    float out = 0.0f;
    switch (op) {
        case 0: // sigmoid_backward(dy, output)
            out = g * x * (1.0f - x);
            break;
        case 1: // tanh_backward(dy, output)
            out = g * (1.0f - x * x);
            break;
        case 2: // leaky_relu_backward(dy, self, negative_slope)
            out = (x > 0.0f) ? g : g * p0;
            break;
        case 3: // elu_backward(dy, alpha=p0, scale=p1, input_scale=p2, is_result encoded as op==3 vs 9)
            out = (x > 0.0f) ? g * p1 : g * p0 * p1 * p2 * expf(x * p2);
            break;
        case 9: // elu_backward with is_result=true
            out = (x > 0.0f) ? g * p1 : g * (x + p0 * p1) * p2;
            break;
        case 4: // hardtanh_backward(dy, self, min_val=p0, max_val=p1)
            out = (x <= p0 || x >= p1) ? 0.0f : g;
            break;
        case 5: // hardsigmoid_backward(dy, self)
            out = (x > -3.0f && x < 3.0f) ? g * (1.0f / 6.0f) : 0.0f;
            break;
        case 6: // hardswish_backward(dy, self)
            if (x < -3.0f) out = 0.0f;
            else if (x > 3.0f) out = g;
            else out = g * (x * (1.0f / 3.0f) + 0.5f);
            break;
        case 7: { // mish_backward(dy, self)
            float sp = (x > 20.0f) ? x : log1pf(expf(x));
            float t = tanhf(sp);
            float s = 1.0f / (1.0f + expf(-x));
            out = g * (t + x * s * (1.0f - t * t));
            break;
        }
        case 8: { // softplus_backward(dy, self, beta=p0, threshold=p1)
            float bx = p0 * x;
            out = (bx > p1) ? g : g * (1.0f / (1.0f + expf(-bx)));
            break;
        }
        default: out = g; break;
    }
    dx[idx] = Scalar<T>::from(out);
}

template <typename T>
__global__ void loss_elem_kernel(const T* a, const T* b, T* out, int64_t n, int kind, float p0) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float x = Scalar<T>::to_float(a[idx]);
    float y = Scalar<T>::to_float(b[idx]);
    float res = 0.0f;
    switch (kind) {
        case 0: { // mse
            float d = x - y;
            res = d * d;
            break;
        }
        case 1: // l1
            res = fabsf(x - y);
            break;
        case 2: { // smooth_l1 (p0 = beta)
            float d = fabsf(x - y);
            res = (p0 > 0.0f && d < p0) ? (0.5f * d * d / p0) : (d - 0.5f * p0);
            break;
        }
        case 3: { // huber (p0 = delta)
            float d = fabsf(x - y);
            res = (d < p0) ? (0.5f * d * d) : (p0 * (d - 0.5f * p0));
            break;
        }
        case 4: { // bce
            float l1 = fmaxf(logf(x), -100.0f);
            float l2 = fmaxf(logf(1.0f - x), -100.0f);
            res = -(y * l1 + (1.0f - y) * l2);
            break;
        }
        case 5: { // bce_with_logits
            float m = fmaxf(-x, 0.0f);
            res = (1.0f - y) * x + m + logf(expf(-m) + expf(-x - m));
            break;
        }
        case 6: { // kl_div (p0 != 0 -> log_target)
            if (p0 != 0.0f) res = expf(y) * (y - x);
            else res = (y > 0.0f) ? y * (logf(y) - x) : 0.0f;
            break;
        }
    }
    out[idx] = Scalar<T>::from(res);
}

template <typename T>
__global__ void loss_bwd_elem_kernel(const T* dy, const T* a, const T* b, T* dx, int64_t n,
                                     int kind, float scale, float p0) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float g = Scalar<T>::to_float(dy[idx]) * scale;
    float x = Scalar<T>::to_float(a[idx]);
    float y = Scalar<T>::to_float(b[idx]);
    float res = 0.0f;
    switch (kind) {
        case 0: // mse_bwd
            res = 2.0f * (x - y) * g;
            break;
        case 1: { // l1_bwd
            float d = x - y;
            res = ((d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f)) * g;
            break;
        }
        case 2: { // smooth_l1_bwd (p0 = beta)
            float d = x - y;
            if (p0 > 0.0f && fabsf(d) < p0) res = (d / p0) * g;
            else res = ((d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f)) * g;
            break;
        }
        case 3: { // huber_bwd (p0 = delta)
            float d = x - y;
            if (fabsf(d) < p0) res = d * g;
            else res = ((d > 0.0f) ? p0 : ((d < 0.0f) ? -p0 : 0.0f)) * g;
            break;
        }
        case 4: { // bce_bwd
            float denom = fmaxf(x * (1.0f - x), 1e-12f);
            res = g * (x - y) / denom;
            break;
        }
        case 5: { // bce_with_logits_bwd
            float sig = 1.0f / (1.0f + expf(-x));
            res = g * (sig - y);
            break;
        }
    }
    dx[idx] = Scalar<T>::from(res);
}


} // namespace

using namespace tpm;

extern "C" {

int tp_musa_silu_bwd(const void* dy, const void* x, void* dx, int dtype, int64_t n,
                     musaStream_t s) {
    if (n <= 0) return 0;
    switch (dtype) {
        case F32:
            silu_bwd_kernel<float><<<grid_for(n), 256, 0, s>>>(
                static_cast<const float*>(dy), static_cast<const float*>(x),
                static_cast<float*>(dx), n);
            break;
        case F16:
            silu_bwd_kernel<__half><<<grid_for(n), 256, 0, s>>>(
                static_cast<const __half*>(dy), static_cast<const __half*>(x),
                static_cast<__half*>(dx), n);
            break;
        case BF16:
            silu_bwd_kernel<__mt_bfloat16><<<grid_for(n), 256, 0, s>>>(
                static_cast<const __mt_bfloat16*>(dy), static_cast<const __mt_bfloat16*>(x),
                static_cast<__mt_bfloat16*>(dx), n);
            break;
        case F64:
            silu_bwd_kernel<double><<<grid_for(n), 256, 0, s>>>(
                static_cast<const double*>(dy), static_cast<const double*>(x),
                static_cast<double*>(dx), n);
            break;
        default:
            return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_gelu_bwd(const void* dy, const void* x, void* dx, int dtype, int64_t n,
                     int tanh_approx, musaStream_t s) {
    if (n <= 0) return 0;
    switch (dtype) {
        case F32:
            gelu_bwd_kernel<float><<<grid_for(n), 256, 0, s>>>(
                static_cast<const float*>(dy), static_cast<const float*>(x),
                static_cast<float*>(dx), n, tanh_approx);
            break;
        case F16:
            gelu_bwd_kernel<__half><<<grid_for(n), 256, 0, s>>>(
                static_cast<const __half*>(dy), static_cast<const __half*>(x),
                static_cast<__half*>(dx), n, tanh_approx);
            break;
        case BF16:
            gelu_bwd_kernel<__mt_bfloat16><<<grid_for(n), 256, 0, s>>>(
                static_cast<const __mt_bfloat16*>(dy), static_cast<const __mt_bfloat16*>(x),
                static_cast<__mt_bfloat16*>(dx), n, tanh_approx);
            break;
        case F64:
            gelu_bwd_kernel<double><<<grid_for(n), 256, 0, s>>>(
                static_cast<const double*>(dy), static_cast<const double*>(x),
                static_cast<double*>(dx), n, tanh_approx);
            break;
        default:
            return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_softmax_bwd(const void* dy, const void* y, void* dx, int dtype, int64_t rows,
                        int64_t cols, int is_log, musaStream_t s) {
    if (rows <= 0 || cols <= 0) return 0;
    switch (dtype) {
        case F32:
            softmax_bwd_kernel<float><<<static_cast<int>(rows), 256, 0, s>>>(
                static_cast<const float*>(dy), static_cast<const float*>(y),
                static_cast<float*>(dx), rows, cols, is_log);
            break;
        case F16:
            softmax_bwd_kernel<__half><<<static_cast<int>(rows), 256, 0, s>>>(
                static_cast<const __half*>(dy), static_cast<const __half*>(y),
                static_cast<__half*>(dx), rows, cols, is_log);
            break;
        case BF16:
            softmax_bwd_kernel<__mt_bfloat16><<<static_cast<int>(rows), 256, 0, s>>>(
                static_cast<const __mt_bfloat16*>(dy), static_cast<const __mt_bfloat16*>(y),
                static_cast<__mt_bfloat16*>(dx), rows, cols, is_log);
            break;
        case F64:
            softmax_bwd_kernel<double><<<static_cast<int>(rows), 256, 0, s>>>(
                static_cast<const double*>(dy), static_cast<const double*>(y),
                static_cast<double*>(dx), rows, cols, is_log);
            break;
        default:
            return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_clamp(const void* src, void* dst, int dtype, int64_t n, int has_min, double min_f,
                  int64_t min_i, int has_max, double max_f, int64_t max_i, musaStream_t s) {
    if (n <= 0) return 0;
    const int blocks = grid_for(n);
    switch (dtype) {
        case F32:
            clamp_kernel<float><<<blocks, 256, 0, s>>>(
                static_cast<const float*>(src), static_cast<float*>(dst), n, has_min, min_f,
                has_max, max_f);
            break;
        case F16:
            clamp_kernel<__half><<<blocks, 256, 0, s>>>(
                static_cast<const __half*>(src), static_cast<__half*>(dst), n, has_min, min_f,
                has_max, max_f);
            break;
        case BF16:
            clamp_kernel<__mt_bfloat16><<<blocks, 256, 0, s>>>(
                static_cast<const __mt_bfloat16*>(src), static_cast<__mt_bfloat16*>(dst), n,
                has_min, min_f, has_max, max_f);
            break;
        case F64:
            clamp_kernel<double><<<blocks, 256, 0, s>>>(
                static_cast<const double*>(src), static_cast<double*>(dst), n, has_min, min_f,
                has_max, max_f);
            break;
        case I64:
            clamp_int_kernel<int64_t><<<blocks, 256, 0, s>>>(
                static_cast<const int64_t*>(src), static_cast<int64_t*>(dst), n, has_min, min_i,
                has_max, max_i);
            break;
        case I32:
            clamp_int_kernel<int32_t><<<blocks, 256, 0, s>>>(
                static_cast<const int32_t*>(src), static_cast<int32_t*>(dst), n, has_min, min_i,
                has_max, max_i);
            break;
        default:
            return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_clamp_bwd(const void* dy, const void* x, void* dx, int dtype, int64_t n, int has_min,
                      double min_f, int has_max, double max_f, musaStream_t s) {
    if (n <= 0) return 0;
    const int blocks = grid_for(n);
    switch (dtype) {
        case F32:
            clamp_bwd_kernel<float><<<blocks, 256, 0, s>>>(
                static_cast<const float*>(dy), static_cast<const float*>(x),
                static_cast<float*>(dx), n, has_min, min_f, has_max, max_f);
            break;
        case F16:
            clamp_bwd_kernel<__half><<<blocks, 256, 0, s>>>(
                static_cast<const __half*>(dy), static_cast<const __half*>(x),
                static_cast<__half*>(dx), n, has_min, min_f, has_max, max_f);
            break;
        case BF16:
            clamp_bwd_kernel<__mt_bfloat16><<<blocks, 256, 0, s>>>(
                static_cast<const __mt_bfloat16*>(dy), static_cast<const __mt_bfloat16*>(x),
                static_cast<__mt_bfloat16*>(dx), n, has_min, min_f, has_max, max_f);
            break;
        case F64:
            clamp_bwd_kernel<double><<<blocks, 256, 0, s>>>(
                static_cast<const double*>(dy), static_cast<const double*>(x),
                static_cast<double*>(dx), n, has_min, min_f, has_max, max_f);
            break;
        default:
            return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_pow_scalar(const void* src, void* dst, int dtype, int64_t n, double exp_v,
                       musaStream_t s) {
    if (n <= 0) return 0;
    const int blocks = grid_for(n);
    const float ef = static_cast<float>(exp_v);
    switch (dtype) {
        case F32:
            pow_scalar_kernel<float><<<blocks, 256, 0, s>>>(
                static_cast<const float*>(src), static_cast<float*>(dst), n, ef);
            break;
        case F16:
            pow_scalar_kernel<__half><<<blocks, 256, 0, s>>>(
                static_cast<const __half*>(src), static_cast<__half*>(dst), n, ef);
            break;
        case BF16:
            pow_scalar_kernel<__mt_bfloat16><<<blocks, 256, 0, s>>>(
                static_cast<const __mt_bfloat16*>(src), static_cast<__mt_bfloat16*>(dst), n, ef);
            break;
        case F64:
            pow_scalar_kernel<double><<<blocks, 256, 0, s>>>(
                static_cast<const double*>(src), static_cast<double*>(dst), n, ef);
            break;
        default:
            return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_pow_tensor(const void* a, const void* b, void* dst, int dtype, Geo g, musaStream_t s) {
    if (g.n <= 0) return 0;
    const int blocks = grid_for(g.n);
    switch (dtype) {
        case F32:
            pow_tensor_kernel<float><<<blocks, 256, 0, s>>>(
                static_cast<const float*>(a), static_cast<const float*>(b),
                static_cast<float*>(dst), g);
            break;
        case F16:
            pow_tensor_kernel<__half><<<blocks, 256, 0, s>>>(
                static_cast<const __half*>(a), static_cast<const __half*>(b),
                static_cast<__half*>(dst), g);
            break;
        case BF16:
            pow_tensor_kernel<__mt_bfloat16><<<blocks, 256, 0, s>>>(
                static_cast<const __mt_bfloat16*>(a), static_cast<const __mt_bfloat16*>(b),
                static_cast<__mt_bfloat16*>(dst), g);
            break;
        case F64:
            pow_tensor_kernel<double><<<blocks, 256, 0, s>>>(
                static_cast<const double*>(a), static_cast<const double*>(b),
                static_cast<double*>(dst), g);
            break;
        default:
            return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}



int tp_musa_act_bwd(const void* dy, const void* xy, void* dx, int dtype, int64_t n, int op,
                    float p0, float p1, float p2, musaStream_t s) {
    if (n == 0) return 0;
    int blocks = static_cast<int>((n + 255) / 256);
    switch (dtype) {
        case F32: act_bwd_kernel<float><<<blocks, 256, 0, s>>>((const float*)dy, (const float*)xy, (float*)dx, n, op, p0, p1, p2); break;
        case F16: act_bwd_kernel<__half><<<blocks, 256, 0, s>>>((const __half*)dy, (const __half*)xy, (__half*)dx, n, op, p0, p1, p2); break;
        case BF16: act_bwd_kernel<__mt_bfloat16><<<blocks, 256, 0, s>>>((const __mt_bfloat16*)dy, (const __mt_bfloat16*)xy, (__mt_bfloat16*)dx, n, op, p0, p1, p2); break;
        case F64: act_bwd_kernel<double><<<blocks, 256, 0, s>>>((const double*)dy, (const double*)xy, (double*)dx, n, op, p0, p1, p2); break;
        default: return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_loss_elem(const void* a, const void* b, void* out, int dtype, int64_t n, int kind,
                      float p0, musaStream_t s) {
    if (n == 0) return 0;
    int blocks = static_cast<int>((n + 255) / 256);
    switch (dtype) {
        case F32: loss_elem_kernel<float><<<blocks, 256, 0, s>>>((const float*)a, (const float*)b, (float*)out, n, kind, p0); break;
        case F16: loss_elem_kernel<__half><<<blocks, 256, 0, s>>>((const __half*)a, (const __half*)b, (__half*)out, n, kind, p0); break;
        case BF16: loss_elem_kernel<__mt_bfloat16><<<blocks, 256, 0, s>>>((const __mt_bfloat16*)a, (const __mt_bfloat16*)b, (__mt_bfloat16*)out, n, kind, p0); break;
        case F64: loss_elem_kernel<double><<<blocks, 256, 0, s>>>((const double*)a, (const double*)b, (double*)out, n, kind, p0); break;
        default: return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

int tp_musa_loss_bwd_elem(const void* dy, const void* a, const void* b, void* dx, int dtype,
                          int64_t n, int kind, float scale, float p0, musaStream_t s) {
    if (n == 0) return 0;
    int blocks = static_cast<int>((n + 255) / 256);
    switch (dtype) {
        case F32: loss_bwd_elem_kernel<float><<<blocks, 256, 0, s>>>((const float*)dy, (const float*)a, (const float*)b, (float*)dx, n, kind, scale, p0); break;
        case F16: loss_bwd_elem_kernel<__half><<<blocks, 256, 0, s>>>((const __half*)dy, (const __half*)a, (const __half*)b, (__half*)dx, n, kind, scale, p0); break;
        case BF16: loss_bwd_elem_kernel<__mt_bfloat16><<<blocks, 256, 0, s>>>((const __mt_bfloat16*)dy, (const __mt_bfloat16*)a, (const __mt_bfloat16*)b, (__mt_bfloat16*)dx, n, kind, scale, p0); break;
        case F64: loss_bwd_elem_kernel<double><<<blocks, 256, 0, s>>>((const double*)dy, (const double*)a, (const double*)b, (double*)dx, n, kind, scale, p0); break;
        default: return -1;
    }
    return musaGetLastError() == musaSuccess ? 0 : -1;
}

} // extern "C"

