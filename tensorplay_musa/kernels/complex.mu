// Complex64 (float2) and Complex128 (double2) device kernels on MUSA:
// factories (complex, polar, real, imag, conj, angle), scaling, and
// elementwise complex arithmetic (add, sub, mul, div, neg, abs, exp, sin, cos, sqrt, log).

#include <cmath>
#include <cstdint>

#include "device.h"

namespace {

constexpr int kBlock = 256;

template <typename R>
struct Cplx {
    R re;
    R im;
};

template <typename R>
__global__ void make_complex_kernel(const R* __restrict__ re, const R* __restrict__ im,
                                    Cplx<R>* __restrict__ out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = {re[i], im[i]};
}

template <typename R>
__global__ void polar_kernel(const R* __restrict__ r, const R* __restrict__ a,
                             Cplx<R>* __restrict__ out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const R rv = r[i];
        const R av = a[i];
        out[i] = {rv * static_cast<R>(cos(static_cast<double>(av))),
                  rv * static_cast<R>(sin(static_cast<double>(av)))};
    }
}

template <typename R>
__global__ void extract_part_kernel(const Cplx<R>* __restrict__ in, R* __restrict__ out,
                                    int64_t n, int part) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Cplx<R> z = in[i];
    if (part == 0) out[i] = z.re;
    else if (part == 1) out[i] = z.im;
    else if (part == 2) out[i] = static_cast<R>(hypot(static_cast<double>(z.re), static_cast<double>(z.im)));
    else out[i] = static_cast<R>(atan2(static_cast<double>(z.im), static_cast<double>(z.re)));
}

// Complex unary ops: 0=conj, 1=neg, 2=exp, 3=log, 4=sqrt, 5=sin, 6=cos, 7=scale
template <typename R>
__global__ void complex_unary_kernel(const Cplx<R>* __restrict__ in, Cplx<R>* __restrict__ out,
                                     int64_t n, int op, double scale_val) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double a = static_cast<double>(in[i].re);
    const double b = static_cast<double>(in[i].im);
    double ro = a, io = b;
    switch (op) {
        case 0: ro = a; io = -b; break;
        case 1: ro = -a; io = -b; break;
        case 2: {
            const double ea = exp(a);
            ro = ea * cos(b);
            io = ea * sin(b);
            break;
        }
        case 3: {
            ro = log(hypot(a, b));
            io = atan2(b, a);
            break;
        }
        case 4: {
            const double r = hypot(a, b);
            ro = sqrt(0.5 * (r + a));
            io = (b < 0.0 ? -1.0 : 1.0) * sqrt(0.5 * (r - a));
            break;
        }
        case 5: {
            ro = sin(a) * cosh(b);
            io = cos(a) * sinh(b);
            break;
        }
        case 6: {
            ro = cos(a) * cosh(b);
            io = -sin(a) * sinh(b);
            break;
        }
        case 7: {
            ro = a * scale_val;
            io = b * scale_val;
            break;
        }
        default: break;
    }
    out[i] = {static_cast<R>(ro), static_cast<R>(io)};
}

// Complex binary ops with strided broadcast Geo: 0=add, 1=sub, 2=mul, 3=div
template <typename R>
__global__ void complex_binary_kernel(tpm::Geo g, Cplx<R>* __restrict__ dst,
                                      const Cplx<R>* __restrict__ lhs,
                                      const Cplx<R>* __restrict__ rhs, int op, double alpha) {
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < g.n;
         idx += stride) {
        const int64_t di = tpm::geo_offset(g, idx, g.c_stride);
        const int64_t ai = tpm::geo_offset(g, idx, g.a_stride);
        const int64_t bi = tpm::geo_offset(g, idx, g.b_stride);
        const double ar = static_cast<double>(lhs[ai].re);
        const double ai_v = static_cast<double>(lhs[ai].im);
        const double br = static_cast<double>(rhs[bi].re);
        const double bi_v = static_cast<double>(rhs[bi].im);
        double ro = 0.0, io = 0.0;
        if (op == 0) {
            ro = ar + alpha * br;
            io = ai_v + alpha * bi_v;
        } else if (op == 1) {
            ro = ar - alpha * br;
            io = ai_v - alpha * bi_v;
        } else if (op == 2) {
            ro = ar * br - ai_v * bi_v;
            io = ar * bi_v + ai_v * br;
        } else if (op == 3) {
            const double denom = br * br + bi_v * bi_v;
            ro = (ar * br + ai_v * bi_v) / denom;
            io = (ai_v * br - ar * bi_v) / denom;
        }
        dst[di] = {static_cast<R>(ro), static_cast<R>(io)};
    }
}

__global__ void copy_bytes_strided_kernel(tpm::Geo g, char* __restrict__ dst,
                                          const char* __restrict__ src, int elem) {
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < g.n;
         i += stride) {
        const int64_t di = tpm::geo_offset(g, i, g.c_stride) * elem;
        const int64_t si = tpm::geo_offset(g, i, g.a_stride) * elem;
        for (int b = 0; b < elem; ++b) dst[di + b] = src[si + b];
    }
}

} // namespace

extern "C" {

int tp_musa_copy_bytes(void* dst, const void* src, int elem_size, tpm::Geo g, musaStream_t s) {
    if (g.n == 0) return 0;
    const int grid = static_cast<int>((g.n + kBlock - 1) / kBlock < 4096
                                          ? (g.n + kBlock - 1) / kBlock
                                          : 4096);
    copy_bytes_strided_kernel<<<grid, kBlock, 0, s>>>(
        g, static_cast<char*>(dst), static_cast<const char*>(src), elem_size);
    return static_cast<int>(musaGetLastError());
}

int tp_musa_make_complex(const void* re, const void* im, void* out, int is_double, int64_t n,
                         musaStream_t s) {
    if (n <= 0) return 0;
    const int grid = static_cast<int>((n + kBlock - 1) / kBlock);
    if (is_double) {
        make_complex_kernel<double><<<grid, kBlock, 0, s>>>(
            static_cast<const double*>(re), static_cast<const double*>(im),
            static_cast<Cplx<double>*>(out), n);
    } else {
        make_complex_kernel<float><<<grid, kBlock, 0, s>>>(
            static_cast<const float*>(re), static_cast<const float*>(im),
            static_cast<Cplx<float>*>(out), n);
    }
    return static_cast<int>(musaGetLastError());
}

int tp_musa_polar(const void* r, const void* a, void* out, int is_double, int64_t n,
                  musaStream_t s) {
    if (n <= 0) return 0;
    const int grid = static_cast<int>((n + kBlock - 1) / kBlock);
    if (is_double) {
        polar_kernel<double><<<grid, kBlock, 0, s>>>(
            static_cast<const double*>(r), static_cast<const double*>(a),
            static_cast<Cplx<double>*>(out), n);
    } else {
        polar_kernel<float><<<grid, kBlock, 0, s>>>(
            static_cast<const float*>(r), static_cast<const float*>(a),
            static_cast<Cplx<float>*>(out), n);
    }
    return static_cast<int>(musaGetLastError());
}

int tp_musa_complex_part(const void* in, void* out, int is_double, int64_t n, int part,
                         musaStream_t s) {
    if (n <= 0) return 0;
    const int grid = static_cast<int>((n + kBlock - 1) / kBlock);
    if (is_double) {
        extract_part_kernel<double><<<grid, kBlock, 0, s>>>(
            static_cast<const Cplx<double>*>(in), static_cast<double*>(out), n, part);
    } else {
        extract_part_kernel<float><<<grid, kBlock, 0, s>>>(
            static_cast<const Cplx<float>*>(in), static_cast<float*>(out), n, part);
    }
    return static_cast<int>(musaGetLastError());
}

int tp_musa_complex_unary(const void* in, void* out, int is_double, int64_t n, int op,
                          double scale_val, musaStream_t s) {
    if (n <= 0) return 0;
    const int grid = static_cast<int>((n + kBlock - 1) / kBlock);
    if (is_double) {
        complex_unary_kernel<double><<<grid, kBlock, 0, s>>>(
            static_cast<const Cplx<double>*>(in), static_cast<Cplx<double>*>(out), n, op,
            scale_val);
    } else {
        complex_unary_kernel<float><<<grid, kBlock, 0, s>>>(
            static_cast<const Cplx<float>*>(in), static_cast<Cplx<float>*>(out), n, op, scale_val);
    }
    return static_cast<int>(musaGetLastError());
}

int tp_musa_complex_binary(void* dst, const void* lhs, const void* rhs, int is_double, int op,
                           double alpha, tpm::Geo g, musaStream_t s) {
    if (g.n <= 0) return 0;
    const int grid = static_cast<int>((g.n + kBlock - 1) / kBlock < 4096
                                          ? (g.n + kBlock - 1) / kBlock
                                          : 4096);
    if (is_double) {
        complex_binary_kernel<double><<<grid, kBlock, 0, s>>>(
            g, static_cast<Cplx<double>*>(dst), static_cast<const Cplx<double>*>(lhs),
            static_cast<const Cplx<double>*>(rhs), op, alpha);
    } else {
        complex_binary_kernel<float><<<grid, kBlock, 0, s>>>(
            g, static_cast<Cplx<float>*>(dst), static_cast<const Cplx<float>*>(lhs),
            static_cast<const Cplx<float>*>(rhs), op, alpha);
    }
    return static_cast<int>(musaGetLastError());
}

} // extern "C"
