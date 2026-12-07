// FP8 (Float8_e4m3fn / Float8_e5m2) & INT8 quantization, dequantization,
// _scaled_mm, and _addmm_activation on MUSA devices.

#include <cstdint>
#include <optional>
#include <vector>

#include "CpuFallback.h"
#include "Dispatcher.h"
#include "MusaBlas.h"
#include "MusaKernels.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace musa {

extern "C" {
int tp_musa_quant_fp8(const void* src, void* dst, const float* scale, int src_dtype, int is_e5m2,
                      int64_t n, musaStream_t s);
int tp_musa_dequant_fp8(const void* src, void* dst, const float* scale, int dst_dtype, int is_e5m2,
                        int64_t n, musaStream_t s);
int tp_musa_quant_per_tensor(const void* src, void* dst, int src_dtype, int dst_dtype,
                             float inv_scale, int64_t zp, int64_t qmin, int64_t qmax, int64_t n,
                             musaStream_t s);
int tp_musa_quant_per_channel(const void* src, void* dst, const float* scales, const int64_t* zps,
                              int src_dtype, int dst_dtype, int64_t outer, int64_t ch,
                              int64_t inner, int64_t qmin, int64_t qmax, musaStream_t s);
int tp_musa_int_mm(const int8_t* A, const int8_t* B, int32_t* C, int64_t M, int64_t N, int64_t K,
                   musaStream_t s);
int tp_musa_weight_int8pack_mm(const void* A, const int8_t* B, const void* scales, void* C,
                               int dtype, int64_t M, int64_t N, int64_t K, musaStream_t s);
}

namespace {

namespace sig = kernel_signatures;

bool is_fp8_supported(DType dt) {
    return dt == DType::Float8_e4m3fn || dt == DType::Float8_e5m2;
}

Tensor quantize_affine_float8_kernel(const Tensor& self, const Tensor& scale, DType dtype) {
    if (!self.device().is_privateuse1() || !is_fp8_supported(dtype) || scale.numel() != 1) {
        return cpu_fallback::Kernel<"quantize_affine_float8", sig::quantize_affine_float8>::call(
            self, scale, dtype);
    }
    const int index = index_of(self.device());
    Tensor x = contiguous_on_device(self);
    const auto scode = dtype_code(x.dtype());
    if (!scode) {
        return cpu_fallback::Kernel<"quantize_affine_float8", sig::quantize_affine_float8>::call(
            self, scale, dtype);
    }
    Tensor sc = contiguous_on_device(
        scale.device().is_privateuse1()
            ? (scale.dtype() == DType::Float32 ? scale : to_dtype(scale, DType::Float32))
            : scale.to(DType::Float32).to(x.device()));
    Tensor out = empty_on(x.sizes().vec(), dtype, index);
    if (out.numel() > 0) {
        DeviceGuard guard(index);
        check_launch(tp_musa_quant_fp8(x.data_ptr(), out.data_ptr(), sc.data_ptr<float>(), *scode,
                                       dtype == DType::Float8_e5m2 ? 1 : 0, out.numel(),
                                       stream(index)),
                     "quantize_affine_float8");
    }
    return out;
}

Tensor dequantize_affine_float8_kernel(const Tensor& self, const Tensor& scale,
                                       DType output_dtype) {
    if (!self.device().is_privateuse1() || !is_fp8_supported(self.dtype()) || scale.numel() != 1) {
        return cpu_fallback::Kernel<"dequantize_affine_float8",
                                    sig::dequantize_affine_float8>::call(self, scale, output_dtype);
    }
    const int index = index_of(self.device());
    Tensor x = contiguous_on_device(self);
    const auto dcode = dtype_code(output_dtype);
    if (!dcode) {
        return cpu_fallback::Kernel<"dequantize_affine_float8",
                                    sig::dequantize_affine_float8>::call(self, scale, output_dtype);
    }
    Tensor sc = contiguous_on_device(
        scale.device().is_privateuse1()
            ? (scale.dtype() == DType::Float32 ? scale : to_dtype(scale, DType::Float32))
            : scale.to(DType::Float32).to(x.device()));
    Tensor out = empty_on(x.sizes().vec(), output_dtype, index);
    if (out.numel() > 0) {
        DeviceGuard guard(index);
        check_launch(tp_musa_dequant_fp8(x.data_ptr(), out.data_ptr(), sc.data_ptr<float>(), *dcode,
                                         self.dtype() == DType::Float8_e5m2 ? 1 : 0, out.numel(),
                                         stream(index)),
                     "dequantize_affine_float8");
    }
    return out;
}

Tensor quantize_per_tensor_kernel(const Tensor& self, double scale, int64_t zero_point,
                                  DType dtype) {
    if (!self.device().is_privateuse1()) {
        return cpu_fallback::Kernel<"quantize_per_tensor", sig::quantize_per_tensor>::call(
            self, scale, zero_point, dtype);
    }
    const int index = index_of(self.device());
    Tensor x = contiguous_on_device(self);
    const auto scode = dtype_code(x.dtype());
    const auto dcode = dtype_code(dtype);
    if (!scode || !dcode ||
        (dtype != DType::Int8 && dtype != DType::UInt8 && dtype != DType::Int32)) {
        return cpu_fallback::Kernel<"quantize_per_tensor", sig::quantize_per_tensor>::call(
            self, scale, zero_point, dtype);
    }
    int64_t qmin = -128, qmax = 127;
    if (dtype == DType::UInt8) {
        qmin = 0;
        qmax = 255;
    } else if (dtype == DType::Int32) {
        qmin = -2147483648LL;
        qmax = 2147483647LL;
    }
    Tensor out = empty_on(x.sizes().vec(), dtype, index);
    if (out.numel() > 0) {
        DeviceGuard guard(index);
        check_launch(tp_musa_quant_per_tensor(x.data_ptr(), out.data_ptr(), *scode, *dcode,
                                              static_cast<float>(1.0 / scale), zero_point, qmin,
                                              qmax, out.numel(), stream(index)),
                     "quantize_per_tensor");
    }
    return out;
}

Tensor quantize_per_channel_kernel(const Tensor& self, const Tensor& scales,
                                   const Tensor& zero_points, int64_t axis, DType dtype) {
    if (!self.device().is_privateuse1() || (dtype != DType::Int8 && dtype != DType::UInt8)) {
        return cpu_fallback::Kernel<"quantize_per_channel", sig::quantize_per_channel>::call(
            self, scales, zero_points, axis, dtype);
    }
    const int index = index_of(self.device());
    const int64_t nd = self.dim();
    int64_t ax = axis < 0 ? axis + nd : axis;
    if (ax < 0 || ax >= nd) {
        return cpu_fallback::Kernel<"quantize_per_channel", sig::quantize_per_channel>::call(
            self, scales, zero_points, axis, dtype);
    }
    Tensor x = contiguous_on_device(self);
    const auto scode = dtype_code(x.dtype());
    const auto dcode = dtype_code(dtype);
    if (!scode || !dcode) {
        return cpu_fallback::Kernel<"quantize_per_channel", sig::quantize_per_channel>::call(
            self, scales, zero_points, axis, dtype);
    }
    Tensor sc = contiguous_on_device(
        scales.device().is_privateuse1()
            ? (scales.dtype() == DType::Float32 ? scales : to_dtype(scales, DType::Float32))
            : scales.to(DType::Float32).to(x.device()));
    Tensor zp = contiguous_on_device(
        zero_points.device().is_privateuse1()
            ? (zero_points.dtype() == DType::Int64 ? zero_points : to_dtype(zero_points, DType::Int64))
            : zero_points.to(DType::Int64).to(x.device()));
    int64_t outer = 1, inner = 1;
    for (int64_t i = 0; i < ax; ++i) outer *= x.size(i);
    const int64_t ch = x.size(ax);
    for (int64_t i = ax + 1; i < nd; ++i) inner *= x.size(i);
    const int64_t qmin = (dtype == DType::UInt8) ? 0 : -128;
    const int64_t qmax = (dtype == DType::UInt8) ? 255 : 127;
    Tensor out = empty_on(x.sizes().vec(), dtype, index);
    if (out.numel() > 0) {
        DeviceGuard guard(index);
        check_launch(tp_musa_quant_per_channel(
                         x.data_ptr(), out.data_ptr(), sc.data_ptr<float>(), zp.data_ptr<int64_t>(),
                         *scode, *dcode, outer, ch, inner, qmin, qmax, stream(index)),
                     "quantize_per_channel");
    }
    return out;
}

// FP8 / INT8 scaled matrix multiplication:
//   out = (dequant(self, scale_a) @ dequant(mat2, scale_b)) + bias
// Attempts native muBLASLt FP8 Tensor Core GEMM first (cached per shape/arch),
// then falls back to device FP8/INT8 dequant + BF16/FP16 Tensor Core GEMM.
Tensor scaled_mm_kernel(const Tensor& self, const Tensor& mat2, const Tensor& scale_a,
                        const Tensor& scale_b, const std::optional<Tensor>& bias,
                        const std::optional<Tensor>& scale_result,
                        std::optional<DType> out_dtype, bool use_fast_accum) {
    if (!self.device().is_privateuse1() || !mat2.device().is_privateuse1() || self.dim() != 2 ||
        mat2.dim() != 2) {
        return cpu_fallback::Kernel<"_scaled_mm", sig::_scaled_mm>::call(
            self, mat2, scale_a, scale_b, bias, scale_result, out_dtype, use_fast_accum);
    }
    const int index = index_of(self.device());
    const DType dst_dt = out_dtype.value_or(DType::BFloat16);

    // Fast path 1: Native muBLASLt FP8 GEMM (row-major self[M,K] @ mat2[K,N] ==
    // col-major mat2^T[N,K] @ self^T[K,M]).
    if (is_fp8_supported(self.dtype()) && is_fp8_supported(mat2.dtype()) &&
        scale_a.numel() == 1 && scale_b.numel() == 1 &&
        (dst_dt == DType::BFloat16 || dst_dt == DType::Float16 || dst_dt == DType::Float32 ||
         is_fp8_supported(dst_dt))) {
        const int64_t M = self.size(0), K = self.size(1), N = mat2.size(1);
        Tensor a_c = contiguous_on_device(self);
        // Column-major view of mat2: prefer mat2 contiguous-transposed (TN in col-major).
        const bool b_is_col_major = (mat2.stride(0) == 1 && mat2.stride(1) >= K);
        Tensor b_buf = b_is_col_major ? mat2 : contiguous_on_device(mat2);
        const bool tb_col = !b_is_col_major; // In col-major, row-major [K,N] is [N,K]^T
        const int64_t ldb_col = b_is_col_major ? mat2.stride(1) : N;
        Tensor sa = contiguous_on_device(
            scale_a.device().is_privateuse1()
                ? (scale_a.dtype() == DType::Float32 ? scale_a : to_dtype(scale_a, DType::Float32))
                : scale_a.to(DType::Float32).to(self.device()));
        Tensor sb = contiguous_on_device(
            scale_b.device().is_privateuse1()
                ? (scale_b.dtype() == DType::Float32 ? scale_b : to_dtype(scale_b, DType::Float32))
                : scale_b.to(DType::Float32).to(self.device()));
        Tensor sd;
        const float* sd_ptr = nullptr;
        if (scale_result.has_value() && scale_result->defined() && scale_result->numel() == 1) {
            sd = contiguous_on_device(
                scale_result->device().is_privateuse1()
                    ? (scale_result->dtype() == DType::Float32
                           ? *scale_result
                           : to_dtype(*scale_result, DType::Float32))
                    : scale_result->to(DType::Float32).to(self.device()));
            sd_ptr = sd.data_ptr<float>();
        }
        Tensor bias_c;
        const void* bias_ptr = nullptr;
        if (bias.has_value() && bias->defined() && bias->dim() == 1 && bias->size(0) == N) {
            bias_c = contiguous_on_device(bias->dtype() == dst_dt ? *bias : to_dtype(*bias, dst_dt));
            bias_ptr = bias_c.data_ptr();
        }
        Tensor out = empty_on({M, N}, dst_dt, index);
        // Col-major: D[N, M] = op(B)[N, K] @ op(A)[K, M]
        // Row-major A[M, K] stored as col-major [K, M] -> op(A)=N, lda=K.
        // Row-major B[K, N] stored as col-major [N, K] -> op(B)=N, ldb=N; col-major B[K, N] -> op(B)=T, ldb=K.
        if (gemm_lt_fp8(b_buf.dtype(), a_c.dtype(), dst_dt, !tb_col, false, N, M, K,
                        b_buf.data_ptr(), ldb_col, a_c.data_ptr(), K, out.data_ptr(), N,
                        sb.data_ptr<float>(), sa.data_ptr<float>(), sd_ptr, bias_ptr,
                        use_fast_accum, index)) {
            return out;
        }
    }

    const DType compute_dt = (dst_dt == DType::Float32) ? DType::Float32
                             : (dst_dt == DType::Float16) ? DType::Float16
                                                          : DType::BFloat16;

    auto decode = [&](const Tensor& t, const Tensor& sc) -> Tensor {
        if (is_fp8_supported(t.dtype())) {
            if (sc.numel() == 1) {
                return dequantize_affine_float8_kernel(t, sc, compute_dt);
            }
            Tensor one = empty_on({1}, DType::Float32, index_of(t.device()));
            one.fill_(Scalar(1.0));
            return dequantize_affine_float8_kernel(t, one, compute_dt)
                .mul(to_dtype(sc, compute_dt));
        }
        Tensor f = to_dtype(t, compute_dt);
        return f.mul(to_dtype(sc.device().is_privateuse1() ? sc : sc.to(t.device()), compute_dt));
    };

    Tensor a_f = decode(self, scale_a);
    Tensor b_f = decode(mat2, scale_b);
    Tensor out = a_f.matmul(b_f);
    if (bias.has_value() && bias->defined()) {
        Tensor b = (bias->dtype() == out.dtype()) ? *bias : to_dtype(*bias, out.dtype());
        out = out.add(b);
    }
    if (scale_result.has_value() && scale_result->defined()) {
        Tensor sr = scale_result->device().is_privateuse1() ? *scale_result
                                                            : scale_result->to(out.device());
        if (is_fp8_supported(dst_dt)) {
            return quantize_affine_float8_kernel(out, sr, dst_dt);
        }
        out = out.mul(to_dtype(sr, out.dtype()));
    }
    if (is_fp8_supported(dst_dt)) {
        Tensor one = empty_on({1}, DType::Float32, index_of(out.device()));
        one.fill_(Scalar(1.0));
        return quantize_affine_float8_kernel(out, one, dst_dt);
    }
    return (out.dtype() == dst_dt) ? out : to_dtype(out, dst_dt);
}

// Single-kernel fused addmm + ReLU/GELU via muBLASLt epilogue (RELU_BIAS / GELU_BIAS).
Tensor addmm_activation_kernel(const Tensor& self, const Tensor& mat1, const Tensor& mat2,
                               const Scalar& beta, const Scalar& alpha, bool use_gelu) {
    const DType dt = mat1.dtype();
    const double bv = beta.to<double>();
    const double av = alpha.to<double>();
    if (mat1.device().is_privateuse1() && mat2.device().is_privateuse1() &&
        self.device().is_privateuse1() && mat1.dim() == 2 && mat2.dim() == 2 &&
        mat2.dtype() == dt && self.dtype() == dt &&
        (dt == DType::Float32 || dt == DType::Float16 || dt == DType::BFloat16)) {
        const int64_t M = mat1.size(0), K = mat1.size(1), N = mat2.size(1);
        if (mat2.size(0) == K && M > 0 && N > 0 && K > 0) {
            const int index = index_of(mat1.device());
            Tensor a = contiguous_on_device(mat1);
            Tensor b = contiguous_on_device(mat2);
            Tensor out = empty_on({M, N}, dt, index);

            // Case 1: 1D bias of length N with beta == 1.0 -> fused BIAS + ACT epilogue!
            if (self.dim() == 1 && self.size(0) == N && bv == 1.0) {
                Tensor bias = contiguous_on_device(self);
                const LtEpilogue ep = use_gelu ? LtEpilogue::GeluBias : LtEpilogue::ReluBias;
                // Row-major out[M,N] = alpha * a[M,K] @ b[K,N] + bias[N]
                // Col-major out^T[N,M] = alpha * b^T[N,K] @ a^T[K,M] + bias[N]
                if (gemm_lt_epilogue(dt, false, false, N, M, K, av, b.data_ptr(), N, a.data_ptr(),
                                     K, 0.0, out.data_ptr(), N, out.data_ptr(), N, bias.data_ptr(),
                                     ep, index)) {
                    return out;
                }
            }
            // Case 2: 2D C[M, N] -> fused C + ACT epilogue!
            if (self.dim() == 2 && self.size(0) == M && self.size(1) == N) {
                Tensor c = contiguous_on_device(self);
                const LtEpilogue ep = use_gelu ? LtEpilogue::Gelu : LtEpilogue::Relu;
                if (gemm_lt_epilogue(dt, false, false, N, M, K, av, b.data_ptr(), N, a.data_ptr(),
                                     K, bv, c.data_ptr(), N, out.data_ptr(), N, nullptr, ep,
                                     index)) {
                    return out;
                }
            }
        }
    }
    Tensor out = Tensor::addmm(self, mat1, mat2, beta, alpha);
    return use_gelu ? Tensor::gelu(out, "none") : Tensor::relu(out);
}

Tensor int_mm_kernel(const Tensor& self, const Tensor& mat2) {
    TP_CHECK(self.dim() == 2 && mat2.dim() == 2, "_int_mm expects 2D tensors");
    TP_CHECK(self.dtype() == DType::Int8 && mat2.dtype() == DType::Int8,
             "_int_mm expects int8 tensors");
    TP_CHECK(self.size(1) == mat2.size(0), "_int_mm shape mismatch");
    const int index = index_of(self.device());
    Tensor a = contiguous_on_device(self);
    Tensor b = contiguous_on_device(mat2);
    Tensor c = empty_on({a.size(0), b.size(1)}, DType::Int32, index);
    if (c.numel() > 0) {
        DeviceGuard guard(index);
        check_launch(tp_musa_int_mm(static_cast<const int8_t*>(a.data_ptr()),
                                    static_cast<const int8_t*>(b.data_ptr()),
                                    static_cast<int32_t*>(c.data_ptr()), a.size(0), b.size(1),
                                    a.size(1), stream(index)),
                     "_int_mm");
    }
    return c;
}

Tensor weight_int8pack_mm_kernel(const Tensor& self, const Tensor& mat2, const Tensor& scales) {
    TP_CHECK(self.dim() == 2 && mat2.dim() == 2, "_weight_int8pack_mm expects 2D tensors");
    TP_CHECK(mat2.dtype() == DType::Int8, "_weight_int8pack_mm expects int8 weight");
    TP_CHECK(self.size(1) == mat2.size(1), "_weight_int8pack_mm shape mismatch");
    const int index = index_of(self.device());
    const auto code = dtype_code(self.dtype());
    TP_CHECK(code.has_value() && isFloatingType(self.dtype()),
             "_weight_int8pack_mm expects floating input");
    Tensor a = contiguous_on_device(self);
    Tensor b = contiguous_on_device(mat2);
    Tensor sc = to_dtype(contiguous_on_device(scales), a.dtype());
    Tensor c = empty_on({a.size(0), b.size(0)}, a.dtype(), index);
    if (c.numel() > 0) {
        DeviceGuard guard(index);
        check_launch(tp_musa_weight_int8pack_mm(a.data_ptr(),
                                                static_cast<const int8_t*>(b.data_ptr()),
                                                sc.data_ptr(), c.data_ptr(), *code, a.size(0),
                                                b.size(0), a.size(1), stream(index)),
                     "_weight_int8pack_mm");
    }
    return c;
}

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, MUSAQuantKernels) {
    m.impl("quantize_affine_float8",
           static_cast<sig::quantize_affine_float8*>(&quantize_affine_float8_kernel));
    m.impl("dequantize_affine_float8",
           static_cast<sig::dequantize_affine_float8*>(&dequantize_affine_float8_kernel));
    m.impl("quantize_per_tensor",
           static_cast<sig::quantize_per_tensor*>(&quantize_per_tensor_kernel));
    m.impl("quantize_per_channel",
           static_cast<sig::quantize_per_channel*>(&quantize_per_channel_kernel));
    m.impl("_scaled_mm", static_cast<sig::_scaled_mm*>(&scaled_mm_kernel));
    m.impl("_addmm_activation", static_cast<sig::_addmm_activation*>(&addmm_activation_kernel));
    m.impl("_int_mm", static_cast<sig::_int_mm*>(&int_mm_kernel));
    m.impl("_weight_int8pack_mm",
           static_cast<sig::_weight_int8pack_mm*>(&weight_int8pack_mm_kernel));
}

} // namespace
} // namespace musa
} // namespace tensorplay
