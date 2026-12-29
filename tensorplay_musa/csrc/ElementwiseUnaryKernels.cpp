// Elementwise unary math, activations, affine transforms, special predicates,
// nan_to_num, bitwise_not, and fused SwiGLU on MUSA.

#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <tuple>

#include "Dispatcher.h"
#include "MusaKernels.h"
#include "TypePromotion.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace musa {

namespace detail {
std::optional<Tensor> affine_native(const Tensor& self, double alpha, double beta,
                                    const std::optional<Tensor>& out, DType dtype);
} // namespace detail

namespace {

namespace sig = kernel_signatures;

enum UnaryOp : int {
    UN_NEG = 0,
    UN_ABS,
    UN_EXP,
    UN_LOG,
    UN_SQRT,
    UN_RSQRT,
    UN_SIN,
    UN_COS,
    UN_TANH,
    UN_SIGMOID,
    UN_RELU,
    UN_SILU,
    UN_GELU,
    UN_SIGN,
    UN_FLOOR,
    UN_CEIL,
    UN_ROUND,
    UN_TRUNC,
    UN_RECIP,
    UN_SQUARE,
    UN_RELU6,
    UN_HARDSWISH,
    UN_HARDSIGMOID,
    UN_LEAKY_RELU,
    UN_ELU,
    UN_SELU,
    UN_MISH,
    UN_SOFTPLUS,
    UN_HARDTANH,
    UN_GELU_EXACT,
    UN_TAN,
    UN_ASIN,
    UN_ACOS,
    UN_ATAN,
    UN_SINH,
    UN_COSH,
    UN_ASINH,
    UN_ACOSH,
    UN_ATANH,
    UN_ERF,
    UN_ERFC,
    UN_ERFINV,
    UN_EXPM1,
    UN_LOG1P,
    UN_LOG2,
    UN_LOG10,
    UN_FRAC,
    UN_EXP2,
    UN_LGAMMA,
    UN_SINC,
    UN_LOGIT,
};

bool int_unary(int op) {
    return op == UN_NEG || op == UN_ABS || op == UN_SIGN || op == UN_FLOOR || op == UN_CEIL ||
           op == UN_ROUND || op == UN_TRUNC || op == UN_SQUARE;
}

std::optional<Tensor> unary_native(const Tensor& self, const std::optional<Tensor>& out,
                                   int op, double p0 = 0.0, double p1 = 0.0) {
    if (!self.device().is_privateuse1()) return std::nullopt;
    const int index = index_of(self.device());
    if (self.dtype() == DType::ComplexFloat || self.dtype() == DType::ComplexDouble) {
        const bool is_double = (self.dtype() == DType::ComplexDouble);
        if (op == UN_ABS) {
            const Tensor x = contiguous_on_device(self);
            const DType rt = is_double ? DType::Float64 : DType::Float32;
            Tensor y = empty_on(x.sizes().vec(), rt, index);
            if (y.numel() > 0) {
                DeviceGuard guard(index);
                check_launch(tp_musa_complex_part(x.data_ptr(), y.data_ptr(), is_double ? 1 : 0,
                                                  y.numel(), 2, stream(index)),
                             "complex_abs");
            }
            return y;
        }
        int cop = -1;
        if (op == UN_NEG) cop = 1;
        else if (op == UN_EXP) cop = 2;
        else if (op == UN_LOG) cop = 3;
        else if (op == UN_SQRT) cop = 4;
        else if (op == UN_SIN) cop = 5;
        else if (op == UN_COS) cop = 6;
        if (cop < 0) return std::nullopt;
        const Tensor x = contiguous_on_device(self);
        const bool write_out = out && out->defined() && out->is_contiguous() &&
                               out->dtype() == x.dtype() && out->sizes().vec() == x.sizes().vec() &&
                               out->device().is_privateuse1() && index_of(out->device()) == index;
        Tensor y = write_out ? *out : empty_on(x.sizes().vec(), x.dtype(), index);
        if (y.numel() > 0) {
            DeviceGuard guard(index);
            check_launch(tp_musa_complex_unary(x.data_ptr(), y.data_ptr(), is_double ? 1 : 0,
                                               y.numel(), cop, 1.0, stream(index)),
                         "complex_unary");
        }
        if (out && out->defined() && !write_out) {
            strided_copy(*out, y);
            return *out;
        }
        return y;
    }
    const auto code = dtype_code(self.dtype());
    if (!code) return std::nullopt;
    if (!isFloatingType(self.dtype()) && !int_unary(op)) return std::nullopt;

    const bool cl_dense = is_dense_channels_last(self);
    const Tensor x = cl_dense ? self : contiguous_on_device(self);
    const bool write_out = out && out->defined() &&
                           (cl_dense ? is_dense_channels_last(*out) : out->is_contiguous()) &&
                           out->dtype() == x.dtype() && out->sizes().vec() == x.sizes().vec() &&
                           out->device().is_privateuse1() && index_of(out->device()) == index;
    Tensor y = write_out ? *out : empty_like_layout_on(x, x.sizes().vec(), x.dtype(), index);
    if (y.numel() > 0) {
        DeviceGuard guard(index);
        check_launch(tp_musa_unary(y.data_ptr(), x.data_ptr(), *code, op, y.numel(),
                                   static_cast<float>(p0), static_cast<float>(p1),
                                   stream(index)),
                     "unary");
    }
    if (out && out->defined() && !write_out) {
        strided_copy(*out, y);
        return *out;
    }
    return y;
}


} // namespace

namespace detail {
std::optional<Tensor> affine_native(const Tensor& self, double alpha, double beta,
                                    const std::optional<Tensor>& out, DType dtype) {
    if (!self.device().is_privateuse1()) return std::nullopt;
    const int index = index_of(self.device());
    if ((dtype == DType::ComplexFloat || dtype == DType::ComplexDouble) &&
        self.dtype() == dtype && beta == 0.0) {
        const Tensor x = contiguous_on_device(self);
        const bool write_out = out && out->defined() && out->is_contiguous() &&
                               out->dtype() == dtype && out->sizes().vec() == x.sizes().vec() &&
                               out->device().is_privateuse1();
        Tensor y = write_out ? *out : empty_like_layout_on(x, x.sizes().vec(), dtype, index);
        if (y.numel() > 0) {
            DeviceGuard guard(index);
            check_launch(tp_musa_complex_unary(x.data_ptr(), y.data_ptr(),
                                               dtype == DType::ComplexDouble ? 1 : 0, y.numel(), 7,
                                               alpha, stream(index)),
                         "complex_scale");
        }
        if (out && out->defined() && !write_out) {
            strided_copy(*out, y);
            return *out;
        }
        return y;
    }
    // An integer tensor takes an affine transform only when the coefficients
    // are integers too and the result keeps the same width, so the arithmetic
    // is exact.  Everything else that is not a device float stays on the
    // fallback, where the promotion rules live.
    const bool integral_affine =
        isIntegralType(self.dtype(), false) && dtype == self.dtype() &&
        alpha == std::floor(alpha) && beta == std::floor(beta);
    if (!native_float(self.dtype(), index) && !integral_affine) return std::nullopt;
    const auto code = dtype_code(dtype);
    if (!code) return std::nullopt;
    const bool cl_dense = is_dense_channels_last(self) && self.dtype() == dtype;
    const Tensor x = cl_dense ? self : to_dtype(contiguous_on_device(self), dtype);
    const bool write_out = out && out->defined() &&
                           (cl_dense ? is_dense_channels_last(*out) : out->is_contiguous()) &&
                           out->dtype() == dtype &&
                           out->sizes().vec() == x.sizes().vec() &&
                           out->device().is_privateuse1();
    Tensor y = write_out ? *out : empty_like_layout_on(x, x.sizes().vec(), dtype, index);
    if (y.numel() > 0) {
        DeviceGuard guard(index);
        check_launch(tp_musa_affine(y.data_ptr(), x.data_ptr(), *code, alpha, beta,
                                    y.numel(), stream(index)),
                     "affine");
    }
    if (out && out->defined() && !write_out) {
        strided_copy(*out, y);
        return *out;
    }
    return y;
}

} // namespace detail

namespace {
using detail::affine_native;

Tensor exp_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_EXP)) return *r;
    return audited_host_fallback<"exp", sig::exp>(self);
}

Tensor log_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_LOG)) return *r;
    return audited_host_fallback<"log", sig::log>(self);
}

Tensor sqrt_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_SQRT)) return *r;
    return audited_host_fallback<"sqrt", sig::sqrt>(self);
}

Tensor rsqrt_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_RSQRT)) return *r;
    return audited_host_fallback<"rsqrt", sig::rsqrt>(self);
}

Tensor neg_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_NEG)) return *r;
    return audited_host_fallback<"neg", sig::neg>(self);
}

Tensor abs_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_ABS)) return *r;
    return audited_host_fallback<"abs", sig::abs>(self);
}

Tensor sin_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_SIN)) return *r;
    return audited_host_fallback<"sin", sig::sin>(self);
}

Tensor cos_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_COS)) return *r;
    return audited_host_fallback<"cos", sig::cos>(self);
}

Tensor tanh_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_TANH)) return *r;
    return audited_host_fallback<"tanh", sig::tanh>(self);
}

Tensor sigmoid_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_SIGMOID)) return *r;
    return audited_host_fallback<"sigmoid", sig::sigmoid>(self);
}

Tensor relu_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_RELU)) return *r;
    return audited_host_fallback<"relu", sig::relu>(self);
}

Tensor& relu__kernel(Tensor& self) {
    if (auto r = unary_native(self, self, UN_RELU)) return self;
    return audited_host_fallback<"relu_", sig::relu_>(self);
}

Tensor silu_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_SILU)) return *r;
    return audited_host_fallback<"silu", sig::silu>(self);
}

Tensor gelu_kernel(const Tensor& self, const std::string& approximate) {
    const int op = (approximate == "tanh") ? UN_GELU : UN_GELU_EXACT;
    if (approximate == "tanh" || approximate == "none") {
        if (auto r = unary_native(self, std::nullopt, op)) return *r;
    }
    return audited_host_fallback<"gelu", sig::gelu>(self, approximate);
}

Tensor& gelu__kernel(Tensor& self, const std::string& approximate) {
    const int op = (approximate == "tanh") ? UN_GELU : UN_GELU_EXACT;
    if (approximate == "tanh" || approximate == "none") {
        if (unary_native(self, self, op)) return self;
    }
    return audited_host_fallback<"gelu_", sig::gelu_>(self, approximate);
}

Tensor relu6_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_RELU6)) return *r;
    return audited_host_fallback<"relu6", sig::relu6>(self);
}

Tensor hardswish_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_HARDSWISH)) return *r;
    return audited_host_fallback<"hardswish", sig::hardswish>(self);
}

Tensor hardsigmoid_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_HARDSIGMOID)) return *r;
    return audited_host_fallback<"hardsigmoid", sig::hardsigmoid>(self);
}

Tensor leaky_relu_kernel(const Tensor& self, const Scalar& negative_slope) {
    if (auto r = unary_native(self, std::nullopt, UN_LEAKY_RELU,
                              negative_slope.toDouble())) return *r;
    return audited_host_fallback<"leaky_relu", sig::leaky_relu>(self, negative_slope);
}

Tensor hardtanh_kernel(const Tensor& self, const Scalar& min_val, const Scalar& max_val) {
    if (auto r = unary_native(self, std::nullopt, UN_HARDTANH, min_val.toDouble(),
                              max_val.toDouble())) return *r;
    return audited_host_fallback<"hardtanh", sig::hardtanh>(self, min_val, max_val);
}


Tensor elu_kernel(const Tensor& self, const Scalar& alpha, const Scalar& scale,
                  const Scalar& input_scale) {
    const double a = alpha.toDouble();
    const double s = scale.toDouble();
    const double is = input_scale.toDouble();
    if (s == 1.0 && is == 1.0) {
        if (auto r = unary_native(self, std::nullopt, UN_ELU, a)) return *r;
    }
    if (self.device().is_privateuse1() && isFloatingType(self.dtype())) {
        Tensor pos = (s == 1.0) ? self : *affine_native(self, s, 0.0, std::nullopt, self.dtype());
        Tensor neg_in = (is == 1.0) ? self : *affine_native(self, is, 0.0, std::nullopt, self.dtype());
        Tensor exp_neg = *unary_native(neg_in, std::nullopt, UN_EXPM1);
        Tensor neg = *affine_native(exp_neg, a * s, 0.0, std::nullopt, self.dtype());
        Tensor mask = self.gt(Scalar(0.0));
        return mask.where(pos, neg);
    }
    return audited_host_fallback<"elu", sig::elu>(self, alpha, scale, input_scale);
}

Tensor& elu__kernel(Tensor& self, const Scalar& alpha, const Scalar& scale,
                    const Scalar& input_scale) {
    if (scale.toDouble() == 1.0 && input_scale.toDouble() == 1.0) {
        if (unary_native(self, self, UN_ELU, alpha.toDouble())) return self;
    }
    if (self.device().is_privateuse1() && isFloatingType(self.dtype())) {
        Tensor r = elu_kernel(self, alpha, scale, input_scale);
        strided_copy(self, r);
        return self;
    }
    return audited_host_fallback<"elu_", sig::elu_>(self, alpha, scale, input_scale);
}

Tensor selu_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_SELU)) return *r;
    return audited_host_fallback<"selu", sig::selu>(self);
}

Tensor mish_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_MISH)) return *r;
    return audited_host_fallback<"mish", sig::mish>(self);
}

Tensor softplus_kernel(const Tensor& self, const Scalar& beta, const Scalar& threshold) {
    if (auto r = unary_native(self, std::nullopt, UN_SOFTPLUS, beta.toDouble(),
                              threshold.toDouble())) return *r;
    return audited_host_fallback<"softplus", sig::softplus>(self, beta, threshold);
}

Tensor sign_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_SIGN)) return *r;
    return audited_host_fallback<"sign", sig::sign>(self);
}

Tensor square_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_SQUARE)) return *r;
    return audited_host_fallback<"square", sig::square>(self);
}

#define TP_DEFINE_UNARY_OP(NAME, OPCODE)                                             \
    Tensor NAME##_kernel(const Tensor& self) {                                       \
        if (auto r = unary_native(self, std::nullopt, OPCODE)) return *r;            \
        return audited_host_fallback<#NAME, sig::NAME>(self);                   \
    }                                                                                \
    Tensor& NAME##__kernel(Tensor& self) {                                           \
        if (unary_native(self, self, OPCODE)) return self;                           \
        return audited_host_fallback<#NAME "_", sig::NAME##_>(self);            \
    }

TP_DEFINE_UNARY_OP(tan, UN_TAN)
TP_DEFINE_UNARY_OP(asin, UN_ASIN)
TP_DEFINE_UNARY_OP(acos, UN_ACOS)
TP_DEFINE_UNARY_OP(atan, UN_ATAN)
TP_DEFINE_UNARY_OP(sinh, UN_SINH)
TP_DEFINE_UNARY_OP(cosh, UN_COSH)
TP_DEFINE_UNARY_OP(asinh, UN_ASINH)
TP_DEFINE_UNARY_OP(acosh, UN_ACOSH)
TP_DEFINE_UNARY_OP(atanh, UN_ATANH)
TP_DEFINE_UNARY_OP(erf, UN_ERF)
TP_DEFINE_UNARY_OP(erfc, UN_ERFC)
TP_DEFINE_UNARY_OP(erfinv, UN_ERFINV)
TP_DEFINE_UNARY_OP(expm1, UN_EXPM1)
TP_DEFINE_UNARY_OP(log1p, UN_LOG1P)
TP_DEFINE_UNARY_OP(log2, UN_LOG2)
TP_DEFINE_UNARY_OP(log10, UN_LOG10)
TP_DEFINE_UNARY_OP(frac, UN_FRAC)
TP_DEFINE_UNARY_OP(exp2, UN_EXP2)
#undef TP_DEFINE_UNARY_OP

#define TP_DEFINE_UNARY_INPLACE(NAME, OPCODE)                                        \
    Tensor& NAME##__kernel(Tensor& self) {                                           \
        if (unary_native(self, self, OPCODE)) return self;                           \
        return audited_host_fallback<#NAME "_", sig::NAME##_>(self);            \
    }

TP_DEFINE_UNARY_INPLACE(exp, UN_EXP)
TP_DEFINE_UNARY_INPLACE(log, UN_LOG)
TP_DEFINE_UNARY_INPLACE(sqrt, UN_SQRT)
TP_DEFINE_UNARY_INPLACE(rsqrt, UN_RSQRT)
TP_DEFINE_UNARY_INPLACE(neg, UN_NEG)
TP_DEFINE_UNARY_INPLACE(abs, UN_ABS)
TP_DEFINE_UNARY_INPLACE(sin, UN_SIN)
TP_DEFINE_UNARY_INPLACE(cos, UN_COS)
TP_DEFINE_UNARY_INPLACE(tanh, UN_TANH)
TP_DEFINE_UNARY_INPLACE(sigmoid, UN_SIGMOID)
TP_DEFINE_UNARY_INPLACE(silu, UN_SILU)
TP_DEFINE_UNARY_INPLACE(relu6, UN_RELU6)
TP_DEFINE_UNARY_INPLACE(hardswish, UN_HARDSWISH)
TP_DEFINE_UNARY_INPLACE(hardsigmoid, UN_HARDSIGMOID)
TP_DEFINE_UNARY_INPLACE(selu, UN_SELU)
TP_DEFINE_UNARY_INPLACE(mish, UN_MISH)
TP_DEFINE_UNARY_INPLACE(sign, UN_SIGN)
TP_DEFINE_UNARY_INPLACE(square, UN_SQUARE)
#undef TP_DEFINE_UNARY_INPLACE

Tensor& leaky_relu__kernel(Tensor& self, const Scalar& negative_slope) {
    if (unary_native(self, self, UN_LEAKY_RELU, negative_slope.toDouble())) return self;
    return audited_host_fallback<"leaky_relu_", sig::leaky_relu_>(self, negative_slope);
}

Tensor& hardtanh__kernel(Tensor& self, const Scalar& min_val, const Scalar& max_val) {
    if (unary_native(self, self, UN_HARDTANH, min_val.toDouble(), max_val.toDouble())) return self;
    return audited_host_fallback<"hardtanh_", sig::hardtanh_>(self, min_val, max_val);
}

std::optional<Tensor> is_special_native(const Tensor& self, int kind) {
    if (!self.device().is_privateuse1()) return std::nullopt;
    const auto code = dtype_code(self.dtype());
    if (!code) return std::nullopt;
    const int index = index_of(self.device());
    const Tensor x = contiguous_on_device(self);
    Tensor y = empty_on(x.sizes().vec(), DType::Bool, index);
    if (y.numel() > 0) {
        DeviceGuard guard(index);
        check_launch(tp_musa_is_special(y.data_ptr(), x.data_ptr(), *code, kind, y.numel(),
                                        stream(index)),
                     "is_special");
    }
    return y;
}

#define TP_DEFINE_IS_SPECIAL(NAME, KIND)                                             \
    Tensor NAME##_kernel(const Tensor& self) {                                       \
        if (auto r = is_special_native(self, KIND)) return *r;                       \
        return audited_host_fallback<#NAME, sig::NAME>(self);                   \
    }
TP_DEFINE_IS_SPECIAL(isnan, 0)
TP_DEFINE_IS_SPECIAL(isinf, 1)
TP_DEFINE_IS_SPECIAL(isfinite, 2)
TP_DEFINE_IS_SPECIAL(isposinf, 3)
TP_DEFINE_IS_SPECIAL(isneginf, 4)
#undef TP_DEFINE_IS_SPECIAL

std::optional<Tensor> nan_to_num_native(const Tensor& self, const std::optional<double>& nan,
                                        const std::optional<double>& posinf,
                                        const std::optional<double>& neginf,
                                        const std::optional<Tensor>& out) {
    if (!self.device().is_privateuse1()) return std::nullopt;
    const auto code = dtype_code(self.dtype());
    if (!code) return std::nullopt;
    const int index = index_of(self.device());
    const double nv = nan.value_or(0.0);
    double pv = posinf.value_or(std::numeric_limits<double>::infinity());
    double ngv = neginf.value_or(-std::numeric_limits<double>::infinity());
    if (!posinf.has_value()) {
        if (self.dtype() == DType::Float16) pv = 65504.0;
        else if (self.dtype() == DType::BFloat16) pv = 3.3895313892515355e38;
        else if (self.dtype() == DType::Float32) pv = 3.4028234663852886e38;
        else if (self.dtype() == DType::Float64) pv = 1.7976931348623157e308;
    }
    if (!neginf.has_value()) {
        if (self.dtype() == DType::Float16) ngv = -65504.0;
        else if (self.dtype() == DType::BFloat16) ngv = -3.3895313892515355e38;
        else if (self.dtype() == DType::Float32) ngv = -3.4028234663852886e38;
        else if (self.dtype() == DType::Float64) ngv = -1.7976931348623157e308;
    }
    const Tensor x = contiguous_on_device(self);
    Tensor y = (out && out->defined() && out->is_contiguous()) ? *out
                                                              : empty_on(x.sizes().vec(), x.dtype(), index);
    if (y.numel() > 0) {
        DeviceGuard guard(index);
        check_launch(tp_musa_nan_to_num(y.data_ptr(), x.data_ptr(), *code, nv, pv, ngv,
                                        y.numel(), stream(index)),
                     "nan_to_num");
    }
    if (out && out->defined() && y.data_ptr() != out->data_ptr()) {
        strided_copy(*out, y);
        return *out;
    }
    return y;
}

Tensor nan_to_num_kernel(const Tensor& self, const Scalar& nan,
                         const std::optional<Scalar>& posinf,
                         const std::optional<Scalar>& neginf) {
    std::optional<double> n_d = nan.toDouble();
    std::optional<double> p_d = posinf ? std::optional<double>(posinf->toDouble()) : std::nullopt;
    std::optional<double> ng_d = neginf ? std::optional<double>(neginf->toDouble()) : std::nullopt;
    if (auto r = nan_to_num_native(self, n_d, p_d, ng_d, std::nullopt)) return *r;
    return audited_host_fallback<"nan_to_num", sig::nan_to_num>(self, nan, posinf, neginf);
}

Tensor& nan_to_num__kernel(Tensor& self, const Scalar& nan,
                           const std::optional<Scalar>& posinf,
                           const std::optional<Scalar>& neginf) {
    std::optional<double> n_d = nan.toDouble();
    std::optional<double> p_d = posinf ? std::optional<double>(posinf->toDouble()) : std::nullopt;
    std::optional<double> ng_d = neginf ? std::optional<double>(neginf->toDouble()) : std::nullopt;
    if (nan_to_num_native(self, n_d, p_d, ng_d, self)) return self;
    return audited_host_fallback<"nan_to_num_", sig::nan_to_num_>(self, nan, posinf, neginf);
}

Tensor bitwise_not_kernel(const Tensor& self) {
    if (self.device().is_privateuse1()) {
        if (auto code = dtype_code(self.dtype()); code && !isFloatingType(self.dtype())) {
            const int index = index_of(self.device());
            const Tensor x = contiguous_on_device(self);
            Tensor y = empty_on(x.sizes().vec(), x.dtype(), index);
            if (y.numel() > 0) {
                DeviceGuard guard(index);
                check_launch(tp_musa_bitwise_not(y.data_ptr(), x.data_ptr(), *code, y.numel(),
                                                 stream(index)),
                             "bitwise_not");
            }
            return y;
        }
    }
    return audited_host_fallback<"bitwise_not", sig::bitwise_not>(self);
}

Tensor& bitwise_not__kernel(Tensor& self) {
    if (self.device().is_privateuse1()) {
        if (auto code = dtype_code(self.dtype()); code && !isFloatingType(self.dtype())) {
            const int index = index_of(self.device());
            const Tensor x = contiguous_on_device(self);
            if (x.numel() > 0) {
                DeviceGuard guard(index);
                check_launch(tp_musa_bitwise_not(x.data_ptr(), x.data_ptr(), *code, x.numel(),
                                                 stream(index)),
                             "bitwise_not_");
            }
            if (x.data_ptr() != self.data_ptr()) strided_copy(self, x);
            return self;
        }
    }
    return audited_host_fallback<"bitwise_not_", sig::bitwise_not_>(self);
}

Tensor lgamma_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_LGAMMA)) return *r;
    return audited_host_fallback<"lgamma", sig::lgamma>(self);
}
Tensor& lgamma__kernel(Tensor& self) {
    if (unary_native(self, self, UN_LGAMMA)) return self;
    return audited_host_fallback<"lgamma_", sig::lgamma_>(self);
}
Tensor sinc_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_SINC)) return *r;
    return audited_host_fallback<"sinc", sig::sinc>(self);
}
Tensor& sinc__kernel(Tensor& self) {
    if (unary_native(self, self, UN_SINC)) return self;
    return audited_host_fallback<"sinc_", sig::sinc_>(self);
}
Tensor logit_kernel(const Tensor& self, const std::optional<Scalar>& eps) {
    const double e = eps.has_value() ? eps->toDouble() : -1.0;
    if (auto r = unary_native(self, std::nullopt, UN_LOGIT, e)) return *r;
    return audited_host_fallback<"logit", sig::logit>(self, eps);
}
Tensor& logit__kernel(Tensor& self, const std::optional<Scalar>& eps) {
    const double e = eps.has_value() ? eps->toDouble() : -1.0;
    if (unary_native(self, self, UN_LOGIT, e)) return self;
    return audited_host_fallback<"logit_", sig::logit_>(self, eps);
}
Tensor logit_backward_kernel(const Tensor& grad_output, const Tensor& self,
                             const std::optional<Scalar>& eps) {
    if (grad_output.device().is_privateuse1() && self.device().is_privateuse1() &&
        isFloatingType(self.dtype())) {
        if (auto code = dtype_code(self.dtype())) {
            const int index = index_of(self.device());
            const Tensor dy = to_dtype(contiguous_on_device(grad_output), self.dtype());
            const Tensor x = contiguous_on_device(self);
            Tensor dx = empty_on(x.sizes().vec(), x.dtype(), index);
            if (dx.numel() > 0) {
                DeviceGuard guard(index);
                const float e = eps.has_value() ? static_cast<float>(eps->toDouble()) : -1.0f;
                check_launch(tp_musa_logit_bwd(dy.data_ptr(), x.data_ptr(), dx.data_ptr(), *code,
                                               dx.numel(), e, stream(index)),
                             "logit_backward");
            }
            return dx;
        }
    }
    return audited_host_fallback<"logit_backward", sig::logit_backward>(grad_output, self,
                                                                             eps);
}

Tensor fused_swiglu_kernel(const Tensor& gate, const Tensor& up) {
    if (gate.device().is_privateuse1() && up.device().is_privateuse1() &&
        isFloatingType(gate.dtype()) && gate.sizes().vec() == up.sizes().vec()) {
        if (auto code = dtype_code(gate.dtype())) {
            const int index = index_of(gate.device());
            Tensor g = contiguous_on_device(gate);
            Tensor u = to_dtype(contiguous_on_device(up), g.dtype());
            Tensor out = empty_on(g.sizes().vec(), g.dtype(), index);
            if (out.numel() > 0) {
                DeviceGuard guard(index);
                check_launch(tp_musa_swiglu_fwd(g.data_ptr(), u.data_ptr(), out.data_ptr(), *code,
                                                out.numel(), stream(index)),
                             "fused_swiglu");
            }
            return out;
        }
    }
    return audited_host_fallback<"fused_swiglu", sig::fused_swiglu>(gate, up);
}

std::tuple<Tensor, Tensor> fused_swiglu_backward_kernel(const Tensor& grad, const Tensor& gate,
                                                        const Tensor& up) {
    if (grad.device().is_privateuse1() && gate.device().is_privateuse1() &&
        up.device().is_privateuse1() && isFloatingType(gate.dtype()) &&
        gate.sizes().vec() == up.sizes().vec()) {
        if (auto code = dtype_code(gate.dtype())) {
            const int index = index_of(gate.device());
            Tensor dy = to_dtype(contiguous_on_device(grad), gate.dtype());
            Tensor g = contiguous_on_device(gate);
            Tensor u = to_dtype(contiguous_on_device(up), g.dtype());
            Tensor dg = empty_on(g.sizes().vec(), g.dtype(), index);
            Tensor du = empty_on(g.sizes().vec(), g.dtype(), index);
            if (dg.numel() > 0) {
                DeviceGuard guard(index);
                check_launch(tp_musa_swiglu_bwd(dy.data_ptr(), g.data_ptr(), u.data_ptr(),
                                                dg.data_ptr(), du.data_ptr(), *code, dg.numel(),
                                                stream(index)),
                             "fused_swiglu_backward");
            }
            return std::make_tuple(dg, du);
        }
    }
    using fused_swiglu_backward_sig =
        std::tuple<Tensor, Tensor>(const Tensor&, const Tensor&, const Tensor&);
    return audited_host_fallback<"fused_swiglu_backward", fused_swiglu_backward_sig>(
        grad, gate, up);
}

Tensor fused_mul_add_scalar_kernel(const Tensor& self, const Scalar& other, const Scalar& addend) {
    if (auto r = affine_native(self, other.toDouble(), addend.toDouble(), std::nullopt,
                               self.dtype()))
        return *r;
    return audited_host_fallback<"fused_mul_add.Scalar", sig::fused_mul_add__Scalar>(
        self, other, addend);
}


} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, MUSAElementwiseUnaryKernels) {
    m.impl("exp", static_cast<sig::exp*>(&exp_kernel));
    m.impl("log", static_cast<sig::log*>(&log_kernel));
    m.impl("sqrt", static_cast<sig::sqrt*>(&sqrt_kernel));
    m.impl("rsqrt", static_cast<sig::rsqrt*>(&rsqrt_kernel));
    m.impl("neg", static_cast<sig::neg*>(&neg_kernel));
    m.impl("abs", static_cast<sig::abs*>(&abs_kernel));
    m.impl("sin", static_cast<sig::sin*>(&sin_kernel));
    m.impl("cos", static_cast<sig::cos*>(&cos_kernel));
    m.impl("tanh", static_cast<sig::tanh*>(&tanh_kernel));
    m.impl("sigmoid", static_cast<sig::sigmoid*>(&sigmoid_kernel));
    m.impl("relu", static_cast<sig::relu*>(&relu_kernel));
    m.impl("relu_", static_cast<sig::relu_*>(&relu__kernel));
    m.impl("relu6", static_cast<sig::relu6*>(&relu6_kernel));
    m.impl("hardswish", static_cast<sig::hardswish*>(&hardswish_kernel));
    m.impl("hardsigmoid", static_cast<sig::hardsigmoid*>(&hardsigmoid_kernel));
    m.impl("leaky_relu", static_cast<sig::leaky_relu*>(&leaky_relu_kernel));
    m.impl("hardtanh", static_cast<sig::hardtanh*>(&hardtanh_kernel));
    m.impl("elu", static_cast<sig::elu*>(&elu_kernel));
    m.impl("selu", static_cast<sig::selu*>(&selu_kernel));
    m.impl("mish", static_cast<sig::mish*>(&mish_kernel));
    m.impl("softplus", static_cast<sig::softplus*>(&softplus_kernel));
    m.impl("silu", static_cast<sig::silu*>(&silu_kernel));
    m.impl("gelu", static_cast<sig::gelu*>(&gelu_kernel));
    m.impl("sign", static_cast<sig::sign*>(&sign_kernel));
    m.impl("square", static_cast<sig::square*>(&square_kernel));
    m.impl("gelu_", static_cast<sig::gelu_*>(&gelu__kernel));
    m.impl("elu_", static_cast<sig::elu_*>(&elu__kernel));
    m.impl("leaky_relu_", static_cast<sig::leaky_relu_*>(&leaky_relu__kernel));
    m.impl("hardtanh_", static_cast<sig::hardtanh_*>(&hardtanh__kernel));
    m.impl("tan", static_cast<sig::tan*>(&tan_kernel));
    m.impl("tan_", static_cast<sig::tan_*>(&tan__kernel));
    m.impl("asin", static_cast<sig::asin*>(&asin_kernel));
    m.impl("asin_", static_cast<sig::asin_*>(&asin__kernel));
    m.impl("acos", static_cast<sig::acos*>(&acos_kernel));
    m.impl("acos_", static_cast<sig::acos_*>(&acos__kernel));
    m.impl("atan", static_cast<sig::atan*>(&atan_kernel));
    m.impl("atan_", static_cast<sig::atan_*>(&atan__kernel));
    m.impl("sinh", static_cast<sig::sinh*>(&sinh_kernel));
    m.impl("sinh_", static_cast<sig::sinh_*>(&sinh__kernel));
    m.impl("cosh", static_cast<sig::cosh*>(&cosh_kernel));
    m.impl("cosh_", static_cast<sig::cosh_*>(&cosh__kernel));
    m.impl("asinh", static_cast<sig::asinh*>(&asinh_kernel));
    m.impl("asinh_", static_cast<sig::asinh_*>(&asinh__kernel));
    m.impl("acosh", static_cast<sig::acosh*>(&acosh_kernel));
    m.impl("acosh_", static_cast<sig::acosh_*>(&acosh__kernel));
    m.impl("atanh", static_cast<sig::atanh*>(&atanh_kernel));
    m.impl("atanh_", static_cast<sig::atanh_*>(&atanh__kernel));
    m.impl("erf", static_cast<sig::erf*>(&erf_kernel));
    m.impl("erf_", static_cast<sig::erf_*>(&erf__kernel));
    m.impl("erfc", static_cast<sig::erfc*>(&erfc_kernel));
    m.impl("erfc_", static_cast<sig::erfc_*>(&erfc__kernel));
    m.impl("erfinv", static_cast<sig::erfinv*>(&erfinv_kernel));
    m.impl("erfinv_", static_cast<sig::erfinv_*>(&erfinv__kernel));
    m.impl("expm1", static_cast<sig::expm1*>(&expm1_kernel));
    m.impl("expm1_", static_cast<sig::expm1_*>(&expm1__kernel));
    m.impl("log1p", static_cast<sig::log1p*>(&log1p_kernel));
    m.impl("log1p_", static_cast<sig::log1p_*>(&log1p__kernel));
    m.impl("log2", static_cast<sig::log2*>(&log2_kernel));
    m.impl("log2_", static_cast<sig::log2_*>(&log2__kernel));
    m.impl("log10", static_cast<sig::log10*>(&log10_kernel));
    m.impl("log10_", static_cast<sig::log10_*>(&log10__kernel));
    m.impl("frac", static_cast<sig::frac*>(&frac_kernel));
    m.impl("frac_", static_cast<sig::frac_*>(&frac__kernel));
    m.impl("exp2", static_cast<sig::exp2*>(&exp2_kernel));
    m.impl("exp2_", static_cast<sig::exp2_*>(&exp2__kernel));
    m.impl("exp_", static_cast<sig::exp_*>(&exp__kernel));
    m.impl("log_", static_cast<sig::log_*>(&log__kernel));
    m.impl("sqrt_", static_cast<sig::sqrt_*>(&sqrt__kernel));
    m.impl("rsqrt_", static_cast<sig::rsqrt_*>(&rsqrt__kernel));
    m.impl("neg_", static_cast<sig::neg_*>(&neg__kernel));
    m.impl("abs_", static_cast<sig::abs_*>(&abs__kernel));
    m.impl("sin_", static_cast<sig::sin_*>(&sin__kernel));
    m.impl("cos_", static_cast<sig::cos_*>(&cos__kernel));
    m.impl("tanh_", static_cast<sig::tanh_*>(&tanh__kernel));
    m.impl("sigmoid_", static_cast<sig::sigmoid_*>(&sigmoid__kernel));
    m.impl("silu_", static_cast<sig::silu_*>(&silu__kernel));
    m.impl("relu6_", static_cast<sig::relu6_*>(&relu6__kernel));
    m.impl("hardswish_", static_cast<sig::hardswish_*>(&hardswish__kernel));
    m.impl("hardsigmoid_", static_cast<sig::hardsigmoid_*>(&hardsigmoid__kernel));
    m.impl("selu_", static_cast<sig::selu_*>(&selu__kernel));
    m.impl("mish_", static_cast<sig::mish_*>(&mish__kernel));
    m.impl("sign_", static_cast<sig::sign_*>(&sign__kernel));
    m.impl("square_", static_cast<sig::square_*>(&square__kernel));
    m.impl("isnan", static_cast<sig::isnan*>(&isnan_kernel));
    m.impl("isinf", static_cast<sig::isinf*>(&isinf_kernel));
    m.impl("isfinite", static_cast<sig::isfinite*>(&isfinite_kernel));
    m.impl("isposinf", static_cast<sig::isposinf*>(&isposinf_kernel));
    m.impl("isneginf", static_cast<sig::isneginf*>(&isneginf_kernel));
    m.impl("nan_to_num", static_cast<sig::nan_to_num*>(&nan_to_num_kernel));
    m.impl("nan_to_num_", static_cast<sig::nan_to_num_*>(&nan_to_num__kernel));
    m.impl("bitwise_not", static_cast<sig::bitwise_not*>(&bitwise_not_kernel));
    m.impl("bitwise_not_", static_cast<sig::bitwise_not_*>(&bitwise_not__kernel));
    m.impl("lgamma", static_cast<sig::lgamma*>(&lgamma_kernel));
    m.impl("lgamma_", static_cast<sig::lgamma_*>(&lgamma__kernel));
    m.impl("sinc", static_cast<sig::sinc*>(&sinc_kernel));
    m.impl("sinc_", static_cast<sig::sinc_*>(&sinc__kernel));
    m.impl("logit", static_cast<sig::logit*>(&logit_kernel));
    m.impl("logit_", static_cast<sig::logit_*>(&logit__kernel));
    m.impl("logit_backward", static_cast<sig::logit_backward*>(&logit_backward_kernel));
    m.impl("fused_swiglu", static_cast<sig::fused_swiglu*>(&fused_swiglu_kernel));
    m.impl("fused_swiglu_backward",
           static_cast<std::tuple<Tensor, Tensor>(*)(const Tensor&, const Tensor&, const Tensor&)>(
               &fused_swiglu_backward_kernel));
    m.impl("fused_mul_add.Scalar",
           static_cast<sig::fused_mul_add__Scalar*>(&fused_mul_add_scalar_kernel));
}

} // namespace musa
} // namespace tensorplay
