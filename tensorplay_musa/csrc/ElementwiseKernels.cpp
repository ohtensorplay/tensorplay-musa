// Elementwise unary math and binary arithmetic on MUSA kernels, with the
// scalar forms folded into one affine transform.

#include <cmath>
#include <optional>

#include "CpuFallback.h"
#include "Dispatcher.h"
#include "MusaKernels.h"
#include "TypePromotion.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace musa {

namespace {

namespace sig = kernel_signatures;

// Unary op codes, matching kernels/device.h.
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

enum BinaryOp : int {
    BIN_ADD = 0,
    BIN_SUB,
    BIN_MUL,
    BIN_DIV,
    BIN_MAX,
    BIN_MIN,
    BIN_ATAN2,
    BIN_FMOD,
    BIN_REMAINDER,
    BIN_LOGADDEXP,
    BIN_LOGADDEXP2,
    BIN_HYPOT,
    BIN_COPYSIGN,
    BIN_FLOOR_DIV,
    BIN_TRUNC_DIV,
};

// Logical op codes, matching kernels/device.h.
enum LogicOp : int {
    LOG_AND = 0,
    LOG_OR,
    LOG_XOR,
};

// Comparison op codes, matching kernels/device.h.
enum CmpOp : int {
    CMP_EQ = 0,
    CMP_NE,
    CMP_LT,
    CMP_LE,
    CMP_GT,
    CMP_GE,
};

bool is_host_scalar(const Tensor& t) {
    return t.device().is_cpu() && t.numel() == 1 && t.dim() == 0;
}

bool int_unary(int op) {
    return op == UN_NEG || op == UN_ABS || op == UN_SIGN || op == UN_FLOOR || op == UN_CEIL ||
           op == UN_ROUND || op == UN_TRUNC || op == UN_SQUARE;
}

DType binary_result_dtype(const Tensor& a, const Tensor& b) {
    if (a.dtype() == b.dtype()) return a.dtype();
    const bool a_scalar = a.dim() == 0;
    const bool b_scalar = b.dim() == 0;
    if (a_scalar != b_scalar) {
        const Tensor& full = a_scalar ? b : a;
        const Tensor& scalar = a_scalar ? a : b;
        const bool same_kind = isFloatingType(full.dtype()) == isFloatingType(scalar.dtype()) &&
                               (full.dtype() == DType::Bool) == (scalar.dtype() == DType::Bool);
        if (same_kind || (isFloatingType(full.dtype()) && !isFloatingType(scalar.dtype()))) {
            return full.dtype();
        }
    }
    return promoteTypes(a.dtype(), b.dtype());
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

std::optional<Tensor> binary_native(const Tensor& a, const Tensor& b, double alpha, int op,
                                    const std::optional<Tensor>& out) {
    const bool a_m = a.device().is_privateuse1();
    const bool b_m = b.device().is_privateuse1();
    if (!(a_m || is_host_scalar(a)) || !(b_m || is_host_scalar(b))) return std::nullopt;
    if (!a_m && !b_m) return std::nullopt;

    const Tensor& anchor = a_m ? a : b;
    const int index = index_of(anchor.device());
    const DType dtype = binary_result_dtype(a, b);
    if ((dtype == DType::ComplexFloat || dtype == DType::ComplexDouble) &&
        a.dtype() == dtype && b.dtype() == dtype && a_m && b_m &&
        (op == BIN_ADD || op == BIN_SUB || op == BIN_MUL || op == BIN_DIV)) {
        std::vector<int64_t> shape = broadcast_shape(a.sizes().vec(), b.sizes().vec());
        if (out && out->defined() &&
            (out->dtype() != dtype || out->sizes().vec() != shape ||
             !out->device().is_privateuse1())) {
            return std::nullopt;
        }
        Tensor result = out && out->defined() ? *out : empty_on(shape, dtype, index);
        if (result.numel() == 0) return result;
        Tensor dense = result.is_contiguous() ? result : empty_on(shape, dtype, index);
        Geo g = make_geo(a, b, dense);
        const bool is_double = (dtype == DType::ComplexDouble);
        {
            DeviceGuard guard(index);
            check_launch(tp_musa_complex_binary(dense.data_ptr(), a.data_ptr(), b.data_ptr(),
                                                is_double ? 1 : 0, op, alpha, g, stream(index)),
                         "complex_binary");
        }
        if (dense.data_ptr() != result.data_ptr()) strided_copy(result, dense);
        return result;
    }
    const auto code = dtype_code(dtype);
    if (!code) return std::nullopt;
    // True division on integers promotes on the host; only floating types
    // divide on the device.
    if (op == BIN_DIV && !isFloatingType(dtype)) return std::nullopt;

    std::vector<int64_t> shape = broadcast_shape(a.sizes().vec(), b.sizes().vec());
    if (out && out->defined()) {
        if (out->dtype() != dtype || out->sizes().vec() != shape ||
            !out->device().is_privateuse1())
            return std::nullopt;
    }
    const bool cl_same = a_m && b_m && a.sizes().vec() == shape && b.sizes().vec() == shape &&
                         is_dense_channels_last(a) && is_dense_channels_last(b);
    Tensor result = out && out->defined()
                        ? *out
                        : (cl_same ? empty_like_layout_on(a, shape, dtype, index)
                                   : empty_on(shape, dtype, index));

    Tensor left = a_m ? (cl_same && a.dtype() == dtype ? a : to_dtype(contiguous_on_device(a), dtype))
                      : empty_on({1}, dtype, index);
    Tensor right = b_m ? (cl_same && b.dtype() == dtype ? b : to_dtype(contiguous_on_device(b), dtype))
                       : empty_on({1}, dtype, index);
    if (!a_m) left.fill_(a.item());
    if (!b_m) right.fill_(b.item());

    // `alpha` scales the second operand for add and sub: a ± alpha * b.
    if ((op == BIN_ADD || op == BIN_SUB) && alpha != 1.0) {
        const Tensor scaled = empty_on(right.sizes().vec(), dtype, index);
        DeviceGuard guard(index);
        check_launch(tp_musa_affine(scaled.data_ptr(), right.data_ptr(), *code, alpha, 0.0,
                                    scaled.numel(), stream(index)),
                     "affine");
        right = scaled;
    }
    if (result.numel() == 0) return result;

    Tensor dense = (result.is_contiguous() || is_dense_channels_last(result))
                       ? result
                       : empty_on(shape, dtype, index);
    Geo g = make_geo(left, right, dense);
    {
        DeviceGuard guard(index);
        check_launch(tp_musa_binary(dense.data_ptr(), left.data_ptr(), right.data_ptr(), *code,
                                    op, g, stream(index)),
                     "binary");
    }
    if (dense.data_ptr() != result.data_ptr()) strided_copy(result, dense);
    return result;
}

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

Tensor exp_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_EXP)) return *r;
    return cpu_fallback::Kernel<"exp", sig::exp>::call(self);
}

Tensor log_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_LOG)) return *r;
    return cpu_fallback::Kernel<"log", sig::log>::call(self);
}

Tensor sqrt_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_SQRT)) return *r;
    return cpu_fallback::Kernel<"sqrt", sig::sqrt>::call(self);
}

Tensor rsqrt_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_RSQRT)) return *r;
    return cpu_fallback::Kernel<"rsqrt", sig::rsqrt>::call(self);
}

Tensor neg_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_NEG)) return *r;
    return cpu_fallback::Kernel<"neg", sig::neg>::call(self);
}

Tensor abs_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_ABS)) return *r;
    return cpu_fallback::Kernel<"abs", sig::abs>::call(self);
}

Tensor sin_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_SIN)) return *r;
    return cpu_fallback::Kernel<"sin", sig::sin>::call(self);
}

Tensor cos_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_COS)) return *r;
    return cpu_fallback::Kernel<"cos", sig::cos>::call(self);
}

Tensor tanh_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_TANH)) return *r;
    return cpu_fallback::Kernel<"tanh", sig::tanh>::call(self);
}

Tensor sigmoid_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_SIGMOID)) return *r;
    return cpu_fallback::Kernel<"sigmoid", sig::sigmoid>::call(self);
}

Tensor relu_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_RELU)) return *r;
    return cpu_fallback::Kernel<"relu", sig::relu>::call(self);
}

Tensor& relu__kernel(Tensor& self) {
    if (auto r = unary_native(self, self, UN_RELU)) return self;
    return cpu_fallback::Kernel<"relu_", sig::relu_>::call(self);
}

Tensor silu_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_SILU)) return *r;
    return cpu_fallback::Kernel<"silu", sig::silu>::call(self);
}

Tensor gelu_kernel(const Tensor& self, const std::string& approximate) {
    const int op = (approximate == "tanh") ? UN_GELU : UN_GELU_EXACT;
    if (approximate == "tanh" || approximate == "none") {
        if (auto r = unary_native(self, std::nullopt, op)) return *r;
    }
    return cpu_fallback::Kernel<"gelu", sig::gelu>::call(self, approximate);
}

Tensor& gelu__kernel(Tensor& self, const std::string& approximate) {
    const int op = (approximate == "tanh") ? UN_GELU : UN_GELU_EXACT;
    if (approximate == "tanh" || approximate == "none") {
        if (unary_native(self, self, op)) return self;
    }
    return cpu_fallback::Kernel<"gelu_", sig::gelu_>::call(self, approximate);
}

Tensor relu6_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_RELU6)) return *r;
    return cpu_fallback::Kernel<"relu6", sig::relu6>::call(self);
}

Tensor hardswish_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_HARDSWISH)) return *r;
    return cpu_fallback::Kernel<"hardswish", sig::hardswish>::call(self);
}

Tensor hardsigmoid_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_HARDSIGMOID)) return *r;
    return cpu_fallback::Kernel<"hardsigmoid", sig::hardsigmoid>::call(self);
}

Tensor leaky_relu_kernel(const Tensor& self, const Scalar& negative_slope) {
    if (auto r = unary_native(self, std::nullopt, UN_LEAKY_RELU,
                              negative_slope.toDouble())) return *r;
    return cpu_fallback::Kernel<"leaky_relu", sig::leaky_relu>::call(self, negative_slope);
}

Tensor hardtanh_kernel(const Tensor& self, const Scalar& min_val, const Scalar& max_val) {
    if (auto r = unary_native(self, std::nullopt, UN_HARDTANH, min_val.toDouble(),
                              max_val.toDouble())) return *r;
    return cpu_fallback::Kernel<"hardtanh", sig::hardtanh>::call(self, min_val, max_val);
}

std::optional<Tensor> compare_scalar_native(const Tensor& self, const Scalar& other, int op);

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
    return cpu_fallback::Kernel<"elu", sig::elu>::call(self, alpha, scale, input_scale);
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
    return cpu_fallback::Kernel<"elu_", sig::elu_>::call(self, alpha, scale, input_scale);
}

Tensor selu_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_SELU)) return *r;
    return cpu_fallback::Kernel<"selu", sig::selu>::call(self);
}

Tensor mish_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_MISH)) return *r;
    return cpu_fallback::Kernel<"mish", sig::mish>::call(self);
}

Tensor softplus_kernel(const Tensor& self, const Scalar& beta, const Scalar& threshold) {
    if (auto r = unary_native(self, std::nullopt, UN_SOFTPLUS, beta.toDouble(),
                              threshold.toDouble())) return *r;
    return cpu_fallback::Kernel<"softplus", sig::softplus>::call(self, beta, threshold);
}

Tensor sign_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_SIGN)) return *r;
    return cpu_fallback::Kernel<"sign", sig::sign>::call(self);
}

Tensor square_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_SQUARE)) return *r;
    return cpu_fallback::Kernel<"square", sig::square>::call(self);
}

Tensor add_kernel(const Tensor& self, const Tensor& other, const Scalar& alpha) {
    if (auto r = binary_native(self, other, alpha.toDouble(), BIN_ADD, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"add.Tensor", sig::add__Tensor>::call(self, other, alpha);
}

Tensor sub_kernel(const Tensor& self, const Tensor& other, const Scalar& alpha) {
    if (auto r = binary_native(self, other, alpha.toDouble(), BIN_SUB, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"sub.Tensor", sig::sub__Tensor>::call(self, other, alpha);
}

Tensor mul_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = binary_native(self, other, 1.0, BIN_MUL, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"mul.Tensor", sig::mul__Tensor>::call(self, other);
}

Tensor div_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = binary_native(self, other, 1.0, BIN_DIV, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"div.Tensor", sig::div__Tensor>::call(self, other);
}

Tensor maximum_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = binary_native(self, other, 1.0, BIN_MAX, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"maximum", sig::maximum>::call(self, other);
}

Tensor minimum_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = binary_native(self, other, 1.0, BIN_MIN, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"minimum", sig::minimum>::call(self, other);
}

Tensor& add__kernel(Tensor& self, const Tensor& other, const Scalar& alpha) {
    if (binary_native(self, other, alpha.toDouble(), BIN_ADD, self)) return self;
    return cpu_fallback::Kernel<"add_.Tensor", sig::add___Tensor>::call(self, other, alpha);
}

Tensor& sub__kernel(Tensor& self, const Tensor& other, const Scalar& alpha) {
    if (binary_native(self, other, alpha.toDouble(), BIN_SUB, self)) return self;
    return cpu_fallback::Kernel<"sub_.Tensor", sig::sub___Tensor>::call(self, other, alpha);
}

Tensor& mul__kernel(Tensor& self, const Tensor& other) {
    if (binary_native(self, other, 1.0, BIN_MUL, self)) return self;
    return cpu_fallback::Kernel<"mul_.Tensor", sig::mul___Tensor>::call(self, other);
}

Tensor& div__kernel(Tensor& self, const Tensor& other) {
    if (binary_native(self, other, 1.0, BIN_DIV, self)) return self;
    return cpu_fallback::Kernel<"div_.Tensor", sig::div___Tensor>::call(self, other);
}

Tensor add_scalar_kernel(const Tensor& self, const Scalar& other, const Scalar& alpha) {
    if (auto r = affine_native(self, 1.0, alpha.toDouble() * other.toDouble(), std::nullopt,
                               self.dtype()))
        return *r;
    return cpu_fallback::Kernel<"add.Scalar", sig::add__Scalar>::call(self, other, alpha);
}

Tensor sub_scalar_kernel(const Tensor& self, const Scalar& other, const Scalar& alpha) {
    if (auto r = affine_native(self, 1.0, -alpha.toDouble() * other.toDouble(), std::nullopt,
                               self.dtype()))
        return *r;
    return cpu_fallback::Kernel<"sub.Scalar", sig::sub__Scalar>::call(self, other, alpha);
}

Tensor rsub_scalar_kernel(const Tensor& self, const Scalar& other, const Scalar& alpha) {
    if (auto r = affine_native(self, -alpha.toDouble(), other.toDouble(), std::nullopt,
                               self.dtype()))
        return *r;
    return cpu_fallback::Kernel<"rsub.Scalar", sig::rsub__Scalar>::call(self, other, alpha);
}

Tensor mul_scalar_kernel(const Tensor& self, const Scalar& other) {
    if (auto r = affine_native(self, other.toDouble(), 0.0, std::nullopt, self.dtype()))
        return *r;
    return cpu_fallback::Kernel<"mul.Scalar", sig::mul__Scalar>::call(self, other);
}

Tensor div_scalar_kernel(const Tensor& self, const Scalar& other) {
    const DType dtype =
        isFloatingType(self.dtype()) ? self.dtype() : DType::Float32;
    if (auto r = affine_native(self, 1.0 / other.toDouble(), 0.0, std::nullopt, dtype))
        return *r;
    return cpu_fallback::Kernel<"div.Scalar", sig::div__Scalar>::call(self, other);
}

Tensor& add__scalar_kernel(Tensor& self, const Scalar& other, const Scalar& alpha) {
    if (affine_native(self, 1.0, alpha.toDouble() * other.toDouble(), self, self.dtype()))
        return self;
    return cpu_fallback::Kernel<"add_.Scalar", sig::add___Scalar>::call(self, other, alpha);
}

Tensor& mul__scalar_kernel(Tensor& self, const Scalar& other) {
    if (affine_native(self, other.toDouble(), 0.0, self, self.dtype())) return self;
    return cpu_fallback::Kernel<"mul_.Scalar", sig::mul___Scalar>::call(self, other);
}

Tensor& div__scalar_kernel(Tensor& self, const Scalar& other) {
    if (affine_native(self, 1.0 / other.toDouble(), 0.0, self, self.dtype())) return self;
    return cpu_fallback::Kernel<"div_.Scalar", sig::div___Scalar>::call(self, other);
}

// ============================================================ comparisons

// The width a tensor and a scalar are compared in.  A floating scalar meets a
// floating tensor at the tensor's width, an integer tensor widens to float only
// when the scalar itself is fractional, and the scalar never truncates into an
// integer operand.
DType comparison_dtype(DType tensor_dtype, const Scalar& scalar) {
    if (scalar.dtype() == DType::Bool) return tensor_dtype;
    if (isComplexType(scalar.dtype())) return tensor_dtype;
    if (isFloatingType(scalar.dtype())) {
        return isFloatingType(tensor_dtype) ? tensor_dtype : DType::Float32;
    }
    return tensor_dtype;
}

std::optional<Tensor> compare_native(const Tensor& a, const Tensor& b, int op) {
    if (!a.device().is_privateuse1() || !b.device().is_privateuse1()) return std::nullopt;
    if (index_of(a.device()) != index_of(b.device())) return std::nullopt;
    if (a.dtype() != b.dtype()) return std::nullopt;
    const DType dtype = a.dtype();
    const auto code = dtype_code(dtype);
    if (!code) return std::nullopt;

    const std::vector<int64_t> shape = broadcast_shape(a.sizes().vec(), b.sizes().vec());
    const int index = index_of(a.device());
    const Tensor result = empty_on(shape, DType::Bool, index);
    const Tensor left = contiguous_on_device(a);
    const Tensor right = contiguous_on_device(b);
    if (result.numel() == 0) return result;
    const Geo g = make_geo(left, right, result);
    {
        DeviceGuard guard(index);
        check_launch(tp_musa_compare(result.data_ptr(), left.data_ptr(), right.data_ptr(), *code,
                                     op, g, stream(index)),
                     "compare");
    }
    return result;
}

std::optional<Tensor> compare_scalar_native(const Tensor& self, const Scalar& other, int op) {
    if (!self.device().is_privateuse1()) return std::nullopt;
    const int index = index_of(self.device());
    const DType common = comparison_dtype(self.dtype(), other);
    const auto code = dtype_code(common);
    if (!code) return std::nullopt;

    const Tensor x = to_dtype(contiguous_on_device(self), common);
    const Tensor result = empty_on(self.sizes().vec(), DType::Bool, index);
    if (result.numel() == 0) return result;
    {
        DeviceGuard guard(index);
        check_launch(tp_musa_compare_scalar(result.data_ptr(), x.data_ptr(), *code, op,
                                            other.toDouble(), other.to<int64_t>(),
                                            result.numel(), stream(index)),
                     "compare_scalar");
    }
    return result;
}

std::optional<Tensor> logical_native(const Tensor& a, const Tensor& b, int op) {
    if (!a.device().is_privateuse1() || !b.device().is_privateuse1()) return std::nullopt;
    if (index_of(a.device()) != index_of(b.device())) return std::nullopt;
    if (a.dtype() != b.dtype()) return std::nullopt;
    const auto code = dtype_code(a.dtype());
    if (!code) return std::nullopt;

    const std::vector<int64_t> shape = broadcast_shape(a.sizes().vec(), b.sizes().vec());
    const int index = index_of(a.device());
    const Tensor result = empty_on(shape, DType::Bool, index);
    const Tensor left = contiguous_on_device(a);
    const Tensor right = contiguous_on_device(b);
    if (result.numel() == 0) return result;
    const Geo g = make_geo(left, right, result);
    {
        DeviceGuard guard(index);
        check_launch(tp_musa_logical(result.data_ptr(), left.data_ptr(), right.data_ptr(), *code,
                                     op, g, stream(index)),
                     "logical");
    }
    return result;
}

#define TP_DEFINE_LOGICAL(NAME, OPCODE)                                              \
    Tensor NAME##_kernel(const Tensor& self, const Tensor& other) {                  \
        if (auto r = logical_native(self, other, OPCODE)) return *r;                 \
        return cpu_fallback::Kernel<#NAME, sig::NAME>::call(self, other);            \
    }

TP_DEFINE_LOGICAL(logical_and, LOG_AND)
TP_DEFINE_LOGICAL(logical_or, LOG_OR)
TP_DEFINE_LOGICAL(logical_xor, LOG_XOR)
#undef TP_DEFINE_LOGICAL

// ``logical_not`` is the comparison of the operand against zero, which gives
// the boolean result the operator reports.
Tensor logical_not_kernel(const Tensor& self) {
    if (auto r = compare_scalar_native(self, Scalar(int64_t(0)), CMP_EQ)) return *r;
    return cpu_fallback::Kernel<"logical_not", sig::logical_not>::call(self);
}

// ================================================================ selection

std::vector<int64_t> broadcast_shape3(const std::vector<int64_t>& a,
                                      const std::vector<int64_t>& b,
                                      const std::vector<int64_t>& c) {
    return broadcast_shape(broadcast_shape(a, b), c);
}

Tensor scalar_on(const Scalar& value, DType dtype, int index) {
    Tensor t = empty_on({1}, dtype, index);
    t.fill_(value);
    return t;
}

std::optional<Tensor> where_native(const Tensor& condition, const Tensor& self,
                                   const Tensor& other) {
    if (!condition.device().is_privateuse1() || !self.device().is_privateuse1() ||
        !other.device().is_privateuse1()) {
        return std::nullopt;
    }
    if (index_of(condition.device()) != index_of(self.device()) ||
        index_of(self.device()) != index_of(other.device())) {
        return std::nullopt;
    }
    if (condition.dtype() != DType::Bool) return std::nullopt;
    const DType common = promoteTypes(self.dtype(), other.dtype());
    const auto code = dtype_code(common);
    if (!code || isComplexType(common)) return std::nullopt;

    const std::vector<int64_t> shape =
        broadcast_shape3(condition.sizes().vec(), self.sizes().vec(), other.sizes().vec());
    const int index = index_of(self.device());
    const Tensor result = empty_on(shape, common, index);
    if (result.numel() == 0) return result;
    const Tensor cond = contiguous_on_device(condition);
    const Tensor left = to_dtype(contiguous_on_device(self), common);
    const Tensor right = to_dtype(contiguous_on_device(other), common);
    const Geo g = make_cond_geo(cond, left, right, result);
    {
        DeviceGuard guard(index);
        check_launch(tp_musa_where(result.data_ptr(), cond.data_ptr(), left.data_ptr(),
                                   right.data_ptr(), *code, g, stream(index)),
                     "where");
    }
    return result;
}

Tensor where_kernel(const Tensor& condition, const Tensor& self, const Tensor& other) {
    if (auto r = where_native(condition, self, other)) return *r;
    return cpu_fallback::Kernel<"where.self", sig::where__self>::call(condition, self, other);
}

Tensor where_scalar_self_kernel(const Tensor& condition, const Scalar& self,
                                const Tensor& other) {
    if (condition.device().is_privateuse1() && other.device().is_privateuse1()) {
        const DType common = result_type(self, other.dtype());
        if (dtype_code(common) && !isComplexType(common)) {
            const Tensor filled = scalar_on(self, common, index_of(other.device()));
            if (auto r = where_native(condition, filled, other)) return *r;
        }
    }
    return cpu_fallback::Kernel<"where.ScalarSelf", sig::where__ScalarSelf>::call(condition, self,
                                                                                other);
}

Tensor where_scalar_other_kernel(const Tensor& condition, const Tensor& self,
                                 const Scalar& other) {
    if (condition.device().is_privateuse1() && self.device().is_privateuse1()) {
        const DType common = result_type(other, self.dtype());
        if (dtype_code(common) && !isComplexType(common)) {
            const Tensor filled = scalar_on(other, common, index_of(self.device()));
            if (auto r = where_native(condition, self, filled)) return *r;
        }
    }
    return cpu_fallback::Kernel<"where.ScalarOther", sig::where__ScalarOther>::call(condition,
                                                                                  self, other);
}

DType where_scalar_dtype(const Scalar& self, const Scalar& other) {
    if (self.isComplex() || other.isComplex()) return promoteTypes(self.dtype(), other.dtype());
    if (self.isFloatingPoint() || other.isFloatingPoint()) {
        return self.dtype() == DType::Float64 || other.dtype() == DType::Float64
                   ? DType::Float64
                   : DType::Float32;
    }
    return DType::Int64;
}

Tensor where_scalar_kernel(const Tensor& condition, const Scalar& self, const Scalar& other) {
    if (condition.device().is_privateuse1()) {
        const DType common = where_scalar_dtype(self, other);
        if (dtype_code(common) && !isComplexType(common)) {
            const int index = index_of(condition.device());
            const Tensor left = scalar_on(self, common, index);
            const Tensor right = scalar_on(other, common, index);
            if (auto r = where_native(condition, left, right)) return *r;
        }
    }
    return cpu_fallback::Kernel<"where.Scalar", sig::where__Scalar>::call(condition, self, other);
}

#define TP_DEFINE_COMPARE(NAME, OPCODE)                                              \
    Tensor NAME##_tensor_kernel(const Tensor& self, const Tensor& other) {           \
        if (auto r = compare_native(self, other, OPCODE)) return *r;                 \
        return cpu_fallback::Kernel<#NAME ".Tensor", sig::NAME##__Tensor>::call(     \
            self, other);                                                            \
    }                                                                                \
    Tensor NAME##_scalar_kernel(const Tensor& self, const Scalar& other) {           \
        if (auto r = compare_scalar_native(self, other, OPCODE)) return *r;          \
        return cpu_fallback::Kernel<#NAME ".Scalar", sig::NAME##__Scalar>::call(     \
            self, other);                                                            \
    }

TP_DEFINE_COMPARE(eq, CMP_EQ)
TP_DEFINE_COMPARE(ne, CMP_NE)
TP_DEFINE_COMPARE(lt, CMP_LT)
TP_DEFINE_COMPARE(le, CMP_LE)
TP_DEFINE_COMPARE(gt, CMP_GT)
TP_DEFINE_COMPARE(ge, CMP_GE)
#undef TP_DEFINE_COMPARE

#define TP_DEFINE_UNARY_OP(NAME, OPCODE)                                             \
    Tensor NAME##_kernel(const Tensor& self) {                                       \
        if (auto r = unary_native(self, std::nullopt, OPCODE)) return *r;            \
        return cpu_fallback::Kernel<#NAME, sig::NAME>::call(self);                   \
    }                                                                                \
    Tensor& NAME##__kernel(Tensor& self) {                                           \
        if (unary_native(self, self, OPCODE)) return self;                           \
        return cpu_fallback::Kernel<#NAME "_", sig::NAME##_>::call(self);            \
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
        return cpu_fallback::Kernel<#NAME "_", sig::NAME##_>::call(self);            \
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
    return cpu_fallback::Kernel<"leaky_relu_", sig::leaky_relu_>::call(self, negative_slope);
}

Tensor& hardtanh__kernel(Tensor& self, const Scalar& min_val, const Scalar& max_val) {
    if (unary_native(self, self, UN_HARDTANH, min_val.toDouble(), max_val.toDouble())) return self;
    return cpu_fallback::Kernel<"hardtanh_", sig::hardtanh_>::call(self, min_val, max_val);
}

Tensor& sub__scalar_kernel(Tensor& self, const Scalar& other, const Scalar& alpha) {
    if (affine_native(self, 1.0, -alpha.toDouble() * other.toDouble(), self, self.dtype()))
        return self;
    return cpu_fallback::Kernel<"sub_.Scalar", sig::sub___Scalar>::call(self, other, alpha);
}

Tensor rsub_tensor_kernel(const Tensor& self, const Tensor& other, const Scalar& alpha) {
    if (auto r = binary_native(other, self, alpha.toDouble(), BIN_SUB, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"rsub.Tensor", sig::rsub__Tensor>::call(self, other, alpha);
}

Tensor atan2_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = binary_native(self, other, 1.0, BIN_ATAN2, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"atan2", sig::atan2>::call(self, other);
}

Tensor& atan2__kernel(Tensor& self, const Tensor& other) {
    if (binary_native(self, other, 1.0, BIN_ATAN2, self)) return self;
    return cpu_fallback::Kernel<"atan2_", sig::atan2_>::call(self, other);
}

std::optional<Tensor> binary_scalar_native(const Tensor& self, const Scalar& other, int op) {
    if (!self.device().is_privateuse1()) return std::nullopt;
    const auto code = dtype_code(self.dtype());
    if (!code) return std::nullopt;
    const int index = index_of(self.device());
    const Tensor x = contiguous_on_device(self);
    Tensor y = empty_on(x.sizes().vec(), x.dtype(), index);
    if (y.numel() > 0) {
        DeviceGuard guard(index);
        check_launch(tp_musa_binary_scalar(y.data_ptr(), x.data_ptr(), *code, op,
                                           other.toDouble(), other.to<int64_t>(), y.numel(),
                                           stream(index)),
                     "binary_scalar");
    }
    return y;
}

Tensor fmod_tensor_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = binary_native(self, other, 1.0, BIN_FMOD, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"fmod.Tensor", sig::fmod__Tensor>::call(self, other);
}

Tensor fmod_scalar_kernel(const Tensor& self, const Scalar& other) {
    if (auto r = binary_scalar_native(self, other, BIN_FMOD)) return *r;
    return cpu_fallback::Kernel<"fmod.Scalar", sig::fmod__Scalar>::call(self, other);
}

Tensor remainder_tensor_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = binary_native(self, other, 1.0, BIN_REMAINDER, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"remainder.Tensor", sig::remainder__Tensor>::call(self, other);
}

Tensor remainder_scalar_kernel(const Tensor& self, const Scalar& other) {
    if (auto r = binary_scalar_native(self, other, BIN_REMAINDER)) return *r;
    return cpu_fallback::Kernel<"remainder.Scalar", sig::remainder__Scalar>::call(self, other);
}

std::optional<Tensor> ternary_native(const Tensor& self, const Tensor& a, const Tensor& b,
                                     int op, double val, const std::optional<Tensor>& out) {
    if (!self.device().is_privateuse1() || !a.device().is_privateuse1() ||
        !b.device().is_privateuse1())
        return std::nullopt;
    if (!isFloatingType(self.dtype())) return std::nullopt;
    const DType dtype = self.dtype();
    const auto code = dtype_code(dtype);
    if (!code) return std::nullopt;
    const int index = index_of(self.device());
    std::vector<int64_t> shape =
        broadcast_shape(self.sizes().vec(), broadcast_shape(a.sizes().vec(), b.sizes().vec()));
    if (out && out->defined() &&
        (out->dtype() != dtype || out->sizes().vec() != shape || !out->device().is_privateuse1()))
        return std::nullopt;
    Tensor result = out && out->defined() ? *out : empty_on(shape, dtype, index);
    if (result.numel() == 0) return result;
    Tensor dense = result.is_contiguous() ? result : empty_on(shape, dtype, index);
    Tensor s_c = to_dtype(contiguous_on_device(self), dtype);
    Tensor a_c = to_dtype(contiguous_on_device(a), dtype);
    Tensor b_c = to_dtype(contiguous_on_device(b), dtype);
    Geo g = make_cond_geo(s_c, a_c, b_c, dense);
    {
        DeviceGuard guard(index);
        check_launch(tp_musa_ternary(dense.data_ptr(), s_c.data_ptr(), a_c.data_ptr(),
                                     b_c.data_ptr(), *code, op, val, g, stream(index)),
                     "ternary");
    }
    if (dense.data_ptr() != result.data_ptr()) strided_copy(result, dense);
    return result;
}

Tensor lerp_scalar_kernel(const Tensor& self, const Tensor& end, const Scalar& weight) {
    if (auto r = ternary_native(self, end, end, 0, weight.toDouble(), std::nullopt)) return *r;
    return cpu_fallback::Kernel<"lerp.Scalar", sig::lerp__Scalar>::call(self, end, weight);
}

Tensor lerp_tensor_kernel(const Tensor& self, const Tensor& end, const Tensor& weight) {
    if (auto r = ternary_native(self, end, weight, 3, 0.0, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"lerp.Tensor", sig::lerp__Tensor>::call(self, end, weight);
}

Tensor& lerp__scalar_kernel(Tensor& self, const Tensor& end, const Scalar& weight) {
    if (ternary_native(self, end, end, 0, weight.toDouble(), self)) return self;
    return cpu_fallback::Kernel<"lerp_.Scalar", sig::lerp___Scalar>::call(self, end, weight);
}

Tensor& lerp__tensor_kernel(Tensor& self, const Tensor& end, const Tensor& weight) {
    if (ternary_native(self, end, weight, 3, 0.0, self)) return self;
    return cpu_fallback::Kernel<"lerp_.Tensor", sig::lerp___Tensor>::call(self, end, weight);
}

Tensor addcmul_kernel(const Tensor& self, const Tensor& t1, const Tensor& t2, const Scalar& value) {
    if (auto r = ternary_native(self, t1, t2, 1, value.toDouble(), std::nullopt)) return *r;
    return cpu_fallback::Kernel<"addcmul", sig::addcmul>::call(self, t1, t2, value);
}

Tensor& addcmul__kernel(Tensor& self, const Tensor& t1, const Tensor& t2, const Scalar& value) {
    if (ternary_native(self, t1, t2, 1, value.toDouble(), self)) return self;
    return cpu_fallback::Kernel<"addcmul_", sig::addcmul_>::call(self, t1, t2, value);
}

Tensor addcdiv_kernel(const Tensor& self, const Tensor& t1, const Tensor& t2, const Scalar& value) {
    if (auto r = ternary_native(self, t1, t2, 2, value.toDouble(), std::nullopt)) return *r;
    return cpu_fallback::Kernel<"addcdiv", sig::addcdiv>::call(self, t1, t2, value);
}

Tensor& addcdiv__kernel(Tensor& self, const Tensor& t1, const Tensor& t2, const Scalar& value) {
    if (ternary_native(self, t1, t2, 2, value.toDouble(), self)) return self;
    return cpu_fallback::Kernel<"addcdiv_", sig::addcdiv_>::call(self, t1, t2, value);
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
        return cpu_fallback::Kernel<#NAME, sig::NAME>::call(self);                   \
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
    return cpu_fallback::Kernel<"nan_to_num", sig::nan_to_num>::call(self, nan, posinf, neginf);
}

Tensor& nan_to_num__kernel(Tensor& self, const Scalar& nan,
                           const std::optional<Scalar>& posinf,
                           const std::optional<Scalar>& neginf) {
    std::optional<double> n_d = nan.toDouble();
    std::optional<double> p_d = posinf ? std::optional<double>(posinf->toDouble()) : std::nullopt;
    std::optional<double> ng_d = neginf ? std::optional<double>(neginf->toDouble()) : std::nullopt;
    if (nan_to_num_native(self, n_d, p_d, ng_d, self)) return self;
    return cpu_fallback::Kernel<"nan_to_num_", sig::nan_to_num_>::call(self, nan, posinf, neginf);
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
    return cpu_fallback::Kernel<"bitwise_not", sig::bitwise_not>::call(self);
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
    return cpu_fallback::Kernel<"bitwise_not_", sig::bitwise_not_>::call(self);
}

#define TP_DEFINE_BITWISE(NAME, OP, SCALAR_OVERLOAD, SCALAR_SIG)                     \
    Tensor NAME##_tensor_kernel(const Tensor& self, const Tensor& other) {           \
        if (self.device().is_privateuse1() && other.device().is_privateuse1() &&     \
            self.dtype() == other.dtype() && !isFloatingType(self.dtype())) {        \
            if (auto code = dtype_code(self.dtype())) {                              \
                const int index = index_of(self.device());                           \
                auto shape = broadcast_shape(self.sizes().vec(), other.sizes().vec()); \
                Tensor result = empty_on(shape, self.dtype(), index);                \
                if (result.numel() > 0) {                                            \
                    Geo g = make_geo(self, other, result);                           \
                    DeviceGuard guard(index);                                        \
                    check_launch(tp_musa_bitwise(result.data_ptr(), self.data_ptr(), \
                                                 other.data_ptr(), *code, OP, g,     \
                                                 stream(index)),                     \
                                 #NAME ".Tensor");                                   \
                }                                                                    \
                return result;                                                       \
            }                                                                        \
        }                                                                            \
        return cpu_fallback::Kernel<#NAME ".Tensor", sig::NAME##__Tensor>::call(     \
            self, other);                                                            \
    }                                                                                \
    Tensor NAME##_scalar_kernel(const Tensor& self, const Scalar& other) {           \
        if (self.device().is_privateuse1() && !isFloatingType(self.dtype())) {       \
            if (auto code = dtype_code(self.dtype())) {                              \
                const int index = index_of(self.device());                           \
                const Tensor x = contiguous_on_device(self);                         \
                Tensor y = empty_on(x.sizes().vec(), x.dtype(), index);              \
                if (y.numel() > 0) {                                                 \
                    DeviceGuard guard(index);                                        \
                    check_launch(tp_musa_bitwise_scalar(y.data_ptr(), x.data_ptr(),  \
                                                        *code, OP, other.to<int64_t>(), \
                                                        y.numel(), stream(index)),   \
                                 #NAME "." SCALAR_OVERLOAD);                         \
                }                                                                    \
                return y;                                                            \
            }                                                                        \
        }                                                                            \
        return cpu_fallback::Kernel<#NAME "." SCALAR_OVERLOAD, sig::SCALAR_SIG>::call( \
            self, other);                                                            \
    }

TP_DEFINE_BITWISE(bitwise_and, 0, "Scalar", bitwise_and__Scalar)
TP_DEFINE_BITWISE(bitwise_or, 1, "Scalar", bitwise_or__Scalar)
TP_DEFINE_BITWISE(bitwise_xor, 2, "Scalar", bitwise_xor__Scalar)
TP_DEFINE_BITWISE(bitwise_left_shift, 3, "Tensor_Scalar", bitwise_left_shift__Tensor_Scalar)
TP_DEFINE_BITWISE(bitwise_right_shift, 4, "Tensor_Scalar", bitwise_right_shift__Tensor_Scalar)
#undef TP_DEFINE_BITWISE

Tensor lgamma_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_LGAMMA)) return *r;
    return cpu_fallback::Kernel<"lgamma", sig::lgamma>::call(self);
}
Tensor& lgamma__kernel(Tensor& self) {
    if (unary_native(self, self, UN_LGAMMA)) return self;
    return cpu_fallback::Kernel<"lgamma_", sig::lgamma_>::call(self);
}
Tensor sinc_kernel(const Tensor& self) {
    if (auto r = unary_native(self, std::nullopt, UN_SINC)) return *r;
    return cpu_fallback::Kernel<"sinc", sig::sinc>::call(self);
}
Tensor& sinc__kernel(Tensor& self) {
    if (unary_native(self, self, UN_SINC)) return self;
    return cpu_fallback::Kernel<"sinc_", sig::sinc_>::call(self);
}
Tensor logit_kernel(const Tensor& self, const std::optional<Scalar>& eps) {
    const double e = eps.has_value() ? eps->toDouble() : -1.0;
    if (auto r = unary_native(self, std::nullopt, UN_LOGIT, e)) return *r;
    return cpu_fallback::Kernel<"logit", sig::logit>::call(self, eps);
}
Tensor& logit__kernel(Tensor& self, const std::optional<Scalar>& eps) {
    const double e = eps.has_value() ? eps->toDouble() : -1.0;
    if (unary_native(self, self, UN_LOGIT, e)) return self;
    return cpu_fallback::Kernel<"logit_", sig::logit_>::call(self, eps);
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
    return cpu_fallback::Kernel<"logit_backward", sig::logit_backward>::call(grad_output, self,
                                                                             eps);
}

Tensor logaddexp_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = binary_native(self, other, 1.0, BIN_LOGADDEXP, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"logaddexp", sig::logaddexp>::call(self, other);
}
Tensor logaddexp2_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = binary_native(self, other, 1.0, BIN_LOGADDEXP2, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"logaddexp2", sig::logaddexp2>::call(self, other);
}
Tensor hypot_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = binary_native(self, other, 1.0, BIN_HYPOT, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"hypot", sig::hypot>::call(self, other);
}
Tensor& hypot__kernel(Tensor& self, const Tensor& other) {
    if (binary_native(self, other, 1.0, BIN_HYPOT, self)) return self;
    return cpu_fallback::Kernel<"hypot_", sig::hypot_>::call(self, other);
}
Tensor copysign_tensor_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = binary_native(self, other, 1.0, BIN_COPYSIGN, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"copysign.Tensor", sig::copysign__Tensor>::call(self, other);
}
Tensor copysign_scalar_kernel(const Tensor& self, const Scalar& other) {
    if (auto r = binary_scalar_native(self, other, BIN_COPYSIGN)) return *r;
    return cpu_fallback::Kernel<"copysign.Scalar", sig::copysign__Scalar>::call(self, other);
}
Tensor floor_divide_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = binary_native(self, other, 1.0, BIN_FLOOR_DIV, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"floor_divide", sig::floor_divide>::call(self, other);
}
Tensor floor_divide_scalar_kernel(const Tensor& self, const Scalar& other) {
    if (auto r = binary_scalar_native(self, other, BIN_FLOOR_DIV)) return *r;
    return cpu_fallback::Kernel<"floor_divide.Scalar", sig::floor_divide__Scalar>::call(self,
                                                                                         other);
}
Tensor& floor_divide__tensor_kernel(Tensor& self, const Tensor& other) {
    if (binary_native(self, other, 1.0, BIN_FLOOR_DIV, self)) return self;
    return cpu_fallback::Kernel<"floor_divide_.Tensor", sig::floor_divide___Tensor>::call(self,
                                                                                          other);
}
Tensor div_tensor_mode_kernel(const Tensor& self, const Tensor& other,
                              const std::optional<std::string>& rounding_mode) {
    if (!rounding_mode.has_value()) {
        if (auto r = binary_native(self, other, 1.0, BIN_DIV, std::nullopt)) return *r;
    } else if (*rounding_mode == "floor") {
        if (auto r = binary_native(self, other, 1.0, BIN_FLOOR_DIV, std::nullopt)) return *r;
    } else if (*rounding_mode == "trunc") {
        if (auto r = binary_native(self, other, 1.0, BIN_TRUNC_DIV, std::nullopt)) return *r;
    }
    return cpu_fallback::Kernel<"div.Tensor_mode", sig::div__Tensor_mode>::call(self, other,
                                                                                rounding_mode);
}
Tensor div_scalar_mode_kernel(const Tensor& self, const Scalar& other,
                              const std::optional<std::string>& rounding_mode) {
    if (!rounding_mode.has_value()) {
        if (isFloatingType(self.dtype())) {
            if (auto r = affine_native(self, 1.0 / other.toDouble(), 0.0, std::nullopt,
                                       self.dtype()))
                return *r;
        }
    } else if (*rounding_mode == "floor") {
        if (auto r = binary_scalar_native(self, other, BIN_FLOOR_DIV)) return *r;
    } else if (*rounding_mode == "trunc") {
        if (auto r = binary_scalar_native(self, other, BIN_TRUNC_DIV)) return *r;
    }
    return cpu_fallback::Kernel<"div.Scalar_mode", sig::div__Scalar_mode>::call(self, other,
                                                                                rounding_mode);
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
    return cpu_fallback::Kernel<"fused_swiglu", sig::fused_swiglu>::call(gate, up);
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
    return cpu_fallback::Kernel<"fused_swiglu_backward", fused_swiglu_backward_sig>::call(
        grad, gate, up);
}

Tensor fused_mul_add_kernel(const Tensor& self, const Tensor& other, const Tensor& addend) {
    if (auto r = ternary_native(addend, self, other, 1, 1.0, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"fused_mul_add", sig::fused_mul_add>::call(self, other, addend);
}

Tensor fused_mul_add_scalar_kernel(const Tensor& self, const Scalar& other, const Scalar& addend) {
    if (auto r = affine_native(self, other.toDouble(), addend.toDouble(), std::nullopt,
                               self.dtype()))
        return *r;
    return cpu_fallback::Kernel<"fused_mul_add.Scalar", sig::fused_mul_add__Scalar>::call(
        self, other, addend);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, MUSAElementwiseKernels) {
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
    m.impl("add.Tensor", static_cast<sig::add__Tensor*>(&add_kernel));
    m.impl("sub.Tensor", static_cast<sig::sub__Tensor*>(&sub_kernel));
    m.impl("mul.Tensor", static_cast<sig::mul__Tensor*>(&mul_kernel));
    m.impl("div.Tensor", static_cast<sig::div__Tensor*>(&div_kernel));
    m.impl("maximum", static_cast<sig::maximum*>(&maximum_kernel));
    m.impl("minimum", static_cast<sig::minimum*>(&minimum_kernel));
    m.impl("add_.Tensor", static_cast<sig::add___Tensor*>(&add__kernel));
    m.impl("sub_.Tensor", static_cast<sig::sub___Tensor*>(&sub__kernel));
    m.impl("mul_.Tensor", static_cast<sig::mul___Tensor*>(&mul__kernel));
    m.impl("div_.Tensor", static_cast<sig::div___Tensor*>(&div__kernel));
    m.impl("add.Scalar", static_cast<sig::add__Scalar*>(&add_scalar_kernel));
    m.impl("sub.Scalar", static_cast<sig::sub__Scalar*>(&sub_scalar_kernel));
    m.impl("rsub.Scalar", static_cast<sig::rsub__Scalar*>(&rsub_scalar_kernel));
    m.impl("mul.Scalar", static_cast<sig::mul__Scalar*>(&mul_scalar_kernel));
    m.impl("div.Scalar", static_cast<sig::div__Scalar*>(&div_scalar_kernel));
    m.impl("add_.Scalar", static_cast<sig::add___Scalar*>(&add__scalar_kernel));
    m.impl("mul_.Scalar", static_cast<sig::mul___Scalar*>(&mul__scalar_kernel));
    m.impl("div_.Scalar", static_cast<sig::div___Scalar*>(&div__scalar_kernel));
    m.impl("eq.Tensor", static_cast<sig::eq__Tensor*>(&eq_tensor_kernel));
    m.impl("eq.Scalar", static_cast<sig::eq__Scalar*>(&eq_scalar_kernel));
    m.impl("ne.Tensor", static_cast<sig::ne__Tensor*>(&ne_tensor_kernel));
    m.impl("ne.Scalar", static_cast<sig::ne__Scalar*>(&ne_scalar_kernel));
    m.impl("lt.Tensor", static_cast<sig::lt__Tensor*>(&lt_tensor_kernel));
    m.impl("lt.Scalar", static_cast<sig::lt__Scalar*>(&lt_scalar_kernel));
    m.impl("le.Tensor", static_cast<sig::le__Tensor*>(&le_tensor_kernel));
    m.impl("le.Scalar", static_cast<sig::le__Scalar*>(&le_scalar_kernel));
    m.impl("gt.Tensor", static_cast<sig::gt__Tensor*>(&gt_tensor_kernel));
    m.impl("gt.Scalar", static_cast<sig::gt__Scalar*>(&gt_scalar_kernel));
    m.impl("ge.Tensor", static_cast<sig::ge__Tensor*>(&ge_tensor_kernel));
    m.impl("ge.Scalar", static_cast<sig::ge__Scalar*>(&ge_scalar_kernel));
    m.impl("logical_and", static_cast<sig::logical_and*>(&logical_and_kernel));
    m.impl("logical_or", static_cast<sig::logical_or*>(&logical_or_kernel));
    m.impl("logical_xor", static_cast<sig::logical_xor*>(&logical_xor_kernel));
    m.impl("logical_not", static_cast<sig::logical_not*>(&logical_not_kernel));
    m.impl("where.self", static_cast<sig::where__self*>(&where_kernel));
    m.impl("where.ScalarSelf", static_cast<sig::where__ScalarSelf*>(&where_scalar_self_kernel));
    m.impl("where.ScalarOther",
           static_cast<sig::where__ScalarOther*>(&where_scalar_other_kernel));
    m.impl("where.Scalar", static_cast<sig::where__Scalar*>(&where_scalar_kernel));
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
    m.impl("sub_.Scalar", static_cast<sig::sub___Scalar*>(&sub__scalar_kernel));
    m.impl("rsub.Tensor", static_cast<sig::rsub__Tensor*>(&rsub_tensor_kernel));
    m.impl("atan2", static_cast<sig::atan2*>(&atan2_kernel));
    m.impl("atan2_", static_cast<sig::atan2_*>(&atan2__kernel));
    m.impl("fmod.Tensor", static_cast<sig::fmod__Tensor*>(&fmod_tensor_kernel));
    m.impl("fmod.Scalar", static_cast<sig::fmod__Scalar*>(&fmod_scalar_kernel));
    m.impl("remainder.Tensor", static_cast<sig::remainder__Tensor*>(&remainder_tensor_kernel));
    m.impl("remainder.Scalar", static_cast<sig::remainder__Scalar*>(&remainder_scalar_kernel));
    m.impl("lerp.Scalar", static_cast<sig::lerp__Scalar*>(&lerp_scalar_kernel));
    m.impl("lerp.Tensor", static_cast<sig::lerp__Tensor*>(&lerp_tensor_kernel));
    m.impl("lerp_.Scalar", static_cast<sig::lerp___Scalar*>(&lerp__scalar_kernel));
    m.impl("lerp_.Tensor", static_cast<sig::lerp___Tensor*>(&lerp__tensor_kernel));
    m.impl("addcmul", static_cast<sig::addcmul*>(&addcmul_kernel));
    m.impl("addcmul_", static_cast<sig::addcmul_*>(&addcmul__kernel));
    m.impl("addcdiv", static_cast<sig::addcdiv*>(&addcdiv_kernel));
    m.impl("addcdiv_", static_cast<sig::addcdiv_*>(&addcdiv__kernel));
    m.impl("isnan", static_cast<sig::isnan*>(&isnan_kernel));
    m.impl("isinf", static_cast<sig::isinf*>(&isinf_kernel));
    m.impl("isfinite", static_cast<sig::isfinite*>(&isfinite_kernel));
    m.impl("isposinf", static_cast<sig::isposinf*>(&isposinf_kernel));
    m.impl("isneginf", static_cast<sig::isneginf*>(&isneginf_kernel));
    m.impl("nan_to_num", static_cast<sig::nan_to_num*>(&nan_to_num_kernel));
    m.impl("nan_to_num_", static_cast<sig::nan_to_num_*>(&nan_to_num__kernel));
    m.impl("bitwise_not", static_cast<sig::bitwise_not*>(&bitwise_not_kernel));
    m.impl("bitwise_not_", static_cast<sig::bitwise_not_*>(&bitwise_not__kernel));
    m.impl("bitwise_and.Tensor", static_cast<sig::bitwise_and__Tensor*>(&bitwise_and_tensor_kernel));
    m.impl("bitwise_and.Scalar", static_cast<sig::bitwise_and__Scalar*>(&bitwise_and_scalar_kernel));
    m.impl("bitwise_or.Tensor", static_cast<sig::bitwise_or__Tensor*>(&bitwise_or_tensor_kernel));
    m.impl("bitwise_or.Scalar", static_cast<sig::bitwise_or__Scalar*>(&bitwise_or_scalar_kernel));
    m.impl("bitwise_xor.Tensor", static_cast<sig::bitwise_xor__Tensor*>(&bitwise_xor_tensor_kernel));
    m.impl("bitwise_xor.Scalar", static_cast<sig::bitwise_xor__Scalar*>(&bitwise_xor_scalar_kernel));
    m.impl("bitwise_left_shift.Tensor",
           static_cast<sig::bitwise_left_shift__Tensor*>(&bitwise_left_shift_tensor_kernel));
    m.impl("bitwise_left_shift.Tensor_Scalar",
           static_cast<sig::bitwise_left_shift__Tensor_Scalar*>(&bitwise_left_shift_scalar_kernel));
    m.impl("bitwise_right_shift.Tensor",
           static_cast<sig::bitwise_right_shift__Tensor*>(&bitwise_right_shift_tensor_kernel));
    m.impl("bitwise_right_shift.Tensor_Scalar",
           static_cast<sig::bitwise_right_shift__Tensor_Scalar*>(&bitwise_right_shift_scalar_kernel));
    m.impl("lgamma", static_cast<sig::lgamma*>(&lgamma_kernel));
    m.impl("lgamma_", static_cast<sig::lgamma_*>(&lgamma__kernel));
    m.impl("sinc", static_cast<sig::sinc*>(&sinc_kernel));
    m.impl("sinc_", static_cast<sig::sinc_*>(&sinc__kernel));
    m.impl("logit", static_cast<sig::logit*>(&logit_kernel));
    m.impl("logit_", static_cast<sig::logit_*>(&logit__kernel));
    m.impl("logit_backward", static_cast<sig::logit_backward*>(&logit_backward_kernel));
    m.impl("logaddexp", static_cast<sig::logaddexp*>(&logaddexp_kernel));
    m.impl("logaddexp2", static_cast<sig::logaddexp2*>(&logaddexp2_kernel));
    m.impl("hypot", static_cast<sig::hypot*>(&hypot_kernel));
    m.impl("hypot_", static_cast<sig::hypot_*>(&hypot__kernel));
    m.impl("copysign.Tensor", static_cast<sig::copysign__Tensor*>(&copysign_tensor_kernel));
    m.impl("copysign.Scalar", static_cast<sig::copysign__Scalar*>(&copysign_scalar_kernel));
    m.impl("floor_divide", static_cast<sig::floor_divide*>(&floor_divide_kernel));
    m.impl("floor_divide.Scalar", static_cast<sig::floor_divide__Scalar*>(&floor_divide_scalar_kernel));
    m.impl("floor_divide_.Tensor",
           static_cast<sig::floor_divide___Tensor*>(&floor_divide__tensor_kernel));
    m.impl("div.Tensor_mode", static_cast<sig::div__Tensor_mode*>(&div_tensor_mode_kernel));
    m.impl("div.Scalar_mode", static_cast<sig::div__Scalar_mode*>(&div_scalar_mode_kernel));
    m.impl("fused_swiglu", static_cast<sig::fused_swiglu*>(&fused_swiglu_kernel));
    m.impl("fused_swiglu_backward",
           static_cast<std::tuple<Tensor, Tensor>(*)(const Tensor&, const Tensor&, const Tensor&)>(
               &fused_swiglu_backward_kernel));
    m.impl("fused_mul_add", static_cast<sig::fused_mul_add*>(&fused_mul_add_kernel));
    m.impl("fused_mul_add.Scalar",
           static_cast<sig::fused_mul_add__Scalar*>(&fused_mul_add_scalar_kernel));
}

} // namespace musa
} // namespace tensorplay