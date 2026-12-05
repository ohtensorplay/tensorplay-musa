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
};

enum BinaryOp : int {
    BIN_ADD = 0,
    BIN_SUB,
    BIN_MUL,
    BIN_DIV,
    BIN_MAX,
    BIN_MIN,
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
    // Float64 math runs at host precision until a double kernel exists.
    if (self.dtype() == DType::Float64) return std::nullopt;
    const int index = index_of(self.device());
    const auto code = dtype_code(self.dtype());
    if (!code) return std::nullopt;
    if (!isFloatingType(self.dtype()) && !int_unary(op)) return std::nullopt;

    const Tensor x = contiguous_on_device(self);
    const bool write_out = out && out->defined() && out->is_contiguous() &&
                           out->dtype() == x.dtype() && out->sizes().vec() == x.sizes().vec() &&
                           out->device().is_privateuse1() && index_of(out->device()) == index;
    Tensor y = write_out ? *out : empty_on(x.sizes().vec(), x.dtype(), index);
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
    const auto code = dtype_code(dtype);
    if (!code) return std::nullopt;
    // Float64 math runs at host precision until a double kernel exists.
    if (dtype == DType::Float64) return std::nullopt;
    // True division on integers promotes on the host; only floating types
    // divide on the device.
    if (op == BIN_DIV && !isFloatingType(dtype)) return std::nullopt;

    std::vector<int64_t> shape = broadcast_shape(a.sizes().vec(), b.sizes().vec());
    if (out && out->defined()) {
        if (out->dtype() != dtype || out->sizes().vec() != shape ||
            !out->device().is_privateuse1())
            return std::nullopt;
    }
    Tensor result = out && out->defined() ? *out : empty_on(shape, dtype, index);

    Tensor left = a_m ? to_dtype(contiguous_on_device(a), dtype)
                      : empty_on({1}, dtype, index);
    Tensor right = b_m ? to_dtype(contiguous_on_device(b), dtype)
                       : empty_on({1}, dtype, index);
    if (!a_m) left.fill_(a.item());
    if (!b_m) right.fill_(b.item());

    // `alpha` scales the first operand for add and sub.
    if ((op == BIN_ADD || op == BIN_SUB) && alpha != 1.0) {
        const Tensor scaled = empty_on(left.sizes().vec(), dtype, index);
        DeviceGuard guard(index);
        check_launch(tp_musa_affine(scaled.data_ptr(), left.data_ptr(), *code, alpha, 0.0,
                                    scaled.numel(), stream(index)),
                     "affine");
        left = scaled;
    }
    if (result.numel() == 0) return result;

    Tensor dense = result.is_contiguous() ? result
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
    const Tensor x = to_dtype(contiguous_on_device(self), dtype);
    const bool write_out = out && out->defined() && out->is_contiguous() &&
                           out->dtype() == dtype &&
                           out->sizes().vec() == x.sizes().vec() &&
                           out->device().is_privateuse1();
    Tensor y = write_out ? *out : empty_on(x.sizes().vec(), dtype, index);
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
    // The device kernel evaluates the tanh approximation; the exact erf form
    // stays on the host until an erf kernel exists.
    if (approximate == "tanh") {
        if (auto r = unary_native(self, std::nullopt, UN_GELU)) return *r;
    }
    return cpu_fallback::Kernel<"gelu", sig::gelu>::call(self, approximate);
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

Tensor elu_kernel(const Tensor& self, const Scalar& alpha, const Scalar& scale,
                  const Scalar& input_scale) {
    // The device kernel covers the common alpha/scale/input_scale = 1 form;
    // the general affine form stays on the host.
    if (alpha.toDouble() == 1.0 && scale.toDouble() == 1.0 && input_scale.toDouble() == 1.0) {
        if (auto r = unary_native(self, std::nullopt, UN_ELU, alpha.toDouble())) return *r;
    }
    return cpu_fallback::Kernel<"elu", sig::elu>::call(self, alpha, scale, input_scale);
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
    // Float64 comparisons stay on the host with the rest of double math.
    if (dtype == DType::Float64) return std::nullopt;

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
    if (self.dtype() == DType::Float64) return std::nullopt;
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
}

} // namespace musa
} // namespace tensorplay