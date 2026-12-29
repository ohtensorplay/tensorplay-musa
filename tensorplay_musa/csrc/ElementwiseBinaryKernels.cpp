// Elementwise binary arithmetic, scalar-affine dispatch, comparisons, logical,
// ternary, where, and bitwise ops on MUSA.

#include <cmath>
#include <optional>
#include <string>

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
using detail::affine_native;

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

bool same_sizes(IntArrayRef a, IntArrayRef b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

std::optional<Tensor> binary_native(const Tensor& a, const Tensor& b, double alpha, int op,
                                    const std::optional<Tensor>& out) {
    const bool a_m = a.device().is_privateuse1();
    const bool b_m = b.device().is_privateuse1();
    if (!(a_m || is_host_scalar(a)) || !(b_m || is_host_scalar(b))) return std::nullopt;
    if (!a_m && !b_m) return std::nullopt;

    // Fast paths for contiguous same-device same-dtype operands with alpha == 1.0:
    // avoids broadcast_shape / make_geo heap allocations and dispatches directly to
    // 128-bit vectorized kernels.
    if (a_m && b_m && a.dtype() == b.dtype() && a.is_contiguous() && b.is_contiguous() &&
        !((op == BIN_ADD || op == BIN_SUB) && alpha != 1.0) &&
        !(op == BIN_DIV && !isFloatingType(a.dtype()))) {
        const int index = index_of(a.device());
        if (index_of(b.device()) == index) {
            const auto code = dtype_code(a.dtype());
            if (code) {
                const auto asz = a.sizes();
                const auto bsz = b.sizes();
                // 1) Exact same shape -> 128-bit contiguous kernel.
                if (same_sizes(asz, bsz)) {
                    Tensor result;
                    if (out && out->defined()) {
                        if (out->dtype() == a.dtype() && out->is_contiguous() &&
                            same_sizes(out->sizes(), asz) && out->device().is_privateuse1() &&
                            index_of(out->device()) == index) {
                            result = *out;
                        }
                    } else {
                        result = empty_on(asz.vec(), a.dtype(), index);
                    }
                    if (result.defined()) {
                        const int64_t n = result.numel();
                        if (n > 0) {
                            DeviceGuard guard(index);
                            check_launch(tp_musa_binary_contig(result.data_ptr(), a.data_ptr(),
                                                               b.data_ptr(), *code, op, n,
                                                               stream(index)),
                                         "binary_contig");
                        }
                        return result;
                    }
                }
                // 2) Trailing-dim row broadcast: a=[..., cols], b=[cols] (or [1,...,cols]).
                if (asz.size() >= 2 && bsz.size() >= 1 && bsz.size() <= asz.size() &&
                    bsz[bsz.size() - 1] == asz[asz.size() - 1] &&
                    b.numel() == asz[asz.size() - 1] && asz[asz.size() - 1] > 0) {
                    Tensor result;
                    if (out && out->defined()) {
                        if (out->dtype() == a.dtype() && out->is_contiguous() &&
                            same_sizes(out->sizes(), asz) && out->device().is_privateuse1() &&
                            index_of(out->device()) == index) {
                            result = *out;
                        }
                    } else {
                        result = empty_on(asz.vec(), a.dtype(), index);
                    }
                    if (result.defined()) {
                        const int64_t cols = asz[asz.size() - 1];
                        const int64_t rows = result.numel() / cols;
                        if (rows > 0 && cols > 0) {
                            DeviceGuard guard(index);
                            check_launch(tp_musa_binary_row_broadcast(
                                             result.data_ptr(), a.data_ptr(), b.data_ptr(), *code,
                                             op, rows, cols, stream(index)),
                                         "binary_row_broadcast");
                        }
                        return result;
                    }
                }
                // 3) Inner-dim broadcast: a=[..., cols], b=[..., 1] (same leading dims).
                if (asz.size() >= 2 && bsz.size() == asz.size() &&
                    bsz[bsz.size() - 1] == 1 && asz[asz.size() - 1] > 1) {
                    bool lead_match = true;
                    for (size_t d = 0; d + 1 < asz.size(); ++d) {
                        if (asz[d] != bsz[d]) {
                            lead_match = false;
                            break;
                        }
                    }
                    if (lead_match) {
                        Tensor result;
                        if (out && out->defined()) {
                            if (out->dtype() == a.dtype() && out->is_contiguous() &&
                                same_sizes(out->sizes(), asz) && out->device().is_privateuse1() &&
                                index_of(out->device()) == index) {
                                result = *out;
                            }
                        } else {
                            result = empty_on(asz.vec(), a.dtype(), index);
                        }
                        if (result.defined()) {
                            const int64_t cols = asz[asz.size() - 1];
                            const int64_t rows = result.numel() / cols;
                            if (rows > 0 && cols > 0) {
                                DeviceGuard guard(index);
                                check_launch(tp_musa_binary_col_broadcast(
                                                 result.data_ptr(), a.data_ptr(), b.data_ptr(),
                                                 *code, op, rows, cols, stream(index)),
                                             "binary_col_broadcast");
                            }
                            return result;
                        }
                    }
                }
            }
        }
    }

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

Tensor add_kernel(const Tensor& self, const Tensor& other, const Scalar& alpha) {
    if (auto r = binary_native(self, other, alpha.toDouble(), BIN_ADD, std::nullopt)) return *r;
    return audited_host_fallback<"add.Tensor", sig::add__Tensor>(self, other, alpha);
}

Tensor sub_kernel(const Tensor& self, const Tensor& other, const Scalar& alpha) {
    if (auto r = binary_native(self, other, alpha.toDouble(), BIN_SUB, std::nullopt)) return *r;
    return audited_host_fallback<"sub.Tensor", sig::sub__Tensor>(self, other, alpha);
}

Tensor mul_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = binary_native(self, other, 1.0, BIN_MUL, std::nullopt)) return *r;
    return audited_host_fallback<"mul.Tensor", sig::mul__Tensor>(self, other);
}

Tensor div_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = binary_native(self, other, 1.0, BIN_DIV, std::nullopt)) return *r;
    return audited_host_fallback<"div.Tensor", sig::div__Tensor>(self, other);
}

Tensor maximum_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = binary_native(self, other, 1.0, BIN_MAX, std::nullopt)) return *r;
    return audited_host_fallback<"maximum", sig::maximum>(self, other);
}

Tensor minimum_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = binary_native(self, other, 1.0, BIN_MIN, std::nullopt)) return *r;
    return audited_host_fallback<"minimum", sig::minimum>(self, other);
}

Tensor& add__kernel(Tensor& self, const Tensor& other, const Scalar& alpha) {
    if (binary_native(self, other, alpha.toDouble(), BIN_ADD, self)) return self;
    return audited_host_fallback<"add_.Tensor", sig::add___Tensor>(self, other, alpha);
}

Tensor& sub__kernel(Tensor& self, const Tensor& other, const Scalar& alpha) {
    if (binary_native(self, other, alpha.toDouble(), BIN_SUB, self)) return self;
    return audited_host_fallback<"sub_.Tensor", sig::sub___Tensor>(self, other, alpha);
}

Tensor& mul__kernel(Tensor& self, const Tensor& other) {
    if (binary_native(self, other, 1.0, BIN_MUL, self)) return self;
    return audited_host_fallback<"mul_.Tensor", sig::mul___Tensor>(self, other);
}

Tensor& div__kernel(Tensor& self, const Tensor& other) {
    if (binary_native(self, other, 1.0, BIN_DIV, self)) return self;
    return audited_host_fallback<"div_.Tensor", sig::div___Tensor>(self, other);
}

Tensor add_scalar_kernel(const Tensor& self, const Scalar& other, const Scalar& alpha) {
    if (auto r = affine_native(self, 1.0, alpha.toDouble() * other.toDouble(), std::nullopt,
                               self.dtype()))
        return *r;
    return audited_host_fallback<"add.Scalar", sig::add__Scalar>(self, other, alpha);
}

Tensor sub_scalar_kernel(const Tensor& self, const Scalar& other, const Scalar& alpha) {
    if (auto r = affine_native(self, 1.0, -alpha.toDouble() * other.toDouble(), std::nullopt,
                               self.dtype()))
        return *r;
    return audited_host_fallback<"sub.Scalar", sig::sub__Scalar>(self, other, alpha);
}

Tensor rsub_scalar_kernel(const Tensor& self, const Scalar& other, const Scalar& alpha) {
    if (auto r = affine_native(self, -alpha.toDouble(), other.toDouble(), std::nullopt,
                               self.dtype()))
        return *r;
    return audited_host_fallback<"rsub.Scalar", sig::rsub__Scalar>(self, other, alpha);
}

Tensor mul_scalar_kernel(const Tensor& self, const Scalar& other) {
    if (auto r = affine_native(self, other.toDouble(), 0.0, std::nullopt, self.dtype()))
        return *r;
    return audited_host_fallback<"mul.Scalar", sig::mul__Scalar>(self, other);
}

Tensor div_scalar_kernel(const Tensor& self, const Scalar& other) {
    const DType dtype =
        isFloatingType(self.dtype()) ? self.dtype() : DType::Float32;
    if (auto r = affine_native(self, 1.0 / other.toDouble(), 0.0, std::nullopt, dtype))
        return *r;
    return audited_host_fallback<"div.Scalar", sig::div__Scalar>(self, other);
}

Tensor& add__scalar_kernel(Tensor& self, const Scalar& other, const Scalar& alpha) {
    if (affine_native(self, 1.0, alpha.toDouble() * other.toDouble(), self, self.dtype()))
        return self;
    return audited_host_fallback<"add_.Scalar", sig::add___Scalar>(self, other, alpha);
}

Tensor& mul__scalar_kernel(Tensor& self, const Scalar& other) {
    if (affine_native(self, other.toDouble(), 0.0, self, self.dtype())) return self;
    return audited_host_fallback<"mul_.Scalar", sig::mul___Scalar>(self, other);
}

Tensor& div__scalar_kernel(Tensor& self, const Scalar& other) {
    if (affine_native(self, 1.0 / other.toDouble(), 0.0, self, self.dtype())) return self;
    return audited_host_fallback<"div_.Scalar", sig::div___Scalar>(self, other);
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
        return audited_host_fallback<#NAME, sig::NAME>(self, other);            \
    }

TP_DEFINE_LOGICAL(logical_and, LOG_AND)
TP_DEFINE_LOGICAL(logical_or, LOG_OR)
TP_DEFINE_LOGICAL(logical_xor, LOG_XOR)
#undef TP_DEFINE_LOGICAL

// ``logical_not`` is the comparison of the operand against zero, which gives
// the boolean result the operator reports.
Tensor logical_not_kernel(const Tensor& self) {
    if (auto r = compare_scalar_native(self, Scalar(int64_t(0)), CMP_EQ)) return *r;
    return audited_host_fallback<"logical_not", sig::logical_not>(self);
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
    return audited_host_fallback<"where.self", sig::where__self>(condition, self, other);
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
    return audited_host_fallback<"where.ScalarSelf", sig::where__ScalarSelf>(condition, self,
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
    return audited_host_fallback<"where.ScalarOther", sig::where__ScalarOther>(condition,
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
    return audited_host_fallback<"where.Scalar", sig::where__Scalar>(condition, self, other);
}

#define TP_DEFINE_COMPARE(NAME, OPCODE)                                              \
    Tensor NAME##_tensor_kernel(const Tensor& self, const Tensor& other) {           \
        if (auto r = compare_native(self, other, OPCODE)) return *r;                 \
        return audited_host_fallback<#NAME ".Tensor", sig::NAME##__Tensor>(     \
            self, other);                                                            \
    }                                                                                \
    Tensor NAME##_scalar_kernel(const Tensor& self, const Scalar& other) {           \
        if (auto r = compare_scalar_native(self, other, OPCODE)) return *r;          \
        return audited_host_fallback<#NAME ".Scalar", sig::NAME##__Scalar>(     \
            self, other);                                                            \
    }

TP_DEFINE_COMPARE(eq, CMP_EQ)
TP_DEFINE_COMPARE(ne, CMP_NE)
TP_DEFINE_COMPARE(lt, CMP_LT)
TP_DEFINE_COMPARE(le, CMP_LE)
TP_DEFINE_COMPARE(gt, CMP_GT)
TP_DEFINE_COMPARE(ge, CMP_GE)
#undef TP_DEFINE_COMPARE

Tensor& sub__scalar_kernel(Tensor& self, const Scalar& other, const Scalar& alpha) {
    if (affine_native(self, 1.0, -alpha.toDouble() * other.toDouble(), self, self.dtype()))
        return self;
    return audited_host_fallback<"sub_.Scalar", sig::sub___Scalar>(self, other, alpha);
}

Tensor rsub_tensor_kernel(const Tensor& self, const Tensor& other, const Scalar& alpha) {
    if (auto r = binary_native(other, self, alpha.toDouble(), BIN_SUB, std::nullopt)) return *r;
    return audited_host_fallback<"rsub.Tensor", sig::rsub__Tensor>(self, other, alpha);
}

Tensor atan2_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = binary_native(self, other, 1.0, BIN_ATAN2, std::nullopt)) return *r;
    return audited_host_fallback<"atan2", sig::atan2>(self, other);
}

Tensor& atan2__kernel(Tensor& self, const Tensor& other) {
    if (binary_native(self, other, 1.0, BIN_ATAN2, self)) return self;
    return audited_host_fallback<"atan2_", sig::atan2_>(self, other);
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
    return audited_host_fallback<"fmod.Tensor", sig::fmod__Tensor>(self, other);
}

Tensor fmod_scalar_kernel(const Tensor& self, const Scalar& other) {
    if (auto r = binary_scalar_native(self, other, BIN_FMOD)) return *r;
    return audited_host_fallback<"fmod.Scalar", sig::fmod__Scalar>(self, other);
}

Tensor remainder_tensor_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = binary_native(self, other, 1.0, BIN_REMAINDER, std::nullopt)) return *r;
    return audited_host_fallback<"remainder.Tensor", sig::remainder__Tensor>(self, other);
}

Tensor remainder_scalar_kernel(const Tensor& self, const Scalar& other) {
    if (auto r = binary_scalar_native(self, other, BIN_REMAINDER)) return *r;
    return audited_host_fallback<"remainder.Scalar", sig::remainder__Scalar>(self, other);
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
    return audited_host_fallback<"lerp.Scalar", sig::lerp__Scalar>(self, end, weight);
}

Tensor lerp_tensor_kernel(const Tensor& self, const Tensor& end, const Tensor& weight) {
    if (auto r = ternary_native(self, end, weight, 3, 0.0, std::nullopt)) return *r;
    return audited_host_fallback<"lerp.Tensor", sig::lerp__Tensor>(self, end, weight);
}

Tensor& lerp__scalar_kernel(Tensor& self, const Tensor& end, const Scalar& weight) {
    if (ternary_native(self, end, end, 0, weight.toDouble(), self)) return self;
    return audited_host_fallback<"lerp_.Scalar", sig::lerp___Scalar>(self, end, weight);
}

Tensor& lerp__tensor_kernel(Tensor& self, const Tensor& end, const Tensor& weight) {
    if (ternary_native(self, end, weight, 3, 0.0, self)) return self;
    return audited_host_fallback<"lerp_.Tensor", sig::lerp___Tensor>(self, end, weight);
}

Tensor addcmul_kernel(const Tensor& self, const Tensor& t1, const Tensor& t2, const Scalar& value) {
    if (auto r = ternary_native(self, t1, t2, 1, value.toDouble(), std::nullopt)) return *r;
    return audited_host_fallback<"addcmul", sig::addcmul>(self, t1, t2, value);
}

Tensor& addcmul__kernel(Tensor& self, const Tensor& t1, const Tensor& t2, const Scalar& value) {
    if (ternary_native(self, t1, t2, 1, value.toDouble(), self)) return self;
    return audited_host_fallback<"addcmul_", sig::addcmul_>(self, t1, t2, value);
}

Tensor addcdiv_kernel(const Tensor& self, const Tensor& t1, const Tensor& t2, const Scalar& value) {
    if (auto r = ternary_native(self, t1, t2, 2, value.toDouble(), std::nullopt)) return *r;
    return audited_host_fallback<"addcdiv", sig::addcdiv>(self, t1, t2, value);
}

Tensor& addcdiv__kernel(Tensor& self, const Tensor& t1, const Tensor& t2, const Scalar& value) {
    if (ternary_native(self, t1, t2, 2, value.toDouble(), self)) return self;
    return audited_host_fallback<"addcdiv_", sig::addcdiv_>(self, t1, t2, value);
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
        return audited_host_fallback<#NAME ".Tensor", sig::NAME##__Tensor>(     \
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
        return audited_host_fallback<#NAME "." SCALAR_OVERLOAD, sig::SCALAR_SIG>( \
            self, other);                                                            \
    }

TP_DEFINE_BITWISE(bitwise_and, 0, "Scalar", bitwise_and__Scalar)
TP_DEFINE_BITWISE(bitwise_or, 1, "Scalar", bitwise_or__Scalar)
TP_DEFINE_BITWISE(bitwise_xor, 2, "Scalar", bitwise_xor__Scalar)
TP_DEFINE_BITWISE(bitwise_left_shift, 3, "Tensor_Scalar", bitwise_left_shift__Tensor_Scalar)
TP_DEFINE_BITWISE(bitwise_right_shift, 4, "Tensor_Scalar", bitwise_right_shift__Tensor_Scalar)
#undef TP_DEFINE_BITWISE

Tensor logaddexp_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = binary_native(self, other, 1.0, BIN_LOGADDEXP, std::nullopt)) return *r;
    return audited_host_fallback<"logaddexp", sig::logaddexp>(self, other);
}
Tensor logaddexp2_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = binary_native(self, other, 1.0, BIN_LOGADDEXP2, std::nullopt)) return *r;
    return audited_host_fallback<"logaddexp2", sig::logaddexp2>(self, other);
}
Tensor hypot_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = binary_native(self, other, 1.0, BIN_HYPOT, std::nullopt)) return *r;
    return audited_host_fallback<"hypot", sig::hypot>(self, other);
}
Tensor& hypot__kernel(Tensor& self, const Tensor& other) {
    if (binary_native(self, other, 1.0, BIN_HYPOT, self)) return self;
    return audited_host_fallback<"hypot_", sig::hypot_>(self, other);
}
Tensor copysign_tensor_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = binary_native(self, other, 1.0, BIN_COPYSIGN, std::nullopt)) return *r;
    return audited_host_fallback<"copysign.Tensor", sig::copysign__Tensor>(self, other);
}
Tensor copysign_scalar_kernel(const Tensor& self, const Scalar& other) {
    if (auto r = binary_scalar_native(self, other, BIN_COPYSIGN)) return *r;
    return audited_host_fallback<"copysign.Scalar", sig::copysign__Scalar>(self, other);
}
Tensor floor_divide_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = binary_native(self, other, 1.0, BIN_FLOOR_DIV, std::nullopt)) return *r;
    return audited_host_fallback<"floor_divide", sig::floor_divide>(self, other);
}
Tensor floor_divide_scalar_kernel(const Tensor& self, const Scalar& other) {
    if (auto r = binary_scalar_native(self, other, BIN_FLOOR_DIV)) return *r;
    return audited_host_fallback<"floor_divide.Scalar", sig::floor_divide__Scalar>(self,
                                                                                         other);
}
Tensor& floor_divide__tensor_kernel(Tensor& self, const Tensor& other) {
    if (binary_native(self, other, 1.0, BIN_FLOOR_DIV, self)) return self;
    return audited_host_fallback<"floor_divide_.Tensor", sig::floor_divide___Tensor>(self,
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
    return audited_host_fallback<"div.Tensor_mode", sig::div__Tensor_mode>(self, other,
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
    return audited_host_fallback<"div.Scalar_mode", sig::div__Scalar_mode>(self, other,
                                                                                rounding_mode);
}

Tensor fused_mul_add_kernel(const Tensor& self, const Tensor& other, const Tensor& addend) {
    if (auto r = ternary_native(addend, self, other, 1, 1.0, std::nullopt)) return *r;
    return audited_host_fallback<"fused_mul_add", sig::fused_mul_add>(self, other, addend);
}


} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, MUSAElementwiseBinaryKernels) {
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
    m.impl("fused_mul_add", static_cast<sig::fused_mul_add*>(&fused_mul_add_kernel));
}

} // namespace musa
} // namespace tensorplay
