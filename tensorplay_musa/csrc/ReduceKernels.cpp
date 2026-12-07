// Reductions (sum, mean, prod, amax, amin, any, all) for both floating-point
// and exact int64 integer/bool dtypes, plus arbitrary-dim softmax/log_softmax
// and fused softmax backward kernels on MUSA.

#include <algorithm>
#include <optional>
#include <vector>

#include "CpuFallback.h"
#include "Dispatcher.h"
#include "MusaKernels.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace musa {

namespace {

namespace sig = kernel_signatures;

enum ReduceOp : int {
    RED_SUM = 0,
    RED_MEAN = 1,
    RED_MAX = 2,
    RED_MIN = 3,
    RED_PROD = 4,
    RED_ANY = 5,
    RED_ALL = 6,
};

bool is_int_or_bool(DType dt) {
    return dt == DType::Bool || dt == DType::Int8 || dt == DType::UInt8 || dt == DType::Int16 ||
           dt == DType::Int32 || dt == DType::Int64;
}

DType sum_prod_dtype(const Tensor& self, DType requested) {
    if (requested != DType::Undefined) return requested;
    if (is_int_or_bool(self.dtype())) return DType::Int64;
    return self.dtype();
}

DType mean_dtype(const Tensor& self, DType requested) {
    if (requested != DType::Undefined) return requested;
    return isFloatingType(self.dtype()) ? self.dtype() : DType::Float32;
}

Tensor view_with_shape(const Tensor& t, const std::vector<int64_t>& shape) {
    const auto& impl = t.unsafeGetTensorImpl();
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] =
            strides[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
    }
    return Tensor(impl->storage(), shape, strides, t.dtype(), impl->storage_offset());
}

// Generic multi-axis reduction for both floating-point and integer/bool dtypes.
std::optional<Tensor> reduce_dims(const Tensor& self, std::vector<int64_t> dims, bool keepdim,
                                  int op, DType out_dtype) {
    if (!self.device().is_privateuse1()) return std::nullopt;
    const int index = index_of(self.device());
    const bool logical_op = (op == RED_ANY || op == RED_ALL);
    const bool use_int_path = logical_op || is_int_or_bool(out_dtype);

    if (use_int_path) {
        if (!dtype_code(self.dtype()) || !dtype_code(out_dtype)) return std::nullopt;
        if (!logical_op && !is_int_or_bool(self.dtype())) return std::nullopt;
    } else {
        if (!native_float(out_dtype, index) || !dtype_code(out_dtype)) return std::nullopt;
        if (!native_float(self.dtype(), index) && !is_int_or_bool(self.dtype())) {
            return std::nullopt;
        }
    }

    const int64_t nd = self.dim();
    Tensor x = use_int_path ? contiguous_on_device(self)
                            : contiguous_on_device(to_dtype(self, out_dtype));
    const auto src_code = dtype_code(x.dtype());
    const auto dst_code = dtype_code(out_dtype);
    if (!src_code || !dst_code) return std::nullopt;
    const int64_t n = x.numel();

    std::vector<int64_t> sizes = x.sizes().vec();
    if (nd == 0) sizes = {1};
    const int64_t dims_count = static_cast<int64_t>(sizes.size());

    std::vector<bool> reduced(static_cast<size_t>(dims_count), false);
    if (dims.empty()) {
        for (int64_t i = 0; i < dims_count; ++i) reduced[static_cast<size_t>(i)] = true;
    } else {
        for (int64_t d : dims) {
            const int64_t ax = d < 0 ? d + dims_count : d;
            if (ax < 0 || ax >= dims_count) return std::nullopt;
            reduced[static_cast<size_t>(ax)] = true;
        }
    }

    std::vector<int64_t> keep_shape;
    std::vector<int64_t> final_shape;
    for (int64_t i = 0; i < dims_count; ++i) {
        const int64_t size = sizes[static_cast<size_t>(i)];
        if (reduced[static_cast<size_t>(i)]) {
            keep_shape.push_back(1);
            if (keepdim && nd > 0) final_shape.push_back(1);
        } else {
            keep_shape.push_back(size);
            final_shape.push_back(size);
        }
    }

    Tensor out = empty_on(keep_shape, out_dtype, index);
    if (n == 0) {
        if (op == RED_SUM || op == RED_ANY) {
            out.zero_();
        } else if (op == RED_PROD || op == RED_ALL) {
            out.fill_(Scalar(int64_t(1)));
        } else {
            return std::nullopt;
        }
        return keepdim && nd > 0 ? out : view_with_shape(out, final_shape);
    }

    int64_t first = -1, last = -1;
    for (int64_t i = 0; i < dims_count; ++i) {
        if (!reduced[static_cast<size_t>(i)]) continue;
        if (first < 0) first = i;
        last = i;
    }
    bool contiguous_axes = true;
    for (int64_t i = first; i <= last; ++i) {
        if (!reduced[static_cast<size_t>(i)]) contiguous_axes = false;
    }

    if (!contiguous_axes) {
        std::vector<int64_t> perm;
        std::vector<int64_t> inv(static_cast<size_t>(dims_count));
        for (int64_t i = 0; i < dims_count; ++i) {
            if (!reduced[static_cast<size_t>(i)]) perm.push_back(i);
        }
        for (int64_t i = 0; i < dims_count; ++i) {
            if (reduced[static_cast<size_t>(i)]) perm.push_back(i);
        }
        for (int64_t i = 0; i < dims_count; ++i) {
            inv[static_cast<size_t>(perm[static_cast<size_t>(i)])] = i;
        }
        const Tensor packed = contiguous_on_device(x.permute(perm));
        int64_t outer = 1, count = 1;
        for (int64_t i = 0; i < dims_count; ++i) {
            if (reduced[static_cast<size_t>(i)]) count *= sizes[static_cast<size_t>(i)];
            else outer *= sizes[static_cast<size_t>(i)];
        }
        Tensor part = empty_on({outer, 1}, out_dtype, index);
        DeviceGuard guard(index);
        if (use_int_path) {
            check_launch(tp_musa_reduce_dim_int(packed.data_ptr(), part.data_ptr(), *src_code,
                                                *dst_code, outer, count, 1, op, stream(index)),
                         "reduce_dim_int");
        } else {
            check_launch(tp_musa_reduce_dim(packed.data_ptr(), part.data_ptr(), *dst_code,
                                            *dst_code, outer, count, 1, op, stream(index)),
                         "reduce_dim");
        }
        std::vector<int64_t> packed_keep;
        for (int64_t i : perm) {
            packed_keep.push_back(reduced[static_cast<size_t>(i)] ? 1
                                                                  : sizes[static_cast<size_t>(i)]);
        }
        const Tensor restored = contiguous_on_device(part.reshape(packed_keep).permute(inv));
        return keepdim ? restored : restored.reshape(final_shape);
    }

    DeviceGuard guard(index);
    if (first == 0 && last == dims_count - 1) {
        const int64_t blocks = 1024;
        if (use_int_path) {
            Tensor partials = empty_on({blocks}, DType::Int64, index);
            check_launch(tp_musa_reduce_all_int(x.data_ptr(), out.data_ptr(), partials.data_ptr(),
                                                *src_code, *dst_code, n, op, stream(index)),
                         "reduce_all_int");
        } else {
            Tensor partials = empty_on({blocks}, DType::Float32, index);
            check_launch(tp_musa_reduce_all(x.data_ptr(), out.data_ptr(), partials.data_ptr(),
                                            *dst_code, *dst_code, n, op, stream(index)),
                         "reduce_all");
        }
    } else {
        int64_t outer = 1, reduce = 1, inner = 1;
        for (int64_t i = 0; i < first; ++i) outer *= sizes[static_cast<size_t>(i)];
        for (int64_t i = first; i <= last; ++i) reduce *= sizes[static_cast<size_t>(i)];
        for (int64_t i = last + 1; i < dims_count; ++i) inner *= sizes[static_cast<size_t>(i)];
        if (use_int_path) {
            check_launch(tp_musa_reduce_dim_int(x.data_ptr(), out.data_ptr(), *src_code, *dst_code,
                                                outer, reduce, inner, op, stream(index)),
                         "reduce_dim_int");
        } else {
            check_launch(tp_musa_reduce_dim(x.data_ptr(), out.data_ptr(), *dst_code, *dst_code,
                                            outer, reduce, inner, op, stream(index)),
                         "reduce_dim");
        }
    }
    if (keepdim && nd > 0) return out;
    return view_with_shape(out, final_shape);
}

Tensor sum_kernel(const Tensor& self, DType dtype) {
    const DType out = sum_prod_dtype(self, dtype);
    if (auto r = reduce_dims(self, {}, false, RED_SUM, out)) return *r;
    return cpu_fallback::Kernel<"sum", sig::sum>::call(self, dtype);
}

Tensor sum_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim,
                      DType dtype) {
    const DType out = sum_prod_dtype(self, dtype);
    if (auto r = reduce_dims(self, dim, keepdim, RED_SUM, out)) return *r;
    return cpu_fallback::Kernel<"sum.dim_IntList", sig::sum__dim_IntList>::call(self, dim, keepdim,
                                                                                dtype);
}

Tensor mean_kernel(const Tensor& self, DType dtype) {
    const DType out = mean_dtype(self, dtype);
    if (auto r = reduce_dims(self, {}, false, RED_MEAN, out)) return *r;
    return cpu_fallback::Kernel<"mean", sig::mean>::call(self, dtype);
}

Tensor mean_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim,
                       DType dtype) {
    const DType out = mean_dtype(self, dtype);
    if (auto r = reduce_dims(self, dim, keepdim, RED_MEAN, out)) return *r;
    return cpu_fallback::Kernel<"mean.dim", sig::mean__dim>::call(self, dim, keepdim, dtype);
}

Tensor prod_kernel(const Tensor& self, DType dtype) {
    const DType out = sum_prod_dtype(self, dtype);
    if (auto r = reduce_dims(self, {}, false, RED_PROD, out)) return *r;
    return cpu_fallback::Kernel<"prod", sig::prod>::call(self, dtype);
}

Tensor prod_dim_intlist_kernel(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim,
                               DType dtype) {
    const DType out = sum_prod_dtype(self, dtype);
    if (auto r = reduce_dims(self, dim, keepdim, RED_PROD, out)) return *r;
    return cpu_fallback::Kernel<"prod.dim_IntList", sig::prod__dim_IntList>::call(self, dim,
                                                                                  keepdim, dtype);
}

Tensor prod_dim_int_kernel(const Tensor& self, int64_t dim, bool keepdim,
                           std::optional<DType> dtype) {
    const DType out = sum_prod_dtype(self, dtype.value_or(DType::Undefined));
    if (auto r = reduce_dims(self, {dim}, keepdim, RED_PROD, out)) return *r;
    return cpu_fallback::Kernel<"prod.dim_int", sig::prod__dim_int>::call(self, dim, keepdim,
                                                                          dtype);
}

Tensor amax_kernel(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim) {
    if (auto r = reduce_dims(self, dim, keepdim, RED_MAX, self.dtype())) return *r;
    return cpu_fallback::Kernel<"amax", sig::amax>::call(self, dim, keepdim);
}

Tensor amin_kernel(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim) {
    if (auto r = reduce_dims(self, dim, keepdim, RED_MIN, self.dtype())) return *r;
    return cpu_fallback::Kernel<"amin", sig::amin>::call(self, dim, keepdim);
}

Tensor any_kernel(const Tensor& self) {
    if (auto r = reduce_dims(self, {}, false, RED_ANY, DType::Bool)) return *r;
    return cpu_fallback::Kernel<"any", sig::any>::call(self);
}

Tensor any_dim_kernel(const Tensor& self, int64_t dim, bool keepdim) {
    if (auto r = reduce_dims(self, {dim}, keepdim, RED_ANY, DType::Bool)) return *r;
    return cpu_fallback::Kernel<"any.dim", sig::any__dim>::call(self, dim, keepdim);
}

Tensor any_dims_kernel(const Tensor& self, const std::optional<std::vector<int64_t>>& dim,
                       bool keepdim) {
    const std::vector<int64_t> d = dim.value_or(std::vector<int64_t>{});
    if (auto r = reduce_dims(self, d, keepdim, RED_ANY, DType::Bool)) return *r;
    return cpu_fallback::Kernel<"any.dims", sig::any__dims>::call(self, dim, keepdim);
}

Tensor all_kernel(const Tensor& self) {
    if (auto r = reduce_dims(self, {}, false, RED_ALL, DType::Bool)) return *r;
    return cpu_fallback::Kernel<"all", sig::all>::call(self);
}

Tensor all_dim_kernel(const Tensor& self, int64_t dim, bool keepdim) {
    if (auto r = reduce_dims(self, {dim}, keepdim, RED_ALL, DType::Bool)) return *r;
    return cpu_fallback::Kernel<"all.dim", sig::all__dim>::call(self, dim, keepdim);
}

Tensor all_dims_kernel(const Tensor& self, const std::optional<std::vector<int64_t>>& dim,
                       bool keepdim) {
    const std::vector<int64_t> d = dim.value_or(std::vector<int64_t>{});
    if (auto r = reduce_dims(self, d, keepdim, RED_ALL, DType::Bool)) return *r;
    return cpu_fallback::Kernel<"all.dims", sig::all__dims>::call(self, dim, keepdim);
}

// ---------------------------------------------------------------------------
// Softmax / LogSoftmax (arbitrary dim) + Fused Backward
// ---------------------------------------------------------------------------

std::optional<Tensor> softmax_native(const Tensor& self, int64_t dim, DType out_dtype,
                                     bool log_softmax) {
    if (!self.device().is_privateuse1()) return std::nullopt;
    const int index = index_of(self.device());
    if (!native_float(self.dtype(), index) && self.dtype() != DType::Float64) return std::nullopt;
    const auto code = dtype_code(out_dtype);
    if (!code) return std::nullopt;
    const int64_t nd = self.dim();
    if (nd == 0) {
        Tensor out = empty_on({}, out_dtype, index);
        out.fill_(Scalar(log_softmax ? 0.0 : 1.0));
        return out;
    }
    const int64_t axis = dim < 0 ? dim + nd : dim;
    if (axis < 0 || axis >= nd) return std::nullopt;

    const Tensor x = contiguous_on_device(to_dtype(self, out_dtype));
    Tensor out = empty_on(x.sizes().vec(), out_dtype, index);
    if (out.numel() == 0) return out;

    int64_t outer = 1, inner = 1;
    for (int64_t i = 0; i < axis; ++i) outer *= x.size(i);
    const int64_t dim_sz = x.size(axis);
    for (int64_t i = axis + 1; i < nd; ++i) inner *= x.size(i);

    DeviceGuard guard(index);
    if (inner == 1) {
        check_launch(tp_musa_softmax(x.data_ptr(), out.data_ptr(), *code, outer, dim_sz,
                                     log_softmax ? 1 : 0, stream(index)),
                     "softmax");
    } else {
        check_launch(tp_musa_softmax_dim(x.data_ptr(), out.data_ptr(), *code, outer, dim_sz, inner,
                                         log_softmax ? 1 : 0, stream(index)),
                     "softmax_dim");
    }
    return out;
}

Tensor softmax_kernel(const Tensor& self, int64_t dim, DType dtype) {
    const DType out = dtype == DType::Undefined ? self.dtype() : dtype;
    if (auto r = softmax_native(self, dim, out, false)) return *r;
    return cpu_fallback::Kernel<"softmax", sig::softmax>::call(self, dim, dtype);
}

Tensor log_softmax_kernel(const Tensor& self, int64_t dim, DType dtype) {
    const DType out = dtype == DType::Undefined ? self.dtype() : dtype;
    if (auto r = softmax_native(self, dim, out, true)) return *r;
    return cpu_fallback::Kernel<"log_softmax", sig::log_softmax>::call(self, dim, dtype);
}

Tensor underscore_softmax_kernel(const Tensor& self, int64_t dim, bool half_to_float) {
    const DType out = half_to_float ? DType::Float32 : self.dtype();
    if (auto r = softmax_native(self, dim, out, false)) return *r;
    return cpu_fallback::Kernel<"_softmax", sig::_softmax>::call(self, dim, half_to_float);
}

Tensor underscore_log_softmax_kernel(const Tensor& self, int64_t dim, bool half_to_float) {
    const DType out = half_to_float ? DType::Float32 : self.dtype();
    if (auto r = softmax_native(self, dim, out, true)) return *r;
    return cpu_fallback::Kernel<"_log_softmax", sig::_log_softmax>::call(self, dim, half_to_float);
}

std::optional<std::tuple<Tensor, Tensor>> var_mean_native(const Tensor& self,
                                                          const std::vector<int64_t>& dim,
                                                          int64_t correction, bool keepdim) {
    if (!self.device().is_privateuse1() || !isFloatingType(self.dtype())) return std::nullopt;
    const DType orig_dt = self.dtype();
    const DType calc_dt = (orig_dt == DType::Float16 || orig_dt == DType::BFloat16)
                              ? DType::Float32
                              : orig_dt;
    Tensor x = to_dtype(self, calc_dt);
    int64_t count = 1;
    if (dim.empty()) {
        count = x.numel();
    } else {
        std::vector<bool> seen(static_cast<size_t>(x.dim()), false);
        for (int64_t d : dim) {
            int64_t ax = d < 0 ? d + x.dim() : d;
            if (ax < 0 || ax >= x.dim()) return std::nullopt;
            if (!seen[static_cast<size_t>(ax)]) {
                seen[static_cast<size_t>(ax)] = true;
                count *= x.size(ax);
            }
        }
    }
    auto mean_keep = reduce_dims(x, dim, true, RED_MEAN, calc_dt);
    if (!mean_keep) return std::nullopt;
    Tensor diff = x.sub(*mean_keep);
    auto sq_sum = reduce_dims(diff.mul(diff), dim, keepdim, RED_SUM, calc_dt);
    if (!sq_sum) return std::nullopt;
    Tensor var_out;
    const int64_t denom = count - correction;
    if (denom > 0) {
        var_out = sq_sum->div(Scalar(static_cast<double>(denom)));
    } else {
        var_out = empty_on(sq_sum->sizes().vec(), calc_dt, index_of(self.device()));
        var_out.fill_(Scalar(std::numeric_limits<double>::quiet_NaN()));
    }
    Tensor mean_out = keepdim ? *mean_keep : *reduce_dims(x, dim, false, RED_MEAN, calc_dt);
    return std::make_tuple(to_dtype(var_out, orig_dt), to_dtype(mean_out, orig_dt));
}

Tensor var_kernel(const Tensor& self, int64_t correction) {
    if (auto r = var_mean_native(self, {}, correction, false)) return std::get<0>(*r);
    return cpu_fallback::Kernel<"var", sig::var>::call(self, correction);
}

Tensor var_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim, int64_t correction,
                      bool keepdim) {
    if (auto r = var_mean_native(self, dim, correction, keepdim)) return std::get<0>(*r);
    return cpu_fallback::Kernel<"var.dim", sig::var__dim>::call(self, dim, correction, keepdim);
}

std::tuple<Tensor, Tensor> var_mean_kernel(const Tensor& self, const std::vector<int64_t>& dim,
                                           bool unbiased, bool keepdim) {
    if (auto r = var_mean_native(self, dim, unbiased ? 1 : 0, keepdim)) return *r;
    return cpu_fallback::Kernel<"var_mean", sig::var_mean>::call(self, dim, unbiased, keepdim);
}

Tensor std_kernel(const Tensor& self, int64_t correction) {
    if (auto r = var_mean_native(self, {}, correction, false)) return std::get<0>(*r).sqrt();
    return cpu_fallback::Kernel<"std", sig::std>::call(self, correction);
}

Tensor std_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim, int64_t correction,
                      bool keepdim) {
    if (auto r = var_mean_native(self, dim, correction, keepdim)) return std::get<0>(*r).sqrt();
    return cpu_fallback::Kernel<"std.dim", sig::std__dim>::call(self, dim, correction, keepdim);
}

std::tuple<Tensor, Tensor> std_mean_kernel(const Tensor& self, const std::vector<int64_t>& dim,
                                           bool unbiased, bool keepdim) {
    if (auto r = var_mean_native(self, dim, unbiased ? 1 : 0, keepdim)) {
        return std::make_tuple(std::get<0>(*r).sqrt(), std::get<1>(*r));
    }
    return cpu_fallback::Kernel<"std_mean", sig::std_mean>::call(self, dim, unbiased, keepdim);
}

std::optional<Tensor> vector_norm_native(const Tensor& self, double p,
                                         const std::vector<int64_t>& dim, bool keepdim,
                                         std::optional<DType> out_dtype) {
    if (!self.device().is_privateuse1()) return std::nullopt;
    const bool is_cplx =
        (self.dtype() == DType::ComplexFloat || self.dtype() == DType::ComplexDouble);
    if (!isFloatingType(self.dtype()) && !is_cplx) return std::nullopt;
    const DType real_dt =
        out_dtype.value_or(self.dtype() == DType::ComplexDouble
                               ? DType::Float64
                               : (self.dtype() == DType::ComplexFloat ? DType::Float32
                                                                      : self.dtype()));
    const DType calc_dt = (real_dt == DType::Float16 || real_dt == DType::BFloat16)
                              ? DType::Float32
                              : real_dt;
    Tensor mag = is_cplx ? to_dtype(self.abs(), calc_dt) : to_dtype(self, calc_dt);
    std::optional<Tensor> res;
    if (p == 2.0) {
        auto s = reduce_dims(mag.mul(mag), dim, keepdim, RED_SUM, calc_dt);
        if (s) res = s->sqrt();
    } else if (p == 1.0) {
        Tensor a = is_cplx ? mag : mag.abs();
        res = reduce_dims(a, dim, keepdim, RED_SUM, calc_dt);
    } else if (p == 0.0) {
        Tensor nz = to_dtype(mag.ne(Scalar(0.0)), calc_dt);
        res = reduce_dims(nz, dim, keepdim, RED_SUM, calc_dt);
    } else if (std::isinf(p) && p > 0.0) {
        Tensor a = is_cplx ? mag : mag.abs();
        res = reduce_dims(a, dim, keepdim, RED_MAX, calc_dt);
    } else if (std::isinf(p) && p < 0.0) {
        Tensor a = is_cplx ? mag : mag.abs();
        res = reduce_dims(a, dim, keepdim, RED_MIN, calc_dt);
    } else {
        Tensor a = is_cplx ? mag : mag.abs();
        auto s = reduce_dims(a.pow(Scalar(p)), dim, keepdim, RED_SUM, calc_dt);
        if (s) res = s->pow(Scalar(1.0 / p));
    }
    if (!res) return std::nullopt;
    return to_dtype(*res, real_dt);
}

Tensor norm_kernel(const Tensor& self, double p) {
    if (auto r = vector_norm_native(self, p, {}, false, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"norm", sig::norm>::call(self, p);
}

Tensor norm_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim, double p,
                       bool keepdim) {
    if (auto r = vector_norm_native(self, p, dim, keepdim, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"norm.dim", sig::norm__dim>::call(self, dim, p, keepdim);
}

Tensor linalg_vector_norm_kernel(const Tensor& self, const Scalar& ord,
                                 const std::optional<std::vector<int64_t>>& dim, bool keepdim,
                                 std::optional<DType> dtype) {
    const std::vector<int64_t> d = dim.value_or(std::vector<int64_t>{});
    if (auto r = vector_norm_native(self, ord.toDouble(), d, keepdim, dtype)) return *r;
    return cpu_fallback::Kernel<"linalg_vector_norm", sig::linalg_vector_norm>::call(
        self, ord, dim, keepdim, dtype);
}

Tensor frobenius_norm_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim,
                                 bool keepdim) {
    if (auto r = vector_norm_native(self, 2.0, dim, keepdim, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"frobenius_norm.dim", sig::frobenius_norm__dim>::call(
        self, dim, keepdim);
}

Tensor count_nonzero_kernel(const Tensor& self, const std::vector<int64_t>& dim) {
    if (self.device().is_privateuse1()) {
        Tensor nz = to_dtype(self.ne(Scalar(0)), DType::Int64);
        if (auto r = reduce_dims(nz, dim, false, RED_SUM, DType::Int64)) return *r;
    }
    return cpu_fallback::Kernel<"count_nonzero", sig::count_nonzero>::call(self, dim);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, MUSAReduceKernels) {
    m.impl("sum", static_cast<sig::sum*>(&sum_kernel));
    m.impl("sum.dim_IntList", static_cast<sig::sum__dim_IntList*>(&sum_dim_kernel));
    m.impl("mean", static_cast<sig::mean*>(&mean_kernel));
    m.impl("mean.dim", static_cast<sig::mean__dim*>(&mean_dim_kernel));
    m.impl("prod", static_cast<sig::prod*>(&prod_kernel));
    m.impl("prod.dim_IntList", static_cast<sig::prod__dim_IntList*>(&prod_dim_intlist_kernel));
    m.impl("prod.dim_int", static_cast<sig::prod__dim_int*>(&prod_dim_int_kernel));
    m.impl("amax", static_cast<sig::amax*>(&amax_kernel));
    m.impl("amin", static_cast<sig::amin*>(&amin_kernel));
    m.impl("any", static_cast<sig::any*>(&any_kernel));
    m.impl("any.dim", static_cast<sig::any__dim*>(&any_dim_kernel));
    m.impl("any.dims", static_cast<sig::any__dims*>(&any_dims_kernel));
    m.impl("all", static_cast<sig::all*>(&all_kernel));
    m.impl("all.dim", static_cast<sig::all__dim*>(&all_dim_kernel));
    m.impl("all.dims", static_cast<sig::all__dims*>(&all_dims_kernel));
    m.impl("softmax", static_cast<sig::softmax*>(&softmax_kernel));
    m.impl("log_softmax", static_cast<sig::log_softmax*>(&log_softmax_kernel));
    m.impl("_softmax", static_cast<sig::_softmax*>(&underscore_softmax_kernel));
    m.impl("_log_softmax", static_cast<sig::_log_softmax*>(&underscore_log_softmax_kernel));
    m.impl("var", static_cast<sig::var*>(&var_kernel));
    m.impl("var.dim", static_cast<sig::var__dim*>(&var_dim_kernel));
    m.impl("var_mean", static_cast<sig::var_mean*>(&var_mean_kernel));
    m.impl("std", static_cast<sig::std*>(&std_kernel));
    m.impl("std.dim", static_cast<sig::std__dim*>(&std_dim_kernel));
    m.impl("std_mean", static_cast<sig::std_mean*>(&std_mean_kernel));
    m.impl("norm", static_cast<sig::norm*>(&norm_kernel));
    m.impl("norm.dim", static_cast<sig::norm__dim*>(&norm_dim_kernel));
    m.impl("linalg_vector_norm", static_cast<sig::linalg_vector_norm*>(&linalg_vector_norm_kernel));
    m.impl("frobenius_norm.dim", static_cast<sig::frobenius_norm__dim*>(&frobenius_norm_dim_kernel));
    m.impl("count_nonzero", static_cast<sig::count_nonzero*>(&count_nonzero_kernel));
    m.impl("count_nonzero.dim_IntList",
           static_cast<sig::count_nonzero__dim_IntList*>(&count_nonzero_kernel));
}

} // namespace musa
} // namespace tensorplay
