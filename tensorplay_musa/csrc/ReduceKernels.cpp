// Reductions (sum, mean, extrema) and softmax on MUSA kernels.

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

// Reduce op codes, matching kernels/device.h.
enum ReduceOp : int {
    RED_SUM = 0,
    RED_MEAN,
    RED_MAX,
    RED_MIN,
    RED_PROD,
};

bool native_reduce(const Tensor& self, DType out_dtype) {
    if (!self.device().is_privateuse1()) return false;
    const int index = index_of(self.device());
    // Integer and bool reductions (whose sums widen on the host) stay on the
    // fallback; the device paths accumulate in float32.
    return native_float(self.dtype(), index) && native_float(out_dtype, index);
}

DType sum_dtype(const Tensor& self, DType requested) {
    return requested == DType::Undefined ? self.dtype() : requested;
}

DType mean_dtype(const Tensor& self, DType requested) {
    if (requested != DType::Undefined) return requested;
    return isFloatingType(self.dtype()) ? self.dtype() : DType::Float32;
}

// ``out`` is the keepdim-shaped reduction; the callers strip the reduced axes
// unless keepdim.
std::optional<Tensor> reduce_dims(const Tensor& self, std::vector<int64_t> dims, bool keepdim,
                                  int op, DType out_dtype) {
    if (!native_reduce(self, out_dtype) || !dtype_code(out_dtype)) return std::nullopt;
    const int index = index_of(self.device());
    const int64_t nd = self.dim();

    // Reduce in the output dtype so a half sum accumulates in float when the
    // caller asked for float, and integers keep their width.
    Tensor x = contiguous_on_device(to_dtype(self, out_dtype));
    const auto code = dtype_code(out_dtype);
    const int64_t n = x.numel();

    std::vector<int64_t> keep_shape;
    std::vector<int64_t> final_shape;
    std::vector<int64_t> sizes = x.sizes().vec();
    if (nd == 0) sizes = {1};
    const int64_t dims_count = static_cast<int64_t>(sizes.size());

    std::vector<bool> reduced(static_cast<size_t>(dims_count), false);
    if (dims.empty()) {
        for (int64_t i = 0; i < dims_count; ++i) reduced[i] = true;
    } else {
        for (int64_t d : dims) reduced[static_cast<size_t>(d < 0 ? d + dims_count : d)] = true;
    }
    for (int64_t i = 0; i < dims_count; ++i) {
        const int64_t size = sizes[static_cast<size_t>(i)];
        if (reduced[static_cast<size_t>(i)]) {
            keep_shape.push_back(1);
            if (keepdim) final_shape.push_back(1);
        } else {
            keep_shape.push_back(size);
            final_shape.push_back(size);
        }
    }

    Tensor out = empty_on(keep_shape, out_dtype, index);
    if (n == 0) {
        // Empty sums are zero; extrema have no element and are left as the
        // caller's undefined value, which the host fallback handles.
        if (op == RED_SUM || op == RED_MEAN) out.zero_();
        else return std::nullopt;
        return keepdim ? std::optional<Tensor>(out) : std::nullopt;
    }

    // Full reduction, or one contiguous block of axes, maps onto a single
    // outer/reduce/inner split.  Segments separated by kept axes are packed
    // first: the kept axes move to the front, the reduced ones to the back,
    // and the same kernel then sees one contiguous reduction block.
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
        const Tensor rows = packed.reshape({outer, count});
        Tensor part = empty_on({outer, 1}, out_dtype, index);
        DeviceGuard guard(index);
        check_launch(tp_musa_reduce_dim(rows.data_ptr(), part.data_ptr(), *code, *code, outer,
                                        count, 1, op, stream(index)),
                     "reduce_dim");
        std::vector<int64_t> packed_keep;
        for (int64_t i : perm) {
            packed_keep.push_back(reduced[static_cast<size_t>(i)] ? 1 : sizes[static_cast<size_t>(i)]);
        }
        const Tensor restored =
            contiguous_on_device(part.reshape(packed_keep).permute(inv));
        if (keepdim) return restored;
        return restored.reshape(final_shape);
    }

    DeviceGuard guard(index);
    if (first == 0 && last == dims_count - 1) {
        const int64_t blocks = 1024;
        Tensor partials = empty_on({blocks}, DType::Float32, index);
        check_launch(tp_musa_reduce_all(x.data_ptr(), out.data_ptr(), partials.data_ptr(),
                                        *code, *code, n, op, stream(index)),
                     "reduce_all");
    } else {
        int64_t outer = 1, reduce = 1, inner = 1;
        for (int64_t i = 0; i < first; ++i) outer *= sizes[static_cast<size_t>(i)];
        for (int64_t i = first; i <= last; ++i) reduce *= sizes[static_cast<size_t>(i)];
        for (int64_t i = last + 1; i < dims_count; ++i) inner *= sizes[static_cast<size_t>(i)];
        check_launch(tp_musa_reduce_dim(x.data_ptr(), out.data_ptr(), *code, *code, outer,
                                        reduce, inner, op, stream(index)),
                     "reduce_dim");
    }
    if (keepdim) return out;

    const auto& impl = out.unsafeGetTensorImpl();
    std::vector<int64_t> strides(final_shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(final_shape.size()) - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i + 1)] * final_shape[static_cast<size_t>(i + 1)];
    }
    return Tensor(impl->storage(), final_shape, strides, out_dtype, impl->storage_offset());
}

Tensor sum_kernel(const Tensor& self, DType dtype) {
    const DType out = sum_dtype(self, dtype);
    if (auto r = reduce_dims(self, {}, false, RED_SUM, out)) return *r;
    return cpu_fallback::Kernel<"sum", sig::sum>::call(self, dtype);
}

Tensor sum_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim,
                      DType dtype) {
    const DType out = sum_dtype(self, dtype);
    if (auto r = reduce_dims(self, dim, keepdim, RED_SUM, out)) return *r;
    return cpu_fallback::Kernel<"sum.dim_IntList", sig::sum__dim_IntList>::call(self, dim,
                                                                               keepdim, dtype);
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

Tensor amax_kernel(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim) {
    if (auto r = reduce_dims(self, dim, keepdim, RED_MAX, self.dtype())) return *r;
    return cpu_fallback::Kernel<"amax", sig::amax>::call(self, dim, keepdim);
}

Tensor amin_kernel(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim) {
    if (auto r = reduce_dims(self, dim, keepdim, RED_MIN, self.dtype())) return *r;
    return cpu_fallback::Kernel<"amin", sig::amin>::call(self, dim, keepdim);
}

std::optional<Tensor> softmax_native(const Tensor& self, int64_t dim, DType out_dtype,
                                     bool log_softmax) {
    if (!self.device().is_privateuse1() || !native_float(self.dtype(), index_of(self.device())))
        return std::nullopt;
    if (!dtype_code(out_dtype)) return std::nullopt;
    const int64_t nd = self.dim();
    const int64_t axis = dim < 0 ? dim + nd : dim;
    if (nd == 0 || axis != nd - 1) return std::nullopt;
    const int index = index_of(self.device());
    const Tensor x = contiguous_on_device(to_dtype(self, out_dtype));
    Tensor out = empty_on(x.sizes().vec(), out_dtype, index);
    const int64_t cols = x.sizes()[nd - 1];
    const int64_t rows = cols == 0 ? 0 : x.numel() / cols;
    if (out.numel() > 0) {
        DeviceGuard guard(index);
        check_launch(tp_musa_softmax(x.data_ptr(), out.data_ptr(), *dtype_code(out_dtype), rows,
                                     cols, log_softmax ? 1 : 0, stream(index)),
                     "softmax");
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
    return cpu_fallback::Kernel<"_log_softmax", sig::_log_softmax>::call(self, dim,
                                                                         half_to_float);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, MUSAReduceKernels) {
    m.impl("sum", static_cast<sig::sum*>(&sum_kernel));
    m.impl("sum.dim_IntList", static_cast<sig::sum__dim_IntList*>(&sum_dim_kernel));
    m.impl("mean", static_cast<sig::mean*>(&mean_kernel));
    m.impl("mean.dim", static_cast<sig::mean__dim*>(&mean_dim_kernel));
    m.impl("amax", static_cast<sig::amax*>(&amax_kernel));
    m.impl("amin", static_cast<sig::amin*>(&amin_kernel));
    m.impl("softmax", static_cast<sig::softmax*>(&softmax_kernel));
    m.impl("log_softmax", static_cast<sig::log_softmax*>(&log_softmax_kernel));
    m.impl("_softmax", static_cast<sig::_softmax*>(&underscore_softmax_kernel));
    m.impl("_log_softmax", static_cast<sig::_log_softmax*>(&underscore_log_softmax_kernel));
}

} // namespace musa
} // namespace tensorplay