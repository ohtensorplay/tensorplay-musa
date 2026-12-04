// Index selection: index_select replaces one axis with a list of indices, and
// gather reads one entry per output position along a chosen axis.  Both read
// the source in place; only the output is materialized.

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

bool index_device_ok(const Tensor& t) {
    return t.defined() && t.device().is_privateuse1();
}

bool index_dtype_ok(DType dtype) {
    return dtype == DType::Int64 || dtype == DType::Int32;
}

std::optional<int64_t> normalize_dim(int64_t dim, int64_t nd) {
    if (nd <= 0 || dim < -nd || dim >= nd) return std::nullopt;
    return dim < 0 ? dim + nd : dim;
}

Geo selection_geo(const Tensor& input, const Tensor& out) {
    Geo g;
    const int64_t nd = out.dim();
    g.nd = static_cast<int>(nd);
    g.n = out.numel();
    for (int64_t d = 0; d < nd; ++d) {
        g.sizes[d] = out.size(d);
        g.a_stride[d] = input.stride(d);
        g.c_stride[d] = out.stride(d);
    }
    return g;
}

Tensor index_select_kernel(const Tensor& self, int64_t dim, const Tensor& index) {
    if (!index_device_ok(self) || !index_device_ok(index) ||
        index_of(self.device()) != index_of(index.device()) || !index_dtype_ok(index.dtype())) {
        return cpu_fallback::Kernel<"index_select", sig::index_select>::call(self, dim, index);
    }
    const auto axis = normalize_dim(dim, self.dim());
    const auto code = dtype_code(self.dtype());
    const auto index_code = dtype_code(index.dtype());
    if (!axis || !code || !index_code || index.dim() != 1) {
        return cpu_fallback::Kernel<"index_select", sig::index_select>::call(self, dim, index);
    }

    const int index_device = index_of(self.device());
    std::vector<int64_t> out_shape = self.sizes().vec();
    out_shape[static_cast<size_t>(*axis)] = index.numel();
    Tensor out = empty_on(out_shape, self.dtype(), index_device);
    if (out.numel() == 0) return out;

    const Tensor source = contiguous_on_device(self);
    const Tensor picks = contiguous_on_device(index);
    const Geo g = selection_geo(source, out);
    {
        DeviceGuard guard(index_device);
        check_launch(tp_musa_index_select(out.data_ptr(), source.data_ptr(), picks.data_ptr(),
                                          *code, *index_code, static_cast<int>(*axis), g,
                                          stream(index_device)),
                     "index_select");
    }
    return out;
}

Tensor gather_kernel(const Tensor& self, int64_t dim, const Tensor& index) {
    if (!index_device_ok(self) || !index_device_ok(index) ||
        index_of(self.device()) != index_of(index.device()) || !index_dtype_ok(index.dtype())) {
        return cpu_fallback::Kernel<"gather", sig::gather>::call(self, dim, index);
    }
    const auto axis = normalize_dim(dim, self.dim());
    const auto code = dtype_code(self.dtype());
    const auto index_code = dtype_code(index.dtype());
    if (!axis || !code || !index_code || index.dim() != self.dim()) {
        return cpu_fallback::Kernel<"gather", sig::gather>::call(self, dim, index);
    }

    const int index_device = index_of(self.device());
    Tensor out = empty_on(index.sizes().vec(), self.dtype(), index_device);
    if (out.numel() == 0) return out;

    const Tensor source = contiguous_on_device(self);
    const Tensor picks = contiguous_on_device(index);
    const Geo g = selection_geo(source, out);
    {
        DeviceGuard guard(index_device);
        check_launch(tp_musa_gather(out.data_ptr(), source.data_ptr(), picks.data_ptr(), *code,
                                    *index_code, static_cast<int>(*axis), g,
                                    stream(index_device)),
                     "gather");
    }
    return out;
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, MUSAIndexKernels) {
    m.impl("index_select", static_cast<sig::index_select*>(&index_select_kernel));
    m.impl("gather", static_cast<sig::gather*>(&gather_kernel));
}

} // namespace musa
} // namespace tensorplay