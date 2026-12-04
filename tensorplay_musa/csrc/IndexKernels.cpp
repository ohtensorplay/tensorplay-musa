// Index selection and masked selection: index_select replaces one axis with a
// list of indices, gather reads one entry per output position along a chosen
// axis, and the masked pair compacts the selected entries or scatters them
// back.  All read the source in place; only the output is materialized.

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

bool mask_dtype_ok(DType dtype) {
    return dtype == DType::Bool || dtype == DType::UInt8;
}

std::optional<std::vector<int64_t>> checked_broadcast(const std::vector<int64_t>& a,
                                                      const std::vector<int64_t>& b) {
    try {
        return broadcast_shape(a, b);
    } catch (...) {
        return std::nullopt;
    }
}

struct MaskScan {
    Tensor counts;
    Tensor offsets;
    Tensor total;
    int64_t value = 0;
};

MaskScan scan_mask(const Tensor& mask, const Geo& g, int index) {
    const int64_t blocks = (g.n + 255) / 256;
    MaskScan scan;
    scan.counts = empty_on({blocks}, DType::Int64, index);
    scan.offsets = empty_on({blocks}, DType::Int64, index);
    scan.total = empty_on({1}, DType::Int64, index);
    {
        DeviceGuard guard(index);
        check_launch(tp_musa_masked_count(mask.data_ptr(), g, scan.counts.data_ptr(),
                                          scan.offsets.data_ptr(), scan.total.data_ptr(),
                                          stream(index)),
                     "masked_select count");
    }
    copy_to_host(&scan.value, scan.total.data_ptr(), sizeof(int64_t), index);
    return scan;
}

Tensor masked_select_kernel(const Tensor& self, const Tensor& mask) {
    if (!index_device_ok(self) || !index_device_ok(mask) ||
        index_of(self.device()) != index_of(mask.device()) || !mask_dtype_ok(mask.dtype())) {
        return cpu_fallback::Kernel<"masked_select", sig::masked_select>::call(self, mask);
    }
    const auto code = dtype_code(self.dtype());
    const auto shape = checked_broadcast(self.sizes().vec(), mask.sizes().vec());
    if (!code || !shape) {
        return cpu_fallback::Kernel<"masked_select", sig::masked_select>::call(self, mask);
    }

    const int index = index_of(self.device());
    const Geo g = make_broadcast_geo(self, mask, *shape);
    if (g.n == 0) return empty_on({0}, self.dtype(), index);

    const MaskScan scan = scan_mask(mask, g, index);
    Tensor result = empty_on({scan.value}, self.dtype(), index);
    if (scan.value == 0) return result;

    {
        DeviceGuard guard(index);
        check_launch(tp_musa_masked_select(result.data_ptr(), self.data_ptr(), mask.data_ptr(),
                                           *code, g, scan.offsets.data_ptr(), stream(index)),
                     "masked_select");
    }
    return result;
}

Tensor masked_scatter_kernel(const Tensor& self, const Tensor& mask, const Tensor& source) {
    if (!index_device_ok(self) || !index_device_ok(mask) || !index_device_ok(source) ||
        index_of(self.device()) != index_of(mask.device()) ||
        index_of(self.device()) != index_of(source.device()) ||
        !mask_dtype_ok(mask.dtype()) || source.dtype() != self.dtype()) {
        return cpu_fallback::Kernel<"masked_scatter", sig::masked_scatter>::call(self, mask,
                                                                                 source);
    }
    const auto code = dtype_code(self.dtype());
    const auto shape = checked_broadcast(self.sizes().vec(), mask.sizes().vec());
    if (!code || !shape || *shape != self.sizes().vec()) {
        return cpu_fallback::Kernel<"masked_scatter", sig::masked_scatter>::call(self, mask,
                                                                                 source);
    }

    const int index = index_of(self.device());
    const Geo g = make_broadcast_geo(self, mask, *shape);
    if (g.n == 0) return empty_on(self.sizes().vec(), self.dtype(), index);

    const MaskScan scan = scan_mask(mask, g, index);
    TP_CHECK(scan.value <= source.numel(),
             "masked_scatter: source has fewer elements than the mask selects");

    const Tensor dense = contiguous_on_device(self);
    const Tensor packed = contiguous_on_device(source);
    Tensor result = empty_on(self.sizes().vec(), self.dtype(), index);
    copy_on_device(result.data_ptr(), dense.data_ptr(),
                   static_cast<size_t>(result.numel()) * elementSize(self.dtype()), index);
    if (scan.value == 0) return result;

    {
        DeviceGuard guard(index);
        check_launch(tp_musa_masked_scatter(result.data_ptr(), packed.data_ptr(),
                                            mask.data_ptr(), *code, g, scan.offsets.data_ptr(),
                                            stream(index)),
                     "masked_scatter");
    }
    return result;
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, MUSAIndexKernels) {
    m.impl("index_select", static_cast<sig::index_select*>(&index_select_kernel));
    m.impl("gather", static_cast<sig::gather*>(&gather_kernel));
    m.impl("masked_select", static_cast<sig::masked_select*>(&masked_select_kernel));
    m.impl("masked_scatter", static_cast<sig::masked_scatter*>(&masked_scatter_kernel));
}

} // namespace musa
} // namespace tensorplay